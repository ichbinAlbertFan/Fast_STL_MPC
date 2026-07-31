"""Independent BCFS event-row strength diagnostic.

The diagnostic deliberately leaves the exact solver unchanged.  It compares
the event-only boundary-condensed relaxation against the existing verified
node probe on propagated logical states.  The first implementation uses the
dense FP64 condensed reference; a GPU multi-RHS builder belongs to the later
throughput diagnostic only if this strength gate is positive.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exact_stl_benchmark_worker import (  # noqa: E402
    _build_problem,
    _load_runtime,
    parse_args as parse_worker_args,
)
from primal_dual_ilqr.maps_rss import (  # noqa: E402
    build_dual_bound_batch_kernel,
    stack_nodes,
)
from primal_dual_ilqr.stl_boundary_condensed_bound import (  # noqa: E402
    aggregate_unary_bounds,
    assemble_event_rows,
    boundary_source_arrays,
    build_boundary_dual_batch_kernel,
    build_boundary_condensed_family,
    build_original_row_multiplier_batch_kernel,
    fixed_event_row_indices,
    original_row_multipliers,
    pack_active_boundary_rows,
    solve_boundary_dual,
)
from primal_dual_ilqr.stl_event_graph import (  # noqa: E402
    EventGraphTask,
    WitnessNodeSelection,
    compile_witness_probe_basis,
    normalize_witness_state_selection,
    prepare_witness_rows,
)
from primal_dual_ilqr.stl_theory import (  # noqa: E402
    EventDomainModel,
    PartialAssignment,
    build_event_domain_model,
    propagate_domains,
    restrict_initial_obstacle_domains,
    restrict_reachable_domains,
    root_assignment,
)
from primal_dual_ilqr.stl_theory_solver import (  # noqa: E402
    _ProbeRuntime,
    _TimingAccumulator,
    _valid_summary_lower_bound,
)


@dataclass(frozen=True)
class ReplayState:
    depth: int
    state: PartialAssignment


def _bits(mask: int) -> tuple[int, ...]:
    return tuple(
        index
        for index in range(mask.bit_length())
        if mask & (1 << index)
    )


def _root_state(
    task: EventGraphTask,
    base,
    model: EventDomainModel,
) -> PartialAssignment:
    state = restrict_initial_obstacle_domains(
        model,
        task,
        root_assignment(model),
        np.asarray(base.c[0], dtype=np.float64),
    )
    state = restrict_reachable_domains(model, task, state, base)
    propagation = propagate_domains(model, state)
    if propagation.conflict:
        raise RuntimeError("root STL domains are infeasible")
    return propagation.state


def _logical_depth_replay(
    model: EventDomainModel,
    root: PartialAssignment,
    *,
    max_states: int,
) -> tuple[ReplayState, ...]:
    """Build a deterministic depth-balanced event-only logical replay.

    This is not presented as an exact solver frontier: the current proof trace
    does not retain domain masks.  It is a propagated collection of states at
    the same depths and with the same singleton semantics needed by BCFS.
    """
    if max_states <= 0:
        raise ValueError("logical replay size must be positive")
    event_groups = int(model.event_group_count)
    per_depth = max(1, math.ceil((max_states - 1) / max(1, event_groups)))
    replay = [ReplayState(0, root)]
    seen = {root.allowed_masks}
    level = [root]
    for depth in range(1, event_groups + 1):
        next_level: list[PartialAssignment] = []
        for state in level:
            unresolved = [
                group
                for group in range(event_groups)
                if state.allowed_masks[group].bit_count() > 1
            ]
            if not unresolved:
                continue
            group = min(
                unresolved,
                key=lambda index: (
                    state.allowed_masks[index].bit_count(),
                    index,
                ),
            )
            for option in _bits(state.allowed_masks[group]):
                masks = list(state.allowed_masks)
                masks[group] = 1 << option
                propagation = propagate_domains(
                    model,
                    PartialAssignment(tuple(masks)),
                )
                if (
                    propagation.conflict
                    or propagation.state.allowed_masks in seen
                ):
                    continue
                seen.add(propagation.state.allowed_masks)
                next_level.append(propagation.state)
        selected = next_level[:per_depth]
        replay.extend(ReplayState(depth, state) for state in selected)
        if len(replay) >= max_states or not selected:
            break
        level = selected
    return tuple(replay[:max_states])


def _root_unary_states(
    model: EventDomainModel,
    root: PartialAssignment,
) -> tuple[tuple[int, int, PartialAssignment], ...]:
    states: list[tuple[int, int, PartialAssignment]] = []
    for group in range(model.event_group_count):
        for option in _bits(root.allowed_masks[group]):
            masks = list(root.allowed_masks)
            masks[group] = 1 << option
            propagation = propagate_domains(
                model,
                PartialAssignment(tuple(masks)),
            )
            if not propagation.conflict:
                states.append((group, option, propagation.state))
    return tuple(states)


def _worker_args(args: argparse.Namespace) -> argparse.Namespace:
    return parse_worker_args(
        [
            "--output-json",
            str(args.output_json),
            "--suite-id",
            "bcfs-diagnostic",
            "--job-id",
            f"{args.scene}-T{args.T}-{args.requested_backend}",
            "--requested-backend",
            args.requested_backend,
            "--timing-mode",
            "warm",
            "--scene",
            args.scene,
            "--T",
            str(args.T),
            "--seed",
            str(args.seed),
            "--page-size",
            str(args.device_batch_size),
            "--frontier-wave-size",
            str(args.device_batch_size),
            "--device-batch-size",
            str(args.device_batch_size),
            "--probe-iterations",
            str(args.probe_iterations),
            "--max-nodes",
            str(args.replay_nodes),
        ]
    )


def _number(value: float | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def run_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    runtime_modules = _load_runtime(args.requested_backend)
    worker_args = _worker_args(args)
    task, base, solver_config, _, objective_offset, complexity = _build_problem(
        worker_args,
        runtime_modules,
    )
    model = build_event_domain_model(
        task,
        base=base,
        event_reachability=True,
    )
    root = _root_state(task, base, model)
    basis = compile_witness_probe_basis(base, task)
    prepared_rows = prepare_witness_rows(basis, model)

    build_started = time.perf_counter()
    family = build_boundary_condensed_family(base, basis)
    gram_build_seconds = time.perf_counter() - build_started
    if family.solve_residual_relative > args.gram_residual_tolerance:
        raise RuntimeError(
            "BCFS Gram solve residual exceeds the diagnostic tolerance: "
            f"{family.solve_residual_relative:.3e}"
        )

    replay = _logical_depth_replay(
        model,
        root,
        max_states=args.replay_nodes,
    )
    unary_states = _root_unary_states(model, root)
    state_by_masks: dict[tuple[int, ...], PartialAssignment] = {
        item.state.allowed_masks: item.state for item in replay
    }
    state_by_masks.update(
        (state.allowed_masks, state) for _, _, state in unary_states
    )
    states = tuple(state_by_masks.values())
    state_index = {
        state.allowed_masks: index for index, state in enumerate(states)
    }
    selections = tuple(
        normalize_witness_state_selection(
            task,
            prepared_rows,
            model,
            state,
            probe_id=index,
        )
        for index, state in enumerate(states)
    )

    counters: dict[str, int] = collections.defaultdict(int)
    probe_runtime = _ProbeRuntime(
        base,
        task,
        basis,
        solver_config,
        counters,
        _TimingAccumulator(),
        prepared_rows=prepared_rows,
    )
    probe_compile_started = time.perf_counter()
    probe_runtime.solve_certificates_prepared(selections[:1])
    probe_compile_seconds = time.perf_counter() - probe_compile_started
    probe_started = time.perf_counter()
    probe_summaries, _ = probe_runtime.solve_certificates_prepared(selections)
    probe_seconds = time.perf_counter() - probe_started
    probe_bounds = tuple(
        _valid_summary_lower_bound(summary) for summary in probe_summaries
    )

    event_rows = tuple(
        assemble_event_rows(basis, selection.option_indices)
        for selection in selections
    )
    stacked_rows = stack_nodes(event_rows)
    bound_kernel = build_dual_bound_batch_kernel()
    iteration_budgets = tuple(sorted(set(args.boundary_iterations)))
    budget_records: dict[int, dict[str, Any]] = {}
    verified_by_budget: dict[int, np.ndarray] = {}
    active_counts = np.zeros(len(states), dtype=np.int32)
    verifier_compile_started = time.perf_counter()
    verifier_warmup = bound_kernel(
        base,
        stacked_rows,
        runtime_modules.jnp.zeros(
            (len(states), *family.multiplier_shape),
            dtype=base.Q.dtype,
        ),
        probe_runtime.dual_factor,
        probe_runtime.strong_convexity,
    )
    runtime_modules.jax.block_until_ready(verifier_warmup.value)
    verifier_compile_seconds = time.perf_counter() - verifier_compile_started
    active_rows_by_state = tuple(
        fixed_event_row_indices(
            family,
            np.asarray(selection.option_indices),
        )
        for selection in selections
    )
    padded_indices, padded_mask = pack_active_boundary_rows(
        active_rows_by_state
    )
    gram_device = runtime_modules.jnp.asarray(family.gram)
    violation_device = runtime_modules.jnp.asarray(family.violation)
    throughput_source = np.arange(
        args.throughput_lanes,
        dtype=np.int32,
    ) % len(states)
    throughput_indices = padded_indices[throughput_source]
    throughput_mask = padded_mask[throughput_source]
    indices_device = runtime_modules.jnp.asarray(throughput_indices)
    mask_device = runtime_modules.jnp.asarray(throughput_mask)
    throughput_rows = stack_nodes(
        event_rows[int(index)] for index in throughput_source
    )
    source_locations, source_signs = boundary_source_arrays(family)
    source_locations_device = runtime_modules.jnp.asarray(source_locations)
    source_signs_device = runtime_modules.jnp.asarray(source_signs)
    row_multiplier_kernel = build_original_row_multiplier_batch_kernel(
        family.multiplier_shape
    )

    for budget in iteration_budgets:
        boundary_started = time.perf_counter()
        results = []
        multipliers = []
        for active in active_rows_by_state:
            result = solve_boundary_dual(
                family,
                active,
                iterations=budget,
            )
            results.append(result)
            multipliers.append(original_row_multipliers(family, result))
        boundary_seconds = time.perf_counter() - boundary_started
        active_counts = np.asarray(
            [len(result.active_rows) for result in results],
            dtype=np.int32,
        )
        analytic = np.asarray(
            [result.value for result in results],
            dtype=np.float64,
        )
        multiplier_batch = runtime_modules.jnp.asarray(np.stack(multipliers))

        verifier_started = time.perf_counter()
        verified = bound_kernel(
            base,
            stacked_rows,
            multiplier_batch,
            probe_runtime.dual_factor,
            probe_runtime.strong_convexity,
        )
        runtime_modules.jax.block_until_ready(verified.value)
        verifier_seconds = time.perf_counter() - verifier_started
        valid, values, corrections, roundoff = (
            np.asarray(item)
            for item in runtime_modules.jax.device_get(
                (
                    verified.valid,
                    verified.value,
                    verified.correction,
                    verified.roundoff_bound,
                )
            )
        )
        if not np.all(valid):
            raise RuntimeError(
                f"BCFS FP64 verification failed for budget {budget}"
            )
        if np.any(values > analytic + args.soundness_tolerance):
            raise RuntimeError(
                "verified BCFS bound exceeds its condensed dual evaluation"
            )

        batch_kernel = build_boundary_dual_batch_kernel(budget)
        batch_compile_started = time.perf_counter()
        batch_compiled = batch_kernel(
            gram_device,
            violation_device,
            family.unconstrained_value,
            indices_device,
            mask_device,
        )
        row_compiled = row_multiplier_kernel(
            indices_device,
            mask_device,
            batch_compiled.multipliers,
            source_locations_device,
            source_signs_device,
        )
        batch_verified = bound_kernel(
            base,
            throughput_rows,
            row_compiled,
            probe_runtime.dual_factor,
            probe_runtime.strong_convexity,
        )
        runtime_modules.jax.block_until_ready(batch_verified.value)
        batch_compile_seconds = time.perf_counter() - batch_compile_started
        batch_values = np.asarray(
            runtime_modules.jax.device_get(batch_compiled.value)
        )
        np.testing.assert_allclose(
            batch_values,
            analytic[throughput_source],
            rtol=1e-10,
            atol=1e-8,
        )

        batch_kernel_samples = []
        batch_end_to_end_samples = []
        for _ in range(args.throughput_repetitions):
            batch_started = time.perf_counter()
            batched = batch_kernel(
                gram_device,
                violation_device,
                family.unconstrained_value,
                indices_device,
                mask_device,
            )
            runtime_modules.jax.block_until_ready(batched.value)
            batch_kernel_samples.append(time.perf_counter() - batch_started)

            end_to_end_started = time.perf_counter()
            batched = batch_kernel(
                gram_device,
                violation_device,
                family.unconstrained_value,
                indices_device,
                mask_device,
            )
            row_multipliers = row_multiplier_kernel(
                indices_device,
                mask_device,
                batched.multipliers,
                source_locations_device,
                source_signs_device,
            )
            batch_check = bound_kernel(
                base,
                throughput_rows,
                row_multipliers,
                probe_runtime.dual_factor,
                probe_runtime.strong_convexity,
            )
            runtime_modules.jax.block_until_ready(batch_check.value)
            batch_end_to_end_samples.append(
                time.perf_counter() - end_to_end_started
            )
        batch_kernel_median = float(np.median(batch_kernel_samples))
        batch_end_to_end_median = float(
            np.median(batch_end_to_end_samples)
        )
        verified_by_budget[budget] = values
        budget_records[budget] = {
            "boundary_cpu_seconds": boundary_seconds,
            "verifier_warm_seconds": verifier_seconds,
            "batch_compile_seconds_excluded": batch_compile_seconds,
            "batch_kernel_warm_seconds_median": batch_kernel_median,
            "batch_end_to_end_warm_seconds_median": (
                batch_end_to_end_median
            ),
            "batch_end_to_end_nodes_per_second": (
                args.throughput_lanes / batch_end_to_end_median
            ),
            "batch_end_to_end_probe_speedup": (
                (args.throughput_lanes / batch_end_to_end_median)
                / (len(states) / probe_seconds)
            ),
            "verified_min": float(np.min(values)),
            "verified_median": float(np.median(values)),
            "verified_max": float(np.max(values)),
            "median_correction": float(np.median(corrections)),
            "median_roundoff_bound": float(np.median(roundoff)),
        }

    strongest_budget = max(iteration_budgets)
    strongest = verified_by_budget[strongest_budget]
    replay_records = []
    for item in replay:
        index = state_index[item.state.allowed_masks]
        probe_raw = probe_bounds[index]
        bcfs_raw = float(strongest[index])
        probe_full = (
            None
            if probe_raw is None
            else float(probe_raw + objective_offset)
        )
        bcfs_full = float(bcfs_raw + objective_offset)
        replay_records.append(
            {
                "depth": item.depth,
                "allowed_masks": list(item.state.allowed_masks),
                "singleton_event_groups": sum(
                    mask.bit_count() == 1
                    for mask in item.state.allowed_masks[
                        :model.event_group_count
                    ]
                ),
                "active_boundary_rows": int(active_counts[index]),
                "probe_raw": _number(probe_raw),
                "probe_full": _number(probe_full),
                "bcfs_raw": bcfs_raw,
                "bcfs_full": bcfs_full,
                "bcfs_to_probe_ratio": (
                    None
                    if probe_full is None or probe_full <= 1e-12
                    else bcfs_full / probe_full
                ),
                "budget_values_raw": {
                    str(budget): float(verified_by_budget[budget][index])
                    for budget in iteration_budgets
                },
            }
        )

    unary_bcfs: list[list[float]] = [
        [math.inf] * len(model.options[group])
        for group in range(model.event_group_count)
    ]
    unary_probe: list[list[float | None]] = [
        [None] * len(model.options[group])
        for group in range(model.event_group_count)
    ]
    unary_records = []
    for group, option, state in unary_states:
        index = state_index[state.allowed_masks]
        bcfs_value = float(strongest[index])
        probe_value = probe_bounds[index]
        unary_bcfs[group][option] = bcfs_value
        if probe_value is not None:
            unary_probe[group][option] = float(probe_value)
        unary_records.append(
            {
                "group": group,
                "event": model.event_order[group],
                "option": option,
                "active_boundary_rows": int(active_counts[index]),
                "bcfs_raw": bcfs_value,
                "probe_raw": _number(probe_value),
            }
        )
    unary_bcfs_root_raw = aggregate_unary_bounds(
        unary_bcfs,
        root.allowed_masks,
    )
    root_probe_raw = probe_bounds[state_index[root.allowed_masks]]
    unary_probe_filled: list[list[float]] = []
    unary_probe_complete = root_probe_raw is not None
    for group, bounds in enumerate(unary_probe):
        filled = []
        for option, value in enumerate(bounds):
            if not root.allowed_masks[group] & (1 << option):
                filled.append(math.inf)
            elif value is not None:
                filled.append(value)
            elif root_probe_raw is not None:
                filled.append(float(root_probe_raw))
            else:
                unary_probe_complete = False
                filled.append(-math.inf)
        unary_probe_filled.append(filled)
    unary_probe_root_raw = (
        aggregate_unary_bounds(unary_probe_filled, root.allowed_masks)
        if unary_probe_complete
        else None
    )

    comparable_ratios = [
        record["bcfs_to_probe_ratio"]
        for record in replay_records
        if record["bcfs_to_probe_ratio"] is not None
        and record["singleton_event_groups"] > 0
    ]
    return {
        "schema_version": "exact-stl-bcfs-diagnostic-v1",
        "scene": args.scene,
        "horizon": args.T,
        "seed": args.seed,
        "backend": args.requested_backend,
        "device": str(runtime_modules.jax.devices()[0]),
        "task_complexity": complexity,
        "objective_offset": objective_offset,
        "event_row_count": len(family.sources),
        "gram_shape": list(family.gram.shape),
        "gram_memory_bytes": int(family.gram.nbytes),
        "gram_solve_residual_relative": family.solve_residual_relative,
        "gram_build_seconds_reference": gram_build_seconds,
        "probe_compile_seconds_excluded": probe_compile_seconds,
        "verifier_compile_seconds_excluded": verifier_compile_seconds,
        "probe_warm_seconds": probe_seconds,
        "probe_iterations": args.probe_iterations,
        "state_count": len(states),
        "throughput_replay_lanes": args.throughput_lanes,
        "throughput_timing_scope": (
            "prepared_device_boundary_scatter_fp64_verifier"
        ),
        "throughput_inputs_device_resident": True,
        "throughput_host_selection_transfer_included": False,
        "throughput_event_row_assembly_included": False,
        "logical_replay_count": len(replay),
        "logical_replay_is_exact_solver_frontier": False,
        "logical_replay_records": replay_records,
        "boundary_iteration_budgets": list(iteration_budgets),
        "boundary_budget_records": {
            str(key): value for key, value in budget_records.items()
        },
        "strongest_boundary_budget": strongest_budget,
        "singleton_ratio_count": len(comparable_ratios),
        "singleton_bcfs_to_probe_ratio_min": (
            None if not comparable_ratios else min(comparable_ratios)
        ),
        "singleton_bcfs_to_probe_ratio_median": (
            None
            if not comparable_ratios
            else float(np.median(comparable_ratios))
        ),
        "singleton_bcfs_to_probe_ratio_max": (
            None if not comparable_ratios else max(comparable_ratios)
        ),
        "unary_records": unary_records,
        "unary_bcfs_root_raw": unary_bcfs_root_raw,
        "unary_bcfs_root_full": unary_bcfs_root_raw + objective_offset,
        "unary_probe_root_raw": unary_probe_root_raw,
        "unary_probe_root_full": (
            None
            if unary_probe_root_raw is None
            else unary_probe_root_raw + objective_offset
        ),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = handle.name
            json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose BCFS event-only lower-bound strength"
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--scene", default="weaving_patrol")
    parser.add_argument("--T", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--requested-backend",
        choices=("cpu", "cuda"),
        required=True,
    )
    parser.add_argument("--probe-iterations", type=int, default=200)
    parser.add_argument("--device-batch-size", type=int, default=16)
    parser.add_argument("--replay-nodes", type=int, default=64)
    parser.add_argument("--throughput-repetitions", type=int, default=10)
    parser.add_argument("--throughput-lanes", type=int, default=1024)
    parser.add_argument(
        "--boundary-iterations",
        type=int,
        nargs="+",
        default=(0, 16, 64, 256),
    )
    parser.add_argument("--gram-residual-tolerance", type=float, default=1e-10)
    parser.add_argument("--soundness-tolerance", type=float, default=1e-8)
    args = parser.parse_args(argv)
    if (
        args.T <= 0
        or args.probe_iterations <= 0
        or args.device_batch_size <= 0
        or args.replay_nodes <= 0
        or args.throughput_repetitions <= 0
        or args.throughput_lanes <= 0
    ):
        parser.error("horizon, probe, batch, and replay sizes must be positive")
    if any(value < 0 for value in args.boundary_iterations):
        parser.error("boundary iteration budgets must be nonnegative")
    if not args.boundary_iterations:
        parser.error("at least one boundary iteration budget is required")
    if args.gram_residual_tolerance <= 0.0 or args.soundness_tolerance < 0.0:
        parser.error("diagnostic tolerances are invalid")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_diagnostic(args)
    _write_json(args.output_json, result)
    print(
        json.dumps(
            {
                "scene": result["scene"],
                "event_row_count": result["event_row_count"],
                "logical_replay_count": result["logical_replay_count"],
                "singleton_ratio_median": (
                    result["singleton_bcfs_to_probe_ratio_median"]
                ),
                "unary_bcfs_root_full": result["unary_bcfs_root_full"],
                "unary_probe_root_full": result["unary_probe_root_full"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
