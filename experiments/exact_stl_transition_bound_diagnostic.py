"""Verified transition-factor lower bound diagnostic for exact STL search.

The current solver prices unresolved event obligations independently.  This
diagnostic instead partitions the quadratic objective across a chain of event
factors, prices every adjacent option pair with the existing FP64 QP
certificate path, and minimizes the resulting factor sum by dynamic
programming.  It deliberately stays outside the solver until the bound passes
the complex-scene evidence gate.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass, replace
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
from experiments.exact_stl_root_bound_diagnostic import (  # noqa: E402
    _compute_offset_share,
    _partition_base,
)
from primal_dual_ilqr.maps_rss import MapsStatus  # noqa: E402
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
    _event_transition_chain,
    _summary_is_certified_infeasible,
    _transition_stage_weights,
    _valid_summary_lower_bound,
)


@dataclass(frozen=True)
class FactorSpec:
    name: str
    scope: tuple[int, ...]


def _bits(mask: int) -> tuple[int, ...]:
    return tuple(index for index in range(mask.bit_length()) if mask & (1 << index))


def _chain_factors(chain: Sequence[int]) -> tuple[FactorSpec, ...]:
    factors = [FactorSpec("start", (chain[0],))]
    factors.extend(
        FactorSpec(f"transition:{left}->{right}", (left, right))
        for left, right in zip(chain[:-1], chain[1:])
    )
    factors.append(FactorSpec("terminal", (chain[-1],)))
    return tuple(factors)


_event_chain = _event_transition_chain
_factor_stage_weights = _transition_stage_weights


def _chain_dynamic_program(
    domains: Sequence[Sequence[int]],
    start_cost: Mapping[int, float],
    transition_costs: Sequence[Mapping[tuple[int, int], float]],
    terminal_cost: Mapping[int, float],
) -> tuple[float, tuple[int, ...]]:
    """Minimize a chain factor table and return its option assignment."""
    if not domains or len(transition_costs) != len(domains) - 1:
        raise ValueError("chain tables do not match the domain count")
    values = {option: float(start_cost[option]) for option in domains[0]}
    parents: list[dict[int, int]] = []
    for next_domain, table in zip(domains[1:], transition_costs):
        next_values: dict[int, float] = {}
        next_parents: dict[int, int] = {}
        for right in next_domain:
            candidates = [
                (left_value + float(table[left, right]), left)
                for left, left_value in values.items()
            ]
            value, left = min(candidates)
            next_values[right] = value
            next_parents[right] = left
        values = next_values
        parents.append(next_parents)
    value, final_option = min(
        (prefix + float(terminal_cost[option]), option)
        for option, prefix in values.items()
    )
    path = [final_option]
    for parent in reversed(parents):
        path.append(parent[path[-1]])
    path.reverse()
    return float(value), tuple(path)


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


def _factor_selections(
    task: EventGraphTask,
    prepared_rows,
    model: EventDomainModel,
    state: PartialAssignment,
    spec: FactorSpec,
) -> tuple[
    WitnessNodeSelection,
    tuple[tuple[tuple[int, ...], WitnessNodeSelection], ...],
    tuple[tuple[int, ...], ...],
]:
    root_selection = normalize_witness_state_selection(
        task, prepared_rows, model, state, probe_id=0
    )
    valid: list[tuple[tuple[int, ...], WitnessNodeSelection]] = []
    conflicts: list[tuple[int, ...]] = []
    domains = [_bits(state.allowed_masks[group]) for group in spec.scope]
    for probe_id, options in enumerate(itertools.product(*domains), start=1):
        masks = list(state.allowed_masks)
        for group, option in zip(spec.scope, options):
            masks[group] = 1 << option
        propagated = propagate_domains(
            model,
            PartialAssignment(tuple(masks)),
        )
        if propagated.conflict:
            conflicts.append(tuple(options))
            continue
        valid.append(
            (
                tuple(options),
                normalize_witness_state_selection(
                    task,
                    prepared_rows,
                    model,
                    propagated.state,
                    probe_id=probe_id,
                ),
            )
        )
    return root_selection, tuple(valid), tuple(conflicts)


def _summary_category(summary) -> str:
    if _summary_is_certified_infeasible(summary):
        return "certified_infeasible"
    if summary.status == MapsStatus.QP_CONVERGED:
        return "converged"
    if summary.status == MapsStatus.MAX_ITER:
        return "max_iter"
    return "other"


def _solve_factor(
    *,
    base,
    task: EventGraphTask,
    basis,
    prepared_rows,
    solver_config,
    root_selection: WitnessNodeSelection,
    valid_selections: Sequence[tuple[tuple[int, ...], WitnessNodeSelection]],
    conflicts: Sequence[tuple[int, ...]],
    offset: float,
) -> tuple[dict[tuple[int, ...], float], dict[str, Any]]:
    counters: dict[str, int] = collections.defaultdict(int)
    timings = _TimingAccumulator()
    build_started = time.perf_counter()
    runtime = _ProbeRuntime(
        base,
        task,
        basis,
        solver_config,
        counters,
        timings,
        prepared_rows=prepared_rows,
    )
    build_seconds = time.perf_counter() - build_started
    selections = (root_selection,) + tuple(item[1] for item in valid_selections)
    solve_started = time.perf_counter()
    summaries, _ = runtime.solve_certificates_prepared(selections)
    solve_seconds = time.perf_counter() - solve_started

    root_summary = summaries[0]
    root_raw = _valid_summary_lower_bound(root_summary)
    if _summary_is_certified_infeasible(root_summary):
        raise RuntimeError("a factor root relaxation is certified infeasible")
    if root_raw is None:
        raise RuntimeError(
            "a factor root relaxation has no verified lower bound; "
            "increase --probe-iterations before using this diagnostic"
        )

    table = {tuple(options): math.inf for options in conflicts}
    status_counts: dict[str, int] = collections.defaultdict(int)
    substituted = 0
    for (options, _), summary in zip(valid_selections, summaries[1:]):
        status_counts[_summary_category(summary)] += 1
        if _summary_is_certified_infeasible(summary):
            table[options] = math.inf
            continue
        lower = _valid_summary_lower_bound(summary)
        if lower is None:
            lower = root_raw
            substituted += 1
        table[options] = float(lower + offset)
    finite = [value for value in table.values() if math.isfinite(value)]
    return table, {
        "root_lower_bound": float(root_raw + offset),
        "combination_count": len(table),
        "solved_lanes": len(valid_selections),
        "logical_conflicts": len(conflicts),
        "substituted_lanes": substituted,
        "finite_min": min(finite) if finite else None,
        "finite_max": max(finite) if finite else None,
        "status_counts": dict(status_counts),
        "runtime_counters": dict(counters),
        "build_seconds": build_seconds,
        "solve_seconds": solve_seconds,
    }


def _worker_arguments(args: argparse.Namespace) -> argparse.Namespace:
    values = [
        "--output-json", "/dev/null",
        "--suite-id", "transition-bound-diagnostic",
        "--job-id", f"{args.scene}-t{args.T}-s{args.seed}",
        "--requested-backend", args.requested_backend,
        "--timing-mode", "warm",
        "--repetitions", "1",
        "--scene", args.scene,
        "--T", str(args.T),
        "--seed", str(args.seed),
        "--page-size", str(args.device_batch_size),
        "--frontier-wave-size", str(args.device_batch_size),
        "--device-batch-size", str(args.device_batch_size),
        "--child-admission-budget", "4",
        "--max-nodes", "64",
        "--probe-iterations", str(args.probe_iterations),
        "--lookahead-groups", "1",
        "--no-mixed-precision-probes",
        "--no-mixed-precision-polish",
        "--no-root-option-bounds",
    ]
    if args.event_reachability:
        values.append("--event-reachability")
    return parse_worker_args(values)


def run_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    runtime_modules = _load_runtime(args.requested_backend)
    worker_args = _worker_arguments(args)
    task, base, solver_config, _, objective_offset, complexity = _build_problem(
        worker_args,
        runtime_modules,
    )
    solver_config = replace(
        solver_config,
        mixed_precision_probes=False,
        mixed_precision_polish=False,
    )
    model = build_event_domain_model(
        task,
        base=base,
        event_reachability=args.event_reachability,
    )
    state = _root_state(task, base, model)
    chain = _event_chain(task, model)
    factors = _chain_factors(chain)
    weights = _factor_stage_weights(
        model,
        state,
        chain,
        task.horizon,
        args.weight_floor,
    )
    if not np.allclose(np.sum(weights, axis=0), 1.0, atol=1e-12):
        raise RuntimeError("factor cost partition does not sum to the objective")

    basis = compile_witness_probe_basis(base, task)
    prepared_rows = prepare_witness_rows(basis, model)
    scene_builders = __import__(
        "experiments.maps_rss_complex",
        fromlist=["SCENE_BUILDERS"],
    ).SCENE_BUILDERS
    _, _, goal, _, _ = scene_builders[args.scene](args.T, args.seed)
    goal = np.asarray(goal, dtype=np.float64)

    factor_tables: list[dict[tuple[int, ...], float]] = []
    factor_records: list[dict[str, Any]] = []
    offset_sum = 0.0
    for factor_index, spec in enumerate(factors):
        factor_base = _partition_base(
            base,
            weights[factor_index],
            weights[factor_index, :-1],
        )
        offset = _compute_offset_share(
            weights[factor_index],
            np.asarray(base.Q),
            goal,
        )
        offset_sum += offset
        root_selection, valid, conflicts = _factor_selections(
            task,
            prepared_rows,
            model,
            state,
            spec,
        )
        table, record = _solve_factor(
            base=factor_base,
            task=task,
            basis=basis,
            prepared_rows=prepared_rows,
            solver_config=solver_config,
            root_selection=root_selection,
            valid_selections=valid,
            conflicts=conflicts,
            offset=offset,
        )
        factor_tables.append(table)
        factor_records.append(
            {
                "name": spec.name,
                "scope": list(spec.scope),
                "scope_names": [model.event_order[group] for group in spec.scope],
                "offset": offset,
                **record,
            }
        )
    if not math.isclose(offset_sum, objective_offset, rel_tol=1e-10, abs_tol=1e-10):
        raise RuntimeError("factor objective offsets do not sum to the full offset")

    domains = [_bits(state.allowed_masks[group]) for group in chain]
    start_table = {key[0]: value for key, value in factor_tables[0].items()}
    terminal_table = {key[0]: value for key, value in factor_tables[-1].items()}
    transition_tables = [
        {tuple(key): value for key, value in table.items()}
        for table in factor_tables[1:-1]
    ]
    transition_bound, path = _chain_dynamic_program(
        domains,
        start_table,
        transition_tables,
        terminal_table,
    )

    current = args.current_lower_bound
    strengthened = (
        transition_bound
        if current is None
        else max(float(current), transition_bound)
    )
    rho = None
    if args.incumbent is not None and current is not None:
        denominator = args.incumbent - current
        rho = (
            0.0
            if denominator <= 0.0
            else (strengthened - current) / denominator
        )
    if (
        args.incumbent is not None
        and transition_bound > args.incumbent + args.soundness_tolerance
    ):
        raise RuntimeError(
            "transition lower bound exceeds the supplied feasible incumbent"
        )

    return {
        "schema_version": "exact-stl-transition-bound-diagnostic-v1",
        "scene": args.scene,
        "horizon": args.T,
        "seed": args.seed,
        "backend": args.requested_backend,
        "device": str(runtime_modules.jax.devices()[0]),
        "probe_iterations": args.probe_iterations,
        "device_batch_size": args.device_batch_size,
        "weight_floor": args.weight_floor,
        "event_reachability": args.event_reachability,
        "task_complexity": complexity,
        "event_order": list(model.event_order),
        "chain": [model.event_order[group] for group in chain],
        "root_domain_sizes": [
            state.allowed_masks[group].bit_count() for group in chain
        ],
        "event_reachability_incompatibilities": (
            model.event_reachability_incompatibilities
        ),
        "objective_offset": objective_offset,
        "factor_offset_sum": offset_sum,
        "cost_partition_error": float(
            np.max(np.abs(np.sum(weights, axis=0) - 1.0))
        ),
        "factor_records": factor_records,
        "transition_lower_bound": transition_bound,
        "current_lower_bound": current,
        "strengthened_lower_bound": strengthened,
        "incumbent": args.incumbent,
        "closed_gap_fraction": rho,
        "minimizing_option_path": list(path),
        "minimizing_assignments": [
            repr(model.options[group][option])
            for group, option in zip(chain, path)
        ],
        "total_seconds": time.perf_counter() - started,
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
        description="Diagnose verified adjacent-event transition lower bounds"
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
    parser.add_argument("--probe-iterations", type=int, default=2000)
    parser.add_argument("--device-batch-size", type=int, default=16)
    parser.add_argument("--weight-floor", type=float, default=0.01)
    parser.add_argument("--incumbent", type=float)
    parser.add_argument("--current-lower-bound", type=float)
    parser.add_argument("--soundness-tolerance", type=float, default=1e-4)
    parser.add_argument(
        "--event-reachability",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)
    if args.T <= 0 or args.probe_iterations <= 0 or args.device_batch_size <= 0:
        parser.error("horizon, iteration count, and batch size must be positive")
    if args.soundness_tolerance < 0.0:
        parser.error("--soundness-tolerance must be nonnegative")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_diagnostic(args)
    _write_json(args.output_json, result)
    print(
        json.dumps(
            {
                "scene": result["scene"],
                "transition_lower_bound": result["transition_lower_bound"],
                "current_lower_bound": result["current_lower_bound"],
                "strengthened_lower_bound": result["strengthened_lower_bound"],
                "incumbent": result["incumbent"],
                "closed_gap_fraction": result["closed_gap_fraction"],
                "total_seconds": result["total_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
