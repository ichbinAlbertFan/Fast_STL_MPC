"""CLI evidence driver for compressed local STL segment bounds."""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import replace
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
)
from primal_dual_ilqr.stl_segment_bound import (  # noqa: E402
    _bits,
    _build_batch_runtimes,
    _build_dynamic_probe_batch_kernel,
    _factor_tables,
    _path_class_ids,
    _root_state,
    _solve_classes,
    _tracking_stage_offsets,
    _two_best_chain_dynamic_program,
    _validate_path_with_osqp,
    build_segment_catalog,
    event_transition_chain,
)
from primal_dual_ilqr.stl_theory import build_event_domain_model  # noqa: E402


def _worker_arguments(args: argparse.Namespace) -> argparse.Namespace:
    values = [
        "--output-json", "/dev/null",
        "--suite-id", "segment-bound-diagnostic",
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
        "--probe-iterations", str(args.cheap_iterations),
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
    task, base, solver_config, _, objective_offset, complexity = _build_problem(
        _worker_arguments(args),
        runtime_modules,
    )
    scene_builders = __import__(
        "experiments.maps_rss_complex",
        fromlist=["SCENE_BUILDERS"],
    ).SCENE_BUILDERS
    _, _, goal, _, _ = scene_builders[args.scene](args.T, args.seed)
    stage_offsets = _tracking_stage_offsets(
        base,
        np.asarray(goal, dtype=np.float64),
    )
    offset_error = abs(float(np.sum(stage_offsets)) - objective_offset)
    if offset_error > 1e-10 * max(1.0, abs(objective_offset)):
        raise RuntimeError("recovered tracking constants do not match the worker")

    model = build_event_domain_model(
        task,
        base=base,
        event_reachability=args.event_reachability,
    )
    state = _root_state(task, base, model)
    chain = event_transition_chain(task, model)

    catalog_started = time.perf_counter()
    problems, use_counts, factor_maps = build_segment_catalog(
        task,
        base,
        model,
        state,
        chain,
        stage_offsets,
        duration_bucket_size=args.duration_bucket_size,
    )
    catalog_seconds = time.perf_counter() - catalog_started

    runtime_started = time.perf_counter()
    runtimes, class_to_runtime = _build_batch_runtimes(
        problems,
        rho=solver_config.rho,
    )
    runtime_seconds = time.perf_counter() - runtime_started
    probe_kernel = _build_dynamic_probe_batch_kernel(
        replace(
            solver_config.maps,
            max_iterations=max(
                args.cheap_iterations,
                args.refine_iterations,
            ),
        ),
        certificate_warmup=solver_config.certificate_warmup,
        certificate_frequency=solver_config.certificate_frequency,
        eps_infeas=solver_config.eps_infeas,
    )
    bound_kernel = build_dual_bound_batch_kernel()

    cheap_started = time.perf_counter()
    bounds, cheap_records, cheap_counters = _solve_classes(
        problems,
        problems=problems,
        runtimes=runtimes,
        class_to_runtime=class_to_runtime,
        probe_kernel=probe_kernel,
        bound_kernel=bound_kernel,
        rho=solver_config.rho,
        iterations=args.cheap_iterations,
        batch_size=args.device_batch_size,
    )
    cheap_seconds = time.perf_counter() - cheap_started
    domains = [_bits(state.allowed_masks[group]) for group in chain]

    def run_dp() -> tuple[float, tuple[int, ...], float, float]:
        start_table, transition_tables, terminal_table = _factor_tables(
            factor_maps,
            bounds,
        )
        return _two_best_chain_dynamic_program(
            domains,
            start_table,
            transition_tables,
            terminal_table,
        )

    cheap_bound, cheap_path, cheap_second, cheap_margin = run_dp()
    refined_classes: set[str] = set()
    refinement_records: list[dict[str, Any]] = []
    refinement_seconds = 0.0
    for round_index in range(args.refine_rounds):
        before, path, second, margin = run_dp()
        critical = set(_path_class_ids(path, factor_maps)) - refined_classes
        if not critical:
            break
        round_started = time.perf_counter()
        refined, records, counters = _solve_classes(
            critical,
            problems=problems,
            runtimes=runtimes,
            class_to_runtime=class_to_runtime,
            probe_kernel=probe_kernel,
            bound_kernel=bound_kernel,
            rho=solver_config.rho,
            iterations=args.refine_iterations,
            batch_size=args.device_batch_size,
        )
        for class_id, value in refined.items():
            bounds[class_id] = max(bounds[class_id], value)
        refined_classes.update(critical)
        elapsed = time.perf_counter() - round_started
        refinement_seconds += elapsed
        after, after_path, after_second, after_margin = run_dp()
        refinement_records.append(
            {
                "round": round_index,
                "critical_class_count": len(critical),
                "critical_classes": sorted(critical),
                "bound_before": before,
                "bound_after": after,
                "path_before": list(path),
                "path_after": list(after_path),
                "second_before": second,
                "second_after": after_second,
                "margin_before": margin,
                "margin_after": after_margin,
                "solve_seconds": elapsed,
                "counters": counters,
                "class_records": records,
            }
        )

    final_bound, final_path, final_second, final_margin = run_dp()
    path_offsets = sum(
        problems[class_id].offset
        for class_id in _path_class_ids(final_path, factor_maps)
    )
    partition_error = abs(path_offsets - objective_offset)
    if partition_error > 1e-10 * max(1.0, abs(objective_offset)):
        raise RuntimeError("segment path constants do not partition the objective")
    if (
        args.incumbent is not None
        and final_bound > args.incumbent + args.soundness_tolerance
    ):
        raise RuntimeError("segment lower bound exceeds the supplied incumbent")

    strengthened = (
        final_bound
        if args.current_lower_bound is None
        else max(args.current_lower_bound, final_bound)
    )
    osqp_validation = (
        _validate_path_with_osqp(
            final_path,
            factor_maps,
            problems,
            bounds,
            tolerance=args.osqp_validation_tolerance,
        )
        if args.validate_osqp_path
        else None
    )
    duration_histogram = collections.Counter(
        f"{problem.kind}:{problem.duration}" for problem in problems.values()
    )
    padded_horizon_histogram = collections.Counter(
        f"{problem.kind}:{problem.padded_horizon}"
        for problem in problems.values()
    )
    class_kind_counts = collections.Counter(
        problem.kind for problem in problems.values()
    )
    compiled_shapes = {
        (
            tuple(runtime.base.Q.shape),
            tuple(runtime.base.R.shape),
            tuple(problems[runtime.class_ids[0]].rows.C.shape),
            tuple(problems[runtime.class_ids[0]].rows.D.shape),
        )
        for runtime in runtimes.values()
    }
    class_records = {
        class_id: {
            "kind": problem.kind,
            "duration": problem.duration,
            "padded_horizon": problem.padded_horizon,
            "raw_use_count": use_counts[class_id],
            "offset": problem.offset,
            "bound": (
                None if math.isinf(bounds[class_id]) else bounds[class_id]
            ),
            "infeasible": math.isinf(bounds[class_id]),
            "refined": class_id in refined_classes,
            "base_fingerprint": problem.base_fingerprint,
            "row_fingerprint": problem.row_fingerprint,
            "example": problem.example,
            "cheap_solve": cheap_records[class_id],
        }
        for class_id, problem in sorted(problems.items())
    }
    return {
        "schema_version": "exact-stl-segment-bound-diagnostic-v1",
        "scene": args.scene,
        "horizon": args.T,
        "seed": args.seed,
        "backend": args.requested_backend,
        "device": str(runtime_modules.jax.devices()[0]),
        "cheap_iterations": args.cheap_iterations,
        "refine_iterations": args.refine_iterations,
        "refine_rounds_requested": args.refine_rounds,
        "duration_bucket_size": args.duration_bucket_size,
        "event_reachability": args.event_reachability,
        "task_complexity": complexity,
        "event_order": list(model.event_order),
        "chain": [model.event_order[group] for group in chain],
        "root_domain_sizes": [
            state.allowed_masks[group].bit_count() for group in chain
        ],
        "raw_factor_count": factor_maps.raw_factor_count,
        "raw_transition_pair_count": factor_maps.raw_transition_pair_count,
        "logical_conflicts": factor_maps.logical_conflicts,
        "segment_class_count": len(problems),
        "transition_class_count": class_kind_counts["transition"],
        "class_kind_counts": dict(sorted(class_kind_counts.items())),
        "compression_ratio": factor_maps.raw_factor_count / len(problems),
        "runtime_group_count": len(runtimes),
        "compiled_shape_count": len(compiled_shapes),
        "duration_histogram": dict(sorted(duration_histogram.items())),
        "padded_horizon_histogram": dict(
            sorted(padded_horizon_histogram.items())
        ),
        "objective_offset": objective_offset,
        "recovered_offset_error": offset_error,
        "path_cost_partition_error": partition_error,
        "cheap_bound": cheap_bound,
        "cheap_second_path_bound": cheap_second,
        "cheap_second_path_margin": cheap_margin,
        "cheap_minimizing_option_path": list(cheap_path),
        "final_segment_bound": final_bound,
        "final_second_path_bound": final_second,
        "final_second_path_margin": final_margin,
        "final_minimizing_option_path": list(final_path),
        "final_minimizing_assignments": [
            repr(model.options[group][option])
            for group, option in zip(chain, final_path)
        ],
        "refined_class_count": len(refined_classes),
        "refinement_rounds": refinement_records,
        "current_lower_bound": args.current_lower_bound,
        "strengthened_lower_bound": strengthened,
        "incumbent": args.incumbent,
        "osqp_path_validation": osqp_validation,
        "cheap_counters": cheap_counters,
        "class_records": class_records,
        "timing": {
            "catalog_seconds": catalog_seconds,
            "runtime_build_seconds": runtime_seconds,
            "cheap_solve_seconds": cheap_seconds,
            "refinement_seconds": refinement_seconds,
            "total_seconds": time.perf_counter() - started,
        },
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
        description="Diagnose compressed certified local-segment STL bounds"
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
    parser.add_argument("--cheap-iterations", type=int, default=200)
    parser.add_argument("--refine-iterations", type=int, default=2000)
    parser.add_argument("--refine-rounds", type=int, default=2)
    parser.add_argument("--device-batch-size", type=int, default=16)
    parser.add_argument("--duration-bucket-size", type=int, default=4)
    parser.add_argument("--incumbent", type=float)
    parser.add_argument("--current-lower-bound", type=float)
    parser.add_argument("--soundness-tolerance", type=float, default=1e-4)
    parser.add_argument(
        "--validate-osqp-path",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--osqp-validation-tolerance",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--event-reachability",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)
    positive = (
        args.T,
        args.cheap_iterations,
        args.refine_iterations,
        args.device_batch_size,
        args.duration_bucket_size,
    )
    if any(value <= 0 for value in positive):
        parser.error("horizon, iteration counts, and batch size must be positive")
    if args.refine_rounds < 0:
        parser.error("--refine-rounds must be nonnegative")
    if args.soundness_tolerance < 0.0:
        parser.error("--soundness-tolerance must be nonnegative")
    if args.osqp_validation_tolerance < 0.0:
        parser.error("--osqp-validation-tolerance must be nonnegative")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_diagnostic(args)
    _write_json(args.output_json, result)
    print(
        json.dumps(
            {
                "scene": result["scene"],
                "raw_factor_count": result["raw_factor_count"],
                "segment_class_count": result["segment_class_count"],
                "transition_class_count": result["transition_class_count"],
                "compression_ratio": result["compression_ratio"],
                "cheap_bound": result["cheap_bound"],
                "final_segment_bound": result["final_segment_bound"],
                "strengthened_lower_bound": result["strengthened_lower_bound"],
                "total_seconds": result["timing"]["total_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
