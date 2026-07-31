"""Independent diagnostic for duration-shared parametric LQR segment bounds."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exact_stl_benchmark_worker import (  # noqa: E402
    _build_problem,
    _load_runtime,
)
from experiments.exact_stl_segment_bound_diagnostic import (  # noqa: E402
    _worker_arguments,
    _write_json,
)
from primal_dual_ilqr.osqp_reference import solve_osqp_node  # noqa: E402
from primal_dual_ilqr.maps_rss import (  # noqa: E402
    build_dual_bound_batch_kernel,
    stack_nodes,
)
from primal_dual_ilqr.stl_parametric_lqr_bound import (  # noqa: E402
    build_parametric_segment_bounds,
)
from primal_dual_ilqr.stl_segment_bound import (  # noqa: E402
    _evaluate_segment_factors,
    _build_batch_runtimes,
    _root_state,
    _segment_path_class_ids,
    _tracking_stage_offsets,
    build_analytic_segment_bounds,
    build_segment_catalog,
    build_star_subset_catalog,
    event_star_subset_structure,
    event_transition_chain,
)
from primal_dual_ilqr.stl_theory import build_event_domain_model  # noqa: E402


def _verify_parametric_bounds(
    problems,
    parametric,
    runtimes,
    class_to_runtime,
    bound_kernel,
    *,
    batch_size: int,
):
    by_runtime = {}
    for class_id in sorted(problems):
        by_runtime.setdefault(class_to_runtime[class_id], []).append(class_id)
    bounds = {}
    records = {}
    class_lanes = 0
    device_lanes = 0
    for runtime_id, selected in sorted(by_runtime.items()):
        runtime = runtimes[runtime_id]
        page_size = min(batch_size, len(runtime.class_ids))
        for start in range(0, len(selected), page_size):
            page_ids = selected[start:start + page_size]
            padded_ids = page_ids + [page_ids[-1]] * (
                page_size - len(page_ids)
            )
            rows = stack_nodes(
                problems[class_id].rows for class_id in padded_ids
            )
            multipliers = jnp.asarray(
                np.stack(
                    [
                        parametric.row_multipliers[class_id]
                        for class_id in padded_ids
                    ]
                )
            )
            verified = bound_kernel(
                runtime.base,
                rows,
                multipliers,
                runtime.dual_factor,
                runtime.strong_convexity,
            )
            valid, raw, roundoff, correction = (
                np.asarray(item)
                for item in jax.device_get(
                    (
                        verified.valid,
                        verified.value,
                        verified.roundoff_bound,
                        verified.correction,
                    )
                )
            )
            for lane, class_id in enumerate(page_ids):
                problem = problems[class_id]
                bound = (
                    max(0.0, float(raw[lane]) + problem.offset)
                    if bool(valid[lane])
                    else 0.0
                )
                bounds[class_id] = bound
                records[class_id] = {
                    "valid": bool(valid[lane]),
                    "bound": bound,
                    "predicted_bound": parametric.bounds[class_id],
                    "roundoff_bound": float(roundoff[lane]),
                    "stationarity_correction": float(correction[lane]),
                }
                class_lanes += 1
            device_lanes += page_size
    return bounds, records, {
        "class_lanes": class_lanes,
        "device_lanes": device_lanes,
        "valid_lanes": sum(record["valid"] for record in records.values()),
    }


def run_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    runtime = _load_runtime(args.requested_backend)
    task, base, solver_config, _, objective_offset, complexity = _build_problem(
        _worker_arguments(args),
        runtime,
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
    model = build_event_domain_model(
        task,
        base=base,
        event_reachability=args.event_reachability,
    )
    state = _root_state(task, base, model)

    catalog_started = time.perf_counter()
    try:
        chain = event_transition_chain(task, model)
    except ValueError:
        obligations, finish = event_star_subset_structure(task, model)
        problems, use_counts, factor_maps = build_star_subset_catalog(
            task,
            base,
            model,
            state,
            obligations,
            finish,
            stage_offsets,
            duration_bucket_size=args.duration_bucket_size,
        )
        graph_kind = "star"
    else:
        problems, use_counts, factor_maps = build_segment_catalog(
            task,
            base,
            model,
            state,
            chain,
            stage_offsets,
            duration_bucket_size=args.duration_bucket_size,
        )
        graph_kind = "chain"
    catalog_seconds = time.perf_counter() - catalog_started

    scalar_started = time.perf_counter()
    scalar_bounds = build_analytic_segment_bounds(problems)
    scalar = _evaluate_segment_factors(
        state,
        factor_maps,
        scalar_bounds,
    )
    scalar_seconds = time.perf_counter() - scalar_started

    parametric_started = time.perf_counter()
    parametric = build_parametric_segment_bounds(problems)
    result = _evaluate_segment_factors(
        state,
        factor_maps,
        parametric.bounds,
    )
    parametric_seconds = time.perf_counter() - parametric_started
    verified_records = None
    verification_counters = None
    runtime_build_seconds = 0.0
    verification_compile_seconds = 0.0
    verification_warm_seconds = 0.0
    evaluated_bounds = parametric.bounds
    if args.verify_time_chain:
        runtime_started = time.perf_counter()
        runtimes, class_to_runtime = _build_batch_runtimes(
            problems,
            rho=solver_config.rho,
        )
        runtime_build_seconds = time.perf_counter() - runtime_started
        bound_kernel = build_dual_bound_batch_kernel()
        verification_started = time.perf_counter()
        verified_bounds, verified_records, verification_counters = (
            _verify_parametric_bounds(
                problems,
                parametric,
                runtimes,
                class_to_runtime,
                bound_kernel,
                batch_size=args.device_batch_size,
            )
        )
        evaluated_bounds = verified_bounds
        verification_compile_seconds = (
            time.perf_counter() - verification_started
        )
        warm_started = time.perf_counter()
        warm_bounds, _, warm_counters = _verify_parametric_bounds(
            problems,
            parametric,
            runtimes,
            class_to_runtime,
            bound_kernel,
            batch_size=args.device_batch_size,
        )
        verification_warm_seconds = time.perf_counter() - warm_started
        verification_counters["warm_class_lanes"] = warm_counters[
            "class_lanes"
        ]
        if any(
            abs(
                warm_bounds[class_id] - evaluated_bounds[class_id]
            )
            > 1e-10
            for class_id in problems
        ):
            raise RuntimeError("warm parametric verification changed a bound")
        result = _evaluate_segment_factors(
            state,
            factor_maps,
            evaluated_bounds,
        )

    if result[0] < scalar[0] - args.soundness_tolerance:
        raise RuntimeError("parametric LQR reduced the scalar bound")
    if (
        args.incumbent is not None
        and result[0] > args.incumbent + args.soundness_tolerance
    ):
        raise RuntimeError("parametric LQR bound exceeds the incumbent")

    class_ids = _segment_path_class_ids(result[1], factor_maps)
    osqp_validation = None
    if args.validate_osqp_path:
        optimum = 0.0
        certified = 0.0
        records = {}
        for class_id in class_ids:
            problem = problems[class_id]
            solved, timing = solve_osqp_node(problem.base, problem.rows)
            local_optimum = float(solved.objective) + problem.offset
            bound = float(evaluated_bounds[class_id])
            if bound > local_optimum + args.osqp_tolerance:
                raise RuntimeError(
                    "parametric class bound exceeds its local OSQP optimum"
                )
            optimum += local_optimum
            certified += bound
            records[class_id] = {
                "bound": bound,
                "local_optimum": local_optimum,
                "slack": local_optimum - bound,
                "setup_ms": timing.setup_ms,
                "solve_ms": timing.solve_ms,
            }
        osqp_validation = {
            "path_bound": certified,
            "path_local_optimum": optimum,
            "slack": optimum - certified,
            "class_records": records,
        }

    return {
        "schema_version": "exact-stl-parametric-lqr-diagnostic-v1",
        "scene": args.scene,
        "horizon": args.T,
        "seed": args.seed,
        "backend": args.requested_backend,
        "graph_kind": graph_kind,
        "task_complexity": complexity,
        "event_order": list(model.event_order),
        "raw_factor_count": factor_maps.raw_factor_count,
        "segment_class_count": len(problems),
        "value_function_count": parametric.value_function_count,
        "compression_ratio": factor_maps.raw_factor_count / len(problems),
        "objective_offset": objective_offset,
        "scalar_analytic_bound": scalar[0],
        "scalar_path": scalar[1],
        "parametric_bound": result[0],
        "predicted_parametric_bound": _evaluate_segment_factors(
            state,
            factor_maps,
            parametric.bounds,
        )[0],
        "parametric_path": result[1],
        "parametric_second_bound": result[2],
        "parametric_margin": result[3],
        "lift_over_scalar": result[0] - scalar[0],
        "box_dual_evaluations": parametric.box_dual_evaluations,
        "verified_class_records": verified_records,
        "verification_counters": verification_counters,
        "class_use_counts": dict(use_counts),
        "osqp_path_validation": osqp_validation,
        "timing": {
            "catalog_seconds": catalog_seconds,
            "scalar_bound_seconds": scalar_seconds,
            "parametric_bound_seconds": parametric_seconds,
            "runtime_build_seconds": runtime_build_seconds,
            "verification_compile_seconds": verification_compile_seconds,
            "verification_warm_seconds": verification_warm_seconds,
            "total_seconds": time.perf_counter() - started,
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose duration-shared parametric LQR segment bounds"
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--scene", default="multi_task_merge")
    parser.add_argument("--T", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--requested-backend",
        choices=("cpu", "cuda"),
        default="cpu",
    )
    parser.add_argument("--duration-bucket-size", type=int, default=4)
    parser.add_argument("--device-batch-size", type=int, default=16)
    parser.add_argument("--cheap-iterations", type=int, default=80)
    parser.add_argument("--incumbent", type=float)
    parser.add_argument("--soundness-tolerance", type=float, default=1e-8)
    parser.add_argument("--osqp-tolerance", type=float, default=1e-6)
    parser.add_argument(
        "--event-reachability",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--validate-osqp-path",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--verify-time-chain",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)
    if (
        args.T <= 0
        or args.duration_bucket_size <= 0
        or args.device_batch_size <= 0
        or args.cheap_iterations <= 0
        or not math.isfinite(args.soundness_tolerance)
        or args.soundness_tolerance < 0.0
        or not math.isfinite(args.osqp_tolerance)
        or args.osqp_tolerance < 0.0
    ):
        parser.error("diagnostic horizon, limits, and tolerances are invalid")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_diagnostic(args)
    _write_json(args.output_json, result)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "scene",
                    "graph_kind",
                    "segment_class_count",
                    "value_function_count",
                    "scalar_analytic_bound",
                    "parametric_bound",
                    "lift_over_scalar",
                    "osqp_path_validation",
                    "timing",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
