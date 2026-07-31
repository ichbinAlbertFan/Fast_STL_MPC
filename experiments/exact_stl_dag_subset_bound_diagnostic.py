"""Independent parametric segment-bound diagnostic for general event DAGs."""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exact_stl_benchmark_worker import (  # noqa: E402
    _build_problem,
    _load_runtime,
)
from experiments.exact_stl_parametric_lqr_diagnostic import (  # noqa: E402
    _verify_parametric_bounds,
)
from experiments.exact_stl_segment_bound_diagnostic import (  # noqa: E402
    _worker_arguments,
    _write_json,
)
from primal_dual_ilqr.maps_rss import (  # noqa: E402
    build_dual_bound_batch_kernel,
)
from primal_dual_ilqr.osqp_reference import solve_osqp_node  # noqa: E402
from primal_dual_ilqr.stl_dag_subset_bound import (  # noqa: E402
    build_dag_subset_catalog,
    dag_path_class_ids,
    dag_subset_dynamic_program,
    event_dag_structure,
)
from primal_dual_ilqr.stl_event_graph import (  # noqa: E402
    compile_witness_probe,
    compile_witness_probe_basis,
)
from primal_dual_ilqr.stl_parametric_lqr_bound import (  # noqa: E402
    build_parametric_segment_bounds,
)
from primal_dual_ilqr.stl_segment_bound import (  # noqa: E402
    _build_batch_runtimes,
    _root_state,
    _tracking_stage_offsets,
)
from primal_dual_ilqr.stl_theory import (  # noqa: E402
    PartialAssignment,
    build_event_domain_model,
    propagate_domains,
)


def _path_osqp_validation(
    path,
    factor_maps,
    problems,
    bounds,
    *,
    tolerance: float,
) -> dict[str, Any]:
    class_ids = dag_path_class_ids(path, factor_maps)
    optimum = 0.0
    certified = 0.0
    records = {}
    for class_id in class_ids:
        problem = problems[class_id]
        solved, timing = solve_osqp_node(problem.base, problem.rows)
        local_optimum = float(solved.objective) + problem.offset
        bound = float(bounds[class_id])
        if bound > local_optimum + tolerance:
            raise RuntimeError(
                "verified DAG factor exceeds its local OSQP optimum"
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
    return {
        "path_bound": certified,
        "path_local_optimum": optimum,
        "slack": optimum - certified,
        "class_records": records,
    }


def _full_leaf_validation(
    task,
    base,
    model,
    state,
    path,
    factor_maps,
    problems,
    *,
    objective_offset: float,
    local_optimum: float,
    tolerance: float,
) -> dict[str, Any] | None:
    masks = list(state.allowed_masks)
    assignments = []
    for group, option in path:
        masks[group] = 1 << option
        assignments.append(model.options[group][option])
    propagation = propagate_domains(model, PartialAssignment(tuple(masks)))
    if propagation.conflict:
        return None
    basis = compile_witness_probe_basis(base, task)
    compiled = compile_witness_probe(
        task,
        basis,
        tuple(assignments),
        probe_id=0,
    )
    solved, timing = solve_osqp_node(base, compiled.rows)
    full_value = float(solved.objective) + objective_offset
    if not math.isfinite(full_value):
        return {
            "finite_full_leaf": False,
            "full_leaf_objective": None,
            "local_optimum_sum": local_optimum,
            "slack": None,
            "setup_ms": timing.setup_ms,
            "solve_ms": timing.solve_ms,
            "path_class_ids": dag_path_class_ids(path, factor_maps),
        }
    if local_optimum > full_value + tolerance:
        raise RuntimeError("DAG local segment sum exceeds its full-leaf QP")
    return {
        "finite_full_leaf": True,
        "full_leaf_objective": full_value,
        "local_optimum_sum": local_optimum,
        "slack": full_value - local_optimum,
        "setup_ms": timing.setup_ms,
        "solve_ms": timing.solve_ms,
        "path_class_ids": dag_path_class_ids(path, factor_maps),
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
    events, predecessor_masks = event_dag_structure(task, model)

    catalog_started = time.perf_counter()
    problems, use_counts, factor_maps = build_dag_subset_catalog(
        task,
        base,
        model,
        state,
        events,
        predecessor_masks,
        stage_offsets,
        duration_bucket_size=args.duration_bucket_size,
    )
    catalog_seconds = time.perf_counter() - catalog_started

    parametric_started = time.perf_counter()
    parametric = build_parametric_segment_bounds(problems)
    predicted = dag_subset_dynamic_program(
        state,
        factor_maps,
        parametric.bounds,
    )
    parametric_seconds = time.perf_counter() - parametric_started

    evaluated_bounds = parametric.bounds
    verified_records = None
    verification_counters = None
    runtime_build_seconds = 0.0
    verification_compile_seconds = 0.0
    verification_warm_seconds = 0.0
    if args.verify_time_chain:
        runtime_started = time.perf_counter()
        runtimes, class_to_runtime = _build_batch_runtimes(
            problems,
            rho=solver_config.rho,
        )
        runtime_build_seconds = time.perf_counter() - runtime_started
        bound_kernel = build_dual_bound_batch_kernel()
        verification_started = time.perf_counter()
        evaluated_bounds, verified_records, verification_counters = (
            _verify_parametric_bounds(
                problems,
                parametric,
                runtimes,
                class_to_runtime,
                bound_kernel,
                batch_size=args.device_batch_size,
            )
        )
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
            abs(warm_bounds[class_id] - evaluated_bounds[class_id]) > 1e-10
            for class_id in problems
        ):
            raise RuntimeError("warm DAG verification changed a class bound")

    result = dag_subset_dynamic_program(
        state,
        factor_maps,
        evaluated_bounds,
    )
    if result[0] > predicted[0] + args.soundness_tolerance:
        raise RuntimeError("verification unexpectedly increased the DAG bound")
    if (
        args.incumbent is not None
        and result[0] > args.incumbent + args.soundness_tolerance
    ):
        raise RuntimeError("DAG subset bound exceeds the incumbent")

    osqp_validation = None
    full_leaf_validation = None
    if args.validate_osqp_path:
        osqp_validation = _path_osqp_validation(
            result[1],
            factor_maps,
            problems,
            evaluated_bounds,
            tolerance=args.osqp_tolerance,
        )
        full_leaf_validation = _full_leaf_validation(
            task,
            base,
            model,
            state,
            result[1],
            factor_maps,
            problems,
            objective_offset=objective_offset,
            local_optimum=osqp_validation["path_local_optimum"],
            tolerance=args.osqp_tolerance,
        )

    kind_counts = collections.Counter(
        problem.kind for problem in problems.values()
    )
    return {
        "schema_version": "exact-stl-general-dag-subset-diagnostic-v1",
        "scene": args.scene,
        "horizon": args.T,
        "seed": args.seed,
        "backend": args.requested_backend,
        "task_complexity": complexity,
        "event_order": list(model.event_order),
        "predecessor_masks": list(predecessor_masks),
        "root_domain_sizes": {
            model.event_order[group]: state.allowed_masks[group].bit_count()
            for group in events
        },
        "raw_factor_count": factor_maps.raw_factor_count,
        "raw_transition_pair_count": factor_maps.raw_transition_pair_count,
        "logical_conflicts": factor_maps.logical_conflicts,
        "segment_class_count": len(problems),
        "class_kind_counts": dict(sorted(kind_counts.items())),
        "zero_interval_class_count": sum(
            problem.duration == 0 for problem in problems.values()
        ),
        "value_function_count": parametric.value_function_count,
        "box_dual_evaluations": parametric.box_dual_evaluations,
        "compression_ratio": factor_maps.raw_factor_count / len(problems),
        "objective_offset": objective_offset,
        "predicted_parametric_bound": predicted[0],
        "verified_parametric_bound": result[0],
        "path": result[1],
        "second_bound": result[2],
        "second_path_margin": result[3],
        "class_use_counts": dict(use_counts),
        "verified_class_records": verified_records,
        "verification_counters": verification_counters,
        "osqp_path_validation": osqp_validation,
        "full_leaf_validation": full_leaf_validation,
        "timing": {
            "catalog_seconds": catalog_seconds,
            "parametric_bound_seconds": parametric_seconds,
            "runtime_build_seconds": runtime_build_seconds,
            "verification_compile_seconds": verification_compile_seconds,
            "verification_warm_seconds": verification_warm_seconds,
            "total_seconds": time.perf_counter() - started,
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose general-DAG parametric segment bounds"
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--scene", default="warehouse_dag")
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
        parser.error("DAG diagnostic limits and tolerances are invalid")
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
                    "horizon",
                    "raw_factor_count",
                    "segment_class_count",
                    "value_function_count",
                    "verified_parametric_bound",
                    "osqp_path_validation",
                    "full_leaf_validation",
                    "timing",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
