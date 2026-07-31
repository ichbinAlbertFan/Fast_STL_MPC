"""Independent chronological subset-DP diagnostic for STL merge stars."""

from __future__ import annotations

import argparse
import collections
from dataclasses import replace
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
from experiments.exact_stl_segment_bound_diagnostic import (  # noqa: E402
    _worker_arguments,
    _write_json,
)
from primal_dual_ilqr.maps_rss import (  # noqa: E402
    build_dual_bound_batch_kernel,
)
from primal_dual_ilqr.osqp_reference import solve_osqp_node  # noqa: E402
from primal_dual_ilqr.stl_segment_bound import (  # noqa: E402
    _build_batch_runtimes,
    _build_dynamic_probe_batch_kernel,
    _root_state,
    _solve_classes,
    _star_path_class_ids,
    _star_subset_dynamic_program,
    _tracking_stage_offsets,
    build_star_subset_catalog,
    event_star_subset_structure,
)
from primal_dual_ilqr.stl_theory import build_event_domain_model  # noqa: E402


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
    model = build_event_domain_model(
        task,
        base=base,
        event_reachability=args.event_reachability,
    )
    state = _root_state(task, base, model)
    obligations, finish = event_star_subset_structure(task, model)

    catalog_started = time.perf_counter()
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
    catalog_seconds = time.perf_counter() - catalog_started
    kind_counts = collections.Counter(
        problem.kind for problem in problems.values()
    )
    result: dict[str, Any] = {
        "schema_version": "exact-stl-star-segment-diagnostic-v1",
        "scene": args.scene,
        "horizon": args.T,
        "seed": args.seed,
        "backend": args.requested_backend,
        "task_complexity": complexity,
        "event_order": list(model.event_order),
        "obligations": [model.event_order[group] for group in obligations],
        "finish": model.event_order[finish],
        "root_domain_sizes": {
            model.event_order[group]: state.allowed_masks[group].bit_count()
            for group in (*obligations, finish)
        },
        "raw_factor_count": factor_maps.raw_factor_count,
        "raw_transition_pair_count": (
            factor_maps.raw_transition_pair_count
        ),
        "logical_conflicts": factor_maps.logical_conflicts,
        "segment_class_count": len(problems),
        "transition_class_count": kind_counts["transition"],
        "class_kind_counts": dict(sorted(kind_counts.items())),
        "compression_ratio": factor_maps.raw_factor_count / len(problems),
        "objective_offset": objective_offset,
        "catalog_only": args.catalog_only,
        "timing": {
            "catalog_seconds": catalog_seconds,
            "total_seconds": time.perf_counter() - started,
        },
    }
    if args.catalog_only:
        return result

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
    cheap = _star_subset_dynamic_program(state, factor_maps, bounds)

    refined_classes: set[str] = set()
    refinement_records = []
    refinement_seconds = 0.0
    for round_index in range(args.refine_rounds):
        before = _star_subset_dynamic_program(state, factor_maps, bounds)
        critical = (
            set(_star_path_class_ids(before[1], factor_maps))
            - refined_classes
        )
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
        after = _star_subset_dynamic_program(state, factor_maps, bounds)
        refinement_records.append(
            {
                "round": round_index,
                "critical_classes": sorted(critical),
                "bound_before": before[0],
                "bound_after": after[0],
                "path_before": before[1],
                "path_after": after[1],
                "solve_seconds": elapsed,
                "counters": counters,
                "class_records": records,
            }
        )

    final = _star_subset_dynamic_program(state, factor_maps, bounds)
    class_ids = _star_path_class_ids(final[1], factor_maps)
    partition_error = abs(
        sum(problems[class_id].offset for class_id in class_ids)
        - objective_offset
    )
    if partition_error > 1e-10 * max(1.0, abs(objective_offset)):
        raise RuntimeError("star subset path does not partition the objective")
    if (
        args.incumbent is not None
        and final[0] > args.incumbent + args.soundness_tolerance
    ):
        raise RuntimeError("star subset bound exceeds the supplied incumbent")

    warm_numeric = None
    if args.measure_warm_numeric:
        warm_cheap_started = time.perf_counter()
        warm_bounds, _, warm_cheap_counters = _solve_classes(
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
        warm_cheap_seconds = time.perf_counter() - warm_cheap_started
        warm_refine_seconds = 0.0
        warm_refine_counters = {}
        if refined_classes:
            warm_refine_started = time.perf_counter()
            warm_refined, _, warm_refine_counters = _solve_classes(
                refined_classes,
                problems=problems,
                runtimes=runtimes,
                class_to_runtime=class_to_runtime,
                probe_kernel=probe_kernel,
                bound_kernel=bound_kernel,
                rho=solver_config.rho,
                iterations=args.refine_iterations,
                batch_size=args.device_batch_size,
            )
            warm_refine_seconds = (
                time.perf_counter() - warm_refine_started
            )
            for class_id, value in warm_refined.items():
                warm_bounds[class_id] = max(
                    warm_bounds[class_id],
                    value,
                )
        warm_result = _star_subset_dynamic_program(
            state,
            factor_maps,
            warm_bounds,
        )
        warm_numeric = {
            "cheap_solve_seconds": warm_cheap_seconds,
            "refinement_seconds": warm_refine_seconds,
            "total_seconds": warm_cheap_seconds + warm_refine_seconds,
            "cheap_counters": warm_cheap_counters,
            "refinement_counters": warm_refine_counters,
            "bound": warm_result[0],
            "path": warm_result[1],
        }

    osqp_validation = None
    if args.validate_osqp_path:
        optimum = 0.0
        certified = 0.0
        class_results = {}
        for class_id in class_ids:
            problem = problems[class_id]
            solved, _ = solve_osqp_node(problem.base, problem.rows)
            local_optimum = float(solved.objective) + problem.offset
            optimum += local_optimum
            certified += bounds[class_id]
            class_results[class_id] = {
                "local_optimum": local_optimum,
                "certified_bound": bounds[class_id],
            }
        osqp_validation = {
            "path_local_optimum": optimum,
            "path_certified_bound": certified,
            "certificate_slack": optimum - certified,
            "class_results": class_results,
        }

    compiled_shapes = {
        (
            tuple(runtime.base.Q.shape),
            tuple(runtime.base.R.shape),
            tuple(problems[runtime.class_ids[0]].rows.C.shape),
            tuple(problems[runtime.class_ids[0]].rows.D.shape),
        )
        for runtime in runtimes.values()
    }
    result.update(
        {
            "runtime_group_count": len(runtimes),
            "compiled_shape_count": len(compiled_shapes),
            "cheap_bound": cheap[0],
            "cheap_path": cheap[1],
            "cheap_second_bound": cheap[2],
            "cheap_margin": cheap[3],
            "final_segment_bound": final[0],
            "final_path": final[1],
            "final_second_bound": final[2],
            "final_margin": final[3],
            "path_cost_partition_error": partition_error,
            "refined_class_count": len(refined_classes),
            "refinement_rounds": refinement_records,
            "cheap_counters": cheap_counters,
            "osqp_path_validation": osqp_validation,
            "warm_numeric": warm_numeric,
            "class_use_counts": dict(use_counts),
            "cheap_status_counts": dict(
                collections.Counter(
                    record["status"] for record in cheap_records.values()
                )
            ),
            "timing": {
                "catalog_seconds": catalog_seconds,
                "runtime_build_seconds": runtime_seconds,
                "cheap_solve_seconds": cheap_seconds,
                "refinement_seconds": refinement_seconds,
                "total_seconds": time.perf_counter() - started,
            },
        }
    )
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose chronological subset bounds for an STL merge star"
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--scene", default="multi_task_merge")
    parser.add_argument("--T", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--requested-backend",
        choices=("cpu", "cuda"),
        required=True,
    )
    parser.add_argument("--cheap-iterations", type=int, default=200)
    parser.add_argument("--refine-iterations", type=int, default=2000)
    parser.add_argument("--refine-rounds", type=int, default=1)
    parser.add_argument("--device-batch-size", type=int, default=16)
    parser.add_argument("--duration-bucket-size", type=int, default=4)
    parser.add_argument("--incumbent", type=float)
    parser.add_argument("--soundness-tolerance", type=float, default=1e-4)
    parser.add_argument(
        "--validate-osqp-path",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--event-reachability",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--catalog-only",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--measure-warm-numeric",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)
    if (
        args.T <= 0
        or args.cheap_iterations <= 0
        or args.refine_iterations <= 0
        or args.device_batch_size <= 0
        or args.duration_bucket_size <= 0
    ):
        parser.error("horizon, iterations, and batch sizes must be positive")
    if args.refine_rounds < 0 or args.soundness_tolerance < 0.0:
        parser.error("refinement rounds and tolerance must be nonnegative")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_diagnostic(args)
    _write_json(args.output_json, result)
    print(
        json.dumps(
            {
                key: result.get(key)
                for key in (
                    "scene",
                    "raw_factor_count",
                    "segment_class_count",
                    "compression_ratio",
                    "cheap_bound",
                    "final_segment_bound",
                    "timing",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
