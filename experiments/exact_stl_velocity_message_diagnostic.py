"""Independent diagnostic for cheap boundary-velocity segment messages."""

from __future__ import annotations

import argparse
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
from primal_dual_ilqr.stl_segment_bound import (  # noqa: E402
    _evaluate_segment_factors,
    _root_state,
    _tracking_stage_offsets,
    build_analytic_segment_bounds,
    build_segment_catalog,
    build_star_subset_catalog,
    event_star_subset_structure,
    event_transition_chain,
)
from primal_dual_ilqr.stl_theory import build_event_domain_model  # noqa: E402
from primal_dual_ilqr.stl_velocity_message_bound import (  # noqa: E402
    chain_velocity_message_bound,
    star_velocity_message_bound,
)


def run_diagnostic(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    runtime = _load_runtime(args.requested_backend)
    task, base, _, _, objective_offset, complexity = _build_problem(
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
    scalar_bound = _evaluate_segment_factors(
        state,
        factor_maps,
        scalar_bounds,
    )[0]
    scalar_seconds = time.perf_counter() - scalar_started

    message_results = {}
    for bins_per_axis in args.bins_per_axis:
        message_started = time.perf_counter()
        if graph_kind == "star":
            message = star_velocity_message_bound(
                task,
                base,
                model,
                state,
                factor_maps,
                problems,
                scalar_bounds,
                bins_per_axis=bins_per_axis,
            )
        else:
            message = chain_velocity_message_bound(
                task,
                base,
                model,
                state,
                factor_maps,
                problems,
                scalar_bounds,
                bins_per_axis=bins_per_axis,
            )
        elapsed = time.perf_counter() - message_started
        if message.full_lower_bound < scalar_bound - args.soundness_tolerance:
            raise RuntimeError("velocity message reduced the scalar lower bound")
        if (
            args.incumbent is not None
            and message.full_lower_bound
            > args.incumbent + args.soundness_tolerance
        ):
            raise RuntimeError("velocity-message bound exceeds the incumbent")
        message_results[str(bins_per_axis)] = {
            "bound": message.full_lower_bound,
            "lift_over_scalar": message.full_lower_bound - scalar_bound,
            "path": message.path,
            "velocity_bins": message.velocity_bins,
            "message_state_count": message.message_state_count,
            "factor_evaluations": message.factor_evaluations,
            "motion_cache_entries": message.motion_cache_entries,
            "solve_seconds": elapsed,
        }

    return {
        "schema_version": "exact-stl-velocity-message-diagnostic-v1",
        "scene": args.scene,
        "horizon": args.T,
        "seed": args.seed,
        "backend": args.requested_backend,
        "graph_kind": graph_kind,
        "task_complexity": complexity,
        "event_order": list(model.event_order),
        "root_domain_sizes": {
            model.event_order[group]: mask.bit_count()
            for group, mask in enumerate(
                state.allowed_masks[: len(model.event_order)]
            )
        },
        "raw_factor_count": factor_maps.raw_factor_count,
        "segment_class_count": len(problems),
        "compression_ratio": factor_maps.raw_factor_count / len(problems),
        "objective_offset": objective_offset,
        "scalar_analytic_bound": scalar_bound,
        "bins": message_results,
        "class_use_counts": dict(use_counts),
        "timing": {
            "catalog_seconds": catalog_seconds,
            "scalar_bound_seconds": scalar_seconds,
            "total_seconds": time.perf_counter() - started,
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose shared boundary-velocity segment messages"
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
    parser.add_argument("--bins-per-axis", default="1,2,3")
    parser.add_argument("--duration-bucket-size", type=int, default=4)
    parser.add_argument("--device-batch-size", type=int, default=16)
    parser.add_argument("--cheap-iterations", type=int, default=80)
    parser.add_argument("--incumbent", type=float)
    parser.add_argument("--soundness-tolerance", type=float, default=1e-8)
    parser.add_argument(
        "--event-reachability",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)
    try:
        args.bins_per_axis = tuple(
            int(value.strip())
            for value in args.bins_per_axis.split(",")
            if value.strip()
        )
    except ValueError:
        parser.error("--bins-per-axis must be a comma-separated integer list")
    if (
        args.T <= 0
        or args.duration_bucket_size <= 0
        or args.device_batch_size <= 0
        or args.cheap_iterations <= 0
        or not args.bins_per_axis
        or any(value <= 0 for value in args.bins_per_axis)
        or not math.isfinite(args.soundness_tolerance)
        or args.soundness_tolerance < 0.0
    ):
        parser.error("horizon, bins, bucket size, and tolerance are invalid")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_diagnostic(args)
    _write_json(args.output_json, result)
    print(
        json.dumps(
            {
                "scene": result["scene"],
                "graph_kind": result["graph_kind"],
                "scalar_analytic_bound": result["scalar_analytic_bound"],
                "bins": result["bins"],
                "timing": result["timing"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
