from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import numpy as np

from experiments import maps_rss_complex as complex_benchmark
from experiments import maps_rss_mvp as mvp
from experiments.maps_rss_warm_runtime import (
    WarmBenchmark,
    WarmFamilyPolishRuntime,
    WarmSerialRuntime,
)
from primal_dual_ilqr.maps_rss import MapsConfig


WARM_BENCHMARK_SCHEMA_VERSION = "maps-rss-warm-v2"
WARM_CSV_FIELDS = (
    "benchmark_schema_version",
    "scene",
    "seed",
    "method",
    "repeat_index",
    "repeat_count",
    "warmup_runs",
    "timing_isolated",
    "timing_scope",
    "wall_ms",
    "first_valid_ms",
    "run_success",
    "candidate_count",
    "validation_attempt_count",
    "validated_count",
    "incumbent_index",
    "objective",
    "objective_offset",
    "tracking_objective",
    "T",
    "B",
    "candidate_pool_hash",
    "solver_config",
    "runtime_config",
    "source_revision",
    "source_tree_dirty",
    "backend",
    "device",
    "jax_version",
    "numpy_version",
    "scipy_version",
    "osqp_version",
    "python_version",
)


def _canonical_json(value: Mapping[str, object]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _device_label() -> str:
    device = jax.devices()[0]
    return str(getattr(device, "device_kind", device))


def build_csv_rows(
    scene: mvp.Scene,
    benchmark: WarmBenchmark,
    *,
    seed: int,
    cfg: MapsConfig,
    runtime_config: Mapping[str, object],
    source_revision: str,
    source_tree_dirty: bool,
    backend: str,
    device: str,
) -> list[dict[str, object]]:
    if not scene.candidate_pool_hash:
        raise ValueError("complex scene is missing candidate_pool_hash")
    if len(benchmark.repeats) != int(runtime_config["repeats"]):
        raise ValueError("benchmark repeat count does not match runtime_config")
    if benchmark.warmup_runs != int(runtime_config["warmup_runs"]):
        raise ValueError("benchmark warmup count does not match runtime_config")
    solver_json = _canonical_json(asdict(cfg))
    runtime_json = _canonical_json(runtime_config)
    rows: list[dict[str, object]] = []
    for repeat_index, record in enumerate(benchmark.repeats):
        if record.method != benchmark.method:
            raise ValueError("repeat method does not match benchmark method")
        if record.candidate_count != len(scene.nodes):
            raise ValueError("repeat candidate count does not match Scene")
        objective = float(record.incumbent_objective)
        tracking_objective = (
            objective + scene.objective_offset if np.isfinite(objective) else objective
        )
        rows.append(
            {
                "benchmark_schema_version": WARM_BENCHMARK_SCHEMA_VERSION,
                "scene": scene.name,
                "seed": seed,
                "method": benchmark.method,
                "repeat_index": repeat_index,
                "repeat_count": len(benchmark.repeats),
                "warmup_runs": benchmark.warmup_runs,
                "timing_isolated": True,
                "timing_scope": "prebuilt-scene-to-certified-device-result",
                "wall_ms": record.wall_ms,
                "first_valid_ms": record.first_valid_ms,
                "run_success": record.success,
                "candidate_count": record.candidate_count,
                "validation_attempt_count": record.validation_attempt_count,
                "validated_count": record.validated_count,
                "incumbent_index": record.incumbent_index,
                "objective": objective,
                "objective_offset": scene.objective_offset,
                "tracking_objective": tracking_objective,
                "T": scene.base.A.shape[0],
                "B": len(scene.nodes),
                "candidate_pool_hash": scene.candidate_pool_hash,
                "solver_config": solver_json,
                "runtime_config": runtime_json,
                "source_revision": source_revision,
                "source_tree_dirty": source_tree_dirty,
                "backend": backend,
                "device": device,
                "jax_version": jax.__version__,
                "numpy_version": np.__version__,
                "scipy_version": complex_benchmark._package_version("scipy"),
                "osqp_version": complex_benchmark._package_version("osqp"),
                "python_version": sys.version.split()[0],
            }
        )
    return rows


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty warm benchmark CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=WARM_CSV_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure isolated warm end-to-end MAPS-RSS method repeats"
    )
    parser.add_argument(
        "--scene",
        choices=tuple(complex_benchmark.SCENE_BUILDERS),
        required=True,
    )
    parser.add_argument(
        "--method",
        choices=("family+polish", "serial-active-gram"),
        required=True,
    )
    parser.add_argument("--T", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-families", type=int, default=1)
    parser.add_argument("--min-valid", type=int, default=4)
    parser.add_argument("--screen-iterations", type=int, default=16)
    parser.add_argument("--polish-iterations", type=int, default=800)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if args.T < 20:
        raise ValueError("complex warm benchmarks require T >= 20")
    positive = (
        args.batch_size,
        args.repeats,
        args.warmups,
        args.top_k,
        args.max_families,
        args.min_valid,
        args.screen_iterations,
        args.polish_iterations,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("all count and iteration arguments must be positive")
    if args.min_valid > args.top_k:
        raise ValueError("min-valid cannot exceed top-k")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_args(args)
    cfg = MapsConfig(
        max_iterations=200,
        screen_iterations=args.screen_iterations,
        family_iterations=64,
        polish_iterations=args.polish_iterations,
        eps_abs=2e-5,
        eps_rel=2e-5,
        original_tolerance=mvp.VALIDATION_TOLERANCE,
    )
    runtime_config: dict[str, object] = {
        "repeats": args.repeats,
        "warmup_runs": args.warmups,
        "top_k": args.top_k,
        "max_families": args.max_families,
        "min_valid": args.min_valid,
        "timing_scope": "prebuilt-scene-to-certified-device-result",
    }
    revision_before = complex_benchmark._source_revision()
    dirty_before = complex_benchmark._source_tree_dirty()
    scene = complex_benchmark.make_complex_scene(
        args.scene, args.T, args.batch_size, args.seed
    )
    if args.method == "family+polish":
        runtime = WarmFamilyPolishRuntime(
            cfg,
            top_k=args.top_k,
            max_families=args.max_families,
            min_valid=args.min_valid,
        )
    else:
        runtime = WarmSerialRuntime(cfg)
    benchmark = runtime.benchmark(
        scene,
        repeats=args.repeats,
        warmup_runs=args.warmups,
    )
    revision_after = complex_benchmark._source_revision()
    dirty_after = complex_benchmark._source_tree_dirty()
    rows = build_csv_rows(
        scene,
        benchmark,
        seed=args.seed,
        cfg=cfg,
        runtime_config=runtime_config,
        source_revision=revision_before,
        source_tree_dirty=(
            dirty_before or dirty_after or revision_before != revision_after
        ),
        backend=jax.default_backend(),
        device=_device_label(),
    )
    write_csv(args.output_csv, rows)
    print(
        f"method={benchmark.method} scene={scene.name} seed={args.seed} "
        f"warmups={benchmark.warmup_runs} repeats={len(benchmark.repeats)}\n"
        f"median_wall_ms={benchmark.median_wall_ms:.6g} "
        f"p95_wall_ms={benchmark.p95_wall_ms:.6g} "
        f"success_rate={benchmark.success_rate:.3f}\n"
        f"CSV: {args.output_csv}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
