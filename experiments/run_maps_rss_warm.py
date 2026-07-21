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
    WarmPagedFamilyPolishRuntime,
    WarmRunMetrics,
    WarmSerialRuntime,
)
from primal_dual_ilqr.maps_rss import MapsConfig


WARM_BENCHMARK_SCHEMA_VERSION = "maps-rss-warm-v2"
FIRST_CERTIFIED_SCHEMA_VERSION = "maps-rss-warm-v3"
BATCH_PROTOCOL = "batch-throughput-v2"
FIRST_CERTIFIED_PROTOCOL = "first-certified-v1"
FIRST_CERTIFIED_STOP_RULE = (
    "first-validated-certificate-or-candidate-order-exhaustion"
)
CANDIDATE_ORDER_POLICY = "scene-index-pages/family-score/serial-index"
WARM_V2_CSV_FIELDS = (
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
ONLINE_CSV_FIELDS = (
    "protocol",
    "stop_rule",
    "candidate_order",
    "configured_page_size",
    "effective_page_size",
    "pages_processed",
    "candidates_considered",
    "candidates_screened",
    "padded_lane_count",
    "exact_solve_attempt_count",
    "pool_exhausted",
    "stop_reason",
    "first_certified_page",
    "first_certified_index",
    "first_certified_objective",
)
WARM_CSV_FIELDS = tuple(
    dict.fromkeys(
        (*WARM_V2_CSV_FIELDS[:4], *ONLINE_CSV_FIELDS, *WARM_V2_CSV_FIELDS[4:])
    )
)


def _canonical_json(value: Mapping[str, object]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _device_label() -> str:
    device = jax.devices()[0]
    return str(getattr(device, "device_kind", device))


def _online_work_fields(
    record: WarmRunMetrics,
    *,
    method: str,
    candidate_count: int,
    configured_page_size: int,
    top_k_per_page: int,
) -> dict[str, object]:
    if method == "paged-family+polish":
        effective_page_size = configured_page_size
        candidates_considered = record.candidates_screened
        candidates_screened = record.candidates_screened
        if not 0 < top_k_per_page == effective_page_size:
            raise ValueError("strict online top_k_per_page must equal page size")
        if record.polish_attempt_count > record.pages_processed * top_k_per_page:
            raise ValueError("paged polish attempts exceed the per-page budget")
    elif method == "serial-active-gram":
        effective_page_size = 1
        candidates_considered = record.polish_attempt_count
        candidates_screened = 0
    else:
        raise ValueError(f"unsupported first-certified method: {method}")

    if record.pages_processed * effective_page_size - record.padded_lane_count != (
        candidates_considered
    ):
        raise ValueError("online page/padding counters are inconsistent")
    if record.validation_attempt_count != record.polish_attempt_count:
        raise ValueError("online validation and exact-solve counts must match")
    if not 0 < candidates_considered <= candidate_count:
        raise ValueError("online candidates_considered is outside the candidate pool")
    pool_exhausted = record.polish_attempt_count == candidate_count
    if record.pool_exhausted != pool_exhausted:
        raise ValueError("online pool_exhausted does not match work counters")
    if record.success:
        if record.validated_count != 1:
            raise ValueError("first-certified success must stop after one certificate")
        if record.first_certified_index != record.incumbent_index:
            raise ValueError("first certificate must be the returned incumbent")
        if not np.isclose(
            record.first_certified_objective,
            record.incumbent_objective,
            rtol=1e-12,
            atol=1e-9,
        ):
            raise ValueError("first certificate objective must match the incumbent")
        stop_reason = "first-certificate"
    else:
        if not pool_exhausted or record.validated_count != 0:
            raise ValueError("failed online runs must exact-check the candidate order")
        stop_reason = "candidate-order-exhausted"
    return {
        "effective_page_size": effective_page_size,
        "pages_processed": record.pages_processed,
        "candidates_considered": candidates_considered,
        "candidates_screened": candidates_screened,
        "padded_lane_count": record.padded_lane_count,
        "exact_solve_attempt_count": record.polish_attempt_count,
        "pool_exhausted": pool_exhausted,
        "stop_reason": stop_reason,
    }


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
    protocol = str(runtime_config.get("protocol", BATCH_PROTOCOL))
    if protocol not in (BATCH_PROTOCOL, FIRST_CERTIFIED_PROTOCOL):
        raise ValueError(f"unsupported warm benchmark protocol: {protocol}")
    online = protocol == FIRST_CERTIFIED_PROTOCOL
    schema_version = (
        FIRST_CERTIFIED_SCHEMA_VERSION if online else WARM_BENCHMARK_SCHEMA_VERSION
    )
    configured_page_size = int(runtime_config.get("configured_page_size", 0))
    top_k_per_page = int(
        runtime_config.get("top_k_per_page", runtime_config.get("top_k", 0))
    )
    solver_json = _canonical_json(asdict(cfg))
    runtime_json = _canonical_json(runtime_config)
    rows: list[dict[str, object]] = []
    for repeat_index, record in enumerate(benchmark.repeats):
        if record.method != benchmark.method:
            raise ValueError("repeat method does not match benchmark method")
        if record.candidate_count != len(scene.nodes):
            raise ValueError("repeat candidate count does not match Scene")
        if online:
            work_fields = _online_work_fields(
                record,
                method=benchmark.method,
                candidate_count=len(scene.nodes),
                configured_page_size=configured_page_size,
                top_k_per_page=top_k_per_page,
            )
        else:
            work_fields = {
                "effective_page_size": len(scene.nodes),
                "pages_processed": record.pages_processed,
                "candidates_considered": len(scene.nodes),
                "candidates_screened": record.candidates_screened,
                "padded_lane_count": record.padded_lane_count,
                "exact_solve_attempt_count": record.polish_attempt_count,
                "pool_exhausted": record.pool_exhausted,
                "stop_reason": "full-workflow-complete",
            }
        objective = float(record.incumbent_objective)
        tracking_objective = (
            objective + scene.objective_offset if np.isfinite(objective) else objective
        )
        rows.append(
            {
                "benchmark_schema_version": schema_version,
                "scene": scene.name,
                "seed": seed,
                "method": benchmark.method,
                "protocol": protocol,
                "stop_rule": (
                    FIRST_CERTIFIED_STOP_RULE if online else "configured-workflow"
                ),
                "candidate_order": (
                    CANDIDATE_ORDER_POLICY if online else "method-defined"
                ),
                "repeat_index": repeat_index,
                "repeat_count": len(benchmark.repeats),
                "warmup_runs": benchmark.warmup_runs,
                "timing_isolated": True,
                "timing_scope": runtime_config["timing_scope"],
                "wall_ms": record.wall_ms,
                "first_valid_ms": record.first_valid_ms,
                "run_success": record.success,
                "candidate_count": record.candidate_count,
                "validation_attempt_count": record.validation_attempt_count,
                "validated_count": record.validated_count,
                "configured_page_size": configured_page_size,
                **work_fields,
                "first_certified_page": record.first_certified_page,
                "first_certified_index": record.first_certified_index,
                "first_certified_objective": record.first_certified_objective,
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
    schemas = {str(row["benchmark_schema_version"]) for row in rows}
    if len(schemas) != 1:
        raise ValueError("cannot mix warm benchmark schemas in one CSV")
    fields = (
        WARM_CSV_FIELDS
        if next(iter(schemas)) == FIRST_CERTIFIED_SCHEMA_VERSION
        else WARM_V2_CSV_FIELDS
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            lineterminator="\n",
            extrasaction="ignore",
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
        choices=(
            "family+polish",
            "paged-family+polish",
            "serial-active-gram",
        ),
        required=True,
    )
    parser.add_argument(
        "--protocol",
        choices=(BATCH_PROTOCOL, FIRST_CERTIFIED_PROTOCOL),
        default=BATCH_PROTOCOL,
    )
    parser.add_argument("--T", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-families", type=int, default=1)
    parser.add_argument("--min-valid", type=int, default=4)
    parser.add_argument("--page-size", type=int, default=4)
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
        args.page_size,
        args.screen_iterations,
        args.polish_iterations,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("all count and iteration arguments must be positive")
    if args.protocol == BATCH_PROTOCOL:
        if args.min_valid > args.top_k:
            raise ValueError("min-valid cannot exceed top-k")
        if args.method == "paged-family+polish":
            raise ValueError("paged family runtime requires first-certified-v1")
    else:
        if args.method == "family+polish":
            raise ValueError(
                "first-certified-v1 requires paged-family+polish or serial"
            )
        if args.top_k != args.page_size:
            raise ValueError(
                "first-certified-v1 requires top-k equal to page-size"
            )
        if args.page_size > args.batch_size:
            raise ValueError("page-size cannot exceed batch-size")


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
    if args.protocol == FIRST_CERTIFIED_PROTOCOL:
        runtime_config: dict[str, object] = {
            "protocol": FIRST_CERTIFIED_PROTOCOL,
            "stop_rule": FIRST_CERTIFIED_STOP_RULE,
            "candidate_order": CANDIDATE_ORDER_POLICY,
            "configured_page_size": args.page_size,
            "top_k_per_page": args.top_k,
            "stop_after_valid": 1,
            "repeats": args.repeats,
            "warmup_runs": args.warmups,
            "timing_scope": "prebuilt-scene-to-first-certified-return",
        }
    else:
        runtime_config = {
            "protocol": BATCH_PROTOCOL,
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
    elif args.method == "paged-family+polish":
        runtime = WarmPagedFamilyPolishRuntime(
            cfg,
            page_size=args.page_size,
            top_k=args.top_k,
            stop_after_valid=1,
        )
    else:
        runtime = WarmSerialRuntime(
            cfg,
            stop_after_valid=(
                1 if args.protocol == FIRST_CERTIFIED_PROTOCOL else None
            ),
        )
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
