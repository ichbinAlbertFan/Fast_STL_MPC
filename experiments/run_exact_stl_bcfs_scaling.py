"""Run paired prepared exact-STL reference/BCFS scaling cells."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_exact_stl_segment_scaling import (
    RECORD_SCHEMA_VERSION,
    WORKER_SCHEMA_VERSION,
    ScalingCell,
    ScalingJob,
    _atomic_write,
    _bootstrap_ratio_interval,
    _common_worker_arguments,
    _csv_text,
    _first_trace_upper_bound,
    _git_provenance,
    _load_payload,
    _safe_ratio,
    _sample_summary,
    _sha256,
    _time_to_gap,
    _write_json,
    parse_cell,
    preserve_interrupted_log,
)


WORKER = ROOT / "experiments" / "exact_stl_benchmark_worker.py"
VARIANTS = ("reference", "bcfs")
SCHEMA_VERSION = "exact-stl-bcfs-scaling-v1"
FEATURE_KEYS = {
    "boundary_condensed_bounds",
    "conditional_bound_refresh",
    "fair_child_admission_slots",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _common_arguments(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(
        value
        for value in _common_worker_arguments(args)
        if value != "--conditional-bound-refresh"
    )


def build_job_command(
    args: argparse.Namespace,
    cell: ScalingCell,
    variant: str,
    *,
    job_id: str,
    output_json: Path,
) -> tuple[str, ...]:
    if variant not in VARIANTS:
        raise ValueError(f"unknown BCFS scaling variant: {variant}")
    feature = (
        (
            "--boundary-condensed-bounds",
            "--boundary-condensed-iterations",
            str(args.boundary_condensed_iterations),
            "--no-conditional-bound-refresh",
            "--fair-child-admission-slots",
            str(args.fair_child_admission_slots),
        )
        if variant == "bcfs"
        else (
            "--no-boundary-condensed-bounds",
            "--conditional-bound-refresh",
            "--fair-child-admission-slots",
            "0",
        )
    )
    return (
        str(args.python_executable),
        str(WORKER),
        "--output-json",
        str(output_json),
        "--suite-id",
        args.suite_id,
        "--job-id",
        job_id,
        "--requested-backend",
        args.backend,
        "--timing-mode",
        "warm",
        "--repetitions",
        str(args.repetitions),
        "--segment-warm-numeric-repetitions",
        "1",
        "--scene",
        cell.scene,
        "--T",
        str(cell.horizon),
        "--seed",
        str(cell.seed),
        *_common_arguments(args),
        "--no-root-segment-bounds",
        "--no-root-segment-parametric-bounds",
        "--no-root-segment-lazy-bounds",
        "--no-segment-frontier-refresh",
        *feature,
    )


def build_jobs(args: argparse.Namespace) -> list[ScalingJob]:
    randomizer = random.Random(args.order_seed)
    cells = list(args.cells)
    randomizer.shuffle(cells)
    jobs = []
    for cell in cells:
        variants = list(VARIANTS)
        randomizer.shuffle(variants)
        for variant in variants:
            job_id = f"{cell.cell_id}-{variant}"
            output_json = args.output_dir / "jobs" / f"{job_id}.json"
            jobs.append(
                ScalingJob(
                    cell=cell,
                    variant=variant,
                    job_id=job_id,
                    output_json=output_json,
                    log_path=args.output_dir / "logs" / f"{job_id}.log",
                    command=build_job_command(
                        args,
                        cell,
                        variant,
                        job_id=job_id,
                        output_json=output_json,
                    ),
                )
            )
    return jobs


def _validate_worker_payload(
    payload: Mapping[str, Any],
    job: ScalingJob,
    args: argparse.Namespace,
) -> tuple[Mapping[str, Any], ...]:
    if (
        payload.get("schema_version") != WORKER_SCHEMA_VERSION
        or payload.get("suite_id") != args.suite_id
        or payload.get("job_id") != job.job_id
        or payload.get("timing_mode") != "warm"
        or payload.get("requested_backend") != args.backend
    ):
        raise ValueError(f"worker identity mismatch: {job.job_id}")
    records = payload.get("records")
    if not isinstance(records, list) or len(records) != args.repetitions:
        raise ValueError(f"worker record count mismatch: {job.job_id}")

    expected_bcfs = job.variant == "bcfs"
    for repetition, record in enumerate(records):
        if (
            not isinstance(record, Mapping)
            or record.get("schema_version") != RECORD_SCHEMA_VERSION
            or record.get("scene") != job.cell.scene
            or record.get("horizon") != job.cell.horizon
            or record.get("seed") != job.cell.seed
            or record.get("repetition", repetition) != repetition
            or record.get("validation_accepted") is not True
        ):
            raise ValueError(f"invalid benchmark record: {job.job_id}")
        config = record.get("solver_config")
        stats = record.get("stats")
        timing = record.get("timing")
        if not all(
            isinstance(value, Mapping)
            for value in (config, stats, timing)
        ):
            raise ValueError(f"incomplete benchmark record: {job.job_id}")
        if (
            bool(config.get("boundary_condensed_bounds")) != expected_bcfs
            or bool(config.get("conditional_bound_refresh")) == expected_bcfs
            or bool(config.get("root_segment_bounds"))
            or int(config.get("fair_child_admission_slots", 0))
            != (args.fair_child_admission_slots if expected_bcfs else 0)
        ):
            raise ValueError(f"BCFS variant mismatch: {job.job_id}")
        lower = float(record["objective_lower_bound"])
        upper = float(record["objective_upper_bound"])
        if not math.isfinite(lower) or not math.isfinite(upper):
            raise ValueError(f"nonfinite objective: {job.job_id}")
        if lower > upper + 1e-6:
            raise ValueError(f"lower bound exceeds incumbent: {job.job_id}")

        lanes = int(stats.get("boundary_condensed_lanes", 0))
        valid = int(stats.get("boundary_condensed_valid_lanes", 0))
        invalid = int(stats.get("boundary_condensed_invalid_lanes", 0))
        if expected_bcfs:
            if lanes <= 0 or valid != lanes or invalid != 0:
                raise ValueError(f"unverified BCFS lanes: {job.job_id}")
        elif lanes != 0 or valid != 0 or invalid != 0:
            raise ValueError(f"BCFS work in reference: {job.job_id}")
        solver_seconds = float(timing["solver_internal_seconds"])
        if not math.isfinite(solver_seconds) or solver_seconds <= 0.0:
            raise ValueError(f"invalid solver timing: {job.job_id}")
    return tuple(records)


def _record_metrics(
    record: Mapping[str, Any],
    *,
    cell: ScalingCell,
    variant: str,
    gap_targets: Sequence[float],
) -> dict[str, Any]:
    stats = record["stats"]
    timing = record["timing"]
    solver_seconds = float(timing["solver_internal_seconds"])
    result = {
        "cell_id": cell.cell_id,
        "scene": cell.scene,
        "horizon": cell.horizon,
        "seed": cell.seed,
        "repetition": int(record.get("repetition", 0)),
        "variant": variant,
        "status": record["status"],
        "lower_bound": float(record["objective_lower_bound"]),
        "upper_bound": float(record["objective_upper_bound"]),
        "relative_gap": float(record["relative_gap"]),
        "validation_accepted": bool(record["validation_accepted"]),
        "initial_upper_bound": _first_trace_upper_bound(record),
        "solver_seconds": solver_seconds,
        "prepared_problem_setup_seconds": float(
            timing["prepared_problem_setup_seconds"]
        ),
        "nodes_processed": int(stats["nodes_processed"]),
        "probe_lanes": int(stats["probe_lanes"]),
        "bound_prunes": int(stats["bound_prunes"]),
        "conditional_refresh_lanes": int(
            stats["conditional_refresh_lanes"]
        ),
        "conditional_refresh_lifts": int(
            stats["conditional_refresh_lifts"]
        ),
        "bcfs_batches": int(stats["boundary_condensed_batches"]),
        "bcfs_lanes": int(stats["boundary_condensed_lanes"]),
        "bcfs_valid_lanes": int(
            stats["boundary_condensed_valid_lanes"]
        ),
        "bcfs_invalid_lanes": int(
            stats["boundary_condensed_invalid_lanes"]
        ),
        "bcfs_fallback_lanes": int(
            stats["boundary_condensed_fallback_lanes"]
        ),
        "bcfs_saved_probe_lanes": int(
            stats["boundary_condensed_saved_probe_lanes"]
        ),
        "bcfs_bound_only_nodes": int(
            stats["boundary_condensed_bound_only_nodes"]
        ),
        "bcfs_prunes": int(stats["boundary_condensed_prunes"]),
        "bcfs_lifts": int(stats["boundary_condensed_lifts"]),
        "bcfs_device_seconds": 1e-3
        * float(stats["boundary_condensed_device_ms"]),
        "bcfs_transfer_seconds": 1e-3
        * float(stats["boundary_condensed_transfer_ms"]),
        "fair_child_admissions": int(stats["fair_child_admissions"]),
        "fair_child_admission_waves": int(
            stats["fair_child_admission_waves"]
        ),
    }
    for target in gap_targets:
        label = f"time_to_gap_{100.0 * target:g}_seconds"
        result[label] = _time_to_gap(
            record,
            target,
            prefix_seconds=0.0,
        )
    return result


def _geometric_mean(values: Sequence[float]) -> float:
    if not values or any(value <= 0.0 for value in values):
        raise ValueError("geometric mean requires positive values")
    return math.exp(statistics.fmean(math.log(value) for value in values))


def summarize_payloads(
    payloads: Mapping[tuple[ScalingCell, str], Mapping[str, Any]],
    *,
    jobs: Mapping[tuple[ScalingCell, str], ScalingJob],
    args: argparse.Namespace,
) -> dict[str, Any]:
    rows = []
    records = {}
    for key, payload in payloads.items():
        job = jobs[key]
        for record in _validate_worker_payload(payload, job, args):
            repetition = int(record.get("repetition", 0))
            records[job.cell, job.variant, repetition] = record
            rows.append(
                _record_metrics(
                    record,
                    cell=job.cell,
                    variant=job.variant,
                    gap_targets=args.gap_targets,
                )
            )
    rows.sort(
        key=lambda row: (
            row["scene"],
            row["horizon"],
            row["seed"],
            row["repetition"],
            row["variant"],
        )
    )
    row_index = {
        (
            row["scene"],
            row["horizon"],
            row["seed"],
            row["variant"],
            row["repetition"],
        ): row
        for row in rows
    }

    pairs = []
    for cell in sorted(args.cells):
        for repetition in range(args.repetitions):
            reference = row_index[
                cell.scene,
                cell.horizon,
                cell.seed,
                "reference",
                repetition,
            ]
            bcfs = row_index[
                cell.scene,
                cell.horizon,
                cell.seed,
                "bcfs",
                repetition,
            ]
            reference_record = records[cell, "reference", repetition]
            bcfs_record = records[cell, "bcfs", repetition]
            reference_config = {
                key: value
                for key, value in reference_record["solver_config"].items()
                if key not in FEATURE_KEYS
            }
            bcfs_config = {
                key: value
                for key, value in bcfs_record["solver_config"].items()
                if key not in FEATURE_KEYS
            }
            if reference_config != bcfs_config:
                raise ValueError(
                    f"non-feature configuration mismatch: {cell.cell_id}"
                )
            if (
                reference_record["objective_semantics"]
                != bcfs_record["objective_semantics"]
                or reference_record["objective_offset"]
                != bcfs_record["objective_offset"]
            ):
                raise ValueError(f"objective mismatch: {cell.cell_id}")
            pair = {
                "cell_id": cell.cell_id,
                "scene": cell.scene,
                "horizon": cell.horizon,
                "seed": cell.seed,
                "repetition": repetition,
                "reference_status": reference["status"],
                "bcfs_status": bcfs["status"],
                "reference_gap": reference["relative_gap"],
                "bcfs_gap": bcfs["relative_gap"],
                "gap_change": (
                    bcfs["relative_gap"] - reference["relative_gap"]
                ),
                "reference_lower_bound": reference["lower_bound"],
                "bcfs_lower_bound": bcfs["lower_bound"],
                "reference_upper_bound": reference["upper_bound"],
                "bcfs_upper_bound": bcfs["upper_bound"],
                "same_initial_upper_bound": (
                    reference["initial_upper_bound"]
                    == bcfs["initial_upper_bound"]
                ),
                "reference_solver_seconds": reference["solver_seconds"],
                "bcfs_solver_seconds": bcfs["solver_seconds"],
                "prepared_solve_speedup": _safe_ratio(
                    reference["solver_seconds"],
                    bcfs["solver_seconds"],
                ),
                "reference_nodes": reference["nodes_processed"],
                "bcfs_nodes": bcfs["nodes_processed"],
                "reference_probe_lanes": reference["probe_lanes"],
                "bcfs_probe_lanes": bcfs["probe_lanes"],
                "probe_ratio": _safe_ratio(
                    bcfs["probe_lanes"],
                    reference["probe_lanes"],
                ),
                "reference_conditional_lanes": reference[
                    "conditional_refresh_lanes"
                ],
                "reference_conditional_lifts": reference[
                    "conditional_refresh_lifts"
                ],
                "bcfs_lanes": bcfs["bcfs_lanes"],
                "bcfs_batches": bcfs["bcfs_batches"],
                "bcfs_fallback_lanes": bcfs["bcfs_fallback_lanes"],
                "bcfs_saved_probe_lanes": bcfs[
                    "bcfs_saved_probe_lanes"
                ],
                "bcfs_bound_only_nodes": bcfs["bcfs_bound_only_nodes"],
                "bcfs_prunes": bcfs["bcfs_prunes"],
                "bcfs_lifts": bcfs["bcfs_lifts"],
                "bcfs_device_seconds": bcfs["bcfs_device_seconds"],
                "bcfs_transfer_seconds": bcfs["bcfs_transfer_seconds"],
                "fair_child_admissions": bcfs[
                    "fair_child_admissions"
                ],
                "fair_child_admission_waves": bcfs[
                    "fair_child_admission_waves"
                ],
            }
            for target in args.gap_targets:
                label = f"time_to_gap_{100.0 * target:g}_seconds"
                pair[f"reference_{label}"] = reference[label]
                pair[f"bcfs_{label}"] = bcfs[label]
            pairs.append(pair)

    aggregates = []
    for cell in sorted(args.cells):
        samples = [
            pair
            for pair in pairs
            if pair["cell_id"] == cell.cell_id
        ]
        reference_times = [
            pair["reference_solver_seconds"] for pair in samples
        ]
        bcfs_times = [pair["bcfs_solver_seconds"] for pair in samples]
        interval = _bootstrap_ratio_interval(
            reference_times,
            bcfs_times,
            seed_text=f"{cell.cell_id}:bcfs-prepared",
        )
        first = samples[0]
        aggregates.append(
            {
                "cell_id": cell.cell_id,
                "scene": cell.scene,
                "horizon": cell.horizon,
                "seed": cell.seed,
                "repetitions": len(samples),
                "reference_solver_seconds": _sample_summary(
                    reference_times
                ),
                "bcfs_solver_seconds": _sample_summary(bcfs_times),
                "prepared_solve_speedup": _safe_ratio(
                    statistics.median(reference_times),
                    statistics.median(bcfs_times),
                ),
                "prepared_solve_speedup_bootstrap_95": list(interval),
                "gap_change": _sample_summary(
                    [pair["gap_change"] for pair in samples]
                ),
                "probe_ratio": _sample_summary(
                    [pair["probe_ratio"] for pair in samples]
                ),
                "same_initial_upper_bound": all(
                    pair["same_initial_upper_bound"] for pair in samples
                ),
                "reference_status": first["reference_status"],
                "bcfs_status": first["bcfs_status"],
                "reference_gap": first["reference_gap"],
                "bcfs_gap": first["bcfs_gap"],
                "reference_lower_bound": first["reference_lower_bound"],
                "bcfs_lower_bound": first["bcfs_lower_bound"],
                "reference_upper_bound": first["reference_upper_bound"],
                "bcfs_upper_bound": first["bcfs_upper_bound"],
                "reference_nodes": first["reference_nodes"],
                "bcfs_nodes": first["bcfs_nodes"],
                "reference_probe_lanes": first[
                    "reference_probe_lanes"
                ],
                "bcfs_probe_lanes": first["bcfs_probe_lanes"],
                "reference_conditional_lanes": first[
                    "reference_conditional_lanes"
                ],
                "reference_conditional_lifts": first[
                    "reference_conditional_lifts"
                ],
                "bcfs_lanes": first["bcfs_lanes"],
                "bcfs_batches": first["bcfs_batches"],
                "bcfs_fallback_lanes": first["bcfs_fallback_lanes"],
                "bcfs_saved_probe_lanes": first[
                    "bcfs_saved_probe_lanes"
                ],
                "bcfs_bound_only_nodes": first[
                    "bcfs_bound_only_nodes"
                ],
                "bcfs_prunes": first["bcfs_prunes"],
                "bcfs_lifts": first["bcfs_lifts"],
                "fair_child_admissions": first[
                    "fair_child_admissions"
                ],
                "fair_child_admission_waves": first[
                    "fair_child_admission_waves"
                ],
            }
        )

    speedups = [
        float(aggregate["prepared_solve_speedup"])
        for aggregate in aggregates
    ]
    total_reference_probes = sum(
        int(aggregate["reference_probe_lanes"])
        for aggregate in aggregates
    )
    total_bcfs_probes = sum(
        int(aggregate["bcfs_probe_lanes"])
        for aggregate in aggregates
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "suite_id": args.suite_id,
        "backend": args.backend,
        "gap_targets": list(args.gap_targets),
        "cell_count": len(args.cells),
        "repetitions": args.repetitions,
        "row_count": len(rows),
        "pair_count": len(pairs),
        "aggregate_count": len(aggregates),
        "rows": rows,
        "pairs": pairs,
        "aggregates": aggregates,
        "overall": {
            "geometric_mean_prepared_solve_speedup": _geometric_mean(
                speedups
            ),
            "speed_win_cells": sum(value > 1.0 for value in speedups),
            "gap_not_worse_cells": sum(
                float(aggregate["bcfs_gap"])
                <= float(aggregate["reference_gap"]) + 1e-12
                for aggregate in aggregates
            ),
            "total_reference_probe_lanes": total_reference_probes,
            "total_bcfs_probe_lanes": total_bcfs_probes,
            "aggregate_probe_ratio": _safe_ratio(
                total_bcfs_probes,
                total_reference_probes,
            ),
            "total_bcfs_lanes": sum(
                int(aggregate["bcfs_lanes"])
                for aggregate in aggregates
            ),
        },
    }


def _run_job(
    job: ScalingJob,
    args: argparse.Namespace,
) -> dict[str, Any]:
    if job.output_json.exists():
        if not args.resume:
            raise FileExistsError(f"refusing to overwrite {job.output_json}")
        payload = _load_payload(job.output_json)
        _validate_worker_payload(payload, job, args)
        return {
            "job_id": job.job_id,
            "status": "skipped-existing",
            "output_sha256": _sha256(job.output_json),
            "log_sha256": (
                _sha256(job.log_path) if job.log_path.is_file() else None
            ),
        }

    job.output_json.parent.mkdir(parents=True, exist_ok=True)
    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    interrupted_log = (
        preserve_interrupted_log(job.log_path) if args.resume else None
    )
    environment = dict(os.environ)
    environment["JAX_PLATFORMS"] = args.backend
    environment["JAX_ENABLE_X64"] = "true"
    environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if args.compilation_cache_dir is not None:
        environment["JAX_COMPILATION_CACHE_DIR"] = str(
            args.compilation_cache_dir
        )
    print(f"run {job.job_id} variant={job.variant}", flush=True)
    started = time.perf_counter()
    with job.log_path.open("x", encoding="utf-8") as log:
        completed = subprocess.run(
            job.command,
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0 or not job.output_json.is_file():
        raise RuntimeError(
            f"BCFS scaling job failed: {job.job_id}; log={job.log_path}"
        )
    payload = _load_payload(job.output_json)
    _validate_worker_payload(payload, job, args)
    result = {
        "job_id": job.job_id,
        "status": "completed",
        "process_wall_seconds": elapsed,
        "output_sha256": _sha256(job.output_json),
        "log_sha256": _sha256(job.log_path),
    }
    if interrupted_log is not None:
        result["interrupted_log_path"] = str(interrupted_log)
        result["interrupted_log_sha256"] = _sha256(interrupted_log)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run paired reference/BCFS prepared exact-STL cells"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cell",
        dest="cells",
        action="append",
        type=parse_cell,
        required=True,
        help="SCENE:HORIZON:SEED; may be repeated",
    )
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--suite-id", default="m12-bcfs-scaling")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--max-nodes", type=int, default=64)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--frontier-wave-size", type=int, default=16)
    parser.add_argument("--device-batch-size", type=int, default=16)
    parser.add_argument("--child-admission-budget", type=int, default=4)
    parser.add_argument("--probe-iterations", type=int, default=80)
    parser.add_argument("--root-option-bound-iterations", type=int, default=2000)
    parser.add_argument("--conditional-refresh-iterations", type=int, default=160)
    parser.add_argument("--boundary-condensed-iterations", type=int, default=64)
    parser.add_argument("--fair-child-admission-slots", type=int, default=0)
    parser.add_argument("--bound-order-quantum", type=float, default=1e-4)
    parser.add_argument("--anytime-trace-max-points", type=int, default=256)
    parser.add_argument(
        "--gap-target",
        dest="gap_targets",
        action="append",
        type=float,
        default=None,
    )
    parser.add_argument("--order-seed", type=int, default=20260731)
    parser.add_argument(
        "--python-executable",
        type=Path,
        default=Path(sys.executable),
    )
    parser.add_argument("--compilation-cache-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir.resolve()
    if len(args.cells) != len(set(args.cells)):
        parser.error("--cell entries must be unique")
    positive = (
        args.repetitions,
        args.max_nodes,
        args.page_size,
        args.frontier_wave_size,
        args.device_batch_size,
        args.child_admission_budget,
        args.probe_iterations,
        args.root_option_bound_iterations,
        args.conditional_refresh_iterations,
        args.boundary_condensed_iterations,
        args.anytime_trace_max_points,
    )
    if any(value <= 0 for value in positive):
        parser.error("scaling capacities and iterations must be positive")
    if args.fair_child_admission_slots < 0:
        parser.error("--fair-child-admission-slots must be nonnegative")
    if (
        not math.isfinite(args.bound_order_quantum)
        or args.bound_order_quantum <= 0.0
    ):
        parser.error("--bound-order-quantum must be finite and positive")
    args.gap_targets = tuple(
        sorted(set(args.gap_targets or (0.05, 0.10, 0.20)))
    )
    if any(
        not math.isfinite(target) or not 0.0 < target < 1.0
        for target in args.gap_targets
    ):
        parser.error("--gap-target must lie strictly between zero and one")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if not args.resume:
            parser.error("nonempty --output-dir requires --resume")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    provenance = _git_provenance()
    if provenance["tracked_dirty"] and not args.allow_dirty:
        raise RuntimeError(
            "scaling requires a clean tracked tree; use --allow-dirty only "
            "for runner development"
        )
    jobs = build_jobs(args)
    if args.dry_run:
        for job in jobs:
            print(" ".join(job.command))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "suite_id": args.suite_id,
        "status": "running",
        "created_at_utc": _utc_now(),
        "source_provenance": provenance,
        "arguments": {
            key: (
                [asdict(cell) for cell in value]
                if key == "cells"
                else str(value)
                if isinstance(value, Path)
                else value
            )
            for key, value in vars(args).items()
        },
        "jobs": [
            {
                "job_id": job.job_id,
                "cell": asdict(job.cell),
                "variant": job.variant,
                "output_json": str(job.output_json),
                "log_path": str(job.log_path),
                "command": list(job.command),
                "status": "planned",
            }
            for job in jobs
        ],
    }
    if args.resume and manifest_path.is_file():
        old = _load_payload(manifest_path)
        old_source = old.get("source_provenance")
        if (
            not isinstance(old_source, Mapping)
            or old_source.get("revision") != provenance["revision"]
            or old_source.get("tracked_diff_sha256")
            != provenance["tracked_diff_sha256"]
        ):
            raise RuntimeError("resume source revision does not match")
    _write_json(manifest_path, manifest)

    try:
        for job, record in zip(jobs, manifest["jobs"], strict=True):
            if _git_provenance() != provenance:
                raise RuntimeError("tracked source changed during scaling")
            record["status"] = "running"
            record["started_at_utc"] = _utc_now()
            _write_json(manifest_path, manifest)
            result = _run_job(job, args)
            record.update(result)
            record["finished_at_utc"] = _utc_now()
            _write_json(manifest_path, manifest)
        job_index = {(job.cell, job.variant): job for job in jobs}
        payloads = {
            key: _load_payload(job.output_json)
            for key, job in job_index.items()
        }
        summary = summarize_payloads(
            payloads,
            jobs=job_index,
            args=args,
        )
        _write_json(args.output_dir / "summary.json", summary)
        _atomic_write(
            args.output_dir / "pairs.csv",
            _csv_text(summary["pairs"]),
        )
    except Exception as exception:
        manifest["status"] = "failed"
        manifest["failure"] = str(exception)
        manifest["failed_at_utc"] = _utc_now()
        _write_json(manifest_path, manifest)
        raise

    manifest["status"] = "completed"
    manifest["completed_at_utc"] = _utc_now()
    manifest["summary_sha256"] = _sha256(args.output_dir / "summary.json")
    manifest["pairs_sha256"] = _sha256(args.output_dir / "pairs.csv")
    _write_json(manifest_path, manifest)
    print(
        f"completed pairs={summary['pair_count']} "
        f"summary={args.output_dir / 'summary.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
