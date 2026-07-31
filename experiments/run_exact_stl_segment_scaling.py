"""Run paired warm scaling cells for compressed STL segment bounds."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "experiments" / "exact_stl_benchmark_worker.py"
SCENES = (
    "weaving_patrol",
    "moving_until",
    "multi_task_merge",
    "warehouse_dag",
)
VARIANTS = ("baseline", "parametric")
SCHEMA_VERSION = "exact-stl-segment-scaling-v1"
WORKER_SCHEMA_VERSION = "exact-stl-benchmark-worker-v1"
RECORD_SCHEMA_VERSION = "exact-stl-benchmark-record-v1"
SEGMENT_CONFIG_KEYS = {
    "root_segment_bounds",
    "root_segment_cheap_iterations",
    "root_segment_duration_bucket_size",
    "root_segment_lazy_activation_rounds",
    "root_segment_lazy_bounds",
    "root_segment_lazy_max_classes",
    "root_segment_parametric_bounds",
    "root_segment_refine_iterations",
    "root_segment_refine_rounds",
    "segment_frontier_refresh",
    "segment_frontier_refresh_max_classes",
    "segment_frontier_refresh_wave_size",
}


@dataclass(frozen=True, order=True)
class ScalingCell:
    scene: str
    horizon: int
    seed: int

    @property
    def cell_id(self) -> str:
        return f"{self.scene}-T{self.horizon}-seed{self.seed}"


@dataclass(frozen=True)
class ScalingJob:
    cell: ScalingCell
    variant: str
    job_id: str
    output_json: Path
    log_path: Path
    command: tuple[str, ...]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write(
        path,
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )


def _git_output(*arguments: str) -> str:
    completed = subprocess.run(
        ("git", *arguments),
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    return completed.stdout


def _git_provenance() -> dict[str, Any]:
    revision = _git_output("rev-parse", "HEAD").strip()
    tracked = _git_output(
        "status", "--porcelain", "--untracked-files=no"
    )
    diff = subprocess.run(
        ("git", "diff", "--binary", "HEAD", "--"),
        cwd=ROOT,
        check=True,
        capture_output=True,
        timeout=10.0,
    ).stdout
    return {
        "revision": revision,
        "tracked_dirty": bool(tracked.strip()),
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
    }


def parse_cell(value: str) -> ScalingCell:
    fields = value.split(":")
    if len(fields) != 3:
        raise argparse.ArgumentTypeError(
            "cells must have the form SCENE:HORIZON:SEED"
        )
    scene = fields[0]
    if scene not in SCENES:
        raise argparse.ArgumentTypeError(f"unsupported scaling scene: {scene}")
    try:
        horizon = int(fields[1])
        seed = int(fields[2])
    except ValueError as exception:
        raise argparse.ArgumentTypeError(
            "cell horizon and seed must be integers"
        ) from exception
    if horizon <= 0 or seed < 0:
        raise argparse.ArgumentTypeError(
            "cell horizon must be positive and seed nonnegative"
        )
    return ScalingCell(scene, horizon, seed)


def _common_worker_arguments(args: argparse.Namespace) -> tuple[str, ...]:
    return (
        "--page-size",
        str(args.page_size),
        "--frontier-wave-size",
        str(args.frontier_wave_size),
        "--device-batch-size",
        str(args.device_batch_size),
        "--child-admission-budget",
        str(args.child_admission_budget),
        "--no-adaptive-child-admission",
        "--prepared-node-rows",
        "--reuse-prepared-problem",
        "--deterministic-bound-ordering",
        "--bound-order-quantum",
        repr(args.bound_order_quantum),
        "--record-anytime-trace",
        "--anytime-trace-max-points",
        str(args.anytime_trace_max_points),
        "--no-record-proof-trace",
        "--mixed-precision-probes",
        "--no-mixed-precision-polish",
        "--root-option-bounds",
        "--root-option-bound-iterations",
        str(args.root_option_bound_iterations),
        "--root-additive-schemes",
        "window",
        "--no-root-transition-bounds",
        "--event-reachability",
        "--no-bound-nogoods",
        "--conditional-bound-refresh",
        "--conditional-refresh-iterations",
        str(args.conditional_refresh_iterations),
        "--conditional-refresh-wave-size",
        "2",
        "--conditional-refresh-max-nodes",
        "8",
        "--conditional-refresh-options-per-group",
        "2",
        "--max-nodes",
        str(args.max_nodes),
        "--probe-iterations",
        str(args.probe_iterations),
        "--lookahead-groups",
        "1",
        "--objective-tolerance",
        "0.001",
        "--primal-heuristic-attempts",
        "4",
        "--primal-heuristic-candidates",
        "64",
        "--accept-validated-max-iter-primals",
        "--route-primal-rescue-lanes",
        "0",
        "--relaxation-completions",
        "64",
        "--completion-polishes",
        "8",
        "--completion-max-unresolved-events",
        "0",
        "--violation-branching",
        "--branch-partition-strategy",
        "adaptive",
        "--polish-iterations",
        "900",
        "--leaf-polish-iterations",
        "900",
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
        raise ValueError(f"unknown scaling variant: {variant}")
    segment = (
        (
            "--root-segment-bounds",
            "--root-segment-parametric-bounds",
            "--no-root-segment-lazy-bounds",
            "--root-segment-cheap-iterations",
            "200",
            "--root-segment-refine-iterations",
            "2000",
            "--root-segment-refine-rounds",
            "0",
            "--root-segment-duration-bucket-size",
            "4",
            "--no-segment-frontier-refresh",
        )
        if variant == "parametric"
        else (
            "--no-root-segment-bounds",
            "--no-root-segment-parametric-bounds",
            "--no-root-segment-lazy-bounds",
            "--no-segment-frontier-refresh",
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
        str(getattr(args, "repetitions", 1)),
        "--segment-warm-numeric-repetitions",
        str(getattr(args, "repetitions", 1)),
        "--scene",
        cell.scene,
        "--T",
        str(cell.horizon),
        "--seed",
        str(cell.seed),
        *_common_worker_arguments(args),
        *segment,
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


def _finite_trace_value(value: Any) -> float | None:
    if (
        isinstance(value, Mapping)
        and value.get("kind") == "finite"
        and isinstance(value.get("value"), (int, float))
    ):
        result = float(value["value"])
        return result if math.isfinite(result) else None
    return None


def _first_trace_upper_bound(record: Mapping[str, Any]) -> float | None:
    trace = record.get("anytime_trace")
    if not isinstance(trace, Mapping):
        return None
    for point in trace.get("points", ()):
        if isinstance(point, Mapping):
            value = _finite_trace_value(point.get("objective_upper_bound"))
            if value is not None:
                return value
    return None


def _safe_ratio(numerator: float | int, denominator: float | int) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def _time_to_gap(
    record: Mapping[str, Any],
    target: float,
    *,
    prefix_seconds: float,
) -> float | None:
    trace = record.get("anytime_trace")
    if not isinstance(trace, Mapping):
        return None
    for point in trace.get("points", ()):
        if not isinstance(point, Mapping):
            continue
        gap = _finite_trace_value(point.get("relative_gap"))
        elapsed_ms = point.get("elapsed_ms")
        if (
            gap is not None
            and gap <= target + 1e-12
            and isinstance(elapsed_ms, (int, float))
            and math.isfinite(float(elapsed_ms))
        ):
            return prefix_seconds + 1e-3 * float(elapsed_ms)
    return None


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
    repetitions = int(getattr(args, "repetitions", 1))
    if not isinstance(records, list) or len(records) != repetitions:
        raise ValueError(f"worker record count mismatch: {job.job_id}")
    expected_segment = job.variant == "parametric"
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
        if (
            not isinstance(config, Mapping)
            or not isinstance(stats, Mapping)
            or not isinstance(timing, Mapping)
        ):
            raise ValueError(f"benchmark record is incomplete: {job.job_id}")
        if bool(config.get("root_segment_bounds")) != expected_segment:
            raise ValueError(f"segment variant mismatch: {job.job_id}")
        if expected_segment:
            if (
                config.get("root_segment_parametric_bounds") is not True
                or config.get("root_segment_refine_rounds") != 0
                or config.get("segment_frontier_refresh") is not False
            ):
                raise ValueError(
                    f"parametric configuration mismatch: {job.job_id}"
                )
            class_count = int(stats.get("segment_bound_classes", 0))
            valid_count = int(stats.get("segment_bound_valid_classes", 0))
            warm = timing.get("prepared_segment_warm_numeric")
            if not isinstance(warm, Mapping):
                warm = payload.get("prepared_segment_warm_numeric")
            if (
                class_count <= 0
                or valid_count != class_count
                or not isinstance(warm, Mapping)
            ):
                raise ValueError(f"unverified segment classes: {job.job_id}")
            bound = float(warm["full_lower_bound"])
            incumbent = float(record["objective_upper_bound"])
            if not math.isfinite(bound) or bound > incumbent + 1e-6:
                raise ValueError(
                    f"segment bound exceeds incumbent: {job.job_id}"
                )
    return tuple(records)


def _record_metrics(
    payload: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    cell: ScalingCell,
    variant: str,
    gap_targets: Sequence[float],
) -> dict[str, Any]:
    stats = record["stats"]
    timing = record["timing"]
    warm = timing.get("prepared_segment_warm_numeric")
    if not isinstance(warm, Mapping):
        warm = payload.get("prepared_segment_warm_numeric")
    class_seconds = (
        float(warm["total_numeric_seconds"])
        if isinstance(warm, Mapping)
        else 0.0
    )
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
        "class_seconds": class_seconds,
        "total_warm_algorithm_seconds": solver_seconds + class_seconds,
        "nodes_processed": int(stats["nodes_processed"]),
        "probe_lanes": int(stats["probe_lanes"]),
        "bound_prunes": int(stats["bound_prunes"]),
        "root_bound_lifts": int(stats["root_bound_table_node_lifts"]),
        "segment_classes": int(stats["segment_bound_classes"]),
        "segment_raw_factors": int(stats["segment_bound_raw_factors"]),
        "segment_transition_classes": int(
            stats["segment_bound_transition_classes"]
        ),
        "segment_valid_classes": int(stats["segment_bound_valid_classes"]),
        "segment_dp_evaluations": int(stats["segment_bound_dp_evaluations"]),
        "segment_dp_lifts": int(stats["segment_bound_dp_lifts"]),
        "segment_root_bound": (
            float(warm["full_lower_bound"])
            if isinstance(warm, Mapping)
            else None
        ),
    }
    for target in gap_targets:
        label = f"time_to_gap_{100.0 * target:g}_seconds"
        result[label] = _time_to_gap(
            record,
            target,
            prefix_seconds=class_seconds,
        )
    return result


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("a percentile requires at least one sample")
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return (1.0 - weight) * ordered[lower] + weight * ordered[upper]


def _sample_summary(values: Sequence[float]) -> dict[str, Any]:
    samples = tuple(float(value) for value in values)
    if not samples or any(not math.isfinite(value) for value in samples):
        raise ValueError("timing summaries require finite samples")
    return {
        "count": len(samples),
        "minimum": min(samples),
        "q1": _percentile(samples, 0.25),
        "median": statistics.median(samples),
        "q3": _percentile(samples, 0.75),
        "maximum": max(samples),
        "mean": statistics.fmean(samples),
        "sample_standard_deviation": (
            statistics.stdev(samples) if len(samples) > 1 else 0.0
        ),
    }


def _bootstrap_ratio_interval(
    numerator: Sequence[float],
    denominator: Sequence[float],
    *,
    seed_text: str,
    samples: int = 2000,
) -> tuple[float, float]:
    if not numerator or not denominator or samples <= 0:
        raise ValueError("bootstrap ratio inputs must be nonempty")
    seed = int.from_bytes(
        hashlib.sha256(seed_text.encode("utf-8")).digest()[:8],
        "little",
    )
    randomizer = random.Random(seed)
    ratios = []
    for _ in range(samples):
        numerator_sample = [
            randomizer.choice(numerator) for _ in range(len(numerator))
        ]
        denominator_sample = [
            randomizer.choice(denominator) for _ in range(len(denominator))
        ]
        ratio = _safe_ratio(
            statistics.median(numerator_sample),
            statistics.median(denominator_sample),
        )
        if ratio is None or not math.isfinite(ratio):
            raise ValueError("bootstrap timing ratio is not finite")
        ratios.append(ratio)
    return _percentile(ratios, 0.025), _percentile(ratios, 0.975)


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
                    payload,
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
        for repetition in range(int(getattr(args, "repetitions", 1))):
            baseline = row_index[
                cell.scene,
                cell.horizon,
                cell.seed,
                "baseline",
                repetition,
            ]
            parametric = row_index[
                cell.scene,
                cell.horizon,
                cell.seed,
                "parametric",
                repetition,
            ]
            baseline_record = records[cell, "baseline", repetition]
            parametric_record = records[cell, "parametric", repetition]
            baseline_config = {
                key: value
                for key, value in baseline_record["solver_config"].items()
                if key not in SEGMENT_CONFIG_KEYS
            }
            parametric_config = {
                key: value
                for key, value in parametric_record["solver_config"].items()
                if key not in SEGMENT_CONFIG_KEYS
            }
            if baseline_config != parametric_config:
                raise ValueError(
                    f"non-segment configuration mismatch: {cell.cell_id}"
                )
            if (
                baseline_record["objective_semantics"]
                != parametric_record["objective_semantics"]
                or baseline_record["objective_offset"]
                != parametric_record["objective_offset"]
            ):
                raise ValueError(f"objective mismatch: {cell.cell_id}")
            target = baseline["relative_gap"]
            parametric_prefix = parametric["class_seconds"]
            pair = {
                "cell_id": cell.cell_id,
                "scene": cell.scene,
                "horizon": cell.horizon,
                "seed": cell.seed,
                "repetition": repetition,
                "baseline_gap": baseline["relative_gap"],
                "parametric_gap": parametric["relative_gap"],
                "gap_change": (
                    parametric["relative_gap"] - baseline["relative_gap"]
                ),
                "baseline_lower_bound": baseline["lower_bound"],
                "parametric_lower_bound": parametric["lower_bound"],
                "baseline_upper_bound": baseline["upper_bound"],
                "parametric_upper_bound": parametric["upper_bound"],
                "same_initial_upper_bound": (
                    baseline["initial_upper_bound"]
                    == parametric["initial_upper_bound"]
                ),
                "baseline_solver_seconds": baseline["solver_seconds"],
                "parametric_solver_seconds": parametric["solver_seconds"],
                "baseline_class_seconds": baseline["class_seconds"],
                "parametric_class_seconds": parametric["class_seconds"],
                "baseline_total_seconds": baseline[
                    "total_warm_algorithm_seconds"
                ],
                "parametric_total_seconds": parametric[
                    "total_warm_algorithm_seconds"
                ],
                "prepared_solve_speedup": _safe_ratio(
                    baseline["solver_seconds"],
                    parametric["solver_seconds"],
                ),
                "total_speedup": _safe_ratio(
                    baseline["total_warm_algorithm_seconds"],
                    parametric["total_warm_algorithm_seconds"],
                ),
                "baseline_probe_lanes": baseline["probe_lanes"],
                "parametric_probe_lanes": parametric["probe_lanes"],
                "probe_ratio": _safe_ratio(
                    parametric["probe_lanes"],
                    baseline["probe_lanes"],
                ),
                "baseline_bound_prunes": baseline["bound_prunes"],
                "parametric_bound_prunes": parametric["bound_prunes"],
                "segment_classes": parametric["segment_classes"],
                "segment_raw_factors": parametric["segment_raw_factors"],
                "compression_ratio": _safe_ratio(
                    parametric["segment_raw_factors"],
                    parametric["segment_classes"],
                ),
                "segment_root_bound": parametric["segment_root_bound"],
                "segment_dp_lifts": parametric["segment_dp_lifts"],
                "baseline_time_to_own_final_gap_seconds": _time_to_gap(
                    baseline_record,
                    target,
                    prefix_seconds=0.0,
                ),
                "parametric_time_to_baseline_final_gap_seconds": _time_to_gap(
                    parametric_record,
                    target,
                    prefix_seconds=parametric_prefix,
                ),
            }
            for gap_target in args.gap_targets:
                label = f"time_to_gap_{100.0 * gap_target:g}_seconds"
                pair[f"baseline_{label}"] = baseline[label]
                pair[f"parametric_{label}"] = parametric[label]
            pairs.append(pair)

    aggregates = []
    for cell in sorted(args.cells):
        samples = [
            pair for pair in pairs
            if (
                pair["scene"],
                pair["horizon"],
                pair["seed"],
            ) == (cell.scene, cell.horizon, cell.seed)
        ]
        baseline_solver = [
            pair["baseline_solver_seconds"] for pair in samples
        ]
        parametric_solver = [
            pair["parametric_solver_seconds"] for pair in samples
        ]
        baseline_total = [
            pair["baseline_total_seconds"] for pair in samples
        ]
        parametric_total = [
            pair["parametric_total_seconds"] for pair in samples
        ]
        fresh_interval = _bootstrap_ratio_interval(
            baseline_total,
            parametric_total,
            seed_text=f"{cell.cell_id}:fresh",
        )
        prepared_interval = _bootstrap_ratio_interval(
            baseline_solver,
            parametric_solver,
            seed_text=f"{cell.cell_id}:prepared",
        )
        first = samples[0]
        aggregates.append(
            {
                "cell_id": cell.cell_id,
                "scene": cell.scene,
                "horizon": cell.horizon,
                "seed": cell.seed,
                "repetitions": len(samples),
                "baseline_solver_seconds": _sample_summary(
                    baseline_solver
                ),
                "parametric_solver_seconds": _sample_summary(
                    parametric_solver
                ),
                "parametric_class_seconds": _sample_summary(
                    [pair["parametric_class_seconds"] for pair in samples]
                ),
                "baseline_total_seconds": _sample_summary(
                    baseline_total
                ),
                "parametric_total_seconds": _sample_summary(
                    parametric_total
                ),
                "prepared_solve_speedup": _safe_ratio(
                    statistics.median(baseline_solver),
                    statistics.median(parametric_solver),
                ),
                "prepared_solve_speedup_bootstrap_95": list(
                    prepared_interval
                ),
                "fresh_numeric_speedup": _safe_ratio(
                    statistics.median(baseline_total),
                    statistics.median(parametric_total),
                ),
                "fresh_numeric_speedup_bootstrap_95": list(
                    fresh_interval
                ),
                "gap_change": _sample_summary(
                    [pair["gap_change"] for pair in samples]
                ),
                "probe_ratio": _sample_summary(
                    [pair["probe_ratio"] for pair in samples]
                ),
                "same_initial_upper_bound": all(
                    pair["same_initial_upper_bound"] for pair in samples
                ),
                "segment_classes": first["segment_classes"],
                "segment_raw_factors": first["segment_raw_factors"],
                "compression_ratio": first["compression_ratio"],
                "segment_root_bound": _sample_summary(
                    [pair["segment_root_bound"] for pair in samples]
                ),
                "segment_dp_lifts": _sample_summary(
                    [pair["segment_dp_lifts"] for pair in samples]
                ),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "suite_id": args.suite_id,
        "backend": args.backend,
        "gap_targets": list(args.gap_targets),
        "cell_count": len(args.cells),
        "repetitions": int(getattr(args, "repetitions", 1)),
        "row_count": len(rows),
        "pair_count": len(pairs),
        "aggregate_count": len(aggregates),
        "rows": rows,
        "pairs": pairs,
        "aggregates": aggregates,
    }


def _csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return ""
    stream = io.StringIO()
    writer = csv.DictWriter(
        stream,
        fieldnames=tuple(rows[0]),
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _load_payload(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"worker payload is not an object: {path}")
    return payload


def preserve_interrupted_log(path: Path) -> Path | None:
    """Move a partial worker log aside without mixing timed attempts."""
    if not path.is_file():
        return None
    attempt = 1
    while True:
        candidate = path.with_name(
            f"{path.stem}.interrupted-{attempt}{path.suffix}"
        )
        if not candidate.exists():
            path.replace(candidate)
            return candidate
        attempt += 1


def _write_summary(
    args: argparse.Namespace,
    jobs: Sequence[ScalingJob],
) -> dict[str, Any]:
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
    return summary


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
    print(
        f"run {job.job_id} variant={job.variant}",
        flush=True,
    )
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
            f"scaling job failed: {job.job_id}; log={job.log_path}"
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
        description="Run paired prepared baseline/parametric STL scaling cells"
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
    parser.add_argument("--suite-id", default="m11-segment-scaling")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--max-nodes", type=int, default=64)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--frontier-wave-size", type=int, default=16)
    parser.add_argument("--device-batch-size", type=int, default=16)
    parser.add_argument("--child-admission-budget", type=int, default=4)
    parser.add_argument("--probe-iterations", type=int, default=80)
    parser.add_argument("--root-option-bound-iterations", type=int, default=2000)
    parser.add_argument("--conditional-refresh-iterations", type=int, default=160)
    parser.add_argument("--bound-order-quantum", type=float, default=1e-4)
    parser.add_argument("--anytime-trace-max-points", type=int, default=256)
    parser.add_argument(
        "--gap-target",
        dest="gap_targets",
        action="append",
        type=float,
        default=None,
    )
    parser.add_argument("--order-seed", type=int, default=20260728)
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
        args.anytime_trace_max_points,
    )
    if any(value <= 0 for value in positive):
        parser.error("scaling capacities and iterations must be positive")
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
        summary = _write_summary(args, jobs)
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
