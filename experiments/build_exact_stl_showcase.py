from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "example_outputs" / "exact_stl_showcase" / "showcase-data.js"
DEFAULT_ASSETS = ROOT / "example_outputs" / "exact_stl_showcase" / "assets"
DEFAULT_REPLAY = ROOT / "example_outputs" / "exact_gpu_stl_replay_results.csv"

WORKER_SCHEMA = "exact-stl-benchmark-worker-v1"
RECORD_SCHEMA = "exact-stl-benchmark-record-v1"
OUTPUT_SCHEMA = "exact-stl-showcase-v1"
DIRECT_SCHEMA = "exact-stl-theory-summary-v1"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
BACKENDS = {"cpu", "cuda"}
TIMING_MODES = {"cold", "warm"}
SOLVE_STATUSES = {
    "OPTIMAL_TOLERANCE",
    "NODE_LIMIT",
    "INFEASIBLE",
    "NUMERICAL_UNKNOWN",
}


class ShowcaseDataError(ValueError):
    """Raised when evidence cannot support the requested showcase output."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ShowcaseDataError(f"cannot read JSON {path}: {error}") from error
    if not isinstance(value, Mapping):
        raise ShowcaseDataError(f"JSON root must be an object: {path}")
    return value


def _require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ShowcaseDataError(f"{field} must be an object")
    return value


def _require_list(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list):
        raise ShowcaseDataError(f"{field} must be an array")
    return value


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ShowcaseDataError(f"{field} must be a non-empty string")
    return value


def _require_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise ShowcaseDataError(f"{field} must be boolean")
    return value


def _number(value: Any, field: str, *, finite: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ShowcaseDataError(f"{field} must be numeric")
    result = float(value)
    if finite and not math.isfinite(result):
        raise ShowcaseDataError(f"{field} must be finite")
    return result


def _integer(value: Any, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ShowcaseDataError(f"{field} must be an integer >= {minimum}")
    return value


def _validate_revision(value: Any, field: str) -> str:
    revision = _require_string(value, field)
    if len(revision) < 7 or any(character not in "0123456789abcdef" for character in revision.lower()):
        raise ShowcaseDataError(f"{field} must be a Git hexadecimal revision")
    return revision


def _validate_hash(value: Any, field: str) -> str:
    digest = _require_string(value, field).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ShowcaseDataError(f"{field} must be a SHA-256 digest")
    return digest


def _canonical_backend(value: Any, field: str) -> str:
    backend = _require_string(value, field).lower()
    if backend == "gpu":
        backend = "cuda"
    if backend not in BACKENDS:
        raise ShowcaseDataError(f"{field} must identify cpu or cuda")
    return backend


def _validate_validation(
    validation: Any,
    *,
    accepted: Any | None,
    field: str,
) -> Mapping[str, Any]:
    record = _require_mapping(validation, field)
    if accepted is not None and not _require_bool(accepted, f"{field}_accepted"):
        raise ShowcaseDataError(f"{field} was not accepted")
    if not _require_bool(record.get("valid"), f"{field}.valid"):
        raise ShowcaseDataError(f"{field} is not valid")
    for name in (
        "minimum_stl_robustness",
        "certified_obstacle_clearance_lower_bound",
    ):
        if name in record:
            _number(record[name], f"{field}.{name}")
    return record


def _validate_worker_record(
    record: Any,
    *,
    source: Path,
    index: int,
) -> dict[str, Any]:
    prefix = f"{source}: records[{index}]"
    item = _require_mapping(record, prefix)
    if item.get("schema_version") != RECORD_SCHEMA:
        raise ShowcaseDataError(f"{prefix} has unsupported record schema")

    backend = _canonical_backend(item.get("requested_backend"), f"{prefix}.requested_backend")
    actual_backend = _canonical_backend(item.get("default_backend"), f"{prefix}.default_backend")
    if backend != actual_backend:
        raise ShowcaseDataError(f"{prefix} requested/default backend mismatch")
    devices = _require_list(item.get("devices"), f"{prefix}.devices")
    if not devices:
        raise ShowcaseDataError(f"{prefix}.devices must not be empty")
    expected_platform = "gpu" if backend == "cuda" else "cpu"
    for device_index, raw_device in enumerate(devices):
        device = _require_mapping(raw_device, f"{prefix}.devices[{device_index}]")
        platform = _require_string(
            device.get("platform"),
            f"{prefix}.devices[{device_index}].platform",
        ).lower()
        if platform != expected_platform:
            raise ShowcaseDataError(f"{prefix} device/backend mismatch")
    if not _require_bool(item.get("fp64_enabled"), f"{prefix}.fp64_enabled"):
        raise ShowcaseDataError(f"{prefix} did not enable FP64")

    git = _require_mapping(item.get("git"), f"{prefix}.git")
    revision = _validate_revision(git.get("revision"), f"{prefix}.git.revision")
    if _require_bool(git.get("tracked_dirty"), f"{prefix}.git.tracked_dirty"):
        raise ShowcaseDataError(f"{prefix} was produced from a dirty tracked tree")

    if item.get("incumbent_obstacle_gate") != "continuous":
        raise ShowcaseDataError(f"{prefix} must use continuous obstacle validation")
    validation = _validate_validation(
        item.get("validation"),
        accepted=item.get("validation_accepted"),
        field=f"{prefix}.validation",
    )
    timing = _require_mapping(item.get("timing"), f"{prefix}.timing")
    wall = _number(timing.get("wall_solver_seconds"), f"{prefix}.timing.wall_solver_seconds")
    if wall <= 0.0:
        raise ShowcaseDataError(f"{prefix} wall time must be positive")
    if not _require_bool(
        timing.get("device_timings_synchronized"),
        f"{prefix}.timing.device_timings_synchronized",
    ):
        raise ShowcaseDataError(f"{prefix} has unsynchronized device timing")

    stats = _require_mapping(item.get("stats"), f"{prefix}.stats")
    assignments = _require_list(item.get("event_assignments"), f"{prefix}.event_assignments")
    fingerprints = _require_list(
        item.get("certificate_fingerprints"),
        f"{prefix}.certificate_fingerprints",
    )
    solver_config = _require_mapping(item.get("solver_config"), f"{prefix}.solver_config")
    config_hash = _validate_hash(
        item.get("solver_config_sha256"),
        f"{prefix}.solver_config_sha256",
    )
    if _json_sha256(solver_config) != config_hash:
        raise ShowcaseDataError(f"{prefix} solver_config hash mismatch")

    timing_mode = _require_string(item.get("timing_mode"), f"{prefix}.timing_mode")
    if timing_mode not in TIMING_MODES:
        raise ShowcaseDataError(f"{prefix}.timing_mode is unsupported")
    status = _require_string(item.get("status"), f"{prefix}.status")
    if status not in SOLVE_STATUSES:
        raise ShowcaseDataError(f"{prefix}.status is unsupported")

    normalized = {
        "source": _display_path(source),
        "source_sha256": _sha256(source),
        "revision": revision,
        "suite_id": _require_string(item.get("suite_id"), f"{prefix}.suite_id"),
        "job_id": _require_string(item.get("job_id"), f"{prefix}.job_id"),
        "timing_mode": timing_mode,
        "repetition": _integer(item.get("repetition"), f"{prefix}.repetition"),
        "scene": _require_string(item.get("scene"), f"{prefix}.scene"),
        "horizon": _integer(item.get("horizon"), f"{prefix}.horizon", minimum=1),
        "seed": _integer(item.get("seed"), f"{prefix}.seed"),
        "backend": backend,
        "status": status,
        "solver_config_sha256": config_hash,
        "solver_config": dict(solver_config),
        "task_complexity": dict(_require_mapping(item.get("task_complexity"), f"{prefix}.task_complexity")),
        "wall_solver_seconds": wall,
        "solver_internal_seconds": _number(
            timing.get("solver_internal_seconds"),
            f"{prefix}.timing.solver_internal_seconds",
        ),
        "timing_breakdown_seconds": dict(
            _require_mapping(timing.get("breakdown_seconds"), f"{prefix}.timing.breakdown_seconds")
        ),
        "objective_upper_bound": _number(
            item.get("objective_upper_bound"),
            f"{prefix}.objective_upper_bound",
        ),
        "objective_lower_bound": _number(
            item.get("objective_lower_bound"),
            f"{prefix}.objective_lower_bound",
        ),
        "relative_gap": _number(item.get("relative_gap"), f"{prefix}.relative_gap"),
        "validation": dict(validation),
        "event_assignments": assignments,
        "obstacle_assignment_count": _integer(
            item.get("obstacle_assignment_count"),
            f"{prefix}.obstacle_assignment_count",
        ),
        "certificate_fingerprints": fingerprints,
        "stats": dict(stats),
        "anytime_trace": item.get("anytime_trace"),
    }
    return normalized


def load_worker_outputs(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        payload = _read_json(path)
        if payload.get("schema_version") != WORKER_SCHEMA:
            raise ShowcaseDataError(f"{path} has unsupported worker schema")
        raw_records = _require_list(payload.get("records"), f"{path}.records")
        if payload.get("record_count") != len(raw_records):
            raise ShowcaseDataError(f"{path} record_count mismatch")
        requested = _canonical_backend(
            payload.get("requested_backend"),
            f"{path}.requested_backend",
        )
        timing_mode = _require_string(payload.get("timing_mode"), f"{path}.timing_mode")
        if timing_mode not in TIMING_MODES:
            raise ShowcaseDataError(f"{path}.timing_mode is unsupported")
        suite_id = _require_string(payload.get("suite_id"), f"{path}.suite_id")
        job_id = _require_string(payload.get("job_id"), f"{path}.job_id")
        for index, raw in enumerate(raw_records):
            record = _validate_worker_record(raw, source=path, index=index)
            if (
                record["backend"] != requested
                or record["timing_mode"] != timing_mode
                or record["suite_id"] != suite_id
                or record["job_id"] != job_id
            ):
                raise ShowcaseDataError(f"{path} envelope/record mismatch")
            records.append(record)
    return records


_SEARCH_STATS = (
    "nodes_created",
    "nodes_processed",
    "frontier_waves",
    "probe_batches",
    "probe_lanes",
    "padded_lanes",
    "certificate_prunes",
    "bound_prunes",
    "literal_cuts",
    "learned_nogoods",
    "exact_polish_batches",
    "exact_polish_lanes",
)


def _pair_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        record["revision"],
        record["scene"],
        record["horizon"],
        record["seed"],
        record["timing_mode"],
        record["repetition"],
        record["solver_config_sha256"],
    )


def _search_divergence(cpu: Mapping[str, Any], cuda: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    for field in ("status", "event_assignments", "obstacle_assignment_count", "certificate_fingerprints"):
        if cpu[field] != cuda[field]:
            reasons.append(field)
    if cpu["task_complexity"] != cuda["task_complexity"]:
        reasons.append("task_complexity")
    for field in _SEARCH_STATS:
        if cpu["stats"].get(field) != cuda["stats"].get(field):
            reasons.append(f"stats.{field}")
    return reasons


def build_benchmark_pairs(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = {}
    for record in records:
        key = _pair_key(record)
        backend_records = grouped.setdefault(key, {})
        backend = str(record["backend"])
        if backend in backend_records:
            raise ShowcaseDataError(f"duplicate {backend} benchmark record for {key}")
        backend_records[backend] = record

    pairs: list[dict[str, Any]] = []
    for key in sorted(grouped, key=lambda value: tuple(map(str, value))):
        backend_records = grouped[key]
        if set(backend_records) != BACKENDS:
            continue
        cpu = backend_records["cpu"]
        cuda = backend_records["cuda"]
        reasons = _search_divergence(cpu, cuda)
        work_matched = not reasons
        pairs.append(
            {
                "revision": cpu["revision"],
                "scene": cpu["scene"],
                "horizon": cpu["horizon"],
                "seed": cpu["seed"],
                "timing_mode": cpu["timing_mode"],
                "repetition": cpu["repetition"],
                "solver_config_sha256": cpu["solver_config_sha256"],
                "work_matched": work_matched,
                "divergence_reasons": reasons,
                "cpu_wall_seconds": cpu["wall_solver_seconds"],
                "cuda_wall_seconds": cuda["wall_solver_seconds"],
                "cpu_over_cuda_speedup": (
                    cpu["wall_solver_seconds"] / cuda["wall_solver_seconds"]
                    if work_matched
                    else None
                ),
            }
        )
    return pairs


def _parse_csv_bool(value: str, field: str) -> bool:
    lowered = value.strip().lower()
    if lowered not in {"true", "false"}:
        raise ShowcaseDataError(f"{field} must be true or false")
    return lowered == "true"


def _csv_float(row: Mapping[str, str], field: str, source: Path, index: int) -> float:
    try:
        result = float(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ShowcaseDataError(f"{source}: row {index} has invalid {field}") from error
    if not math.isfinite(result):
        raise ShowcaseDataError(f"{source}: row {index} has non-finite {field}")
    return result


def _csv_int(row: Mapping[str, str], field: str, source: Path, index: int) -> int:
    value = _csv_float(row, field, source, index)
    if value < 0 or not value.is_integer():
        raise ShowcaseDataError(f"{source}: row {index} has invalid {field}")
    return int(value)


def load_replay_csvs(paths: Iterable[Path]) -> list[dict[str, Any]]:
    required = {
        "cohort", "scene", "horizon", "seed", "repetitions", "page_size",
        "lane_count", "need_full_lanes", "probe_iterations",
        "mixed_precision_probes", "cpu_wall_median_s", "cuda_wall_median_s",
        "cpu_probe_device_median_s", "cuda_probe_device_median_s",
        "counter_match", "discrete_output_match", "workload_sha256",
        "prepared_problem_sha256", "solver_config_sha256", "revision",
    }
    records: list[dict[str, Any]] = []
    for path in paths:
        try:
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None or not required <= set(reader.fieldnames):
                    raise ShowcaseDataError(f"{path} has unsupported replay CSV schema")
                rows = list(reader)
        except (OSError, UnicodeError, csv.Error) as error:
            raise ShowcaseDataError(f"cannot read replay CSV {path}: {error}") from error
        if not rows:
            raise ShowcaseDataError(f"{path} contains no replay evidence")
        source_hash = _sha256(path)
        for index, row in enumerate(rows, start=2):
            counter_match = _parse_csv_bool(row["counter_match"], f"{path}:{index}.counter_match")
            output_match = _parse_csv_bool(
                row["discrete_output_match"],
                f"{path}:{index}.discrete_output_match",
            )
            work_matched = counter_match and output_match
            cpu_wall = _csv_float(row, "cpu_wall_median_s", path, index)
            cuda_wall = _csv_float(row, "cuda_wall_median_s", path, index)
            if cpu_wall <= 0.0 or cuda_wall <= 0.0:
                raise ShowcaseDataError(f"{path}: row {index} wall times must be positive")
            records.append(
                {
                    "source": _display_path(path),
                    "source_sha256": source_hash,
                    "revision": _validate_revision(row["revision"], f"{path}:{index}.revision"),
                    "cohort": _require_string(row["cohort"], f"{path}:{index}.cohort"),
                    "scene": _require_string(row["scene"], f"{path}:{index}.scene"),
                    "horizon": _csv_int(row, "horizon", path, index),
                    "seed": _csv_int(row, "seed", path, index),
                    "repetitions": _csv_int(row, "repetitions", path, index),
                    "page_size": _csv_int(row, "page_size", path, index),
                    "lane_count": _csv_int(row, "lane_count", path, index),
                    "need_full_lanes": _csv_int(row, "need_full_lanes", path, index),
                    "probe_iterations": _csv_int(row, "probe_iterations", path, index),
                    "mixed_precision_probes": _parse_csv_bool(
                        row["mixed_precision_probes"],
                        f"{path}:{index}.mixed_precision_probes",
                    ),
                    "cpu_wall_median_seconds": cpu_wall,
                    "cuda_wall_median_seconds": cuda_wall,
                    "cpu_probe_device_median_seconds": _csv_float(
                        row, "cpu_probe_device_median_s", path, index
                    ),
                    "cuda_probe_device_median_seconds": _csv_float(
                        row, "cuda_probe_device_median_s", path, index
                    ),
                    "counter_match": counter_match,
                    "discrete_output_match": output_match,
                    "work_matched": work_matched,
                    "cpu_over_cuda_wall_speedup": cpu_wall / cuda_wall if work_matched else None,
                    "workload_sha256": _validate_hash(
                        row["workload_sha256"], f"{path}:{index}.workload_sha256"
                    ),
                    "prepared_problem_sha256": _validate_hash(
                        row["prepared_problem_sha256"], f"{path}:{index}.prepared_problem_sha256"
                    ),
                    "solver_config_sha256": _validate_hash(
                        row["solver_config_sha256"], f"{path}:{index}.solver_config_sha256"
                    ),
                }
            )
    return records


def _validate_png(path: Path) -> None:
    try:
        signature = path.read_bytes()[: len(PNG_SIGNATURE)]
    except OSError as error:
        raise ShowcaseDataError(f"cannot read trajectory PNG {path}: {error}") from error
    if signature != PNG_SIGNATURE:
        raise ShowcaseDataError(f"trajectory asset is not a PNG: {path}")


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = handle.name
            with source.open("rb") as source_handle:
                shutil.copyfileobj(source_handle, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def load_trajectories(
    pairs: Iterable[tuple[Path, Path]],
    *,
    copy_assets: bool,
    assets_dir: Path,
    output_js: Path,
) -> list[dict[str, Any]]:
    trajectories: list[dict[str, Any]] = []
    used_names: set[str] = set()
    for summary_path, png_path in pairs:
        summary = _read_json(summary_path)
        declared_schema = summary.get("schema_version")
        if declared_schema is not None and declared_schema != DIRECT_SCHEMA:
            raise ShowcaseDataError(f"{summary_path} has unsupported direct-summary schema")
        git = _require_mapping(summary.get("git"), f"{summary_path}.git")
        revision = _validate_revision(git.get("revision"), f"{summary_path}.git.revision")
        dirty_value = git.get("tracked_dirty", git.get("dirty"))
        if _require_bool(dirty_value, f"{summary_path}.git.dirty"):
            raise ShowcaseDataError(f"{summary_path} was produced from a dirty tracked tree")
        backend = _canonical_backend(summary.get("backend"), f"{summary_path}.backend")
        validation = _validate_validation(
            summary.get("validation"),
            accepted=None,
            field=f"{summary_path}.validation",
        )
        obstacle_gate = summary.get("incumbent_obstacle_gate")
        if obstacle_gate is None:
            if validation.get("continuous_obstacle_valid") is not True:
                raise ShowcaseDataError(
                    f"{summary_path} lacks continuous obstacle validation evidence"
                )
        elif obstacle_gate != "continuous":
            raise ShowcaseDataError(
                f"{summary_path} must use continuous obstacle validation"
            )
        _validate_png(png_path)

        asset_path = png_path.resolve()
        if copy_assets:
            stem = f"{summary.get('scene')}-T{summary.get('horizon')}-seed{summary.get('seed')}-{backend}"
            destination_name = f"{stem}.png"
            if destination_name in used_names:
                destination_name = f"{stem}-{_sha256(png_path)[:10]}.png"
            used_names.add(destination_name)
            asset_path = assets_dir / destination_name
            _atomic_copy(png_path, asset_path)
        try:
            asset_reference = os.path.relpath(asset_path, output_js.parent.resolve())
        except ValueError:
            asset_reference = str(asset_path)
        trajectories.append(
            {
                "source": _display_path(summary_path),
                "source_sha256": _sha256(summary_path),
                "revision": revision,
                "scene": _require_string(summary.get("scene"), f"{summary_path}.scene"),
                "horizon": _integer(summary.get("horizon"), f"{summary_path}.horizon", minimum=1),
                "seed": _integer(summary.get("seed"), f"{summary_path}.seed"),
                "backend": backend,
                "status": _require_string(summary.get("status"), f"{summary_path}.status"),
                "objective_upper_bound": _number(
                    summary.get("tracking_objective_upper_bound", summary.get("objective_upper_bound")),
                    f"{summary_path}.objective_upper_bound",
                ),
                "objective_lower_bound": _number(
                    summary.get("tracking_lower_bound", summary.get("lower_bound")),
                    f"{summary_path}.objective_lower_bound",
                ),
                "relative_gap": _number(
                    summary.get("full_objective_relative_gap", summary.get("relative_gap")),
                    f"{summary_path}.relative_gap",
                ),
                "validation": dict(validation),
                "stats": dict(_require_mapping(summary.get("stats"), f"{summary_path}.stats")),
                "assignments": _require_list(summary.get("assignments"), f"{summary_path}.assignments"),
                "asset": Path(asset_reference).as_posix(),
                "asset_sha256": _sha256(asset_path),
            }
        )
    return trajectories


def _git_provenance() -> dict[str, Any]:
    def run(*arguments: str) -> str | None:
        try:
            return subprocess.run(
                ("git", *arguments),
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
                timeout=5.0,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    revision = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "revision": revision,
        "tracked_dirty": None if status is None else bool(status),
        "builder_source": _display_path(Path(__file__)),
        "builder_sha256": _sha256(Path(__file__)),
    }


def build_payload(
    *,
    benchmark_jsons: Sequence[Path],
    replay_csvs: Sequence[Path],
    trajectory_pairs: Sequence[tuple[Path, Path]],
    copy_assets: bool,
    assets_dir: Path,
    output_js: Path,
) -> dict[str, Any]:
    benchmark_runs = load_worker_outputs(benchmark_jsons)
    benchmark_pairs = build_benchmark_pairs(benchmark_runs)
    replay = load_replay_csvs(replay_csvs)
    trajectories = load_trajectories(
        trajectory_pairs,
        copy_assets=copy_assets,
        assets_dir=assets_dir,
        output_js=output_js,
    )
    source_files = sorted(
        {
            record["source"]: record["source_sha256"]
            for collection in (benchmark_runs, replay, trajectories)
            for record in collection
        }.items()
    )
    payload: dict[str, Any] = {
        "schema_version": OUTPUT_SCHEMA,
        "benchmark_runs": benchmark_runs,
        "benchmark_pairs": benchmark_pairs,
        "replay_evidence": replay,
        "trajectories": trajectories,
        "provenance": {
            "builder": _git_provenance(),
            "sources": [
                {"path": path, "sha256": digest} for path, digest in source_files
            ],
        },
    }
    payload["provenance"]["payload_sha256"] = _json_sha256(payload)
    return payload


def _atomic_write_text(path: Path, content: str) -> None:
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
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def write_showcase(path: Path, payload: Mapping[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    _atomic_write_text(path, f"window.EXACT_STL_SHOWCASE = {encoded};\n")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build file:// compatible exact-STL showcase data from validated "
            "benchmark, replay, and trajectory artifacts"
        )
    )
    parser.add_argument(
        "--benchmark-json",
        type=Path,
        action="append",
        default=[],
        help="exact_stl_benchmark_worker output; repeat for multiple cohorts",
    )
    parser.add_argument(
        "--replay-csv",
        type=Path,
        action="append",
        default=None,
        help="committed exact-STL replay evidence CSV; repeat as needed",
    )
    parser.add_argument(
        "--trajectory",
        nargs=2,
        metavar=("SUMMARY_JSON", "TRAJECTORY_PNG"),
        type=Path,
        action="append",
        default=[],
        help="validated exact_stl_theory summary and its PNG; repeat as needed",
    )
    parser.add_argument("--output-js", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument(
        "--copy-assets",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="atomically copy trajectory PNGs into --assets-dir",
    )
    args = parser.parse_args(argv)
    if args.replay_csv is None:
        args.replay_csv = [DEFAULT_REPLAY] if DEFAULT_REPLAY.is_file() else []
    if not args.benchmark_json and not args.replay_csv and not args.trajectory:
        parser.error("at least one benchmark, replay, or trajectory input is required")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    trajectory_pairs = [tuple(item) for item in args.trajectory]
    payload = build_payload(
        benchmark_jsons=args.benchmark_json,
        replay_csvs=args.replay_csv,
        trajectory_pairs=trajectory_pairs,
        copy_assets=args.copy_assets,
        assets_dir=args.assets_dir,
        output_js=args.output_js,
    )
    write_showcase(args.output_js, payload)
    print(f"showcase_data={args.output_js}")
    print(f"payload_sha256={payload['provenance']['payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
