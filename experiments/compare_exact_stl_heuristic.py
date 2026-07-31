from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import analyze_exact_stl_study as exact_analysis


COMPARISON_SCHEMA_VERSION = "exact-stl-vs-heuristic-v1"
HEURISTIC_SCHEMA_VERSION = "maps-rss-complex-v3"
OBJECTIVE_SEMANTICS = "full_quadratic_tracking_objective_including_offset"
EXACT_VARIANT = "lazy"
EXACT_TIMING_MODE = "warm"
DEFAULT_HEURISTIC_METHOD = "family+polish"
SOLVED_EXACT_STATUSES = frozenset(("OPTIMAL", "OPTIMAL_TOLERANCE"))
TIMING_COMPARABILITY = "side_by_side_only_different_harness_scopes"


class ComparisonError(ValueError):
    """Raised when artifacts cannot support a strict paired comparison."""


@dataclass(frozen=True)
class ExactWarmRun:
    row: Mapping[str, str]
    source_record: Mapping[str, Any]


@dataclass(frozen=True)
class ExactCohort:
    runs: tuple[ExactWarmRun, ...]
    revision: str


HEURISTIC_REQUIRED_FIELDS = (
    "scene",
    "seed",
    "T",
    "method",
    "timing_isolated",
    "run_success",
    "objective",
    "objective_offset",
    "tracking_objective",
    "benchmark_schema_version",
    "source_revision",
    "source_tree_dirty",
    "candidate_pool_hash",
    "validated_count",
    "validation_audit_failures",
    "stl_robustness",
    "certified_clearance_lb",
    "observed_pipeline_wall_ms",
    "precompiled_pipeline_ms",
    "precompiled_first_valid_ms",
    "solver_config",
    "osqp_config",
    "top_k",
    "max_families",
    "min_valid_polish",
    "scout_count_config",
    "B",
    "generated_schedules",
    "m_cap",
    "backend",
    "device_kind",
    "jax_backend",
    "jax_device_kind",
    "jax_version",
    "numpy_version",
    "scipy_version",
    "osqp_version",
    "python_version",
)


EXACT_REQUIRED_FIELDS = (
    "cell_id",
    "variant",
    "scene",
    "horizon",
    "seed",
    "backend",
    "timing_mode",
    "repetition",
    "page_size",
    "max_nodes",
    "probe_iterations",
    "status",
    "solved",
    "validation_accepted",
    "wall_solver_seconds",
)


EXACT_SELECTED_FIELDS = (
    *EXACT_REQUIRED_FIELDS,
    "objective_upper_bound",
    "objective_lower_bound",
    "relative_gap",
)


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"cannot read JSON artifact {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ComparisonError(f"JSON artifact must contain an object: {path}")
    return payload


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    except OSError as error:
        raise ComparisonError(f"cannot read CSV artifact {path}: {error}") from error


def _require_fields(
    row: Mapping[str, object], fields: Iterable[str], *, source: str
) -> None:
    missing = [field for field in fields if not str(row.get(field, "")).strip()]
    if missing:
        raise ComparisonError(f"{source} is missing fields: {', '.join(missing)}")


def _parse_bool(value: object, *, field: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "1.0", "yes"}:
        return True
    if normalized in {"false", "0", "0.0", "no"}:
        return False
    raise ComparisonError(f"{field} must be boolean, got {value!r}")


def _parse_float(value: object, *, field: str, finite: bool = True) -> float:
    try:
        parsed = float(str(value).strip())
    except (TypeError, ValueError) as error:
        raise ComparisonError(f"{field} must be numeric, got {value!r}") from error
    if finite and not math.isfinite(parsed):
        raise ComparisonError(f"{field} must be finite, got {value!r}")
    return parsed


def _parse_positive(value: object, *, field: str) -> float:
    parsed = _parse_float(value, field=field)
    if parsed <= 0.0:
        raise ComparisonError(f"{field} must be positive, got {value!r}")
    return parsed


def _parse_int(value: object, *, field: str) -> int:
    parsed = _parse_float(value, field=field)
    if not parsed.is_integer():
        raise ComparisonError(f"{field} must be an integer, got {value!r}")
    return int(parsed)


def _canonical_json(value: object, *, field: str) -> str:
    try:
        payload = json.loads(str(value))
    except json.JSONDecodeError as error:
        raise ComparisonError(f"{field} must contain valid JSON") from error
    if not isinstance(payload, dict):
        raise ComparisonError(f"{field} must contain a JSON object")
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _valid_revision(value: object, *, source: str) -> str:
    revision = str(value).strip().lower()
    if not 7 <= len(revision) <= 64 or any(
        character not in "0123456789abcdef" for character in revision
    ):
        raise ComparisonError(f"{source} has an invalid source revision")
    return revision


def _exact_identity_from_csv(row: Mapping[str, object]) -> tuple[Any, ...]:
    return (
        str(row["cell_id"]),
        str(row["variant"]),
        str(row["scene"]),
        _parse_int(row["horizon"], field="exact horizon"),
        _parse_int(row["seed"], field="exact seed"),
        str(row["backend"]),
        str(row["timing_mode"]),
        _parse_int(row["repetition"], field="exact repetition"),
        _parse_int(row["page_size"], field="exact page_size"),
        _parse_int(row["max_nodes"], field="exact max_nodes"),
        _parse_int(row["probe_iterations"], field="exact probe_iterations"),
    )


def _exact_identity_from_source(item: exact_analysis.LoadedRecord) -> tuple[Any, ...]:
    record = item.record
    config = item.cell_configuration
    return (
        item.cell_id,
        item.variant,
        str(record["scene"]),
        _parse_int(record["horizon"], field="exact horizon"),
        _parse_int(record["seed"], field="exact seed"),
        str(record["requested_backend"]),
        str(record["timing_mode"]),
        _parse_int(record["repetition"], field="exact repetition"),
        _parse_int(config["page_size"], field="exact page_size"),
        _parse_int(config["max_nodes"], field="exact max_nodes"),
        _parse_int(config["probe_iterations"], field="exact probe_iterations"),
    )


def _index_unique(items: Iterable[Any], key_fn, *, label: str) -> dict[Any, Any]:
    indexed: dict[Any, Any] = {}
    for item in items:
        key = key_fn(item)
        if key in indexed:
            raise ComparisonError(f"duplicate {label} for key {key!r}")
        indexed[key] = item
    return indexed


def _same_float(csv_value: object, source_value: object, *, field: str) -> None:
    parsed_csv = _parse_float(csv_value, field=field)
    parsed_source = _parse_float(source_value, field=field)
    if not math.isclose(parsed_csv, parsed_source, rel_tol=1e-12, abs_tol=1e-12):
        raise ComparisonError(
            f"exact runs.csv/source mismatch for {field}: "
            f"csv={parsed_csv!r}, source={parsed_source!r}"
        )


def load_exact_warm_runs(
    exact_analysis_dir: Path,
    exact_study_dir: Path,
    *,
    backend: str,
    page_size: int | None = None,
    max_nodes: int | None = None,
    probe_iterations: int | None = None,
) -> tuple[list[ExactWarmRun], str]:
    """Load exact lazy warm repetitions and audit them against source records."""
    exact_analysis_dir = exact_analysis_dir.resolve()
    summary = _load_json(exact_analysis_dir / "summary.json")
    if summary.get("schema_version") != exact_analysis.ANALYSIS_SCHEMA_VERSION:
        raise ComparisonError("unsupported exact analysis schema")
    if summary.get("study_schema_version") != exact_analysis.STUDY_SCHEMA_VERSION:
        raise ComparisonError("exact analysis reports an unsupported study schema")
    csv_rows = _read_csv(exact_analysis_dir / "runs.csv")
    if not csv_rows:
        raise ComparisonError("exact runs.csv has no records")
    if _parse_int(summary.get("record_count"), field="exact record_count") != len(
        csv_rows
    ):
        raise ComparisonError("exact summary record_count does not match runs.csv")
    for index, row in enumerate(csv_rows, 1):
        _require_fields(row, EXACT_REQUIRED_FIELDS, source=f"exact runs.csv row {index}")

    manifest, source_items = exact_analysis.load_study(exact_study_dir)
    if manifest.get("study_id") != summary.get("study_id"):
        raise ComparisonError("exact analysis and study identifiers do not match")
    csv_index = _index_unique(
        csv_rows, _exact_identity_from_csv, label="exact runs.csv record"
    )
    source_index = _index_unique(
        source_items, _exact_identity_from_source, label="exact source record"
    )
    if set(csv_index) != set(source_index):
        missing = len(set(source_index) - set(csv_index))
        extra = len(set(csv_index) - set(source_index))
        raise ComparisonError(
            "exact runs.csv does not match audited study records: "
            f"missing={missing}, extra={extra}"
        )

    revisions: set[str] = set()
    selected: list[ExactWarmRun] = []
    for key, row in csv_index.items():
        item = source_index[key]
        record = item.record
        source_label = f"exact source record {key!r}"
        if record.get("objective_semantics") != OBJECTIVE_SEMANTICS:
            raise ComparisonError(f"{source_label} uses incompatible objective semantics")
        git = record.get("git")
        if not isinstance(git, Mapping):
            raise ComparisonError(f"{source_label} has no Git provenance")
        if git.get("tracked_dirty") is not False:
            raise ComparisonError(f"{source_label} was produced from a dirty source")
        revisions.add(_valid_revision(git.get("revision"), source=source_label))
        if str(row["status"]) != str(record.get("status")):
            raise ComparisonError("exact runs.csv/source mismatch for status")
        if _parse_bool(row["validation_accepted"], field="exact validation") != bool(
            record.get("validation_accepted")
        ):
            raise ComparisonError("exact runs.csv/source mismatch for validation")
        _same_float(
            row["wall_solver_seconds"],
            record.get("timing", {}).get("wall_solver_seconds"),
            field="wall_solver_seconds",
        )
        if str(row["variant"]) != EXACT_VARIANT:
            continue
        if str(row["timing_mode"]) != EXACT_TIMING_MODE:
            continue
        if str(row["backend"]) != backend:
            continue
        if page_size is not None and _parse_int(
            row["page_size"], field="exact page_size"
        ) != page_size:
            continue
        if max_nodes is not None and _parse_int(
            row["max_nodes"], field="exact max_nodes"
        ) != max_nodes:
            continue
        if probe_iterations is not None and _parse_int(
            row["probe_iterations"], field="exact probe_iterations"
        ) != probe_iterations:
            continue
        _require_fields(row, EXACT_SELECTED_FIELDS, source=source_label)
        for csv_field in (
            "objective_upper_bound",
            "objective_lower_bound",
            "relative_gap",
        ):
            _same_float(row[csv_field], record.get(csv_field), field=csv_field)
        if str(row["status"]) not in SOLVED_EXACT_STATUSES or not _parse_bool(
            row["solved"], field="exact solved"
        ):
            raise ComparisonError(f"{source_label} is not globally solved")
        validation = record.get("validation")
        if (
            not _parse_bool(row["validation_accepted"], field="exact validation")
            or not isinstance(validation, Mapping)
            or validation.get("valid") is not True
        ):
            raise ComparisonError(f"{source_label} has no validated incumbent")
        selected.append(ExactWarmRun(row=row, source_record=record))
    if len(revisions) != 1:
        raise ComparisonError("exact study records have inconsistent Git revisions")
    if not selected:
        raise ComparisonError(
            f"no exact {EXACT_VARIANT}/{EXACT_TIMING_MODE}/{backend} records matched"
        )
    return selected, next(iter(revisions))


def _heuristic_key(row: Mapping[str, object]) -> tuple[str, int, int]:
    return (
        str(row["scene"]).strip(),
        _parse_int(row["seed"], field="heuristic seed"),
        _parse_int(row["T"], field="heuristic horizon"),
    )


def _validate_heuristic_row(row: Mapping[str, object], *, source: str) -> None:
    _require_fields(row, HEURISTIC_REQUIRED_FIELDS, source=source)
    if str(row["benchmark_schema_version"]).strip() != HEURISTIC_SCHEMA_VERSION:
        raise ComparisonError(f"{source} uses an unsupported heuristic schema")
    if not _parse_bool(row["timing_isolated"], field="timing_isolated"):
        raise ComparisonError(f"{source} is not an isolated timing run")
    if _parse_bool(row["source_tree_dirty"], field="source_tree_dirty"):
        raise ComparisonError(f"{source} was produced from a dirty source")
    _valid_revision(row["source_revision"], source=source)
    pool_hash = str(row["candidate_pool_hash"]).strip().lower()
    if len(pool_hash) != 64 or any(
        character not in "0123456789abcdef" for character in pool_hash
    ):
        raise ComparisonError(f"{source} has an invalid candidate_pool_hash")
    objective = _parse_float(row["objective"], field="heuristic objective")
    offset = _parse_float(row["objective_offset"], field="heuristic objective_offset")
    tracking = _parse_float(
        row["tracking_objective"], field="heuristic tracking_objective"
    )
    if not math.isclose(tracking, objective + offset, rel_tol=1e-12, abs_tol=1e-9):
        raise ComparisonError(
            f"{source} does not use the full tracking-objective semantics"
        )
    if not _parse_bool(row["run_success"], field="run_success"):
        raise ComparisonError(f"{source} has no heuristic incumbent")
    if _parse_int(row["validated_count"], field="validated_count") <= 0:
        raise ComparisonError(f"{source} has no validated heuristic incumbent")
    if _parse_int(
        row["validation_audit_failures"], field="validation_audit_failures"
    ) != 0:
        raise ComparisonError(f"{source} has validation audit failures")
    method = str(row["method"]).strip()
    backend = str(row["backend"]).strip()
    device = str(row["device_kind"]).strip()
    if method == "osqp-pool-reference":
        if backend != "osqp-cpu" or device != "CPU via OSQP":
            raise ComparisonError(f"{source} has invalid OSQP execution metadata")
    elif (
        backend != str(row["jax_backend"]).strip()
        or device != str(row["jax_device_kind"]).strip()
    ):
        raise ComparisonError(f"{source} has inconsistent JAX execution metadata")
    for field in (
        "observed_pipeline_wall_ms",
        "precompiled_pipeline_ms",
        "precompiled_first_valid_ms",
    ):
        _parse_positive(row[field], field=field)
    for field in ("stl_robustness", "certified_clearance_lb"):
        _parse_float(row[field], field=field)
    for field in (
        "seed",
        "T",
        "validated_count",
        "top_k",
        "max_families",
        "min_valid_polish",
        "scout_count_config",
        "B",
        "generated_schedules",
        "m_cap",
    ):
        _parse_int(row[field], field=field)
    _canonical_json(row["solver_config"], field="solver_config")
    _canonical_json(row["osqp_config"], field="osqp_config")


def _heuristic_cohort_signature(row: Mapping[str, object]) -> tuple[Any, ...]:
    return (
        str(row["benchmark_schema_version"]).strip(),
        str(row["source_revision"]).strip().lower(),
        _canonical_json(row["solver_config"], field="solver_config"),
        _canonical_json(row["osqp_config"], field="osqp_config"),
        *(
            _parse_int(row[field], field=field)
            for field in (
                "top_k",
                "max_families",
                "min_valid_polish",
                "scout_count_config",
                "B",
            )
        ),
        *(str(row[field]).strip() for field in (
            "backend",
            "device_kind",
            "jax_backend",
            "jax_device_kind",
            "jax_version",
            "numpy_version",
            "scipy_version",
            "osqp_version",
            "python_version",
        )),
    )


def load_heuristic_rows(
    input_dir: Path,
    *,
    method: str = DEFAULT_HEURISTIC_METHOD,
    pattern: str = "*.csv",
    recursive: bool = False,
    excluded_paths: Iterable[Path] = (),
) -> tuple[dict[tuple[str, int, int], Mapping[str, str]], str]:
    """Load one-row isolated heuristic CSVs and select one method strictly."""
    input_dir = input_dir.resolve()
    if not input_dir.is_dir():
        raise ComparisonError(f"heuristic input directory does not exist: {input_dir}")
    excluded = {path.resolve() for path in excluded_paths}
    candidates = input_dir.rglob(pattern) if recursive else input_dir.glob(pattern)
    paths = sorted(
        path for path in candidates if path.is_file() and path.resolve() not in excluded
    )
    if not paths:
        raise ComparisonError(f"no heuristic CSVs matched {pattern!r} in {input_dir}")
    selected: list[dict[str, str]] = []
    for path in paths:
        rows = _read_csv(path)
        if len(rows) != 1:
            raise ComparisonError(
                f"{path} must contain exactly one heuristic row, found {len(rows)}"
            )
        row = rows[0]
        if not str(row.get("method", "")).strip():
            raise ComparisonError(f"{path} is missing method")
        if str(row["method"]).strip() != method:
            continue
        row["source_csv"] = str(path.relative_to(input_dir))
        _validate_heuristic_row(row, source=str(path))
        selected.append(row)
    if not selected:
        raise ComparisonError(f"no heuristic records matched method {method!r}")
    signatures = {_heuristic_cohort_signature(row) for row in selected}
    if len(signatures) != 1:
        raise ComparisonError("heuristic records have a provenance/configuration mismatch")
    indexed = _index_unique(selected, _heuristic_key, label="heuristic result")
    revisions = {
        _valid_revision(row["source_revision"], source=str(row["source_csv"]))
        for row in selected
    }
    if len(revisions) != 1:
        raise ComparisonError("heuristic records have inconsistent source revisions")
    return indexed, next(iter(revisions))


def _group_exact_runs(
    runs: Sequence[ExactWarmRun],
) -> dict[tuple[str, int, int], ExactCohort]:
    groups: dict[tuple[str, int, int], list[ExactWarmRun]] = {}
    for run in runs:
        row = run.row
        key = (
            str(row["scene"]),
            _parse_int(row["seed"], field="exact seed"),
            _parse_int(row["horizon"], field="exact horizon"),
        )
        groups.setdefault(key, []).append(run)
    output: dict[tuple[str, int, int], ExactCohort] = {}
    for key, group in groups.items():
        configurations = {
            (
                _parse_int(run.row["page_size"], field="exact page_size"),
                _parse_int(run.row["max_nodes"], field="exact max_nodes"),
                _parse_int(
                    run.row["probe_iterations"], field="exact probe_iterations"
                ),
            )
            for run in group
        }
        if len(configurations) != 1:
            raise ComparisonError(
                f"multiple exact configurations match {key!r}; use exact config filters"
            )
        repetitions = [
            _parse_int(run.row["repetition"], field="exact repetition")
            for run in group
        ]
        if len(repetitions) != len(set(repetitions)):
            raise ComparisonError(f"duplicate exact warm repetition for {key!r}")
        if sorted(repetitions) != list(range(len(repetitions))):
            raise ComparisonError(f"non-contiguous exact warm repetitions for {key!r}")
        revisions = {
            _valid_revision(run.source_record["git"]["revision"], source=str(key))
            for run in group
        }
        if len(revisions) != 1:
            raise ComparisonError(f"exact revisions differ within {key!r}")
        output[key] = ExactCohort(tuple(group), next(iter(revisions)))
    return output


def build_comparison_rows(
    exact_runs: Sequence[ExactWarmRun],
    heuristic_rows: Mapping[tuple[str, int, int], Mapping[str, object]],
    *,
    exact_revision: str,
    heuristic_revision: str,
    heuristic_method: str,
    objective_consistency_tolerance: float = 1e-5,
) -> list[dict[str, Any]]:
    if (
        not math.isfinite(objective_consistency_tolerance)
        or objective_consistency_tolerance < 0.0
    ):
        raise ComparisonError("objective consistency tolerance must be nonnegative")
    if exact_revision != heuristic_revision:
        raise ComparisonError(
            "exact and heuristic source revisions differ: "
            f"exact={exact_revision}, heuristic={heuristic_revision}"
        )
    exact_groups = _group_exact_runs(exact_runs)
    if set(exact_groups) != set(heuristic_rows):
        missing = sorted(set(exact_groups) - set(heuristic_rows))
        extra = sorted(set(heuristic_rows) - set(exact_groups))
        raise ComparisonError(
            "exact and heuristic scene/seed/horizon matrices are not paired: "
            f"missing_heuristic={missing}, extra_heuristic={extra}"
        )
    output: list[dict[str, Any]] = []
    for key in sorted(exact_groups):
        scene, seed, horizon = key
        exact = exact_groups[key]
        heuristic = heuristic_rows[key]
        upper_bounds = [
            _parse_float(run.row["objective_upper_bound"], field="exact upper bound")
            for run in exact.runs
        ]
        lower_bounds = [
            _parse_float(run.row["objective_lower_bound"], field="exact lower bound")
            for run in exact.runs
        ]
        relative_gaps = [
            _parse_float(run.row["relative_gap"], field="exact relative gap")
            for run in exact.runs
        ]
        wall_times = [
            _parse_positive(run.row["wall_solver_seconds"], field="exact wall time")
            for run in exact.runs
        ]
        heuristic_objective = _parse_float(
            heuristic["tracking_objective"], field="heuristic tracking objective"
        )
        best_exact_lower = max(lower_bounds)
        if heuristic_objective + objective_consistency_tolerance < best_exact_lower:
            raise ComparisonError(
                f"heuristic objective for {key!r} is below the exact lower bound; "
                "objective/model semantics are inconsistent"
            )
        exact_objective = statistics.median(upper_bounds)
        delta = heuristic_objective - exact_objective
        signed_gap = delta / max(1.0, abs(exact_objective))
        first = exact.runs[0].row
        scopes = {
            str(run.source_record.get("timing", {}).get("scope", ""))
            for run in exact.runs
        }
        if len(scopes) != 1 or not next(iter(scopes)):
            raise ComparisonError(f"exact timing scopes differ or are missing for {key!r}")
        output.append(
            {
                "comparison_schema_version": COMPARISON_SCHEMA_VERSION,
                "scene": scene,
                "seed": seed,
                "horizon": horizon,
                "source_revision": exact_revision,
                "objective_semantics": OBJECTIVE_SEMANTICS,
                "exact_method": "exact-lazy-branch-and-bound",
                "exact_backend": first["backend"],
                "exact_page_size": _parse_int(
                    first["page_size"], field="exact page_size"
                ),
                "exact_max_nodes": _parse_int(
                    first["max_nodes"], field="exact max_nodes"
                ),
                "exact_probe_iterations": _parse_int(
                    first["probe_iterations"], field="exact probe_iterations"
                ),
                "exact_warm_repetitions": len(exact.runs),
                "exact_statuses": ";".join(
                    sorted({str(run.row["status"]) for run in exact.runs})
                ),
                "exact_all_validated": True,
                "exact_tracking_objective_median": exact_objective,
                "exact_tracking_objective_min": min(upper_bounds),
                "exact_tracking_objective_max": max(upper_bounds),
                "exact_best_lower_bound": best_exact_lower,
                "exact_max_relative_gap": max(relative_gaps),
                "heuristic_method": heuristic_method,
                "heuristic_search_scope": "finite_candidate_pool_not_global",
                "heuristic_validated_count": _parse_int(
                    heuristic["validated_count"], field="validated_count"
                ),
                "heuristic_generated_schedules": _parse_int(
                    heuristic["generated_schedules"], field="generated_schedules"
                ),
                "heuristic_tracking_objective": heuristic_objective,
                "heuristic_minus_exact_tracking_objective": delta,
                "heuristic_signed_relative_exact_gap": signed_gap,
                "heuristic_absolute_relative_exact_gap": abs(signed_gap),
                "heuristic_stl_robustness": _parse_float(
                    heuristic["stl_robustness"], field="stl_robustness"
                ),
                "heuristic_certified_clearance_lb": _parse_float(
                    heuristic["certified_clearance_lb"],
                    field="certified_clearance_lb",
                ),
                "exact_warm_wall_median_seconds": statistics.median(wall_times),
                "exact_timing_scope": next(iter(scopes)),
                "heuristic_observed_pipeline_wall_seconds": _parse_positive(
                    heuristic["observed_pipeline_wall_ms"],
                    field="observed_pipeline_wall_ms",
                )
                / 1e3,
                "heuristic_precompiled_pipeline_seconds": _parse_positive(
                    heuristic["precompiled_pipeline_ms"],
                    field="precompiled_pipeline_ms",
                )
                / 1e3,
                "heuristic_precompiled_first_valid_seconds": _parse_positive(
                    heuristic["precompiled_first_valid_ms"],
                    field="precompiled_first_valid_ms",
                )
                / 1e3,
                "heuristic_timing_scope": (
                    "isolated_maps_rss_candidate_pool_pipeline; phase-sum "
                    "precompiled fields are proxies"
                ),
                "timing_comparability": TIMING_COMPARABILITY,
                "heuristic_source_csv": heuristic["source_csv"],
            }
        )
    return output


def _csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        raise ComparisonError("cannot write an empty comparison")
    fieldnames = list(dict.fromkeys(field for row in rows for field in row))
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def _atomic_write_new(path: Path, content: str) -> None:
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"refusing to overwrite comparison output: {path}")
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


def compare(
    exact_analysis_dir: Path,
    exact_study_dir: Path,
    heuristic_dir: Path,
    output_csv: Path,
    *,
    exact_backend: str = "cuda",
    exact_page_size: int | None = None,
    exact_max_nodes: int | None = None,
    exact_probe_iterations: int | None = None,
    heuristic_method: str = DEFAULT_HEURISTIC_METHOD,
    heuristic_pattern: str = "*.csv",
    heuristic_recursive: bool = False,
    objective_consistency_tolerance: float = 1e-5,
) -> list[dict[str, Any]]:
    exact_runs, exact_revision = load_exact_warm_runs(
        exact_analysis_dir,
        exact_study_dir,
        backend=exact_backend,
        page_size=exact_page_size,
        max_nodes=exact_max_nodes,
        probe_iterations=exact_probe_iterations,
    )
    heuristic_rows, heuristic_revision = load_heuristic_rows(
        heuristic_dir,
        method=heuristic_method,
        pattern=heuristic_pattern,
        recursive=heuristic_recursive,
        excluded_paths=(output_csv,),
    )
    rows = build_comparison_rows(
        exact_runs,
        heuristic_rows,
        exact_revision=exact_revision,
        heuristic_revision=heuristic_revision,
        heuristic_method=heuristic_method,
        objective_consistency_tolerance=objective_consistency_tolerance,
    )
    _atomic_write_new(output_csv, _csv_text(rows))
    return rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Strictly pair exact lazy warm results with validated MAPS-RSS "
            "heuristic incumbents. Times are reported side by side only."
        )
    )
    parser.add_argument("--exact-analysis-dir", type=Path, required=True)
    parser.add_argument("--exact-study-dir", type=Path, required=True)
    parser.add_argument("--heuristic-dir", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--exact-backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--exact-page-size", type=int)
    parser.add_argument("--exact-max-nodes", type=int)
    parser.add_argument("--exact-probe-iterations", type=int)
    parser.add_argument("--heuristic-method", default=DEFAULT_HEURISTIC_METHOD)
    parser.add_argument("--heuristic-pattern", default="*.csv")
    parser.add_argument("--heuristic-recursive", action="store_true")
    parser.add_argument("--objective-consistency-tolerance", type=float, default=1e-5)
    args = parser.parse_args(argv)
    for field in ("exact_page_size", "exact_max_nodes", "exact_probe_iterations"):
        value = getattr(args, field)
        if value is not None and value <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if (
        not math.isfinite(args.objective_consistency_tolerance)
        or args.objective_consistency_tolerance < 0.0
    ):
        parser.error("--objective-consistency-tolerance must be nonnegative")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        rows = compare(
            args.exact_analysis_dir,
            args.exact_study_dir,
            args.heuristic_dir,
            args.output_csv,
            exact_backend=args.exact_backend,
            exact_page_size=args.exact_page_size,
            exact_max_nodes=args.exact_max_nodes,
            exact_probe_iterations=args.exact_probe_iterations,
            heuristic_method=args.heuristic_method,
            heuristic_pattern=args.heuristic_pattern,
            heuristic_recursive=args.heuristic_recursive,
            objective_consistency_tolerance=args.objective_consistency_tolerance,
        )
    except (ComparisonError, exact_analysis.AnalysisError) as error:
        raise SystemExit(f"error: {error}") from error
    print(
        f"paired exact/heuristic records={len(rows)} output={args.output_csv}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
