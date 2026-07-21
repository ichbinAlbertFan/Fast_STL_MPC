from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import tempfile
from typing import Iterable, Mapping, Sequence

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "maps-rss-matplotlib-cache")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


REFERENCE_METHOD = "osqp-pool-reference"
SERIAL_METHOD = "serial-active-gram"
FAMILY_METHOD = "family+polish"
METHODS = (REFERENCE_METHOD, SERIAL_METHOD, FAMILY_METHOD)
SCHEMA_VERSION = "maps-rss-complex-v3"
TIME_FIELDS = (
    "precompiled_first_valid_ms",
    "precompiled_pipeline_ms",
    "cold_start_estimate_ms",
    "observed_pipeline_wall_ms",
)
SPEEDUP_FIELDS = {
    "precompiled_first_valid_ms": "speedup_precompiled_first_valid",
    "precompiled_pipeline_ms": "speedup_precompiled_pipeline",
    "cold_start_estimate_ms": "speedup_cold_start",
    "observed_pipeline_wall_ms": "speedup_observed_pipeline_wall",
}
SERIAL_SPEEDUP_FIELDS = {
    "precompiled_first_valid_ms": "speedup_precompiled_first_valid_vs_serial",
    "precompiled_pipeline_ms": "speedup_precompiled_pipeline_vs_serial",
    "cold_start_estimate_ms": "speedup_cold_start_vs_serial",
    "observed_pipeline_wall_ms": "speedup_observed_pipeline_wall_vs_serial",
}
POOL_ID_FIELDS = ("T", "B", "generated_schedules", "m_cap")
POOL_PROVENANCE_FIELDS = (
    "candidate_pool_hash",
    "objective_offset",
    "benchmark_schema_version",
    "source_revision",
)
RUN_CONFIG_INT_FIELDS = ("top_k", "max_families", "min_valid_polish")
ENVIRONMENT_FIELDS = (
    "jax_version",
    "numpy_version",
    "scipy_version",
    "osqp_version",
    "python_version",
)
REQUIRED_FIELDS = (
    "scene",
    "seed",
    "method",
    "timing_isolated",
    "run_success",
    "objective",
    "tracking_objective",
    *POOL_PROVENANCE_FIELDS,
    "solver_config",
    "osqp_config",
    *RUN_CONFIG_INT_FIELDS,
    "scout_count_config",
    "backend",
    "device_kind",
    "jax_backend",
    "jax_device_kind",
    *ENVIRONMENT_FIELDS,
    "source_tree_dirty",
    "validated_count",
    "validation_audit_failures",
    "stl_robustness",
    "certified_clearance_lb",
    *TIME_FIELDS,
    *POOL_ID_FIELDS,
)


class AnalysisError(ValueError):
    """Raised when benchmark inputs cannot support a valid comparison."""


def _parse_bool(value: object, *, field: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "1.0", "true", "yes"}:
        return True
    if normalized in {"0", "0.0", "false", "no"}:
        return False
    raise AnalysisError(f"{field} must be a boolean, got {value!r}")


def _parse_int(value: object, *, field: str) -> int:
    try:
        parsed = float(str(value).strip())
    except ValueError as error:
        raise AnalysisError(f"{field} must be an integer, got {value!r}") from error
    if not np.isfinite(parsed) or not parsed.is_integer():
        raise AnalysisError(f"{field} must be an integer, got {value!r}")
    return int(parsed)


def _parse_float(value: object, *, field: str) -> float:
    try:
        return float(str(value).strip())
    except ValueError as error:
        raise AnalysisError(f"{field} must be numeric, got {value!r}") from error


def _canonical_json(value: object, *, field: str) -> str:
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as error:
        raise AnalysisError(f"{field} must contain valid JSON") from error
    if not isinstance(parsed, dict):
        raise AnalysisError(f"{field} must contain a JSON object")
    return json.dumps(parsed, sort_keys=True, separators=(",", ":"))


def _common_solver_signature(row: Mapping[str, object]) -> tuple[object, ...]:
    return (_canonical_json(row["solver_config"], field="solver_config"),)


def _require_fields(row: Mapping[str, object], source: str) -> None:
    missing = [field for field in REQUIRED_FIELDS if not str(row.get(field, "")).strip()]
    if missing:
        raise AnalysisError(f"{source} is missing required fields: {', '.join(missing)}")


def _validate_objective_metadata(row: Mapping[str, object], source: str) -> None:
    if str(row["benchmark_schema_version"]).strip() != SCHEMA_VERSION:
        raise AnalysisError(
            f"{source} uses unsupported benchmark schema "
            f"{row['benchmark_schema_version']!r}; expected {SCHEMA_VERSION!r}"
        )
    objective = _parse_float(row["objective"], field="objective")
    offset = _parse_float(row["objective_offset"], field="objective_offset")
    tracking = _parse_float(row["tracking_objective"], field="tracking_objective")
    if not np.isfinite(offset):
        raise AnalysisError(f"{source} requires a finite objective_offset")
    expected = objective + offset
    if not np.isclose(tracking, expected, rtol=1e-12, atol=1e-9):
        raise AnalysisError(
            f"{source} has inconsistent tracking_objective: "
            f"expected objective + objective_offset = {expected}, got {tracking}"
        )
    if _parse_bool(row["source_tree_dirty"], field="source_tree_dirty"):
        raise AnalysisError(f"{source} was produced from a dirty source tree")
    pool_hash = str(row["candidate_pool_hash"]).strip().lower()
    if len(pool_hash) != 64 or any(
        character not in "0123456789abcdef" for character in pool_hash
    ):
        raise AnalysisError(f"{source} has an invalid candidate_pool_hash")
    revision = str(row["source_revision"]).strip().lower()
    if not 7 <= len(revision) <= 64 or any(
        character not in "0123456789abcdef" for character in revision
    ):
        raise AnalysisError(f"{source} has an invalid source_revision")

    method = str(row["method"]).strip()
    backend = str(row["backend"]).strip()
    device = str(row["device_kind"]).strip()
    jax_backend = str(row["jax_backend"]).strip()
    jax_device = str(row["jax_device_kind"]).strip()
    if method == REFERENCE_METHOD:
        if backend != "osqp-cpu" or device != "CPU via OSQP":
            raise AnalysisError(f"{source} has invalid OSQP execution metadata")
    elif backend != jax_backend or device != jax_device:
        raise AnalysisError(f"{source} has inconsistent JAX execution metadata")


def _validate_success_metadata(row: Mapping[str, object], source: str) -> None:
    success = _parse_bool(row["run_success"], field="run_success")
    validated = _parse_int(row["validated_count"], field="validated_count")
    audit_failures = _parse_int(
        row["validation_audit_failures"], field="validation_audit_failures"
    )
    if audit_failures != 0:
        raise AnalysisError(f"{source} has validation_audit_failures={audit_failures}")
    if success != (validated > 0):
        raise AnalysisError(
            f"{source} has inconsistent run_success and validated_count"
        )
    if not success:
        return
    for field in TIME_FIELDS:
        if _finite_positive(row[field], field=field) is None:
            raise AnalysisError(f"{source} requires a finite positive {field}")
    for field in ("stl_robustness", "certified_clearance_lb"):
        if not np.isfinite(_parse_float(row[field], field=field)):
            raise AnalysisError(f"{source} requires a finite {field}")


def load_isolated_rows(
    input_dir: Path,
    *,
    pattern: str = "*.csv",
    recursive: bool = False,
    excluded_paths: Iterable[Path] = (),
) -> list[dict[str, object]]:
    """Load exactly one benchmark record from every selected CSV file."""
    input_dir = input_dir.resolve()
    if not input_dir.is_dir():
        raise AnalysisError(f"input directory does not exist: {input_dir}")
    excluded = {path.resolve() for path in excluded_paths}
    candidates = input_dir.rglob(pattern) if recursive else input_dir.glob(pattern)
    paths = sorted(
        path for path in candidates if path.is_file() and path.resolve() not in excluded
    )
    if not paths:
        raise AnalysisError(f"no CSV inputs matched {pattern!r} in {input_dir}")

    loaded: list[dict[str, object]] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            records = list(csv.DictReader(handle))
        if len(records) != 1:
            raise AnalysisError(
                f"{path} must contain exactly one data row, found {len(records)}"
            )
        row: dict[str, object] = dict(records[0])
        _require_fields(row, str(path))
        _validate_objective_metadata(row, str(path))
        if not _parse_bool(row["timing_isolated"], field="timing_isolated"):
            raise AnalysisError(f"{path} is not an isolated timing run")
        row["source_csv"] = str(path.relative_to(input_dir))
        loaded.append(row)
    return loaded


def _pool_signature(row: Mapping[str, object]) -> tuple[object, ...]:
    dimensions = tuple(
        _parse_int(row[field], field=field) for field in POOL_ID_FIELDS
    )
    provenance: tuple[object, ...] = (
        str(row["candidate_pool_hash"]).strip(),
        _parse_float(row["objective_offset"], field="objective_offset"),
        str(row["benchmark_schema_version"]).strip(),
        str(row["source_revision"]).strip(),
        *_common_solver_signature(row),
        _canonical_json(row["osqp_config"], field="osqp_config"),
        *(
            _parse_int(row[field], field=field)
            for field in (*RUN_CONFIG_INT_FIELDS, "scout_count_config")
        ),
        *(str(row[field]).strip() for field in ENVIRONMENT_FIELDS),
        str(row["jax_backend"]).strip(),
        str(row["jax_device_kind"]).strip(),
    )
    return dimensions + provenance


def _cohort_signature(row: Mapping[str, object]) -> tuple[object, ...]:
    return (
        _parse_int(row["T"], field="T"),
        _parse_int(row["B"], field="B"),
        str(row["benchmark_schema_version"]).strip(),
        str(row["source_revision"]).strip(),
        *_common_solver_signature(row),
        _canonical_json(row["osqp_config"], field="osqp_config"),
        *(
            _parse_int(row[field], field=field)
            for field in (*RUN_CONFIG_INT_FIELDS, "scout_count_config")
        ),
        *(str(row[field]).strip() for field in ENVIRONMENT_FIELDS),
        str(row["jax_backend"]).strip(),
        str(row["jax_device_kind"]).strip(),
    )


def _run_key(row: Mapping[str, object]) -> tuple[str, int, str]:
    return (
        str(row["scene"]).strip(),
        _parse_int(row["seed"], field="seed"),
        str(row["method"]).strip(),
    )


def _finite_positive(value: object, *, field: str) -> float | None:
    parsed = _parse_float(value, field=field)
    return parsed if np.isfinite(parsed) and parsed > 0.0 else None


def _validate_reference(row: Mapping[str, object]) -> None:
    scene, seed, _ = _run_key(row)
    label = f"{REFERENCE_METHOD} for ({scene}, seed={seed})"
    if not _parse_bool(
        row.get("pool_reference_complete", ""), field="pool_reference_complete"
    ):
        raise AnalysisError(f"{label} did not completely classify its candidate pool")
    if not _parse_bool(row["run_success"], field="run_success"):
        raise AnalysisError(f"{label} has no certified incumbent")
    objective = _parse_float(row["objective"], field="objective")
    tracking_objective = _parse_float(
        row["tracking_objective"], field="tracking_objective"
    )
    if not np.isfinite(objective) or not np.isfinite(tracking_objective):
        raise AnalysisError(f"{label} must have finite objective values")

    generated = _parse_int(row["generated_schedules"], field="generated_schedules")
    for count_field in ("solve_attempt_count", "pool_classified_count"):
        value = str(row.get(count_field, "")).strip()
        if value and _parse_int(value, field=count_field) != generated:
            raise AnalysisError(
                f"{label} has {count_field}={value}, expected {generated}"
            )
    for field in TIME_FIELDS:
        if _finite_positive(row[field], field=field) is None:
            raise AnalysisError(f"{label} requires a finite positive {field}")


def analyze_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    required_methods: Sequence[str] = METHODS,
) -> list[dict[str, object]]:
    """Validate isolated runs and attach reference-relative metrics."""
    if not rows:
        raise AnalysisError("at least one isolated row is required")

    indexed: dict[tuple[str, int, str], Mapping[str, object]] = {}
    for row in rows:
        source_label = str(row.get("source_csv", "input row"))
        _require_fields(row, source_label)
        _validate_objective_metadata(row, source_label)
        _validate_success_metadata(row, source_label)
        if not _parse_bool(row["timing_isolated"], field="timing_isolated"):
            raise AnalysisError(
                f"{row.get('source_csv', 'input row')} is not an isolated timing run"
            )
        key = _run_key(row)
        if key in indexed:
            raise AnalysisError(
                "duplicate isolated result for "
                f"(scene={key[0]}, seed={key[1]}, method={key[2]})"
            )
        indexed[key] = row

    expected_methods = set(required_methods)
    if expected_methods != set(METHODS):
        raise AnalysisError(
            "required_methods must contain exactly the formal benchmark methods"
        )
    scene_seeds = {(scene, seed) for scene, seed, _ in indexed}
    for scene, seed in sorted(scene_seeds):
        observed = {
            method
            for row_scene, row_seed, method in indexed
            if row_scene == scene and row_seed == seed
        }
        if observed != expected_methods:
            missing = sorted(expected_methods - observed)
            extra = sorted(observed - expected_methods)
            raise AnalysisError(
                "incomplete method matrix for "
                f"(scene={scene}, seed={seed}); missing={missing}, extra={extra}"
            )

    cohort_signatures = {_cohort_signature(row) for row in indexed.values()}
    if len(cohort_signatures) != 1:
        raise AnalysisError(
            "provenance/configuration mismatch across benchmark cohort"
        )

    references: dict[tuple[str, int], Mapping[str, object]] = {}
    serial_references: dict[tuple[str, int], Mapping[str, object]] = {}
    for (scene, seed, method), row in indexed.items():
        if method == REFERENCE_METHOD:
            _validate_reference(row)
            references[(scene, seed)] = row
        elif method == SERIAL_METHOD:
            serial_references[(scene, seed)] = row

    missing = sorted(scene_seed for scene_seed in scene_seeds if scene_seed not in references)
    if missing:
        labels = ", ".join(f"({scene}, seed={seed})" for scene, seed in missing)
        raise AnalysisError(f"missing complete {REFERENCE_METHOD} for: {labels}")

    analyzed: list[dict[str, object]] = []
    for key in sorted(
        indexed,
        key=lambda item: (item[0], item[1], item[2] != REFERENCE_METHOD, item[2]),
    ):
        scene, seed, method = key
        source = indexed[key]
        reference = references[(scene, seed)]
        if _pool_signature(source) != _pool_signature(reference):
            raise AnalysisError(
                f"candidate pool mismatch for (scene={scene}, seed={seed}, method={method})"
            )

        row = dict(source)
        success = _parse_bool(source["run_success"], field="run_success")
        objective = _parse_float(source["objective"], field="objective")
        tracking_objective = _parse_float(
            source["tracking_objective"], field="tracking_objective"
        )
        reference_objective = _parse_float(reference["objective"], field="objective")
        reference_tracking_objective = _parse_float(
            reference["tracking_objective"], field="tracking_objective"
        )
        objective_delta = np.nan
        signed_relative_gap = np.nan
        absolute_relative_gap = np.nan
        if success:
            if not np.isfinite(objective) or not np.isfinite(tracking_objective):
                raise AnalysisError(
                    f"successful result for (scene={scene}, seed={seed}, "
                    f"method={method}) requires finite objective values"
                )
            objective_delta = tracking_objective - reference_tracking_objective
            signed_relative_gap = objective_delta / max(
                1.0, abs(reference_tracking_objective)
            )
            absolute_relative_gap = abs(signed_relative_gap)
        row["pool_reference_method"] = REFERENCE_METHOD
        row["pool_reference_objective"] = reference_objective
        row["pool_reference_tracking_objective"] = reference_tracking_objective
        row["pool_objective_delta"] = objective_delta
        row["signed_relative_pool_incumbent_gap"] = signed_relative_gap
        row["absolute_relative_pool_incumbent_gap"] = absolute_relative_gap
        row["relative_pool_incumbent_gap"] = absolute_relative_gap

        reference_success = _parse_bool(reference["run_success"], field="run_success")
        for time_field, speedup_field in SPEEDUP_FIELDS.items():
            candidate_time = _finite_positive(source[time_field], field=time_field)
            reference_time = _finite_positive(reference[time_field], field=time_field)
            row[speedup_field] = (
                reference_time / candidate_time
                if success
                and reference_success
                and candidate_time is not None
                and reference_time is not None
                else np.nan
            )
        serial = serial_references.get((scene, seed))
        serial_success = (
            _parse_bool(serial["run_success"], field="run_success")
            if serial is not None
            else False
        )
        for time_field, speedup_field in SERIAL_SPEEDUP_FIELDS.items():
            candidate_time = _finite_positive(source[time_field], field=time_field)
            serial_time = (
                _finite_positive(serial[time_field], field=time_field)
                if serial is not None
                else None
            )
            row[speedup_field] = (
                serial_time / candidate_time
                if success
                and serial_success
                and candidate_time is not None
                and serial_time is not None
                else np.nan
            )
        analyzed.append(row)
    return analyzed


def _finite_values(
    rows: Sequence[Mapping[str, object]], field: str
) -> np.ndarray:
    values = np.asarray(
        [_parse_float(row[field], field=field) for row in rows], dtype=np.float64
    )
    return values[np.isfinite(values)]


def _median(values: np.ndarray) -> float:
    return float(np.median(values)) if values.size else np.nan


def _p95(values: np.ndarray) -> float:
    return float(np.percentile(values, 95)) if values.size else np.nan


def aggregate_rows(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Aggregate successful isolated runs by scene and method."""
    groups: dict[tuple[str, str], list[Mapping[str, object]]] = {}
    for row in rows:
        key = (str(row["scene"]), str(row["method"]))
        groups.setdefault(key, []).append(row)

    aggregate: list[dict[str, object]] = []
    for (scene, method), group in sorted(groups.items()):
        group = sorted(group, key=lambda row: _parse_int(row["seed"], field="seed"))
        successful = [
            row
            for row in group
            if _parse_bool(row["run_success"], field="run_success")
        ]
        seeds = [_parse_int(row["seed"], field="seed") for row in group]
        output: dict[str, object] = {
            "scene": scene,
            "method": method,
            "seeds": ";".join(str(seed) for seed in seeds),
            "seed_count": len(set(seeds)),
            "run_count": len(group),
            "success_count": len(successful),
            "success_rate": len(successful) / len(group),
            "success": len(successful) / len(group),
        }
        for field in TIME_FIELDS:
            values = _finite_values(successful, field)
            output[f"median_{field}"] = _median(values)
            output[f"p95_{field}"] = _p95(values)
        objective_deltas = _finite_values(successful, "pool_objective_delta")
        signed_gaps = _finite_values(
            successful, "signed_relative_pool_incumbent_gap"
        )
        absolute_gaps = _finite_values(
            successful, "absolute_relative_pool_incumbent_gap"
        )
        output["median_pool_objective_delta"] = _median(objective_deltas)
        output["max_absolute_pool_objective_delta"] = (
            float(np.max(np.abs(objective_deltas)))
            if objective_deltas.size
            else np.nan
        )
        output["median_signed_relative_pool_incumbent_gap"] = _median(
            signed_gaps
        )
        output["median_absolute_relative_pool_incumbent_gap"] = _median(
            absolute_gaps
        )
        output["max_absolute_relative_pool_incumbent_gap"] = (
            float(np.max(absolute_gaps)) if absolute_gaps.size else np.nan
        )
        output["median_relative_pool_incumbent_gap"] = _median(absolute_gaps)
        output["max_relative_pool_incumbent_gap"] = (
            float(np.max(absolute_gaps)) if absolute_gaps.size else np.nan
        )
        robustness = _finite_values(successful, "stl_robustness")
        clearance = _finite_values(successful, "certified_clearance_lb")
        output["min_stl_robustness"] = (
            float(np.min(robustness)) if robustness.size else np.nan
        )
        output["min_certified_clearance_lb"] = (
            float(np.min(clearance)) if clearance.size else np.nan
        )
        for speedup_field in (
            *SPEEDUP_FIELDS.values(),
            *SERIAL_SPEEDUP_FIELDS.values(),
        ):
            output[f"median_{speedup_field}"] = _median(
                _finite_values(successful, speedup_field)
            )
        aggregate.append(output)
    return aggregate


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise AnalysisError(f"cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(
    rows: Sequence[Mapping[str, object]], path: Path
) -> None:
    if not rows:
        raise AnalysisError("cannot plot an empty aggregate")
    ordered = sorted(rows, key=lambda row: (str(row["scene"]), str(row["method"])))
    methods = sorted({str(row["method"]) for row in ordered})
    palette = plt.get_cmap("tab10")
    colors = {method: palette(index % 10) for index, method in enumerate(methods)}
    y = np.arange(len(ordered), dtype=np.float64)
    labels = [f"{row['scene']}\n{row['method']}" for row in ordered]

    figure, axes = plt.subplots(
        1,
        5,
        figsize=(23.5, max(6.5, 0.55 * len(ordered) + 2.5)),
        sharey=True,
    )
    timing_panels = (
        (
            "median_speedup_precompiled_first_valid_vs_serial",
            "median_precompiled_first_valid_ms",
            "Phase-sum first valid vs serial",
            "Precompiled proxy speedup vs serial",
        ),
        (
            "median_speedup_precompiled_pipeline_vs_serial",
            "median_precompiled_pipeline_ms",
            "Phase-sum pipeline vs serial",
            "Precompiled proxy speedup vs serial",
        ),
        (
            "median_speedup_observed_pipeline_wall_vs_serial",
            "median_observed_pipeline_wall_ms",
            "Observed isolated wall vs serial",
            "Observed wall-time speedup vs serial",
        ),
        (
            "median_speedup_observed_pipeline_wall",
            "median_observed_pipeline_wall_ms",
            "Observed wall vs OSQP reference",
            "Observed speedup vs OSQP quality reference",
        ),
    )
    for axis, (speedup_field, timing_field, title, xlabel) in zip(
        axes[:4], timing_panels
    ):
        values = np.asarray(
            [_parse_float(row[speedup_field], field=speedup_field) for row in ordered]
        )
        finite = values[np.isfinite(values) & (values >= 0.0)]
        maximum = max(1.5, float(np.max(finite)) if finite.size else 1.0)
        axis.set_xlim(0.0, maximum * 1.38)
        axis.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)
        for index, (row, value) in enumerate(zip(ordered, values)):
            color = colors[str(row["method"])]
            if np.isfinite(value) and value >= 0.0:
                axis.barh(index, value, height=0.68, color=color, alpha=0.85)
                timing = _parse_float(row[timing_field], field=timing_field)
                axis.text(
                    value + maximum * 0.025,
                    index,
                    f"{value:.2f}x\n{timing:.0f} ms",
                    va="center",
                    ha="left",
                    fontsize=7.5,
                )
            else:
                axis.text(
                    maximum * 0.025,
                    index,
                    "N/A",
                    va="center",
                    ha="left",
                    fontsize=7.5,
                    color="#666666",
                )
        axis.set_title(title, fontsize=11)
        axis.set_xlabel(xlabel, fontsize=8.5)
        axis.grid(axis="x", color="#dddddd", linewidth=0.7)

    gap_axis = axes[4]
    gaps = 100.0 * np.asarray(
        [
            _parse_float(
                row["median_relative_pool_incumbent_gap"],
                field="median_relative_pool_incumbent_gap",
            )
            for row in ordered
        ]
    )
    finite_gaps = gaps[np.isfinite(gaps) & (gaps >= 0.0)]
    extent = max(
        1e-4,
        float(np.max(finite_gaps)) if finite_gaps.size else 1e-4,
    )
    gap_axis.set_xlim(0.0, 1.4 * extent)
    gap_axis.axvline(0.0, color="#333333", linewidth=1.0)
    for index, (row, value) in enumerate(zip(ordered, gaps)):
        color = colors[str(row["method"])]
        if not np.isfinite(value):
            gap_axis.text(
                0.04 * extent,
                index,
                "no success",
                va="center",
                ha="left",
                fontsize=7.5,
                color="#666666",
            )
            continue
        gap_axis.barh(index, value, height=0.68, color=color, alpha=0.85)
        gap_axis.text(
            value + 0.04 * extent,
            index,
            f"{value:.4f}%",
            va="center",
            ha="left",
            fontsize=7.5,
        )
    gap_axis.set_title("Absolute tracking-cost gap", fontsize=11)
    gap_axis.set_xlabel("Median absolute relative gap (%)", fontsize=8.5)
    gap_axis.grid(axis="x", color="#dddddd", linewidth=0.7)

    axes[0].set_yticks(y, labels=labels, fontsize=7.5)
    axes[0].invert_yaxis()
    for axis in axes:
        axis.tick_params(axis="x", labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle(
        "Isolated complex STL benchmark comparison\n"
        "First two panels are precompiled phase-sum proxies; next two are "
        "observed isolated wall time; speedup > 1 is faster",
        fontsize=13,
    )
    figure.legend(
        handles=[Patch(facecolor=colors[method], label=method) for method in methods],
        loc="lower center",
        ncol=min(4, len(methods)),
        frameon=False,
        fontsize=8.5,
    )
    figure.tight_layout(rect=(0.0, 0.06, 1.0, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze one-row isolated MAPS-RSS complex benchmark CSVs against "
            "a complete OSQP candidate-pool reference"
        )
    )
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--pattern", default="*.csv")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--combined-csv", type=Path)
    parser.add_argument("--aggregate-csv", type=Path)
    parser.add_argument("--plot", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    combined_path = args.combined_csv or args.input_dir / "combined.csv"
    aggregate_path = args.aggregate_csv or args.input_dir / "aggregate.csv"
    plot_path = args.plot or args.input_dir / "comparison.png"
    try:
        rows = load_isolated_rows(
            args.input_dir,
            pattern=args.pattern,
            recursive=args.recursive,
            excluded_paths=(combined_path, aggregate_path),
        )
        analyzed = analyze_rows(rows)
        aggregate = aggregate_rows(analyzed)
        write_csv(combined_path, analyzed)
        write_csv(aggregate_path, aggregate)
        plot_comparison(aggregate, plot_path)
    except AnalysisError as error:
        raise SystemExit(f"error: {error}") from error
    print(
        f"Analyzed {len(analyzed)} isolated runs into {len(aggregate)} "
        f"scene/method groups.\n"
        f"Combined CSV: {combined_path}\n"
        f"Aggregate CSV: {aggregate_path}\n"
        f"Comparison plot: {plot_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
