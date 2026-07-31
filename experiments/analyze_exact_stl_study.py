from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any, Iterable, Mapping, Sequence


STUDY_SCHEMA_VERSION = "exact-stl-publication-study-v1"
RECORD_SCHEMA_VERSION = "exact-stl-benchmark-record-v1"
ANALYSIS_SCHEMA_VERSION = "exact-stl-publication-analysis-v1"
ANYTIME_TRACE_SCHEMA_VERSION = "exact-stl-anytime-trace-v1"
SOLVED_STATUSES = frozenset(("OPTIMAL", "OPTIMAL_TOLERANCE"))
NUMERICAL_STATUSES = frozenset(("NUMERICAL_UNKNOWN",))
BASELINE_VARIANT = "lazy"
ABLATION_VARIANTS = (
    "eager",
    "no-strong-branch",
    "no-violation",
    "no-route-screen",
)
EXECUTION_CONFIG_FIELDS = (
    "page_size",
    "frontier_wave_size",
    "device_batch_size",
    "child_admission_budget",
    "adaptive_child_admission",
    "prepared_node_rows",
    "deterministic_bound_ordering",
    "bound_order_quantum",
    "record_anytime_trace",
    "anytime_trace_max_points",
    "accept_validated_max_iter_primals",
    "route_primal_rescue_lanes",
    "route_primal_rescue_iterations",
    "route_primal_rescue_rho",
    "mixed_precision_probes",
    "mixed_precision_polish",
    "mixed_precision_polish_iterations",
    "max_nodes",
    "probe_iterations",
)
SOLVER_AUDIT_STAT_FIELDS = (
    "frontier_waves",
    "max_frontier_size",
    "max_wave_nodes",
    "branch_bundles_created",
    "deferred_child_admissions",
    "max_deferred_children",
    "admission_budget_increases",
    "admission_budget_decreases",
    "min_child_admission_budget",
    "max_child_admission_budget",
    "numerical_nodes_parked",
    "numerical_nodes_with_valid_bounds",
    "prepared_batches",
    "prepared_lanes",
    "probe_metadata_transfers",
    "fp32_candidate_batches",
    "fp32_candidate_lanes",
    "fp64_bound_verifications",
    "fp64_certificate_verifications",
    "fp64_probe_recoveries",
    "exact_polish_batches",
    "exact_polish_lanes",
    "fp32_polish_batches",
    "fp32_polish_lanes",
    "fp32_polish_accepted_lanes",
    "fp32_polish_factor_failures",
    "fp32_polish_numerical_rejections",
    "fp32_polish_primal_rejections",
    "fp32_polish_bound_rejections",
    "fp64_polish_recovery_batches",
    "fp64_polish_recoveries",
    "route_primal_rescue_batches",
    "route_primal_rescue_lanes",
    "route_primal_rescue_validated_max_iter",
    "route_primal_rescue_successes",
    "relaxation_completion_validated_max_iter",
)


class AnalysisError(ValueError):
    """Raised when study artifacts cannot support a valid comparison."""


@dataclass(frozen=True)
class LoadedRecord:
    cell_id: str
    variant: str
    cell_configuration: Mapping[str, Any]
    record: Mapping[str, Any]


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


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AnalysisError(f"cannot read JSON artifact {path}: {error}") from error
    if not isinstance(value, dict):
        raise AnalysisError(f"JSON artifact must contain an object: {path}")
    return value


def _load_jsonl(path: Path) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise AnalysisError(f"cannot read JSONL artifact {path}: {error}") from error
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise AnalysisError(
                f"invalid JSON at {path}:{line_number}: {error}"
            ) from error
        if not isinstance(value, dict):
            raise AnalysisError(f"record at {path}:{line_number} is not an object")
        records.append(value)
    if not records:
        raise AnalysisError(f"study cell has no benchmark records: {path}")
    return records


def _finite_float(value: Any, *, field: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise AnalysisError(f"{field} must be numeric, got {value!r}") from error
    if not math.isfinite(parsed):
        raise AnalysisError(f"{field} must be finite, got {value!r}")
    return parsed


def _int(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise AnalysisError(f"{field} must be an integer, got {value!r}")
    parsed = _finite_float(value, field=field)
    if not parsed.is_integer():
        raise AnalysisError(f"{field} must be an integer, got {value!r}")
    return int(parsed)


def _nested(record: Mapping[str, Any], *path: str) -> Any:
    value: Any = record
    for name in path:
        if not isinstance(value, Mapping) or name not in value:
            raise AnalysisError(f"benchmark record is missing {'.'.join(path)}")
        value = value[name]
    return value


def _optional_nonnegative_stat(stats: Mapping[str, Any], field: str) -> int:
    if field not in stats:
        return 0
    value = stats[field]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AnalysisError(
            f"stats.{field} must be a nonnegative integer, got {value!r}"
        )
    return value


def _trace_number(
    value: Any,
    *,
    field: str,
) -> tuple[float | None, str]:
    if not isinstance(value, Mapping):
        raise AnalysisError(f"{field} must be a trace number object")
    kind = value.get("kind")
    if kind not in (
        "finite",
        "positive_infinity",
        "negative_infinity",
        "nan",
    ):
        raise AnalysisError(f"{field}.kind is invalid: {kind!r}")
    raw_value = value.get("value")
    if kind == "finite":
        return _finite_float(raw_value, field=f"{field}.value"), kind
    if raw_value is not None:
        raise AnalysisError(f"{field}.value must be null for kind {kind!r}")
    return None, kind


def _require_matching_trace_number(
    trace_value: Any,
    record_value: Any,
    *,
    field: str,
    nonfinite_kind: str,
) -> None:
    value, kind = _trace_number(trace_value, field=f"trace.{field}")
    if record_value is None:
        if kind != nonfinite_kind:
            raise AnalysisError(
                f"trace.{field} kind {kind!r} disagrees with the final record"
            )
        return
    expected = _finite_float(record_value, field=f"record.{field}")
    if kind != "finite" or not math.isclose(
        value,
        expected,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise AnalysisError(f"trace.{field} disagrees with the final record")


def _validated_anytime_trace(
    record: Mapping[str, Any],
    solver_config: Mapping[str, Any],
    *,
    context: str,
) -> Mapping[str, Any] | None:
    requested = solver_config.get("record_anytime_trace") is True
    trace = record.get("anytime_trace")
    if not requested:
        if trace is not None:
            raise AnalysisError(f"{context} contains an unrequested anytime trace")
        return None
    if not isinstance(trace, Mapping):
        raise AnalysisError(f"{context} is missing its requested anytime trace")
    expected_constants = {
        "schema_version": ANYTIME_TRACE_SCHEMA_VERSION,
        "clock": "time.perf_counter",
        "elapsed_origin": "solve_event_stl_miqp_entry",
        "search_elapsed_origin": "post_setup_search_start",
        "time_unit": "milliseconds",
        "objective_semantics": (
            "full_quadratic_tracking_objective_including_offset"
        ),
    }
    mismatched = tuple(
        field
        for field, expected in expected_constants.items()
        if trace.get(field) != expected
    )
    if mismatched:
        raise AnalysisError(
            f"{context} anytime trace metadata mismatch: {', '.join(mismatched)}"
        )
    max_points = _int(trace.get("max_points"), field="trace.max_points")
    expected_max_points = _int(
        solver_config.get("anytime_trace_max_points"),
        field="solver_config.anytime_trace_max_points",
    )
    if max_points < 4 or max_points != expected_max_points:
        raise AnalysisError(f"{context} anytime trace capacity mismatch")
    if not isinstance(trace.get("truncated"), bool):
        raise AnalysisError(f"{context} anytime trace truncated flag is invalid")
    objective_offset = _finite_float(
        trace.get("objective_offset"),
        field="trace.objective_offset",
    )
    record_offset = _finite_float(
        record.get("objective_offset"),
        field="record.objective_offset",
    )
    if objective_offset != record_offset:
        raise AnalysisError(f"{context} anytime trace objective offset mismatch")
    points = trace.get("points")
    if not isinstance(points, list) or not points:
        raise AnalysisError(f"{context} anytime trace has no points")
    point_count = _int(trace.get("point_count"), field="trace.point_count")
    if point_count != len(points) or len(points) > max_points:
        raise AnalysisError(f"{context} anytime trace point count mismatch")
    sequences: list[int] = []
    elapsed_values: list[float] = []
    search_elapsed_values: list[float] = []
    search_clock_started = False
    valid_events = frozenset(
        ("solve_start", "search_start", "incumbent_update", "wave_end", "solve_end")
    )
    for index, point in enumerate(points):
        if not isinstance(point, Mapping):
            raise AnalysisError(f"{context} anytime trace point {index} is invalid")
        sequence = _int(point.get("sequence"), field="trace.sequence")
        sequences.append(sequence)
        elapsed = _finite_float(point.get("elapsed_ms"), field="trace.elapsed_ms")
        if elapsed < 0.0:
            raise AnalysisError("trace.elapsed_ms must be nonnegative")
        elapsed_values.append(elapsed)
        search_elapsed = point.get("search_elapsed_ms")
        if search_elapsed is None:
            if search_clock_started:
                raise AnalysisError("trace.search_elapsed_ms cannot return to null")
        else:
            search_clock_started = True
            parsed_search_elapsed = _finite_float(
                search_elapsed,
                field="trace.search_elapsed_ms",
            )
            if parsed_search_elapsed < 0.0:
                raise AnalysisError("trace.search_elapsed_ms must be nonnegative")
            search_elapsed_values.append(parsed_search_elapsed)
        event = point.get("event")
        if event not in valid_events:
            raise AnalysisError(f"{context} anytime trace event is invalid")
        source = point.get("incumbent_source")
        if source is not None and not isinstance(source, str):
            raise AnalysisError(f"{context} anytime trace source is invalid")
        for field in (
            "frontier_wave",
            "nodes_processed",
            "frontier_size",
            "incumbent_updates",
            "wave_page_nodes",
            "active_nodes",
            "deferred_children",
            "admission_budget",
            "next_admission_budget",
            "numerical_parked_delta",
            "numerical_parked_total",
            "fp64_recovery_delta",
            "fp64_recovery_total",
            "unresolved_count",
            "closed_count",
        ):
            value = _int(point.get(field), field=f"trace.{field}")
            if value < 0:
                raise AnalysisError(f"trace.{field} must be nonnegative")
        numbers = {
            field: _trace_number(point.get(field), field=f"trace.{field}")
            for field in (
                "raw_objective_upper_bound",
                "raw_objective_lower_bound",
                "objective_upper_bound",
                "objective_lower_bound",
                "relative_gap",
            )
        }
        for raw_field, full_field in (
            ("raw_objective_upper_bound", "objective_upper_bound"),
            ("raw_objective_lower_bound", "objective_lower_bound"),
        ):
            raw_value, raw_kind = numbers[raw_field]
            full_value, full_kind = numbers[full_field]
            if raw_kind != full_kind:
                raise AnalysisError(f"{context} anytime trace bound kinds disagree")
            if raw_kind == "finite" and not math.isclose(
                full_value,
                raw_value + objective_offset,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise AnalysisError(f"{context} anytime trace offset is inconsistent")
    if sequences[0] != 0 or any(
        right <= left for left, right in zip(sequences, sequences[1:])
    ):
        raise AnalysisError(f"{context} anytime trace sequence is invalid")
    if not trace["truncated"] and sequences != list(range(len(points))):
        raise AnalysisError(f"{context} untruncated anytime trace has a sequence gap")
    if trace["truncated"] and len(points) != max_points:
        raise AnalysisError(f"{context} truncated anytime trace is below capacity")
    if any(
        right < left for left, right in zip(elapsed_values, elapsed_values[1:])
    ):
        raise AnalysisError(f"{context} anytime trace elapsed time is not monotone")
    if any(
        right < left
        for left, right in zip(
            search_elapsed_values,
            search_elapsed_values[1:],
        )
    ):
        raise AnalysisError(
            f"{context} anytime trace search elapsed time is not monotone"
        )
    if points[0].get("event") != "solve_start" or points[-1].get(
        "event"
    ) != "solve_end":
        raise AnalysisError(f"{context} anytime trace endpoints are invalid")
    stats = record.get("stats")
    if not isinstance(stats, Mapping):
        raise AnalysisError(f"{context} is missing solver stats")
    stats_points = _int(
        stats.get("anytime_trace_points"),
        field="stats.anytime_trace_points",
    )
    stats_truncated = stats.get("anytime_trace_truncated")
    if stats_points != point_count or stats_truncated is not trace["truncated"]:
        raise AnalysisError(f"{context} anytime trace/stats summary mismatch")
    final_point = points[-1]
    _require_matching_trace_number(
        final_point.get("objective_upper_bound"),
        record.get("objective_upper_bound"),
        field="objective_upper_bound",
        nonfinite_kind="positive_infinity",
    )
    _require_matching_trace_number(
        final_point.get("objective_lower_bound"),
        record.get("objective_lower_bound"),
        field="objective_lower_bound",
        nonfinite_kind=(
            "positive_infinity"
            if record.get("status") == "INFEASIBLE"
            else "negative_infinity"
        ),
    )
    _require_matching_trace_number(
        final_point.get("relative_gap"),
        record.get("relative_gap"),
        field="relative_gap",
        nonfinite_kind="positive_infinity",
    )
    return trace


def _validate_cell_record(
    cell_id: str,
    configuration: Mapping[str, Any],
    record: Mapping[str, Any],
) -> None:
    if record.get("schema_version") != RECORD_SCHEMA_VERSION:
        raise AnalysisError(f"{cell_id} has an unsupported benchmark record schema")
    expected = {
        "scene": configuration.get("scene"),
        "horizon": configuration.get("T"),
        "seed": configuration.get("seed"),
    }
    for field, expected_value in expected.items():
        if expected_value is None or record.get(field) != expected_value:
            raise AnalysisError(
                f"{cell_id} record/config mismatch for {field}: "
                f"record={record.get(field)!r}, cell={expected_value!r}"
            )
    variant = configuration.get("variant")
    solver_config = record.get("solver_config")
    if not isinstance(solver_config, Mapping):
        raise AnalysisError(f"{cell_id} record is missing solver_config")
    expected_config = {
        "page_size": configuration.get("page_size"),
        "frontier_wave_size": configuration.get("frontier_wave_size"),
        "device_batch_size": configuration.get("device_batch_size"),
        "child_admission_budget": configuration.get("child_admission_budget"),
        "adaptive_child_admission": configuration.get(
            "adaptive_child_admission"
        ),
        "prepared_node_rows": configuration.get("prepared_node_rows"),
        "deterministic_bound_ordering": configuration.get(
            "deterministic_bound_ordering"
        ),
        "bound_order_quantum": configuration.get("bound_order_quantum"),
        "record_anytime_trace": configuration.get("record_anytime_trace"),
        "anytime_trace_max_points": configuration.get(
            "anytime_trace_max_points"
        ),
        "accept_validated_max_iter_primals": configuration.get(
            "accept_validated_max_iter_primals"
        ),
        "route_primal_rescue_lanes": configuration.get(
            "route_primal_rescue_lanes"
        ),
        "route_primal_rescue_iterations": configuration.get(
            "route_primal_rescue_iterations"
        ),
        "route_primal_rescue_rho": configuration.get(
            "route_primal_rescue_rho"
        ),
        "mixed_precision_probes": configuration.get("mixed_precision_probes"),
        "mixed_precision_polish": configuration.get("mixed_precision_polish"),
        "max_nodes": configuration.get("max_nodes"),
        "probe_iterations": configuration.get("probe_iterations"),
        "mixed_precision_polish_iterations": configuration.get(
            "mixed_precision_polish_iterations"
        ),
    }
    for field, expected_value in expected_config.items():
        if field in configuration and (
            field not in solver_config or solver_config.get(field) != expected_value
        ):
            raise AnalysisError(
                f"{cell_id} solver/config mismatch for {field}: "
                f"record={solver_config.get(field)!r}, cell={expected_value!r}"
            )
    if variant == "eager" and (
        solver_config.get("relaxation_completion_attempts") != 0
        or solver_config.get("relaxation_completion_polish_attempts") != 0
    ):
        raise AnalysisError(f"{cell_id} eager variant still enables lazy completion")
    if variant == "no-strong-branch" and solver_config.get(
        "literal_events_per_round"
    ) != 0:
        raise AnalysisError(f"{cell_id} no-strong-branch variant is misconfigured")
    if variant == "no-violation" and solver_config.get("use_violation_branching"):
        raise AnalysisError(f"{cell_id} no-violation variant is misconfigured")
    if variant == "no-route-screen":
        attempts = _int(
            solver_config.get("primal_heuristic_attempts"),
            field="primal_heuristic_attempts",
        )
        if (
            solver_config.get("primal_heuristic_candidates") != 0
            or attempts <= 0
        ):
            raise AnalysisError(f"{cell_id} no-route-screen variant is misconfigured")
    if record.get("objective_semantics") != (
        "full_quadratic_tracking_objective_including_offset"
    ):
        raise AnalysisError(f"{cell_id} uses incompatible objective semantics")
    _finite_float(_nested(record, "timing", "wall_solver_seconds"), field="wall time")
    if record.get("validation_accepted") and record.get("validation") is None:
        raise AnalysisError(f"{cell_id} accepts a missing validation result")
    _validated_anytime_trace(
        record,
        solver_config,
        context=f"{cell_id} record",
    )


def load_study(study_dir: Path) -> tuple[Mapping[str, Any], list[LoadedRecord]]:
    study_dir = study_dir.resolve()
    manifest = _load_json(study_dir / "manifest.json")
    if manifest.get("schema_version") != STUDY_SCHEMA_VERSION:
        raise AnalysisError("unsupported exact STL publication study schema")
    if manifest.get("status") != "completed":
        raise AnalysisError(
            f"study must be completed before analysis, got {manifest.get('status')!r}"
        )
    cells = manifest.get("cells")
    if not isinstance(cells, list) or not cells:
        raise AnalysisError("study manifest has no cells")

    loaded: list[LoadedRecord] = []
    seen_cell_ids: set[str] = set()
    source_states: set[tuple[Any, Any, Any]] = set()
    for cell in cells:
        if not isinstance(cell, Mapping):
            raise AnalysisError("study manifest contains a non-object cell")
        cell_id = str(cell.get("cell_id", ""))
        if not cell_id or cell_id in seen_cell_ids:
            raise AnalysisError(f"invalid or duplicate study cell id: {cell_id!r}")
        seen_cell_ids.add(cell_id)
        if cell.get("status") != "completed":
            raise AnalysisError(f"study cell {cell_id} is not completed")
        configuration = cell.get("configuration")
        if not isinstance(configuration, Mapping):
            raise AnalysisError(f"study cell {cell_id} has no configuration")
        variant = str(configuration.get("variant", ""))
        if variant not in (BASELINE_VARIANT, *ABLATION_VARIANTS):
            raise AnalysisError(f"study cell {cell_id} has unknown variant {variant!r}")
        suite_path = Path(str(cell.get("suite_path", "")))
        if not suite_path.is_absolute():
            suite_path = study_dir / suite_path
        suite_manifest = _load_json(suite_path / "manifest.json")
        if suite_manifest.get("status") != "completed":
            raise AnalysisError(f"child suite for {cell_id} is not completed")
        source = suite_manifest.get("source_provenance")
        if not isinstance(source, Mapping) or source.get("tracked_dirty") is not False:
            raise AnalysisError(f"child suite for {cell_id} is not from a clean source")
        source_states.add(
            (
                source.get("revision"),
                source.get("tracked_diff_sha256"),
                source.get("benchmark_source_sha256"),
            )
        )
        records_path = Path(str(suite_manifest.get("records_jsonl", "records.jsonl")))
        if not records_path.is_absolute():
            records_path = suite_path / records_path
        for record in _load_jsonl(records_path):
            _validate_cell_record(cell_id, configuration, record)
            loaded.append(LoadedRecord(cell_id, variant, configuration, record))
    if len(source_states) != 1:
        raise AnalysisError("source provenance differs across study cells")
    return manifest, loaded


def _quantile(values: Iterable[float], probability: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _record_key(item: LoadedRecord) -> tuple[Any, ...]:
    record = item.record
    return (
        record["scene"],
        _int(record["horizon"], field="horizon"),
        _int(record["seed"], field="seed"),
        str(record["requested_backend"]),
        str(record["timing_mode"]),
        _int(record["repetition"], field="repetition"),
        *(
            _execution_config_value(item, field)
            for field in EXECUTION_CONFIG_FIELDS
        ),
    )


def _execution_config_value(item: LoadedRecord, field: str) -> Any:
    if field in item.cell_configuration:
        return item.cell_configuration[field]
    solver_config = item.record.get("solver_config")
    if isinstance(solver_config, Mapping):
        return solver_config.get(field)
    return None


def _base_row(item: LoadedRecord) -> dict[str, Any]:
    record = item.record
    stats = record["stats"]
    if not isinstance(stats, Mapping):
        raise AnalysisError("stats must be an object")
    timing = record["timing"]
    complexity = record.get("task_complexity", {})
    if not isinstance(complexity, Mapping):
        raise AnalysisError("task_complexity must be an object when present")
    breakdown = timing.get("breakdown_seconds", {})
    if not isinstance(breakdown, Mapping):
        raise AnalysisError("timing.breakdown_seconds must be an object when present")
    git = record.get("git", {})
    if not isinstance(git, Mapping):
        raise AnalysisError("git provenance must be an object when present")
    validation = record.get("validation")
    if validation is not None and not isinstance(validation, Mapping):
        raise AnalysisError("validation must be an object when present")
    wall = _finite_float(timing["wall_solver_seconds"], field="wall time")
    gap_value = record.get("relative_gap")
    relative_gap = (
        float(gap_value)
        if gap_value is not None and math.isfinite(float(gap_value))
        else None
    )
    probe_lanes = _int(stats["probe_lanes"], field="probe_lanes")
    primal_screen_candidates = _int(
        stats["primal_screen_candidates"],
        field="primal_screen_candidates",
    )
    probe_batches = _int(stats["probe_batches"], field="probe_batches")
    primal_screen_batches = _int(
        stats["primal_screen_batches"],
        field="primal_screen_batches",
    )
    search_probe_lanes = probe_lanes - primal_screen_candidates
    search_probe_batches = probe_batches - primal_screen_batches
    if search_probe_lanes < 0 or search_probe_batches < 0:
        raise AnalysisError("primal screen work exceeds total probe work")
    adaptive_wave_stats = {
        field: _optional_nonnegative_stat(stats, field)
        for field in SOLVER_AUDIT_STAT_FIELDS
    }
    return {
        "cell_id": item.cell_id,
        "variant": item.variant,
        "scene": record["scene"],
        "horizon": record["horizon"],
        "seed": record["seed"],
        "backend": record["requested_backend"],
        "timing_mode": record["timing_mode"],
        "repetition": record["repetition"],
        **{
            field: _execution_config_value(item, field)
            for field in EXECUTION_CONFIG_FIELDS
        },
        "source_revision": git.get("revision"),
        **{
            field: complexity.get(field)
            for field in (
                "event_count",
                "precedence_count",
                "always_predicate_count",
                "strong_until_count",
                "event_group_count",
                "event_total_options",
                "obstacle_count",
                "obstacle_group_count",
                "obstacle_total_options",
                "logical_group_count",
                "logical_total_options",
            )
        },
        "status": record["status"],
        "solved": record["status"] in SOLVED_STATUSES,
        "numerical_unknown": record["status"] in NUMERICAL_STATUSES,
        "validation_accepted": bool(record["validation_accepted"]),
        "minimum_stl_robustness": (
            validation.get("minimum_stl_robustness")
            if validation is not None
            else None
        ),
        "certified_obstacle_clearance_lower_bound": (
            validation.get("certified_obstacle_clearance_lower_bound")
            if validation is not None
            else None
        ),
        "wall_solver_seconds": wall,
        **{
            f"timing_{field}_seconds": breakdown.get(field)
            for field in (
                "setup",
                "search_host",
                "probe_device",
                "probe_metadata_transfer",
                "polish_refinement",
                "validation_host",
            )
        },
        "objective_upper_bound": record.get("objective_upper_bound"),
        "objective_lower_bound": record.get("objective_lower_bound"),
        "relative_gap": relative_gap,
        "nodes_created": stats["nodes_created"],
        "nodes_processed": stats["nodes_processed"],
        **adaptive_wave_stats,
        "probe_batches": probe_batches,
        "probe_lanes": probe_lanes,
        "padded_lanes": stats["padded_lanes"],
        "probe_lanes_per_second": (
            probe_lanes / wall
            if wall > 0.0
            else None
        ),
        "search_probe_lanes": search_probe_lanes,
        "search_probe_batches": search_probe_batches,
        "search_probe_lanes_per_second": (
            search_probe_lanes / wall if wall > 0.0 else None
        ),
        "primal_screen_candidates": primal_screen_candidates,
        "primal_screen_batches": primal_screen_batches,
        "primal_heuristic_attempts": stats["primal_heuristic_attempts"],
        "primal_heuristic_successes": stats["primal_heuristic_successes"],
        "primal_guide_polishes": stats["primal_guide_polishes"],
        "primal_leaf_polishes": stats["primal_leaf_polishes"],
        "learned_nogoods": stats["learned_nogoods"],
        "literal_cuts": stats["literal_cuts"],
        "bound_prunes": stats["bound_prunes"],
        "certificate_prunes": stats["certificate_prunes"],
        "completion_closures": stats["relaxation_completion_closures"],
    }


def build_run_rows(records: Sequence[LoadedRecord]) -> list[dict[str, Any]]:
    return [_base_row(item) for item in records]


def build_anytime_trace_rows(
    records: Sequence[LoadedRecord],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    scalar_fields = (
        "sequence",
        "event",
        "incumbent_source",
        "elapsed_ms",
        "search_elapsed_ms",
        "frontier_wave",
        "nodes_processed",
        "frontier_size",
        "incumbent_updates",
        "wave_page_nodes",
        "active_nodes",
        "deferred_children",
        "admission_budget",
        "next_admission_budget",
        "numerical_parked_delta",
        "numerical_parked_total",
        "fp64_recovery_delta",
        "fp64_recovery_total",
        "unresolved_count",
        "closed_count",
    )
    number_fields = (
        "raw_objective_upper_bound",
        "raw_objective_lower_bound",
        "objective_upper_bound",
        "objective_lower_bound",
        "relative_gap",
    )
    for item in records:
        solver_config = item.record.get("solver_config")
        assert isinstance(solver_config, Mapping)
        trace = _validated_anytime_trace(
            item.record,
            solver_config,
            context=f"{item.cell_id} record",
        )
        if trace is None:
            continue
        shared = {
            "cell_id": item.cell_id,
            "suite_id": item.record.get("suite_id"),
            "job_id": item.record.get("job_id"),
            "variant": item.variant,
            "scene": item.record["scene"],
            "horizon": item.record["horizon"],
            "seed": item.record["seed"],
            "backend": item.record["requested_backend"],
            "timing_mode": item.record["timing_mode"],
            "repetition": item.record["repetition"],
            "status": item.record["status"],
            "validation_accepted": item.record["validation_accepted"],
            **{
                field: _execution_config_value(item, field)
                for field in EXECUTION_CONFIG_FIELDS
            },
            "trace_schema_version": trace["schema_version"],
            "trace_clock": trace["clock"],
            "trace_elapsed_origin": trace["elapsed_origin"],
            "trace_search_elapsed_origin": trace["search_elapsed_origin"],
            "trace_time_unit": trace["time_unit"],
            "trace_objective_semantics": trace["objective_semantics"],
            "trace_truncated": trace["truncated"],
            "trace_max_points": trace["max_points"],
            "trace_point_count": trace["point_count"],
            "objective_offset": trace["objective_offset"],
        }
        for point in trace["points"]:
            row = {
                **shared,
                **{field: point.get(field) for field in scalar_fields},
            }
            for field in number_fields:
                value, kind = _trace_number(
                    point.get(field),
                    field=f"trace.{field}",
                )
                row[f"{field}_value"] = value
                row[f"{field}_kind"] = kind
            rows.append(row)
    return rows


def _aggregate_group(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    wall = [_finite_float(item["wall_solver_seconds"], field="wall time") for item in items]
    gaps = [
        _finite_float(item["relative_gap"], field="relative_gap")
        for item in items
        if item.get("relative_gap") is not None
    ]
    nodes = [_finite_float(item["nodes_processed"], field="nodes") for item in items]
    lanes = [
        _finite_float(item["probe_lanes_per_second"], field="throughput")
        for item in items
        if item.get("probe_lanes_per_second") is not None
    ]
    search_lanes = [
        _finite_float(
            item["search_probe_lanes_per_second"],
            field="search throughput",
        )
        for item in items
        if item.get("search_probe_lanes_per_second") is not None
    ]
    upper_bounds = [
        _finite_float(item["objective_upper_bound"], field="objective upper bound")
        for item in items
        if item.get("objective_upper_bound") is not None
    ]
    lower_bounds = [
        _finite_float(item["objective_lower_bound"], field="objective lower bound")
        for item in items
        if item.get("objective_lower_bound") is not None
    ]
    robustness = [
        _finite_float(item["minimum_stl_robustness"], field="STL robustness")
        for item in items
        if item.get("minimum_stl_robustness") is not None
    ]
    clearance = [
        _finite_float(
            item["certified_obstacle_clearance_lower_bound"],
            field="certified obstacle clearance",
        )
        for item in items
        if item.get("certified_obstacle_clearance_lower_bound") is not None
    ]
    count = len(items)
    aggregate = {
        "runs": count,
        "solved_rate": sum(bool(item["solved"]) for item in items) / count,
        "incumbent_rate": sum(bool(item["validation_accepted"]) for item in items)
        / count,
        "numerical_unknown_rate": sum(
            bool(item["numerical_unknown"]) for item in items
        )
        / count,
        "wall_median_seconds": statistics.median(wall),
        "wall_p95_seconds": _quantile(wall, 0.95),
        "gap_median": statistics.median(gaps) if gaps else None,
        "gap_p95": _quantile(gaps, 0.95),
        "objective_upper_bound_median": (
            statistics.median(upper_bounds) if upper_bounds else None
        ),
        "objective_upper_bound_min": min(upper_bounds) if upper_bounds else None,
        "objective_upper_bound_max": max(upper_bounds) if upper_bounds else None,
        "objective_lower_bound_median": (
            statistics.median(lower_bounds) if lower_bounds else None
        ),
        "objective_lower_bound_min": min(lower_bounds) if lower_bounds else None,
        "objective_lower_bound_max": max(lower_bounds) if lower_bounds else None,
        "minimum_stl_robustness_min": min(robustness) if robustness else None,
        "certified_obstacle_clearance_lower_bound_min": (
            min(clearance) if clearance else None
        ),
        "nodes_processed_median": statistics.median(nodes),
        "probe_lanes_per_second_median": statistics.median(lanes) if lanes else None,
        "search_probe_lanes_per_second_median": (
            statistics.median(search_lanes) if search_lanes else None
        ),
    }
    for field in (
        "event_count",
        "event_group_count",
        "event_total_options",
        "obstacle_count",
        "obstacle_group_count",
        "obstacle_total_options",
        "logical_group_count",
        "logical_total_options",
        "timing_setup_seconds",
        "timing_search_host_seconds",
        "timing_probe_device_seconds",
        "timing_probe_metadata_transfer_seconds",
        "timing_polish_refinement_seconds",
        "timing_validation_host_seconds",
        "primal_screen_candidates",
        "primal_screen_batches",
        "primal_heuristic_attempts",
        "primal_heuristic_successes",
        "primal_guide_polishes",
        "primal_leaf_polishes",
        *SOLVER_AUDIT_STAT_FIELDS,
    ):
        values = [
            _finite_float(item[field], field=field)
            for item in items
            if item.get(field) is not None
        ]
        aggregate[f"{field}_median"] = (
            statistics.median(values) if values else None
        )
    return aggregate


def build_scaling_rows(run_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    fields = (
        "variant",
        "scene",
        "horizon",
        "backend",
        "timing_mode",
        *EXECUTION_CONFIG_FIELDS,
    )
    for row in run_rows:
        groups.setdefault(tuple(row[field] for field in fields), []).append(row)
    output = []
    for key, items in sorted(groups.items(), key=lambda pair: tuple(map(str, pair[0]))):
        output.append({**dict(zip(fields, key)), **_aggregate_group(items)})
    return output


def build_stability_rows(run_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    fields = (
        "variant",
        "scene",
        "horizon",
        "backend",
        "timing_mode",
        *EXECUTION_CONFIG_FIELDS,
    )
    for row in run_rows:
        groups.setdefault(tuple(row[field] for field in fields), []).append(row)
    output = []
    for key, items in sorted(groups.items(), key=lambda pair: tuple(map(str, pair[0]))):
        seeds = sorted({_int(item["seed"], field="seed") for item in items})
        by_seed: dict[int, list[Mapping[str, Any]]] = {seed: [] for seed in seeds}
        for item in items:
            by_seed[_int(item["seed"], field="seed")].append(item)

        def maximum_repeated_span(field: str) -> float | None:
            spans = []
            for seed_items in by_seed.values():
                values = [
                    _finite_float(item[field], field=field)
                    for item in seed_items
                    if item.get(field) is not None
                ]
                if len(values) >= 2:
                    spans.append(max(values) - min(values))
            return max(spans) if spans else None

        within_seed_wall_cv = []
        for seed_items in by_seed.values():
            values = [
                _finite_float(item["wall_solver_seconds"], field="wall time")
                for item in seed_items
            ]
            if len(values) >= 2:
                mean = statistics.fmean(values)
                within_seed_wall_cv.append(
                    statistics.pstdev(values) / mean if mean > 0.0 else 0.0
                )
        aggregate = _aggregate_group(items)
        aggregate["seed_count"] = len(seeds)
        aggregate["seeds"] = " ".join(map(str, seeds))
        repetitions = [len(seed_items) for seed_items in by_seed.values()]
        aggregate["minimum_repetitions_per_seed"] = min(repetitions)
        aggregate["maximum_repetitions_per_seed"] = max(repetitions)
        aggregate["status_consistent_within_seed"] = all(
            len({str(item["status"]) for item in seed_items}) == 1
            for seed_items in by_seed.values()
        )
        aggregate["validation_consistent_within_seed"] = all(
            len({bool(item["validation_accepted"]) for item in seed_items}) == 1
            for seed_items in by_seed.values()
        )
        aggregate["objective_upper_bound_max_within_seed_span"] = (
            maximum_repeated_span("objective_upper_bound")
        )
        aggregate["objective_lower_bound_max_within_seed_span"] = (
            maximum_repeated_span("objective_lower_bound")
        )
        aggregate["wall_time_max_within_seed_cv"] = (
            max(within_seed_wall_cv) if within_seed_wall_cv else None
        )
        output.append({**dict(zip(fields, key)), **aggregate})
    return output


def _index_unique(
    records: Sequence[LoadedRecord],
    *,
    selector,
) -> dict[tuple[Any, ...], LoadedRecord]:
    indexed: dict[tuple[Any, ...], LoadedRecord] = {}
    for item in records:
        if not selector(item):
            continue
        key = _record_key(item)
        if key in indexed:
            raise AnalysisError(f"duplicate paired record for key {key!r}")
        indexed[key] = item
    return indexed


def build_ablation_rows(records: Sequence[LoadedRecord]) -> list[dict[str, Any]]:
    baseline = _index_unique(records, selector=lambda item: item.variant == BASELINE_VARIANT)
    present_variants = {item.variant for item in records}
    if not baseline and present_variants - {BASELINE_VARIANT}:
        raise AnalysisError("ablation records require a paired lazy baseline")
    output: list[dict[str, Any]] = []
    for variant in ABLATION_VARIANTS:
        if variant not in present_variants:
            continue
        compared = _index_unique(records, selector=lambda item, v=variant: item.variant == v)
        if set(compared) != set(baseline):
            missing = len(set(baseline) - set(compared))
            extra = len(set(compared) - set(baseline))
            raise AnalysisError(
                f"ablation {variant} is not paired with lazy: missing={missing}, extra={extra}"
            )
        for key in sorted(baseline, key=lambda item: tuple(map(str, item))):
            lazy = _base_row(baseline[key])
            other = _base_row(compared[key])
            lazy_wall = _finite_float(lazy["wall_solver_seconds"], field="lazy wall")
            other_wall = _finite_float(other["wall_solver_seconds"], field="ablation wall")
            lazy_gap = lazy.get("relative_gap")
            other_gap = other.get("relative_gap")
            output.append(
                {
                    "ablation": variant,
                    **{
                        field: lazy[field]
                        for field in (
                            "scene",
                            "horizon",
                            "seed",
                            "backend",
                            "timing_mode",
                            "repetition",
                            *EXECUTION_CONFIG_FIELDS,
                        )
                    },
                    "lazy_status": lazy["status"],
                    "ablation_status": other["status"],
                    "lazy_solved": lazy["solved"],
                    "ablation_solved": other["solved"],
                    "lazy_wall_seconds": lazy_wall,
                    "ablation_wall_seconds": other_wall,
                    "speedup_vs_ablation": other_wall / lazy_wall,
                    "lazy_gap": lazy_gap,
                    "ablation_gap": other_gap,
                    "gap_reduction": (
                        _finite_float(other_gap, field="ablation gap")
                        - _finite_float(lazy_gap, field="lazy gap")
                        if lazy_gap is not None and other_gap is not None
                        else None
                    ),
                    "lazy_nodes": lazy["nodes_processed"],
                    "ablation_nodes": other["nodes_processed"],
                }
            )
    return output


def build_backend_rows(records: Sequence[LoadedRecord]) -> list[dict[str, Any]]:
    def backend_key(item: LoadedRecord) -> tuple[Any, ...]:
        key = list(_record_key(item))
        del key[3]
        return (item.variant, *key)

    indexed: dict[str, dict[tuple[Any, ...], LoadedRecord]] = {"cpu": {}, "cuda": {}}
    for item in records:
        backend = str(item.record["requested_backend"])
        if backend not in indexed:
            continue
        key = backend_key(item)
        if key in indexed[backend]:
            raise AnalysisError(f"duplicate backend record for key {key!r}")
        indexed[backend][key] = item
    if not indexed["cpu"] or not indexed["cuda"]:
        return []
    if set(indexed["cpu"]) != set(indexed["cuda"]):
        raise AnalysisError("CPU and CUDA records are not exactly paired")
    output = []
    for key in sorted(indexed["cpu"], key=lambda item: tuple(map(str, item))):
        cpu = _base_row(indexed["cpu"][key])
        cuda = _base_row(indexed["cuda"][key])
        cpu_wall = _finite_float(cpu["wall_solver_seconds"], field="CPU wall")
        cuda_wall = _finite_float(cuda["wall_solver_seconds"], field="CUDA wall")
        output.append(
            {
                "variant": cpu["variant"],
                **{
                    field: cpu[field]
                    for field in (
                        "scene",
                        "horizon",
                        "seed",
                        "timing_mode",
                        "repetition",
                        *EXECUTION_CONFIG_FIELDS,
                    )
                },
                "cpu_status": cpu["status"],
                "cuda_status": cuda["status"],
                "cpu_wall_seconds": cpu_wall,
                "cuda_wall_seconds": cuda_wall,
                "cpu_over_cuda_speedup": cpu_wall / cuda_wall,
                "cpu_gap": cpu["relative_gap"],
                "cuda_gap": cuda["relative_gap"],
            }
        )
    return output


def _csv_text(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return ""
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    import io

    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def _markdown_summary(
    run_rows: Sequence[Mapping[str, Any]],
    anytime_trace_rows: Sequence[Mapping[str, Any]],
    scaling_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    backend_rows: Sequence[Mapping[str, Any]],
) -> str:
    solved = sum(bool(row["solved"]) for row in run_rows)
    accepted = sum(bool(row["validation_accepted"]) for row in run_rows)
    unknown = sum(bool(row["numerical_unknown"]) for row in run_rows)
    lines = [
        "# Exact STL Publication Study",
        "",
        f"- Records: {len(run_rows)}",
        f"- Solved: {solved}/{len(run_rows)}",
        f"- Validated incumbents: {accepted}/{len(run_rows)}",
        f"- Numerical unknown: {unknown}/{len(run_rows)}",
        f"- Anytime trace points: {len(anytime_trace_rows)}",
        f"- Scaling cohorts: {len(scaling_rows)}",
        f"- Paired ablation records: {len(ablation_rows)}",
        f"- Paired CPU/CUDA records: {len(backend_rows)}",
        "",
        "`runs.csv` contains every repetition; `scaling.csv` and "
        "`stability.csv` aggregate seeds/repetitions; `ablations.csv` and "
        "`backends.csv` contain strict paired comparisons.",
        "`anytime_trace.csv` contains one row per recorded solver progress point; "
        "non-finite bounds use explicit `*_kind` columns and blank value cells.",
        "",
        "Warm and cold timing modes are never pooled. Empty `backends.csv` means "
        "that the study did not include a complete CPU/CUDA pairing.",
        "",
    ]
    return "\n".join(lines)


def analyze(study_dir: Path, output_dir: Path) -> Mapping[str, Any]:
    manifest, records = load_study(study_dir)
    run_rows = build_run_rows(records)
    anytime_trace_rows = build_anytime_trace_rows(records)
    scaling_rows = build_scaling_rows(run_rows)
    stability_rows = build_stability_rows(run_rows)
    ablation_rows = build_ablation_rows(records)
    backend_rows = build_backend_rows(records)
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to use nonempty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "study_schema_version": manifest["schema_version"],
        "study_id": manifest.get("study_id"),
        "record_count": len(run_rows),
        "anytime_trace_point_count": len(anytime_trace_rows),
        "anytime_trace_record_count": sum(
            item.record.get("anytime_trace") is not None for item in records
        ),
        "variants": sorted({record.variant for record in records}),
        "backends": sorted(
            {str(record.record["requested_backend"]) for record in records}
        ),
        "scaling_cohort_count": len(scaling_rows),
        "ablation_pair_count": len(ablation_rows),
        "backend_pair_count": len(backend_rows),
    }
    _atomic_write(output_dir / "runs.csv", _csv_text(run_rows))
    _atomic_write(
        output_dir / "anytime_trace.csv",
        _csv_text(anytime_trace_rows),
    )
    _atomic_write(output_dir / "scaling.csv", _csv_text(scaling_rows))
    _atomic_write(output_dir / "stability.csv", _csv_text(stability_rows))
    _atomic_write(output_dir / "ablations.csv", _csv_text(ablation_rows))
    _atomic_write(output_dir / "backends.csv", _csv_text(backend_rows))
    _atomic_write(
        output_dir / "summary.json",
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )
    _atomic_write(
        output_dir / "README.md",
        _markdown_summary(
            run_rows,
            anytime_trace_rows,
            scaling_rows,
            ablation_rows,
            backend_rows,
        ),
    )
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and aggregate an exact STL publication study"
    )
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = analyze(args.study_dir, args.output_dir)
    print(
        f"analyzed records={payload['record_count']} "
        f"ablation_pairs={payload['ablation_pair_count']} "
        f"backend_pairs={payload['backend_pair_count']} output={args.output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
