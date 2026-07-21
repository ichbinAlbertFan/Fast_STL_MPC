from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "maps-rss-matplotlib-cache")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.analyze_maps_rss_warm import (
    AnalysisError,
    REQUIRED_FIELDS as BASE_REQUIRED_FIELDS,
    _canonical_config,
    _parse_bool,
    _parse_float,
    _parse_int,
    _quantile,
    _speedup,
    _validate_hash,
    write_csv,
)
from experiments.run_maps_rss_warm import (
    CANDIDATE_ORDER_POLICY,
    FIRST_CERTIFIED_PROTOCOL,
    FIRST_CERTIFIED_SCHEMA_VERSION,
    FIRST_CERTIFIED_STOP_RULE,
)
from primal_dual_ilqr.maps_rss import MapsConfig


PAGED_FAMILY_METHOD = "paged-family+polish"
SERIAL_METHOD = "serial-active-gram"
METHODS = (PAGED_FAMILY_METHOD, SERIAL_METHOD)
TIMING_SCOPE = "prebuilt-scene-to-first-certified-return"
RUNTIME_CONFIG_KEYS = frozenset(
    {
        "protocol",
        "stop_rule",
        "candidate_order",
        "configured_page_size",
        "top_k_per_page",
        "stop_after_valid",
        "repeats",
        "warmup_runs",
        "timing_scope",
    }
)
SOLVER_CONFIG_KEYS = frozenset(MapsConfig.__dataclass_fields__)
ONLINE_FIELDS = (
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
REQUIRED_FIELDS = tuple(dict.fromkeys((*BASE_REQUIRED_FIELDS, *ONLINE_FIELDS)))


def _require_fields(row: Mapping[str, object], source: str) -> None:
    missing = [
        field for field in REQUIRED_FIELDS if not str(row.get(field, "")).strip()
    ]
    if missing:
        raise AnalysisError(
            f"{source} is missing required fields: {', '.join(missing)}"
        )


def _cohort_key(row: Mapping[str, object]) -> tuple[str, int, str]:
    return (
        str(row["scene"]).strip(),
        _parse_int(row["seed"], field="seed"),
        str(row["method"]).strip(),
    )


def _pool_signature(row: Mapping[str, object]) -> tuple[object, ...]:
    return (
        _parse_int(row["T"], field="T"),
        _parse_int(row["B"], field="B"),
        _parse_int(row["candidate_count"], field="candidate_count"),
        str(row["candidate_pool_hash"]).strip(),
        _parse_float(row["objective_offset"], field="objective_offset"),
    )


def _provenance_signature(row: Mapping[str, object]) -> tuple[str, ...]:
    return (
        str(row["benchmark_schema_version"]).strip(),
        str(row["protocol"]).strip(),
        str(row["source_revision"]).strip(),
        _canonical_config(row, "solver_config"),
        _canonical_config(row, "runtime_config"),
        str(row["timing_scope"]).strip(),
        str(row["backend"]).strip(),
        str(row["device"]).strip(),
        str(row["jax_version"]).strip(),
        str(row["numpy_version"]).strip(),
        str(row["scipy_version"]).strip(),
        str(row["osqp_version"]).strip(),
        str(row["python_version"]).strip(),
    )


def _validate_row(row: Mapping[str, object], source: str) -> None:
    _require_fields(row, source)
    if str(row["benchmark_schema_version"]).strip() != FIRST_CERTIFIED_SCHEMA_VERSION:
        raise AnalysisError(f"{source} is not a first-certified v3 row")
    if str(row["protocol"]).strip() != FIRST_CERTIFIED_PROTOCOL:
        raise AnalysisError(f"{source} has an unsupported online protocol")
    method = str(row["method"]).strip()
    if method not in METHODS:
        raise AnalysisError(f"{source} has unsupported method {method!r}")
    if str(row["stop_rule"]).strip() != FIRST_CERTIFIED_STOP_RULE:
        raise AnalysisError(f"{source} has an invalid stop_rule")
    if str(row["candidate_order"]).strip() != CANDIDATE_ORDER_POLICY:
        raise AnalysisError(f"{source} has an invalid candidate-order policy")
    if str(row["timing_scope"]).strip() != TIMING_SCOPE:
        raise AnalysisError(f"{source} has an invalid timing_scope")
    if not _parse_bool(row["timing_isolated"], field="timing_isolated"):
        raise AnalysisError(f"{source} is not an isolated timing cohort")
    if _parse_bool(row["source_tree_dirty"], field="source_tree_dirty"):
        raise AnalysisError(f"{source} was produced from a dirty source tree")
    revision = _validate_hash(
        row["source_revision"], field="source_revision", length=40
    )
    _validate_hash(row["candidate_pool_hash"], field="candidate_pool_hash", length=64)
    if revision == "0" * 40:
        raise AnalysisError(f"{source} has an invalid zero source_revision")

    repeat_index = _parse_int(row["repeat_index"], field="repeat_index")
    repeat_count = _parse_int(row["repeat_count"], field="repeat_count")
    warmups = _parse_int(row["warmup_runs"], field="warmup_runs")
    if repeat_count <= 0 or warmups <= 0 or not 0 <= repeat_index < repeat_count:
        raise AnalysisError(f"{source} has invalid repeat/warmup metadata")
    runtime = json.loads(_canonical_config(row, "runtime_config"))
    if set(runtime) != RUNTIME_CONFIG_KEYS:
        raise AnalysisError(f"{source} runtime_config keys do not match v3 protocol")
    expected_runtime = {
        "protocol": FIRST_CERTIFIED_PROTOCOL,
        "stop_rule": FIRST_CERTIFIED_STOP_RULE,
        "candidate_order": CANDIDATE_ORDER_POLICY,
        "stop_after_valid": 1,
        "repeats": repeat_count,
        "warmup_runs": warmups,
        "timing_scope": TIMING_SCOPE,
    }
    for key, expected in expected_runtime.items():
        if runtime[key] != expected:
            raise AnalysisError(f"{source} runtime_config {key} mismatch")
    solver = json.loads(_canonical_config(row, "solver_config"))
    if set(solver) != SOLVER_CONFIG_KEYS:
        raise AnalysisError(f"{source} solver_config keys do not match MapsConfig")

    candidate_count = _parse_int(row["candidate_count"], field="candidate_count")
    batch_size = _parse_int(row["B"], field="B")
    configured_page = _parse_int(
        row["configured_page_size"], field="configured_page_size"
    )
    effective_page = _parse_int(
        row["effective_page_size"], field="effective_page_size"
    )
    top_k = _parse_int(runtime["top_k_per_page"], field="top_k_per_page")
    if candidate_count <= 0 or candidate_count != batch_size:
        raise AnalysisError(f"{source} candidate_count does not match B")
    if configured_page != runtime["configured_page_size"]:
        raise AnalysisError(f"{source} configured page size mismatch")
    if not 0 < top_k == configured_page <= candidate_count:
        raise AnalysisError(f"{source} has invalid page/top-k configuration")

    pages = _parse_int(row["pages_processed"], field="pages_processed")
    considered = _parse_int(
        row["candidates_considered"], field="candidates_considered"
    )
    screened = _parse_int(row["candidates_screened"], field="candidates_screened")
    padded = _parse_int(row["padded_lane_count"], field="padded_lane_count")
    exact = _parse_int(
        row["exact_solve_attempt_count"], field="exact_solve_attempt_count"
    )
    attempts = _parse_int(
        row["validation_attempt_count"], field="validation_attempt_count"
    )
    validated = _parse_int(row["validated_count"], field="validated_count")
    if pages <= 0 or not 0 < considered <= candidate_count:
        raise AnalysisError(f"{source} has invalid online work counts")
    if padded < 0 or exact <= 0 or attempts != exact or not 0 <= validated <= exact:
        raise AnalysisError(f"{source} has invalid exact/validation counts")
    if pages * effective_page - padded != considered:
        raise AnalysisError(f"{source} has inconsistent page/padding arithmetic")
    if padded >= effective_page:
        raise AnalysisError(f"{source} has more than one partial page")

    if method == PAGED_FAMILY_METHOD:
        if effective_page != configured_page or screened != considered:
            raise AnalysisError(f"{source} has invalid paged-family counters")
        if exact > pages * top_k or exact > considered:
            raise AnalysisError(f"{source} exceeds paged exact-solve budget")
    else:
        if effective_page != 1 or screened != 0 or padded != 0:
            raise AnalysisError(f"{source} has invalid serial singleton counters")
        if pages != considered or exact != considered:
            raise AnalysisError(
                f"{source} serial work must follow the candidate prefix"
            )

    exhausted = _parse_bool(row["pool_exhausted"], field="pool_exhausted")
    if exhausted != (exact == candidate_count):
        raise AnalysisError(f"{source} pool_exhausted does not match work counters")
    if considered < candidate_count and padded:
        raise AnalysisError(f"{source} padded before reaching the final pool page")
    wall = _parse_float(row["wall_ms"], field="wall_ms")
    first = _parse_float(row["first_valid_ms"], field="first_valid_ms")
    success = _parse_bool(row["run_success"], field="run_success")
    incumbent = _parse_int(row["incumbent_index"], field="incumbent_index")
    first_page = _parse_int(
        row["first_certified_page"], field="first_certified_page"
    )
    first_index = _parse_int(
        row["first_certified_index"], field="first_certified_index"
    )
    objective = _parse_float(row["objective"], field="objective")
    first_objective = _parse_float(
        row["first_certified_objective"], field="first_certified_objective"
    )
    offset = _parse_float(row["objective_offset"], field="objective_offset")
    tracking = _parse_float(row["tracking_objective"], field="tracking_objective")
    if not np.isfinite(wall) or wall <= 0.0 or not np.isfinite(offset):
        raise AnalysisError(f"{source} requires finite positive timing/offset")
    if success:
        if str(row["stop_reason"]).strip() != "first-certificate":
            raise AnalysisError(f"{source} success has an invalid stop_reason")
        if validated != 1 or incumbent != first_index:
            raise AnalysisError(f"{source} success lacks exactly one certificate")
        page_start = (pages - 1) * effective_page
        if not page_start <= incumbent < considered or first_page != pages - 1:
            raise AnalysisError(f"{source} has invalid first certificate indices")
        if method == PAGED_FAMILY_METHOD and not page_start < exact <= considered:
            raise AnalysisError(f"{source} has impossible paged success work counts")
        if not np.isfinite(first) or not 0.0 < first <= wall:
            raise AnalysisError(f"{source} has invalid time to first certificate")
        if not np.isfinite(objective) or not np.isclose(
            first_objective, objective, rtol=1e-12, atol=1e-9
        ):
            raise AnalysisError(f"{source} has inconsistent first objective")
        if not np.isclose(tracking, objective + offset, rtol=1e-12, atol=1e-9):
            raise AnalysisError(f"{source} has inconsistent tracking_objective")
        if method == SERIAL_METHOD and first_index != considered - 1:
            raise AnalysisError(
                f"{source} serial certificate is not the stopped prefix"
            )
    else:
        if str(row["stop_reason"]).strip() != "candidate-order-exhausted":
            raise AnalysisError(f"{source} failure has an invalid stop_reason")
        if (
            not exhausted
            or exact != candidate_count
            or validated != 0
            or incumbent != -1
            or first_index != -1
        ):
            raise AnalysisError(
                f"{source} failed run did not exhaust its candidate order"
            )
        if first_page != -1 or not np.isposinf(first):
            raise AnalysisError(f"{source} failed run has invalid certificate metadata")
        if not all(
            np.isposinf(value) for value in (objective, first_objective, tracking)
        ):
            raise AnalysisError(f"{source} failed run must use infinite objectives")


def load_isolated_rows(
    input_dir: Path,
    *,
    pattern: str = "*.csv",
    recursive: bool = False,
    excluded_paths: Iterable[Path] = (),
) -> list[dict[str, object]]:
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
            records = [dict(row) for row in csv.DictReader(handle)]
        if not records:
            raise AnalysisError(f"{path} contains no measured repeats")
        keys = {_cohort_key(row) for row in records}
        if len(keys) != 1:
            raise AnalysisError(f"{path} must contain exactly one online timing cohort")
        relative = str(path.relative_to(input_dir))
        for row in records:
            _require_fields(row, str(path))
            row["source_csv"] = relative
            loaded.append(row)
    return loaded


def analyze_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    if not rows:
        raise AnalysisError("at least one online timing row is required")
    groups: dict[tuple[str, int, str], list[Mapping[str, object]]] = {}
    for offset, row in enumerate(rows):
        source = str(row.get("source_csv", f"input row {offset}"))
        _validate_row(row, source)
        groups.setdefault(_cohort_key(row), []).append(row)
    if len({_provenance_signature(row) for row in rows}) != 1:
        raise AnalysisError("provenance/configuration mismatch across online cohorts")

    summaries: dict[tuple[str, int, str], dict[str, float]] = {}
    for key, group in groups.items():
        sources = {str(row.get("source_csv", "<memory>")) for row in group}
        if len(sources) != 1:
            raise AnalysisError(f"duplicate online timing cohort for {key}")
        if len({_provenance_signature(row) for row in group}) != 1:
            raise AnalysisError(f"inconsistent metadata within online cohort {key}")
        repeat_counts = {
            _parse_int(row["repeat_count"], field="repeat_count") for row in group
        }
        repeat_indices = sorted(
            _parse_int(row["repeat_index"], field="repeat_index") for row in group
        )
        if (
            len(repeat_counts) != 1
            or len(group) != next(iter(repeat_counts))
            or repeat_indices != list(range(len(group)))
        ):
            raise AnalysisError(
                f"incomplete or duplicate repeats in online cohort {key}"
            )
        summaries[key] = _summarize_cohort(group)

    scene_seeds = {(scene, seed) for scene, seed, _ in groups}
    seeds_by_scene = {
        scene: {
            seed for candidate_scene, seed in scene_seeds if candidate_scene == scene
        }
        for scene, _ in scene_seeds
    }
    if len({tuple(sorted(seeds)) for seeds in seeds_by_scene.values()}) != 1:
        raise AnalysisError("online scenes do not share the same seed cohort matrix")
    for scene_seed in sorted(scene_seeds):
        expected = {(scene_seed[0], scene_seed[1], method) for method in METHODS}
        actual = {key for key in groups if key[:2] == scene_seed}
        if actual != expected:
            raise AnalysisError(f"missing paired online cohort for {scene_seed}")
        pools = {
            _pool_signature(row)
            for key in actual
            for row in groups[key]
        }
        if len(pools) != 1:
            raise AnalysisError(f"candidate pool mismatch for {scene_seed}")

    analyzed: list[dict[str, object]] = []
    for key in sorted(groups):
        summary = summaries[key]
        serial = summaries[(key[0], key[1], SERIAL_METHOD)]
        speedup = (
            _speedup(serial["median_wall_ms"], summary["median_wall_ms"])
            if serial["success_rate"] == summary["success_rate"] == 1.0
            else np.nan
        )
        for row in sorted(
            groups[key],
            key=lambda item: _parse_int(
                item["repeat_index"], field="repeat_index"
            ),
        ):
            output = dict(row)
            output.update(
                {
                    f"cohort_{field}": value for field, value in summary.items()
                }
            )
            output["cohort_ttfc_speedup_vs_serial"] = speedup
            analyzed.append(output)
    return analyzed


def validate_expected_matrix(
    rows: Sequence[Mapping[str, object]],
    *,
    expected_scenes: Sequence[str] | None,
    expected_seeds: Sequence[int] | None,
    minimum_seed_cohorts: int,
    expected_revision: str | None = None,
) -> None:
    if minimum_seed_cohorts <= 0:
        raise AnalysisError("minimum_seed_cohorts must be positive")
    observed_scenes = {str(row["scene"]).strip() for row in rows}
    observed_seeds = {_parse_int(row["seed"], field="seed") for row in rows}
    if expected_scenes is not None and observed_scenes != set(expected_scenes):
        raise AnalysisError("observed scenes do not match the predeclared matrix")
    if expected_seeds is not None and observed_seeds != set(expected_seeds):
        raise AnalysisError("observed seeds do not match the predeclared matrix")
    if len(observed_seeds) < minimum_seed_cohorts:
        raise AnalysisError("too few distinct seeded task cohorts")
    if expected_revision is not None:
        revisions = {str(row["source_revision"]).strip() for row in rows}
        if revisions != {expected_revision}:
            raise AnalysisError("row source revision does not match the suite revision")


def _summarize_cohort(group: Sequence[Mapping[str, object]]) -> dict[str, float]:
    successful = [
        row for row in group if _parse_bool(row["run_success"], field="run_success")
    ]
    tracking = np.asarray(
        [
            _parse_float(row["tracking_objective"], field="tracking_objective")
            for row in successful
        ]
    )
    values = lambda field: np.asarray(
        [_parse_float(row[field], field=field) for row in group], dtype=np.float64
    )
    return {
        "median_wall_ms": _quantile(values("wall_ms"), 0.5),
        "p95_wall_ms": _quantile(values("wall_ms"), 0.95),
        "median_first_valid_ms": _quantile(values("first_valid_ms"), 0.5),
        "p95_first_valid_ms": _quantile(values("first_valid_ms"), 0.95),
        "success_rate": len(successful) / len(group),
        "median_candidates_considered": _quantile(values("candidates_considered"), 0.5),
        "median_pages_processed": _quantile(values("pages_processed"), 0.5),
        "median_exact_solve_attempt_count": _quantile(
            values("exact_solve_attempt_count"), 0.5
        ),
        "median_padded_lane_count": _quantile(values("padded_lane_count"), 0.5),
        "median_tracking_objective": _quantile(tracking, 0.5),
    }


def build_pair_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, int, str], list[Mapping[str, object]]] = {}
    for row in rows:
        groups.setdefault(_cohort_key(row), []).append(row)
    pairs: list[dict[str, object]] = []
    for scene, seed in sorted({key[:2] for key in groups}):
        family = _summarize_cohort(groups[(scene, seed, PAGED_FAMILY_METHOD)])
        serial = _summarize_cohort(groups[(scene, seed, SERIAL_METHOD)])
        repeat_count = len(groups[(scene, seed, PAGED_FAMILY_METHOD)])
        row: dict[str, object] = {
            "scene": scene,
            "seed": seed,
            "within_cohort_repeat_count": repeat_count,
            "ttfc_speedup": (
                _speedup(serial["median_wall_ms"], family["median_wall_ms"])
                if serial["success_rate"] == family["success_rate"] == 1.0
                else np.nan
            ),
            "first_certificate_objective_difference": (
                abs(
                    family["median_tracking_objective"]
                    - serial["median_tracking_objective"]
                )
                / max(1.0, abs(serial["median_tracking_objective"]))
                if serial["success_rate"] == family["success_rate"] == 1.0
                else np.nan
            ),
        }
        for prefix, summary in (("family", family), ("serial", serial)):
            row.update({f"{prefix}_{field}": value for field, value in summary.items()})
        pairs.append(row)
    return pairs


def aggregate_pair_rows(
    pairs: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for row in pairs:
        grouped.setdefault(str(row["scene"]), []).append(row)
    aggregate: list[dict[str, object]] = []
    for scene, group in sorted(grouped.items()):
        speedups = np.asarray([float(row["ttfc_speedup"]) for row in group])
        objective_differences = np.asarray(
            [float(row["first_certificate_objective_difference"]) for row in group]
        )
        complete_speedups = bool(np.all(np.isfinite(speedups)))
        complete_objectives = bool(np.all(np.isfinite(objective_differences)))
        repeats = {int(row["within_cohort_repeat_count"]) for row in group}
        if len(repeats) != 1:
            raise AnalysisError(f"inconsistent within-cohort repeats for {scene}")
        for method, prefix in (
            (PAGED_FAMILY_METHOD, "family"),
            (SERIAL_METHOD, "serial"),
        ):
            field_values = lambda field: np.asarray(
                [float(row[f"{prefix}_{field}"]) for row in group],
                dtype=np.float64,
            )
            method_speedups = (
                speedups
                if method == PAGED_FAMILY_METHOD
                else np.ones_like(speedups)
            )
            if not complete_speedups:
                method_speedups = np.full_like(speedups, np.nan)
            method_objective_differences = (
                objective_differences
                if method == PAGED_FAMILY_METHOD
                else np.zeros_like(objective_differences)
            )
            if not complete_objectives:
                method_objective_differences = np.full_like(
                    objective_differences, np.nan
                )
            aggregate.append(
                {
                    "scene": scene,
                    "method": method,
                    "seeds": ";".join(str(int(row["seed"])) for row in group),
                    "seed_cohort_count": len(group),
                    "within_cohort_repeat_count": next(iter(repeats)),
                    "min_cohort_success_rate": float(
                        np.min(field_values("success_rate"))
                    ),
                    "median_cohort_median_wall_ms": _quantile(
                        field_values("median_wall_ms"), 0.5
                    ),
                    "max_cohort_p95_wall_ms": float(
                        np.max(field_values("p95_wall_ms"))
                    ),
                    "median_candidates_considered": _quantile(
                        field_values("median_candidates_considered"), 0.5
                    ),
                    "median_pages_processed": _quantile(
                        field_values("median_pages_processed"), 0.5
                    ),
                    "median_exact_solve_attempt_count": _quantile(
                        field_values("median_exact_solve_attempt_count"), 0.5
                    ),
                    "median_padded_lane_count": _quantile(
                        field_values("median_padded_lane_count"), 0.5
                    ),
                    "median_tracking_objective": _quantile(
                        field_values("median_tracking_objective"), 0.5
                    ),
                    "median_ttfc_speedup_vs_serial": _quantile(method_speedups, 0.5),
                    "min_ttfc_speedup_vs_serial": float(np.min(method_speedups)),
                    "max_ttfc_speedup_vs_serial": float(np.max(method_speedups)),
                    "median_first_certificate_objective_difference": _quantile(
                        method_objective_differences, 0.5
                    ),
                    "max_first_certificate_objective_difference": float(
                        np.max(method_objective_differences)
                    ),
                }
            )
    return aggregate


def plot_comparison(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    if not rows:
        raise AnalysisError("cannot plot an empty online aggregate")
    ordered = sorted(rows, key=lambda row: (str(row["scene"]), str(row["method"])))
    colors = {
        PAGED_FAMILY_METHOD: "#2878b5",
        SERIAL_METHOD: "#d05a47",
    }
    panels = (
        ("median_cohort_median_wall_ms", "Cohort median TTFC", "Milliseconds"),
        (
            "max_cohort_p95_wall_ms",
            "Max observed warm-repeat tail",
            "Milliseconds",
        ),
        ("median_ttfc_speedup_vs_serial", "Matched TTFC speedup", "Serial / method"),
        ("min_cohort_success_rate", "Worst cohort certification", "Rate"),
        (
            "max_first_certificate_objective_difference",
            "Worst first-certificate objective difference",
            "Absolute relative difference",
        ),
        ("median_candidates_considered", "Candidates considered", "Count"),
        ("median_exact_solve_attempt_count", "Exact solves", "Count"),
        ("median_pages_processed", "Pages processed", "Count"),
    )
    y = np.arange(len(ordered))
    labels = [f"{row['scene']}\n{row['method']}" for row in ordered]
    figure, axes = plt.subplots(
        2,
        4,
        figsize=(21.0, max(9.0, 0.58 * len(ordered) + 4.0)),
        sharey=True,
    )
    for axis, (field, title, xlabel) in zip(axes.flat, panels):
        values = np.asarray([float(row[field]) for row in ordered])
        finite = values[np.isfinite(values) & (values >= 0.0)]
        extent = max(1.0, float(np.max(finite)) if finite.size else 1.0)
        if field == "median_ttfc_speedup_vs_serial":
            axis.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)
        for index, (row, value) in enumerate(zip(ordered, values)):
            if np.isfinite(value):
                axis.barh(index, value, height=0.66, color=colors[str(row["method"])])
                suffix = "x" if "speedup" in field else ""
                axis.text(
                    value + 0.025 * extent,
                    index,
                    f"{value:.2f}{suffix}",
                    va="center",
                    fontsize=8,
                )
        axis.set_xlim(0.0, 1.3 * extent)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel(xlabel, fontsize=9)
        axis.grid(axis="x", color="#dddddd", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_yticks(y, labels=labels, fontsize=8)
    axes[0, 0].invert_yaxis()
    figure.suptitle(
        "First-certified MAPS-RSS protocol\n"
        "Distinct seeded tasks are paired; within-process repeats share caches",
        fontsize=13,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze paired first-certified MAPS-RSS timing cohorts"
    )
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--pattern", default="*.csv")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--combined-csv", type=Path)
    parser.add_argument("--paired-csv", type=Path)
    parser.add_argument("--aggregate-csv", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--expected-scenes", nargs="+")
    parser.add_argument("--expected-seeds", nargs="+", type=int)
    parser.add_argument("--minimum-seed-cohorts", type=int, default=1)
    parser.add_argument("--expected-revision")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    combined_path = args.combined_csv or args.input_dir / "combined.csv"
    paired_path = args.paired_csv or args.input_dir / "pairs.csv"
    aggregate_path = args.aggregate_csv or args.input_dir / "aggregate.csv"
    plot_path = args.plot or args.input_dir / "comparison.png"
    try:
        loaded = load_isolated_rows(
            args.input_dir,
            pattern=args.pattern,
            recursive=args.recursive,
            excluded_paths=(combined_path, paired_path, aggregate_path),
        )
        validate_expected_matrix(
            loaded,
            expected_scenes=args.expected_scenes,
            expected_seeds=args.expected_seeds,
            minimum_seed_cohorts=args.minimum_seed_cohorts,
            expected_revision=args.expected_revision,
        )
        analyzed = analyze_rows(loaded)
        pairs = build_pair_rows(analyzed)
        aggregate = aggregate_pair_rows(pairs)
        write_csv(combined_path, analyzed)
        write_csv(paired_path, pairs)
        write_csv(aggregate_path, aggregate)
        plot_comparison(aggregate, plot_path)
    except AnalysisError as error:
        raise SystemExit(f"error: {error}") from error
    print(
        f"Analyzed {len(analyzed)} repeats in {len(pairs)} paired seed cohorts.\n"
        f"Combined CSV: {combined_path}\n"
        f"Paired CSV: {paired_path}\n"
        f"Aggregate CSV: {aggregate_path}\n"
        f"Comparison plot: {plot_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
