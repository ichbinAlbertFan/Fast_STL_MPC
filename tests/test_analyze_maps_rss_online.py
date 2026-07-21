from __future__ import annotations

import csv
from dataclasses import asdict
import json
import math
from pathlib import Path

import pytest

from experiments.analyze_maps_rss_online import (
    PAGED_FAMILY_METHOD,
    SERIAL_METHOD,
    AnalysisError,
    aggregate_pair_rows,
    analyze_rows,
    build_pair_rows,
    main,
    validate_expected_matrix,
)
from experiments.run_maps_rss_warm import (
    CANDIDATE_ORDER_POLICY,
    FIRST_CERTIFIED_PROTOCOL,
    FIRST_CERTIFIED_SCHEMA_VERSION,
    FIRST_CERTIFIED_STOP_RULE,
)
from primal_dual_ilqr.maps_rss import MapsConfig


def _row(
    method: str,
    seed: int,
    repeat_index: int,
    wall_ms: float,
    *,
    source_csv: str | None = None,
) -> dict[str, object]:
    family = method == PAGED_FAMILY_METHOD
    considered = 4 if family else 2
    effective_page = 4 if family else 1
    exact = 1 if family else 2
    first_index = 1
    objective = 10.0 + seed + repeat_index
    runtime = {
        "protocol": FIRST_CERTIFIED_PROTOCOL,
        "stop_rule": FIRST_CERTIFIED_STOP_RULE,
        "candidate_order": CANDIDATE_ORDER_POLICY,
        "configured_page_size": 4,
        "top_k_per_page": 4,
        "stop_after_valid": 1,
        "repeats": 3,
        "warmup_runs": 1,
        "timing_scope": "prebuilt-scene-to-first-certified-return",
    }
    row: dict[str, object] = {
        "benchmark_schema_version": FIRST_CERTIFIED_SCHEMA_VERSION,
        "scene": "warehouse_dag",
        "seed": seed,
        "method": method,
        "protocol": FIRST_CERTIFIED_PROTOCOL,
        "stop_rule": FIRST_CERTIFIED_STOP_RULE,
        "candidate_order": CANDIDATE_ORDER_POLICY,
        "repeat_index": repeat_index,
        "repeat_count": 3,
        "warmup_runs": 1,
        "timing_isolated": True,
        "timing_scope": "prebuilt-scene-to-first-certified-return",
        "wall_ms": wall_ms,
        "first_valid_ms": wall_ms - 0.25,
        "run_success": True,
        "candidate_count": 8,
        "validation_attempt_count": exact,
        "validated_count": 1,
        "configured_page_size": 4,
        "effective_page_size": effective_page,
        "pages_processed": 1 if family else considered,
        "candidates_considered": considered,
        "candidates_screened": considered if family else 0,
        "padded_lane_count": 0,
        "exact_solve_attempt_count": exact,
        "pool_exhausted": False,
        "stop_reason": "first-certificate",
        "first_certified_page": 0 if family else first_index,
        "first_certified_index": first_index,
        "first_certified_objective": objective,
        "incumbent_index": first_index,
        "objective": objective,
        "objective_offset": 300.0,
        "tracking_objective": objective + 300.0,
        "T": 48,
        "B": 8,
        "candidate_pool_hash": ("a" if seed == 7 else "b") * 64,
        "solver_config": json.dumps(
            asdict(MapsConfig(screen_iterations=16, polish_iterations=800)),
            sort_keys=True,
        ),
        "runtime_config": json.dumps(runtime, sort_keys=True),
        "source_revision": "1" * 40,
        "source_tree_dirty": False,
        "backend": "gpu",
        "device": "NVIDIA GeForce RTX 4060 Laptop GPU",
        "jax_version": "0.7.2",
        "numpy_version": "2.4.1",
        "scipy_version": "1.16.3",
        "osqp_version": "1.0.4",
        "python_version": "3.12.12",
    }
    if source_csv is not None:
        row["source_csv"] = source_csv
    return row


def _cohorts() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    timings = {
        7: {
            PAGED_FAMILY_METHOD: (6.0, 5.0, 4.0),
            SERIAL_METHOD: (11.0, 10.0, 9.0),
        },
        8: {
            PAGED_FAMILY_METHOD: (9.0, 8.0, 7.0),
            SERIAL_METHOD: (13.0, 12.0, 11.0),
        },
    }
    for seed, methods in timings.items():
        for method, values in methods.items():
            for repeat_index, wall in enumerate(values):
                rows.append(_row(method, seed, repeat_index, wall))
    return rows


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [field for field in rows[0] if field != "source_csv"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {field: value for field, value in row.items() if field in fields}
            for row in rows
        )


def test_online_analysis_pairs_at_seed_cohort_level():
    analyzed = analyze_rows(_cohorts())
    pairs = build_pair_rows(analyzed)
    aggregate = aggregate_pair_rows(pairs)

    assert len(analyzed) == 12
    assert len(pairs) == 2
    assert pairs[0]["ttfc_speedup"] == pytest.approx(10.0 / 5.0)
    assert pairs[1]["ttfc_speedup"] == pytest.approx(12.0 / 8.0)
    family = next(row for row in aggregate if row["method"] == PAGED_FAMILY_METHOD)
    assert family["seed_cohort_count"] == 2
    assert family["within_cohort_repeat_count"] == 3
    assert family["min_cohort_success_rate"] == 1.0
    assert family["median_candidates_considered"] == 4.0
    assert family["median_exact_solve_attempt_count"] == 1.0
    assert family["min_ttfc_speedup_vs_serial"] == pytest.approx(1.5)
    assert family["max_ttfc_speedup_vs_serial"] == pytest.approx(2.0)
    assert family["max_first_certificate_objective_difference"] == 0.0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("padded_lane_count", 1, "page/padding arithmetic"),
        ("stop_reason", "candidate-order-exhausted", "stop_reason"),
        ("source_tree_dirty", True, "dirty source tree"),
    ),
)
def test_online_analysis_rejects_invalid_contract(field, value, message):
    rows = _cohorts()
    rows[0][field] = value

    with pytest.raises(AnalysisError, match=message):
        analyze_rows(rows)


def test_online_analysis_rejects_runtime_config_key_drift():
    rows = _cohorts()
    runtime = json.loads(str(rows[0]["runtime_config"]))
    runtime["unregistered_option"] = 1
    rows[0]["runtime_config"] = json.dumps(runtime)

    with pytest.raises(AnalysisError, match="runtime_config keys"):
        analyze_rows(rows)


def test_online_analysis_enforces_predeclared_seed_matrix():
    rows = _cohorts()

    with pytest.raises(AnalysisError, match="too few distinct"):
        validate_expected_matrix(
            rows,
            expected_scenes=("warehouse_dag",),
            expected_seeds=(7, 8),
            minimum_seed_cohorts=3,
            expected_revision="1" * 40,
        )


def test_online_analysis_accepts_explicit_candidate_order_exhaustion():
    rows = _cohorts()
    for row in rows:
        family = row["method"] == PAGED_FAMILY_METHOD
        row.update(
            {
                "first_valid_ms": math.inf,
                "run_success": False,
                "validation_attempt_count": 8,
                "validated_count": 0,
                "pages_processed": 2 if family else 8,
                "candidates_considered": 8,
                "candidates_screened": 8 if family else 0,
                "exact_solve_attempt_count": 8,
                "pool_exhausted": True,
                "stop_reason": "candidate-order-exhausted",
                "first_certified_page": -1,
                "first_certified_index": -1,
                "first_certified_objective": math.inf,
                "incumbent_index": -1,
                "objective": math.inf,
                "tracking_objective": math.inf,
            }
        )

    analyzed = analyze_rows(rows)
    pairs = build_pair_rows(analyzed)
    aggregate = aggregate_pair_rows(pairs)

    assert len(analyzed) == len(rows)
    assert len(pairs) == 2
    assert all(row["min_cohort_success_rate"] == 0.0 for row in aggregate)
    assert all(math.isnan(float(row["median_tracking_objective"])) for row in aggregate)
    assert all(
        math.isnan(float(row["median_ttfc_speedup_vs_serial"]))
        for row in aggregate
    )


def test_online_analysis_cli_writes_paired_outputs(tmp_path):
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    rows = _cohorts()
    for seed in (7, 8):
        for method, tag in ((PAGED_FAMILY_METHOD, "family"), (SERIAL_METHOD, "serial")):
            _write(
                isolated / f"{tag}_seed{seed}.csv",
                [
                    row
                    for row in rows
                    if row["seed"] == seed and row["method"] == method
                ],
            )
    combined = tmp_path / "combined.csv"
    pairs = tmp_path / "pairs.csv"
    aggregate = tmp_path / "aggregate.csv"
    plot = tmp_path / "comparison.png"

    assert main(
        (
            str(isolated),
            "--combined-csv",
            str(combined),
            "--paired-csv",
            str(pairs),
            "--aggregate-csv",
            str(aggregate),
            "--plot",
            str(plot),
        )
    ) == 0
    assert len(list(csv.DictReader(combined.open(encoding="utf-8")))) == 12
    assert len(list(csv.DictReader(pairs.open(encoding="utf-8")))) == 2
    assert len(list(csv.DictReader(aggregate.open(encoding="utf-8")))) == 2
    assert plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert plot.stat().st_size > 8_000
