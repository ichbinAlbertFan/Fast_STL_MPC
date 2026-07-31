from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from experiments import compare_exact_stl_heuristic as comparison


REVISION = "a" * 40


def _exact_record(repetition: int) -> dict:
    return {
        "schema_version": "exact-stl-benchmark-record-v1",
        "scene": "warehouse_dag",
        "horizon": 20,
        "seed": 3,
        "requested_backend": "cuda",
        "timing_mode": "warm",
        "repetition": repetition,
        "solver_config": {
            "page_size": 16,
            "max_nodes": 64,
            "probe_iterations": 80,
            "literal_events_per_round": 1,
            "relaxation_completion_attempts": 64,
            "relaxation_completion_polish_attempts": 8,
            "use_violation_branching": True,
        },
        "objective_semantics": comparison.OBJECTIVE_SEMANTICS,
        "objective_upper_bound": 10.0 + 0.2 * repetition,
        "objective_lower_bound": 9.99,
        "relative_gap": 0.001,
        "status": "OPTIMAL_TOLERANCE",
        "validation_accepted": True,
        "validation": {"valid": True},
        "timing": {
            "wall_solver_seconds": 2.0 + 2.0 * repetition,
            "scope": "same_process_solver_call_after_one_untimed_warmup",
        },
        "git": {
            "revision": REVISION,
            "tracked_dirty": False,
            "tracked_diff_sha256": "b" * 64,
        },
    }


def _exact_csv_row(record: dict) -> dict[str, object]:
    return {
        "cell_id": "cell-lazy",
        "variant": "lazy",
        "scene": record["scene"],
        "horizon": record["horizon"],
        "seed": record["seed"],
        "backend": record["requested_backend"],
        "timing_mode": record["timing_mode"],
        "repetition": record["repetition"],
        "page_size": 16,
        "max_nodes": 64,
        "probe_iterations": 80,
        "status": record["status"],
        "solved": True,
        "validation_accepted": record["validation_accepted"],
        "wall_solver_seconds": record["timing"]["wall_solver_seconds"],
        "objective_upper_bound": record["objective_upper_bound"],
        "objective_lower_bound": record["objective_lower_bound"],
        "relative_gap": record["relative_gap"],
    }


def _write_exact_artifacts(root: Path) -> tuple[Path, Path]:
    study = root / "study"
    suite = study / "cells" / "cell-lazy" / "suite"
    suite.mkdir(parents=True)
    records = [_exact_record(0), _exact_record(1)]
    (suite / "records.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    (suite / "manifest.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "records_jsonl": "records.jsonl",
                "source_provenance": {
                    "revision": REVISION,
                    "tracked_dirty": False,
                    "tracked_diff_sha256": "b" * 64,
                    "benchmark_source_sha256": "c" * 64,
                },
            }
        ),
        encoding="utf-8",
    )
    (study / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "exact-stl-publication-study-v1",
                "study_id": "study-test",
                "status": "completed",
                "cells": [
                    {
                        "cell_id": "cell-lazy",
                        "status": "completed",
                        "suite_path": str(suite.relative_to(study)),
                        "configuration": {
                            "variant": "lazy",
                            "scene": "warehouse_dag",
                            "T": 20,
                            "seed": 3,
                            "page_size": 16,
                            "max_nodes": 64,
                            "probe_iterations": 80,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    analysis = root / "analysis"
    analysis.mkdir()
    with (analysis / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        rows = [_exact_csv_row(record) for record in records]
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (analysis / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": "exact-stl-publication-analysis-v1",
                "study_schema_version": "exact-stl-publication-study-v1",
                "study_id": "study-test",
                "record_count": 2,
            }
        ),
        encoding="utf-8",
    )
    return analysis, study


def _heuristic_row(**changes: object) -> dict[str, object]:
    row: dict[str, object] = {
        "scene": "warehouse_dag",
        "seed": 3,
        "T": 20,
        "method": "family+polish",
        "timing_isolated": True,
        "run_success": True,
        "objective": 5.5,
        "objective_offset": 5.0,
        "tracking_objective": 10.5,
        "benchmark_schema_version": "maps-rss-complex-v3",
        "source_revision": REVISION,
        "source_tree_dirty": False,
        "candidate_pool_hash": "d" * 64,
        "validated_count": 2,
        "validation_audit_failures": 0,
        "stl_robustness": 0.2,
        "certified_clearance_lb": 0.1,
        "observed_pipeline_wall_ms": 500.0,
        "precompiled_pipeline_ms": 400.0,
        "precompiled_first_valid_ms": 250.0,
        "solver_config": json.dumps({"iterations": 80}),
        "osqp_config": json.dumps({"eps_abs": 1e-7}),
        "top_k": 16,
        "max_families": 1,
        "min_valid_polish": 4,
        "scout_count_config": 0,
        "B": 64,
        "generated_schedules": 64,
        "m_cap": 24,
        "backend": "gpu",
        "device_kind": "Test GPU",
        "jax_backend": "gpu",
        "jax_device_kind": "Test GPU",
        "jax_version": "0.7.2",
        "numpy_version": "2.4.1",
        "scipy_version": "1.16.3",
        "osqp_version": "1.0.4",
        "python_version": "3.12.0",
    }
    row.update(changes)
    return row


def _write_heuristic(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def test_compare_aggregates_exact_warm_repetitions_without_speedup(tmp_path: Path):
    analysis, study = _write_exact_artifacts(tmp_path)
    heuristic = tmp_path / "heuristic"
    _write_heuristic(heuristic / "family.csv", _heuristic_row())
    output = tmp_path / "comparison.csv"

    rows = comparison.compare(analysis, study, heuristic, output)

    assert len(rows) == 1
    row = rows[0]
    assert row["exact_tracking_objective_median"] == pytest.approx(10.1)
    assert row["exact_warm_wall_median_seconds"] == pytest.approx(3.0)
    assert row["heuristic_minus_exact_tracking_objective"] == pytest.approx(0.4)
    assert row["timing_comparability"] == comparison.TIMING_COMPARABILITY
    assert not any("speedup" in field for field in row)
    with output.open(newline="", encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == 1
    assert written[0]["objective_semantics"] == comparison.OBJECTIVE_SEMANTICS


def test_compare_rejects_cross_revision_and_missing_pair(tmp_path: Path):
    analysis, study = _write_exact_artifacts(tmp_path)
    heuristic = tmp_path / "heuristic"
    _write_heuristic(
        heuristic / "family.csv", _heuristic_row(source_revision="e" * 40)
    )
    with pytest.raises(comparison.ComparisonError, match="revisions differ"):
        comparison.compare(analysis, study, heuristic, tmp_path / "out.csv")

    (heuristic / "family.csv").unlink()
    _write_heuristic(heuristic / "family.csv", _heuristic_row(T=21))
    with pytest.raises(comparison.ComparisonError, match="not paired"):
        comparison.compare(analysis, study, heuristic, tmp_path / "out.csv")


def test_compare_rejects_duplicate_heuristic_result(tmp_path: Path):
    analysis, study = _write_exact_artifacts(tmp_path)
    heuristic = tmp_path / "heuristic"
    _write_heuristic(heuristic / "family-a.csv", _heuristic_row())
    _write_heuristic(heuristic / "family-b.csv", _heuristic_row())

    with pytest.raises(comparison.ComparisonError, match="duplicate heuristic"):
        comparison.compare(analysis, study, heuristic, tmp_path / "out.csv")


@pytest.mark.parametrize(
    ("changes", "message"),
    (
        ({"validated_count": 0}, "no validated"),
        ({"tracking_objective": 10.4}, "tracking-objective semantics"),
        ({"source_tree_dirty": True}, "dirty source"),
    ),
)
def test_compare_rejects_invalid_heuristic_evidence(
    tmp_path: Path, changes: dict[str, object], message: str
):
    analysis, study = _write_exact_artifacts(tmp_path)
    heuristic = tmp_path / "heuristic"
    _write_heuristic(heuristic / "family.csv", _heuristic_row(**changes))

    with pytest.raises(comparison.ComparisonError, match=message):
        comparison.compare(analysis, study, heuristic, tmp_path / "out.csv")


def test_compare_rejects_tampered_exact_analysis(tmp_path: Path):
    analysis, study = _write_exact_artifacts(tmp_path)
    rows = list(csv.DictReader((analysis / "runs.csv").open(newline="")))
    rows[0]["objective_upper_bound"] = "123.0"
    with (analysis / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    heuristic = tmp_path / "heuristic"
    _write_heuristic(heuristic / "family.csv", _heuristic_row())

    with pytest.raises(comparison.ComparisonError, match="source mismatch"):
        comparison.compare(analysis, study, heuristic, tmp_path / "out.csv")
