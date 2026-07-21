from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from experiments.analyze_maps_rss_warm import (
    AnalysisError,
    FAMILY_METHOD,
    SCHEMA_VERSION,
    SERIAL_METHOD,
    aggregate_rows,
    analyze_rows,
    load_isolated_rows,
    main,
)


def _row(
    method: str,
    repeat_index: int,
    wall_ms: float,
    first_valid_ms: float,
    *,
    source_csv: str | None = None,
    success: bool = True,
) -> dict[str, object]:
    objective = 10.0 + repeat_index if success else math.inf
    row: dict[str, object] = {
        "benchmark_schema_version": SCHEMA_VERSION,
        "scene": "warehouse_dag",
        "seed": 7,
        "method": method,
        "repeat_index": repeat_index,
        "repeat_count": 3,
        "warmup_runs": 1,
        "timing_isolated": True,
        "timing_scope": "prebuilt-scene-to-certified-device-result",
        "wall_ms": wall_ms,
        "first_valid_ms": first_valid_ms if success else math.inf,
        "run_success": success,
        "candidate_count": 64,
        "validation_attempt_count": 64 if method == SERIAL_METHOD else 4,
        "validated_count": 1 if success else 0,
        "incumbent_index": repeat_index if success else -1,
        "objective": objective,
        "objective_offset": 300.0,
        "tracking_objective": objective + 300.0,
        "T": 48,
        "B": 64,
        "candidate_pool_hash": "a" * 64,
        "solver_config": json.dumps(
            {"screen_iterations": 16, "polish_iterations": 800},
            sort_keys=True,
        ),
        "runtime_config": json.dumps(
            {
                "repeats": 3,
                "warmup_runs": 1,
                "top_k": 4,
                "max_families": 1,
                "min_valid": 2,
                "timing_scope": "prebuilt-scene-to-certified-device-result",
            },
            sort_keys=True,
        ),
        "source_revision": "1" * 40,
        "source_tree_dirty": False,
        "backend": "gpu",
        "device": "NVIDIA GeForce RTX 4060 Laptop GPU",
        "jax_version": "0.5.3",
        "numpy_version": "2.1.0",
        "scipy_version": "1.14.0",
        "osqp_version": "1.0.4",
        "python_version": "3.12.0",
    }
    if source_csv is not None:
        row["source_csv"] = source_csv
    return row


def _cohorts() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, (wall, first) in enumerate(((12.0, 9.0), (10.0, 7.0), (11.0, 8.0))):
        rows.append(_row(SERIAL_METHOD, index, wall, first))
    for index, (wall, first) in enumerate(((6.0, 4.0), (5.0, 3.0), (4.0, 2.0))):
        rows.append(_row(FAMILY_METHOD, index, wall, first))
    return rows


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    fields = [field for field in rows[0] if field != "source_csv"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: value for field, value in row.items() if field in fields}
            for row in rows
        )


def test_warm_analysis_aggregates_raw_repeats_and_serial_speedup():
    analyzed = analyze_rows(_cohorts())
    aggregate = aggregate_rows(analyzed)
    family = next(row for row in aggregate if row["method"] == FAMILY_METHOD)
    serial = next(row for row in aggregate if row["method"] == SERIAL_METHOD)

    assert family["repeat_count"] == 3
    assert family["success_rate"] == 1.0
    assert family["median_wall_ms"] == 5.0
    assert family["p95_wall_ms"] == 6.0
    assert family["median_first_valid_ms"] == 3.0
    assert family["p95_first_valid_ms"] == 4.0
    assert family["speedup_wall_vs_serial"] == pytest.approx(11.0 / 5.0)
    assert family["speedup_first_valid_vs_serial"] == pytest.approx(8.0 / 3.0)
    assert serial["speedup_wall_vs_serial"] == 1.0


@pytest.mark.parametrize(
    ("update", "message"),
    (
        ({"source_tree_dirty": True}, "dirty source tree"),
        ({"source_revision": "2" * 40}, "provenance/configuration mismatch"),
        ({"candidate_pool_hash": "b" * 64}, "candidate pool mismatch"),
        (
            {"solver_config": json.dumps({"different": True})},
            "provenance/configuration mismatch",
        ),
    ),
)
def test_warm_analysis_rejects_dirty_or_mismatched_cohorts(update, message):
    rows = _cohorts()
    for row in rows:
        if row["method"] == FAMILY_METHOD:
            row.update(update)

    with pytest.raises(AnalysisError, match=message):
        analyze_rows(rows)


def test_warm_analysis_rejects_duplicate_cohort_files_and_repeat_indices():
    rows = _cohorts()
    for row in rows:
        row["source_csv"] = f"{row['method']}.csv"
    duplicate = dict(rows[-1], source_csv="family-duplicate.csv")
    with pytest.raises(AnalysisError, match="duplicate warm timing cohort"):
        analyze_rows(rows + [duplicate])

    broken = _cohorts()
    broken[-1]["repeat_index"] = 1
    with pytest.raises(AnalysisError, match="incomplete or duplicate repeats"):
        analyze_rows(broken)


def test_warm_analysis_cli_writes_combined_aggregate_and_png(tmp_path):
    input_dir = tmp_path / "isolated"
    input_dir.mkdir()
    rows = _cohorts()
    _write(
        input_dir / "serial.csv",
        [row for row in rows if row["method"] == SERIAL_METHOD],
    )
    _write(
        input_dir / "family.csv",
        [row for row in rows if row["method"] == FAMILY_METHOD],
    )
    combined = tmp_path / "combined.csv"
    aggregate = tmp_path / "aggregate.csv"
    plot = tmp_path / "comparison.png"

    assert main(
        (
            str(input_dir),
            "--combined-csv",
            str(combined),
            "--aggregate-csv",
            str(aggregate),
            "--plot",
            str(plot),
        )
    ) == 0
    assert len(list(csv.DictReader(combined.open(encoding="utf-8")))) == 6
    assert len(list(csv.DictReader(aggregate.open(encoding="utf-8")))) == 2
    assert plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert plot.stat().st_size > 8_000


def test_warm_loader_rejects_multiple_cohorts_in_one_file(tmp_path):
    rows = _cohorts()
    _write(tmp_path / "mixed.csv", [rows[0], rows[-1]])

    with pytest.raises(AnalysisError, match="exactly one warm timing cohort"):
        load_isolated_rows(tmp_path)
