from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from primal_dual_ilqr.maps_rss import MapsConfig

from experiments.analyze_maps_rss_complex import (
    AnalysisError,
    aggregate_rows,
    analyze_rows,
    load_isolated_rows,
    main,
)


def _row(
    method: str,
    seed: int,
    *,
    objective: float,
    first_valid_ms: float,
    pipeline_ms: float,
    cold_ms: float,
    observed_wall_ms: float | None = None,
    robustness: float = 0.2,
    clearance: float = 0.1,
    objective_offset: float = 300.0,
) -> dict[str, object]:
    return {
        "scene": "warehouse_dag",
        "seed": seed,
        "method": method,
        "timing_isolated": True,
        "run_success": 1.0,
        "objective": objective,
        "objective_offset": objective_offset,
        "tracking_objective": objective + objective_offset,
        "candidate_pool_hash": "a" * 64,
        "benchmark_schema_version": "maps-rss-complex-v3",
        "source_revision": "0123456789abcdef",
        "source_tree_dirty": False,
        "validated_count": 1,
        "validation_audit_failures": 0,
        "solver_config": json.dumps(
            asdict(MapsConfig(screen_iterations=32, polish_iterations=800)),
            sort_keys=True,
        ),
        "osqp_config": json.dumps(
            {
                "eps_abs": 1e-7,
                "eps_rel": 1e-7,
                "max_iterations": 100_000,
                "polishing": True,
            },
            sort_keys=True,
        ),
        "top_k": 16,
        "max_families": 1,
        "min_valid_polish": 8,
        "scout_count_config": 0,
        "backend": "osqp-cpu" if method == "osqp-pool-reference" else "gpu",
        "device_kind": (
            "CPU via OSQP"
            if method == "osqp-pool-reference"
            else "Test GPU"
        ),
        "jax_backend": "gpu",
        "jax_device_kind": "Test GPU",
        "jax_version": "0.7.2",
        "numpy_version": "2.4.1",
        "scipy_version": "1.16.3",
        "osqp_version": "1.0.4",
        "python_version": "3.12.0",
        "stl_robustness": robustness,
        "certified_clearance_lb": clearance,
        "precompiled_first_valid_ms": first_valid_ms,
        "precompiled_pipeline_ms": pipeline_ms,
        "cold_start_estimate_ms": cold_ms,
        "observed_pipeline_wall_ms": (
            cold_ms if observed_wall_ms is None else observed_wall_ms
        ),
        "T": 48,
        "B": 64,
        "generated_schedules": 64,
        "m_cap": 24,
        "event_assignment_space": 357504,
        "pool_reference_complete": method == "osqp-pool-reference",
        "solve_attempt_count": 64,
        "pool_classified_count": 64,
    }


def _write_single(path: Path, row: dict[str, object]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def test_analysis_recomputes_reference_metrics_and_aggregate(tmp_path):
    rows: list[dict[str, object]] = []
    for seed, reference_objective, candidate_objective, reference_first in (
        (1, 100.0, 110.0, 10.0),
        (2, 200.0, 190.0, 20.0),
    ):
        reference = _row(
            "osqp-pool-reference",
            seed,
            objective=reference_objective,
            first_valid_ms=reference_first,
            pipeline_ms=2.0 * reference_first,
            cold_ms=4.0 * reference_first,
        )
        candidate = _row(
            "family+polish",
            seed,
            objective=candidate_objective,
            first_valid_ms=0.5 * reference_first,
            pipeline_ms=reference_first,
            cold_ms=2.0 * reference_first,
            robustness=0.3 if seed == 1 else 0.25,
            clearance=0.12 if seed == 1 else 0.08,
        )
        serial = dict(candidate, method="serial-active-gram")
        _write_single(tmp_path / f"reference_{seed}.csv", reference)
        _write_single(tmp_path / f"serial_{seed}.csv", serial)
        _write_single(tmp_path / f"candidate_{seed}.csv", candidate)
        rows.extend((reference, serial, candidate))

    loaded = load_isolated_rows(tmp_path)
    analyzed = analyze_rows(loaded)
    candidates = [row for row in analyzed if row["method"] == "family+polish"]
    assert [row["pool_objective_delta"] for row in candidates] == pytest.approx(
        [10.0, -10.0]
    )
    assert [
        row["signed_relative_pool_incumbent_gap"] for row in candidates
    ] == pytest.approx([0.025, -0.02])
    assert [
        row["absolute_relative_pool_incumbent_gap"] for row in candidates
    ] == pytest.approx([0.025, 0.02])
    assert [row["relative_pool_incumbent_gap"] for row in candidates] == pytest.approx(
        [0.025, 0.02]
    )
    assert [row["pool_reference_tracking_objective"] for row in candidates] == [
        400.0,
        500.0,
    ]
    assert [row["speedup_precompiled_first_valid"] for row in candidates] == [
        2.0,
        2.0,
    ]
    assert [row["speedup_precompiled_pipeline"] for row in candidates] == [2.0, 2.0]
    assert [row["speedup_cold_start"] for row in candidates] == [2.0, 2.0]
    assert [row["speedup_observed_pipeline_wall"] for row in candidates] == [
        2.0,
        2.0,
    ]
    assert all(
        row["speedup_precompiled_first_valid_vs_serial"] == 1.0
        for row in candidates
    )

    aggregate = aggregate_rows(analyzed)
    candidate_aggregate = next(
        row for row in aggregate if row["method"] == "family+polish"
    )
    assert candidate_aggregate["seeds"] == "1;2"
    assert candidate_aggregate["seed_count"] == 2
    assert candidate_aggregate["success_count"] == 2
    assert candidate_aggregate["success_rate"] == 1.0
    assert candidate_aggregate["success"] == 1.0
    assert candidate_aggregate["median_precompiled_first_valid_ms"] == 7.5
    assert candidate_aggregate["p95_precompiled_first_valid_ms"] == pytest.approx(9.75)
    assert candidate_aggregate["median_pool_objective_delta"] == 0.0
    assert candidate_aggregate["max_absolute_pool_objective_delta"] == 10.0
    assert candidate_aggregate[
        "median_signed_relative_pool_incumbent_gap"
    ] == pytest.approx(0.0025)
    assert candidate_aggregate[
        "median_absolute_relative_pool_incumbent_gap"
    ] == pytest.approx(0.0225)
    assert candidate_aggregate[
        "max_absolute_relative_pool_incumbent_gap"
    ] == pytest.approx(0.025)
    assert candidate_aggregate["median_relative_pool_incumbent_gap"] == pytest.approx(
        0.0225
    )
    assert candidate_aggregate["max_relative_pool_incumbent_gap"] == pytest.approx(
        0.025
    )
    assert candidate_aggregate["min_stl_robustness"] == 0.25
    assert candidate_aggregate["min_certified_clearance_lb"] == 0.08
    assert candidate_aggregate["median_speedup_cold_start"] == 2.0
    assert candidate_aggregate["median_observed_pipeline_wall_ms"] == 30.0
    assert candidate_aggregate["median_speedup_observed_pipeline_wall"] == 2.0
    assert (
        candidate_aggregate["median_speedup_precompiled_first_valid_vs_serial"]
        == 1.0
    )


def test_analysis_adds_serial_relative_speedups():
    reference = _row(
        "osqp-pool-reference",
        7,
        objective=100.0,
        first_valid_ms=12.0,
        pipeline_ms=30.0,
        cold_ms=50.0,
    )
    serial = _row(
        "serial-active-gram",
        7,
        objective=100.5,
        first_valid_ms=18.0,
        pipeline_ms=60.0,
        cold_ms=120.0,
    )
    candidate = _row(
        "family+polish",
        7,
        objective=101.0,
        first_valid_ms=6.0,
        pipeline_ms=20.0,
        cold_ms=40.0,
    )

    analyzed = analyze_rows((reference, serial, candidate))
    candidate_row = next(row for row in analyzed if row["method"] == "family+polish")
    assert candidate_row["speedup_precompiled_first_valid_vs_serial"] == 3.0
    assert candidate_row["speedup_precompiled_pipeline_vs_serial"] == 3.0
    assert candidate_row["speedup_cold_start_vs_serial"] == 3.0
    assert candidate_row["speedup_observed_pipeline_wall_vs_serial"] == 3.0
    serial_row = next(row for row in analyzed if row["method"] == "serial-active-gram")
    assert serial_row["speedup_precompiled_first_valid_vs_serial"] == 1.0
    assert serial_row["speedup_precompiled_pipeline_vs_serial"] == 1.0
    assert serial_row["speedup_cold_start_vs_serial"] == 1.0
    assert serial_row["speedup_observed_pipeline_wall_vs_serial"] == 1.0

    aggregate = aggregate_rows(analyzed)
    candidate_aggregate = next(
        row for row in aggregate if row["method"] == "family+polish"
    )
    assert (
        candidate_aggregate["median_speedup_precompiled_first_valid_vs_serial"]
        == 3.0
    )
    assert candidate_aggregate["median_speedup_precompiled_pipeline_vs_serial"] == 3.0
    assert candidate_aggregate["median_speedup_cold_start_vs_serial"] == 3.0
    assert (
        candidate_aggregate["median_speedup_observed_pipeline_wall_vs_serial"]
        == 3.0
    )


def test_analysis_requires_complete_method_matrix_and_one_cohort_protocol():
    reference = _row(
        "osqp-pool-reference",
        7,
        objective=100.0,
        first_valid_ms=12.0,
        pipeline_ms=30.0,
        cold_ms=50.0,
    )
    family = _row(
        "family+polish",
        7,
        objective=101.0,
        first_valid_ms=6.0,
        pipeline_ms=20.0,
        cold_ms=40.0,
    )
    with pytest.raises(AnalysisError, match="incomplete method matrix"):
        analyze_rows((reference, family))

    rows: list[dict[str, object]] = []
    for seed in (7, 8):
        seed_reference = dict(reference, seed=seed)
        seed_family = dict(family, seed=seed)
        seed_serial = dict(seed_family, method="serial-active-gram")
        if seed == 8:
            seed_reference["top_k"] = 8
            seed_family["top_k"] = 8
            seed_serial["top_k"] = 8
        rows.extend((seed_reference, seed_serial, seed_family))
    with pytest.raises(AnalysisError, match="benchmark cohort"):
        analyze_rows(rows)


def test_analysis_rejects_invalid_execution_or_certificate_metadata():
    reference = _row(
        "osqp-pool-reference",
        7,
        objective=100.0,
        first_valid_ms=12.0,
        pipeline_ms=30.0,
        cold_ms=50.0,
    )
    family = _row(
        "family+polish",
        7,
        objective=101.0,
        first_valid_ms=6.0,
        pipeline_ms=20.0,
        cold_ms=40.0,
    )

    with pytest.raises(AnalysisError, match="inconsistent JAX execution"):
        analyze_rows((reference, dict(family, backend="cpu")))
    with pytest.raises(AnalysisError, match="validation_audit_failures"):
        analyze_rows((reference, dict(family, validation_audit_failures=1)))
    with pytest.raises(AnalysisError, match="run_success and validated_count"):
        analyze_rows((reference, dict(family, validated_count=0)))


def test_analysis_rejects_nonisolated_duplicates_and_incomplete_reference():
    reference = _row(
        "osqp-pool-reference",
        7,
        objective=100.0,
        first_valid_ms=10.0,
        pipeline_ms=20.0,
        cold_ms=40.0,
    )
    candidate = _row(
        "family+polish",
        7,
        objective=101.0,
        first_valid_ms=5.0,
        pipeline_ms=10.0,
        cold_ms=20.0,
    )
    serial = dict(candidate, method="serial-active-gram")

    with pytest.raises(AnalysisError, match="duplicate isolated result"):
        analyze_rows((reference, candidate, dict(candidate)))

    nonisolated = dict(candidate, timing_isolated=False)
    with pytest.raises(AnalysisError, match="not an isolated timing run"):
        analyze_rows((reference, nonisolated))

    incomplete = dict(reference, pool_reference_complete=False)
    with pytest.raises(AnalysisError, match="did not completely classify"):
        analyze_rows((incomplete, serial, candidate))


def test_analysis_rejects_multiple_rows_and_pool_mismatch(tmp_path):
    reference = _row(
        "osqp-pool-reference",
        7,
        objective=100.0,
        first_valid_ms=10.0,
        pipeline_ms=20.0,
        cold_ms=40.0,
    )
    candidate = _row(
        "family+polish",
        7,
        objective=101.0,
        first_valid_ms=5.0,
        pipeline_ms=10.0,
        cold_ms=20.0,
    )
    serial = dict(candidate, method="serial-active-gram")
    _write_single(tmp_path / "reference.csv", reference)
    path = tmp_path / "candidate.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidate))
        writer.writeheader()
        writer.writerows((candidate, candidate))
    with pytest.raises(AnalysisError, match="exactly one data row"):
        load_isolated_rows(tmp_path)

    mismatches = (
        {"B": 32},
        {"candidate_pool_hash": "b" * 64},
        {
            "objective_offset": 301.0,
            "tracking_objective": float(candidate["objective"]) + 301.0,
        },
        {"benchmark_schema_version": "maps-rss-complex-v4"},
        {"source_revision": "fedcba9876543210"},
        {
            "solver_config": json.dumps(
                {
                    **json.loads(str(candidate["solver_config"])),
                    "polish_iterations": 400,
                }
            )
        },
        {"top_k": 8},
        {"scout_count_config": 2},
        {"jax_version": "0.8.0"},
        {
            "osqp_config": json.dumps(
                {
                    **json.loads(str(candidate["osqp_config"])),
                    "eps_abs": 1e-6,
                }
            )
        },
    )
    for updates in mismatches:
        mismatched = dict(candidate, **updates)
        with pytest.raises(
            AnalysisError,
            match=(
                "candidate pool mismatch|benchmark cohort|"
                "unsupported benchmark schema"
            ),
        ):
            analyze_rows((reference, serial, mismatched))


def test_analysis_rejects_inconsistent_objective_or_provenance_metadata():
    reference = _row(
        "osqp-pool-reference",
        7,
        objective=-290.0,
        first_valid_ms=10.0,
        pipeline_ms=20.0,
        cold_ms=40.0,
    )
    candidate = _row(
        "family+polish",
        7,
        objective=-289.0,
        first_valid_ms=5.0,
        pipeline_ms=10.0,
        cold_ms=20.0,
    )

    with pytest.raises(AnalysisError, match="inconsistent tracking_objective"):
        analyze_rows((reference, dict(candidate, tracking_objective=999.0)))
    with pytest.raises(AnalysisError, match="source_tree_dirty must be a boolean"):
        analyze_rows((reference, dict(candidate, source_tree_dirty="unknown")))
    with pytest.raises(AnalysisError, match="dirty source tree"):
        analyze_rows((reference, dict(candidate, source_tree_dirty=True)))
    with pytest.raises(AnalysisError, match="invalid candidate_pool_hash"):
        analyze_rows((reference, dict(candidate, candidate_pool_hash="short")))
    with pytest.raises(AnalysisError, match="invalid source_revision"):
        analyze_rows((reference, dict(candidate, source_revision="unknown")))

    missing_hash = dict(candidate)
    del missing_hash["candidate_pool_hash"]
    with pytest.raises(AnalysisError, match="missing required fields"):
        analyze_rows((reference, missing_hash))


def test_cli_writes_combined_aggregate_and_png(tmp_path):
    input_dir = tmp_path / "isolated"
    input_dir.mkdir()
    reference = _row(
        "osqp-pool-reference",
        7,
        objective=100.0,
        first_valid_ms=10.0,
        pipeline_ms=20.0,
        cold_ms=40.0,
    )
    candidate = _row(
        "family+polish",
        7,
        objective=101.0,
        first_valid_ms=5.0,
        pipeline_ms=10.0,
        cold_ms=20.0,
    )
    serial = dict(candidate, method="serial-active-gram")
    _write_single(input_dir / "reference.csv", reference)
    _write_single(input_dir / "serial.csv", serial)
    _write_single(input_dir / "candidate.csv", candidate)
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
    assert len(list(csv.DictReader(combined.open(encoding="utf-8")))) == 3
    assert len(list(csv.DictReader(aggregate.open(encoding="utf-8")))) == 3
    assert plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert plot.stat().st_size > 10_000
