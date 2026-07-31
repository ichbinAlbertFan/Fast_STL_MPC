from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from experiments import analyze_exact_stl_study as analysis


def _trace_number(value=None, kind="finite") -> dict:
    return {"value": value, "kind": kind}


def _trace_point(
    sequence: int,
    event: str,
    *,
    raw_upper: dict,
    raw_lower: dict,
    full_upper: dict,
    full_lower: dict,
    relative_gap: dict,
) -> dict:
    return {
        "sequence": sequence,
        "event": event,
        "incumbent_source": "leaf" if event == "incumbent_update" else None,
        "elapsed_ms": float(sequence),
        "search_elapsed_ms": None if sequence == 0 else float(sequence - 1),
        "frontier_wave": max(0, sequence - 1),
        "nodes_processed": max(0, sequence - 1),
        "frontier_size": 1,
        "incumbent_updates": int(event == "incumbent_update"),
        "raw_objective_upper_bound": raw_upper,
        "raw_objective_lower_bound": raw_lower,
        "objective_upper_bound": full_upper,
        "objective_lower_bound": full_lower,
        "relative_gap": relative_gap,
        "wave_page_nodes": int(event == "wave_end"),
        "active_nodes": int(event == "wave_end"),
        "deferred_children": 0,
        "admission_budget": 4,
        "next_admission_budget": 4,
        "numerical_parked_delta": 0,
        "numerical_parked_total": 0,
        "fp64_recovery_delta": 0,
        "fp64_recovery_total": 0,
        "unresolved_count": 0,
        "closed_count": int(event == "solve_end"),
    }


def _anytime_trace() -> dict:
    positive = _trace_number(None, "positive_infinity")
    negative = _trace_number(None, "negative_infinity")
    points = (
        _trace_point(
            0,
            "solve_start",
            raw_upper=positive,
            raw_lower=negative,
            full_upper=positive,
            full_lower=negative,
            relative_gap=positive,
        ),
        _trace_point(
            1,
            "wave_end",
            raw_upper=_trace_number(2.0),
            raw_lower=negative,
            full_upper=_trace_number(7.0),
            full_lower=negative,
            relative_gap=positive,
        ),
        _trace_point(
            2,
            "solve_end",
            raw_upper=_trace_number(4.61),
            raw_lower=_trace_number(4.60),
            full_upper=_trace_number(9.61),
            full_lower=_trace_number(9.60),
            relative_gap=_trace_number(1e-3),
        ),
    )
    return {
        "schema_version": analysis.ANYTIME_TRACE_SCHEMA_VERSION,
        "clock": "time.perf_counter",
        "elapsed_origin": "solve_event_stl_miqp_entry",
        "search_elapsed_origin": "post_setup_search_start",
        "time_unit": "milliseconds",
        "objective_semantics": (
            "full_quadratic_tracking_objective_including_offset"
        ),
        "objective_offset": 5.0,
        "truncated": False,
        "max_points": 64,
        "point_count": len(points),
        "points": list(points),
    }


def _record(*, backend: str, variant: str, repetition: int = 0) -> dict:
    config = {
        "page_size": 16,
        "frontier_wave_size": 12,
        "device_batch_size": 32,
        "child_admission_budget": 5,
        "adaptive_child_admission": True,
        "prepared_node_rows": True,
        "deterministic_bound_ordering": False,
        "bound_order_quantum": 1e-4,
        "record_anytime_trace": True,
        "anytime_trace_max_points": 64,
        "accept_validated_max_iter_primals": False,
        "route_primal_rescue_lanes": 6,
        "route_primal_rescue_iterations": 5000,
        "route_primal_rescue_rho": 100.0,
        "mixed_precision_probes": True,
        "mixed_precision_polish": False,
        "max_nodes": 64,
        "probe_iterations": 80,
        "mixed_precision_polish_iterations": 240,
        "literal_events_per_round": 0 if variant == "no-strong-branch" else 1,
        "relaxation_completion_attempts": 0 if variant == "eager" else 64,
        "relaxation_completion_polish_attempts": 0 if variant == "eager" else 8,
        "use_violation_branching": variant != "no-violation",
        "primal_heuristic_attempts": 4,
        "primal_heuristic_candidates": 0 if variant == "no-route-screen" else 64,
    }
    return {
        "schema_version": analysis.RECORD_SCHEMA_VERSION,
        "scene": "warehouse_dag",
        "horizon": 20,
        "seed": 3,
        "requested_backend": backend,
        "timing_mode": "warm",
        "repetition": repetition,
        "solver_config": config,
        "objective_semantics": "full_quadratic_tracking_objective_including_offset",
        "objective_offset": 5.0,
        "objective_upper_bound": 9.61,
        "objective_lower_bound": 9.60,
        "relative_gap": 1e-3,
        "anytime_trace": _anytime_trace(),
        "status": "OPTIMAL_TOLERANCE",
        "validation_accepted": True,
        "validation": {
            "valid": True,
            "minimum_stl_robustness": 0.012,
            "certified_obstacle_clearance_lower_bound": 0.034,
        },
        "task_complexity": {
            "event_count": 4,
            "event_group_count": 4,
            "event_total_options": 20,
            "obstacle_count": 3,
            "obstacle_group_count": 63,
            "obstacle_total_options": 252,
            "logical_group_count": 67,
            "logical_total_options": 272,
        },
        "timing": {
            "wall_solver_seconds": 2.0 if backend == "cpu" else 1.0,
            "breakdown_seconds": {
                "setup": 0.1,
                "search_host": 0.2,
                "probe_device": 0.5,
                "probe_metadata_transfer": 0.01,
                "polish_refinement": 0.15,
                "validation_host": 0.04,
            },
        },
        "stats": {
            "nodes_created": 20,
            "nodes_processed": 16,
            "anytime_trace_points": 3,
            "anytime_trace_truncated": False,
            "frontier_waves": 3,
            "max_frontier_size": 12,
            "max_wave_nodes": 8,
            "branch_bundles_created": 2,
            "deferred_child_admissions": 5,
            "max_deferred_children": 7,
            "admission_budget_increases": 2,
            "admission_budget_decreases": 1,
            "min_child_admission_budget": 2,
            "max_child_admission_budget": 5,
            "numerical_nodes_parked": 1,
            "numerical_nodes_with_valid_bounds": 4,
            "prepared_batches": 9,
            "prepared_lanes": 27,
            "probe_metadata_transfers": 6,
            "fp32_candidate_batches": 2,
            "fp32_candidate_lanes": 24,
            "fp64_bound_verifications": 7,
            "fp64_certificate_verifications": 3,
            "fp64_probe_recoveries": 1,
            "exact_polish_batches": 2,
            "exact_polish_lanes": 11,
            "fp32_polish_batches": 1,
            "fp32_polish_lanes": 7,
            "fp32_polish_accepted_lanes": 4,
            "fp32_polish_factor_failures": 1,
            "fp32_polish_numerical_rejections": 1,
            "fp32_polish_primal_rejections": 1,
            "fp32_polish_bound_rejections": 1,
            "fp64_polish_recovery_batches": 1,
            "fp64_polish_recoveries": 4,
            "route_primal_rescue_batches": 2,
            "route_primal_rescue_lanes": 6,
            "route_primal_rescue_validated_max_iter": 1,
            "route_primal_rescue_successes": 2,
            "relaxation_completion_validated_max_iter": 1,
            "probe_batches": 4,
            "probe_lanes": 32,
            "padded_lanes": 0,
            "primal_screen_candidates": (
                0 if variant == "no-route-screen" else 8
            ),
            "primal_screen_batches": 0 if variant == "no-route-screen" else 1,
            "primal_heuristic_attempts": 1,
            "primal_heuristic_successes": 1,
            "primal_guide_polishes": 1,
            "primal_leaf_polishes": 0,
            "learned_nogoods": 2,
            "literal_cuts": 3,
            "bound_prunes": 4,
            "certificate_prunes": 1,
            "relaxation_completion_closures": 1,
        },
    }


def _write_study(root: Path, *, missing_variant: str | None = None) -> Path:
    cells = []
    variants = ("lazy", *analysis.ABLATION_VARIANTS)
    for variant in variants:
        if variant == missing_variant:
            continue
        for backend in ("cpu", "cuda"):
            cell_id = f"cell-{variant}-{backend}"
            suite = root / "cells" / cell_id / "suite"
            suite.mkdir(parents=True)
            record = _record(backend=backend, variant=variant)
            (suite / "records.jsonl").write_text(
                json.dumps(record) + "\n", encoding="utf-8"
            )
            (suite / "manifest.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "records_jsonl": "records.jsonl",
                        "source_provenance": {
                            "revision": "a" * 40,
                            "tracked_dirty": False,
                            "tracked_diff_sha256": "b" * 64,
                            "benchmark_source_sha256": "c" * 64,
                        },
                    }
                ),
                encoding="utf-8",
            )
            cells.append(
                {
                    "cell_id": cell_id,
                    "status": "completed",
                    "suite_path": str(suite.relative_to(root)),
                    "configuration": {
                        "variant": variant,
                        "scene": "warehouse_dag",
                        "T": 20,
                        "seed": 3,
                        "page_size": 16,
                        "frontier_wave_size": 12,
                        "device_batch_size": 32,
                        "child_admission_budget": 5,
                        "adaptive_child_admission": True,
                        "prepared_node_rows": True,
                        "deterministic_bound_ordering": False,
                        "bound_order_quantum": 1e-4,
                        "record_anytime_trace": True,
                        "anytime_trace_max_points": 64,
                        "accept_validated_max_iter_primals": False,
                        "route_primal_rescue_lanes": 6,
                        "route_primal_rescue_iterations": 5000,
                        "route_primal_rescue_rho": 100.0,
                        "mixed_precision_probes": True,
                        "mixed_precision_polish": False,
                        "max_nodes": 64,
                        "probe_iterations": 80,
                        "mixed_precision_polish_iterations": 240,
                    },
                }
            )
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": analysis.STUDY_SCHEMA_VERSION,
                "study_id": "study-test",
                "status": "completed",
                "cells": cells,
            }
        ),
        encoding="utf-8",
    )
    return root


def test_analyze_writes_strict_paired_tables(tmp_path: Path):
    study = _write_study(tmp_path / "study")
    output = tmp_path / "analysis"

    payload = analysis.analyze(study, output)

    assert payload["record_count"] == 10
    assert payload["anytime_trace_record_count"] == 10
    assert payload["anytime_trace_point_count"] == 30
    assert payload["ablation_pair_count"] == 8
    assert payload["backend_pair_count"] == 5
    with (output / "backends.csv").open(newline="", encoding="utf-8") as handle:
        backend_rows = list(csv.DictReader(handle))
    assert {float(row["cpu_over_cuda_speedup"]) for row in backend_rows} == {2.0}
    with (output / "runs.csv").open(newline="", encoding="utf-8") as handle:
        run_rows = list(csv.DictReader(handle))
    with (output / "anytime_trace.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        trace_rows = list(csv.DictReader(handle))
    assert len(trace_rows) == 30
    assert {row["trace_schema_version"] for row in trace_rows} == {
        analysis.ANYTIME_TRACE_SCHEMA_VERSION
    }
    solve_starts = [row for row in trace_rows if row["event"] == "solve_start"]
    assert {row["raw_objective_upper_bound_kind"] for row in solve_starts} == {
        "positive_infinity"
    }
    assert {row["raw_objective_upper_bound_value"] for row in solve_starts} == {
        ""
    }
    solve_ends = [row for row in trace_rows if row["event"] == "solve_end"]
    assert {float(row["raw_objective_upper_bound_value"]) for row in solve_ends} == {
        4.61
    }
    assert {float(row["objective_upper_bound_value"]) for row in solve_ends} == {
        9.61
    }
    assert {
        row["variant"]: int(row["primal_screen_candidates"])
        for row in run_rows
        if row["backend"] == "cpu"
    }["no-route-screen"] == 0
    assert {
        row["variant"]: int(row["primal_screen_candidates"])
        for row in run_rows
        if row["backend"] == "cpu"
    }["lazy"] == 8
    assert {int(row["frontier_waves"]) for row in run_rows} == {3}
    assert {int(row["deferred_child_admissions"]) for row in run_rows} == {5}
    assert {int(row["probe_metadata_transfers"]) for row in run_rows} == {6}
    assert {int(row["prepared_batches"]) for row in run_rows} == {9}
    assert {int(row["prepared_lanes"]) for row in run_rows} == {27}
    assert {int(row["admission_budget_increases"]) for row in run_rows} == {2}
    assert {int(row["admission_budget_decreases"]) for row in run_rows} == {1}
    assert {int(row["min_child_admission_budget"]) for row in run_rows} == {2}
    assert {int(row["max_child_admission_budget"]) for row in run_rows} == {5}
    assert {int(row["frontier_wave_size"]) for row in run_rows} == {12}
    assert {int(row["device_batch_size"]) for row in run_rows} == {32}
    assert {int(row["child_admission_budget"]) for row in run_rows} == {5}
    assert {
        field: {int(row[field]) for row in run_rows}
        for field in (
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
    } == {
        "fp32_candidate_batches": {2},
        "fp32_candidate_lanes": {24},
        "fp64_bound_verifications": {7},
        "fp64_certificate_verifications": {3},
        "fp64_probe_recoveries": {1},
        "exact_polish_batches": {2},
        "exact_polish_lanes": {11},
        "fp32_polish_batches": {1},
        "fp32_polish_lanes": {7},
        "fp32_polish_accepted_lanes": {4},
        "fp32_polish_factor_failures": {1},
        "fp32_polish_numerical_rejections": {1},
        "fp32_polish_primal_rejections": {1},
        "fp32_polish_bound_rejections": {1},
        "fp64_polish_recovery_batches": {1},
        "fp64_polish_recoveries": {4},
        "route_primal_rescue_batches": {2},
        "route_primal_rescue_lanes": {6},
        "route_primal_rescue_validated_max_iter": {1},
        "route_primal_rescue_successes": {2},
        "relaxation_completion_validated_max_iter": {1},
    }
    with (output / "ablations.csv").open(newline="", encoding="utf-8") as handle:
        ablation_rows = list(csv.DictReader(handle))
    assert {row["ablation"] for row in ablation_rows} == set(
        analysis.ABLATION_VARIANTS
    )
    assert json.loads((output / "summary.json").read_text(encoding="utf-8"))[
        "schema_version"
    ] == analysis.ANALYSIS_SCHEMA_VERSION
    with (output / "scaling.csv").open(newline="", encoding="utf-8") as handle:
        scaling_rows = list(csv.DictReader(handle))
    assert {float(row["logical_group_count_median"]) for row in scaling_rows} == {
        67.0
    }
    assert {
        float(row["timing_probe_device_seconds_median"])
        for row in scaling_rows
    } == {0.5}
    assert {float(row["max_frontier_size_median"]) for row in scaling_rows} == {
        12.0
    }
    assert {
        float(row["numerical_nodes_with_valid_bounds_median"])
        for row in scaling_rows
    } == {4.0}
    assert {float(row["probe_metadata_transfers_median"]) for row in scaling_rows} == {
        6.0
    }
    assert {
        field: {float(row[f"{field}_median"]) for row in scaling_rows}
        for field in (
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
        )
    } == {
        "fp32_candidate_batches": {2.0},
        "fp32_candidate_lanes": {24.0},
        "fp64_bound_verifications": {7.0},
        "fp64_certificate_verifications": {3.0},
        "fp64_probe_recoveries": {1.0},
        "exact_polish_batches": {2.0},
        "exact_polish_lanes": {11.0},
        "fp32_polish_batches": {1.0},
        "fp32_polish_lanes": {7.0},
        "fp32_polish_accepted_lanes": {4.0},
        "fp32_polish_factor_failures": {1.0},
        "fp32_polish_numerical_rejections": {1.0},
        "fp32_polish_primal_rejections": {1.0},
        "fp32_polish_bound_rejections": {1.0},
        "fp64_polish_recovery_batches": {1.0},
        "fp64_polish_recoveries": {4.0},
    }
    with (output / "stability.csv").open(newline="", encoding="utf-8") as handle:
        stability_rows = list(csv.DictReader(handle))
    assert {float(row["minimum_stl_robustness_min"]) for row in stability_rows} == {
        0.012
    }
    assert {
        float(row["certified_obstacle_clearance_lower_bound_min"])
        for row in stability_rows
    } == {0.034}
    assert {row["status_consistent_within_seed"] for row in stability_rows} == {
        "True"
    }


def test_stability_separates_repeat_drift_from_seed_variation():
    rows = []
    for seed, upper_base in ((3, 9.61), (4, 10.2)):
        for repetition, drift in enumerate((0.0, 2e-7)):
            record = _record(backend="cpu", variant="lazy", repetition=repetition)
            record["seed"] = seed
            record["objective_upper_bound"] = upper_base + drift
            record["objective_lower_bound"] = upper_base - 0.01 + drift
            record["timing"]["wall_solver_seconds"] = 2.0 + 0.1 * repetition
            rows.append(
                analysis._base_row(
                    analysis.LoadedRecord(
                        cell_id=f"cell-{seed}-{repetition}",
                        variant="lazy",
                        cell_configuration={
                            "page_size": 16,
                            "max_nodes": 64,
                            "probe_iterations": 80,
                        },
                        record=record,
                    )
                )
            )

    [stability] = analysis.build_stability_rows(rows)

    assert stability["seed_count"] == 2
    assert stability["minimum_repetitions_per_seed"] == 2
    assert stability["maximum_repetitions_per_seed"] == 2
    assert stability["status_consistent_within_seed"] is True
    assert stability["validation_consistent_within_seed"] is True
    assert stability["objective_upper_bound_max_within_seed_span"] == pytest.approx(
        2e-7
    )
    assert stability["objective_lower_bound_max_within_seed_span"] == pytest.approx(
        2e-7
    )
    assert stability["wall_time_max_within_seed_cv"] == pytest.approx(
        0.05 / 2.05
    )


def test_scaling_does_not_pool_distinct_execution_configurations():
    first_record = _record(backend="cpu", variant="lazy")
    second_record = _record(backend="cpu", variant="lazy")
    first_config = {
        field: first_record["solver_config"].get(field)
        for field in analysis.EXECUTION_CONFIG_FIELDS
    }
    second_config = dict(first_config, device_batch_size=64)
    second_record["solver_config"]["device_batch_size"] = 64
    rows = [
        analysis._base_row(
            analysis.LoadedRecord("first", "lazy", first_config, first_record)
        ),
        analysis._base_row(
            analysis.LoadedRecord("second", "lazy", second_config, second_record)
        ),
    ]

    scaling = analysis.build_scaling_rows(rows)

    assert len(scaling) == 2
    assert {row["device_batch_size"] for row in scaling} == {32, 64}


def test_analysis_allows_scaling_study_without_every_ablation(tmp_path: Path):
    study = _write_study(tmp_path / "study", missing_variant="no-violation")

    payload = analysis.analyze(study, tmp_path / "output")

    assert payload["ablation_pair_count"] == 6


def test_base_row_defaults_missing_solver_audit_stats_for_old_records():
    record = _record(backend="cpu", variant="lazy")
    for field in analysis.SOLVER_AUDIT_STAT_FIELDS:
        del record["stats"][field]

    row = analysis._base_row(
        analysis.LoadedRecord(
            cell_id="old-record",
            variant="lazy",
            cell_configuration={
                "page_size": 16,
                "max_nodes": 64,
                "probe_iterations": 80,
            },
            record=record,
        )
    )

    assert {row[field] for field in analysis.SOLVER_AUDIT_STAT_FIELDS} == {0}


def test_base_row_rejects_invalid_solver_audit_stat_type():
    record = _record(backend="cpu", variant="lazy")
    record["stats"]["frontier_waves"] = "3"

    with pytest.raises(analysis.AnalysisError, match=r"stats\.frontier_waves"):
        analysis._base_row(
            analysis.LoadedRecord(
                cell_id="bad-record",
                variant="lazy",
                cell_configuration={
                    "page_size": 16,
                    "max_nodes": 64,
                    "probe_iterations": 80,
                },
                record=record,
            )
        )


def test_analysis_rejects_partially_paired_ablation(tmp_path: Path):
    study = _write_study(tmp_path / "study")
    manifest_path = study / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["cells"] = [
        cell
        for cell in manifest["cells"]
        if cell["cell_id"] != "cell-eager-cuda"
    ]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(analysis.AnalysisError, match="eager"):
        analysis.analyze(study, tmp_path / "output")


def test_analysis_rejects_misconfigured_variant(tmp_path: Path):
    study = _write_study(tmp_path / "study")
    record_path = next(study.glob("cells/cell-eager-cpu/suite/records.jsonl"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["solver_config"]["relaxation_completion_attempts"] = 1
    record_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(analysis.AnalysisError, match="still enables lazy"):
        analysis.load_study(study)


def test_analysis_rejects_mismatched_polish_cap(tmp_path: Path):
    study = _write_study(tmp_path / "study")
    record_path = next(study.glob("cells/cell-lazy-cpu/suite/records.jsonl"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["solver_config"]["mixed_precision_polish_iterations"] = 241
    record_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(
        analysis.AnalysisError,
        match="mixed_precision_polish_iterations",
    ):
        analysis.load_study(study)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("frontier_wave_size", 13),
        ("device_batch_size", 64),
        ("child_admission_budget", 6),
        ("adaptive_child_admission", False),
        ("prepared_node_rows", False),
        ("deterministic_bound_ordering", True),
        ("bound_order_quantum", 2e-4),
        ("record_anytime_trace", False),
        ("anytime_trace_max_points", 63),
        ("accept_validated_max_iter_primals", True),
        ("route_primal_rescue_lanes", 5),
        ("route_primal_rescue_iterations", 4000),
        ("route_primal_rescue_rho", 80.0),
        ("mixed_precision_probes", False),
    ),
)
def test_analysis_rejects_mismatched_execution_config(
    tmp_path: Path,
    field: str,
    value,
):
    study = _write_study(tmp_path / "study")
    record_path = next(study.glob("cells/cell-lazy-cpu/suite/records.jsonl"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["solver_config"][field] = value
    record_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(analysis.AnalysisError, match=field):
        analysis.load_study(study)


def test_analysis_rejects_lossy_or_inconsistent_anytime_trace(tmp_path: Path):
    study = _write_study(tmp_path / "study")
    record_path = next(study.glob("cells/cell-lazy-cpu/suite/records.jsonl"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    point = record["anytime_trace"]["points"][0]
    point["raw_objective_upper_bound"] = {
        "value": 123.0,
        "kind": "positive_infinity",
    }
    record_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(analysis.AnalysisError, match="must be null"):
        analysis.load_study(study)


def test_analysis_rejects_anytime_trace_stats_summary_mismatch(tmp_path: Path):
    study = _write_study(tmp_path / "study")
    record_path = next(study.glob("cells/cell-lazy-cpu/suite/records.jsonl"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["stats"]["anytime_trace_points"] = 2
    record_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(analysis.AnalysisError, match="trace/stats summary"):
        analysis.load_study(study)


def test_analysis_rejects_final_anytime_objective_mismatch(tmp_path: Path):
    study = _write_study(tmp_path / "study")
    record_path = next(study.glob("cells/cell-lazy-cpu/suite/records.jsonl"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    final_point = record["anytime_trace"]["points"][-1]
    final_point["raw_objective_upper_bound"]["value"] = 4.62
    final_point["objective_upper_bound"]["value"] = 9.62
    record_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(analysis.AnalysisError, match="final record"):
        analysis.load_study(study)


def test_final_nonfinite_anytime_value_matches_by_kind():
    analysis._require_matching_trace_number(
        _trace_number(None, "positive_infinity"),
        None,
        field="objective_upper_bound",
        nonfinite_kind="positive_infinity",
    )
    with pytest.raises(analysis.AnalysisError, match="kind"):
        analysis._require_matching_trace_number(
            _trace_number(None, "negative_infinity"),
            None,
            field="objective_upper_bound",
            nonfinite_kind="positive_infinity",
        )


def test_analysis_refuses_nonempty_output_directory(tmp_path: Path):
    study = _write_study(tmp_path / "study")
    output = tmp_path / "output"
    output.mkdir()
    (output / "keep.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        analysis.analyze(study, output)
