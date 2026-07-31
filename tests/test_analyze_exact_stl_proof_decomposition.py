"""Work Order #1 / B2.3 — test the exact-STL proof-trace gap decomposition script."""

from __future__ import annotations

import csv
import io
import json
import tempfile
from pathlib import Path

import pytest

from experiments.analyze_exact_stl_proof_decomposition import (
    CSV_COLUMNS,
    _relative_gap,
    default_output_path,
    main,
    scene_summary,
    wave_rows,
    write_csv,
)


def _synthetic_wave(
    wave: int,
    lower_bound_source: str,
    full_lower_bound: float,
    **overrides,
) -> dict:
    raw_lower = full_lower_bound - 5.0
    base = {
        "frontier_wave": wave,
        "partition_strategy": "categorical",
        "nodes_processed": 1 if wave == 0 else 4,
        "frontier_size": 1 if wave == 0 else 2,
        "lower_bound": raw_lower,
        "lower_bound_source": lower_bound_source,
        "source_node_id": 0,
        "source_depth": 0,
        "source_remaining_options": 17,
        "source_bundle_children": 2,
        "node_qp_converged": 1,
        "node_max_iter": 0,
        "node_other_status": 0,
        "node_valid_bounds": 1,
        "branch_points": 0 if wave == 0 else 3,
        "zero_partition_lift_branches": 0 if wave == 0 else 1,
        "strong_bound_probes_delta": 0,
        "strong_bound_prunes_delta": 0,
        "bound_prunes_delta": 0,
        "deferred_children": 1 if wave == 0 else 2,
        "full_lower_bound": full_lower_bound,
    }
    base.update(overrides)
    return base


def _synthetic_branch(
    child_bound_prunes: int = 0,
    depth: int = 0,
    unresolved_event_groups: int = 2,
    remaining_options: int = 10,
    **overrides,
) -> dict:
    base = {
        "sequence": 0,
        "frontier_wave": 1,
        "node_id": 1,
        "depth": depth,
        "unresolved_event_groups": unresolved_event_groups,
        "unresolved_obstacle_groups": 0,
        "remaining_options": remaining_options,
        "inherited_lower_bound": 2.0,
        "qp_status": "QP_CONVERGED",
        "qp_lower_bound": 2.5,
        "partition_lower_bound": 2.6,
        "branch_source": "categorical",
        "partition_strategy": "categorical",
        "primal_dive": False,
        "branch_group": 0,
        "branch_group_kind": "event",
        "branch_option_count": 4,
        "strong_bound_options": 4,
        "strong_qp_converged": 4,
        "strong_max_iter": 0,
        "child_bound_min": 2.6,
        "child_bound_median": 2.7,
        "child_bound_max": 3.0,
        "child_bound_prunes": child_bound_prunes,
        "full_inherited_lower_bound": 7.0,
        "full_qp_lower_bound": 7.5,
        "full_partition_lower_bound": 7.6,
        "full_child_bound_min": 7.6,
        "full_child_bound_median": 7.7,
        "full_child_bound_max": 8.0,
    }
    base.update(overrides)
    return base


def synthetic_record() -> dict:
    return {
        "schema_version": "exact-stl-benchmark-record-v1",
        "scene": "synthetic",
        "horizon": 10,
        "seed": 0,
        "status": "NODE_LIMIT",
        "validation_accepted": True,
        "solver_config_sha256": "abc123",
        "raw_objective_upper_bound": 4.0,
        "raw_objective_lower_bound": 3.0,
        "objective_offset": 5.0,
        "objective_upper_bound": 9.0,
        "objective_lower_bound": 8.0,
        "relative_gap": 1.0 / 9.0,
        "absolute_gap": 1.0,
        "proof_trace": {
            "schema_version": "exact-stl-proof-trace-v1",
            "objective_offset": 5.0,
            "truncated": False,
            "max_points": 8192,
            "branch_point_count": 3,
            "wave_point_count": 2,
            "branches": [
                _synthetic_branch(
                    child_bound_prunes=0,
                    depth=0,
                    unresolved_event_groups=2,
                    remaining_options=10,
                ),
                _synthetic_branch(
                    child_bound_prunes=2,
                    depth=1,
                    unresolved_event_groups=1,
                    remaining_options=6,
                ),
                _synthetic_branch(
                    child_bound_prunes=0,
                    depth=2,
                    unresolved_event_groups=0,
                    remaining_options=3,
                ),
            ],
            "waves": [
                _synthetic_wave(
                    0,
                    "root_relaxation",
                    7.0,
                    zero_partition_lift_branches=0,
                    bound_prunes_delta=0,
                ),
                _synthetic_wave(
                    1,
                    "categorical_partition",
                    8.0,
                    zero_partition_lift_branches=1,
                    bound_prunes_delta=5,
                    strong_bound_probes_delta=3,
                    strong_bound_prunes_delta=2,
                ),
            ],
        },
    }


class TestWaveRows:
    def test_row_count(self):
        record = synthetic_record()
        rows = wave_rows(record)
        assert len(rows) == 2

    def test_first_row_exact(self):
        record = synthetic_record()
        rows = wave_rows(record)
        assert rows[0]["scene"] == "synthetic"
        assert rows[0]["horizon"] == 10
        assert rows[0]["seed"] == 0
        assert rows[0]["frontier_wave"] == 0
        assert rows[0]["lower_bound_source"] == "root_relaxation"
        assert rows[0]["full_lower_bound"] == 7.0
        assert rows[0]["deferred_children"] == 1
        assert rows[0]["bound_prunes_delta"] == 0
        assert rows[0]["strong_bound_probes_delta"] == 0
        assert rows[0]["strong_bound_prunes_delta"] == 0
        assert rows[0]["zero_partition_lift_branches"] == 0
        assert rows[0]["nodes_processed"] == 1
        assert rows[0]["frontier_size"] == 1

    def test_second_row_exact(self):
        record = synthetic_record()
        rows = wave_rows(record)
        assert rows[1]["frontier_wave"] == 1
        assert rows[1]["lower_bound_source"] == "categorical_partition"
        assert rows[1]["full_lower_bound"] == 8.0
        assert rows[1]["deferred_children"] == 2
        assert rows[1]["bound_prunes_delta"] == 5
        assert rows[1]["strong_bound_probes_delta"] == 3
        assert rows[1]["strong_bound_prunes_delta"] == 2
        assert rows[1]["zero_partition_lift_branches"] == 1
        assert rows[1]["nodes_processed"] == 4
        assert rows[1]["frontier_size"] == 2


class TestWaveRowsCsv:
    def _csv_rows_from_record(self, record: dict) -> list[dict[str, str]]:
        rows = wave_rows(record)
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        buffer.seek(0)
        return list(csv.DictReader(buffer))

    def test_csv_exact_rows(self):
        record = synthetic_record()
        csv_rows = self._csv_rows_from_record(record)
        assert len(csv_rows) == 2

        assert csv_rows[0]["scene"] == "synthetic"
        assert csv_rows[0]["horizon"] == "10"
        assert csv_rows[0]["seed"] == "0"
        assert csv_rows[0]["frontier_wave"] == "0"
        assert csv_rows[0]["lower_bound_source"] == "root_relaxation"
        assert csv_rows[0]["full_lower_bound"] == "7.0"
        assert csv_rows[0]["deferred_children"] == "1"
        assert csv_rows[0]["bound_prunes_delta"] == "0"
        assert csv_rows[0]["strong_bound_probes_delta"] == "0"
        assert csv_rows[0]["strong_bound_prunes_delta"] == "0"
        assert csv_rows[0]["zero_partition_lift_branches"] == "0"
        assert csv_rows[0]["nodes_processed"] == "1"
        assert csv_rows[0]["frontier_size"] == "1"

        assert csv_rows[1]["frontier_wave"] == "1"
        assert csv_rows[1]["lower_bound_source"] == "categorical_partition"
        assert csv_rows[1]["full_lower_bound"] == "8.0"
        assert csv_rows[1]["bound_prunes_delta"] == "5"
        assert csv_rows[1]["strong_bound_probes_delta"] == "3"
        assert csv_rows[1]["strong_bound_prunes_delta"] == "2"


class TestSceneSummary:
    def test_bound_prune_totals(self):
        record = synthetic_record()
        summary = scene_summary(record)
        assert summary["total_bound_prunes"] == 5
        assert summary["total_strong_bound_prunes"] == 2
        assert summary["non_strong_bound_prunes"] == 3
        assert summary["total_strong_bound_probes"] == 3
        assert summary["total_zero_partition_lift_branches"] == 1

    def test_incumbent_and_gap(self):
        record = synthetic_record()
        summary = scene_summary(record)
        assert summary["incumbent_U"] == 9.0
        assert summary["final_full_lower_bound"] == 8.0
        assert abs(summary["gap_absolute"] - 1.0) < 1e-12
        assert abs(summary["gap_relative"] - 1.0 / 9.0) < 1e-12

    def test_source_transitions(self):
        record = synthetic_record()
        summary = scene_summary(record)
        transitions = summary["lower_bound_source_transitions"]
        assert len(transitions) == 1
        assert transitions[0]["frontier_wave"] == 1
        assert transitions[0]["from"] == "root_relaxation"
        assert transitions[0]["to"] == "categorical_partition"

    def test_pruning_branch_stats(self):
        record = synthetic_record()
        summary = scene_summary(record)
        stats = summary["pruning_branch_stats"]
        assert stats["count"] == 1
        assert stats["depth"]["min"] == 1
        assert stats["depth"]["median"] == 1.0
        assert stats["depth"]["max"] == 1
        assert stats["unresolved_event_groups"]["min"] == 1
        assert stats["unresolved_event_groups"]["median"] == 1.0
        assert stats["unresolved_event_groups"]["max"] == 1
        assert stats["remaining_options"]["min"] == 6
        assert stats["remaining_options"]["median"] == 6.0
        assert stats["remaining_options"]["max"] == 6

    def test_no_proof_trace(self):
        record = dict(synthetic_record())
        record["proof_trace"] = None
        summary = scene_summary(record)
        assert summary["wave_count"] == 0
        assert summary["total_bound_prunes"] == 0
        assert summary["pruning_branch_stats"]["count"] == 0

    def test_sha_and_validation(self):
        record = synthetic_record()
        summary = scene_summary(record)
        assert summary["solver_config_sha256"] == "abc123"
        assert summary["validation_accepted"] is True


class TestMainIntegration:
    def test_main_emits_csv_and_summary(self, tmp_path: Path):
        record = synthetic_record()
        payload = {
            "schema_version": "exact-stl-benchmark-worker-v1",
            "records": [record],
        }
        json_path = tmp_path / "synthetic.json"
        json_path.write_text(json.dumps(payload, indent=2))

        csv_path = tmp_path / "output.csv"
        main([str(json_path), "--output-csv", str(csv_path)])

        assert csv_path.exists()
        with csv_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 2
        assert rows[0]["scene"] == "synthetic"
        assert rows[1]["full_lower_bound"] == "8.0"

    def test_main_auto_output_path(self, tmp_path: Path, monkeypatch):
        record = synthetic_record()
        payload = {"records": [record]}
        json_path = tmp_path / "synthetic.json"
        json_path.write_text(json.dumps(payload))

        export_dir = tmp_path / "export"
        export_dir.mkdir()
        auto_path = export_dir / "p0a_gap_test.csv"

        monkeypatch.setattr(
            "experiments.analyze_exact_stl_proof_decomposition.default_output_path",
            lambda: auto_path,
        )
        main([str(json_path)])

        assert auto_path.exists()
        with auto_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 2


class TestRelativeGap:
    def test_normal(self):
        assert abs(_relative_gap(9.0, 8.0) - 1.0 / 9.0) < 1e-14

    def test_equal(self):
        assert _relative_gap(5.0, 5.0) == 0.0

    def test_zero_demoninator(self):
        assert _relative_gap(0.0, 0.0) == 0.0

    def test_zero_demoninator_positive_lower(self):
        assert _relative_gap(0.0, 1.0) == float("inf")

    def test_nan(self):
        assert _relative_gap(float("nan"), 1.0) != _relative_gap(float("nan"), 1.0)