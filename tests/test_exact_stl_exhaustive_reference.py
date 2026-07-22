from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import exact_stl_exhaustive_reference as reference
from primal_dual_ilqr.maps_rss import MapsStatus


def test_compact_problem_has_requested_logic_and_bounded_partition():
    problem = reference.build_compact_precedence_problem()
    task = problem.task

    assert len(task.events) == 2
    assert all(len(event.alternatives) == 2 for event in task.events)
    assert any(event.dwell > 1 for event in task.events)
    assert task.precedence
    assert task.obstacles
    plan = reference.plan_complete_enumeration(task, max_combinations=1_024)
    assert plan.event_assignments == 4
    assert plan.obstacle_groups == 4
    assert plan.obstacle_assignments == 256
    assert plan.total_qps == 1_024


def test_combination_cap_fails_closed_before_reference_solve(monkeypatch):
    problem = reference.build_compact_precedence_problem()
    called = False

    def forbidden_solve(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("OSQP must not run after a failed preflight")

    monkeypatch.setattr(reference, "solve_osqp_node", forbidden_solve)
    with pytest.raises(reference.EnumerationLimitExceeded, match="hard limit"):
        reference.run_exhaustive_reference(
            problem,
            reference.ReferenceConfig(max_combinations=1_023, solver_modes=()),
        )
    assert not called


def test_micro_reference_is_complete_and_atomic(tmp_path):
    problem = reference.build_micro_problem()
    config = reference.ReferenceConfig(
        max_combinations=16,
        solver_modes=(),
    )
    record = reference.build_experiment_record(problem, config)
    output = reference.atomic_write_json(tmp_path / "reference.json", record)
    loaded = json.loads(output.read_text(encoding="utf-8"))

    result = loaded["reference"]
    assert loaded["schema_version"] == reference.SCHEMA_VERSION
    assert len(loaded["configuration_sha256"]) == 64
    assert len(loaded["problem_sha256"]) == 64
    assert "tracked_dirty" in loaded["git"]
    assert loaded["environment"]["jax_enable_x64"] is True
    assert loaded["environment"]["osqp"]
    assert result["status"] == reference.REFERENCE_OPTIMAL
    assert result["semantic_scope"] == "exact_sampled_time_stl_mip"
    assert result["visited_qp_count"] == 16
    assert result["all_leaves_classified"]
    assert result["unknown_qp_count"] == 0
    assert result["feasible_qp_count"] > 0
    assert result["best_candidate"]["trajectory_validation"]["valid"]
    assert np.isfinite(result["raw_objective"])
    assert loaded["solver_comparisons"] == []


def test_unclassified_osqp_leaves_are_unknown_not_infeasible(monkeypatch):
    problem = reference.build_micro_problem()

    def unknown_solve(*args, **kwargs):
        result = SimpleNamespace(
            status=np.asarray(MapsStatus.UNKNOWN_NUMERICAL, dtype=np.int32),
            objective=np.asarray(np.inf),
        )
        timing = SimpleNamespace(
            setup_ms=0.0,
            solve_ms=0.0,
            status_val=7,
            status_text="maximum iterations reached",
        )
        return result, timing

    monkeypatch.setattr(reference, "solve_osqp_node", unknown_solve)
    result = reference.run_exhaustive_reference(
        problem,
        reference.ReferenceConfig(max_combinations=16, solver_modes=()),
    )

    assert result["status"] == reference.REFERENCE_UNKNOWN
    assert not result["all_leaves_classified"]
    assert result["unknown_qp_count"] == 16
    assert result["infeasible_qp_count"] == 0
    assert result["unknown_reason_counts"] == {"osqp_status_7": 16}
