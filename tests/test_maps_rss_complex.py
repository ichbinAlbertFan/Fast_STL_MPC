from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from experiments import maps_rss_mvp as mvp
from experiments import maps_rss_complex as complex_benchmark
from experiments.maps_rss_complex import (
    ASSIGNMENT_COUNT_LIMIT,
    SCENE_BUILDERS,
    _enrich_summary,
    _print_aggregate,
    _source_tree_dirty,
    _timing_is_isolated,
    _validated_indices,
    make_complex_scene,
    run_osqp_reference,
    save_csv,
)
from primal_dual_ilqr.maps_rss import MapsResult, MapsStatus
from primal_dual_ilqr.osqp_reference import OsqpNodeTiming
from primal_dual_ilqr.stl_theory import (
    build_event_domain_model,
    has_completion,
    propagate_domains,
    restrict_initial_obstacle_domains,
    restrict_reachable_domains,
    root_assignment,
)


def _fake_result(scene: mvp.Scene, objective: float, status: MapsStatus) -> MapsResult:
    horizon = scene.base.A.shape[0]
    state_dim = scene.base.Q.shape[-1]
    control_dim = scene.base.R.shape[-1]
    row_count = scene.nodes[0].C.shape[1]
    return MapsResult(
        x=np.zeros((horizon + 1, state_dim)),
        u=np.zeros((horizon + 1, control_dim)),
        w=np.zeros((horizon + 1, row_count)),
        y=np.zeros((horizon + 1, row_count)),
        iterations=np.asarray(4, dtype=np.int32),
        primal_residual=np.asarray(0.0),
        dual_residual=np.asarray(0.0),
        status=np.asarray(status, dtype=np.int32),
        objective=np.asarray(objective),
    )


def _stack_results(results: list[MapsResult]) -> MapsResult:
    return MapsResult(
        *(
            np.stack([getattr(result, field) for result in results])
            for field in MapsResult._fields
        )
    )


def _minimal_summary(**updates: object) -> dict[str, object]:
    summary: dict[str, object] = {
        "method": "candidate",
        "time_first_valid_ms": np.inf,
        "total_ms": 1.0,
        "jit_compile_ms": 0.0,
        "polished_count": 0,
        "validation_attempt_count": 0,
    }
    summary.update(updates)
    return summary


@pytest.mark.parametrize("name", tuple(SCENE_BUILDERS))
def test_complex_scene_production_is_bounded_unique_and_compilable(name: str):
    scene = make_complex_scene(name, T=20, batch_size=8, seed=7)

    assert len(scene.nodes) == 8
    assert len(scene.schedules) == 8
    assert len(scene.logic_schedules) == 8
    assert len(scene.compiled_schedules) == 8
    assert scene.schedule_space_count is not None
    assert scene.schedule_space_count <= ASSIGNMENT_COUNT_LIMIT
    assert not scene.producer_exhaustive
    identities = {
        (schedule.assignments, schedule.obstacle_faces)
        for schedule in scene.logic_schedules
    }
    assert len(identities) == len(scene.nodes)
    assert all(node.C.shape[0] == 21 for node in scene.nodes)
    assert all(
        len(item.row_keys) == item.rows.C.shape[1]
        for item in scene.compiled_schedules
    )
    assert scene.objective_offset > 0.0
    assert len(scene.candidate_pool_hash) == 64


def test_alternating_service_gate_family_only_changes_lateral_control_limit():
    names = (
        "alternating_service_gate_high",
        "alternating_service_gate_mid",
        "alternating_service_gate_low",
    )
    built = tuple(SCENE_BUILDERS[name](20, 7) for name in names)
    tasks = tuple(item[0] for item in built)

    assert tuple(task.control_limit for task in tasks) == (
        (4.0, 5.0),
        (4.0, 3.4),
        (4.0, 2.2),
    )
    reference = replace(tasks[0], control_limit=())
    assert all(replace(task, control_limit=()) == reference for task in tasks[1:])
    assert all(item[1:] == built[0][1:] for item in built[1:])


@pytest.mark.parametrize(
    "name",
    (
        "alternating_service_gate_high",
        "alternating_service_gate_mid",
        "alternating_service_gate_low",
    ),
)
def test_alternating_service_gate_root_domain_has_completion(name: str):
    task, initial, goal, _, _ = SCENE_BUILDERS[name](20, 7)
    base = mvp.make_double_integrator_base(
        20,
        task.dt,
        initial_state=initial,
        goal_state=goal,
    )
    model = build_event_domain_model(task, base=base)
    state = restrict_initial_obstacle_domains(
        model,
        task,
        root_assignment(model),
        np.asarray(initial, dtype=np.float64),
    )
    state = restrict_reachable_domains(model, task, state, base)
    propagated = propagate_domains(model, state)

    assert not propagated.conflict
    assert all(propagated.state.allowed_masks)
    assert has_completion(model, propagated.state)


def test_candidate_pool_hash_is_deterministic_and_content_sensitive():
    first = make_complex_scene("moving_until", T=20, batch_size=8, seed=7)
    duplicate = make_complex_scene("moving_until", T=20, batch_size=8, seed=7)
    perturbed = make_complex_scene("moving_until", T=20, batch_size=8, seed=8)

    assert first.candidate_pool_hash == duplicate.candidate_pool_hash
    assert first.candidate_pool_hash != perturbed.candidate_pool_hash


def test_complex_scout_selection_preserves_route_or_target_diversity():
    scene = make_complex_scene("warehouse_dag", T=20, batch_size=16, seed=7)
    selected = mvp._diverse_top_k_indices(
        scene, np.arange(len(scene.nodes), dtype=np.float64), top_k=4
    )
    keys = {
        (
            scene.logic_schedules[index].route_id,
            tuple(
                assignment.alternative
                for assignment in scene.logic_schedules[index].assignments
            ),
        )
        for index in selected
    }

    assert len(selected) == 4
    assert len(keys) == 4


def test_polish_ranking_preserves_raw_score_order():
    scores = np.asarray([0.3, np.inf, 0.1, 0.2, 0.4])

    assert mvp._ranked_top_k_indices(scores, 3) == [2, 3, 0]


def test_source_tree_provenance_checks_the_whole_repository(monkeypatch):
    captured: dict[str, object] = {}

    def fake_check_output(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return ""

    monkeypatch.setattr(
        complex_benchmark.subprocess, "check_output", fake_check_output
    )

    assert not _source_tree_dirty()
    assert captured["command"] == (
        "git",
        "status",
        "--porcelain",
        "--untracked-files=normal",
    )


def test_failed_seed_aggregate_uses_only_finite_first_valid_times(capsys):
    rows = [
        {
            "scene": "failed",
            "method": "candidate",
            "precompiled_first_valid_ms": np.inf,
            "relative_pool_incumbent_gap": np.nan,
        },
        {
            "scene": "failed",
            "method": "candidate",
            "precompiled_first_valid_ms": 12.0,
            "relative_pool_incumbent_gap": 0.1,
        },
    ]

    _print_aggregate(rows)
    output = capsys.readouterr().out

    assert "0.500" in output
    assert "12" in output
    assert "0.1" in output


def test_reporting_only_audits_explicitly_validated_candidates(monkeypatch):
    scene = mvp.make_scene("simple", T=12, batch_size=2, seed=7)
    result = _stack_results(
        [
            _fake_result(scene, -2.0, MapsStatus.QP_CONVERGED),
            _fake_result(scene, -1.0, MapsStatus.VALIDATED_FEASIBLE),
        ]
    )
    audited: list[int] = []

    def fake_validate(_scene, index, _result, *, tolerance):
        del tolerance
        audited.append(index)
        return True, 0.1

    monkeypatch.setattr(mvp, "validate_scene_result", fake_validate)

    assert _validated_indices(scene, result) == (1,)
    assert audited == [1]


def test_unvalidated_qp_candidate_cannot_become_reported_incumbent(monkeypatch):
    scene = mvp.make_scene("simple", T=12, batch_size=1, seed=7)
    result = _stack_results(
        [_fake_result(scene, -10.0, MapsStatus.QP_CONVERGED)]
    )

    def unexpected_validation(*_args, **_kwargs):
        raise AssertionError("QP_CONVERGED must not be audited during reporting")

    monkeypatch.setattr(mvp, "validate_scene_result", unexpected_validation)
    row = _enrich_summary(
        scene,
        _minimal_summary(time_first_valid_ms=0.5),
        result,
        pool_reference_objective=None,
    )

    assert row["run_success"] == 0.0
    assert row["objective"] == np.inf
    assert row["precompiled_first_valid_ms"] == np.inf


def test_failed_independent_audit_is_a_hard_reporting_error(monkeypatch):
    scene = mvp.make_scene("simple", T=12, batch_size=1, seed=7)
    result = _stack_results(
        [_fake_result(scene, -1.0, MapsStatus.VALIDATED_FEASIBLE)]
    )
    monkeypatch.setattr(
        mvp,
        "validate_scene_result",
        lambda *_args, **_kwargs: (False, -0.1),
    )

    with pytest.raises(RuntimeError, match="failed independent validation"):
        _enrich_summary(
            scene,
            _minimal_summary(
                time_first_valid_ms=1.0,
                polished_count=1,
                validation_attempt_count=1,
            ),
            result,
            pool_reference_objective=None,
        )


def test_reporting_uses_full_tracking_cost_for_relative_pool_gap(monkeypatch):
    scene = replace(
        mvp.make_scene("simple", T=12, batch_size=1, seed=7),
        objective_offset=10.0,
        candidate_pool_hash="a" * 64,
    )
    result = _stack_results(
        [_fake_result(scene, 2.0, MapsStatus.VALIDATED_FEASIBLE)]
    )
    monkeypatch.setattr(
        mvp,
        "validate_scene_result",
        lambda *_args, **_kwargs: (True, 0.1),
    )

    row = _enrich_summary(
        scene,
        _minimal_summary(
            time_first_valid_ms=1.0,
            polished_count=1,
            validation_attempt_count=1,
        ),
        result,
        pool_reference_objective=1.0,
    )

    assert row["tracking_objective"] == 12.0
    assert row["pool_reference_tracking_objective"] == 11.0
    assert row["pool_objective_delta"] == 1.0
    assert row["signed_relative_pool_incumbent_gap"] == pytest.approx(1.0 / 11.0)
    assert row["relative_pool_incumbent_gap"] == pytest.approx(1.0 / 11.0)


def test_osqp_pool_solves_all_then_obeys_validation_budget(monkeypatch):
    scene = mvp.make_scene("simple", T=12, batch_size=4, seed=7)
    objectives = (3.0, 1.0, 4.0, 2.0)
    events: list[tuple[str, int]] = []

    def fake_solve(_base, _node, **config):
        assert config == {
            "eps_abs": 1e-7,
            "eps_rel": 1e-7,
            "max_iterations": 100_000,
            "polishing": True,
        }
        index = sum(kind == "solve" for kind, _ in events)
        events.append(("solve", index))
        return (
            _fake_result(scene, objectives[index], MapsStatus.QP_CONVERGED),
            OsqpNodeTiming(setup_ms=1.0, solve_ms=2.0),
        )

    def fake_validate(_scene, index, _result, *, tolerance):
        del tolerance
        events.append(("validate", index))
        return index in (3, 0), 0.2

    monkeypatch.setattr(complex_benchmark, "solve_osqp_node", fake_solve)
    monkeypatch.setattr(mvp, "validate_scene_result", fake_validate)

    summary, result = run_osqp_reference(scene, stop_after_valid=2)
    statuses = np.asarray(result.status, dtype=np.int32)

    assert events[:4] == [("solve", index) for index in range(4)]
    assert events[4:] == [("validate", 1), ("validate", 3), ("validate", 0)]
    assert statuses[0] == MapsStatus.VALIDATED_FEASIBLE
    assert statuses[3] == MapsStatus.VALIDATED_FEASIBLE
    assert statuses[1] == MapsStatus.QP_CONVERGED
    assert summary["validation_attempt_count"] == 3
    assert summary["validator_rejections"] == 1
    assert summary["time_first_valid_ms"] >= 12.0
    assert summary["device"] == "cpu"
    assert summary["solve_attempt_count"] == 4
    assert summary["qp_converged_count"] == 4
    assert summary["qp_infeasible_count"] == 0
    assert summary["pool_classified_count"] == 4
    assert summary["pool_reference_complete"] is True
    assert summary["pipeline_overhead_ms"] >= 0.0


def test_osqp_pool_rejects_nonpositive_validation_budget():
    scene = mvp.make_scene("simple", T=12, batch_size=1, seed=7)

    with pytest.raises(ValueError, match="stop_after_valid"):
        run_osqp_reference(scene, stop_after_valid=0)


@pytest.mark.parametrize(
    ("requested", "row_method", "scene_count", "seed_count", "expected"),
    (
        ("family+polish", "family+polish", 1, 1, True),
        ("all", "family+polish", 1, 1, False),
        ("family+polish", "family+polish", 2, 1, False),
        ("family+polish", "family+polish", 1, 2, False),
        ("family+polish", "serial-active-gram", 1, 1, False),
    ),
)
def test_isolated_timing_requires_one_method_scene_and_seed(
    requested: str,
    row_method: str,
    scene_count: int,
    seed_count: int,
    expected: bool,
):
    assert (
        _timing_is_isolated(
            requested,
            row_method,
            scene_count=scene_count,
            seed_count=seed_count,
        )
        is expected
    )


def test_save_csv_accepts_method_specific_profile_columns(tmp_path):
    path = tmp_path / "results.csv"
    save_csv(
        path,
        (
            {"method": "osqp-pool-reference", "total_ms": 2.0},
            {
                "method": "family+polish",
                "total_ms": 1.0,
                "screen_metric_ms": 0.25,
            },
        ),
    )

    lines = path.read_text(encoding="ascii").splitlines()
    assert lines[0] == "method,total_ms,screen_metric_ms"
    assert lines[1] == "osqp-pool-reference,2.0,"
    assert lines[2] == "family+polish,1.0,0.25"
