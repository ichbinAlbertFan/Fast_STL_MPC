from __future__ import annotations

from dataclasses import replace
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from primal_dual_ilqr.maps_rss import BaseQP, MapsConfig, MapsStatus
from primal_dual_ilqr.osqp_reference import solve_osqp_node
from primal_dual_ilqr.stl_event_graph import (
    AtomicStrongUntil,
    EventGraphSchedule,
    EventGraphTask,
    ObstacleFace,
    ObstacleFaceAssignment,
    Precedence,
    TemporalEvent,
    box_predicate,
    compile_schedule,
    compile_witness_probe,
    compile_witness_probe_basis,
    iter_event_assignments,
    static_box_obstacle,
)
from primal_dual_ilqr.stl_theory_solver import (
    TheorySolveStatus,
    TheorySolverConfig,
    _propagate_nogoods,
    solve_event_stl_miqp,
)
from primal_dual_ilqr.stl_theory import build_event_domain_model, root_assignment


jax.config.update("jax_enable_x64", True)


def make_base(*, controllable: bool) -> BaseQP:
    horizon = 1
    A = np.eye(4, dtype=np.float64)[None]
    B = np.zeros((horizon, 4, 2), dtype=np.float64)
    if controllable:
        B[0, 0, 0] = 1.0
        B[0, 1, 1] = 1.0
    return BaseQP(
        Q=jnp.tile(jnp.eye(4, dtype=jnp.float64)[None], (horizon + 1, 1, 1)),
        q=jnp.zeros((horizon + 1, 4), dtype=jnp.float64),
        R=jnp.eye(2, dtype=jnp.float64)[None],
        r=jnp.zeros((horizon, 2), dtype=jnp.float64),
        M=jnp.zeros((horizon, 4, 2), dtype=jnp.float64),
        A=jnp.asarray(A),
        B=jnp.asarray(B),
        c=jnp.zeros((horizon + 1, 4), dtype=jnp.float64),
    )


def solver_config() -> TheorySolverConfig:
    return TheorySolverConfig(
        maps=MapsConfig(
            rho_ladder=(1.0,),
            max_iterations=300,
            family_iterations=300,
            polish_iterations=500,
            eps_abs=1e-8,
            eps_rel=1e-8,
            original_tolerance=1e-6,
        ),
        page_size=4,
        max_nodes=32,
        probe_iterations=300,
        certificate_warmup=1,
        certificate_frequency=1,
        eps_infeas=1e-9,
        literal_probe_rounds=2,
        objective_tolerance=1e-6,
    )


@pytest.mark.parametrize(
    "field",
    (
        "page_size",
        "max_nodes",
        "probe_iterations",
        "literal_probe_rounds",
        "primal_heuristic_attempts",
        "leaf_polish_iterations",
    ),
)
def test_solver_config_rejects_noninteger_capacity_controls(field):
    with pytest.raises(TypeError, match="must be integers"):
        replace(TheorySolverConfig(), **{field: 1.5})


def test_root_domain_conflict_is_counted():
    task = EventGraphTask(
        name="root-obstacle-conflict",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
        obstacles=(
            static_box_obstacle(
                "box",
                (0.0, 0.0),
                (0.5, 0.5),
                horizon=1,
                margin=0.0,
            ),
        ),
        control_limit=(1.0, 1.0),
    )

    solved = solve_event_stl_miqp(
        make_base(controllable=True),
        task,
        solver_config(),
    )

    assert solved.status == TheorySolveStatus.INFEASIBLE
    assert solved.stats.logical_conflicts == 1
    assert solved.stats.nodes_processed == 0


def test_exact_solver_rejects_float32_base_qp():
    base = make_base(controllable=True)
    base32 = replace(
        base,
        Q=base.Q.astype(jnp.float32),
        q=base.q.astype(jnp.float32),
        R=base.R.astype(jnp.float32),
        r=base.r.astype(jnp.float32),
        M=base.M.astype(jnp.float32),
        A=base.A.astype(jnp.float32),
        B=base.B.astype(jnp.float32),
        c=base.c.astype(jnp.float32),
    )
    task = EventGraphTask(
        name="float32-rejected",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
    )

    with pytest.raises(TypeError, match="float64"):
        solve_event_stl_miqp(base32, task, solver_config())


def test_literal_farkas_cut_removes_infeasible_stl_alternative():
    task = EventGraphTask(
        name="literal-cut",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (1, 1),
                1,
                (
                    box_predicate("unreachable", (1.0, 0.0), (0.1, 0.1)),
                    box_predicate("origin", (0.0, 0.0), (0.1, 0.1)),
                ),
            ),
        ),
    )
    solved = solve_event_stl_miqp(make_base(controllable=False), task, solver_config())

    assert solved.status in (
        TheorySolveStatus.OPTIMAL,
        TheorySolveStatus.OPTIMAL_TOLERANCE,
    )
    assert solved.assignments[0].alternative == 1
    assert solved.trajectory is not None
    assert MapsStatus(int(np.asarray(solved.trajectory.status))) == MapsStatus.VALIDATED_FEASIBLE
    assert solved.validation is not None and solved.validation.valid
    assert solved.stats.literal_cuts == 1
    assert solved.stats.learned_nogoods >= 1
    assert any(conflict.source == "literal-farkas" for conflict in solved.conflicts)
    assert all(conflict.nogood for conflict in solved.conflicts)
    certificate = next(
        conflict for conflict in solved.conflicts if conflict.source == "literal-farkas"
    )
    assert certificate.verifier_version == "bounded-box-farkas-fp64-v2"
    assert len(certificate.problem_fingerprint) == 64
    assert certificate.eps_infeas == solver_config().eps_infeas
    assert certificate.dtype == "float64"


def test_exact_event_solver_matches_exhaustive_qp_reference():
    task = EventGraphTask(
        name="objective-choice",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (1, 1),
                1,
                (
                    box_predicate("near", (1.0, 0.0), (0.1, 0.1)),
                    box_predicate("far", (2.0, 0.0), (0.1, 0.1)),
                ),
            ),
        ),
    )
    base = make_base(controllable=True)
    reference_objectives = []
    for schedule_id, assignments in enumerate(iter_event_assignments(task)):
        compiled = compile_schedule(
            base,
            task,
            EventGraphSchedule(schedule_id, assignments, 0, ()),
        )
        reference, _ = solve_osqp_node(base, compiled.rows)
        if MapsStatus(int(np.asarray(reference.status))) == MapsStatus.QP_CONVERGED:
            reference_objectives.append(float(reference.objective))

    solved = solve_event_stl_miqp(base, task, solver_config())
    assert solved.status in (
        TheorySolveStatus.OPTIMAL,
        TheorySolveStatus.OPTIMAL_TOLERANCE,
    )
    np.testing.assert_allclose(
        solved.objective,
        min(reference_objectives),
        atol=2e-5,
        rtol=0.0,
    )
    assert solved.lower_bound <= solved.objective
    assert solved.relative_gap <= solver_config().objective_tolerance


def test_multi_event_until_dag_matches_exhaustive_reference():
    horizon = 3
    A = np.tile(np.eye(4, dtype=np.float64)[None], (horizon, 1, 1))
    B = np.zeros((horizon, 4, 2), dtype=np.float64)
    B[:, 0, 0] = 1.0
    B[:, 1, 1] = 1.0
    base = BaseQP(
        Q=jnp.tile((0.2 * jnp.eye(4, dtype=jnp.float64))[None], (horizon + 1, 1, 1)),
        q=jnp.zeros((horizon + 1, 4), dtype=jnp.float64),
        R=jnp.tile(jnp.eye(2, dtype=jnp.float64)[None], (horizon, 1, 1)),
        r=jnp.zeros((horizon, 2), dtype=jnp.float64),
        M=jnp.zeros((horizon, 4, 2), dtype=jnp.float64),
        A=jnp.asarray(A),
        B=jnp.asarray(B),
        c=jnp.zeros((horizon + 1, 4), dtype=jnp.float64),
    )
    guard = box_predicate("guard", (0.0, 0.0), (10.0, 10.0))
    task = EventGraphTask(
        name="multi-event-until",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "pickup",
                (1, 2),
                1,
                (
                    box_predicate("pickup-x", (1.0, 0.0), (0.1, 0.1)),
                    box_predicate("pickup-y", (0.0, 1.0), (0.1, 0.1)),
                ),
            ),
            TemporalEvent(
                "dropoff",
                (2, 3),
                1,
                (
                    box_predicate("dropoff-x", (2.0, 0.0), (0.1, 0.1)),
                    box_predicate("dropoff-y", (0.0, 2.0), (0.1, 0.1)),
                ),
            ),
        ),
        precedence=(Precedence("pickup", "dropoff"),),
        strong_until=(AtomicStrongUntil(guard, "pickup", start=0),),
        control_limit=(4.0, 4.0),
    )
    reference_objectives = []
    for schedule_id, assignments in enumerate(iter_event_assignments(task)):
        compiled = compile_schedule(
            base,
            task,
            EventGraphSchedule(schedule_id, assignments, 0, ()),
        )
        reference, _ = solve_osqp_node(base, compiled.rows)
        if MapsStatus(int(np.asarray(reference.status))) == MapsStatus.QP_CONVERGED:
            reference_objectives.append(float(reference.objective))

    config = replace(solver_config(), max_nodes=256, page_size=8)
    solved = solve_event_stl_miqp(base, task, config)
    assert solved.status in (
        TheorySolveStatus.OPTIMAL,
        TheorySolveStatus.OPTIMAL_TOLERANCE,
    )
    np.testing.assert_allclose(
        solved.objective,
        min(reference_objectives),
        atol=3e-5,
        rtol=0.0,
    )
    assert solved.validation is not None and solved.validation.formula_valid


def test_unbounded_tiny_control_gain_is_never_falsely_declared_infeasible():
    base = replace(
        make_base(controllable=False),
        B=jnp.asarray(
            [[[1e-8, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]],
            dtype=jnp.float64,
        ),
    )
    task = EventGraphTask(
        name="tiny-gain-feasible",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (1, 1),
                1,
                (box_predicate("far", (1.0, 0.0), (0.1, 0.1)),),
            ),
        ),
    )
    solved = solve_event_stl_miqp(base, task, solver_config())
    assert solved.status != TheorySolveStatus.INFEASIBLE
    assert solved.stats.certificate_prunes == 0


def test_tolerance_fathoming_keeps_a_real_global_bound_and_status():
    task = EventGraphTask(
        name="tolerance-status",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (1, 1),
                1,
                (
                    box_predicate("far-first", (2.0, 0.0), (0.1, 0.1)),
                    box_predicate("near-second", (1.0, 0.0), (0.1, 0.1)),
                ),
            ),
        ),
    )
    config = replace(solver_config(), objective_tolerance=10.0)
    solved = solve_event_stl_miqp(make_base(controllable=True), task, config)
    assert solved.status == TheorySolveStatus.OPTIMAL_TOLERANCE
    assert solved.assignments[0].alternative == 0
    assert solved.lower_bound < solved.objective
    assert solved.relative_gap > 0.0


def test_nonfinite_solver_tolerances_are_rejected():
    with pytest.raises(ValueError):
        replace(solver_config(), objective_tolerance=np.inf)
    with pytest.raises(ValueError):
        replace(solver_config(), eps_infeas=np.nan)


def test_learned_single_literal_nogood_propagates_globally():
    task = EventGraphTask(
        name="nogood-unit",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (1, 1),
                1,
                (
                    box_predicate("first", (0.0, 0.0), (0.1, 0.1)),
                    box_predicate("second", (1.0, 0.0), (0.1, 0.1)),
                ),
            ),
        ),
    )
    model = build_event_domain_model(task)
    propagated, unit_cuts, conflict = _propagate_nogoods(
        model,
        root_assignment(model),
        [((0, 0),)],
    )

    assert not conflict
    assert not propagated.conflict
    assert unit_cuts == 1
    assert propagated.state.allowed_masks == (1 << 1,)


def test_nonfinite_objective_upper_bound_cannot_close_a_feasible_leaf(monkeypatch):
    task = EventGraphTask(
        name="nonfinite-objective-upper",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (1, 1),
                1,
                (box_predicate("origin", (0.0, 0.0), (0.1, 0.1)),),
            ),
        ),
    )
    monkeypatch.setattr(
        "primal_dual_ilqr.stl_theory_solver.quadratic_objective_roundoff_bound",
        lambda base, x, u: jnp.asarray(jnp.inf, dtype=base.Q.dtype),
    )

    solved = solve_event_stl_miqp(
        make_base(controllable=False),
        task,
        solver_config(),
    )

    assert solved.status == TheorySolveStatus.NUMERICAL_UNKNOWN
    assert solved.trajectory is None
    assert solved.stats.unresolved_leaves == 1


def test_exact_sampled_obstacle_solver_matches_exhaustive_qps():
    base = replace(
        make_base(controllable=True),
        c=jnp.asarray(
            [[-2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            dtype=jnp.float64,
        ),
    )
    task = EventGraphTask(
        name="sampled-obstacle-exact",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (1, 1),
                1,
                (box_predicate("right", (2.0, 0.0), (0.1, 0.1)),),
            ),
        ),
        obstacles=(
            static_box_obstacle(
                "box",
                (0.0, 0.0),
                (0.5, 0.5),
                horizon=1,
                margin=0.0,
            ),
        ),
        control_limit=(5.0, 5.0),
    )
    basis = compile_witness_probe_basis(base, task)
    event_assignment = next(iter(iter_event_assignments(task)))
    reference_objectives = []
    for faces in product(ObstacleFace, repeat=2):
        obstacle_assignments = tuple(
            ObstacleFaceAssignment("box", knot, int(face))
            for knot, face in enumerate(faces)
        )
        rows = compile_witness_probe(
            task,
            basis,
            event_assignment,
            obstacle_assignments,
            probe_id=len(reference_objectives),
        ).rows
        reference, _ = solve_osqp_node(base, rows)
        if MapsStatus(int(np.asarray(reference.status))) == MapsStatus.QP_CONVERGED:
            reference_objectives.append(float(reference.objective))

    config = replace(
        solver_config(),
        max_nodes=128,
        require_continuous_obstacle_validation=False,
    )
    solved = solve_event_stl_miqp(base, task, config)

    assert solved.status == TheorySolveStatus.OPTIMAL_TOLERANCE
    assert len(solved.obstacle_assignments) == 2
    assert solved.validation is not None
    assert solved.validation.sampled_obstacle_valid
    np.testing.assert_allclose(
        solved.objective,
        min(reference_objectives),
        atol=3e-5,
        rtol=0.0,
    )

    continuous = solve_event_stl_miqp(
        base,
        task,
        replace(config, require_continuous_obstacle_validation=True),
    )
    assert continuous.status == TheorySolveStatus.NUMERICAL_UNKNOWN
    assert continuous.trajectory is None
