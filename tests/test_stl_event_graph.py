from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from primal_dual_ilqr.maps_rss import BaseQP, apply_rows, verify_envelope
from primal_dual_ilqr.stl_event_graph import (
    AtomicStrongUntil,
    EventAssignment,
    EventGraphSchedule,
    EventGraphTask,
    MovingBoxObstacle,
    ObstacleFace,
    ObstacleFaceAssignment,
    LinearPredicate,
    Precedence,
    RouteSeed,
    TemporalEvent,
    WitnessNodeSelection,
    assemble_witness_rows_batch,
    box_predicate,
    build_logic_group_envelope,
    compile_schedule,
    compile_schedules,
    compile_witness_probe,
    compile_witness_probe_basis,
    count_event_assignments,
    evaluate_formula,
    produce_schedules,
    prepare_witness_rows,
    normalize_witness_selection,
    normalize_witness_state_selection,
    required_row_capacity,
    schedule_pages,
    stack_witness_node_selections,
    validate_trajectory,
)
from primal_dual_ilqr.stl_theory import (
    PartialAssignment,
    build_event_domain_model,
)


jax.config.update("jax_enable_x64", True)


def make_base(T: int, dt: float = 0.2) -> BaseQP:
    A_stage = jnp.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=jnp.float64,
    )
    B_stage = jnp.array(
        [
            [0.5 * dt * dt, 0.0],
            [0.0, 0.5 * dt * dt],
            [dt, 0.0],
            [0.0, dt],
        ],
        dtype=jnp.float64,
    )
    return BaseQP(
        Q=jnp.tile(jnp.eye(4, dtype=jnp.float64)[None], (T + 1, 1, 1)),
        q=jnp.zeros((T + 1, 4), dtype=jnp.float64),
        R=jnp.tile((0.2 * jnp.eye(2, dtype=jnp.float64))[None], (T, 1, 1)),
        r=jnp.zeros((T, 2), dtype=jnp.float64),
        M=jnp.zeros((T, 4, 2), dtype=jnp.float64),
        A=jnp.tile(A_stage[None], (T, 1, 1)),
        B=jnp.tile(B_stage[None], (T, 1, 1)),
        c=jnp.zeros((T + 1, 4), dtype=jnp.float64),
    )


def make_diamond_task() -> EventGraphTask:
    def target(name: str, x: float, y: float = 0.0):
        return box_predicate(name, (x, y), (0.2, 0.2))

    events = (
        TemporalEvent("a", (1, 2), 2, (target("a0", -1.0), target("a1", -0.8))),
        TemporalEvent("b", (3, 4), 1, (target("b", -0.2),)),
        TemporalEvent("c", (3, 4), 1, (target("c", 0.2),)),
        TemporalEvent("d", (5, 6), 1, (target("d0", 0.8), target("d1", 1.0))),
    )
    return EventGraphTask(
        name="diamond",
        horizon=6,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=events,
        precedence=(
            Precedence("a", "b"),
            Precedence("a", "c"),
            Precedence("b", "d"),
            Precedence("c", "d"),
        ),
        control_limit=(3.0, 3.0),
        velocity_limit=(3.0, 3.0),
    )


def test_dag_schedule_count_paging_is_deterministic_and_unique():
    task = make_diamond_task()
    assert count_event_assignments(task) == 40
    assert count_event_assignments(task, limit=39) is None
    assert count_event_assignments(task, limit=40) == 40
    routes = (RouteSeed("upper", 0.3), RouteSeed("lower", -0.3))
    first = produce_schedules(
        task,
        routes,
        initial_state=(-2.0, 0.0, 0.0, 0.0),
        terminal_position=(1.5, 0.0),
        limit=17,
    )
    second = produce_schedules(
        task,
        routes,
        initial_state=(-2.0, 0.0, 0.0, 0.0),
        terminal_position=(1.5, 0.0),
        limit=17,
    )
    assert first == second
    assert count_event_assignments(task) == 40
    assert first.total_schedule_count == 40
    assert not first.event_assignments_exhaustive
    assert not first.exhaustive
    identities = {
        (schedule.assignments, schedule.obstacle_faces)
        for schedule in first.schedules
    }
    assert len(identities) == len(first.schedules)
    assert [len(page) for page in schedule_pages(first, (4, 6))] == [4, 6, 6, 1]


def test_compiled_logic_group_envelope_covers_dag_nodes():
    task = make_diamond_task()
    base = make_base(task.horizon)
    production = produce_schedules(
        task,
        (RouteSeed("direct"),),
        initial_state=(-2.0, 0.0, 0.0, 0.0),
        terminal_position=(1.5, 0.0),
        limit=16,
    )
    compiled = compile_schedules(base, task, production.schedules)
    metric = build_logic_group_envelope(compiled, psd_tol=1e-10)
    check = verify_envelope(metric, tuple(item.rows for item in compiled), 1e-10)

    assert check.valid, check
    assert compiled[0].rows.C.shape[1] == required_row_capacity(task)
    assert len(set(compiled[0].row_keys)) == len(compiled[0].row_keys)
    assert all(item.family_signature[0] == required_row_capacity(task) for item in compiled)


def make_until_task() -> EventGraphTask:
    workspace = box_predicate("workspace", (0.0, 0.0), (5.0, 2.0))
    guard = box_predicate("approach", (-2.25, 0.0), (1.75, 1.0))
    gate = box_predicate("gate", (-0.5, 0.0), (0.11, 0.11))
    delivery = box_predicate("delivery", (1.0, 0.0), (0.11, 0.11))
    return EventGraphTask(
        name="until",
        horizon=5,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(
            TemporalEvent("gate", (3, 3), 1, (gate,)),
            TemporalEvent("delivery", (5, 5), 1, (delivery,)),
        ),
        precedence=(Precedence("gate", "delivery", min_gap=1),),
        always=(workspace,),
        strong_until=(AtomicStrongUntil(guard, "gate", start=0),),
        control_limit=(4.0, 4.0),
        velocity_limit=(4.0, 4.0),
    )


def test_strong_until_and_fixed_dwell_are_checked_independently():
    task = make_until_task()
    state = np.zeros((task.horizon + 1, task.state_dim), dtype=np.float64)
    state[:, 0] = (-2.0, -1.6, -1.0, -0.5, 0.2, 1.0)
    evaluation = evaluate_formula(task, state)
    assert evaluation.valid, evaluation

    broken_guard = state.copy()
    broken_guard[2, 0] = 0.4
    rejected = evaluate_formula(task, broken_guard)
    assert not rejected.valid
    assert rejected.reason == "unsatisfied event:gate"

    dwell_target = box_predicate("hold", (0.0, 0.0), (0.1, 0.1))
    dwell_task = replace(
        task,
        events=(TemporalEvent("hold", (1, 1), 2, (dwell_target,)),),
        precedence=(),
        strong_until=(),
    )
    dwell_state = np.zeros((task.horizon + 1, task.state_dim))
    dwell_state[2, 0] = 0.5
    assert not evaluate_formula(dwell_task, dwell_state).valid


def test_schedule_rows_soundly_encode_until_witness():
    task = make_until_task()
    base = make_base(task.horizon)
    schedule = EventGraphSchedule(
        schedule_id=7,
        assignments=(
            EventAssignment("gate", 3, 0),
            EventAssignment("delivery", 5, 0),
        ),
        route_id=0,
        obstacle_faces=(),
    )
    compiled = compile_schedule(base, task, schedule)
    state = np.zeros((task.horizon + 1, task.state_dim), dtype=np.float64)
    state[:, 0] = (-2.0, -1.6, -1.0, -0.5, 0.2, 1.0)
    control = np.zeros((task.horizon + 1, task.control_dim), dtype=np.float64)
    values = np.asarray(apply_rows(compiled.rows, jnp.asarray(state), jnp.asarray(control)))
    active = np.asarray(compiled.rows.active)
    lower = np.asarray(compiled.rows.lb)
    upper = np.asarray(compiled.rows.ub)
    assert np.all(values[active] >= lower[active] - 1e-12)
    assert np.all(values[active] <= upper[active] + 1e-12)
    assert evaluate_formula(task, state).valid


def test_certification_margin_tightens_predicates_and_obstacle_faces():
    base_task = make_crossing_obstacle_task()
    task = replace(base_task, certification_margin=0.01)
    base = make_base(task.horizon, dt=task.dt)
    schedule = EventGraphSchedule(
        schedule_id=0,
        assignments=(),
        route_id=0,
        obstacle_faces=((1, 1),),
    )
    nominal = compile_schedule(base, base_task, schedule)
    tightened = compile_schedule(base, task, schedule)
    active = np.asarray(tightened.rows.active)
    assert np.max(
        np.asarray(tightened.rows.lb)[active]
        - np.asarray(nominal.rows.lb)[active]
    ) == pytest.approx(0.01)


def test_obstacle_segments_share_a_face_at_transition_knots():
    task = EventGraphTask(
        name="segment-corridor",
        horizon=2,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(),
        obstacles=(
            MovingBoxObstacle(
                "box",
                centers=((0.0, 0.0),) * 3,
                half_extent=(0.2, 0.2),
                margin=0.05,
            ),
        ),
        control_limit=(4.0, 4.0),
    )
    schedule = EventGraphSchedule(
        schedule_id=0,
        assignments=(),
        route_id=0,
        obstacle_faces=(
            (
                ObstacleFace.LEFT,
                ObstacleFace.ABOVE,
                ObstacleFace.ABOVE,
            ),
        ),
    )
    compiled = compile_schedule(make_base(2), task, schedule)
    obstacle_rows = [
        index
        for index, key in enumerate(compiled.row_keys)
        if key.startswith("obstacle:box")
    ]
    active = np.asarray(compiled.rows.active)
    C = np.asarray(compiled.rows.C)

    assert len(obstacle_rows) == 2
    assert np.sum(active[1, obstacle_rows]) == 2
    assert {tuple(C[1, row, :2]) for row in obstacle_rows} == {
        (1.0, 0.0),
        (0.0, 1.0),
    }


def test_obstacle_rows_include_double_integrator_inter_sample_padding():
    task = EventGraphTask(
        name="padded-corridor",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(),
        obstacles=(
            MovingBoxObstacle(
                "box",
                centers=((0.0, 0.0),) * 2,
                half_extent=(0.2, 0.2),
                margin=0.05,
            ),
        ),
        control_limit=(4.0, 4.0),
    )
    schedule = EventGraphSchedule(
        0,
        (),
        0,
        ((ObstacleFace.RIGHT, ObstacleFace.RIGHT),),
    )
    compiled = compile_schedule(make_base(1), task, schedule)
    obstacle_row = compiled.row_keys.index("obstacle:box:segment")

    assert np.asarray(compiled.rows.lb)[0, obstacle_row] == pytest.approx(0.27)


def test_moving_obstacle_face_switch_uses_current_center_and_axis_padding():
    task = EventGraphTask(
        name="moving-face-switch",
        horizon=2,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(),
        obstacles=(
            MovingBoxObstacle(
                "box",
                centers=((0.0, 0.0), (0.1, 0.2), (0.2, 0.4)),
                half_extent=(0.2, 0.3),
                margin=0.05,
            ),
        ),
        control_limit=(4.0, 6.0),
        certification_margin=0.01,
    )
    schedule = EventGraphSchedule(
        0,
        (),
        0,
        ((ObstacleFace.RIGHT, ObstacleFace.ABOVE, ObstacleFace.ABOVE),),
    )
    compiled = compile_schedule(make_base(2), task, schedule)
    segment = compiled.row_keys.index("obstacle:box:segment")
    transition = compiled.row_keys.index("obstacle:box:transition")
    lower = np.asarray(compiled.rows.lb)

    # x padding is 4 * dt^2 / 8 = .02; y padding is 6 * dt^2 / 8 = .03.
    assert lower[0, segment] == pytest.approx(0.28)
    assert lower[1, segment] == pytest.approx(0.59)
    assert lower[1, transition] == pytest.approx(0.38)
    assert lower[2, segment] == pytest.approx(0.79)


def make_crossing_obstacle_task() -> EventGraphTask:
    obstacle = MovingBoxObstacle(
        "crossing",
        centers=((-1.0, 0.0), (1.0, 0.0)),
        half_extent=(0.2, 0.2),
        margin=0.05,
    )
    return EventGraphTask(
        name="moving-crossing",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
        obstacles=(obstacle,),
        control_limit=(4.0, 4.0),
    )


def test_obstacle_compilation_fails_closed_without_certifiable_dynamics():
    task = make_crossing_obstacle_task()
    schedule = EventGraphSchedule(
        0,
        (),
        0,
        ((ObstacleFace.RIGHT, ObstacleFace.RIGHT),),
    )
    with pytest.raises(ValueError, match="bounded exact double-integrator"):
        compile_schedule(make_base(1, dt=1.0), replace(task, control_limit=()), schedule)

    unsupported = replace(
        make_base(1, dt=1.0),
        A=make_base(1, dt=1.0).A.at[0, 0, 2].set(0.5),
    )
    with pytest.raises(ValueError, match="bounded exact double-integrator"):
        compile_schedule(unsupported, task, schedule)


def test_moving_box_validator_rejects_between_knot_collision():
    task = make_crossing_obstacle_task()
    base = make_base(task.horizon, dt=task.dt)
    control = np.zeros((task.horizon, task.control_dim), dtype=np.float64)
    state = np.zeros((2, 4), dtype=np.float64)
    assert evaluate_formula(task, state).valid
    collision = validate_trajectory(task, state, control, base)
    assert not collision.valid
    assert collision.formula_valid
    assert not collision.obstacle_valid

    safe = state.copy()
    safe[:, 1] = 1.0
    safe_base = replace(base, c=base.c.at[0, 1].set(1.0))
    accepted = validate_trajectory(task, safe, control, safe_base)
    assert accepted.valid
    assert accepted.certified_obstacle_clearance_lower_bound > 0.0


def test_obstacle_route_candidates_are_deduplicated_and_never_claim_complete_faces():
    task = make_crossing_obstacle_task()
    production = produce_schedules(
        task,
        (RouteSeed("first", 0.0), RouteSeed("duplicate", 0.0)),
        initial_state=(0.0, 0.0, 0.0, 0.0),
        terminal_position=(0.0, 0.0),
    )
    assert len(production.schedules) == 1
    assert production.event_assignments_exhaustive
    assert not production.obstacle_faces_exhaustive
    assert not production.exhaustive


def test_strong_until_rejects_target_before_interval_start():
    target = box_predicate("target", (0.0, 0.0), (0.1, 0.1))
    guard = box_predicate("guard", (-1.0, 0.0), (0.5, 0.5))
    task = EventGraphTask(
        name="until-boundary",
        horizon=3,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(TemporalEvent("target", (1, 3), 1, (target,)),),
        strong_until=(AtomicStrongUntil(guard, "target", start=2),),
    )
    state = np.zeros((4, 4), dtype=np.float64)
    state[2:, 0] = 1.0
    assert not evaluate_formula(task, state).valid
    schedule = EventGraphSchedule(
        0, (EventAssignment("target", 1, 0),), 0, ()
    )
    with pytest.raises(ValueError, match="before its strong-until start"):
        compile_schedule(make_base(3), task, schedule)

    production = produce_schedules(
        task,
        (RouteSeed("direct"),),
        initial_state=(0.0, 0.0, 0.0, 0.0),
        terminal_position=(0.0, 0.0),
    )
    witnesses = [
        schedule.assignments[0].witness for schedule in production.schedules
    ]
    assert witnesses == [2, 3]
    assert count_event_assignments(task) == 2


def test_validator_rejects_bad_shape_and_unsupported_dynamics_conservatively():
    task = make_crossing_obstacle_task()
    base = make_base(1, dt=1.0)
    control = np.zeros((1, 2), dtype=np.float64)
    bad_shape = validate_trajectory(task, np.zeros((1, 4)), control, base)
    assert not bad_shape.valid
    assert "discrete dynamics" in bad_shape.reasons

    unsupported = replace(base, A=base.A.at[0, 0, 2].set(0.5))
    result = validate_trajectory(task, np.zeros((2, 4)), control, unsupported)
    assert not result.valid
    assert "unsupported continuous dynamics model" in result.reasons
    assert np.isnan(result.certified_obstacle_clearance_lower_bound)


def test_no_obstacle_producer_does_not_require_predicate_representatives():
    predicate = LinearPredicate(
        "halfspace",
        vectors=((1.0, 0.0, 0.0, 0.0),),
        lower=(-np.inf,),
        upper=(1.0,),
    )
    task = EventGraphTask(
        name="no-route-anchor",
        horizon=2,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(TemporalEvent("event", (1, 1), 1, (predicate,)),),
    )
    production = produce_schedules(
        task,
        (RouteSeed("unused"), RouteSeed("also-unused", 1.0)),
        initial_state=(0.0, 0.0, 0.0, 0.0),
        terminal_position=(0.0, 0.0),
    )
    assert len(production.schedules) == 1
    assert production.exhaustive


def test_route_scoring_accepts_nonplanar_control_dimensions():
    predicate = box_predicate("target", (0.0, 0.0), (0.1, 0.1), state_dim=5)
    task = EventGraphTask(
        name="three-control",
        horizon=2,
        state_dim=5,
        control_dim=3,
        dt=0.2,
        position_indices=(0, 1),
        velocity_indices=(2, 3),
        events=(TemporalEvent("target", (1, 1), 1, (predicate,)),),
        control_limit=(1.0, 1.0, 1.0),
    )
    production = produce_schedules(
        task,
        (RouteSeed("direct"),),
        initial_state=(0.0, 0.0, 0.0, 0.0, 0.0),
        terminal_position=(0.0, 0.0),
    )
    assert len(production.schedules) == 1


def test_invalid_event_graph_is_rejected_before_compilation():
    target = box_predicate("target", (0.0, 0.0), (0.1, 0.1))
    with pytest.raises(ValueError, match="crosses the horizon"):
        EventGraphTask(
            name="bad-dwell",
            horizon=4,
            state_dim=4,
            control_dim=2,
            dt=0.2,
            events=(TemporalEvent("late", (4, 4), 2, (target,)),),
        )
    with pytest.raises(ValueError, match="acyclic"):
        EventGraphTask(
            name="cycle",
            horizon=4,
            state_dim=4,
            control_dim=2,
            dt=0.2,
            events=(
                TemporalEvent("a", (0, 1), 1, (target,)),
                TemporalEvent("b", (2, 3), 1, (target,)),
            ),
            precedence=(Precedence("a", "b"), Precedence("b", "a")),
        )


def make_prepared_witness_task() -> EventGraphTask:
    workspace = box_predicate("workspace", (0.0, 0.0), (4.0, 3.0))
    first = (
        box_predicate("first-low", (-1.0, -0.5), (0.2, 0.2)),
        box_predicate("first-high", (-1.0, 0.5), (0.2, 0.2)),
    )
    second = box_predicate("second", (1.0, 0.0), (0.2, 0.2))
    guard = box_predicate("guard", (0.0, 0.0), (3.0, 2.0))
    return EventGraphTask(
        name="prepared-witness",
        horizon=4,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(
            TemporalEvent("first", (1, 2), 1, first),
            TemporalEvent("second", (2, 4), 1, (second,)),
        ),
        precedence=(Precedence("first", "second"),),
        always=(workspace,),
        strong_until=(AtomicStrongUntil(guard, "second", start=1),),
        obstacles=(
            MovingBoxObstacle(
                "box",
                centers=((0.0, 0.0),) * 5,
                half_extent=(0.25, 0.3),
                margin=0.05,
            ),
        ),
        control_limit=(3.0, 3.0),
        velocity_limit=(2.0, 2.0),
    )


def _assert_node_rows_lane_bytes_equal(actual, lane, expected):
    for field in ("C", "D", "lb", "ub", "active"):
        actual_value = np.ascontiguousarray(np.asarray(getattr(actual, field)[lane]))
        expected_value = np.ascontiguousarray(np.asarray(getattr(expected, field)))
        assert actual_value.dtype == expected_value.dtype
        assert actual_value.shape == expected_value.shape
        assert actual_value.tobytes() == expected_value.tobytes()
    assert int(np.asarray(actual.schedule_id[lane])) == int(
        np.asarray(expected.schedule_id)
    )


def test_prepared_witness_batch_is_byte_identical_to_legacy_compilation():
    task = make_prepared_witness_task()
    base = make_base(task.horizon, task.dt)
    model = build_event_domain_model(task, base=base)
    basis = compile_witness_probe_basis(base, task)
    prepared = prepare_witness_rows(basis, model)
    specifications = (
        (
            (EventAssignment("first", 2, 1),),
            (ObstacleFaceAssignment("box", 2, int(ObstacleFace.ABOVE)),),
        ),
        (
            (
                EventAssignment("first", 1, 0),
                EventAssignment("second", 2, 0),
            ),
            (
                ObstacleFaceAssignment("box", 0, int(ObstacleFace.LEFT)),
                ObstacleFaceAssignment("box", 1, int(ObstacleFace.BELOW)),
                ObstacleFaceAssignment("box", 4, int(ObstacleFace.RIGHT)),
            ),
        ),
        (
            (EventAssignment("second", 3, 0),),
            (),
        ),
    )
    selections = tuple(
        normalize_witness_selection(
            task,
            prepared,
            assignments,
            obstacles,
            probe_id=100 + index,
        )
        for index, (assignments, obstacles) in enumerate(specifications)
    )
    expected = tuple(
        compile_witness_probe(
            task,
            basis,
            assignments,
            obstacles,
            probe_id=100 + index,
        ).rows
        for index, (assignments, obstacles) in enumerate(specifications)
    )

    batched = stack_witness_node_selections(prepared, selections)
    actual = assemble_witness_rows_batch(prepared, batched)

    for lane, rows in enumerate(expected):
        _assert_node_rows_lane_bytes_equal(actual, lane, rows)
    np.testing.assert_array_equal(actual.schedule_id, np.asarray((100, 101, 102)))

    first_group_active = np.stack(
        tuple(np.asarray(choice.rows.active) for choice in basis.event_groups[0])
    )
    selected_index = int(np.asarray(selections[0].option_indices)[0])
    inactive_union = np.any(first_group_active, axis=0) & ~first_group_active[
        selected_index
    ]
    stage, row = (
        int(value) for value in np.argwhere(inactive_union)[0]
    )
    assert int(np.asarray(prepared.owner_group)[stage, row]) == 0
    assert not bool(np.asarray(actual.active)[0, stage, row])

    mandatory_active = np.asarray(prepared.mandatory_rows.active)
    literal_owned = np.asarray(prepared.owner_group) >= 0
    assert np.any(np.asarray(actual.active)[0] & mandatory_active)
    assert np.any(np.asarray(actual.active)[0] & literal_owned)
    dense_choice_entries = sum(
        np.asarray(choice.rows.active).size
        for group in basis.event_groups + basis.obstacle_groups
        for choice in group
    )
    assert prepared.literal_active.shape[0] < dense_choice_entries
    assert len(jax.tree_util.tree_leaves(prepared)) == 10


def test_prepared_state_normalization_matches_explicit_singletons():
    task = make_prepared_witness_task()
    base = make_base(task.horizon, task.dt)
    model = build_event_domain_model(task, base=base)
    basis = compile_witness_probe_basis(base, task)
    prepared = prepare_witness_rows(basis, model)
    assignments = (
        EventAssignment("first", 1, 0),
        EventAssignment("second", 3, 0),
    )
    obstacles = (
        ObstacleFaceAssignment("box", 2, int(ObstacleFace.ABOVE)),
    )
    masks = list(model.full_masks)
    for group_index, options in enumerate(model.options):
        selected = next(
            (
                option_index
                for option_index, option in enumerate(options)
                if option in assignments or option in obstacles
            ),
            None,
        )
        if selected is not None:
            masks[group_index] = 1 << selected
    state = PartialAssignment(tuple(masks))

    from_state = normalize_witness_state_selection(
        task,
        prepared,
        model,
        state,
        probe_id=17,
    )
    explicit = normalize_witness_selection(
        task,
        prepared,
        assignments,
        obstacles,
        probe_id=17,
    )

    np.testing.assert_array_equal(from_state.option_indices, explicit.option_indices)
    assert int(from_state.probe_id) == 17
    assert isinstance(from_state.option_indices, np.ndarray)
    assert not from_state.option_indices.flags.writeable


def test_prepared_witness_validation_fails_closed_on_inconsistent_inputs():
    task = make_prepared_witness_task()
    base = make_base(task.horizon, task.dt)
    model = build_event_domain_model(task, base=base)
    basis = compile_witness_probe_basis(base, task)
    prepared = prepare_witness_rows(basis, model)

    with pytest.raises(ValueError, match="cannot be completed under precedence"):
        normalize_witness_selection(
            task,
            prepared,
            (
                EventAssignment("first", 2, 0),
                EventAssignment("second", 2, 0),
            ),
            probe_id=0,
        )
    with pytest.raises(ValueError, match="invalid option mask"):
        normalize_witness_state_selection(
            task,
            prepared,
            model,
            PartialAssignment((0,) + model.full_masks[1:]),
            probe_id=0,
        )

    reordered_options = list(model.options)
    reordered_options[0] = tuple(reversed(reordered_options[0]))
    mismatched_model = replace(model, options=tuple(reordered_options))
    with pytest.raises(ValueError, match="option order"):
        prepare_witness_rows(basis, mismatched_model)

    mandatory_position = tuple(
        int(value) for value in np.argwhere(np.asarray(basis.mandatory_rows.active))[0]
    )
    first_choice = basis.event_groups[0][0]
    overlapping_active = np.asarray(first_choice.rows.active).copy()
    overlapping_active[mandatory_position] = True
    overlapping_choice = replace(
        first_choice,
        rows=replace(first_choice.rows, active=overlapping_active),
    )
    overlapping_groups = (
        (overlapping_choice,) + basis.event_groups[0][1:],
    ) + basis.event_groups[1:]
    overlapping_basis = replace(basis, event_groups=overlapping_groups)
    with pytest.raises(ValueError, match="mandatory and literal rows overlap"):
        prepare_witness_rows(overlapping_basis, model)

    valid = normalize_witness_selection(
        task,
        prepared,
        (EventAssignment("first", 1, 0),),
        probe_id=3,
    )
    invalid_indices = np.array(valid.option_indices, copy=True)
    invalid_indices[0] = prepared.group_sizes[0]
    invalid = replace(valid, option_indices=invalid_indices)
    with pytest.raises(ValueError, match="invalid option index"):
        stack_witness_node_selections(prepared, (invalid,))

    manually_batched = WitnessNodeSelection(
        option_indices=invalid_indices[None, :],
        probe_id=np.asarray((3,), dtype=np.int32),
    )
    with pytest.raises(ValueError, match="invalid option index"):
        assemble_witness_rows_batch(prepared, manually_batched)


def test_prepared_witness_batch_handles_mandatory_only_tasks():
    task = EventGraphTask(
        name="prepared-mandatory-only",
        horizon=2,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(),
        control_limit=(2.0, 2.0),
    )
    base = make_base(task.horizon, task.dt)
    model = build_event_domain_model(task, base=base)
    basis = compile_witness_probe_basis(base, task)
    prepared = prepare_witness_rows(basis, model)
    selections = stack_witness_node_selections(
        prepared,
        tuple(
            normalize_witness_selection(task, prepared, (), probe_id=probe_id)
            for probe_id in (4, 9)
        )
    )

    actual = assemble_witness_rows_batch(prepared, selections)

    for lane, probe_id in enumerate((4, 9)):
        expected = compile_witness_probe(
            task,
            basis,
            (),
            probe_id=probe_id,
        ).rows
        _assert_node_rows_lane_bytes_equal(actual, lane, expected)
