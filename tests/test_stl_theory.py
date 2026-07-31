from __future__ import annotations

from dataclasses import replace
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np

import primal_dual_ilqr.stl_theory as theory_module
from primal_dual_ilqr.maps_rss import BaseQP
from primal_dual_ilqr.stl_event_graph import (
    AtomicStrongUntil,
    EventGraphSchedule,
    EventGraphTask,
    LinearPredicate,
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
from primal_dual_ilqr.stl_theory import (
    DomainProbe,
    PartialAssignment,
    build_event_domain_model,
    branch_domain,
    partition_domain,
    propagate_domains,
    root_assignment,
    restrict_initial_obstacle_domains,
    restrict_reachable_domains,
    singleton_assignments,
    singleton_obstacle_assignments,
)


jax.config.update("jax_enable_x64", True)


def make_base(horizon: int, dt: float = 0.2) -> BaseQP:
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
        Q=jnp.tile(jnp.eye(4, dtype=jnp.float64)[None], (horizon + 1, 1, 1)),
        q=jnp.zeros((horizon + 1, 4), dtype=jnp.float64),
        R=jnp.tile((0.2 * jnp.eye(2, dtype=jnp.float64))[None], (horizon, 1, 1)),
        r=jnp.zeros((horizon, 2), dtype=jnp.float64),
        M=jnp.zeros((horizon, 4, 2), dtype=jnp.float64),
        A=jnp.tile(A_stage[None], (horizon, 1, 1)),
        B=jnp.tile(B_stage[None], (horizon, 1, 1)),
        c=jnp.zeros((horizon + 1, 4), dtype=jnp.float64),
    )


def make_domain_task() -> EventGraphTask:
    a0 = box_predicate("a0", (-1.0, 0.0), (0.1, 0.1))
    a1 = box_predicate("a1", (-0.8, 0.0), (0.1, 0.1))
    b = box_predicate("b", (0.5, 0.0), (0.1, 0.1))
    return EventGraphTask(
        name="domain",
        horizon=4,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(
            TemporalEvent("a", (0, 2), 1, (a0, a1)),
            TemporalEvent("b", (1, 4), 1, (b,)),
        ),
        precedence=(Precedence("a", "b", min_gap=1),),
    )


def completion_set(model, masks):
    completions = set()
    option_indices = [
        tuple(index for index in range(len(options)) if mask & (1 << index))
        for mask, options in zip(masks, model.options)
    ]
    for candidate in product(*option_indices):
        valid = True
        for edge in model.edges:
            if not edge.before_to_after[candidate[edge.before_index]] & (
                1 << candidate[edge.after_index]
            ):
                valid = False
                break
        if valid:
            completions.add(candidate)
    return completions


def test_domain_propagation_matches_cartesian_oracle_for_every_subdomain():
    model = build_event_domain_model(make_domain_task())
    submasks = [range(1, full_mask + 1) for full_mask in model.full_masks]
    for masks in product(*submasks):
        expected = completion_set(model, masks)
        result = propagate_domains(model, PartialAssignment(tuple(masks)))
        actual = completion_set(model, result.state.allowed_masks)
        assert actual == expected
        assert result.conflict == (not expected)
        if result.conflict:
            continue
        for event_index, mask in enumerate(result.state.allowed_masks):
            for option_index in range(len(model.options[event_index])):
                if mask & (1 << option_index):
                    assert any(
                        item[event_index] == option_index for item in actual
                    )


def test_domain_partition_is_disjoint_and_complete():
    model = build_event_domain_model(make_domain_task())
    root = propagate_domains(model, root_assignment(model)).state
    left_probe, right_probe = partition_domain(model, root, event_index=0)
    left = propagate_domains(model, root, left_probe).state
    right = propagate_domains(model, root, right_probe).state

    parent_completions = completion_set(model, root.allowed_masks)
    left_completions = completion_set(model, left.allowed_masks)
    right_completions = completion_set(model, right.allowed_masks)
    assert left_completions.isdisjoint(right_completions)
    assert left_completions | right_completions == parent_completions


def test_categorical_domain_branch_is_disjoint_and_complete():
    model = build_event_domain_model(make_domain_task())
    root = propagate_domains(model, root_assignment(model)).state
    children = tuple(
        propagate_domains(model, root, probe).state
        for probe in branch_domain(model, root, group_index=0)
    )
    completion_sets = tuple(
        completion_set(model, child.allowed_masks) for child in children
    )

    assert set().union(*completion_sets) == completion_set(
        model,
        root.allowed_masks,
    )
    for left_index, left in enumerate(completion_sets):
        for right in completion_sets[left_index + 1:]:
            assert left.isdisjoint(right)


def make_until_task() -> EventGraphTask:
    workspace = box_predicate("workspace", (0.0, 0.0), (5.0, 2.0))
    guard = box_predicate("approach", (-1.0, 0.0), (2.0, 1.0))
    gate_left = box_predicate("gate-left", (-0.5, 0.0), (0.1, 0.1))
    gate_right = box_predicate("gate-right", (0.0, 0.0), (0.1, 0.1))
    delivery = box_predicate("delivery", (1.0, 0.0), (0.1, 0.1))
    return EventGraphTask(
        name="probe-until",
        horizon=5,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(
            TemporalEvent("gate", (2, 3), 1, (gate_left, gate_right)),
            TemporalEvent("delivery", (4, 5), 1, (delivery,)),
        ),
        precedence=(Precedence("gate", "delivery"),),
        always=(workspace,),
        strong_until=(AtomicStrongUntil(guard, "gate", start=0),),
        control_limit=(4.0, 4.0),
        velocity_limit=(4.0, 4.0),
    )


def assert_rows_are_subset(partial, full):
    active = np.asarray(partial.active, dtype=bool)
    assert np.all(~active | np.asarray(full.active, dtype=bool))
    np.testing.assert_allclose(np.asarray(partial.C)[active], np.asarray(full.C)[active])
    np.testing.assert_allclose(np.asarray(partial.D)[active], np.asarray(full.D)[active])
    np.testing.assert_allclose(np.asarray(partial.lb)[active], np.asarray(full.lb)[active])
    np.testing.assert_allclose(np.asarray(partial.ub)[active], np.asarray(full.ub)[active])


def test_witness_probe_rows_are_relaxations_and_leaf_matches_schedule():
    task = make_until_task()
    base = make_base(task.horizon)
    basis = compile_witness_probe_basis(base, task)
    model = build_event_domain_model(task)

    assert sum(len(group) for group in basis.event_groups) == sum(
        len(options) for options in model.options
    )
    root_probe = compile_witness_probe(task, basis, (), probe_id=91)
    np.testing.assert_array_equal(root_probe.rows.active, basis.mandatory_rows.active)

    schedules = tuple(iter_event_assignments(task))
    chosen_gate = schedules[0][0]
    partial = compile_witness_probe(task, basis, (chosen_gate,), probe_id=92)
    matching = tuple(
        assignments
        for assignments in schedules
        if assignments[0] == chosen_gate
    )
    assert matching
    for schedule_id, assignments in enumerate(matching):
        full = compile_schedule(
            base,
            task,
            EventGraphSchedule(schedule_id, assignments, 0, ()),
        )
        assert_rows_are_subset(partial.rows, full.rows)

    for schedule_id, assignments in enumerate(schedules):
        leaf_probe = compile_witness_probe(
            task,
            basis,
            assignments,
            probe_id=schedule_id,
        )
        full = compile_schedule(
            base,
            task,
            EventGraphSchedule(schedule_id, assignments, 0, ()),
        )
        np.testing.assert_array_equal(leaf_probe.rows.active, full.rows.active)
        np.testing.assert_allclose(leaf_probe.rows.C, full.rows.C)
        np.testing.assert_allclose(leaf_probe.rows.D, full.rows.D)
        np.testing.assert_allclose(leaf_probe.rows.lb, full.rows.lb)
        np.testing.assert_allclose(leaf_probe.rows.ub, full.rows.ub)


def test_propagated_singletons_compile_without_unresolved_rows():
    task = make_domain_task()
    base = make_base(task.horizon)
    basis = compile_witness_probe_basis(base, task)
    model = build_event_domain_model(task)
    first_option = DomainProbe(0, 1)
    result = propagate_domains(model, root_assignment(model), first_option)
    assert not result.conflict
    assignments = singleton_assignments(model, result.state)
    probe = compile_witness_probe(task, basis, assignments, probe_id=4)
    assert tuple(item.event_name for item in assignments) == tuple(
        model.event_order[index]
        for index, mask in enumerate(result.state.allowed_masks)
        if mask.bit_count() == 1
    )
    assert np.any(np.asarray(probe.rows.active))


def test_sampled_obstacle_domains_and_partial_rows_cover_every_completion():
    horizon = 1
    task = EventGraphTask(
        name="sampled-obstacle-domain",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(),
        obstacles=(
            static_box_obstacle(
                "box",
                (0.0, 0.0),
                (0.5, 0.4),
                horizon=horizon,
                margin=0.1,
            ),
        ),
    )
    base = make_base(horizon)
    model = build_event_domain_model(task)
    basis = compile_witness_probe_basis(base, task)

    assert model.event_group_count == 0
    assert model.group_names == ("obstacle:box:0", "obstacle:box:1")
    assert model.full_masks == (0b1111, 0b1111)
    assert len(basis.obstacle_groups) == 2

    restricted = restrict_initial_obstacle_domains(
        model,
        task,
        root_assignment(model),
        np.asarray([-2.0, 0.0, 0.0, 0.0]),
    )
    assert restricted.allowed_masks == (1 << int(ObstacleFace.LEFT), 0b1111)

    partial_state = propagate_domains(
        model,
        root_assignment(model),
        DomainProbe(0, 1 << int(ObstacleFace.LEFT)),
    ).state
    obstacle_literals = singleton_obstacle_assignments(model, partial_state)
    assert obstacle_literals == (
        ObstacleFaceAssignment("box", 0, int(ObstacleFace.LEFT)),
    )
    partial = compile_witness_probe(
        task,
        basis,
        (),
        obstacle_literals,
        probe_id=1,
    )

    for terminal_face in ObstacleFace:
        full = compile_witness_probe(
            task,
            basis,
            (),
            obstacle_literals
            + (ObstacleFaceAssignment("box", 1, int(terminal_face)),),
            probe_id=2 + int(terminal_face),
        )
        assert_rows_are_subset(partial.rows, full.rows)

    row = basis.row_keys.index("obstacle:box:segment")
    assert bool(np.asarray(partial.rows.active)[0, row])
    assert np.asarray(partial.rows.ub)[0, row] == -0.6


def test_obstacle_transition_support_removes_unreachable_opposite_face():
    horizon = 1
    task = EventGraphTask(
        name="obstacle-transition-support",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(),
        obstacles=(
            static_box_obstacle(
                "box",
                (0.0, 0.0),
                (0.5, 0.5),
                horizon=horizon,
                margin=0.1,
            ),
        ),
        control_limit=(0.1, 0.1),
        velocity_limit=(0.1, 0.1),
    )
    base = make_base(horizon, dt=task.dt)
    model = build_event_domain_model(task, base=base)
    initial = restrict_initial_obstacle_domains(
        model,
        task,
        root_assignment(model),
        np.asarray([-2.0, 0.0, 0.0, 0.0]),
    )
    propagated = propagate_domains(model, initial)

    assert not propagated.conflict
    assert propagated.state.allowed_masks[0] == 1 << int(ObstacleFace.LEFT)
    assert not (
        propagated.state.allowed_masks[1] & (1 << int(ObstacleFace.RIGHT))
    )


def test_obstacle_option_consistency_is_identity_after_support_fixpoint(
    monkeypatch,
):
    horizon = 1
    task = EventGraphTask(
        name="obstacle-option-consistency",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(),
        obstacles=(
            static_box_obstacle(
                "box",
                (0.0, 0.0),
                (0.5, 0.5),
                horizon=horizon,
                margin=0.1,
            ),
        ),
        control_limit=(0.1, 0.1),
        velocity_limit=(0.1, 0.1),
    )
    base = make_base(horizon, dt=task.dt)
    model = build_event_domain_model(task, base=base)
    initial = restrict_initial_obstacle_domains(
        model,
        task,
        root_assignment(model),
        np.asarray([-2.0, 0.0, 0.0, 0.0]),
    )
    original_earliest = theory_module._earliest_completion
    earliest_calls = 0

    def counted_earliest(model, masks):
        nonlocal earliest_calls
        earliest_calls += 1
        return original_earliest(model, masks)

    monkeypatch.setattr(
        theory_module,
        "_earliest_completion",
        counted_earliest,
    )
    propagated = propagate_domains(model, initial)

    legacy_masks = list(initial.allowed_masks)
    theory_module._arc_fixpoint(model, legacy_masks)
    if original_earliest(model, legacy_masks) is None:
        legacy_masks[0] = 0
    else:
        for group_index, mask in enumerate(tuple(legacy_masks)):
            kept = 0
            for option_index in theory_module._iter_indices(mask):
                trial = list(legacy_masks)
                trial[group_index] = 1 << option_index
                if original_earliest(model, trial) is not None:
                    kept |= 1 << option_index
            legacy_masks[group_index] = kept
    legacy_removed = tuple(
        (group_index, option_index)
        for group_index, (old_mask, new_mask) in enumerate(
            zip(initial.allowed_masks, legacy_masks)
        )
        for option_index in theory_module._iter_indices(old_mask & ~new_mask)
    )

    assert model.event_group_count == 0
    assert model.edges
    assert all(
        edge.before_index >= model.event_group_count
        and edge.after_index >= model.event_group_count
        for edge in model.edges
    )
    assert legacy_masks[1].bit_count() > 1
    assert not legacy_masks[1] & (1 << int(ObstacleFace.RIGHT))
    assert propagated.state.allowed_masks == tuple(legacy_masks)
    assert propagated.removed == legacy_removed
    assert propagated.conflict == (not all(legacy_masks))
    assert earliest_calls == 1


def test_obstacle_transition_support_requires_exact_dynamics_match():
    horizon = 1
    dt = 1.0
    perturbation = 5e-11
    half_x = 0.5 * (1.0 + 1e-11)
    task = EventGraphTask(
        name="perturbed-obstacle-transition",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=dt,
        events=(),
        obstacles=(
            static_box_obstacle(
                "box",
                (0.0, 0.0),
                (half_x, 0.5),
                horizon=horizon,
                margin=0.0,
            ),
        ),
        control_limit=(1e-12, 1e-12),
        velocity_limit=(1.0, 1.0),
    )
    base = make_base(horizon, dt=dt)
    base = replace(
        base,
        A=base.A.at[:, 0, 2].set(dt + perturbation),
    )
    model = build_event_domain_model(task, base=base)
    initial = restrict_initial_obstacle_domains(
        model,
        task,
        root_assignment(model),
        np.asarray([-half_x, 0.0, 1.0, 0.0]),
    )
    propagated = propagate_domains(model, initial)

    assert not propagated.conflict
    assert propagated.state.allowed_masks[0] == 1 << int(ObstacleFace.LEFT)
    assert propagated.state.allowed_masks[1] == model.full_masks[1]


def test_reachable_box_filter_removes_impossible_event_literal():
    horizon = 2
    task = EventGraphTask(
        name="reachable-event-filter",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(
            TemporalEvent(
                "target",
                (1, 1),
                1,
                (
                    box_predicate("unreachable", (10.0, 0.0), (0.1, 0.1)),
                    box_predicate("reachable", (0.0, 0.0), (0.1, 0.1)),
                ),
            ),
        ),
        control_limit=(0.1, 0.1),
        velocity_limit=(0.2, 0.2),
    )
    base = make_base(horizon, dt=task.dt)
    model = build_event_domain_model(task, base=base)
    restricted = restrict_reachable_domains(
        model,
        task,
        root_assignment(model),
        base,
    )

    remaining = tuple(
        option
        for option_index, option in enumerate(model.options[0])
        if restricted.allowed_masks[0] & (1 << option_index)
    )
    assert len(remaining) == 1
    assert remaining[0].alternative == 1


def test_reachable_box_filter_uses_stored_perturbed_dynamics():
    horizon = 1
    dt = 1.0
    perturbation = 5e-11
    target_x = dt + perturbation
    task = EventGraphTask(
        name="perturbed-reachable-event-filter",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=dt,
        events=(
            TemporalEvent(
                "target",
                (1, 1),
                1,
                (box_predicate("narrow", (target_x, 0.0), (1e-13, 0.1)),),
            ),
        ),
        control_limit=(1e-12, 1e-12),
    )
    base = make_base(horizon, dt=dt)
    base = replace(
        base,
        A=base.A.at[:, 0, 2].set(dt + perturbation),
        c=base.c.at[0].set(jnp.asarray([0.0, 0.0, 1.0, 0.0])),
    )
    model = build_event_domain_model(task, base=base)
    root = root_assignment(model)

    assert restrict_reachable_domains(model, task, root, base) == root


def test_reachable_box_filter_rounds_outward_at_reachable_boundary():
    horizon = 3
    dt = 0.7110030716917313
    base = make_base(horizon, dt=dt)
    analytic_upper = 0.5 * (horizon * dt) ** 2
    threshold = float(np.nextafter(analytic_upper, np.inf))
    predicate = LinearPredicate(
        "reachable-boundary",
        ((1.0, 0.0, 0.0, 0.0),),
        (threshold,),
        (np.inf,),
    )
    task = EventGraphTask(
        name="outward-reachable-event-filter",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=dt,
        events=(TemporalEvent("target", (horizon, horizon), 1, (predicate,)),),
        control_limit=(1.0, 1.0),
    )
    state = np.zeros((horizon + 1, task.state_dim), dtype=np.float64)
    control = np.ones((horizon, task.control_dim), dtype=np.float64)
    for knot in range(horizon):
        state[knot + 1] = (
            np.asarray(base.A[knot]) @ state[knot]
            + np.asarray(base.B[knot]) @ control[knot]
            + np.asarray(base.c[knot + 1])
        )
    assert state[-1, 0] >= threshold

    model = build_event_domain_model(task, base=base)
    root = root_assignment(model)
    restricted = restrict_reachable_domains(model, task, root, base)

    assert restricted == root


def test_event_pair_reachability_removes_only_unsupported_target_option():
    horizon = 2
    task = EventGraphTask(
        name="event-pair-reachability",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "start",
                (0, 0),
                1,
                (box_predicate("start-box", (0.0, 0.0), (0.01, 0.01)),),
            ),
            TemporalEvent(
                "finish",
                (1, 1),
                1,
                (
                    box_predicate("far", (10.0, 0.0), (0.01, 0.01)),
                    box_predicate("near", (0.0, 0.0), (0.01, 0.01)),
                ),
            ),
        ),
        control_limit=(0.1, 0.1),
        velocity_limit=(0.1, 0.1),
    )
    base = make_base(horizon, dt=task.dt)
    unrestricted = build_event_domain_model(task, base=base)
    supported = build_event_domain_model(
        task,
        base=base,
        event_reachability=True,
    )

    unrestricted_root = propagate_domains(
        unrestricted,
        root_assignment(unrestricted),
    )
    supported_root = propagate_domains(
        supported,
        root_assignment(supported),
    )
    finish_index = supported.event_order.index("finish")
    remaining = tuple(
        option
        for option_index, option in enumerate(supported.options[finish_index])
        if supported_root.state.allowed_masks[finish_index] & (1 << option_index)
    )

    assert unrestricted_root.state.allowed_masks[finish_index].bit_count() == 2
    assert not supported_root.conflict
    assert len(remaining) == 1
    assert remaining[0].alternative == 1
    assert supported.event_reachability_edges == 1
    assert supported.event_reachability_incompatibilities == 1
