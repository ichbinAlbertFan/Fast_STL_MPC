from __future__ import annotations

import itertools
import math

import jax.numpy as jnp
import numpy as np
import pytest

from primal_dual_ilqr.stl_segment_bound import (
    _factor_tables,
    _free_start_segment_base,
    _pad_segment_problem,
    _path_class_ids,
    _segment_control_strong_convexity,
    _star_path_class_ids,
    _star_subset_dynamic_program,
    _tracking_stage_offsets,
    _two_best_chain_dynamic_program,
    analytic_segment_lower_bound,
    build_segment_catalog,
    build_star_subset_catalog,
    event_star_subset_structure,
    prepare_segment_bound_table,
)
from experiments.maps_rss_mvp import make_double_integrator_base
from primal_dual_ilqr.maps_rss import (
    MapsConfig,
    initialize_maps_state,
    quadratic_objective,
)
from primal_dual_ilqr.osqp_reference import solve_osqp_node
from primal_dual_ilqr.stl_event_graph import (
    EventAssignment,
    EventGraphSchedule,
    EventGraphTask,
    Precedence,
    TemporalEvent,
    box_predicate,
    compile_witness_probe,
    compile_witness_probe_basis,
    compile_schedule,
)
from primal_dual_ilqr.stl_theory import (
    PartialAssignment,
    build_event_domain_model,
    propagate_domains,
    root_assignment,
)
from primal_dual_ilqr.stl_theory_solver import _event_transition_chain
from primal_dual_ilqr.stl_parametric_lqr_bound import (
    build_parametric_segment_bounds,
)
from primal_dual_ilqr.stl_velocity_message_bound import (
    chain_velocity_message_bound,
    star_velocity_message_bound,
)


def _two_event_task(
    *,
    horizon: int,
    first_window: tuple[int, int],
    second_window: tuple[int, int],
) -> EventGraphTask:
    return EventGraphTask(
        name="segment-test",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(
            TemporalEvent(
                "first",
                first_window,
                1,
                (box_predicate("first-box", (-0.7, 0.0), (0.5, 0.8)),),
            ),
            TemporalEvent(
                "second",
                second_window,
                1,
                (box_predicate("second-box", (0.0, 0.0), (1.0, 0.8)),),
            ),
        ),
        precedence=(Precedence("first", "second"),),
        control_limit=(4.0, 4.0),
        velocity_limit=(3.0, 3.0),
    )


def test_free_start_virtual_stage_preserves_dynamics_and_raw_objective() -> None:
    base = make_double_integrator_base(
        6,
        initial_state=(-1.0, 0.0, 0.0, 0.0),
        goal_state=(1.0, 0.0, 0.0, 0.0),
    )
    begin, end = 1, 4
    local = _free_start_segment_base(
        base,
        begin,
        end,
        include_terminal_state=False,
    )
    physical_initial = np.asarray([-0.4, 0.2, 0.3, -0.1])
    physical_controls = np.asarray(
        [[0.2, -0.1], [0.0, 0.3], [-0.15, 0.05]],
        dtype=np.float64,
    )
    augmented_controls = np.zeros(
        (end - begin + 1, 4 + 2),
        dtype=np.float64,
    )
    augmented_controls[0, :4] = physical_initial
    augmented_controls[1:, 4:] = physical_controls
    state = initialize_maps_state(
        local,
        # initialize_maps_state accepts a horizon-length control sequence.
        rows=_empty_rows(local),
        u=jnp.asarray(augmented_controls),
    )

    physical_states = [physical_initial]
    for local_stage, original_stage in enumerate(range(begin, end)):
        physical_states.append(
            np.asarray(base.A[original_stage]) @ physical_states[-1]
            + np.asarray(base.B[original_stage]) @ physical_controls[local_stage]
            + np.asarray(base.c[original_stage + 1])
        )
    physical_states = np.asarray(physical_states)
    np.testing.assert_allclose(np.asarray(state.x)[1:], physical_states, atol=1e-12)

    expected = 0.0
    for local_stage, original_stage in enumerate(range(begin, end)):
        x = physical_states[local_stage]
        u = physical_controls[local_stage]
        expected += (
            0.5 * x @ np.asarray(base.Q[original_stage]) @ x
            + np.asarray(base.q[original_stage]) @ x
            + 0.5 * u @ np.asarray(base.R[original_stage]) @ u
            + np.asarray(base.r[original_stage]) @ u
            + x @ np.asarray(base.M[original_stage]) @ u
        )
    actual = float(quadratic_objective(local, state.x, state.u))
    assert actual == pytest.approx(expected, abs=1e-11)
    assert _segment_control_strong_convexity(local) > 0.0

    padded, padded_rows = _pad_segment_problem(
        local,
        _empty_rows(local),
        bucket_size=8,
    )
    padded_controls = np.zeros((8, 6), dtype=np.float64)
    padded_controls[: augmented_controls.shape[0]] = augmented_controls
    padded_state = initialize_maps_state(
        padded,
        rows=padded_rows,
        u=jnp.asarray(padded_controls),
    )
    np.testing.assert_allclose(
        np.asarray(padded_state.x)[: local.A.shape[0] + 1],
        np.asarray(state.x),
        atol=1e-12,
    )
    assert float(
        quadratic_objective(padded, padded_state.x, padded_state.u)
    ) == pytest.approx(actual, abs=1e-11)


def _empty_rows(base):
    horizon = base.A.shape[0]
    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    from primal_dual_ilqr.maps_rss import NodeRows

    return NodeRows(
        C=jnp.zeros((horizon + 1, 1, nx), dtype=base.Q.dtype),
        D=jnp.zeros((horizon + 1, 1, nu), dtype=base.Q.dtype),
        lb=jnp.full((horizon + 1, 1), -jnp.inf, dtype=base.Q.dtype),
        ub=jnp.full((horizon + 1, 1), jnp.inf, dtype=base.Q.dtype),
        active=jnp.zeros((horizon + 1, 1), dtype=bool),
        schedule_id=jnp.asarray(0, dtype=jnp.int32),
    )


def test_relative_duration_catalog_compresses_lti_pairs() -> None:
    task = _two_event_task(
        horizon=8,
        first_window=(1, 3),
        second_window=(4, 6),
    )
    goal = np.asarray((1.0, 0.0, 0.0, 0.0))
    base = make_double_integrator_base(
        8,
        initial_state=(-1.0, 0.0, 0.0, 0.0),
        goal_state=goal,
    )
    model = build_event_domain_model(task)
    state = propagate_domains(model, root_assignment(model)).state
    chain = _event_transition_chain(task, model)
    offsets = _tracking_stage_offsets(base, goal)
    problems, _, factor_maps = build_segment_catalog(
        task,
        base,
        model,
        state,
        chain,
        offsets,
        duration_bucket_size=4,
    )

    assert factor_maps.raw_factor_count == 15
    assert factor_maps.raw_transition_pair_count == 9
    assert len(problems) == 11
    transition_classes = {
        class_id
        for table in factor_maps.transitions
        for class_id in table.values()
        if class_id is not None
    }
    assert len(transition_classes) == 5


def test_zero_witness_start_factor_is_a_verified_zero_relaxation() -> None:
    task = _two_event_task(
        horizon=6,
        first_window=(0, 0),
        second_window=(3, 3),
    )
    goal = np.asarray((1.0, 0.0, 0.0, 0.0))
    base = make_double_integrator_base(
        6,
        initial_state=(-1.0, 0.0, 0.0, 0.0),
        goal_state=goal,
    )
    model = build_event_domain_model(task)
    state = propagate_domains(model, root_assignment(model)).state
    problems, _, factor_maps = build_segment_catalog(
        task,
        base,
        model,
        state,
        _event_transition_chain(task, model),
        _tracking_stage_offsets(base, goal),
        duration_bucket_size=4,
    )

    class_id = factor_maps.start[0]
    problem = problems[class_id]
    assert problem.kind == "start"
    assert problem.duration == 0
    assert problem.predicate_stages == ()
    assert problem.offset == 0.0
    result, _ = solve_osqp_node(problem.base, problem.rows)
    assert float(result.objective) == pytest.approx(0.0, abs=1e-12)

    parametric = build_parametric_segment_bounds(problems)
    assert parametric.bounds[class_id] == 0.0
    assert np.all(parametric.row_multipliers[class_id] == 0.0)


def test_lazy_table_activates_only_unseen_critical_classes() -> None:
    task = _two_event_task(
        horizon=8,
        first_window=(1, 3),
        second_window=(4, 6),
    )
    base = make_double_integrator_base(
        8,
        initial_state=(-1.0, 0.0, 0.0, 0.0),
        goal_state=(1.0, 0.0, 0.0, 0.0),
    )
    model = build_event_domain_model(task)
    state = propagate_domains(model, root_assignment(model)).state
    table = prepare_segment_bound_table(
        task,
        base,
        model,
        state,
        MapsConfig(max_iterations=100),
        rho=1.0,
        cheap_iterations=50,
        refine_iterations=100,
        refine_rounds=0,
        batch_size=4,
        certificate_warmup=4,
        certificate_frequency=2,
        eps_infeas=1e-7,
        duration_bucket_size=4,
        lazy=True,
        lazy_activation_rounds=1,
        lazy_max_classes=3,
    )

    assert table.lazy is True
    assert len(table.problems) == 11
    assert len(table.activated_classes) == 3
    assert table.analytic_class_count == len(table.problems) - 3
    for class_id, problem in table.problems.items():
        exact, _ = solve_osqp_node(problem.base, problem.rows)
        exact_value = float(exact.objective) + problem.offset
        assert table.bounds[class_id] <= exact_value + 1e-8
    before = table.evaluate(state).full_lower_bound
    already_activated = frozenset(table.activated_classes)
    record = table.activate_states((state,), max_new_classes=3)
    if record is not None:
        assert not already_activated.intersection(record["critical_classes"])
        assert table.evaluate(state).full_lower_bound >= before - 1e-10
    assert len(table.activated_classes) < len(table.problems)


def test_parametric_table_verifies_all_boundary_value_classes() -> None:
    task = _two_event_task(
        horizon=8,
        first_window=(1, 3),
        second_window=(4, 6),
    )
    base = make_double_integrator_base(
        8,
        initial_state=(-1.0, 0.0, 0.0, 0.0),
        goal_state=(1.0, 0.0, 0.0, 0.0),
    )
    model = build_event_domain_model(task)
    state = propagate_domains(model, root_assignment(model)).state
    table = prepare_segment_bound_table(
        task,
        base,
        model,
        state,
        MapsConfig(max_iterations=100),
        rho=1.0,
        cheap_iterations=50,
        refine_iterations=100,
        refine_rounds=1,
        batch_size=4,
        certificate_warmup=4,
        certificate_frequency=2,
        eps_infeas=1e-7,
        duration_bucket_size=4,
        parametric=True,
    )

    assert table.parametric is True
    assert table.verified_class_count == len(table.problems)
    assert table.refinement_records
    root_refinement = table.refinement_records[0]
    assert root_refinement["bound_after"] >= (
        root_refinement["bound_before"] - 1e-10
    )
    assert table.activated_classes == table.refined_classes
    for class_id, problem in table.problems.items():
        exact, _ = solve_osqp_node(problem.base, problem.rows)
        exact_value = float(exact.objective) + problem.offset
        assert table.bounds[class_id] <= exact_value + 1e-8
    warm = table.measure_warm_numeric(state)
    assert warm["parametric_build_seconds"] > 0.0
    assert warm["parametric_verification_seconds"] > 0.0
    assert warm["analytic_class_lanes"] == len(table.problems)
    assert warm["cheap_class_lanes"] == 0
    assert warm["refined_class_lanes"] == len(table.refined_classes)

    root_path = table.evaluate(state).path
    first_group = table.factor_maps.chain[0]
    alternatives = tuple(
        option
        for option in range(state.allowed_masks[first_group].bit_length())
        if (
            state.allowed_masks[first_group] & (1 << option)
            and option != root_path[0]
        )
    )
    assert alternatives
    restricted_masks = list(state.allowed_masks)
    restricted_masks[first_group] = 1 << alternatives[0]
    restricted = PartialAssignment(tuple(restricted_masks))
    refined_before = set(table.refined_classes)
    frontier_record = table.refine_states(
        (restricted, restricted),
        max_new_classes=3,
    )
    assert frontier_record is not None
    critical = frontier_record["critical_classes"]
    assert len(critical) == len(set(critical))
    assert not refined_before.intersection(critical)
    assert all(
        after >= before - 1e-10
        for before, after in zip(
            frontier_record["bounds_before"],
            frontier_record["bounds_after"],
        )
    )


def test_two_best_chain_dp_matches_exhaustive_reference() -> None:
    domains = ((0, 1), (0, 1), (0, 1))
    start = {0: 1.0, 1: 2.0}
    transitions = (
        {(0, 0): 1.0, (0, 1): 5.0, (1, 0): 2.0, (1, 1): 1.0},
        {(0, 0): 4.0, (0, 1): 1.0, (1, 0): 1.0, (1, 1): 3.0},
    )
    terminal = {0: 2.0, 1: 0.5}
    best, path, second, margin = _two_best_chain_dynamic_program(
        domains,
        start,
        transitions,
        terminal,
    )
    exhaustive = sorted(
        (
            start[a] + transitions[0][a, b] + transitions[1][b, c] + terminal[c],
            (a, b, c),
        )
        for a in domains[0]
        for b in domains[1]
        for c in domains[2]
    )
    assert (best, path) == exhaustive[0]
    assert second == pytest.approx(exhaustive[1][0])
    assert margin == pytest.approx(exhaustive[1][0] - exhaustive[0][0])


def test_sum_of_segment_optima_is_below_full_leaf_optimum() -> None:
    task = _two_event_task(
        horizon=6,
        first_window=(2, 2),
        second_window=(4, 4),
    )
    goal = np.asarray((1.0, 0.0, 0.0, 0.0))
    base = make_double_integrator_base(
        6,
        initial_state=(-1.0, 0.0, 0.0, 0.0),
        goal_state=goal,
    )
    model = build_event_domain_model(task)
    state = propagate_domains(model, root_assignment(model)).state
    chain = _event_transition_chain(task, model)
    offsets = _tracking_stage_offsets(base, goal)
    problems, _, factor_maps = build_segment_catalog(
        task,
        base,
        model,
        state,
        chain,
        offsets,
        duration_bucket_size=4,
    )
    path = (0, 0)

    assignments = (
        EventAssignment("first", 2, 0),
        EventAssignment("second", 4, 0),
    )
    basis = compile_witness_probe_basis(base, task)
    full_rows = compile_witness_probe(
        task,
        basis,
        assignments,
        probe_id=0,
    ).rows
    full_result, _ = solve_osqp_node(base, full_rows)
    full_value = float(full_result.objective) + float(np.sum(offsets))
    assert math.isfinite(full_value)

    class_ids = _path_class_ids(path, factor_maps)
    segment_value = 0.0
    bounds = {}
    analytic_bounds = {}
    for class_id in class_ids:
        problem = problems[class_id]
        local_result, _ = solve_osqp_node(problem.base, problem.rows)
        value = float(local_result.objective) + problem.offset
        assert math.isfinite(value)
        analytic = analytic_segment_lower_bound(problem)
        assert 0.0 <= analytic <= value + 1e-8
        segment_value += value
        bounds[class_id] = value
        analytic_bounds[class_id] = analytic

    assert segment_value <= full_value + 1e-5
    assert len({round(value, 10) for value in analytic_bounds.values()}) > 1
    start, transitions, terminal = _factor_tables(factor_maps, bounds)
    dp_value, dp_path, _, _ = _two_best_chain_dynamic_program(
        ((0,), (0,)),
        start,
        transitions,
        terminal,
    )
    assert dp_path == path
    assert dp_value == pytest.approx(segment_value, abs=1e-6)
    assert sum(problems[class_id].offset for class_id in class_ids) == pytest.approx(
        float(np.sum(offsets)),
        abs=1e-12,
    )
    all_analytic = {
        class_id: analytic_segment_lower_bound(problem)
        for class_id, problem in problems.items()
    }
    analytic_start, analytic_transitions, analytic_terminal = _factor_tables(
        factor_maps,
        all_analytic,
    )
    scalar_analytic, _, _, _ = _two_best_chain_dynamic_program(
        tuple(
            tuple(
                option
                for option in range(state.allowed_masks[group].bit_length())
                if state.allowed_masks[group] & (1 << option)
            )
            for group in factor_maps.chain
        ),
        analytic_start,
        analytic_transitions,
        analytic_terminal,
    )
    message = chain_velocity_message_bound(
        task,
        base,
        model,
        state,
        factor_maps,
        problems,
        all_analytic,
        bins_per_axis=3,
    )
    assert message.full_lower_bound >= scalar_analytic - 1e-10
    assert message.full_lower_bound <= full_value + 1e-8
    parametric = build_parametric_segment_bounds(problems)
    for class_id, problem in problems.items():
        exact, _ = solve_osqp_node(problem.base, problem.rows)
        exact_value = float(exact.objective) + problem.offset
        assert parametric.bounds[class_id] <= exact_value + 1e-8
    parametric_tables = _factor_tables(factor_maps, parametric.bounds)
    parametric_bound = _two_best_chain_dynamic_program(
        tuple(
            tuple(
                option
                for option in range(state.allowed_masks[group].bit_length())
                if state.allowed_masks[group] & (1 << option)
            )
            for group in factor_maps.chain
        ),
        *parametric_tables,
    )[0]
    assert parametric_bound >= scalar_analytic - 1e-10
    assert parametric_bound <= full_value + 1e-8


def test_star_subset_dp_matches_orders_and_bounds_full_leaf() -> None:
    horizon = 6
    task = EventGraphTask(
        name="star-subset-test",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(
            TemporalEvent(
                "first",
                (1, 2),
                2,
                (box_predicate("first-box", (-0.85, 0.0), (0.3, 0.8)),),
            ),
            TemporalEvent(
                "second",
                (1, 2),
                2,
                (box_predicate("second-box", (-0.75, 0.0), (0.3, 0.8)),),
            ),
            TemporalEvent(
                "finish",
                (4, 4),
                1,
                (box_predicate("finish-box", (-0.45, 0.0), (0.3, 0.8)),),
            ),
        ),
        precedence=(
            Precedence("first", "finish"),
            Precedence("second", "finish"),
        ),
        control_limit=(4.0, 4.0),
        velocity_limit=(3.0, 3.0),
    )
    goal = np.asarray((0.0, 0.0, 0.0, 0.0))
    base = make_double_integrator_base(
        horizon,
        initial_state=(-1.0, 0.0, 0.0, 0.0),
        goal_state=goal,
    )
    model = build_event_domain_model(task)
    state = propagate_domains(model, root_assignment(model)).state
    obligations, finish = event_star_subset_structure(task, model)
    offsets = _tracking_stage_offsets(base, goal)
    problems, _, factor_maps = build_star_subset_catalog(
        task,
        base,
        model,
        state,
        obligations,
        finish,
        offsets,
        duration_bucket_size=2,
    )
    assert any(
        problem.kind == "transition" and len(problem.predicate_stages) >= 3
        for problem in problems.values()
    )

    bounds = {}
    analytic_bounds = {}
    for class_id, problem in problems.items():
        result, _ = solve_osqp_node(problem.base, problem.rows)
        bounds[class_id] = float(result.objective) + problem.offset
        analytic_bounds[class_id] = analytic_segment_lower_bound(problem)
        assert 0.0 <= analytic_bounds[class_id] <= bounds[class_id] + 1e-8
    assert any(value > 1e-8 for value in analytic_bounds.values())
    assert len({round(value, 10) for value in analytic_bounds.values()}) > 1

    best, path, second, margin = _star_subset_dynamic_program(
        state,
        factor_maps,
        bounds,
    )
    exhaustive = []
    domains = {
        group: tuple(
            option
            for option in range(state.allowed_masks[group].bit_length())
            if state.allowed_masks[group] & (1 << option)
        )
        for group in (*obligations, finish)
    }
    for order in itertools.permutations(obligations):
        for obligation_options in itertools.product(
            *(domains[group] for group in order)
        ):
            for finish_option in domains[finish]:
                candidate_path = tuple(zip(order, obligation_options)) + (
                    (finish, finish_option),
                )
                try:
                    class_ids = _star_path_class_ids(
                        candidate_path,
                        factor_maps,
                    )
                except ValueError:
                    continue
                value = sum(bounds[class_id] for class_id in class_ids)
                if not math.isfinite(value):
                    continue
                exhaustive.append((value, candidate_path))
                assert sum(
                    problems[class_id].offset for class_id in class_ids
                ) == pytest.approx(float(np.sum(offsets)), abs=1e-12)
    exhaustive.sort(key=lambda item: (item[0], item[1]))
    assert (best, path) == exhaustive[0]
    assert second == pytest.approx(exhaustive[1][0], abs=1e-9)
    assert margin == pytest.approx(second - best, abs=1e-12)

    selected = {
        model.event_order[group]: model.options[group][option]
        for group, option in path
    }
    assignments = tuple(selected[name] for name in model.event_order)
    compiled = compile_schedule(
        base,
        task,
        EventGraphSchedule(0, assignments, 0, ()),
    )
    full_result, _ = solve_osqp_node(base, compiled.rows)
    full_value = float(full_result.objective) + float(np.sum(offsets))
    assert best <= full_value + 1e-5
    scalar_analytic = _star_subset_dynamic_program(
        state,
        factor_maps,
        analytic_bounds,
    )[0]
    message = star_velocity_message_bound(
        task,
        base,
        model,
        state,
        factor_maps,
        problems,
        analytic_bounds,
        bins_per_axis=3,
    )
    assert message.full_lower_bound >= scalar_analytic - 1e-10
    assert message.full_lower_bound <= full_value + 1e-8
    parametric = build_parametric_segment_bounds(problems)
    for class_id in problems:
        assert parametric.bounds[class_id] <= bounds[class_id] + 1e-8
    parametric_bound = _star_subset_dynamic_program(
        state,
        factor_maps,
        parametric.bounds,
    )[0]
    assert parametric_bound >= scalar_analytic - 1e-10
    assert parametric_bound <= full_value + 1e-8
