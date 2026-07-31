from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from experiments.maps_rss_mvp import make_double_integrator_base
from primal_dual_ilqr.maps_rss import MapsConfig
from primal_dual_ilqr.osqp_reference import solve_osqp_node
from primal_dual_ilqr.stl_dag_subset_bound import (
    DAGSubsetFactorMaps,
    build_dag_subset_catalog,
    dag_path_class_ids,
    dag_subset_dynamic_program,
    event_dag_structure,
)
from primal_dual_ilqr.stl_event_graph import (
    EventGraphSchedule,
    EventGraphTask,
    Precedence,
    TemporalEvent,
    box_predicate,
    compile_schedule,
)
from primal_dual_ilqr.stl_parametric_lqr_bound import (
    build_parametric_segment_bounds,
)
from primal_dual_ilqr.stl_segment_bound import (
    _bits,
    _root_state,
    _tracking_stage_offsets,
    prepare_segment_bound_table,
)
from primal_dual_ilqr.stl_theory import (
    PartialAssignment,
    build_event_domain_model,
)


def _dag_task() -> EventGraphTask:
    return EventGraphTask(
        name="small-general-dag",
        horizon=8,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(
            TemporalEvent(
                "pickup",
                (1, 2),
                1,
                (box_predicate("pickup-box", (-0.8, 0.0), (0.25, 0.5)),),
            ),
            TemporalEvent(
                "inspect",
                (3, 4),
                1,
                (box_predicate("inspect-box", (-0.2, 0.0), (0.25, 0.5)),),
            ),
            TemporalEvent(
                "calibrate",
                (2, 4),
                1,
                (
                    box_predicate(
                        "calibrate-box",
                        (0.2, 0.0),
                        (0.25, 0.5),
                    ),
                ),
            ),
            TemporalEvent(
                "dropoff",
                (6, 6),
                1,
                (box_predicate("dropoff-box", (0.8, 0.0), (0.25, 0.5)),),
            ),
        ),
        precedence=(
            Precedence("pickup", "inspect"),
            Precedence("inspect", "dropoff"),
            Precedence("calibrate", "dropoff"),
        ),
        control_limit=(4.0, 4.0),
        velocity_limit=(3.0, 3.0),
    )


def _topological_orders(predecessor_masks: tuple[int, ...]):
    for order in itertools.permutations(range(len(predecessor_masks))):
        position = {group: index for index, group in enumerate(order)}
        if all(
            all(
                position[predecessor] < position[group]
                for predecessor in _bits(mask)
            )
            for group, mask in enumerate(predecessor_masks)
        ):
            yield order


def test_general_dag_subset_dp_matches_exhaustive_and_bounds_full_leaf() -> None:
    task = _dag_task()
    goal = np.asarray((1.0, 0.0, 0.0, 0.0))
    base = make_double_integrator_base(
        task.horizon,
        initial_state=(-1.0, 0.0, 0.0, 0.0),
        goal_state=goal,
    )
    model = build_event_domain_model(task)
    state = _root_state(task, base, model)
    events, predecessor_masks = event_dag_structure(task, model)
    offsets = _tracking_stage_offsets(base, goal)
    problems, _, factor_maps = build_dag_subset_catalog(
        task,
        base,
        model,
        state,
        events,
        predecessor_masks,
        offsets,
        duration_bucket_size=2,
    )

    synthetic_bounds = {
        class_id: 0.01 * (index + 1)
        for index, class_id in enumerate(sorted(problems))
    }
    exhaustive = []
    domains = {group: _bits(state.allowed_masks[group]) for group in events}
    for order in _topological_orders(predecessor_masks):
        for options in itertools.product(*(domains[group] for group in order)):
            path = tuple(zip(order, options))
            try:
                class_ids = dag_path_class_ids(path, factor_maps)
            except (KeyError, ValueError):
                continue
            value = sum(synthetic_bounds[class_id] for class_id in class_ids)
            exhaustive.append((value, path))
            assert sum(problems[class_id].offset for class_id in class_ids) == (
                pytest.approx(float(np.sum(offsets)), abs=1e-12)
            )
    exhaustive.sort(key=lambda item: (item[0], item[1]))
    assert exhaustive
    best, path, second, margin = dag_subset_dynamic_program(
        state,
        factor_maps,
        synthetic_bounds,
    )
    assert (best, path) == exhaustive[0]
    assert second == pytest.approx(exhaustive[1][0], abs=1e-12)
    assert margin == pytest.approx(second - best, abs=1e-12)

    zero_classes = {
        class_id
        for class_id, problem in problems.items()
        if problem.duration == 0
    }
    assert len(zero_classes) == 1
    parametric = build_parametric_segment_bounds(problems)
    assert parametric.box_dual_evaluations == len(problems) - 1
    for class_id in zero_classes:
        problem = problems[class_id]
        assert problem.predicate_stages == ()
        assert parametric.bounds[class_id] == 0.0
        result, _ = solve_osqp_node(problem.base, problem.rows)
        assert float(result.objective) + problem.offset == pytest.approx(
            0.0,
            abs=1e-12,
        )

    chosen_witnesses = {
        "pickup": 1,
        "inspect": 4,
        "calibrate": 4,
        "dropoff": 6,
    }
    chosen_options = {}
    assignments = []
    for group, name in enumerate(model.event_order):
        option = next(
            (
                (index, candidate)
                for index, candidate in enumerate(model.options[group])
                if candidate.witness == chosen_witnesses[name]
            ),
            None,
        )
        assert option is not None
        chosen_options[group], assignment = option
        assignments.append(assignment)
    chosen_order = tuple(
        sorted(events, key=lambda group: chosen_witnesses[model.event_order[group]])
    )
    chosen_path = tuple(
        (group, chosen_options[group]) for group in chosen_order
    )
    class_ids = dag_path_class_ids(chosen_path, factor_maps)
    assert any(problems[class_id].duration == 0 for class_id in class_ids)
    local_sum = 0.0
    for class_id in class_ids:
        problem = problems[class_id]
        result, _ = solve_osqp_node(problem.base, problem.rows)
        value = float(result.objective) + problem.offset
        assert math.isfinite(value)
        assert parametric.bounds[class_id] <= value + 1e-8
        local_sum += value

    compiled = compile_schedule(
        base,
        task,
        EventGraphSchedule(0, tuple(assignments), 0, ()),
    )
    full_result, _ = solve_osqp_node(base, compiled.rows)
    full_value = float(full_result.objective) + float(np.sum(offsets))
    assert local_sum <= full_value + 1e-6
    parametric_value = sum(parametric.bounds[class_id] for class_id in class_ids)
    assert parametric_value <= local_sum + 1e-8

    restricted_masks = list(state.allowed_masks)
    for group, option in chosen_path:
        restricted_masks[group] = 1 << option
    restricted = PartialAssignment(tuple(restricted_masks))
    restricted_bound = dag_subset_dynamic_program(
        restricted,
        factor_maps,
        parametric.bounds,
    )[0]
    root_bound = dag_subset_dynamic_program(
        state,
        factor_maps,
        parametric.bounds,
    )[0]
    assert restricted_bound >= root_bound - 1e-10

    prepared = prepare_segment_bound_table(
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
        duration_bucket_size=2,
        parametric=True,
    )
    assert isinstance(prepared.factor_maps, DAGSubsetFactorMaps)
    assert prepared.verified_class_count == len(prepared.problems)
    prepared_root = prepared.evaluate(state).full_lower_bound
    assert prepared_root <= root_bound + 1e-8
    assert prepared_root <= full_value + 1e-8
