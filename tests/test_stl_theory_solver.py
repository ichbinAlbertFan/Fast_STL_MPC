from __future__ import annotations

from dataclasses import fields, replace
from heapq import heapify, heappop
from itertools import product
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import primal_dual_ilqr.stl_theory_solver as theory_solver_module
from primal_dual_ilqr.maps_rss import (
    BaseQP,
    MapsConfig,
    MapsResult,
    MapsStatus,
    NumericalFactorError,
    exact_polish,
    validate_qp_result,
)
from primal_dual_ilqr.osqp_reference import solve_osqp_node
from primal_dual_ilqr.stl_event_graph import (
    AtomicStrongUntil,
    EventAssignment,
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
    normalize_witness_state_selection,
    prepare_witness_rows,
    static_box_obstacle,
)
from primal_dual_ilqr.stl_theory_solver import (
    PreparedTheoryProblem,
    TheorySolveStatus,
    TheorySolverConfig,
    _BoundNogood,
    _BranchBundle,
    _DeferredBranch,
    _FrontierNode,
    _ProbeEvaluation,
    _ProbeRuntime,
    _RootOptionBoundTable,
    _TransitionBoundTable,
    _anytime_partition_lower_bound,
    _bound_order_key,
    _frontier_heap_item,
    _next_child_admission_budget,
    _ordered_deferred_branches,
    _pop_oldest_branch_bundles,
    _partition_stage_objective,
    _propagate_search_nogoods,
    _cached_route_screen_kernel,
    _compact_branch_bundle,
    _compact_frontier_branch_bundles,
    _complete_satisfied_state,
    _farkas_core_nogood,
    _gap_closed,
    _is_unverified_numerical,
    _propagate_nogoods,
    _strong_branch_choice,
    _should_compact_categorical_frontier,
    _valid_lower_bound,
    prepare_event_stl_miqp,
    solve_event_stl_miqp,
)
from primal_dual_ilqr.stl_theory import (
    DomainProbe,
    PartialAssignment,
    build_event_domain_model,
    root_assignment,
)


jax.config.update("jax_enable_x64", True)


def test_root_option_bound_table_tightens_as_event_domains_shrink():
    table = _RootOptionBoundTable(
        event_group_count=2,
        full_objective=((1.0, 4.0), (3.0, 2.0)),
        additive=(
            ("window", ((0.5, 2.5), (1.5, 1.0))),
        ),
    )
    root = PartialAssignment((0b11, 0b11))
    narrowed = PartialAssignment((0b10, 0b01))

    assert table.lower_bound(root) == 2.0
    assert table.lower_bound(narrowed) == 4.0
    assert table.lower_bound_after_probe(
        root,
        DomainProbe(0, 0b10),
    ) == 4.0


def test_transition_bound_table_is_monotone_under_domain_shrink():
    transition = _TransitionBoundTable(
        chain=(0, 1, 2),
        start=(1.0, 2.0),
        transitions=(
            ((1.0, 5.0), (2.0, 1.0)),
            ((4.0, 1.0), (1.0, 3.0)),
        ),
        terminal=(2.0, 0.5),
    )
    root = PartialAssignment((0b11, 0b11, 0b11))
    narrowed = PartialAssignment((0b10, 0b11, 0b11))

    assert transition.lower_bound(root) == pytest.approx(3.5)
    assert transition.lower_bound(narrowed) >= transition.lower_bound(root)


def test_partitioned_stage_objectives_sum_to_original_qp():
    base = make_base(controllable=True)
    weights = np.asarray(
        (
            (0.25, 0.7),
            (0.75, 0.3),
        ),
        dtype=np.float64,
    )
    partitions = tuple(
        _partition_stage_objective(base, group_weights)
        for group_weights in weights
    )

    for field_name in ("Q", "q", "R", "r", "M"):
        reconstructed = sum(
            (np.asarray(getattr(partition, field_name)) for partition in partitions),
            start=np.zeros_like(np.asarray(getattr(base, field_name))),
        )
        np.testing.assert_allclose(
            reconstructed,
            np.asarray(getattr(base, field_name)),
            rtol=0.0,
            atol=1e-14,
        )


def test_bound_nogood_uses_complete_domain_antecedent():
    alternatives = (
        box_predicate("left", (-1.0, 0.0), (0.1, 0.1)),
        box_predicate("right", (1.0, 0.0), (0.1, 0.1)),
    )
    task = EventGraphTask(
        name="bound-nogood",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent("first", (1, 1), 1, alternatives),
            TemporalEvent("second", (1, 1), 1, alternatives),
        ),
    )
    model = build_event_domain_model(task)
    certificate = _BoundNogood((0b01, 0b01), 5.0)

    inactive, _, _, inactive_cuts, inactive_conflict = (
        _propagate_search_nogoods(
            model,
            PartialAssignment((0b01, 0b11)),
            (),
            (certificate,),
            10.0,
            0.0,
            0.0,
        )
    )
    assert inactive.state.allowed_masks == (0b01, 0b11)
    assert inactive_cuts == 0
    assert not inactive_conflict

    unit, _, _, unit_cuts, unit_conflict = _propagate_search_nogoods(
        model,
        PartialAssignment((0b01, 0b11)),
        (),
        (certificate,),
        4.0,
        0.0,
        0.0,
    )
    assert unit.state.allowed_masks == (0b01, 0b10)
    assert unit_cuts == 1
    assert not unit_conflict

    conflict, _, _, conflict_cuts, bound_conflict = (
        _propagate_search_nogoods(
            model,
            PartialAssignment((0b01, 0b01)),
            (),
            (certificate,),
            4.0,
            0.0,
            0.0,
        )
    )
    assert conflict.conflict
    assert conflict_cuts == 0
    assert bound_conflict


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


def make_double_integrator_base(
    horizon: int,
    dt: float,
    *,
    initial: tuple[float, ...],
    goal: tuple[float, ...],
) -> BaseQP:
    A_stage = jnp.asarray(
        (
            (1.0, 0.0, dt, 0.0),
            (0.0, 1.0, 0.0, dt),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        dtype=jnp.float64,
    )
    B_stage = jnp.asarray(
        (
            (0.5 * dt * dt, 0.0),
            (0.0, 0.5 * dt * dt),
            (dt, 0.0),
            (0.0, dt),
        ),
        dtype=jnp.float64,
    )
    Q_stage = jnp.diag(jnp.asarray((0.05, 0.05, 0.03, 0.03)))
    Q_terminal = jnp.diag(jnp.asarray((60.0, 60.0, 8.0, 8.0)))
    Q = jnp.tile(Q_stage[None], (horizon + 1, 1, 1)).at[-1].set(
        Q_terminal
    )
    goal_value = jnp.asarray(goal, dtype=jnp.float64)
    return BaseQP(
        Q=Q,
        q=-jnp.einsum("tij,j->ti", Q, goal_value),
        R=jnp.tile(
            (0.08 * jnp.eye(2, dtype=jnp.float64))[None],
            (horizon, 1, 1),
        ),
        r=jnp.zeros((horizon, 2), dtype=jnp.float64),
        M=jnp.zeros((horizon, 4, 2), dtype=jnp.float64),
        A=jnp.tile(A_stage[None], (horizon, 1, 1)),
        B=jnp.tile(B_stage[None], (horizon, 1, 1)),
        c=jnp.zeros((horizon + 1, 4), dtype=jnp.float64).at[0].set(
            jnp.asarray(initial, dtype=jnp.float64)
        ),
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
        relaxation_completion_attempts=0,
        objective_tolerance=1e-6,
    )


def _prepared_session_fixture():
    task = EventGraphTask(
        name="prepared-session",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
    )
    config = replace(
        solver_config(),
        mixed_precision_probes=True,
        device_batch_size=2,
        literal_probe_rounds=0,
        primal_heuristic_attempts=0,
        primal_heuristic_candidates=0,
        max_nodes=4,
    )
    return make_base(controllable=True), task, config


def _assert_prepared_result_parity(actual, expected):
    assert actual.status == expected.status
    assert actual.objective == pytest.approx(expected.objective)
    assert actual.lower_bound == pytest.approx(expected.lower_bound)
    assert actual.relative_gap == pytest.approx(expected.relative_gap)
    assert actual.assignments == expected.assignments
    assert actual.obstacle_assignments == expected.obstacle_assignments
    assert [item.problem_fingerprint for item in actual.conflicts] == [
        item.problem_fingerprint for item in expected.conflicts
    ]
    timing_fields = {
        "setup_ms",
        "search_host_ms",
        "probe_device_ms",
        "probe_metadata_transfer_ms",
        "polish_refinement_ms",
        "validation_host_ms",
        "elapsed_ms",
        "first_valid_incumbent_ms",
        "first_valid_incumbent_search_ms",
    }
    for field_info in fields(actual.stats):
        if field_info.name not in timing_fields:
            assert getattr(actual.stats, field_info.name) == getattr(
                expected.stats,
                field_info.name,
            )
    if actual.trajectory is None or expected.trajectory is None:
        assert actual.trajectory is expected.trajectory
    else:
        for actual_value, expected_value in zip(
            jax.tree.leaves(actual.trajectory),
            jax.tree.leaves(expected.trajectory),
        ):
            np.testing.assert_allclose(
                actual_value,
                expected_value,
                rtol=1e-6,
                atol=1e-8,
            )


def test_prepared_problem_matches_fresh_same_base():
    base, task, config = _prepared_session_fixture()
    prepared = prepare_event_stl_miqp(base, task, config)

    assert isinstance(prepared, PreparedTheoryProblem)
    _assert_prepared_result_parity(
        prepared.solve(base),
        solve_event_stl_miqp(base, task, config),
    )


def test_prepared_problem_rebinds_q_r_c_and_matches_fresh(monkeypatch):
    base, task, config = _prepared_session_fixture()
    prepared = prepare_event_stl_miqp(base, task, config)
    reused_runtimes = []
    original_init = _ProbeRuntime.__init__

    def record_runtime(runtime, *args, **kwargs):
        original_init(runtime, *args, **kwargs)
        if kwargs.get("templates") is not None:
            reused_runtimes.append(runtime)

    monkeypatch.setattr(_ProbeRuntime, "__init__", record_runtime)
    changed = replace(
        base,
        q=base.q.at[-1, 0].set(-0.75),
        r=base.r.at[0, 0].set(0.2),
        c=base.c.at[0, 0].set(0.15).at[1, 1].set(-0.05),
    )

    _assert_prepared_result_parity(
        prepared.solve(changed),
        solve_event_stl_miqp(changed, task, config),
    )
    assert len(reused_runtimes) == 1
    runtime = reused_runtimes[0]
    expected_r = jnp.concatenate((changed.r, jnp.zeros_like(changed.r[:1])))
    for factor in (runtime.factor, runtime.dual_factor):
        np.testing.assert_array_equal(factor.q, changed.q)
        np.testing.assert_array_equal(factor.r, expected_r)
        np.testing.assert_array_equal(factor.c, changed.c)
    assert runtime.candidate_factor is not None
    np.testing.assert_array_equal(
        runtime.candidate_factor.q,
        changed.q.astype(jnp.float32),
    )
    np.testing.assert_array_equal(
        runtime.candidate_factor.r,
        expected_r.astype(jnp.float32),
    )
    np.testing.assert_array_equal(
        runtime.candidate_factor.c,
        changed.c.astype(jnp.float32),
    )


def test_prepared_problem_rebuilds_root_filtering_for_changed_initial_state():
    base, _, config = _prepared_session_fixture()
    outside_base = replace(base, c=base.c.at[0, 0].set(1.0))
    task = EventGraphTask(
        name="prepared-root-filtering",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
        obstacles=(
            static_box_obstacle(
                "initial-box",
                (0.0, 0.0),
                (0.25, 0.25),
                horizon=1,
                margin=0.0,
            ),
        ),
    )
    prepared = prepare_event_stl_miqp(outside_base, task, config)
    changed = replace(outside_base, c=outside_base.c.at[0, 0].set(0.0))

    reused = prepared.solve(changed)
    fresh = solve_event_stl_miqp(changed, task, config)
    _assert_prepared_result_parity(reused, fresh)
    assert reused.status == TheorySolveStatus.INFEASIBLE
    assert reused.stats.logical_conflicts == 1
    assert reused.stats.nodes_processed == 0


def test_prepared_problem_rebuilds_reachability_for_changed_affine_dynamics():
    task = EventGraphTask(
        name="prepared-reachability",
        horizon=1,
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
    )
    base = make_base(controllable=True)
    config = replace(
        solver_config(),
        event_reachability=True,
        literal_probe_rounds=0,
        relaxation_completion_attempts=0,
    )
    prepared = prepare_event_stl_miqp(base, task, config)
    changed = replace(base, c=base.c.at[1, 0].set(10.0))

    reused = prepared.solve(changed)
    fresh = solve_event_stl_miqp(changed, task, config)

    _assert_prepared_result_parity(reused, fresh)
    assert reused.status in (
        TheorySolveStatus.OPTIMAL,
        TheorySolveStatus.OPTIMAL_TOLERANCE,
    )
    assert reused.assignments[-1].alternative == 0


@pytest.mark.parametrize("name", ("Q", "R", "M", "A", "B"))
def test_prepared_problem_rejects_changed_static_data(name):
    base, task, config = _prepared_session_fixture()
    prepared = prepare_event_stl_miqp(base, task, config)
    value = getattr(base, name)
    index = (0,) * value.ndim
    changed = replace(base, **{name: value.at[index].add(0.125)})

    with pytest.raises(ValueError, match=rf"field {name} is static"):
        prepared.solve(changed)


def test_prepared_problem_rejects_changed_dtype_or_shape():
    base, task, config = _prepared_session_fixture()
    prepared = prepare_event_stl_miqp(base, task, config)

    with pytest.raises(TypeError, match="float64"):
        prepared.solve(replace(base, q=base.q.astype(jnp.float32)))
    with pytest.raises(ValueError):
        prepared.solve(replace(base, q=base.q[:-1]))


def test_prepared_problem_repeated_solves_do_not_share_search_state():
    base, task, config = _prepared_session_fixture()
    prepared = prepare_event_stl_miqp(base, task, config)
    first = prepared.solve(base)
    prepared.solve(replace(base, q=base.q.at[-1, 1].set(-0.5)))
    repeated = prepared.solve(base)

    _assert_prepared_result_parity(repeated, first)


@pytest.mark.parametrize(
    "field",
    (
        "page_size",
        "frontier_wave_size",
        "device_batch_size",
        "child_admission_budget",
        "mixed_precision_polish_iterations",
        "max_nodes",
        "probe_iterations",
        "literal_probe_rounds",
        "primal_heuristic_attempts",
        "primal_heuristic_candidates",
        "route_primal_rescue_lanes",
        "route_primal_rescue_iterations",
        "relaxation_completion_attempts",
        "relaxation_completion_polish_attempts",
        "relaxation_completion_max_unresolved_events",
        "leaf_polish_iterations",
        "proof_trace_max_points",
        "root_segment_cheap_iterations",
        "root_segment_refine_iterations",
        "root_segment_refine_rounds",
        "root_segment_duration_bucket_size",
        "root_segment_lazy_activation_rounds",
        "root_segment_lazy_max_classes",
        "segment_frontier_refresh_wave_size",
        "segment_frontier_refresh_max_classes",
        "boundary_condensed_iterations",
        "fair_child_admission_slots",
    ),
)
def test_solver_config_rejects_noninteger_capacity_controls(field):
    with pytest.raises(TypeError, match="must be integers"):
        replace(TheorySolverConfig(), **{field: 1.5})


@pytest.mark.parametrize(
    "field",
    (
        "adaptive_child_admission",
        "deterministic_bound_ordering",
        "prepared_node_rows",
        "record_anytime_trace",
        "record_proof_trace",
        "mixed_precision_probes",
        "mixed_precision_polish",
        "accept_validated_max_iter_primals",
        "root_segment_bounds",
        "root_segment_lazy_bounds",
        "root_segment_parametric_bounds",
        "segment_frontier_refresh",
        "boundary_condensed_bounds",
    ),
)
def test_solver_config_rejects_nonboolean_control(field):
    with pytest.raises(TypeError, match=field):
        replace(TheorySolverConfig(), **{field: 1})


def test_mixed_precision_polish_budget_defaults_to_full_refinement_limit():
    config = solver_config()

    assert config.full_polish_iterations == 800
    assert config.effective_mixed_precision_polish_iterations == 800
    assert replace(
        config,
        mixed_precision_polish_iterations=448,
    ).effective_mixed_precision_polish_iterations == 448
    with pytest.raises(ValueError, match="must be positive"):
        replace(config, mixed_precision_polish_iterations=0)
    with pytest.raises(ValueError, match="cannot exceed full polish limit"):
        replace(config, mixed_precision_polish_iterations=801)


def test_route_primal_rescue_is_disabled_by_default_and_strictly_validated():
    config = TheorySolverConfig()

    assert config.route_primal_rescue_lanes == 0
    assert config.route_primal_rescue_iterations == 5000
    assert config.route_primal_rescue_rho == 100.0
    assert config.accept_validated_max_iter_primals is True
    assert replace(
        config,
        accept_validated_max_iter_primals=False,
    ).accept_validated_max_iter_primals is False
    with pytest.raises(ValueError, match="cannot exceed"):
        replace(config, route_primal_rescue_lanes=65)
    with pytest.raises(ValueError, match="limits are invalid"):
        replace(config, route_primal_rescue_iterations=0)
    with pytest.raises(TypeError, match="route_primal_rescue_rho"):
        replace(config, route_primal_rescue_rho=True)
    with pytest.raises(ValueError, match="route_primal_rescue_rho"):
        replace(config, route_primal_rescue_rho=0.0)
    with pytest.raises(ValueError, match="route_primal_rescue_rho"):
        replace(config, route_primal_rescue_rho=np.inf)


def test_segment_bounds_are_independently_enabled_and_strictly_validated():
    config = TheorySolverConfig()

    assert config.root_segment_bounds is False
    with pytest.raises(ValueError, match="requires root_option_bounds"):
        replace(config, root_segment_bounds=True)
    enabled = replace(
        config,
        root_option_bounds=True,
        root_segment_bounds=True,
    )
    assert enabled.root_transition_bounds is False
    assert enabled.root_segment_bounds is True
    assert enabled.root_segment_lazy_bounds is False
    lazy = replace(enabled, root_segment_lazy_bounds=True)
    assert lazy.root_segment_lazy_bounds is True
    parametric = replace(enabled, root_segment_parametric_bounds=True)
    assert parametric.root_segment_parametric_bounds is True
    with pytest.raises(ValueError, match="segment-bound limits"):
        replace(enabled, root_segment_refine_rounds=-1)
    with pytest.raises(ValueError, match="requires root_segment_bounds"):
        replace(config, root_segment_lazy_bounds=True)
    with pytest.raises(ValueError, match="requires root_segment_bounds"):
        replace(config, root_segment_parametric_bounds=True)
    with pytest.raises(ValueError, match="exclusive"):
        replace(lazy, root_segment_parametric_bounds=True)
    with pytest.raises(ValueError, match="requires root_segment_bounds"):
        replace(config, segment_frontier_refresh=True)


def test_boundary_condensed_bounds_require_prepared_rows_and_positive_budget():
    config = TheorySolverConfig()

    assert config.boundary_condensed_bounds is False
    assert config.boundary_condensed_iterations == 64
    assert replace(
        config,
        boundary_condensed_bounds=True,
    ).boundary_condensed_bounds is True
    with pytest.raises(ValueError, match="requires prepared_node_rows"):
        replace(
            config,
            boundary_condensed_bounds=True,
            prepared_node_rows=False,
        )
    with pytest.raises(ValueError, match="must be positive"):
        replace(config, boundary_condensed_iterations=0)


def test_anytime_trace_capacity_is_bounded_and_requires_endpoint_slots():
    config = TheorySolverConfig()

    assert config.record_anytime_trace is False
    assert config.anytime_trace_max_points == 8192
    with pytest.raises(ValueError, match="at least four"):
        replace(config, anytime_trace_max_points=3)
    with pytest.raises(TypeError, match="must be integers"):
        replace(config, anytime_trace_max_points=4.5)


def test_proof_trace_is_disabled_by_default_and_has_a_bounded_capacity():
    config = TheorySolverConfig()

    assert config.record_proof_trace is False
    assert config.proof_trace_max_points == 8192
    with pytest.raises(ValueError, match="proof_trace_max_points"):
        replace(config, proof_trace_max_points=0)
    with pytest.raises(TypeError, match="must be integers"):
        replace(config, proof_trace_max_points=4.5)


def test_branch_partition_strategy_is_explicitly_validated():
    config = TheorySolverConfig()

    assert config.branch_partition_strategy == "adaptive"
    with pytest.raises(TypeError, match="branch_partition_strategy"):
        replace(config, branch_partition_strategy=1)
    with pytest.raises(ValueError, match="branch_partition_strategy"):
        replace(config, branch_partition_strategy="scene-specific")


def test_deterministic_bound_ordering_is_disabled_by_default_and_validated():
    config = TheorySolverConfig()

    assert config.deterministic_bound_ordering is False
    assert config.bound_order_quantum == 1e-4
    assert config.effective_bound_order_quantum is None
    assert replace(
        config,
        deterministic_bound_ordering=True,
    ).effective_bound_order_quantum == 1e-4
    with pytest.raises(ValueError, match="bound_order_quantum"):
        replace(config, bound_order_quantum=0.0)
    with pytest.raises(ValueError, match="bound_order_quantum"):
        replace(config, bound_order_quantum=np.inf)
    with pytest.raises(TypeError, match="bound_order_quantum"):
        replace(config, bound_order_quantum=True)


def test_mixed_precision_setup_failure_falls_back_to_fp64(monkeypatch):
    original = theory_solver_module.build_metric_factor

    def fail_fp32(base, metric, rho, **kwargs):
        if np.dtype(base.Q.dtype) == np.dtype(np.float32):
            raise NumericalFactorError("forced FP32 factor failure")
        return original(base, metric, rho, **kwargs)

    monkeypatch.setattr(theory_solver_module, "build_metric_factor", fail_fp32)
    task = EventGraphTask(
        name="mixed-setup-fallback",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
    )
    solved = solve_event_stl_miqp(
        make_base(controllable=True),
        task,
        replace(
            solver_config(),
            mixed_precision_probes=True,
            literal_probe_rounds=0,
            primal_heuristic_attempts=0,
            primal_heuristic_candidates=0,
        ),
    )

    assert solved.status in (
        TheorySolveStatus.OPTIMAL,
        TheorySolveStatus.OPTIMAL_TOLERANCE,
    )
    assert solved.stats.fp32_candidate_lanes == 0
    assert solved.stats.fp64_probe_recoveries > 0


def test_legacy_page_size_provides_all_batch_control_defaults():
    config = TheorySolverConfig(page_size=7)

    assert config.effective_frontier_wave_size == 7
    assert config.effective_device_batch_size == 7
    assert config.effective_node_batch_size == 7
    assert config.effective_child_admission_budget == 7


def test_wave_device_and_child_budgets_are_independent():
    config = TheorySolverConfig(
        page_size=5,
        frontier_wave_size=12,
        device_batch_size=64,
        child_admission_budget=3,
    )

    assert config.effective_frontier_wave_size == 12
    assert config.effective_device_batch_size == 64
    assert config.effective_node_batch_size == 12
    assert config.effective_child_admission_budget == 3


def test_adaptive_child_admission_uses_conservative_aimd():
    assert _next_child_admission_budget(8, 8, 16, 8, 12, 1) == 4
    assert _next_child_admission_budget(1, 8, 16, 8, 12, 1) == 1
    assert _next_child_admission_budget(3, 8, 16, 3, 12, 0) == 4
    assert _next_child_admission_budget(8, 8, 16, 16, 12, 0) == 8
    assert _next_child_admission_budget(3, 8, 16, 3, 0, 0) == 3
    assert _next_child_admission_budget(8, 8, 4, 2, 12, 0) == 8


@pytest.mark.parametrize(
    ("status", "lower_bound", "numerical_conflict", "must_park"),
    (
        (MapsStatus.QP_CONVERGED, None, False, False),
        (MapsStatus.MAX_ITER, -2.0, False, False),
        (MapsStatus.MAX_ITER, None, False, True),
        (MapsStatus.UNKNOWN_NUMERICAL, -3.0, False, True),
        (MapsStatus.QP_CONVERGED, -4.0, True, True),
    ),
)
def test_numerical_backpressure_requires_a_trusted_expansion_status(
    status,
    lower_bound,
    numerical_conflict,
    must_park,
):
    evaluation = _ProbeEvaluation(
        probe=None,
        status=status,
        certified=False,
        numerical_conflict=numerical_conflict,
        lower_bound=lower_bound,
    )

    assert _is_unverified_numerical(evaluation) is must_park
    if must_park and status != MapsStatus.MAX_ITER:
        assert _valid_lower_bound(evaluation) is None


def test_branch_bundle_preserves_all_options_and_minimum_safe_bound():
    state = PartialAssignment((0b111,))
    branches = tuple(
        _DeferredBranch(DomainProbe(0, 1 << option), bound)
        for option, bound in ((1, -2.0), (2, 0.5), (0, 3.0))
    )
    bundle = _BranchBundle(7, 2, state, branches)
    admitted = []

    while bundle is not None:
        admitted_branch, bundle = bundle.admit_one()
        admitted.append(admitted_branch)

    assert [branch.probe.keep_mask for branch in admitted] == [2, 4, 1]
    assert admitted[0].inherited_lower_bound == -2.0


def test_fair_admission_pops_oldest_bundles_and_preserves_heap():
    state = PartialAssignment((0b11,))
    old_bundle = _BranchBundle(
        1,
        1,
        state,
        (_DeferredBranch(DomainProbe(0, 0b01), 8.0),),
    )
    new_bundle = _BranchBundle(
        2,
        1,
        state,
        (_DeferredBranch(DomainProbe(0, 0b10), -2.0),),
    )
    node = _FrontierNode(3, 1, state, -4.0)
    frontier = [
        _frontier_heap_item(new_bundle, 9, None),
        _frontier_heap_item(node, 3, None),
        _frontier_heap_item(old_bundle, 5, None),
    ]
    heapify(frontier)

    selected = _pop_oldest_branch_bundles(frontier, 1)

    assert len(selected) == 1
    assert selected[0][1] == 5
    assert selected[0][2] is old_bundle
    assert {item[1] for item in frontier} == {3, 9}
    assert heappop(frontier)[2] is node


def test_branch_bundle_compaction_preserves_partition_and_safe_minimum():
    state = PartialAssignment((0b11111,))
    branches = tuple(
        _DeferredBranch(DomainProbe(0, 1 << option), float(option))
        for option in (3, 1, 4, 0, 2)
    )
    bundle = _BranchBundle(7, 2, state, branches)

    compacted = _compact_branch_bundle(bundle)

    assert len(compacted.branches) == 2
    assert (
        compacted.branches[0].probe.keep_mask
        | compacted.branches[1].probe.keep_mask
    ) == state.allowed_masks[0]
    assert (
        compacted.branches[0].probe.keep_mask
        & compacted.branches[1].probe.keep_mask
    ) == 0
    assert compacted.inherited_lower_bound == bundle.inherited_lower_bound

    frontier = [_frontier_heap_item(bundle, 3, None)]
    compacted_count, removed = _compact_frontier_branch_bundles(frontier, None)
    assert compacted_count == 1
    assert removed == 3
    assert isinstance(frontier[0][2], _BranchBundle)
    assert frontier[0][2].inherited_lower_bound == bundle.inherited_lower_bound


def test_adaptive_compaction_requires_low_pruning_and_one_device_batch_per_node():
    common = dict(
        frontier_waves=2,
        deferred_children=40,
        remaining_node_budget=59,
        wave_capacity=16,
        strong_probes=44,
        strong_prunes=0,
        wave_strong_probes=28,
        active_nodes=4,
        device_batch_size=16,
    )

    assert _should_compact_categorical_frontier(**common)
    assert not _should_compact_categorical_frontier(
        **(common | {"strong_prunes": 1})
    )
    assert not _should_compact_categorical_frontier(
        **(common | {"wave_strong_probes": 120})
    )
    assert not _should_compact_categorical_frontier(
        **(common | {"deferred_children": 32})
    )


def test_bound_bucket_changes_only_order_and_preserves_raw_partition_bound():
    quantum = 1e-3
    branches = [
        _DeferredBranch(DomainProbe(0, 0b01), 1.00008),
        _DeferredBranch(DomainProbe(0, 0b10), 1.00001),
    ]

    raw_order = _ordered_deferred_branches(branches, None)
    bucket_order = _ordered_deferred_branches(branches, quantum)
    perturbed_order = _ordered_deferred_branches(
        [
            replace(branches[0], inherited_lower_bound=1.00002),
            replace(branches[1], inherited_lower_bound=1.00007),
        ],
        quantum,
    )

    assert [branch.probe.keep_mask for branch in raw_order] == [0b10, 0b01]
    assert [branch.probe.keep_mask for branch in bucket_order] == [0b01, 0b10]
    assert [branch.probe.keep_mask for branch in perturbed_order] == [0b01, 0b10]
    assert _bound_order_key(1.00001, quantum) == _bound_order_key(
        1.00008,
        quantum,
    )
    assert _bound_order_key(1.00001, None) != _bound_order_key(1.00008, None)

    bundle = _BranchBundle(7, 2, PartialAssignment((0b11,)), bucket_order)
    frontier = [_frontier_heap_item(bundle, 3, quantum)]

    # The first bucket-ordered child is not the raw minimum. Pruning and bound
    # reporting must still consume the minimum certified child bound.
    assert bundle.branches[0].inherited_lower_bound == 1.00008
    assert bundle.inherited_lower_bound == 1.00001
    assert frontier[0][0] == _bound_order_key(1.00001, quantum)
    assert _anytime_partition_lower_bound(frontier, [], [], np.inf) == 1.00001


def test_runtime_reuses_jitted_callables_across_warm_solver_invocations():
    base = make_base(controllable=True)
    task = EventGraphTask(
        name="jit-cache",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
    )
    basis = compile_witness_probe_basis(base, task)
    counters = {
        "probe_batches": 0,
        "probe_lanes": 0,
        "padded_lanes": 0,
        "materialization_replays": 0,
    }
    first = _ProbeRuntime(base, task, basis, solver_config(), counters)
    second = _ProbeRuntime(base, task, basis, solver_config(), counters)

    assert first.probe_kernel is second.probe_kernel
    assert first.bound_kernel is second.bound_kernel
    assert first.metadata_kernel is second.metadata_kernel
    assert first.exact_polish_setup_kernel is second.exact_polish_setup_kernel
    assert first.route_primal_rescue_kernel is None
    assert _cached_route_screen_kernel(
        solver_config().maps
    ) is _cached_route_screen_kernel(solver_config().maps)

    capped = _ProbeRuntime(
        base,
        task,
        basis,
        replace(
            solver_config(),
            mixed_precision_polish=True,
            mixed_precision_polish_iterations=448,
        ),
        _polish_counters(),
    )
    assert capped.candidate_polish_batch_kernel is not capped.polish_batch_kernel


def test_prepared_runtime_sends_direct_pages_without_stack_nodes(monkeypatch):
    base = make_base(controllable=True)
    task = EventGraphTask(
        name="prepared-direct-pages",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (0, 1),
                1,
                (box_predicate("target", (0.5, 0.0), (0.2, 0.2)),),
            ),
        ),
    )
    model = build_event_domain_model(task, base=base)
    basis = compile_witness_probe_basis(base, task)
    prepared = prepare_witness_rows(basis, model)
    counters = _polish_counters()
    runtime = _ProbeRuntime(
        base,
        task,
        basis,
        replace(solver_config(), page_size=2),
        counters,
        prepared_rows=prepared,
    )
    selections = tuple(
        normalize_witness_state_selection(
            task,
            prepared,
            model,
            PartialAssignment((1 << option_index,)),
            probe_id=option_index,
        )
        for option_index in range(2)
    )

    def reject_stack_nodes(*args, **kwargs):
        raise AssertionError("prepared probe pages must bypass stack_nodes")

    monkeypatch.setattr(theory_solver_module, "stack_nodes", reject_stack_nodes)
    evaluations, row_refs = runtime.solve_prepared(
        selections,
        (False, False),
    )
    summaries, certificate_row_refs = runtime.solve_certificates_prepared(
        selections
    )

    assert len(evaluations) == len(row_refs) == 2
    assert len(summaries) == len(certificate_row_refs) == 2
    assert all(row_ref._materialized is None for row_ref in row_refs)
    for option_index, row_ref in enumerate(row_refs):
        actual = row_ref.materialize()
        expected = compile_witness_probe(
            task,
            basis,
            (model.options[0][option_index],),
            probe_id=option_index,
        ).rows
        for field in ("C", "D", "lb", "ub", "active", "schedule_id"):
            actual_value = np.ascontiguousarray(np.asarray(getattr(actual, field)))
            expected_value = np.ascontiguousarray(
                np.asarray(getattr(expected, field))
            )
            assert actual_value.dtype == expected_value.dtype
            assert actual_value.tobytes() == expected_value.tobytes()
    assert counters["prepared_batches"] == 2
    assert counters["prepared_lanes"] == 4


def test_prepared_mixed_recovery_assembles_only_recovery_lanes(monkeypatch):
    base, task, basis, _ = _heterogeneous_polish_problem()
    model = build_event_domain_model(task, base=base)
    prepared = prepare_witness_rows(basis, model)
    counters = _polish_counters()
    counters.update(
        fp32_candidate_batches=0,
        fp32_candidate_lanes=0,
        fp64_bound_verifications=0,
        fp64_certificate_verifications=0,
        fp64_probe_recoveries=0,
    )
    runtime = _ProbeRuntime(
        base,
        task,
        basis,
        replace(
            solver_config(),
            page_size=2,
            mixed_precision_probes=True,
        ),
        counters,
        prepared_rows=prepared,
    )
    selections = tuple(
        normalize_witness_state_selection(
            task,
            prepared,
            model,
            PartialAssignment((1 << option_index,)),
            probe_id=option_index,
        )
        for option_index in range(2)
    )
    page_lane_counts = []
    original_pages = runtime._prepared_probe_pages
    original_verifier = runtime.candidate_verifier_kernel
    assert original_verifier is not None

    def record_pages(page_selections, page_size):
        page_lane_counts.append(len(page_selections))
        return original_pages(page_selections, page_size)

    def force_first_lane_recovery(*args):
        bounds, certificates = original_verifier(*args)
        valid = jnp.ones_like(bounds.valid).at[0].set(False)
        values = jnp.zeros_like(bounds.value)
        certified = jnp.zeros_like(certificates.certified)
        return (
            bounds._replace(valid=valid, value=values),
            certificates._replace(certified=certified),
        )

    def reject_stack_nodes(*args, **kwargs):
        raise AssertionError("prepared mixed recovery must bypass stack_nodes")

    monkeypatch.setattr(runtime, "_prepared_probe_pages", record_pages)
    monkeypatch.setattr(
        runtime,
        "candidate_verifier_kernel",
        force_first_lane_recovery,
    )
    monkeypatch.setattr(theory_solver_module, "stack_nodes", reject_stack_nodes)

    evaluations, row_refs = runtime.solve_prepared(
        selections,
        (False, False),
    )

    assert len(evaluations) == len(row_refs) == 2
    assert page_lane_counts == [2, 1]
    assert row_refs[0].page.actual == 1
    assert row_refs[1].page.actual == 2
    assert counters["prepared_batches"] == 2
    assert counters["prepared_lanes"] == 3
    assert counters["fp64_probe_recoveries"] == 1


def test_specialized_mixed_certificate_path_matches_generic_and_recovers_subset(
    monkeypatch,
):
    base = make_base(controllable=False)
    task = EventGraphTask(
        name="mixed-certificate-specialized",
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
    model = build_event_domain_model(task, base=base)
    basis = compile_witness_probe_basis(base, task)
    prepared = prepare_witness_rows(basis, model)
    config = replace(
        solver_config(),
        page_size=3,
        device_batch_size=3,
        mixed_precision_probes=True,
    )
    option_indices = (0, 1, 0)
    selections = tuple(
        normalize_witness_state_selection(
            task,
            prepared,
            model,
            PartialAssignment((1 << option_index,)),
            probe_id=10 + lane,
        )
        for lane, option_index in enumerate(option_indices)
    )
    legacy_rows = tuple(
        compile_witness_probe(
            task,
            basis,
            (model.options[0][option_index],),
            probe_id=10 + lane,
        ).rows
        for lane, option_index in enumerate(option_indices)
    )

    def mixed_counters():
        counters = _polish_counters()
        counters.update(
            fp32_candidate_batches=0,
            fp32_candidate_lanes=0,
            fp64_bound_verifications=0,
            fp64_certificate_verifications=0,
            fp64_probe_recoveries=0,
        )
        return counters

    def force_three_outcomes(runtime):
        original_verifier = runtime.candidate_verifier_kernel
        assert original_verifier is not None

        def forced(*args):
            bounds, certificates = original_verifier(*args)
            certified = jnp.zeros_like(certificates.certified).at[0].set(True)
            ray = jnp.zeros_like(certificates.ray).at[0, 0, 0].set(0.75)
            certificates = certificates._replace(
                ray=ray,
                certified=certified,
                shifted_support=certificates.shifted_support.at[0].set(-3.25),
                corrected_support=certificates.corrected_support.at[0].set(-3.0),
                control_minimum=certificates.control_minimum.at[0].set(-0.5),
                support_tolerance=certificates.support_tolerance.at[0].set(0.1),
                roundoff_bound=certificates.roundoff_bound.at[0].set(0.05),
                adjoint_residual_inf=(
                    certificates.adjoint_residual_inf.at[0].set(0.025)
                ),
                bound_domain_violation=(
                    certificates.bound_domain_violation.at[0].set(0.0125)
                ),
            )
            valid = jnp.zeros_like(bounds.valid).at[1].set(True)
            values = jnp.zeros_like(bounds.value).at[1].set(7.0)
            return bounds._replace(valid=valid, value=values), certificates

        runtime.candidate_verifier_kernel = forced

    reference_runtime = _ProbeRuntime(
        base,
        task,
        basis,
        config,
        mixed_counters(),
        prepared_rows=prepared,
    )
    force_three_outcomes(reference_runtime)
    reference_pages = reference_runtime._prepared_probe_pages(selections, 3)
    reference_evaluations, reference_rows = reference_runtime._solve_mixed_pages(
        reference_pages,
        len(selections),
        (False,) * len(selections),
    )
    assert reference_rows is not None
    expected = reference_runtime._certificate_summaries(
        reference_rows,
        reference_evaluations,
    )

    prepared_counters = mixed_counters()
    prepared_runtime = _ProbeRuntime(
        base,
        task,
        basis,
        config,
        prepared_counters,
        prepared_rows=prepared,
    )
    legacy_counters = mixed_counters()
    legacy_runtime = _ProbeRuntime(
        base,
        task,
        basis,
        config,
        legacy_counters,
    )
    force_three_outcomes(prepared_runtime)
    force_three_outcomes(legacy_runtime)
    page_lane_counts = []
    original_pages = prepared_runtime._prepared_probe_pages

    def record_pages(page_selections, page_size):
        page_lane_counts.append(len(page_selections))
        return original_pages(page_selections, page_size)

    def reject_generic_path(*args, **kwargs):
        pytest.fail("generic mixed page solver was used for certificates")

    original_cast = theory_solver_module._cast_floating_tree

    def reject_result_cast(value, dtype):
        if isinstance(value, MapsResult):
            pytest.fail("certificate path cast a MapsResult")
        return original_cast(value, dtype)

    monkeypatch.setattr(prepared_runtime, "_prepared_probe_pages", record_pages)
    monkeypatch.setattr(prepared_runtime, "_solve_mixed_pages", reject_generic_path)
    monkeypatch.setattr(legacy_runtime, "_solve_mixed_pages", reject_generic_path)
    monkeypatch.setattr(
        theory_solver_module,
        "quadratic_objective",
        lambda *args, **kwargs: pytest.fail(
            "certificate path evaluated a primal objective"
        ),
    )
    monkeypatch.setattr(
        theory_solver_module,
        "_cast_floating_tree",
        reject_result_cast,
    )

    actual, row_refs = prepared_runtime.solve_certificates_prepared(selections)
    legacy_actual = legacy_runtime.solve_certificates(legacy_rows)

    assert actual == expected
    assert legacy_actual == expected
    assert [summary.status for summary in actual] == [
        MapsStatus.QP_INFEASIBLE,
        MapsStatus.MAX_ITER,
        MapsStatus.QP_INFEASIBLE,
    ]
    assert actual[1].lower_bound == 7.0
    assert page_lane_counts == [3, 1]
    assert row_refs[0].page is row_refs[1].page
    assert row_refs[0].page.actual == 3
    assert row_refs[2].page is not row_refs[0].page
    assert row_refs[2].page.actual == 1
    assert int(np.asarray(row_refs[2].selection.probe_id)) == 12
    assert all(row_ref._materialized is None for row_ref in row_refs)
    assert prepared_counters["prepared_batches"] == 2
    assert prepared_counters["prepared_lanes"] == 4
    assert prepared_counters["probe_batches"] == 2
    assert prepared_counters["probe_lanes"] == 4
    assert prepared_counters["padded_lanes"] == 2
    assert prepared_counters["materialization_replays"] == 0
    assert prepared_counters["fp32_candidate_batches"] == 1
    assert prepared_counters["fp32_candidate_lanes"] == 3
    assert prepared_counters["fp64_bound_verifications"] == 3
    assert prepared_counters["fp64_certificate_verifications"] == 3
    assert prepared_counters["fp64_probe_recoveries"] == 1
    assert prepared_counters["probe_metadata_transfers"] == 4
    for counter in (
        "probe_batches",
        "probe_lanes",
        "padded_lanes",
        "materialization_replays",
        "fp32_candidate_batches",
        "fp32_candidate_lanes",
        "fp64_bound_verifications",
        "fp64_certificate_verifications",
        "fp64_probe_recoveries",
        "probe_metadata_transfers",
    ):
        assert legacy_counters[counter] == prepared_counters[counter], counter


@pytest.mark.parametrize("mixed_precision", (False, True))
@pytest.mark.parametrize("deterministic_ordering", (False, True))
def test_prepared_and_legacy_solver_results_and_counters_match(
    mixed_precision,
    deterministic_ordering,
):
    task = EventGraphTask(
        name="prepared-legacy-parity",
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
    config = replace(
        solver_config(),
        mixed_precision_probes=mixed_precision,
        deterministic_bound_ordering=deterministic_ordering,
        device_batch_size=2,
    )
    legacy = solve_event_stl_miqp(
        make_base(controllable=False),
        task,
        replace(config, prepared_node_rows=False),
    )
    prepared = solve_event_stl_miqp(
        make_base(controllable=False),
        task,
        replace(config, prepared_node_rows=True),
    )

    assert prepared.status == legacy.status
    assert prepared.objective == legacy.objective
    assert prepared.lower_bound == legacy.lower_bound
    assert prepared.relative_gap == legacy.relative_gap
    assert prepared.assignments == legacy.assignments
    assert prepared.obstacle_assignments == legacy.obstacle_assignments
    assert [conflict.problem_fingerprint for conflict in prepared.conflicts] == [
        conflict.problem_fingerprint for conflict in legacy.conflicts
    ]
    ignored_stats = {"prepared_batches", "prepared_lanes"}
    for name, legacy_value in vars(legacy.stats).items():
        if name in ignored_stats or name.endswith("_ms"):
            continue
        assert getattr(prepared.stats, name) == legacy_value, name
    assert legacy.stats.prepared_batches == 0
    assert legacy.stats.prepared_lanes == 0
    assert prepared.stats.prepared_batches > 0
    assert prepared.stats.prepared_lanes > 0


def _polish_counters() -> dict[str, int]:
    return {
        "probe_batches": 0,
        "probe_lanes": 0,
        "padded_lanes": 0,
        "materialization_replays": 0,
        "probe_metadata_transfers": 0,
        "exact_polish_batches": 0,
        "exact_polish_lanes": 0,
        "fp32_polish_batches": 0,
        "fp32_polish_lanes": 0,
        "fp32_polish_accepted_lanes": 0,
        "fp32_polish_factor_failures": 0,
        "fp32_polish_numerical_rejections": 0,
        "fp32_polish_primal_rejections": 0,
        "fp32_polish_bound_rejections": 0,
        "fp64_polish_recovery_batches": 0,
        "fp64_polish_recoveries": 0,
        "route_primal_rescue_batches": 0,
        "route_primal_rescue_lanes": 0,
        "route_primal_rescue_validated_max_iter": 0,
        "route_primal_rescue_successes": 0,
    }


def _heterogeneous_polish_problem():
    horizon = 2
    base = make_double_integrator_base(
        horizon,
        1.0,
        initial=(0.0, 0.0, 0.0, 0.0),
        goal=(0.0, 0.0, 0.0, 0.0),
    )
    task = EventGraphTask(
        name="batched-exact-polish",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (1, 2),
                1,
                (box_predicate("origin", (0.0, 0.0), (0.2, 0.2)),),
            ),
        ),
    )
    basis = compile_witness_probe_basis(base, task)
    rows = tuple(
        compile_witness_probe(
            task,
            basis,
            (EventAssignment("target", witness, 0),),
            (),
            probe_id=witness,
        ).rows
        for witness in (1, 2)
    )
    assert not np.array_equal(np.asarray(rows[0].C), np.asarray(rows[1].C))
    return base, task, basis, rows


def test_heterogeneous_polish_batch_matches_serial_exact_refinement():
    base, task, basis, rows = _heterogeneous_polish_problem()
    counters = _polish_counters()
    runtime = _ProbeRuntime(base, task, basis, solver_config(), counters)
    probed = runtime.solve(rows)
    warm_starts = tuple(evaluation.probe.result for evaluation in probed)

    batched = runtime.polish_batch(rows, warm_starts)
    serial_results = tuple(
        exact_polish(
            runtime.polish_config,
            base,
            row,
            warm_start,
            rho=runtime.config.rho,
        )
        for row, warm_start in zip(rows, warm_starts)
    )

    assert [evaluation.status for evaluation in batched] == [
        MapsStatus(int(np.asarray(result.status))) for result in serial_results
    ]
    np.testing.assert_allclose(
        [float(evaluation.probe.result.objective) for evaluation in batched],
        [float(result.objective) for result in serial_results],
        atol=1e-10,
        rtol=0.0,
    )
    scalar = runtime.polish(rows[0], warm_starts[0])
    assert scalar.status == MapsStatus(int(np.asarray(serial_results[0].status)))
    np.testing.assert_allclose(
        float(scalar.probe.result.objective),
        float(serial_results[0].objective),
        atol=1e-10,
        rtol=0.0,
    )
    assert counters["exact_polish_batches"] == 2
    assert counters["exact_polish_lanes"] == 3


def test_route_primal_rescue_pages_in_order_and_keeps_results_on_device(
    monkeypatch,
):
    base, task, basis, rows = _heterogeneous_polish_problem()
    counters = _polish_counters()
    config = replace(
        solver_config(),
        route_primal_rescue_lanes=2,
        route_primal_rescue_iterations=8,
        route_primal_rescue_rho=10.0,
        device_batch_size=1,
    )
    runtime = _ProbeRuntime(base, task, basis, config, counters)
    warm_starts = tuple(
        evaluation.probe.result for evaluation in runtime.solve(rows)
    )
    original_kernel = runtime.route_primal_rescue_kernel
    original_setup = runtime.exact_polish_setup_kernel
    calls = []
    setup_calls = []
    block_calls = []

    def record_setup(*args):
        metrics, factors, factor_info = original_setup(*args)
        page_index = len(setup_calls)
        setup_calls.append(page_index)
        return (
            metrics,
            factors,
            factor_info._replace(
                valid=jnp.asarray([page_index == 0], dtype=bool)
            ),
        )

    def record_batch(candidate_base, batched_rows, metrics, factors, states):
        calls.append(
            (
                np.dtype(candidate_base.Q.dtype),
                int(batched_rows.active.shape[0]),
                np.asarray(factors.rho),
                np.asarray(states.y),
            )
        )
        return original_kernel(
            candidate_base,
            batched_rows,
            metrics,
            factors,
            states,
        )

    def record_block(value):
        block_calls.append(value)

    monkeypatch.setattr(runtime, "exact_polish_setup_kernel", record_setup)
    monkeypatch.setattr(runtime, "route_primal_rescue_kernel", record_batch)
    monkeypatch.setattr(
        theory_solver_module,
        "_block_until_ready_tree",
        record_block,
    )
    rescued = runtime.rescue_route_primals(rows, warm_starts)

    assert len(calls) == 2
    assert setup_calls == [0, 1]
    assert all(call[0] == np.dtype(np.float32) for call in calls)
    assert [call[1] for call in calls] == [1, 1]
    for call in calls:
        np.testing.assert_allclose(call[2], 10.0)
        np.testing.assert_array_equal(call[3], 0.0)
    assert len(block_calls) == 2
    assert all(isinstance(value.x, jax.Array) for value in block_calls)
    assert len(rescued) == 2
    assert rescued[0] is not None
    assert rescued[1] is None
    assert isinstance(rescued[0].x, jax.Array)
    assert np.dtype(rescued[0].x.dtype) == np.dtype(np.float64)
    assert counters["route_primal_rescue_batches"] == 2
    assert counters["route_primal_rescue_lanes"] == 2


def test_max_iter_primal_requires_full_independent_validation():
    base, task, _, rows = _heterogeneous_polish_problem()
    result, _ = solve_osqp_node(base, rows[0])
    candidate = result._replace(
        status=jnp.asarray(MapsStatus.MAX_ITER, dtype=jnp.int32)
    )

    assert theory_solver_module._validate_leaf_candidate(
        task,
        base,
        rows[0],
        candidate,
        1e-6,
        True,
    ) is None
    validation = theory_solver_module._validate_primal_candidate(
        task,
        base,
        rows[0],
        candidate,
        1e-6,
        True,
    )
    assert validation is not None
    assert validation.valid

    invalid_x = np.array(candidate.x, copy=True)
    invalid_x[0, 0] += 1.0
    invalid = candidate._replace(x=invalid_x)
    assert theory_solver_module._validate_primal_candidate(
        task,
        base,
        rows[0],
        invalid,
        1e-6,
        True,
    ) is None


def test_relaxation_inspection_obeys_max_iter_gate_without_rejecting_convergence():
    base, task, basis, rows = _heterogeneous_polish_problem()
    model = build_event_domain_model(task, base=base)
    state = root_assignment(model)
    result, _ = solve_osqp_node(base, rows[0])
    candidate = result._replace(
        status=jnp.asarray(MapsStatus.MAX_ITER, dtype=jnp.int32)
    )

    inspected, violation_group = theory_solver_module._inspect_relaxation_candidate(
        task,
        base,
        model,
        basis,
        state,
        [],
        candidate,
        1e-6,
        True,
        True,
        -1,
    )

    assert inspected is not None
    assert inspected.validation.valid
    assert violation_group is None
    disabled, _ = theory_solver_module._inspect_relaxation_candidate(
        task,
        base,
        model,
        basis,
        state,
        [],
        candidate,
        1e-6,
        True,
        False,
        -2,
    )
    assert disabled is None
    converged, _ = theory_solver_module._inspect_relaxation_candidate(
        task,
        base,
        model,
        basis,
        state,
        [],
        candidate._replace(
            status=jnp.asarray(MapsStatus.QP_CONVERGED, dtype=jnp.int32)
        ),
        1e-6,
        True,
        False,
        -3,
    )
    assert converged is not None
    rejected, _ = theory_solver_module._inspect_relaxation_candidate(
        task,
        base,
        model,
        basis,
        state,
        [],
        candidate._replace(
            status=jnp.asarray(MapsStatus.UNKNOWN_NUMERICAL, dtype=jnp.int32)
        ),
        1e-6,
        True,
        True,
        -4,
    )
    assert rejected is None


@pytest.mark.parametrize(
    ("candidate_valid", "accept_max_iter", "candidate_status"),
    (
        *((valid, accept, MapsStatus.MAX_ITER)
          for valid, accept in product((False, True), repeat=2)),
        (True, False, MapsStatus.QP_CONVERGED),
    ),
)
def test_route_rescue_accepts_only_independently_validated_max_iter(
    monkeypatch,
    candidate_valid,
    accept_max_iter,
    candidate_status,
):
    task = EventGraphTask(
        name="route-rescue-max-iter",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (0, 1),
                1,
                (box_predicate("origin", (0.0, 0.0), (0.1, 0.1)),),
            ),
        ),
    )
    base = make_base(controllable=False)
    schedule = EventGraphSchedule(
        schedule_id=0,
        assignments=(EventAssignment("target", 1, 0),),
        route_id=0,
        obstacle_faces=(),
    )
    seed = compile_schedule(base, task, schedule)
    solved_qp, _ = solve_osqp_node(base, seed.rows)
    candidate_x = np.array(solved_qp.x, copy=True)
    if not candidate_valid:
        candidate_x[0, 0] += 1.0
    candidate = solved_qp._replace(
        x=candidate_x,
        status=jnp.asarray(candidate_status, dtype=jnp.int32),
    )
    screened = jax.tree.map(
        lambda value: jnp.expand_dims(jnp.asarray(value), axis=0),
        candidate,
    )

    monkeypatch.setattr(
        theory_solver_module,
        "_route_primal_seeds",
        lambda base_arg, task_arg, limit: (seed,),
    )
    monkeypatch.setattr(
        _ProbeRuntime,
        "screen_route_candidates",
        lambda self, candidates: screened,
    )

    def fake_rescue(runtime, rows, warm_starts):
        assert len(rows) == len(warm_starts) == 1
        runtime.counters["route_primal_rescue_batches"] += 1
        runtime.counters["route_primal_rescue_lanes"] += 1
        return (candidate,)

    monkeypatch.setattr(_ProbeRuntime, "rescue_route_primals", fake_rescue)
    solved = solve_event_stl_miqp(
        base,
        task,
        replace(
            solver_config(),
            max_nodes=1,
            literal_probe_rounds=0,
            primal_heuristic_attempts=0,
            primal_heuristic_candidates=1,
            route_primal_rescue_lanes=1,
            route_primal_rescue_iterations=8,
            accept_validated_max_iter_primals=accept_max_iter,
            relaxation_completion_attempts=0,
            relaxation_completion_polish_attempts=0,
        ),
    )

    assert solved.stats.route_primal_rescue_batches == 1
    assert solved.stats.route_primal_rescue_lanes == 1
    expected = candidate_valid and (
        candidate_status == MapsStatus.QP_CONVERGED or accept_max_iter
    )
    assert solved.stats.route_primal_rescue_validated_max_iter == int(
        expected and candidate_status == MapsStatus.MAX_ITER
    )
    assert solved.stats.route_primal_rescue_successes == int(expected)
    assert solved.stats.primal_heuristic_successes == 0
    assert (solved.trajectory is not None) is expected
    if expected:
        assert solved.validation is not None
        assert solved.validation.valid
        assert solved.stats.first_valid_incumbent_nodes == 0


@pytest.mark.parametrize(
    ("legacy_objective", "expected_objective", "expected_updates"),
    ((0.0, 0.0, 2), (20.0, 10.0, 1)),
)
def test_legacy_route_attempt_runs_after_rescue_and_only_improves_incumbent(
    monkeypatch,
    legacy_objective,
    expected_objective,
    expected_updates,
):
    task = EventGraphTask(
        name="route-rescue-legacy-order",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (0, 1),
                1,
                (box_predicate("origin", (0.0, 0.0), (0.1, 0.1)),),
            ),
        ),
    )
    base = make_base(controllable=False)
    seed = compile_schedule(
        base,
        task,
        EventGraphSchedule(
            schedule_id=0,
            assignments=(EventAssignment("target", 1, 0),),
            route_id=0,
            obstacle_faces=(),
        ),
    )
    solved_qp, _ = solve_osqp_node(base, seed.rows)
    rescue_result = solved_qp._replace(
        objective=jnp.asarray(10.0, dtype=jnp.float64),
        status=jnp.asarray(MapsStatus.MAX_ITER, dtype=jnp.int32),
    )
    legacy_result = solved_qp._replace(
        objective=jnp.asarray(legacy_objective, dtype=jnp.float64),
        status=jnp.asarray(MapsStatus.QP_CONVERGED, dtype=jnp.int32),
    )
    screened = jax.tree.map(
        lambda value: jnp.expand_dims(jnp.asarray(value), axis=0),
        rescue_result,
    )
    polish_calls = []

    monkeypatch.setattr(
        theory_solver_module,
        "_route_primal_seeds",
        lambda base_arg, task_arg, limit: (seed,),
    )
    monkeypatch.setattr(
        _ProbeRuntime,
        "screen_route_candidates",
        lambda self, candidates: screened,
    )

    def fake_rescue(runtime, rows, warm_starts):
        runtime.counters["route_primal_rescue_batches"] += 1
        runtime.counters["route_primal_rescue_lanes"] += 1
        return (rescue_result,)

    def fake_polish(runtime, rows, warm_start, *, primal_only=False):
        polish_calls.append(primal_only)
        return SimpleNamespace(probe=SimpleNamespace(result=legacy_result))

    monkeypatch.setattr(_ProbeRuntime, "rescue_route_primals", fake_rescue)
    monkeypatch.setattr(_ProbeRuntime, "polish", fake_polish)
    solved = solve_event_stl_miqp(
        base,
        task,
        replace(
            solver_config(),
            max_nodes=1,
            literal_probe_rounds=0,
            primal_heuristic_attempts=1,
            primal_heuristic_candidates=1,
            route_primal_rescue_lanes=1,
            route_primal_rescue_iterations=8,
            relaxation_completion_attempts=0,
            relaxation_completion_polish_attempts=0,
        ),
    )

    assert polish_calls == [False]
    assert solved.stats.route_primal_rescue_successes == 1
    assert solved.stats.route_primal_rescue_validated_max_iter == 1
    assert solved.stats.primal_heuristic_attempts == 1
    assert solved.stats.primal_heuristic_successes == 1
    assert solved.stats.incumbent_updates == expected_updates
    assert solved.objective == pytest.approx(expected_objective, abs=1e-12)


def test_mixed_polish_batch_is_fp64_validated_and_preserves_lane_order(
    monkeypatch,
):
    base, task, basis, rows = _heterogeneous_polish_problem()
    fp64_runtime = _ProbeRuntime(
        base,
        task,
        basis,
        solver_config(),
        _polish_counters(),
    )
    warm_starts = tuple(
        evaluation.probe.result for evaluation in fp64_runtime.solve(rows)
    )
    fp64_results = fp64_runtime.polish_batch(rows, warm_starts)
    counters = _polish_counters()
    mixed_config = replace(solver_config(), mixed_precision_polish=True)
    mixed_runtime = _ProbeRuntime(
        base,
        task,
        basis,
        mixed_config,
        counters,
    )
    original_validate = theory_solver_module.validate_qp_result
    validation_dtypes = []
    bound_verification_dtypes = []

    def record_validation(base, rows, result, **kwargs):
        validation_dtypes.append(
            (
                np.dtype(base.Q.dtype),
                np.dtype(rows.C.dtype),
                np.dtype(result.x.dtype),
            )
        )
        return original_validate(base, rows, result, **kwargs)

    original_bound_verifier = mixed_runtime.fp64_verifier_kernel

    def record_bound_verification(base, rows, dual, *args):
        bound_verification_dtypes.append(
            (np.dtype(base.Q.dtype), np.dtype(rows.C.dtype), np.dtype(dual.dtype))
        )
        return original_bound_verifier(base, rows, dual, *args)

    monkeypatch.setattr(
        theory_solver_module,
        "validate_qp_result",
        record_validation,
    )
    mixed_runtime.fp64_verifier_kernel = record_bound_verification

    mixed_results = mixed_runtime.polish_batch(rows, warm_starts)

    fp64_objectives = np.asarray(
        [float(evaluation.probe.result.objective) for evaluation in fp64_results]
    )
    mixed_objectives = np.asarray(
        [float(evaluation.probe.result.objective) for evaluation in mixed_results]
    )
    np.testing.assert_allclose(
        mixed_objectives,
        fp64_objectives,
        atol=2e-4,
        rtol=2e-4,
    )
    for row, evaluation in zip(rows, mixed_results):
        result = evaluation.probe.result
        assert MapsStatus(int(np.asarray(result.status))) == MapsStatus.VALIDATED_FEASIBLE
        assert validate_qp_result(
            base,
            row,
            result,
            tolerance=mixed_runtime.config.maps.original_tolerance,
        ).valid
        assert evaluation.lower_bound is not None
        objective = float(result.objective)
        allowance = mixed_config.objective_tolerance * max(1.0, abs(objective))
        assert evaluation.lower_bound <= objective + allowance
        for value in (result.x, result.u, result.w, result.y, result.objective):
            assert np.dtype(value.dtype) == np.dtype(np.float64)
    assert counters["fp32_polish_batches"] == 1
    assert counters["fp32_polish_lanes"] == 2
    assert counters["fp32_polish_accepted_lanes"] == 2
    assert counters["fp32_polish_factor_failures"] == 0
    assert counters["fp32_polish_numerical_rejections"] == 0
    assert counters["fp32_polish_primal_rejections"] == 0
    assert counters["fp32_polish_bound_rejections"] == 0
    assert counters["fp64_polish_recovery_batches"] == 0
    assert counters["fp64_polish_recoveries"] == 0
    fp64_dtypes = (np.dtype(np.float64),) * 3
    assert validation_dtypes == [fp64_dtypes] * len(rows)
    assert bound_verification_dtypes == [fp64_dtypes]


@pytest.mark.parametrize("failed_lanes", (1, 2))
def test_mixed_polish_factor_failures_recover_only_failed_lanes_in_fp64(
    monkeypatch,
    failed_lanes,
):
    base, task, basis, rows = _heterogeneous_polish_problem()
    reference_runtime = _ProbeRuntime(
        base,
        task,
        basis,
        solver_config(),
        _polish_counters(),
    )
    warm_starts = tuple(
        evaluation.probe.result for evaluation in reference_runtime.solve(rows)
    )
    reference = reference_runtime.polish_batch(rows, warm_starts)
    counters = _polish_counters()
    mixed_runtime = _ProbeRuntime(
        base,
        task,
        basis,
        replace(solver_config(), mixed_precision_polish=True),
        counters,
    )
    original = theory_solver_module.build_metric_factor
    fp32_attempts = []

    def fail_fp32(base, metric, rho, **kwargs):
        if np.dtype(base.Q.dtype) == np.dtype(np.float32):
            fp32_attempts.append(np.dtype(base.Q.dtype))
            if len(fp32_attempts) <= failed_lanes:
                raise NumericalFactorError("forced FP32 polish factor failure")
        return original(base, metric, rho, **kwargs)

    monkeypatch.setattr(theory_solver_module, "build_metric_factor", fail_fp32)

    recovered = mixed_runtime.polish_batch(rows, warm_starts)

    assert fp32_attempts == [np.dtype(np.float32)] * len(rows)
    np.testing.assert_allclose(
        [float(evaluation.probe.result.objective) for evaluation in recovered],
        [float(evaluation.probe.result.objective) for evaluation in reference],
        atol=1e-10,
        rtol=0.0,
    )
    assert [evaluation.status for evaluation in recovered] == [
        evaluation.status for evaluation in reference
    ]
    accepted_lanes = len(rows) - failed_lanes
    assert counters["fp32_polish_batches"] == int(accepted_lanes > 0)
    assert counters["fp32_polish_lanes"] == accepted_lanes
    assert counters["fp32_polish_accepted_lanes"] == accepted_lanes
    assert counters["fp32_polish_factor_failures"] == failed_lanes
    assert counters["fp64_polish_recovery_batches"] == 1
    assert counters["fp64_polish_recoveries"] == failed_lanes
    assert counters["exact_polish_batches"] == 1 + int(accepted_lanes > 0)
    assert counters["exact_polish_lanes"] == len(rows)
    result_statuses = [
        MapsStatus(int(np.asarray(evaluation.probe.result.status)))
        for evaluation in recovered
    ]
    assert result_statuses[:failed_lanes] == [
        MapsStatus.QP_CONVERGED
    ] * failed_lanes
    assert result_statuses[failed_lanes:] == [
        MapsStatus.VALIDATED_FEASIBLE
    ] * accepted_lanes


def test_mixed_polish_primal_rejection_reuses_finite_candidate_for_recovery(
    monkeypatch,
):
    base, task, basis, rows = _heterogeneous_polish_problem()
    warm_runtime = _ProbeRuntime(
        base,
        task,
        basis,
        solver_config(),
        _polish_counters(),
    )
    warm_starts = tuple(
        evaluation.probe.result for evaluation in warm_runtime.solve(rows)
    )
    counters = _polish_counters()
    runtime = _ProbeRuntime(
        base,
        task,
        basis,
        replace(solver_config(), mixed_precision_polish=True),
        counters,
    )
    original_validate = theory_solver_module.validate_qp_result
    validation_calls = 0

    def reject_first_candidate(*args, **kwargs):
        nonlocal validation_calls
        validation = original_validate(*args, **kwargs)
        validation_calls += 1
        return validation._replace(valid=False) if validation_calls == 1 else validation

    recovery_calls = []
    original_recovery = runtime._polish_batch_fp64

    def record_recovery(recovery_rows, recovery_warm_starts, primal_only):
        recovery_calls.append((recovery_warm_starts, primal_only))
        return original_recovery(recovery_rows, recovery_warm_starts, primal_only)

    monkeypatch.setattr(
        theory_solver_module,
        "validate_qp_result",
        reject_first_candidate,
    )
    monkeypatch.setattr(runtime, "_polish_batch_fp64", record_recovery)

    results = runtime.polish_batch(rows, warm_starts)

    assert len(results) == len(rows)
    assert len(recovery_calls) == 1
    recovered_warm_starts, recovered_primal_only = recovery_calls[0]
    assert len(recovered_warm_starts) == 1
    assert recovered_warm_starts[0] is not warm_starts[0]
    assert recovered_primal_only == (False,)
    assert counters["fp32_polish_primal_rejections"] == 1
    assert counters["fp64_polish_recoveries"] == 1


def test_gap_tolerance_uses_full_objective_offset():
    assert not _gap_closed(-90.0, -91.0, 0.01, 100.0)
    assert _gap_closed(-90.0, -90.05, 0.01, 100.0)


def test_strong_branch_choice_uses_complete_categorical_minimum():
    alternatives = tuple(
        box_predicate(f"target-{index}", (float(index), 0.0), (0.1, 0.1))
        for index in range(3)
    )
    task = EventGraphTask(
        name="strong-branch-choice",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent("three-way", (1, 1), 1, alternatives),
            TemporalEvent("two-way", (1, 1), 1, alternatives[:2]),
        ),
    )
    model = build_event_domain_model(task)
    node = _FrontierNode(7, 0, root_assignment(model), 1.0)
    probed_groups = {(7, 0), (7, 1)}
    option_bounds = {
        (7, 0, 0): 2.0,
        (7, 0, 1): 5.0,
        # Missing option 2 must fall back to the parent bound.
        (7, 1, 0): 3.0,
        (7, 1, 1): 4.0,
    }

    group, parent_bound = _strong_branch_choice(
        model,
        node,
        1.0,
        probed_groups,
        option_bounds,
    )

    assert group == 1
    assert parent_bound == 3.0


def test_strong_branch_bound_bucket_stabilizes_near_ties_without_rounding_bound():
    alternatives = tuple(
        box_predicate(f"target-{index}", (float(index), 0.0), (0.1, 0.1))
        for index in range(3)
    )
    task = EventGraphTask(
        name="strong-branch-bucket",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent("three-way", (1, 1), 1, alternatives),
            TemporalEvent("two-way", (1, 1), 1, alternatives[:2]),
        ),
    )
    model = build_event_domain_model(task)
    node = _FrontierNode(7, 0, root_assignment(model), 1.0)
    probed_groups = {(7, 0), (7, 1)}

    def bounds(group_zero: float, group_one: float):
        return {
            (7, 0, option): group_zero for option in range(3)
        } | {
            (7, 1, option): group_one for option in range(2)
        }

    raw_a, raw_bound_a = _strong_branch_choice(
        model,
        node,
        1.0,
        probed_groups,
        bounds(2.00004, 2.00003),
    )
    raw_b, raw_bound_b = _strong_branch_choice(
        model,
        node,
        1.0,
        probed_groups,
        bounds(2.00003, 2.00004),
    )
    bucket_a, bucket_bound_a = _strong_branch_choice(
        model,
        node,
        1.0,
        probed_groups,
        bounds(2.00004, 2.00003),
        1e-3,
    )
    bucket_b, bucket_bound_b = _strong_branch_choice(
        model,
        node,
        1.0,
        probed_groups,
        bounds(2.00003, 2.00004),
        1e-3,
    )

    assert (raw_a, raw_b) == (0, 1)
    assert (bucket_a, bucket_b) == (1, 1)
    assert raw_bound_a == raw_bound_b == 2.00004
    assert bucket_bound_a == bucket_bound_b == 2.00004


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
    assert solved.stats.setup_ms == pytest.approx(solved.stats.elapsed_ms)
    assert solved.stats.search_host_ms == 0.0
    assert solved.stats.probe_device_ms == 0.0
    assert solved.stats.polish_refinement_ms == 0.0
    assert solved.stats.validation_host_ms == 0.0

    traced = solve_event_stl_miqp(
        make_base(controllable=True),
        task,
        replace(solver_config(), record_anytime_trace=True),
    )
    assert traced.anytime_trace is not None
    assert [point.event for point in traced.anytime_trace.points] == [
        "solve_start",
        "solve_end",
    ]
    assert all(
        point.search_elapsed_ms is None for point in traced.anytime_trace.points
    )
    assert traced.stats.first_valid_incumbent_ms is None
    assert traced.stats.first_valid_incumbent_search_ms is None
    assert traced.stats.first_valid_incumbent_nodes is None


def test_anytime_trace_records_host_search_progress_without_changing_solution():
    task = EventGraphTask(
        name="anytime-host-trace",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
    )
    config = replace(
        solver_config(),
        literal_probe_rounds=0,
        primal_heuristic_attempts=0,
        primal_heuristic_candidates=0,
    )

    without_trace = solve_event_stl_miqp(
        make_base(controllable=True),
        task,
        config,
    )
    with_trace = solve_event_stl_miqp(
        make_base(controllable=True),
        task,
        replace(config, record_anytime_trace=True),
    )

    assert with_trace.status == without_trace.status
    assert with_trace.objective == pytest.approx(without_trace.objective)
    assert with_trace.lower_bound == pytest.approx(without_trace.lower_bound)
    assert with_trace.assignments == without_trace.assignments
    assert with_trace.obstacle_assignments == without_trace.obstacle_assignments
    trace_or_timing_fields = {
        "setup_ms",
        "search_host_ms",
        "probe_device_ms",
        "probe_metadata_transfer_ms",
        "polish_refinement_ms",
        "validation_host_ms",
        "elapsed_ms",
        "first_valid_incumbent_ms",
        "first_valid_incumbent_search_ms",
        "anytime_trace_points",
        "anytime_trace_truncated",
    }
    for stats_field in fields(with_trace.stats):
        if stats_field.name not in trace_or_timing_fields:
            assert getattr(with_trace.stats, stats_field.name) == getattr(
                without_trace.stats,
                stats_field.name,
            )
    assert without_trace.anytime_trace is None
    assert without_trace.stats.anytime_trace_points == 0
    trace = with_trace.anytime_trace
    assert trace is not None
    assert trace.max_points == 8192
    assert trace.truncated is False
    assert trace.points[0].event == "solve_start"
    assert trace.points[0].search_elapsed_ms is None
    assert trace.points[1].event == "search_start"
    assert trace.points[1].frontier_size == 1
    assert trace.points[-1].event == "solve_end"
    assert [point.sequence for point in trace.points] == list(
        range(len(trace.points))
    )
    assert any(point.event == "wave_end" for point in trace.points)
    assert any(point.event == "incumbent_update" for point in trace.points)
    final = trace.points[-1]
    assert final.objective == pytest.approx(with_trace.objective)
    assert final.lower_bound == pytest.approx(with_trace.lower_bound)
    assert final.relative_gap == pytest.approx(with_trace.relative_gap)
    wave = next(point for point in trace.points if point.event == "wave_end")
    assert wave.wave_page_nodes == 1
    assert wave.active_nodes == 1
    assert wave.admission_budget > 0
    assert wave.next_admission_budget > 0
    assert wave.numerical_parked_delta >= 0
    assert wave.fp64_recovery_delta >= 0
    wave_points = tuple(point for point in trace.points if point.event == "wave_end")
    assert sum(point.numerical_parked_delta for point in wave_points) == (
        with_trace.stats.numerical_nodes_parked
    )
    assert sum(point.fp64_recovery_delta for point in wave_points) == (
        with_trace.stats.fp64_probe_recoveries
    )
    assert with_trace.stats.first_valid_incumbent_ms is not None
    assert with_trace.stats.first_valid_incumbent_search_ms is not None
    assert with_trace.stats.first_valid_incumbent_nodes == 1
    assert with_trace.stats.anytime_trace_points == len(trace.points)


def test_anytime_trace_truncation_preserves_start_and_final_endpoint():
    task = EventGraphTask(
        name="anytime-truncated",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
    )
    solved = solve_event_stl_miqp(
        make_base(controllable=True),
        task,
        replace(
            solver_config(),
            literal_probe_rounds=0,
            primal_heuristic_attempts=0,
            primal_heuristic_candidates=0,
            record_anytime_trace=True,
            anytime_trace_max_points=4,
        ),
    )

    trace = solved.anytime_trace
    assert trace is not None
    assert len(trace.points) == 4
    assert trace.points[0].event == "solve_start"
    assert trace.points[-1].event == "solve_end"
    assert trace.truncated is True
    assert trace.points[-1].sequence >= len(trace.points)
    assert solved.stats.anytime_trace_truncated is True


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

    mixed = solve_event_stl_miqp(
        make_base(controllable=False),
        task,
        replace(
            solver_config(),
            mixed_precision_probes=True,
            device_batch_size=2,
        ),
    )
    assert mixed.status in (
        TheorySolveStatus.OPTIMAL,
        TheorySolveStatus.OPTIMAL_TOLERANCE,
    )
    assert mixed.assignments[0].alternative == 1
    assert mixed.stats.literal_cuts == 1
    assert mixed.stats.fp32_candidate_lanes > 0
    assert all(conflict.dtype == "float64" for conflict in mixed.conflicts)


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

    solved = solve_event_stl_miqp(
        base,
        task,
        replace(solver_config(), record_proof_trace=True),
    )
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
    assert solved.stats.strong_branch_bound_probes >= 2
    assert solved.stats.strong_branch_groups >= 1
    assert solved.proof_trace is not None
    assert solved.proof_trace.truncated is False
    assert solved.proof_trace.waves
    assert solved.proof_trace.branches
    branch_point = solved.proof_trace.branches[0]
    assert branch_point.branch_group_kind == "event"
    assert branch_point.branch_option_count == 2
    assert branch_point.child_bound_min <= branch_point.child_bound_median
    assert branch_point.child_bound_median <= branch_point.child_bound_max
    timing_total = sum(
        (
            solved.stats.setup_ms,
            solved.stats.search_host_ms,
            solved.stats.probe_device_ms,
            solved.stats.probe_metadata_transfer_ms,
            solved.stats.polish_refinement_ms,
            solved.stats.validation_host_ms,
        )
    )
    assert timing_total == pytest.approx(solved.stats.elapsed_ms, abs=1e-6)
    assert solved.stats.setup_ms > 0.0
    assert solved.stats.probe_device_ms > 0.0
    assert solved.stats.probe_metadata_transfer_ms >= 0.0
    assert solved.stats.search_host_ms >= 0.0
    assert solved.stats.validation_host_ms > 0.0

    without_lookahead = solve_event_stl_miqp(
        base,
        task,
        replace(solver_config(), literal_probe_rounds=0),
    )
    np.testing.assert_allclose(
        without_lookahead.objective,
        min(reference_objectives),
        atol=2e-5,
        rtol=0.0,
    )
    assert without_lookahead.lower_bound <= min(reference_objectives) + 2e-5
    assert without_lookahead.stats.strong_branch_groups == 0

    balanced = solve_event_stl_miqp(
        base,
        task,
        replace(solver_config(), branch_partition_strategy="balanced"),
    )
    np.testing.assert_allclose(
        balanced.objective,
        min(reference_objectives),
        atol=2e-5,
        rtol=0.0,
    )
    assert balanced.lower_bound <= balanced.objective
    assert balanced.relative_gap <= solver_config().objective_tolerance

    guided = solve_event_stl_miqp(
        base,
        task,
        replace(solver_config(), branch_partition_strategy="guided"),
    )
    np.testing.assert_allclose(
        guided.objective,
        min(reference_objectives),
        atol=2e-5,
        rtol=0.0,
    )
    assert guided.lower_bound <= guided.objective
    assert guided.relative_gap <= solver_config().objective_tolerance

    hybrid = solve_event_stl_miqp(
        base,
        task,
        replace(solver_config(), branch_partition_strategy="hybrid"),
    )
    np.testing.assert_allclose(
        hybrid.objective,
        min(reference_objectives),
        atol=2e-5,
        rtol=0.0,
    )
    assert hybrid.lower_bound <= hybrid.objective
    assert hybrid.relative_gap <= solver_config().objective_tolerance

    adaptive = solve_event_stl_miqp(
        base,
        task,
        replace(solver_config(), branch_partition_strategy="adaptive"),
    )
    np.testing.assert_allclose(
        adaptive.objective,
        min(reference_objectives),
        atol=2e-5,
        rtol=0.0,
    )
    assert adaptive.lower_bound <= adaptive.objective
    assert adaptive.relative_gap <= solver_config().objective_tolerance

    narrow_device = solve_event_stl_miqp(
        base,
        task,
        replace(
            solver_config(),
            frontier_wave_size=2,
            device_batch_size=1,
            child_admission_budget=1,
            adaptive_child_admission=True,
            primal_heuristic_attempts=0,
            primal_heuristic_candidates=0,
        ),
    )
    assert narrow_device.status in (
        TheorySolveStatus.OPTIMAL,
        TheorySolveStatus.OPTIMAL_TOLERANCE,
    )
    np.testing.assert_allclose(
        narrow_device.objective,
        min(reference_objectives),
        atol=2e-5,
        rtol=0.0,
    )
    assert narrow_device.stats.max_wave_nodes <= 2
    assert narrow_device.stats.branch_bundles_created >= 1
    assert narrow_device.stats.max_deferred_children >= 2
    assert narrow_device.stats.deferred_child_admissions >= 1
    assert narrow_device.stats.min_child_admission_budget == 1
    assert narrow_device.stats.max_child_admission_budget == 1

    mixed_precision = solve_event_stl_miqp(
        base,
        task,
        replace(
            solver_config(),
            mixed_precision_probes=True,
            mixed_precision_polish=True,
            frontier_wave_size=2,
            device_batch_size=2,
            child_admission_budget=1,
            primal_heuristic_attempts=0,
            primal_heuristic_candidates=0,
        ),
    )
    assert mixed_precision.status in (
        TheorySolveStatus.OPTIMAL,
        TheorySolveStatus.OPTIMAL_TOLERANCE,
    )
    np.testing.assert_allclose(
        mixed_precision.objective,
        min(reference_objectives),
        atol=2e-5,
        rtol=0.0,
    )
    assert mixed_precision.stats.fp32_candidate_batches > 0
    assert mixed_precision.stats.fp32_candidate_lanes > 0
    assert mixed_precision.stats.fp32_polish_lanes > 0
    assert (
        mixed_precision.stats.fp64_bound_verifications
        == mixed_precision.stats.fp32_candidate_lanes
    )
    assert (
        mixed_precision.stats.fp64_certificate_verifications
        == mixed_precision.stats.fp32_candidate_lanes
    )


def test_boundary_condensed_lazy_solver_matches_exact_small_reference():
    task = EventGraphTask(
        name="bcfs-lazy-objective-choice",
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
    baseline_config = replace(
        solver_config(),
        page_size=2,
        max_nodes=8,
        literal_probe_rounds=1,
        primal_heuristic_attempts=0,
        primal_heuristic_candidates=0,
    )
    lazy_config = replace(
        baseline_config,
        boundary_condensed_bounds=True,
        boundary_condensed_iterations=16,
    )

    baseline = solve_event_stl_miqp(base, task, baseline_config)
    prepared = prepare_event_stl_miqp(base, task, lazy_config)
    lazy = prepared.solve(base)

    assert prepared._boundary_condensed_family is not None
    assert lazy.status in (
        TheorySolveStatus.OPTIMAL,
        TheorySolveStatus.OPTIMAL_TOLERANCE,
    )
    np.testing.assert_allclose(lazy.objective, baseline.objective, atol=2e-5)
    assert lazy.lower_bound <= lazy.objective
    assert lazy.stats.boundary_condensed_lanes > 0
    assert lazy.stats.boundary_condensed_valid_lanes == (
        lazy.stats.boundary_condensed_lanes
    )
    assert lazy.stats.boundary_condensed_saved_probe_lanes > 0
    assert lazy.stats.boundary_condensed_fallback_lanes > 0
    assert lazy.stats.boundary_condensed_literal_lanes == 2
    assert lazy.stats.boundary_condensed_literal_fallback_lanes == 1
    assert lazy.stats.validated_leaves > 0


@pytest.mark.parametrize(
    ("force_max_iter", "accept_max_iter"),
    ((False, False), (True, True), (True, False)),
)
def test_partial_relaxation_completion_closes_exact_root_union(
    monkeypatch,
    force_max_iter,
    accept_max_iter,
):
    task = EventGraphTask(
        name="root-relaxation-completion",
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
                    box_predicate("origin", (0.0, 0.0), (0.1, 0.1)),
                    box_predicate("far", (2.0, 0.0), (0.1, 0.1)),
                ),
            ),
        ),
    )
    config = replace(
        solver_config(),
        literal_probe_rounds=0,
        primal_heuristic_attempts=0,
        relaxation_completion_attempts=1,
        relaxation_completion_max_unresolved_events=1,
        accept_validated_max_iter_primals=accept_max_iter,
    )
    if force_max_iter:
        config = replace(config, prepared_node_rows=False)
        original_solve = _ProbeRuntime.solve

        def return_validated_primal_as_max_iter(runtime, rows, need_full=None):
            evaluations = original_solve(runtime, rows, need_full)
            return tuple(
                replace(
                    evaluation,
                    status=MapsStatus.MAX_ITER,
                    probe=(
                        None
                        if evaluation.probe is None
                        else evaluation.probe._replace(
                            result=evaluation.probe.result._replace(
                                status=jnp.asarray(
                                    MapsStatus.MAX_ITER,
                                    dtype=jnp.int32,
                                )
                            )
                        )
                    ),
                )
                for evaluation in evaluations
            )

        monkeypatch.setattr(
            _ProbeRuntime,
            "solve",
            return_validated_primal_as_max_iter,
        )

    solved = solve_event_stl_miqp(make_base(controllable=True), task, config)

    if force_max_iter and not accept_max_iter:
        assert solved.stats.nodes_processed > 1
        assert solved.stats.relaxation_completion_attempts == 1
        assert solved.stats.relaxation_completion_successes == 0
        assert solved.stats.relaxation_completion_closures == 0
        assert solved.stats.relaxation_completion_validated_max_iter == 0
        return

    assert solved.status == TheorySolveStatus.OPTIMAL_TOLERANCE
    assert solved.assignments == (EventAssignment("target", 1, 0),)
    assert solved.objective == pytest.approx(0.0, abs=1e-8)
    assert solved.stats.nodes_created == 1
    assert solved.stats.nodes_processed == 1
    assert solved.stats.leaf_attempts == 0
    assert solved.stats.relaxation_completion_attempts == 1
    assert solved.stats.relaxation_completion_successes == 1
    assert solved.stats.relaxation_completion_closures == 1
    assert solved.stats.relaxation_completion_validated_max_iter == int(
        force_max_iter
    )


def test_partial_completion_without_closed_gap_still_partitions_all_children():
    task = EventGraphTask(
        name="open-root-relaxation-completion",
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
                    box_predicate("origin", (0.0, 0.0), (0.1, 0.1)),
                    box_predicate("far", (2.0, 0.0), (0.1, 0.1)),
                ),
            ),
        ),
    )
    config = replace(
        solver_config(),
        max_nodes=1,
        literal_probe_rounds=0,
        primal_heuristic_attempts=0,
        relaxation_completion_attempts=1,
        relaxation_completion_max_unresolved_events=1,
        objective_tolerance=1e-14,
    )

    solved = solve_event_stl_miqp(make_base(controllable=True), task, config)

    assert solved.status == TheorySolveStatus.NODE_LIMIT
    assert solved.trajectory is not None
    assert solved.stats.relaxation_completion_successes == 1
    assert solved.stats.relaxation_completion_closures == 0
    assert solved.stats.nodes_created == 1
    assert solved.stats.branch_bundles_created == 1
    assert solved.stats.max_deferred_children == 2


def test_event_fixed_relaxation_is_polished_before_lazy_obstacle_closure():
    task = EventGraphTask(
        name="event-fixed-polish",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (1, 1),
                1,
                (box_predicate("target-box", (1.0, 0.0), (0.1, 0.1)),),
            ),
        ),
        obstacles=(
            static_box_obstacle(
                "box",
                (2.0, 0.0),
                (0.2, 0.2),
                horizon=1,
                margin=0.0,
            ),
        ),
        control_limit=(5.0, 5.0),
    )
    config = replace(
        solver_config(),
        probe_iterations=1,
        literal_probe_rounds=0,
        primal_heuristic_attempts=0,
        relaxation_completion_attempts=1,
        relaxation_completion_polish_attempts=1,
        require_continuous_obstacle_validation=False,
    )

    solved = solve_event_stl_miqp(make_base(controllable=True), task, config)

    assert solved.status == TheorySolveStatus.OPTIMAL_TOLERANCE
    assert solved.stats.nodes_created == 1
    assert solved.stats.nodes_processed == 1
    assert solved.stats.relaxation_completion_attempts == 1
    assert solved.stats.relaxation_completion_polishes == 1
    assert solved.stats.relaxation_completion_successes == 1
    assert solved.stats.relaxation_completion_closures == 1
    assert solved.validation is not None
    assert solved.validation.sampled_obstacle_valid


def test_violation_guidance_changes_only_the_complete_branch_partition():
    task = EventGraphTask(
        name="violation-guidance",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "already-satisfied",
                (1, 1),
                1,
                (
                    box_predicate("origin", (0.0, 0.0), (0.1, 0.1)),
                    box_predicate("far-a", (2.0, 0.0), (0.1, 0.1)),
                    box_predicate("far-b", (3.0, 0.0), (0.1, 0.1)),
                ),
            ),
            TemporalEvent(
                "violated",
                (1, 1),
                1,
                (
                    box_predicate("far-c", (4.0, 0.0), (0.1, 0.1)),
                    box_predicate("far-d", (5.0, 0.0), (0.1, 0.1)),
                ),
            ),
        ),
    )
    config = replace(
        solver_config(),
        max_nodes=1,
        literal_probe_rounds=0,
        primal_heuristic_attempts=0,
        relaxation_completion_attempts=1,
        relaxation_completion_max_unresolved_events=2,
    )

    guided = solve_event_stl_miqp(make_base(controllable=True), task, config)
    default = solve_event_stl_miqp(
        make_base(controllable=True),
        task,
        replace(config, use_violation_branching=False),
    )

    assert guided.status == TheorySolveStatus.NODE_LIMIT
    assert guided.stats.violation_branch_choices == 1
    assert guided.stats.nodes_created == 1
    assert guided.stats.max_deferred_children == 2
    assert default.stats.violation_branch_choices == 0
    assert default.stats.nodes_created == 1
    assert default.stats.max_deferred_children == 3


def test_satisfied_completion_respects_learned_multiliteral_nogood():
    alternatives = (
        box_predicate("first", (0.0, 0.0), (0.1, 0.1)),
        box_predicate("second", (1.0, 0.0), (0.1, 0.1)),
    )
    task = EventGraphTask(
        name="completion-nogood",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent("left", (1, 1), 1, alternatives),
            TemporalEvent("right", (1, 1), 1, alternatives),
        ),
    )
    model = build_event_domain_model(task)

    completed = _complete_satisfied_state(
        model,
        root_assignment(model),
        [((0, 0), (1, 0))],
    )

    assert completed is not None
    selected = tuple(mask.bit_length() - 1 for mask in completed.allowed_masks)
    assert selected != (0, 0)
    assert all(mask.bit_count() == 1 for mask in completed.allowed_masks)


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

    strengthened_config = replace(
        config,
        event_reachability=True,
        root_option_bounds=True,
        root_option_bound_iterations=200,
        root_transition_bounds=True,
        root_segment_bounds=True,
        root_segment_cheap_iterations=100,
        root_segment_refine_iterations=300,
        root_segment_refine_rounds=1,
        root_segment_lazy_bounds=True,
        root_segment_lazy_activation_rounds=1,
        root_segment_lazy_max_classes=3,
        segment_frontier_refresh=True,
        segment_frontier_refresh_wave_size=2,
        segment_frontier_refresh_max_classes=16,
        mixed_precision_probes=True,
        bound_nogoods=True,
        conditional_bound_refresh=True,
        conditional_refresh_iterations=100,
        conditional_refresh_wave_size=2,
        conditional_refresh_max_nodes=4,
    )
    prepared = prepare_event_stl_miqp(base, task, strengthened_config)
    assert prepared._root_bound_table is not None
    segment_table = prepared._root_bound_table.segment
    assert segment_table is not None
    assert prepared._root_table_state_masks is not None
    segment_root_state = PartialAssignment(prepared._root_table_state_masks)
    segment_root_bound = segment_table.lower_bound(segment_root_state)
    assert segment_root_bound <= min(reference_objectives) + 1e-5
    chain_domains = tuple(
        tuple(
            option_index
            for option_index in range(mask.bit_length())
            if mask & (1 << option_index)
        )
        for group_index in segment_table.factor_maps.chain
        for mask in (segment_root_state.allowed_masks[group_index],)
    )
    for path in product(*chain_domains):
        masks = list(segment_root_state.allowed_masks)
        for group_index, option_index in zip(
            segment_table.factor_maps.chain,
            path,
        ):
            masks[group_index] = 1 << option_index
        restricted_bound = segment_table.lower_bound(
            PartialAssignment(tuple(masks))
        )
        assert restricted_bound >= segment_root_bound - 1e-10
    warm_numeric = prepared.measure_segment_warm_numeric()
    assert warm_numeric["cheap_class_lanes"] == len(
        segment_table.activated_classes
    )
    assert 0 < warm_numeric["activated_class_count"] < len(
        segment_table.problems
    )
    assert segment_table.analytic_class_count > 0
    assert warm_numeric["refined_class_count"] == len(
        segment_table.refined_classes
    )
    assert warm_numeric["total_numeric_seconds"] > 0.0
    assert warm_numeric["full_lower_bound"] <= min(reference_objectives) + 1e-5
    strengthened = prepared.solve(base)
    assert strengthened.status in (
        TheorySolveStatus.OPTIMAL,
        TheorySolveStatus.OPTIMAL_TOLERANCE,
    )
    np.testing.assert_allclose(
        strengthened.objective,
        min(reference_objectives),
        atol=3e-5,
        rtol=0.0,
    )
    assert strengthened.lower_bound >= solved.lower_bound - 1e-5
    assert strengthened.lower_bound <= strengthened.objective
    assert strengthened.stats.root_bound_table_lanes > 0
    assert strengthened.stats.root_bound_table_node_lifts > 0
    assert strengthened.stats.root_bound_table_cache_hits == 1
    assert strengthened.stats.transition_bound_table_lanes > 0
    assert (
        strengthened.stats.transition_bound_table_valid_lanes
        == strengthened.stats.transition_bound_table_lanes
    )
    assert strengthened.stats.segment_bound_raw_pairs > 0
    assert strengthened.stats.segment_bound_classes > 0
    assert strengthened.stats.segment_bound_valid_classes > 0
    assert strengthened.stats.segment_bound_refined_classes > 0
    assert strengthened.stats.segment_bound_frontier_refreshes > 0
    assert strengthened.stats.segment_bound_frontier_nodes > 0
    assert strengthened.stats.segment_bound_frontier_classes > 0
    assert strengthened.stats.segment_bound_dp_evaluations > 0
    assert (
        strengthened.stats.segment_bound_dp_lifts
        <= strengthened.stats.segment_bound_dp_evaluations
    )
    assert strengthened.stats.conditional_refresh_nodes > 0
    assert strengthened.stats.conditional_refresh_lanes > 0
    assert strengthened.validation is not None
    assert strengthened.validation.formula_valid
    strengthened_timing_total = sum(
        (
            strengthened.stats.setup_ms,
            strengthened.stats.search_host_ms,
            strengthened.stats.probe_device_ms,
            strengthened.stats.probe_metadata_transfer_ms,
            strengthened.stats.polish_refinement_ms,
            strengthened.stats.validation_host_ms,
        )
    )
    assert strengthened_timing_total == pytest.approx(
        strengthened.stats.elapsed_ms,
        abs=1e-6,
    )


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


def test_farkas_core_omits_singletons_outside_the_ray_support():
    task = EventGraphTask(
        name="farkas-core",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "first",
                (1, 1),
                1,
                (box_predicate("first-target", (0.0, 0.0), (0.1, 0.1)),),
            ),
            TemporalEvent(
                "second",
                (1, 1),
                1,
                (box_predicate("second-target", (1.0, 0.0), (0.1, 0.1)),),
            ),
        ),
    )
    base = make_base(controllable=True)
    model = build_event_domain_model(task, base=base)
    basis = compile_witness_probe_basis(base, task)
    state = root_assignment(model)
    active = np.asarray(basis.event_groups[0][0].rows.active, dtype=bool)
    stage, row = np.argwhere(active)[0]
    compiled = compile_witness_probe(
        task,
        basis,
        tuple(option[0] for option in model.options),
        probe_id=0,
    )

    core = _farkas_core_nogood(
        model,
        basis,
        state,
        ((int(stage), int(row), 1.0),),
        compiled.rows,
    )

    assert core == ((0, 0),)


def test_farkas_core_falls_back_when_actual_row_does_not_match_owner():
    task = EventGraphTask(
        name="farkas-core-row-mismatch",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "first",
                (1, 1),
                1,
                (box_predicate("first-target", (0.0, 0.0), (0.1, 0.1)),),
            ),
            TemporalEvent(
                "second",
                (1, 1),
                1,
                (box_predicate("second-target", (1.0, 0.0), (0.1, 0.1)),),
            ),
        ),
    )
    base = make_base(controllable=True)
    model = build_event_domain_model(task, base=base)
    basis = compile_witness_probe_basis(base, task)
    state = root_assignment(model)
    compiled = compile_witness_probe(
        task,
        basis,
        tuple(option[0] for option in model.options),
        probe_id=0,
    )
    active = np.asarray(basis.event_groups[0][0].rows.active, dtype=bool)
    stage, row = np.argwhere(active)[0]
    modified_C = np.asarray(compiled.rows.C).copy()
    modified_C[stage, row, 0] += 1.0
    mismatched = replace(compiled.rows, C=jnp.asarray(modified_C))

    core = _farkas_core_nogood(
        model,
        basis,
        state,
        ((int(stage), int(row), 1.0),),
        mismatched,
    )

    assert core == ((0, 0), (1, 0))


def test_farkas_core_allows_mandatory_only_empty_clause():
    task = EventGraphTask(
        name="farkas-core-mandatory",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
        always=(box_predicate("workspace", (0.0, 0.0), (1.0, 1.0)),),
    )
    base = make_base(controllable=True)
    model = build_event_domain_model(task, base=base)
    basis = compile_witness_probe_basis(base, task)
    state = root_assignment(model)
    active = np.asarray(basis.mandatory_rows.active, dtype=bool)
    stage, row = np.argwhere(active)[0]

    core = _farkas_core_nogood(
        model,
        basis,
        state,
        ((int(stage), int(row), 1.0),),
        basis.mandatory_rows,
    )

    assert core == ()


def _fake_fp64_probe_runtime(
    base,
    *,
    page_size,
    metadata_kernel,
    probe_kernel,
    bound_kernel,
):
    runtime = object.__new__(_ProbeRuntime)
    runtime.base = base
    runtime.config = SimpleNamespace(
        effective_node_batch_size=page_size,
        mixed_precision_probes=False,
    )
    runtime.metric = None
    runtime.factor = SimpleNamespace(rho=1.0)
    runtime.dual_factor = None
    runtime.strong_convexity = None
    runtime.counters = {
        "probe_batches": 0,
        "probe_lanes": 0,
        "padded_lanes": 0,
        "materialization_replays": 0,
        "probe_metadata_transfers": 0,
    }
    runtime.metadata_kernel = metadata_kernel
    runtime.probe_kernel = probe_kernel
    runtime.bound_kernel = bound_kernel
    return runtime


def test_fp64_macro_wave_aggregates_multi_page_metadata_and_preserves_order(
    monkeypatch,
):
    base = make_base(controllable=True)
    task = EventGraphTask(
        name="fp64-macro-wave-order",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
    )
    row = compile_witness_probe_basis(base, task).mandatory_rows
    metadata_calls = []
    block_calls = []

    def metadata_kernel(*args):
        page_index = len(metadata_calls)
        metadata_calls.append(page_index)
        return (
            jnp.asarray(
                [MapsStatus.QP_CONVERGED, MapsStatus.MAX_ITER],
                dtype=jnp.int32,
            ),
            jnp.zeros((2,), dtype=bool),
            jnp.zeros((2,), dtype=bool),
            jnp.ones((2,), dtype=bool),
            jnp.asarray(
                [2.0 * page_index, 2.0 * page_index + 1.0],
                dtype=jnp.float64,
            ),
        )

    runtime = _fake_fp64_probe_runtime(
        base,
        page_size=2,
        metadata_kernel=metadata_kernel,
        probe_kernel=lambda *args: pytest.fail("unexpected probe replay"),
        bound_kernel=lambda *args: pytest.fail("unexpected bound replay"),
    )
    monkeypatch.setattr(
        theory_solver_module,
        "_block_until_ready_tree",
        lambda value: block_calls.append(value),
    )

    evaluations = runtime.solve((row,) * 5, need_full=(False,) * 5)

    assert metadata_calls == [0, 1, 2]
    assert len(block_calls) == 1
    assert runtime.counters == {
        "probe_batches": 3,
        "probe_lanes": 5,
        "padded_lanes": 1,
        "materialization_replays": 0,
        "probe_metadata_transfers": 1,
    }
    assert [evaluation.status for evaluation in evaluations] == [
        MapsStatus.QP_CONVERGED,
        MapsStatus.MAX_ITER,
        MapsStatus.QP_CONVERGED,
        MapsStatus.MAX_ITER,
        MapsStatus.QP_CONVERGED,
    ]
    assert [evaluation.lower_bound for evaluation in evaluations] == [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
    ]
    assert all(evaluation.probe is None for evaluation in evaluations)


def test_fp64_macro_wave_aggregates_certificate_replays_and_uses_replay_metadata(
    monkeypatch,
):
    base = make_base(controllable=True)
    task = EventGraphTask(
        name="fp64-macro-wave-replays",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
    )
    row = compile_witness_probe_basis(base, task).mandatory_rows
    initial_certificates = (
        (True, False),
        (False, False),
        (True, False),
    )
    initial_statuses = (
        (MapsStatus.QP_INFEASIBLE, MapsStatus.MAX_ITER),
        (MapsStatus.MAX_ITER, MapsStatus.QP_CONVERGED),
        (MapsStatus.QP_INFEASIBLE, MapsStatus.MAX_ITER),
    )
    metadata_calls = []
    probe_calls = []
    bound_calls = []
    block_calls = []

    def metadata_kernel(*args):
        page_index = len(metadata_calls)
        metadata_calls.append(page_index)
        return (
            jnp.asarray(initial_statuses[page_index], dtype=jnp.int32),
            jnp.asarray(initial_certificates[page_index]),
            jnp.zeros((2,), dtype=bool),
            jnp.ones((2,), dtype=bool),
            jnp.asarray(
                [-1.0 - 2.0 * page_index, -2.0 - 2.0 * page_index],
                dtype=jnp.float64,
            ),
        )

    def probe_kernel(*args):
        replay_index = len(probe_calls)
        probe_calls.append(replay_index)
        status = (
            MapsStatus.QP_CONVERGED
            if replay_index == 0
            else MapsStatus.MAX_ITER
        )
        return SimpleNamespace(
            result=SimpleNamespace(
                status=jnp.full((2,), status, dtype=jnp.int32),
                y=jnp.zeros((2,) + row.lb.shape, dtype=jnp.float64),
            ),
            certificate=SimpleNamespace(certified=jnp.zeros((2,), dtype=bool)),
            numerical_conflict=jnp.zeros((2,), dtype=bool),
        )

    def bound_kernel(*args):
        replay_index = len(bound_calls)
        bound_calls.append(replay_index)
        start = -10.0 if replay_index == 0 else -20.0
        return SimpleNamespace(
            valid=jnp.ones((2,), dtype=bool),
            value=jnp.asarray([start, start - 1.0], dtype=jnp.float64),
        )

    runtime = _fake_fp64_probe_runtime(
        base,
        page_size=2,
        metadata_kernel=metadata_kernel,
        probe_kernel=probe_kernel,
        bound_kernel=bound_kernel,
    )
    monkeypatch.setattr(
        theory_solver_module,
        "_block_until_ready_tree",
        lambda value: block_calls.append(value),
    )

    evaluations = runtime.solve((row,) * 5, need_full=(False,) * 5)

    assert metadata_calls == [0, 1, 2]
    assert probe_calls == [0, 1]
    assert bound_calls == [0, 1]
    assert len(block_calls) == 2
    assert runtime.counters == {
        "probe_batches": 5,
        "probe_lanes": 8,
        "padded_lanes": 2,
        "materialization_replays": 2,
        "probe_metadata_transfers": 2,
    }
    assert [evaluation.status for evaluation in evaluations] == [
        MapsStatus.QP_CONVERGED,
        MapsStatus.QP_CONVERGED,
        MapsStatus.MAX_ITER,
        MapsStatus.QP_CONVERGED,
        MapsStatus.MAX_ITER,
    ]
    assert [evaluation.lower_bound for evaluation in evaluations] == [
        -10.0,
        -11.0,
        -3.0,
        -4.0,
        -20.0,
    ]
    assert all(not evaluation.certified for evaluation in evaluations)
    assert all(evaluation.probe is None for evaluation in evaluations)


def test_materialization_replay_uses_replay_certificate_metadata():
    base = make_base(controllable=True)
    task = EventGraphTask(
        name="replay-metadata",
        horizon=1,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(),
    )
    rows = compile_witness_probe_basis(base, task).mandatory_rows
    runtime = object.__new__(_ProbeRuntime)
    runtime.base = base
    runtime.config = SimpleNamespace(
        effective_node_batch_size=1,
        mixed_precision_probes=False,
    )
    runtime.metric = None
    runtime.factor = SimpleNamespace(rho=1.0)
    runtime.dual_factor = None
    runtime.strong_convexity = None
    runtime.counters = {
        "probe_batches": 0,
        "probe_lanes": 0,
        "padded_lanes": 0,
        "materialization_replays": 0,
    }
    runtime.metadata_kernel = lambda *args: (
        jnp.asarray([MapsStatus.QP_INFEASIBLE], dtype=jnp.int32),
        jnp.asarray([True]),
        jnp.asarray([False]),
        jnp.asarray([True]),
        jnp.asarray([-1.0]),
    )
    runtime.probe_kernel = lambda *args: SimpleNamespace(
        result=SimpleNamespace(
            status=jnp.asarray([MapsStatus.QP_CONVERGED], dtype=jnp.int32),
            y=jnp.zeros((1,) + rows.lb.shape, dtype=jnp.float64),
        ),
        certificate=SimpleNamespace(certified=jnp.asarray([False])),
        numerical_conflict=jnp.asarray([False]),
    )
    runtime.bound_kernel = lambda *args: SimpleNamespace(
        valid=jnp.asarray([True]),
        value=jnp.asarray([-0.5]),
    )

    evaluation = runtime.solve((rows,), need_full=(False,))[0]

    assert evaluation.status == MapsStatus.QP_CONVERGED
    assert not evaluation.certified
    assert evaluation.probe is None
    assert evaluation.lower_bound == pytest.approx(-0.5)
    assert runtime.counters["materialization_replays"] == 1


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


@pytest.mark.parametrize("mixed_precision_probes", (False, True))
def test_batched_route_screen_builds_a_strictly_validated_root_incumbent(
    mixed_precision_probes,
):
    horizon = 8
    task = EventGraphTask(
        name="route-screen-root-incumbent",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=0.5,
        events=(
            TemporalEvent(
                "goal",
                (horizon, horizon),
                1,
                (box_predicate("goal-box", (2.0, 0.0), (0.15, 0.15)),),
            ),
        ),
        obstacles=(
            static_box_obstacle(
                "box",
                (0.0, 0.0),
                (0.2, 0.2),
                horizon=horizon,
                margin=0.0,
            ),
        ),
        control_limit=(4.0, 4.0),
        velocity_limit=(4.0, 4.0),
    )
    base = make_double_integrator_base(
        horizon,
        task.dt,
        initial=(-2.0, 0.0, 0.0, 0.0),
        goal=(2.0, 0.0, 0.0, 0.0),
    )
    config = TheorySolverConfig(
        maps=MapsConfig(
            rho_ladder=(1.0,),
            max_iterations=160,
            screen_iterations=16,
            polish_iterations=500,
            eps_abs=1e-7,
            eps_rel=1e-7,
            original_tolerance=1e-5,
        ),
        page_size=4,
        mixed_precision_probes=mixed_precision_probes,
        max_nodes=1,
        probe_iterations=160,
        literal_probe_rounds=0,
        primal_heuristic_attempts=3,
        primal_heuristic_candidates=3,
        relaxation_completion_attempts=0,
        leaf_polish_iterations=800,
    )

    solved = solve_event_stl_miqp(base, task, config)

    assert solved.status == TheorySolveStatus.NODE_LIMIT
    assert solved.trajectory is not None
    assert solved.validation is not None
    assert solved.validation.valid
    assert solved.validation.continuous_obstacle_valid
    assert solved.stats.primal_screen_candidates == 3
    assert solved.stats.primal_screen_batches == 1
    assert solved.stats.primal_heuristic_attempts >= 1
    assert solved.stats.primal_heuristic_successes == 1
    assert solved.stats.route_primal_rescue_batches == 0
    assert solved.stats.route_primal_rescue_lanes == 0
    assert solved.stats.route_primal_rescue_validated_max_iter == 0
    assert solved.stats.route_primal_rescue_successes == 0
    assert len(solved.obstacle_assignments) == horizon + 1
    exact_rows = compile_witness_probe(
        task,
        compile_witness_probe_basis(base, task),
        solved.assignments,
        solved.obstacle_assignments,
        probe_id=-1,
    ).rows
    assert validate_qp_result(
        base,
        exact_rows,
        solved.trajectory,
        tolerance=config.maps.original_tolerance,
    ).valid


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
        literal_probe_rounds=0,
        relaxation_completion_attempts=1,
        require_continuous_obstacle_validation=False,
    )
    solved = solve_event_stl_miqp(base, task, config)

    assert solved.status == TheorySolveStatus.OPTIMAL_TOLERANCE
    assert len(solved.obstacle_assignments) == 2
    assert solved.validation is not None
    assert solved.validation.sampled_obstacle_valid
    assert solved.stats.relaxation_completion_closures == 1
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
    assert continuous.stats.relaxation_completion_closures == 0
