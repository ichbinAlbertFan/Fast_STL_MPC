from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

jax.config.update("jax_enable_x64", True)

from primal_dual_ilqr.maps_rss import (
    BaseQP,
    FamilyScaling,
    MapsConfig,
    MapsState,
    MapsStatus,
    NodeRows,
    apply_base_scaling,
    apply_family_scaling,
    apply_node_scaling,
    apply_rows,
    build_exact_polish_metric_factor,
    build_exact_polish_metric_factor_batch_kernel,
    build_factor_ladder,
    build_family_gershgorin_envelope,
    build_family_ruiz_scaling,
    build_group_gershgorin_envelope,
    build_maps_batch_kernel,
    build_metric_factor,
    exact_gram_metric,
    exact_top_k_polish,
    initialize_maps_state,
    linearize_circle_rows,
    mark_validated,
    merge_rows,
    original_candidate_score,
    original_candidate_scores,
    quadratic_objective,
    repair_envelope_roundoff,
    rescale_scaled_dual,
    scale_state,
    select_validated_incumbent,
    semi_proximal_linear_terms,
    solve_maps_node,
    solve_maps_with_rho_ladder,
    stack_nodes,
    unscale_result,
    unscale_state,
    validate_circle_trajectory,
    validate_qp_result,
    verify_envelope,
)
from primal_dual_ilqr.admm_tvlqr import (
    precompute_metric_factors,
    solve_affine_with_metric_factors,
)


def make_base(T: int = 5) -> BaseQP:
    nx = 2
    nu = 1
    dt = 0.2
    A = jnp.tile(jnp.array([[[1.0, dt], [0.0, 1.0]]]), (T, 1, 1))
    B = jnp.tile(jnp.array([[[0.5 * dt * dt], [dt]]]), (T, 1, 1))
    Q_stage = jnp.diag(jnp.array([0.5, 0.1]))
    Q_terminal = jnp.diag(jnp.array([6.0, 1.0]))
    Q = jnp.tile(Q_stage[None, :, :], (T + 1, 1, 1)).at[-1].set(Q_terminal)
    reference = jnp.array([0.8, 0.0])
    q = -jnp.einsum("tij,j->ti", Q, reference)
    R = jnp.tile(jnp.array([[[0.2]]]), (T, 1, 1))
    r = jnp.zeros((T, nu))
    M = jnp.zeros((T, nx, nu))
    c = jnp.zeros((T + 1, nx)).at[0].set(jnp.array([0.0, 0.0]))
    return BaseQP(Q=Q, q=q, R=R, r=r, M=M, A=A, B=B, c=c)


def make_rows(base: BaseQP, schedule_id: int = 0, angle: float = 0.0) -> NodeRows:
    T = base.A.shape[0]
    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    m_cap = 3
    C = jnp.zeros((T + 1, m_cap, nx))
    D = jnp.zeros((T + 1, m_cap, nu))
    lb = jnp.full((T + 1, m_cap), -jnp.inf)
    ub = jnp.full((T + 1, m_cap), jnp.inf)
    active = jnp.zeros((T + 1, m_cap), dtype=bool)

    direction = jnp.array([np.cos(angle), np.sin(angle)])
    C = C.at[:, 0, :].set(direction)
    lb = lb.at[:, 0].set(-0.75)
    ub = ub.at[:, 0].set(0.62)
    active = active.at[:, 0].set(True)

    C = C.at[:, 1, 1].set(1.0)
    lb = lb.at[:, 1].set(-1.2)
    ub = ub.at[:, 1].set(1.2)
    active = active.at[:, 1].set(True)

    D = D.at[:-1, 2, 0].set(1.0)
    lb = lb.at[:-1, 2].set(-0.45)
    ub = ub.at[:-1, 2].set(0.45)
    active = active.at[:-1, 2].set(True)
    return NodeRows(C, D, lb, ub, active, jnp.asarray(schedule_id, dtype=jnp.int32))


def dense_affine_lqr_solve(base: BaseQP, factor, q_linear, r_linear):
    T = base.A.shape[0]
    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    state_size = (T + 1) * nx
    variable_size = state_size + T * nu
    equality_size = (T + 1) * nx
    H = np.zeros((variable_size, variable_size))
    h = np.zeros(variable_size)

    def xs(stage):
        return slice(stage * nx, (stage + 1) * nx)

    def us(stage):
        start = state_size + stage * nu
        return slice(start, start + nu)

    for stage in range(T + 1):
        H[xs(stage), xs(stage)] = np.asarray(factor.tilde_Q[stage])
        h[xs(stage)] = np.asarray(q_linear[stage])
    for stage in range(T):
        H[us(stage), us(stage)] = np.asarray(factor.tilde_R[stage])
        H[xs(stage), us(stage)] = np.asarray(factor.tilde_M[stage])
        H[us(stage), xs(stage)] = np.asarray(factor.tilde_M[stage]).T
        h[us(stage)] = np.asarray(r_linear[stage])

    dynamics = np.zeros((equality_size, variable_size))
    rhs = np.zeros(equality_size)
    dynamics[:nx, xs(0)] = np.eye(nx)
    rhs[:nx] = np.asarray(base.c[0])
    for stage in range(T):
        row = slice((stage + 1) * nx, (stage + 2) * nx)
        dynamics[row, xs(stage + 1)] = np.eye(nx)
        dynamics[row, xs(stage)] = -np.asarray(base.A[stage])
        dynamics[row, us(stage)] = -np.asarray(base.B[stage])
        rhs[row] = np.asarray(base.c[stage + 1])

    kkt = np.block(
        [
            [H, dynamics.T],
            [dynamics, np.zeros((equality_size, equality_size))],
        ]
    )
    solution = np.linalg.solve(kkt, np.concatenate([-h, rhs]))[:variable_size]
    x = solution[:state_size].reshape(T + 1, nx)
    u = solution[state_size:].reshape(T, nu)
    return x, u


def row_part(
    base: BaseQP,
    *,
    state_direction=None,
    control_direction=None,
    magnitude: float = 1.0,
    schedule_id: int = 0,
) -> NodeRows:
    T = base.A.shape[0]
    C = jnp.zeros((T + 1, 1, base.Q.shape[-1]))
    D = jnp.zeros((T + 1, 1, base.R.shape[-1]))
    active = jnp.zeros((T + 1, 1), dtype=bool)
    if state_direction is not None:
        C = C.at[:, 0, :].set(magnitude * jnp.asarray(state_direction))
        active = active.at[:, 0].set(True)
    if control_direction is not None:
        D = D.at[:-1, 0, :].set(magnitude * jnp.asarray(control_direction))
        active = active.at[:-1, 0].set(True)
    lb = jnp.where(active, -1.0, -jnp.inf)
    ub = jnp.where(active, 1.0, jnp.inf)
    return NodeRows(C, D, lb, ub, active, jnp.asarray(schedule_id, dtype=jnp.int32))


def test_primal_rhs_matches_dense_kkt():
    base = make_base(T=3)
    rows = make_rows(base)
    alternative = make_rows(base, schedule_id=1, angle=np.pi / 4.0)
    metric = build_family_gershgorin_envelope((rows, alternative))
    assert verify_envelope(metric, (rows, alternative), 1e-10).valid
    factor = build_metric_factor(base, metric, rho=1.3)
    state = initialize_maps_state(base, rows)
    state = state._replace(y=jnp.where(rows.active, 0.07, 0.0))
    q_linear, r_linear = semi_proximal_linear_terms(
        base, rows, metric, state, factor.rho
    )

    x_cached, u_cached, _ = solve_affine_with_metric_factors(
        factor, q_linear, r_linear
    )
    x_dense, u_dense = dense_affine_lqr_solve(base, factor, q_linear, r_linear)
    np.testing.assert_allclose(x_cached, x_dense, atol=2e-9, rtol=2e-9)
    np.testing.assert_allclose(u_cached[:-1], u_dense, atol=2e-9, rtol=2e-9)


def test_batched_exact_polish_setup_matches_serial_stage_local_factors():
    base = make_base(T=4)
    first = make_rows(base, schedule_id=0)
    changed_stage = 2
    second = replace(
        first,
        C=first.C.at[changed_stage, 0, 0].add(0.25),
        schedule_id=jnp.asarray(1, dtype=jnp.int32),
    )
    inactive_garbage = replace(
        first,
        C=first.C.at[-1, 2, 0].set(1e6),
        D=first.D.at[-1, 2, 0].set(-1e6),
        schedule_id=jnp.asarray(2, dtype=jnp.int32),
    )
    rows = (first, second, inactive_garbage)
    rho = 1.3
    cfg = MapsConfig()

    metrics, factors, info = build_exact_polish_metric_factor_batch_kernel()(
        base,
        stack_nodes(rows),
        rho,
        cfg.jitter_max,
    )

    assert np.all(np.asarray(info.input_finite))
    assert np.all(np.asarray(info.jitter_within_limit))
    assert np.all(np.asarray(info.factor_finite))
    assert np.all(np.asarray(info.valid))
    for index, row in enumerate(rows):
        serial_metric, serial_factor = build_exact_polish_metric_factor(
            cfg,
            base,
            row,
            rho=rho,
        )
        batched_metric = jax.tree.map(lambda value: value[index], metrics)
        batched_factor = jax.tree.map(lambda value: value[index], factors)
        for actual, expected in zip(
            jax.tree.leaves((batched_metric, batched_factor)),
            jax.tree.leaves((serial_metric, serial_factor)),
        ):
            np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(
            info.required_jitter[index],
            serial_factor.jitter,
            atol=1e-15,
            rtol=0.0,
        )

    changed_metric_stages = np.any(
        np.asarray(metrics.Exx[1] != metrics.Exx[0]),
        axis=(-2, -1),
    )
    changed_tilde_stages = np.any(
        np.asarray(factors.tilde_Q[1] != factors.tilde_Q[0]),
        axis=(-2, -1),
    )
    expected_stages = np.zeros(base.A.shape[0] + 1, dtype=bool)
    expected_stages[changed_stage] = True
    np.testing.assert_array_equal(changed_metric_stages, expected_stages)
    np.testing.assert_array_equal(changed_tilde_stages, expected_stages)
    for value in jax.tree.leaves((metrics, factors)):
        np.testing.assert_allclose(
            value[0],
            value[2],
            atol=0.0,
            rtol=0.0,
        )


def test_batched_exact_polish_setup_isolates_invalid_lanes():
    base = make_base(T=3)
    base = replace(base, R=jnp.zeros_like(base.R))
    good = make_rows(base, schedule_id=0)
    nonfinite = replace(
        good,
        C=good.C.at[0, 0, 0].set(jnp.nan),
        schedule_id=jnp.asarray(1, dtype=jnp.int32),
    )
    over_jitter_limit = replace(
        good,
        D=jnp.zeros_like(good.D),
        schedule_id=jnp.asarray(2, dtype=jnp.int32),
    )
    cfg = MapsConfig(jitter_max=0.0)

    metrics, factors, info = build_exact_polish_metric_factor_batch_kernel()(
        base,
        stack_nodes((good, nonfinite, over_jitter_limit)),
        1.0,
        cfg.jitter_max,
    )

    np.testing.assert_array_equal(info.input_finite, [True, False, True])
    np.testing.assert_array_equal(
        info.jitter_within_limit,
        [True, False, False],
    )
    np.testing.assert_array_equal(info.factor_finite, [True, True, True])
    np.testing.assert_array_equal(info.valid, [True, False, False])
    assert np.isinf(float(info.required_jitter[1]))
    assert float(info.required_jitter[2]) > cfg.jitter_max

    serial_metric, serial_factor = build_exact_polish_metric_factor(
        cfg,
        base,
        good,
    )
    for actual, expected in zip(
        jax.tree.leaves(
            (
                jax.tree.map(lambda value: value[0], metrics),
                jax.tree.map(lambda value: value[0], factors),
            )
        ),
        jax.tree.leaves((serial_metric, serial_factor)),
    ):
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)

    for metric_value in jax.tree.leaves(metrics):
        np.testing.assert_array_equal(metric_value[1:], 0.0)
    for factor_value in jax.tree.leaves(factors):
        assert np.all(np.isfinite(np.asarray(factor_value)))


def test_fixed_point_matches_exact_gram_admm():
    base = make_base()
    rows = make_rows(base)
    alternatives = (
        rows,
        make_rows(base, schedule_id=1, angle=np.pi / 6.0),
        make_rows(base, schedule_id=2, angle=-np.pi / 5.0),
    )
    shared_metric = repair_envelope_roundoff(
        build_family_gershgorin_envelope(alternatives), alternatives, tol=1e-10
    )
    exact_metric = exact_gram_metric(rows)
    cfg = MapsConfig(max_iterations=1800, eps_abs=2e-8, eps_rel=2e-8)
    exact = solve_maps_node(
        cfg, base, rows, exact_metric, build_metric_factor(base, exact_metric, 1.0)
    )
    shared = solve_maps_node(
        cfg, base, rows, shared_metric, build_metric_factor(base, shared_metric, 1.0)
    )

    assert MapsStatus(int(exact.status)) == MapsStatus.QP_CONVERGED
    assert MapsStatus(int(shared.status)) == MapsStatus.QP_CONVERGED
    np.testing.assert_allclose(shared.x, exact.x, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(shared.u, exact.u, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(shared.objective, exact.objective, atol=2e-6, rtol=2e-6)
    assert validate_qp_result(base, rows, shared, tolerance=3e-6).valid


def test_forced_factor_jitter_preserves_original_qp_fixed_point():
    base = make_base(T=4)
    rows = make_rows(base)
    metric = exact_gram_metric(rows)
    reference_factor = build_metric_factor(base, metric, rho=1.0)
    jittered_factor = precompute_metric_factors(
        base.Q,
        base.q,
        base.R,
        base.r,
        base.M,
        base.A,
        base.B,
        base.c,
        metric.Exx,
        metric.Euu,
        metric.Exu,
        1.0,
        jitter=5e-2,
    )
    cfg = MapsConfig(max_iterations=2500, eps_abs=2e-8, eps_rel=2e-8)
    reference = solve_maps_node(cfg, base, rows, metric, reference_factor)
    jittered = solve_maps_node(cfg, base, rows, metric, jittered_factor)

    assert MapsStatus(int(reference.status)) == MapsStatus.QP_CONVERGED
    assert MapsStatus(int(jittered.status)) == MapsStatus.QP_CONVERGED
    np.testing.assert_allclose(jittered.x, reference.x, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(jittered.u, reference.u, atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(
        jittered.objective, reference.objective, atol=2e-6, rtol=2e-6
    )


def test_original_candidate_score_ignores_family_scaled_residual_fields():
    base = make_base(T=4)
    rows = make_rows(base)
    state = initialize_maps_state(base, rows)
    template = solve_maps_node(
        MapsConfig(max_iterations=1),
        base,
        rows,
        exact_gram_metric(rows),
        build_metric_factor(base, exact_gram_metric(rows), 1.0),
        state,
        screened=True,
    )
    first = template._replace(
        primal_residual=jnp.asarray(1e-9),
        dual_residual=jnp.asarray(1e6),
    )
    second = template._replace(
        primal_residual=jnp.asarray(1e5),
        dual_residual=jnp.asarray(1e-10),
    )
    assert original_candidate_score(base, rows, first) == original_candidate_score(
        base, rows, second
    )
    batch = jax.tree.map(lambda value: jnp.stack((value, value)), first)
    expected = original_candidate_score(base, rows, first)
    np.testing.assert_allclose(
        original_candidate_scores(base, (rows, rows), batch),
        (expected, expected),
    )


def test_group_envelope_psd_coverage_and_rejects_unknown_row():
    base = make_base(T=3)
    mandatory = row_part(base, control_direction=[1.0], schedule_id=100)
    group_one = (
        row_part(base, state_direction=[1.0, 0.0], schedule_id=1),
        row_part(base, state_direction=[0.0, 1.0], schedule_id=2),
    )
    group_two = (
        row_part(base, state_direction=[1.0, 1.0], schedule_id=3),
        row_part(base, state_direction=[1.0, -1.0], schedule_id=4),
    )
    metric = build_group_gershgorin_envelope(mandatory, (group_one, group_two))
    covered = tuple(
        merge_rows((mandatory, first, second), m_cap=3, schedule_id=index)
        for index, (first, second) in enumerate(product(group_one, group_two))
    )
    check = verify_envelope(metric, covered, tol=1e-10)
    assert check.valid, check
    assert check.worst_eigenvalue >= -1e-10

    outside = row_part(
        base, state_direction=[1.0, 0.0], magnitude=10.0, schedule_id=99
    )
    outside_node = merge_rows((mandatory, outside), m_cap=2, schedule_id=99)
    rejected = verify_envelope(metric, (outside_node,), tol=1e-10)
    assert not rejected.valid
    assert rejected.worst_schedule_id == 99


def test_family_ruiz_round_trip_and_original_residual():
    base = make_base(T=4)
    rows = make_rows(base)
    imposed = FamilyScaling(
        Sx=jnp.array([1e-2, 1e2]),
        Su=jnp.array([1e1]),
        row_scale=jnp.tile(jnp.array([[1e-1, 1e1, 1e-1]]), (5, 1)),
        objective_scale=jnp.array(1.0),
    )
    ill_base = apply_base_scaling(base, imposed)
    ill_rows = apply_node_scaling(rows, imposed)
    scaling = build_family_ruiz_scaling(ill_base, (ill_rows,), iterations=6)
    scaled_base, (scaled_rows,) = apply_family_scaling(
        ill_base, (ill_rows,), scaling
    )

    state = initialize_maps_state(ill_base, ill_rows)
    round_trip = unscale_state(scale_state(state, scaling), scaling)
    np.testing.assert_allclose(round_trip.x, state.x, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(round_trip.u, state.u, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(round_trip.w, state.w, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(round_trip.y, state.y, atol=1e-10, rtol=1e-10)

    scaled_state = scale_state(state, scaling)
    np.testing.assert_allclose(
        apply_rows(scaled_rows, scaled_state.x, scaled_state.u),
        scaling.row_scale * apply_rows(ill_rows, state.x, state.u),
        atol=1e-9,
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        quadratic_objective(scaled_base, scaled_state.x, scaled_state.u),
        quadratic_objective(ill_base, state.x, state.u),
        atol=1e-7,
        rtol=1e-9,
    )

    metric = exact_gram_metric(scaled_rows)
    cfg = MapsConfig(max_iterations=2000, eps_abs=1e-6, eps_rel=1e-6)
    scaled_result = solve_maps_node(
        cfg,
        scaled_base,
        scaled_rows,
        metric,
        build_metric_factor(scaled_base, metric, 1.0),
        scaled_state,
    )
    result = unscale_result(scaled_result, scaling)
    assert MapsStatus(int(result.status)) == MapsStatus.QP_CONVERGED
    assert np.all(np.isfinite(np.asarray(result.x)))
    assert validate_qp_result(ill_base, ill_rows, result, tolerance=2e-5).valid


def test_family_ruiz_is_invariant_to_equivalent_row_units():
    base = make_base(T=4)
    rows = make_rows(base)
    reference = build_family_ruiz_scaling(base, (rows,), iterations=6)
    row_units = jnp.tile(jnp.array([[1e-4, 1e4, 1e-2]]), (5, 1))
    unit_change = FamilyScaling(
        Sx=jnp.ones(2),
        Su=jnp.ones(1),
        row_scale=row_units,
        objective_scale=jnp.array(1.0),
    )
    rows_with_new_units = apply_node_scaling(rows, unit_change)
    changed = build_family_ruiz_scaling(
        base, (rows_with_new_units,), iterations=6
    )

    np.testing.assert_allclose(changed.Sx, reference.Sx, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(changed.Su, reference.Su, atol=1e-12, rtol=1e-12)
    _, (reference_rows,) = apply_family_scaling(base, (rows,), reference)
    _, (changed_rows,) = apply_family_scaling(
        base, (rows_with_new_units,), changed
    )
    np.testing.assert_allclose(
        changed_rows.C, reference_rows.C, atol=1e-10, rtol=1e-10
    )
    np.testing.assert_allclose(
        changed_rows.D, reference_rows.D, atol=1e-10, rtol=1e-10
    )


def test_rho_migration_preserves_multiplier_and_is_bounded():
    y = jnp.array([[1.0, -2.0]])
    migrated = rescale_scaled_dual(y, 0.1, 10.0)
    np.testing.assert_allclose(0.1 * y, 10.0 * migrated, atol=0.0, rtol=0.0)

    base = make_base(T=3)
    rows = make_rows(base)
    metric = exact_gram_metric(rows)
    cfg = MapsConfig(
        rho_ladder=(0.01, 0.1, 1.0, 10.0),
        max_iterations=80,
        quantum=4,
        max_rho_migrations=2,
        eps_abs=1e-6,
        eps_rel=1e-6,
    )
    result, bucket, migrations = solve_maps_with_rho_ladder(
        cfg, base, rows, metric, build_factor_ladder(base, metric, cfg)
    )
    assert 0 <= bucket < len(cfg.rho_ladder)
    assert 0 <= migrations <= cfg.max_rho_migrations
    assert int(result.iterations) <= cfg.max_iterations
    assert MapsStatus(int(result.status)) in (
        MapsStatus.QP_CONVERGED,
        MapsStatus.MAX_ITER,
    )


def test_batch_isolates_nonfinite_lane():
    base = make_base(T=3)
    good = make_rows(base, schedule_id=1)
    bad_C = good.C.at[1, 0, 0].set(jnp.nan)
    bad = replace(good, C=bad_C, schedule_id=jnp.asarray(2, dtype=jnp.int32))
    metric = build_family_gershgorin_envelope((good,))
    factor = build_metric_factor(base, metric, 1.0)
    cfg = MapsConfig(max_iterations=40, eps_abs=1e-6, eps_rel=1e-6)
    batch = stack_nodes((good, bad, good))
    result = build_maps_batch_kernel(cfg)(base, batch, metric, factor)
    statuses = np.asarray(result.status)
    assert statuses[1] == MapsStatus.UNKNOWN_NUMERICAL
    assert statuses[0] != MapsStatus.UNKNOWN_NUMERICAL
    assert statuses[2] != MapsStatus.UNKNOWN_NUMERICAL
    np.testing.assert_allclose(result.x[0], result.x[2], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(result.u[0], result.u[2], atol=1e-12, rtol=1e-12)


def make_double_integrator(T: int = 24, dt: float = 0.2) -> BaseQP:
    nx = 4
    nu = 2
    A_stage = jnp.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    B_stage = jnp.array(
        [
            [0.5 * dt * dt, 0.0],
            [0.0, 0.5 * dt * dt],
            [dt, 0.0],
            [0.0, dt],
        ]
    )
    A = jnp.tile(A_stage[None, :, :], (T, 1, 1))
    B = jnp.tile(B_stage[None, :, :], (T, 1, 1))
    Q_stage = jnp.diag(jnp.array([0.08, 0.08, 0.04, 0.04]))
    Q_terminal = jnp.diag(jnp.array([80.0, 80.0, 8.0, 8.0]))
    Q = jnp.tile(Q_stage[None, :, :], (T + 1, 1, 1)).at[-1].set(Q_terminal)
    goal = jnp.array([2.0, 0.0, 0.0, 0.0])
    q = -jnp.einsum("tij,j->ti", Q, goal)
    R = jnp.tile((0.08 * jnp.eye(nu))[None, :, :], (T, 1, 1))
    c = jnp.zeros((T + 1, nx)).at[0].set(jnp.array([-2.0, 0.0, 0.0, 0.0]))
    return BaseQP(
        Q=Q,
        q=q,
        R=R,
        r=jnp.zeros((T, nu)),
        M=jnp.zeros((T, nx, nu)),
        A=A,
        B=B,
        c=c,
    )


def make_terminal_and_control_rows(base: BaseQP) -> NodeRows:
    T = base.A.shape[0]
    C = jnp.zeros((T + 1, 4, 4))
    D = jnp.zeros((T + 1, 4, 2))
    lb = jnp.full((T + 1, 4), -jnp.inf)
    ub = jnp.full((T + 1, 4), jnp.inf)
    active = jnp.zeros((T + 1, 4), dtype=bool)
    D = D.at[:-1, 0, 0].set(1.0)
    D = D.at[:-1, 1, 1].set(1.0)
    lb = lb.at[:-1, :2].set(-3.0)
    ub = ub.at[:-1, :2].set(3.0)
    active = active.at[:-1, :2].set(True)
    C = C.at[-1, 2, 0].set(1.0)
    C = C.at[-1, 3, 1].set(1.0)
    lb = lb.at[-1, 2].set(1.95)
    ub = ub.at[-1, 2].set(2.05)
    lb = lb.at[-1, 3].set(-0.05)
    ub = ub.at[-1, 3].set(0.05)
    active = active.at[-1, 2:].set(True)
    return NodeRows(C, D, lb, ub, active, jnp.asarray(0, dtype=jnp.int32))


def corridor_anchor(base: BaseQP, side: float) -> jnp.ndarray:
    T = base.A.shape[0]
    tau = np.linspace(0.0, 1.0, T + 1)
    position = np.column_stack(
        [-2.0 + 4.0 * tau, side * 1.25 * np.sin(np.pi * tau)]
    )
    dt = float(base.A[0, 0, 2])
    velocity = np.gradient(position, dt, axis=0)
    velocity[0] = 0.0
    velocity[-1] = 0.0
    return jnp.asarray(np.column_stack([position, velocity]))


def test_circle_scp_seed_reaches_validated_trajectory():
    base = make_double_integrator()
    mandatory = make_terminal_and_control_rows(base)
    circle = (((0.0, 0.0), 0.72),)
    cfg = MapsConfig(
        max_iterations=900,
        eps_abs=2e-6,
        eps_rel=2e-6,
        original_tolerance=2e-5,
    )
    found = None
    for seed_id, side in enumerate((1.0, -1.0, 1.4)):
        anchor = corridor_anchor(base, side)
        for scp_iteration in range(5):
            circle_rows = linearize_circle_rows(
                anchor,
                circle,
                nx=4,
                nu=2,
                m_cap=1,
                margin=0.04 + 0.01 * scp_iteration,
                fallback_side=np.sign(side),
                schedule_id=seed_id,
            )
            rows = merge_rows(
                (mandatory, circle_rows), m_cap=5, schedule_id=seed_id
            )
            metric = exact_gram_metric(rows)
            factor = build_metric_factor(base, metric, 1.0)
            state = initialize_maps_state(
                base,
                rows,
                x=anchor,
                u=jnp.zeros((base.A.shape[0] + 1, 2)),
            )
            result = solve_maps_node(cfg, base, rows, metric, factor, state)
            anchor = result.x
            qp_validation = validate_qp_result(base, rows, result, tolerance=2e-5)
            circle_validation = validate_circle_trajectory(
                result.x, circle, tolerance=2e-5
            )
            if (
                MapsStatus(int(result.status)) == MapsStatus.QP_CONVERGED
                and qp_validation.valid
                and circle_validation.valid
            ):
                found = mark_validated(result, qp_validation)
                break
        if found is not None:
            break
    assert found is not None
    assert MapsStatus(int(found.status)) == MapsStatus.VALIDATED_FEASIBLE
    final_circle = validate_circle_trajectory(found.x, circle, tolerance=2e-5)
    assert final_circle.minimum_knot_clearance >= -2e-5
    assert final_circle.minimum_segment_clearance >= -2e-5


def test_screen_requires_exact_polish_before_incumbent():
    base = make_base(T=4)
    nodes = tuple(
        make_rows(base, schedule_id=index, angle=angle)
        for index, angle in enumerate((0.0, 0.25, -0.3))
    )
    metric = repair_envelope_roundoff(
        build_family_gershgorin_envelope(nodes), nodes, tol=1e-10
    )
    factor = build_metric_factor(base, metric, 1.0)
    cfg = MapsConfig(
        screen_iterations=3,
        polish_iterations=1200,
        eps_abs=2e-7,
        eps_rel=2e-7,
        original_tolerance=2e-5,
    )
    screened = build_maps_batch_kernel(
        cfg, iteration_limit=cfg.screen_iterations, screened=True
    )(base, stack_nodes(nodes), metric, factor)
    assert np.all(np.asarray(screened.status) == MapsStatus.SCREENED)
    assert select_validated_incumbent(()) is None

    polished = exact_top_k_polish(cfg, base, nodes, screened, k=3)
    incumbent = select_validated_incumbent(polished)
    assert incumbent is not None
    assert incumbent.validation.valid
    assert MapsStatus(int(incumbent.result.status)) == MapsStatus.VALIDATED_FEASIBLE
