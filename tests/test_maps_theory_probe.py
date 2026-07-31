from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from primal_dual_ilqr.admm_tvlqr import verify_box_farkas_ray
from primal_dual_ilqr.maps_rss import (
    BaseQP,
    MapsConfig,
    MapsStatus,
    NodeRows,
    build_dual_bound_batch_kernel,
    build_group_gershgorin_envelope,
    build_maps_probe_candidate_batch_kernel,
    build_maps_probe_batch_kernel,
    build_metric_factor,
    conservative_stage_strong_convexity,
    evaluate_dual_lower_bound,
    quadratic_objective,
    quadratic_objective_roundoff_bound,
    stack_nodes,
    validate_base_qp,
    zero_metric,
)
from primal_dual_ilqr.osqp_reference import solve_osqp_node


jax.config.update("jax_enable_x64", True)


def make_fixed_state_base(initial: float = 0.0) -> BaseQP:
    return BaseQP(
        Q=jnp.ones((2, 1, 1), dtype=jnp.float64),
        q=jnp.zeros((2, 1), dtype=jnp.float64),
        R=jnp.ones((1, 1, 1), dtype=jnp.float64),
        r=jnp.zeros((1, 1), dtype=jnp.float64),
        M=jnp.zeros((1, 1, 1), dtype=jnp.float64),
        A=jnp.ones((1, 1, 1), dtype=jnp.float64),
        B=jnp.zeros((1, 1, 1), dtype=jnp.float64),
        c=jnp.asarray([[initial], [0.0]], dtype=jnp.float64),
    )


def terminal_lower_bound(lower: float, schedule_id: int) -> NodeRows:
    C = np.zeros((2, 1, 1), dtype=np.float64)
    C[1, 0, 0] = 1.0
    return NodeRows(
        C=C,
        D=np.zeros((2, 1, 1), dtype=np.float64),
        lb=np.asarray([[-np.inf], [lower]], dtype=np.float64),
        ub=np.full((2, 1), np.inf, dtype=np.float64),
        active=np.asarray([[False], [True]], dtype=bool),
        schedule_id=np.asarray(schedule_id, dtype=np.int32),
    )


def test_farkas_verifier_is_scale_invariant_and_affine_aware():
    infeasible_base = make_fixed_state_base(0.0)
    rows = terminal_lower_bound(1.0, 0)
    ray = jnp.asarray([[0.0], [-1.0]], dtype=jnp.float64)
    for scale in (1e-12, 1.0, 1e12):
        certificate = verify_box_farkas_ray(
            infeasible_base.A,
            infeasible_base.B,
            rows.C,
            rows.D,
            infeasible_base.c,
            rows.lb,
            rows.ub,
            scale * ray,
            atol=1e-10,
            rtol=1e-10,
        )
        assert bool(certificate.certified)
        assert float(certificate.shifted_support) == -1.0

    feasible_base = make_fixed_state_base(2.0)
    rejected = verify_box_farkas_ray(
        feasible_base.A,
        feasible_base.B,
        rows.C,
        rows.D,
        feasible_base.c,
        rows.lb,
        rows.ub,
        ray,
        atol=1e-10,
        rtol=1e-10,
    )
    assert not bool(rejected.certified)
    assert float(rejected.shifted_support) == 1.0


def test_batched_maps_probe_only_promotes_verified_infeasibility():
    base = make_fixed_state_base(0.0)
    infeasible = terminal_lower_bound(1.0, 0)
    feasible = terminal_lower_bound(-1.0, 1)
    metric = build_group_gershgorin_envelope(
        None,
        ((infeasible, feasible),),
    )
    factor = build_metric_factor(base, metric, rho=1.0)
    cfg = MapsConfig(
        rho_ladder=(1.0,),
        max_iterations=40,
        eps_abs=1e-8,
        eps_rel=1e-8,
    )
    kernel = build_maps_probe_batch_kernel(
        cfg,
        iteration_limit=40,
        certificate_warmup=1,
        certificate_frequency=1,
        eps_infeas=1e-9,
    )
    solved = kernel(base, stack_nodes((infeasible, feasible)), metric, factor)
    statuses = np.asarray(jax.device_get(solved.result.status))
    certified = np.asarray(jax.device_get(solved.certificate.certified))
    conflicts = np.asarray(jax.device_get(solved.numerical_conflict))

    assert MapsStatus(int(statuses[0])) == MapsStatus.QP_INFEASIBLE
    assert certified[0]
    assert MapsStatus(int(statuses[1])) == MapsStatus.QP_CONVERGED
    assert not certified[1]
    assert not np.any(conflicts)


def test_fp32_probe_candidate_never_self_certifies_and_reverifies_in_fp64():
    base = make_fixed_state_base(0.0)
    infeasible = terminal_lower_bound(1.0, 0)
    feasible = terminal_lower_bound(-1.0, 1)

    def to_float32(value):
        array = jnp.asarray(value)
        return (
            array.astype(jnp.float32)
            if jnp.issubdtype(array.dtype, jnp.floating)
            else array
        )

    base32 = jax.tree.map(to_float32, base)
    infeasible32 = jax.tree.map(to_float32, infeasible)
    feasible32 = jax.tree.map(to_float32, feasible)
    metric32 = build_group_gershgorin_envelope(
        None,
        ((infeasible32, feasible32),),
    )
    factor32 = build_metric_factor(base32, metric32, rho=1.0)
    assert factor32.P.dtype == jnp.float32
    assert factor32.K.dtype == jnp.float32
    kernel = build_maps_probe_candidate_batch_kernel(
        MapsConfig(
            rho_ladder=(1.0,),
            max_iterations=40,
            eps_abs=1e-6,
            eps_rel=1e-6,
        ),
        iteration_limit=40,
        candidate_warmup=1,
        candidate_frequency=1,
    )
    candidates = kernel(
        base32,
        stack_nodes((infeasible32, feasible32)),
        metric32,
        factor32,
    )
    candidate_statuses = np.asarray(jax.device_get(candidates.result.status))
    candidate_ray = candidates.farkas_ray[0].astype(jnp.float64)
    verified = verify_box_farkas_ray(
        base.A,
        base.B,
        infeasible.C,
        infeasible.D,
        base.c,
        infeasible.lb,
        infeasible.ub,
        candidate_ray,
        atol=1e-9,
        rtol=1e-9,
    )
    feasible_recheck = verify_box_farkas_ray(
        base.A,
        base.B,
        feasible.C,
        feasible.D,
        base.c,
        feasible.lb,
        feasible.ub,
        candidates.farkas_ray[1].astype(jnp.float64),
        atol=1e-9,
        rtol=1e-9,
    )
    dual_bound = evaluate_dual_lower_bound(
        base,
        feasible,
        (factor32.rho * candidates.result.y[1]).astype(jnp.float64),
        build_metric_factor(base, zero_metric(base), rho=1.0),
        conservative_stage_strong_convexity(base),
    )
    reference, _ = solve_osqp_node(base, feasible)

    assert all(
        MapsStatus(int(status)) != MapsStatus.QP_INFEASIBLE
        for status in candidate_statuses
    )
    assert bool(verified.certified)
    assert not bool(feasible_recheck.certified)
    assert bool(dual_bound.valid)
    assert float(dual_bound.value) <= float(reference.objective) + 1e-12


def test_invalid_ray_or_bound_domain_never_certifies():
    base = make_fixed_state_base(0.0)
    rows = terminal_lower_bound(1.0, 0)
    bad_ray = jnp.asarray([[0.0], [jnp.nan]], dtype=jnp.float64)
    invalid_ray = verify_box_farkas_ray(
        base.A,
        base.B,
        rows.C,
        rows.D,
        base.c,
        rows.lb,
        rows.ub,
        bad_ray,
        atol=1e-10,
        rtol=1e-10,
    )
    assert not bool(invalid_ray.finite)
    assert not bool(invalid_ray.certified)

    invalid_lb = np.asarray(rows.lb).copy()
    invalid_lb[1, 0] = np.inf
    invalid_bounds = verify_box_farkas_ray(
        base.A,
        base.B,
        rows.C,
        rows.D,
        base.c,
        invalid_lb,
        rows.ub,
        jnp.asarray([[0.0], [-1.0]], dtype=jnp.float64),
        atol=1e-10,
        rtol=1e-10,
    )
    assert not bool(invalid_bounds.finite)
    assert not bool(invalid_bounds.certified)


def test_small_nonzero_adjoint_cannot_certify_without_residual_control_bound():
    base = replace(
        make_fixed_state_base(0.0),
        B=jnp.asarray([[[1e-8]]], dtype=jnp.float64),
    )
    rows = terminal_lower_bound(1.0, 0)
    ray = jnp.asarray([[0.0], [-1.0]], dtype=jnp.float64)
    unbounded = verify_box_farkas_ray(
        base.A,
        base.B,
        rows.C,
        rows.D,
        base.c,
        rows.lb,
        rows.ub,
        ray,
        atol=1e-7,
        rtol=1e-7,
    )
    assert float(unbounded.adjoint_residual_inf) == 1e-8
    assert not bool(unbounded.control_domain_valid)
    assert not bool(unbounded.certified)

    feasible_large_control = verify_box_farkas_ray(
        base.A,
        base.B,
        rows.C,
        rows.D,
        base.c,
        rows.lb,
        rows.ub,
        ray,
        atol=1e-7,
        rtol=1e-7,
        control_lower=jnp.asarray([[-1e9]], dtype=jnp.float64),
        control_upper=jnp.asarray([[1e9]], dtype=jnp.float64),
    )
    assert bool(feasible_large_control.control_domain_valid)
    assert float(feasible_large_control.corrected_support) > 0.0
    assert not bool(feasible_large_control.certified)

    infeasible_bounded_control = verify_box_farkas_ray(
        base.A,
        base.B,
        rows.C,
        rows.D,
        base.c,
        rows.lb,
        rows.ub,
        ray,
        atol=1e-7,
        rtol=1e-7,
        control_lower=jnp.asarray([[-1.0]], dtype=jnp.float64),
        control_upper=jnp.asarray([[1.0]], dtype=jnp.float64),
    )
    assert bool(infeasible_bounded_control.certified)


def test_large_cancellation_roundoff_cannot_create_false_certificate():
    A = jnp.zeros((1, 1, 1), dtype=jnp.float64)
    B = jnp.zeros((1, 1, 2), dtype=jnp.float64)
    C = jnp.zeros((2, 3, 1), dtype=jnp.float64)
    D = jnp.asarray(
        [
            [[1e16, -1e16], [1.0, 0.0], [-1e16, 1e16]],
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=jnp.float64,
    )
    c = jnp.zeros((2, 1), dtype=jnp.float64)
    feasible_control = np.asarray([-1.0, -1.0])
    equality = np.asarray(D[0]) @ feasible_control
    lb = jnp.asarray([equality, [-np.inf, -np.inf, -np.inf]])
    ub = jnp.asarray([equality, [np.inf, np.inf, np.inf]])
    ray = jnp.asarray([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    certificate = verify_box_farkas_ray(
        A,
        B,
        C,
        D,
        c,
        lb,
        ub,
        ray,
        atol=1e-7,
        rtol=1e-7,
        control_lower=jnp.asarray([[-1.0, -1.0]]),
        control_upper=jnp.asarray([[1.0, 1.0]]),
    )
    np.testing.assert_allclose(np.asarray(D[0]) @ feasible_control, equality)
    assert float(certificate.roundoff_bound) > 1.0
    assert not bool(certificate.certified)


def test_corrected_dual_bound_is_below_reference_optimum():
    base = BaseQP(
        Q=jnp.ones((2, 1, 1), dtype=jnp.float64),
        q=jnp.zeros((2, 1), dtype=jnp.float64),
        R=jnp.ones((1, 1, 1), dtype=jnp.float64),
        r=jnp.zeros((1, 1), dtype=jnp.float64),
        M=jnp.zeros((1, 1, 1), dtype=jnp.float64),
        A=jnp.ones((1, 1, 1), dtype=jnp.float64),
        B=jnp.ones((1, 1, 1), dtype=jnp.float64),
        c=jnp.zeros((2, 1), dtype=jnp.float64),
    )
    rows = terminal_lower_bound(1.0, 0)
    factor = build_metric_factor(base, zero_metric(base), rho=1.0)
    strong_convexity = conservative_stage_strong_convexity(base)
    multipliers = jnp.asarray(
        [
            [[0.0], [-2.0]],
            [[0.0], [-1.0]],
        ],
        dtype=jnp.float64,
    )
    rows_batch = stack_nodes((rows, rows))
    bounds = build_dual_bound_batch_kernel()(
        base,
        rows_batch,
        multipliers,
        factor,
        strong_convexity,
    )
    reference, _ = solve_osqp_node(base, rows)
    values = np.asarray(jax.device_get(bounds.value))

    assert np.all(np.asarray(jax.device_get(bounds.valid)))
    np.testing.assert_allclose(values[0], 1.0, atol=1e-10)
    assert np.all(values <= float(reference.objective) + 1e-9)


def test_random_dual_bounds_never_exceed_multistage_reference():
    base = BaseQP(
        Q=jnp.asarray([[[1.2]], [[1.0]], [[1.5]]], dtype=jnp.float64),
        q=jnp.asarray([[0.1], [-0.2], [0.05]], dtype=jnp.float64),
        R=jnp.asarray([[[0.8]], [[1.1]]], dtype=jnp.float64),
        r=jnp.asarray([[0.05], [-0.1]], dtype=jnp.float64),
        M=jnp.asarray([[[0.1]], [[-0.05]]], dtype=jnp.float64),
        A=jnp.ones((2, 1, 1), dtype=jnp.float64),
        B=jnp.ones((2, 1, 1), dtype=jnp.float64),
        c=jnp.asarray([[0.2], [0.1], [-0.05]], dtype=jnp.float64),
    )
    C = np.zeros((3, 2, 1), dtype=np.float64)
    D = np.zeros((3, 2, 1), dtype=np.float64)
    C[:, 0, 0] = 1.0
    D[:2, 1, 0] = 1.0
    active = np.asarray([[True, True], [True, True], [True, False]])
    lower = np.asarray([[-2.0, -1.0], [-2.0, -1.0], [-2.0, -np.inf]])
    upper = np.asarray([[2.0, 1.0], [2.0, 1.0], [2.0, np.inf]])
    rows = NodeRows(C, D, lower, upper, active, 0)
    factor = build_metric_factor(base, zero_metric(base), rho=1.0)
    strong_convexity = conservative_stage_strong_convexity(base)
    rng = np.random.default_rng(7)
    multipliers = rng.normal(size=(32, 3, 2))
    multipliers[:, 2, 1] = 0.0
    bounds = build_dual_bound_batch_kernel()(
        base,
        stack_nodes((rows,) * len(multipliers)),
        jnp.asarray(multipliers),
        factor,
        strong_convexity,
    )
    reference, _ = solve_osqp_node(base, rows)
    values = np.asarray(jax.device_get(bounds.value))
    assert np.all(np.asarray(jax.device_get(bounds.valid)))
    assert np.max(values) <= float(reference.objective) + 1e-9


def test_dual_bound_deflates_large_objective_cancellation():
    base = BaseQP(
        Q=jnp.ones((3, 1, 1), dtype=jnp.float64),
        q=jnp.asarray([[1e16], [-1.0], [-1e16]], dtype=jnp.float64),
        R=jnp.ones((2, 1, 1), dtype=jnp.float64),
        r=jnp.zeros((2, 1), dtype=jnp.float64),
        M=jnp.zeros((2, 1, 1), dtype=jnp.float64),
        A=jnp.ones((2, 1, 1), dtype=jnp.float64),
        B=jnp.zeros((2, 1, 1), dtype=jnp.float64),
        c=jnp.asarray([[1.0], [0.0], [0.0]], dtype=jnp.float64),
    )
    rows = NodeRows(
        C=jnp.zeros((3, 1, 1), dtype=jnp.float64),
        D=jnp.zeros((3, 1, 1), dtype=jnp.float64),
        lb=jnp.full((3, 1), -jnp.inf, dtype=jnp.float64),
        ub=jnp.full((3, 1), jnp.inf, dtype=jnp.float64),
        active=jnp.zeros((3, 1), dtype=bool),
        schedule_id=0,
    )
    factor = build_metric_factor(base, zero_metric(base), rho=1.0)
    bound = build_dual_bound_batch_kernel()(
        base,
        stack_nodes((rows,)),
        jnp.zeros((1, 3, 1), dtype=jnp.float64),
        factor,
        conservative_stage_strong_convexity(base),
    )
    assert bool(np.asarray(bound.valid)[0])
    assert float(np.asarray(bound.roundoff_bound)[0]) > 1.0
    assert float(np.asarray(bound.value)[0]) <= 0.5


def test_objective_upper_bound_covers_large_cancellation():
    base = BaseQP(
        Q=jnp.ones((3, 1, 1), dtype=jnp.float64),
        q=jnp.asarray([[1e16], [1.0], [-1e16]], dtype=jnp.float64),
        R=jnp.ones((2, 1, 1), dtype=jnp.float64),
        r=jnp.zeros((2, 1), dtype=jnp.float64),
        M=jnp.zeros((2, 1, 1), dtype=jnp.float64),
        A=jnp.ones((2, 1, 1), dtype=jnp.float64),
        B=jnp.zeros((2, 1, 1), dtype=jnp.float64),
        c=jnp.asarray([[1.0], [0.0], [0.0]], dtype=jnp.float64),
    )
    x = jnp.ones((3, 1), dtype=jnp.float64)
    u = jnp.zeros((3, 1), dtype=jnp.float64)
    raw = float(quadratic_objective(base, x, u))
    error = float(quadratic_objective_roundoff_bound(base, x, u))

    assert raw < 2.5
    assert error > 1.0
    assert raw + error >= 2.5


def test_base_qp_rejects_nonsymmetric_quadratic_blocks():
    base = BaseQP(
        Q=jnp.asarray(
            [
                [[1.0, 1.0], [0.0, 1.0]],
                [[1.0, 0.0], [0.0, 1.0]],
            ],
            dtype=jnp.float64,
        ),
        q=jnp.zeros((2, 2), dtype=jnp.float64),
        R=jnp.ones((1, 1, 1), dtype=jnp.float64),
        r=jnp.zeros((1, 1), dtype=jnp.float64),
        M=jnp.zeros((1, 2, 1), dtype=jnp.float64),
        A=jnp.tile(jnp.eye(2, dtype=jnp.float64)[None], (1, 1, 1)),
        B=jnp.zeros((1, 2, 1), dtype=jnp.float64),
        c=jnp.zeros((2, 2), dtype=jnp.float64),
    )
    with np.testing.assert_raises_regex(ValueError, "Q must be exactly symmetric"):
        validate_base_qp(base)
