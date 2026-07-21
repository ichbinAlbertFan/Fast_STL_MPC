from __future__ import annotations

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
    build_maps_probe_batch_kernel,
    build_metric_factor,
    conservative_stage_strong_convexity,
    stack_nodes,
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
