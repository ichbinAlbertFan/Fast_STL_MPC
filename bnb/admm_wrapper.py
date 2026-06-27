from __future__ import annotations

import jax
import jax.numpy as jnp
from typing import NamedTuple

from primal_dual_ilqr.admm_tvlqr import (
    ADMMConfig,
    ADMMSolveFactors,
    admm_solve_box_adaptive,
    admm_solve_with_cached_factors,
)


class BatchedADMMSolution(NamedTuple):
    x: jnp.ndarray
    u: jnp.ndarray
    v: jnp.ndarray
    w: jnp.ndarray
    y: jnp.ndarray
    rho: jnp.ndarray
    mu: jnp.ndarray
    converged: jnp.ndarray
    infeasible: jnp.ndarray
    primal_res: jnp.ndarray
    dual_res: jnp.ndarray
    num_iters: jnp.ndarray


def _solve_one(cfg: ADMMConfig,
               factors: ADMMSolveFactors,
               lb_w: jnp.ndarray,
               ub_w: jnp.ndarray,
               y_init: jnp.ndarray,
               w_init: jnp.ndarray,
               active_mask: jnp.ndarray) -> BatchedADMMSolution:
    x, u, v, w, y, rho, mu, converged, infeasible, num_iters, primal_res, dual_res = admm_solve_with_cached_factors(
        cfg, factors, lb_w, ub_w, y_init, w_init
    )

    active = active_mask.astype(bool)
    nan_scalar = jnp.asarray(jnp.nan, dtype=x.dtype)
    zero_rho = jnp.asarray(0.0, dtype=rho.dtype)

    return BatchedADMMSolution(
        x=jnp.where(active, x, nan_scalar),
        u=jnp.where(active, u, nan_scalar),
        v=jnp.where(active, v, nan_scalar),
        w=jnp.where(active, w, nan_scalar),
        y=jnp.where(active, y, nan_scalar),
        rho=jnp.where(active, rho, zero_rho),
        mu=jnp.where(active, mu, nan_scalar),
        converged=jnp.where(active, converged, jnp.array(False)),
        infeasible=jnp.where(active, infeasible, jnp.array(False)),
        primal_res=jnp.where(active, primal_res, nan_scalar),
        dual_res=jnp.where(active, dual_res, nan_scalar),
        num_iters=jnp.where(active, num_iters, jnp.array(0, dtype=num_iters.dtype)),
    )


def build_batched_admm_kernel(cfg: ADMMConfig):
    vmapped = jax.vmap(
        lambda factors, lb_w, ub_w, y_init, w_init, active_mask: _solve_one(
            cfg, factors, lb_w, ub_w, y_init, w_init, active_mask
        ),
        in_axes=(None, 0, 0, 0, 0, 0),
    )
    return jax.jit(vmapped)


def _solve_one_adaptive(cfg: ADMMConfig,
                        Q: jnp.ndarray,
                        q: jnp.ndarray,
                        R: jnp.ndarray,
                        r: jnp.ndarray,
                        M: jnp.ndarray,
                        A: jnp.ndarray,
                        B: jnp.ndarray,
                        c: jnp.ndarray,
                        C: jnp.ndarray,
                        D: jnp.ndarray,
                        rho0: jnp.ndarray,
                        lb_w: jnp.ndarray,
                        ub_w: jnp.ndarray,
                        y_init: jnp.ndarray,
                        w_init: jnp.ndarray,
                        active_mask: jnp.ndarray) -> BatchedADMMSolution:
    x, u, v, w, y, rho, mu, converged, infeasible, num_iters, primal_res, dual_res = admm_solve_box_adaptive(
        cfg, Q, q, R, r, M, A, B, c, C, D, lb_w, ub_w, y_init, w_init, rho0
    )

    active = active_mask.astype(bool)
    nan_scalar = jnp.asarray(jnp.nan, dtype=x.dtype)
    zero_rho = jnp.asarray(0.0, dtype=rho.dtype)

    return BatchedADMMSolution(
        x=jnp.where(active, x, nan_scalar),
        u=jnp.where(active, u, nan_scalar),
        v=jnp.where(active, v, nan_scalar),
        w=jnp.where(active, w, nan_scalar),
        y=jnp.where(active, y, nan_scalar),
        rho=jnp.where(active, rho, zero_rho),
        mu=jnp.where(active, mu, nan_scalar),
        converged=jnp.where(active, converged, jnp.array(False)),
        infeasible=jnp.where(active, infeasible, jnp.array(False)),
        primal_res=jnp.where(active, primal_res, nan_scalar),
        dual_res=jnp.where(active, dual_res, nan_scalar),
        num_iters=jnp.where(active, num_iters, jnp.array(0, dtype=num_iters.dtype)),
    )


def build_batched_adaptive_admm_kernel(cfg: ADMMConfig,
                                       Q: jnp.ndarray,
                                       q: jnp.ndarray,
                                       R: jnp.ndarray,
                                       r: jnp.ndarray,
                                       M: jnp.ndarray,
                                       A: jnp.ndarray,
                                       B: jnp.ndarray,
                                       c: jnp.ndarray,
                                       C: jnp.ndarray,
                                       D: jnp.ndarray,
                                       rho0: jnp.ndarray):
    vmapped = jax.vmap(
        lambda lb_w, ub_w, y_init, w_init, active_mask: _solve_one_adaptive(
            cfg, Q, q, R, r, M, A, B, c, C, D, rho0, lb_w, ub_w, y_init, w_init, active_mask
        ),
        in_axes=(0, 0, 0, 0, 0),
    )
    return jax.jit(vmapped)
