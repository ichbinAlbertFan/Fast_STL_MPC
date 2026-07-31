from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bnb.admm_wrapper import build_batched_admm_kernel, build_batched_adaptive_admm_kernel
from primal_dual_ilqr.admm_tvlqr import ADMMConfig, precompute_factors


def build_problem():
    T = 4
    nx = 2
    nu = 1
    nc = 3

    A = jnp.tile(jnp.array([[[1.0, 0.1], [0.0, 1.0]]]), (T, 1, 1))
    B = jnp.tile(jnp.array([[[0.0], [0.1]]]), (T, 1, 1))

    x_ref = jnp.array([1.0, 0.0])
    Q_stage = jnp.diag(jnp.array([1.0, 0.1]))
    Q_term = jnp.diag(jnp.array([5.0, 0.5]))
    Q = jnp.tile(Q_stage[None, :, :], (T + 1, 1, 1)).at[T].set(Q_term)
    q = jnp.tile((-Q_stage @ x_ref)[None, :], (T + 1, 1)).at[T].set(-Q_term @ x_ref)

    R = jnp.tile(jnp.array([[[0.5]]]), (T, 1, 1))
    r = jnp.zeros((T, nu))
    M = jnp.zeros((T, nx, nu))

    x0 = jnp.array([-0.5, 0.2])
    c = jnp.concatenate([x0[None, :], jnp.zeros((T, nx))], axis=0)

    C = jnp.zeros((T + 1, nc, nx))
    D = jnp.zeros((T + 1, nc, nu))
    C = C.at[:, 0, 0].set(1.0)
    C = C.at[:, 1, 0].set(-1.0)
    D = D.at[:, 2, 0].set(1.0)

    return Q, q, R, r, M, A, B, c, C, D


def main():
    jax.config.update("jax_enable_x64", True)

    cfg = ADMMConfig(
        max_iterations=60,
        rho_update_frequency=10_000,
        eps_abs=1e-6,
        eps_rel=1e-6,
        rho_max=1e6,
    )

    Q, q, R, r, M, A, B, c, C, D = build_problem()
    rho0 = jnp.array(1.0)
    factors = precompute_factors(Q, q, R, r, M, A, B, c, C, D, rho0)

    batch_size = 8
    nc = C.shape[1]
    horizon = Q.shape[0]

    base_lb = jnp.array([-2.0, -2.0, -0.5])
    base_ub = jnp.array([2.0, 2.0, 0.5])

    batch_lb = jnp.tile(base_lb[None, :], (batch_size, horizon, 1))
    batch_ub = jnp.tile(base_ub[None, :], (batch_size, horizon, 1))

    offsets = jnp.linspace(-0.3, 0.3, batch_size).reshape(batch_size, 1)
    batch_ub = batch_ub.at[:, :, 2].add(offsets)
    batch_lb = batch_lb.at[:, :, 0].add(offsets)
    batch_ub = batch_ub.at[3, :, 1].set(0.25)
    batch_lb = batch_lb.at[4, :, 1].set(-0.25)

    active_mask = jnp.array([True, True, True, True, True, True, False, False])
    batch_y0 = jnp.zeros((batch_size, horizon, nc))
    batch_w0 = jnp.clip(jnp.zeros((batch_size, horizon, nc)), batch_lb, batch_ub)

    kernel = build_batched_admm_kernel(cfg)

    t0 = time.perf_counter()
    result = kernel(factors, batch_lb, batch_ub, batch_y0, batch_w0, active_mask)
    jax.block_until_ready(result.w)
    elapsed = time.perf_counter() - t0

    print(f"compile_and_run_s={elapsed:.4f}")
    print(f"x_shape={result.x.shape}")
    print(f"w_shape={result.w.shape}")
    print(f"converged_shape={result.converged.shape}")
    print(f"active_mask={active_mask}")
    print(f"converged={result.converged}")
    print(f"num_iters={result.num_iters}")
    print(f"primal_res={result.primal_res}")
    print(f"dual_res={result.dual_res}")


def test_batched_admm_wrapper():
    main()


def test_batched_adaptive_admm_wrapper():
    jax.config.update("jax_enable_x64", True)

    cfg = ADMMConfig(
        max_iterations=20,
        rho_update_frequency=5,
        eps_abs=1e-4,
        eps_rel=1e-4,
        rho_max=1e6,
    )

    Q, q, R, r, M, A, B, c, C, D = build_problem()
    rho0 = jnp.array(1.0)
    batch_size = 4
    nc = C.shape[1]
    horizon = Q.shape[0]

    base_lb = jnp.array([-2.0, -2.0, -0.5])
    base_ub = jnp.array([2.0, 2.0, 0.5])
    batch_lb = jnp.tile(base_lb[None, :], (batch_size, horizon, 1))
    batch_ub = jnp.tile(base_ub[None, :], (batch_size, horizon, 1))
    offsets = jnp.linspace(-0.2, 0.2, batch_size).reshape(batch_size, 1)
    batch_ub = batch_ub.at[:, :, 2].add(offsets)

    active_mask = jnp.array([True, True, False, True])
    batch_y0 = jnp.zeros((batch_size, horizon, nc))
    batch_w0 = jnp.clip(jnp.zeros((batch_size, horizon, nc)), batch_lb, batch_ub)

    kernel = build_batched_adaptive_admm_kernel(cfg, Q, q, R, r, M, A, B, c, C, D, rho0)
    result = kernel(batch_lb, batch_ub, batch_y0, batch_w0, active_mask)
    jax.block_until_ready(result.w)

    assert result.x.shape == (batch_size, horizon, Q.shape[-1])
    assert result.w.shape == (batch_size, horizon, nc)
    assert result.num_iters.shape == (batch_size,)


if __name__ == "__main__":
    main()
