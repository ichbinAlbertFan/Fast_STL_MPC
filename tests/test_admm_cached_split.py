from pathlib import Path
import sys

import jax
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from primal_dual_ilqr.admm_tvlqr import (
    ADMMConfig,
    constrained_solve,
    constrained_solve_with_cached_factors,
    precompute_factors,
)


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
    f = jnp.ones((T + 1, nc)) * 10.0

    C = C.at[:, 0, 0].set(1.0)
    C = C.at[:, 1, 0].set(-1.0)
    D = D.at[:, 2, 0].set(1.0)

    f = f.at[:, 0].set(2.0)
    f = f.at[:, 1].set(2.0)
    f = f.at[:, 2].set(0.5)

    w0 = jnp.zeros((T + 1, nc))
    y0 = jnp.zeros((T + 1, nc))
    rho0 = jnp.array(1.0)
    return Q, q, R, r, M, A, B, c, C, D, f, w0, y0, rho0


def main():
    jax.config.update("jax_enable_x64", True)

    cfg = ADMMConfig(
        max_iterations=60,
        rho_update_frequency=10_000,
        eps_abs=1e-6,
        eps_rel=1e-6,
        rho_max=1e6,
    )

    problem = build_problem()
    Q, q, R, r, M, A, B, c, C, D, f, w0, y0, rho0 = problem

    ref = constrained_solve(cfg, Q, q, R, r, M, A, B, c, C, D, f, w0, y0, rho0)

    factors = precompute_factors(Q, q, R, r, M, A, B, c, C, D, rho0)
    split = constrained_solve_with_cached_factors(cfg, factors, f, w0, y0)

    names = ["x", "u", "v", "w", "y", "rho", "mu", "converged", "num_iters"]
    for name, lhs, rhs in zip(names, ref, split):
        if name == "converged":
            equal = bool(lhs == rhs)
            print(f"{name}: {equal}")
            continue
        if name == "num_iters":
            print(f"{name}: lhs={int(lhs)} rhs={int(rhs)}")
            continue
        diff = jnp.max(jnp.abs(lhs - rhs))
        print(f"{name}: max_abs_diff={float(diff):.3e}")


def test_admm_cached_split():
    main()


if __name__ == "__main__":
    main()
