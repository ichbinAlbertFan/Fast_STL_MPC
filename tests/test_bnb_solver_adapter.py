from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BNB_ROOT = ROOT / "bnb"
if str(BNB_ROOT) not in sys.path:
    sys.path.insert(0, str(BNB_ROOT))

from bnb_main import solve as bnb_solve
from bnb_solver import QPStatus, SolverAdapter
from bnb_structs import ADMMProblemSpec
from primal_dual_ilqr.admm_tvlqr import ADMMConfig


class SmallADMMProblem:
    def __init__(self):
        T = 3
        nx = 2
        nu = 1
        nc = 1

        self.D = nc
        self.n = nx

        self.Q = np.eye(nx)
        self.q = np.zeros(nx)
        self.A = np.zeros((1, nx))
        self.B = np.zeros((1, nc))
        self.b = np.zeros(1)
        self.C = np.zeros((0, nx))
        self.D_mat = np.zeros((0, nc))
        self.d = np.zeros(0)
        self.debug = None

        admm_A = jnp.tile(jnp.array([[[1.0, 0.1], [0.0, 1.0]]]), (T, 1, 1))
        admm_B = jnp.tile(jnp.array([[[0.0], [0.15]]]), (T, 1, 1))
        admm_c = jnp.concatenate(
            [jnp.array([[-0.25, 0.0]]), jnp.zeros((T, nx))],
            axis=0,
        )

        q_stage = jnp.array([-0.5, 0.0])
        q_term = jnp.array([-1.0, 0.0])
        admm_Q = jnp.tile(jnp.diag(jnp.array([1.0, 0.1]))[None, :, :], (T + 1, 1, 1))
        admm_q = jnp.tile(q_stage[None, :], (T + 1, 1)).at[T].set(q_term)
        admm_R = jnp.tile(jnp.array([[[0.25]]]), (T, 1, 1))
        admm_r = jnp.zeros((T, nu))
        admm_M = jnp.zeros((T, nx, nu))

        admm_C = jnp.zeros((T + 1, nc, nx))
        admm_D = jnp.zeros((T + 1, nc, nu))
        admm_D = admm_D.at[:, 0, 0].set(1.0)
        base_lb = jnp.zeros((T + 1, nc))
        base_ub = jnp.ones((T + 1, nc))
        fixing_mask = jnp.ones((T + 1, nc, self.D), dtype=bool)

        self.admm = ADMMProblemSpec(
            Q=np.array(admm_Q),
            q=np.array(admm_q),
            R=np.array(admm_R),
            r=np.array(admm_r),
            M=np.array(admm_M),
            A=np.array(admm_A),
            B=np.array(admm_B),
            c=np.array(admm_c),
            C=np.array(admm_C),
            D=np.array(admm_D),
            base_lb=np.array(base_lb),
            base_ub=np.array(base_ub),
            fixing_mask=np.array(fixing_mask),
            config=ADMMConfig(max_iterations=100, rho_update_frequency=10_000, eps_abs=1e-4, eps_rel=1e-4, rho_max=1e6),
            rho0=1.0,
        )


def run_solver_adapter_check():
    prob = SmallADMMProblem()
    adapter = SolverAdapter(prob, batch_size=4)

    lb = np.broadcast_to(prob.admm.base_lb[None, :, :], (4,) + prob.admm.base_lb.shape).copy()
    ub = np.broadcast_to(prob.admm.base_ub[None, :, :], (4,) + prob.admm.base_ub.shape).copy()
    lb[1, :, :] = 0.0
    ub[1, :, :] = 0.0
    lb[2, :, :] = 1.0
    ub[2, :, :] = 1.0
    lb[3, :, :] = 1.0
    ub[3, :, :] = 0.0
    mask = np.array([True, True, True, True], dtype=bool)

    res = adapter.solve_batch(lb, ub, mask)

    status = np.array(res.status)
    obj = np.array(res.obj)
    sol = np.array(res.sol)

    print("adapter_status=", status)
    print("adapter_obj=", obj)
    print("adapter_sol_shape=", sol.shape)
    print("adapter_num_iters=", np.array(res.num_iters))
    print("adapter_profile=", adapter.last_profile)

    assert sol.shape == (4, prob.n + prob.D)
    assert status[3] == QPStatus.INFEASIBLE_DETECTED
    assert np.isfinite(obj[:3]).all()


def run_bnb_loop_check():
    prob = SmallADMMProblem()
    incumbent = bnb_solve(prob, Np=1, Ns=1, max_iter=4, time_limit=5.0)

    print("bnb_incumbent_obj=", incumbent.obj)
    assert np.isfinite(incumbent.obj)
    assert incumbent.solution is not None


def main():
    jax.config.update("jax_enable_x64", True)
    run_solver_adapter_check()
    run_bnb_loop_check()
    print("test_bnb_solver_adapter: PASS")


def test_bnb_solver_adapter():
    main()


if __name__ == "__main__":
    main()
