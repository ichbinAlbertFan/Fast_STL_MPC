from pathlib import Path
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BNB_ROOT = ROOT / "bnb"
if str(BNB_ROOT) not in sys.path:
    sys.path.insert(0, str(BNB_ROOT))

from bnb_solver import QPStatus, SolverAdapter
from bnb_structs import ADMMProblemSpec, ProblemData
from primal_dual_ilqr.admm_tvlqr import (
    ADMMConfig,
    _check_primal_infeasibility_certificate,
)


def build_infeasible_problem():
    T = 1
    nx = 1
    nu = 1
    nc = 1

    admm = ADMMProblemSpec(
        Q=np.tile(np.array([[[1.0]]], dtype=np.float64), (T + 1, 1, 1)),
        q=np.zeros((T + 1, nx), dtype=np.float64),
        R=np.tile(np.array([[[1.0]]], dtype=np.float64), (T, 1, 1)),
        r=np.zeros((T, nu), dtype=np.float64),
        M=np.zeros((T, nx, nu), dtype=np.float64),
        A=np.tile(np.array([[[1.0]]], dtype=np.float64), (T, 1, 1)),
        B=np.zeros((T, nx, nu), dtype=np.float64),
        c=np.zeros((T + 1, nx), dtype=np.float64),
        C=np.array([[[0.0]], [[1.0]]], dtype=np.float64),
        D=np.zeros((T + 1, nc, nu), dtype=np.float64),
        base_lb=np.array([[-np.inf], [1.0]], dtype=np.float64),
        base_ub=np.array([[np.inf], [np.inf]], dtype=np.float64),
        fixing_mask=np.array([[[False]], [[True]]], dtype=bool),
        config=ADMMConfig(
            max_iterations=80,
            rho_update_frequency=10_000,
            eps_abs=1e-6,
            eps_rel=1e-6,
            rho_max=1e6,
            infeasibility_check_frequency=5,
            infeasibility_check_warmup=10,
            eps_infeas=1e-4,
        ),
        rho0=1.0,
    )

    return ProblemData(
        Q=np.eye(nx),
        q=np.zeros(nx),
        A=np.zeros((1, nx)),
        B=np.zeros((1, 1)),
        b=np.zeros(1),
        C=np.zeros((0, nx)),
        D_mat=np.zeros((0, 1)),
        d=np.zeros(0),
        D=1,
        admm=admm,
    )


def main():
    jax.config.update("jax_enable_x64", True)

    prob = build_infeasible_problem()
    adapter = SolverAdapter(prob, batch_size=1)

    lb = prob.admm.base_lb[None, :, :].copy()
    ub = prob.admm.base_ub[None, :, :].copy()
    active = np.array([True], dtype=bool)

    result = adapter.solve_batch(lb, ub, active)
    status = QPStatus(int(np.array(result.status)[0]))
    num_iters = int(np.array(result.num_iters)[0])

    print("status=", status.name)
    print("num_iters=", num_iters)
    print("primal_res=", float(np.array(result.primal_res)[0]))
    print("dual_res=", float(np.array(result.dual_res)[0]))

    assert not np.any(lb > ub)
    assert status == QPStatus.INFEASIBLE_DETECTED
    assert num_iters < prob.admm.config.max_iterations


def test_bnb_infeasibility_certificate():
    main()


def test_farkas_check_accounts_for_affine_dynamics_offset():
    A = np.ones((1, 1, 1), dtype=np.float64)
    B = np.zeros((1, 1, 1), dtype=np.float64)
    C = np.array([[[0.0]], [[1.0]]], dtype=np.float64)
    D = np.zeros((2, 1, 1), dtype=np.float64)
    lb = np.array([[-np.inf], [1.0]], dtype=np.float64)
    ub = np.full((2, 1), np.inf, dtype=np.float64)
    lower_bound_ray = np.array([[0.0], [-1.0]], dtype=np.float64)

    feasible_from_initial_state = np.array([[2.0], [0.0]], dtype=np.float64)
    detected, _, adjoint, support, _ = _check_primal_infeasibility_certificate(
        A,
        B,
        C,
        D,
        feasible_from_initial_state,
        lb,
        ub,
        lower_bound_ray,
        1e-8,
    )
    assert float(adjoint) == 0.0
    assert float(support) == 1.0
    assert not bool(detected)

    infeasible_from_initial_state = np.array([[0.0], [0.0]], dtype=np.float64)
    detected, _, adjoint, support, _ = _check_primal_infeasibility_certificate(
        A,
        B,
        C,
        D,
        infeasible_from_initial_state,
        lb,
        ub,
        lower_bound_ray,
        1e-8,
    )
    assert float(adjoint) == 0.0
    assert float(support) == -1.0
    assert bool(detected)


if __name__ == "__main__":
    main()
