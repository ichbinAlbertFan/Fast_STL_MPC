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
TEST_ROOT = ROOT / "tests"
if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT))

from bnb_solver import SolverAdapter
from test_bnb_solver_adapter import SmallADMMProblem


def main():
    jax.config.update("jax_enable_x64", True)

    prob = SmallADMMProblem()
    adapter = SolverAdapter(prob, batch_size=8)

    lb = np.broadcast_to(prob.admm.base_lb[None, :, :], (8,) + prob.admm.base_lb.shape).copy()
    ub = np.broadcast_to(prob.admm.base_ub[None, :, :], (8,) + prob.admm.base_ub.shape).copy()
    lb[1::2, :, :] = 1.0
    ub[1::2, :, :] = 1.0
    mask = np.ones(8, dtype=bool)

    cold = adapter.solve_batch(lb, ub, mask, batch_y_init=None)
    cold_profile = adapter.last_profile

    warm_y = np.array(cold.y_opt)
    warm = adapter.solve_batch(lb, ub, mask, batch_y_init=warm_y)
    warm_profile = adapter.last_profile

    print("cold_num_iters=", np.array(cold.num_iters))
    print("warm_num_iters=", np.array(warm.num_iters))
    print("cold_profile=", cold_profile)
    print("warm_profile=", warm_profile)

    assert cold_profile is not None
    assert warm_profile is not None
    assert cold.num_iters.shape == warm.num_iters.shape


def test_bnb_warm_start_profile():
    main()


if __name__ == "__main__":
    main()
