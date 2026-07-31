from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BNB_ROOT = ROOT / "bnb"
if str(BNB_ROOT) not in sys.path:
    sys.path.insert(0, str(BNB_ROOT))

from bnb_batcher import BatchBuilder
from bnb_structs import ADMMProblemSpec, Node, ProblemData
from primal_dual_ilqr.admm_tvlqr import ADMMConfig


def main():
    fixing_mask = np.zeros((3, 2, 2), dtype=bool)
    fixing_mask[:, 0, 0] = True
    fixing_mask[2, 1, 1] = True

    admm = ADMMProblemSpec(
        Q=np.zeros((3, 1, 1), dtype=np.float32),
        q=np.zeros((3, 1), dtype=np.float32),
        R=np.zeros((2, 1, 1), dtype=np.float32),
        r=np.zeros((2, 1), dtype=np.float32),
        M=np.zeros((2, 1, 1), dtype=np.float32),
        A=np.zeros((2, 1, 1), dtype=np.float32),
        B=np.zeros((2, 1, 1), dtype=np.float32),
        c=np.zeros((3, 1), dtype=np.float32),
        C=np.zeros((3, 2, 1), dtype=np.float32),
        D=np.zeros((3, 2, 1), dtype=np.float32),
        base_lb=np.zeros((3, 2), dtype=np.float32),
        base_ub=np.ones((3, 2), dtype=np.float32),
        fixing_mask=fixing_mask,
        config=ADMMConfig(max_iterations=5, rho_update_frequency=1000),
    )
    prob = ProblemData(
        Q=np.eye(1),
        q=np.zeros(1),
        A=np.zeros((1, 1)),
        B=np.zeros((1, 2)),
        b=np.zeros(1),
        C=np.zeros((0, 1)),
        D_mat=np.zeros((0, 2)),
        d=np.zeros(0),
        D=2,
        admm=admm,
    )

    builder = BatchBuilder(prob, Np=1, Ns=1)
    parent = Node(
        id=0,
        depth=0,
        fix_mask=np.array([1, 0], dtype=np.int8),
        fix_values=np.array([1, 0], dtype=np.int8),
        path_id=0,
        score=0.0,
    )

    lb, ub, active, _ = builder.expand_nodes([parent])

    print("lb_shape=", lb.shape)
    print("child0_lb=", lb[0])
    print("child1_lb=", lb[1])
    print("active=", active)

    assert lb.shape == (2, 3, 2)
    assert np.all(lb[:, :, 0] == 1.0)
    assert np.all(ub[:, :, 0] == 1.0)
    assert lb[0, 2, 1] == 0.0 and ub[0, 2, 1] == 0.0
    assert lb[1, 2, 1] == 1.0 and ub[1, 2, 1] == 1.0
    assert np.all(lb[:, :2, 1] == 0.0)
    assert np.all(ub[:, :2, 1] == 1.0)

    fix_mask0, fix_vals0 = builder.decode_fixings_from_bounds(lb[0], ub[0])
    fix_mask1, fix_vals1 = builder.decode_fixings_from_bounds(lb[1], ub[1])
    print("decoded0=", fix_mask0, fix_vals0)
    print("decoded1=", fix_mask1, fix_vals1)

    assert np.array_equal(fix_mask0, np.array([1, 1], dtype=np.int8))
    assert np.array_equal(fix_vals0, np.array([1, 0], dtype=np.int8))
    assert np.array_equal(fix_mask1, np.array([1, 1], dtype=np.int8))
    assert np.array_equal(fix_vals1, np.array([1, 1], dtype=np.int8))


if __name__ == "__main__":
    main()
