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
    admm = ADMMProblemSpec(
        Q=np.zeros((3, 1, 1), dtype=np.float64),
        q=np.zeros((3, 1), dtype=np.float64),
        R=np.zeros((2, 1, 1), dtype=np.float64),
        r=np.zeros((2, 1), dtype=np.float64),
        M=np.zeros((2, 1, 1), dtype=np.float64),
        A=np.zeros((2, 1, 1), dtype=np.float64),
        B=np.zeros((2, 1, 1), dtype=np.float64),
        c=np.zeros((3, 1), dtype=np.float64),
        C=np.zeros((3, 2, 1), dtype=np.float64),
        D=np.zeros((3, 2, 1), dtype=np.float64),
        base_lb=np.zeros((3, 2), dtype=np.float64),
        base_ub=np.ones((3, 2), dtype=np.float64),
        fixing_mask=np.ones((3, 2, 2), dtype=bool),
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
    node = Node(
        id=0,
        depth=0,
        fix_mask=np.zeros(prob.D, dtype=np.int8),
        fix_values=np.zeros(prob.D, dtype=np.int8),
        path_id=0,
        score=0.0,
    )
    lb, ub, _, y_init = builder.expand_nodes([node])

    print("lb_dtype=", lb.dtype)
    print("ub_dtype=", ub.dtype)
    print("y_init_dtype=", y_init.dtype)

    assert lb.dtype == np.float64
    assert ub.dtype == np.float64
    assert y_init.dtype == np.float64


def test_bnb_batcher_dtype():
    main()


if __name__ == "__main__":
    main()
