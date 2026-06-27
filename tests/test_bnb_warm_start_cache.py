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
from bnb_main import BnBStats, DebugRecorder, _process_batch_results
from bnb_manager import BnBManager
from bnb_solver import QPResult, QPStatus
from bnb_structs import ADMMProblemSpec, Incumbent, Node, NodeStatus, ProblemData
from primal_dual_ilqr.admm_tvlqr import ADMMConfig


def main():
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
        fixing_mask=np.stack([
            np.array([[1, 0], [0, 1]], dtype=bool),
            np.array([[1, 0], [0, 1]], dtype=bool),
            np.array([[1, 0], [0, 1]], dtype=bool),
        ], axis=0),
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

    manager = BnBManager(prob, Np=1, incumbent=Incumbent())
    batcher = BatchBuilder(prob, Np=1, Ns=1)
    stats = BnBStats()

    parent = Node(
        id=0,
        depth=0,
        fix_mask=np.array([1, 0], dtype=np.int8),
        fix_values=np.array([1, 0], dtype=np.int8),
        path_id=0,
        score=0.0,
        status=NodeStatus.NEW,
    )

    child_y = np.array([[0.1, 0.2], [0.1, 0.2], [0.1, 0.2]], dtype=np.float32)
    results = QPResult(
        obj=np.array([1.0, 2.0], dtype=np.float32),
        status=np.array([QPStatus.MAXITER, QPStatus.MAXITER], dtype=np.int32),
        primal_res=np.zeros(2, dtype=np.float32),
        dual_res=np.zeros(2, dtype=np.float32),
        sol=np.array([[0.0, 1.0, 0.5], [0.0, 1.0, 1.0]], dtype=np.float32),
        y_opt=np.stack([child_y, child_y + 1.0], axis=0),
        num_iters=np.array([25, 25], dtype=np.int32),
        max_constraint_violation=np.zeros(2, dtype=np.float32),
        max_violation_index=-np.ones(2, dtype=np.int32),
        active_mask=np.array([True, True]),
    )
    batch_lb = np.array([
        [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
    ], dtype=np.float32)
    batch_ub = np.array([
        [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
        [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
    ], dtype=np.float32)

    _process_batch_results(
        prob,
        batcher,
        manager,
        results,
        batch_lb,
        batch_ub,
        [parent],
        stats,
        Np=1,
        recorder=DebugRecorder(None),
        iteration=0,
    )

    queued = manager.select_base_nodes()[0]
    _, _, _, batch_y_init = batcher.expand_nodes([queued], manager.warm_start_cache)

    print("selected_depth=", queued.depth)
    print("batch_y_init_shape=", batch_y_init.shape)
    print("batch_y_init_first=", batch_y_init[0])

    expected = child_y
    assert np.allclose(batch_y_init[0], expected)


def test_bnb_warm_start_cache():
    main()


if __name__ == "__main__":
    main()
