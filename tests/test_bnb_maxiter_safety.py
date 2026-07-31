from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BNB_ROOT = ROOT / "bnb"
if str(BNB_ROOT) not in sys.path:
    sys.path.insert(0, str(BNB_ROOT))

from bnb_main import BnBStats, DebugRecorder, _process_batch_results
from bnb_batcher import BatchBuilder
from bnb_manager import BnBManager
from bnb_solver import QPResult, QPStatus
from bnb_structs import ADMMProblemSpec, Incumbent, Node, NodeStatus, ProblemData
from primal_dual_ilqr.admm_tvlqr import ADMMConfig


def main():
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
    )

    incumbent = Incumbent(obj=0.25, solution=(np.zeros(1), np.zeros(2)))
    manager = BnBManager(prob, Np=1, incumbent=incumbent)
    batcher = BatchBuilder(prob, Np=1, Ns=1)
    stats = BnBStats()

    parent = Node(
        id=0,
        depth=0,
        fix_mask=np.zeros(prob.D, dtype=np.int8),
        fix_values=np.zeros(prob.D, dtype=np.int8),
        path_id=0,
        score=-np.inf,
        status=NodeStatus.NEW,
    )

    batch_lb = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    batch_ub = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    active_mask = np.array([True, True], dtype=bool)

    # Both nodes have loose bounds worse than incumbent, but they are MAXITER.
    # Safety rule: they must remain branchable, not be pruned by objective alone.
    results = QPResult(
        obj=np.array([10.0, 20.0], dtype=np.float32),
        status=np.array([QPStatus.MAXITER, QPStatus.MAXITER], dtype=np.int32),
        primal_res=np.array([1e-1, 1e-1], dtype=np.float32),
        dual_res=np.array([1e-1, 1e-1], dtype=np.float32),
        sol=np.array([
            [0.0, 0.5, 0.5],
            [0.0, 1.0, 0.5],
        ], dtype=np.float32),
        y_opt=np.zeros((2, prob.D), dtype=np.float32),
        num_iters=np.array([50, 50], dtype=np.int32),
        max_constraint_violation=np.zeros(2, dtype=np.float32),
        max_violation_index=-np.ones(2, dtype=np.int32),
        active_mask=active_mask,
    )

    _process_batch_results(
        prob=prob,
        batcher=batcher,
        manager=manager,
        results=results,
        batch_lb=batch_lb,
        batch_ub=batch_ub,
        base_nodes=[parent],
        stats=stats,
        Np=1,
        recorder=DebugRecorder(None),
        iteration=0,
    )

    queue_size = len(manager.queues[0])
    print(f"queue_size={queue_size}")
    print(f"nodes_pruned={stats.nodes_pruned}")
    print(f"nodes_processed={stats.nodes_processed}")

    assert queue_size == 2
    assert stats.nodes_pruned == 0


def test_bnb_maxiter_safety():
    main()


def test_aggressive_binary_consensus_prunes_large_maxiter_violation():
    horizon = 2
    nc = 1
    prob = ProblemData(
        Q=np.eye(1),
        q=np.zeros(1),
        A=np.zeros((1, 1)),
        B=np.zeros((1, 1)),
        b=np.zeros(1),
        C=np.zeros((0, 1)),
        D_mat=np.zeros((0, 1)),
        d=np.zeros(0),
        D=1,
        admm=ADMMProblemSpec(
            Q=np.zeros((horizon, 1, 1)),
            q=np.zeros((horizon, 1)),
            R=np.zeros((horizon - 1, 1, 1)),
            r=np.zeros((horizon - 1, 1)),
            M=np.zeros((horizon - 1, 1, 1)),
            A=np.zeros((horizon - 1, 1, 1)),
            B=np.zeros((horizon - 1, 1, 1)),
            c=np.zeros((horizon, 1)),
            C=np.zeros((horizon, nc, 1)),
            D=np.zeros((horizon, nc, 1)),
            base_lb=np.zeros((horizon, nc)),
            base_ub=np.ones((horizon, nc)),
            fixing_mask=np.ones((horizon, nc, 1), dtype=bool),
            config=ADMMConfig(),
        ),
    )
    incumbent = Incumbent(obj=1.0, solution=(np.zeros(1), np.zeros(1)))
    manager = BnBManager(prob, Np=1, incumbent=incumbent)
    batcher = BatchBuilder(prob, Np=1, Ns=1)
    stats = BnBStats()
    parent = Node(
        id=0,
        depth=0,
        fix_mask=np.zeros(prob.D, dtype=np.int8),
        fix_values=np.zeros(prob.D, dtype=np.int8),
        path_id=0,
        score=-np.inf,
        status=NodeStatus.NEW,
    )

    batch_lb = np.ones((1, horizon, nc), dtype=np.float64)
    batch_ub = np.ones((1, horizon, nc), dtype=np.float64)
    results = QPResult(
        obj=np.array([0.0], dtype=np.float64),
        status=np.array([QPStatus.MAXITER], dtype=np.int32),
        primal_res=np.array([0.75], dtype=np.float64),
        dual_res=np.array([0.2], dtype=np.float64),
        sol=np.array([[0.0, 1.0]], dtype=np.float64),
        y_opt=np.zeros((1, horizon, nc), dtype=np.float64),
        num_iters=np.array([400], dtype=np.int32),
        max_constraint_violation=np.array([0.75], dtype=np.float64),
        max_violation_index=np.array([0], dtype=np.int32),
        active_mask=np.array([True], dtype=bool),
    )

    _process_batch_results(
        prob=prob,
        batcher=batcher,
        manager=manager,
        results=results,
        batch_lb=batch_lb,
        batch_ub=batch_ub,
        base_nodes=[parent],
        stats=stats,
        Np=1,
        recorder=DebugRecorder(None),
        iteration=0,
        approx_maxiter_primal_tol=0.1,
        approx_maxiter_dual_tol=0.1,
    )

    assert stats.nodes_pruned == 1
    assert len(manager.queues[0]) == 0


def test_converged_integer_with_large_violation_is_not_incumbent():
    prob = ProblemData(
        Q=np.eye(1),
        q=np.zeros(1),
        A=np.zeros((1, 1)),
        B=np.zeros((1, 1)),
        b=np.zeros(1),
        C=np.zeros((0, 1)),
        D_mat=np.zeros((0, 1)),
        d=np.zeros(0),
        D=1,
    )
    manager = BnBManager(prob, Np=1, incumbent=Incumbent())
    batcher = BatchBuilder(prob, Np=1, Ns=1)
    stats = BnBStats()
    parent = Node(
        id=0,
        depth=0,
        fix_mask=np.zeros(prob.D, dtype=np.int8),
        fix_values=np.zeros(prob.D, dtype=np.int8),
        path_id=0,
        score=-np.inf,
        status=NodeStatus.NEW,
    )
    results = QPResult(
        obj=np.array([0.0], dtype=np.float64),
        status=np.array([QPStatus.CONVERGED], dtype=np.int32),
        primal_res=np.array([0.11], dtype=np.float64),
        dual_res=np.array([1e-4], dtype=np.float64),
        sol=np.array([[0.0, 1.0]], dtype=np.float64),
        y_opt=np.zeros((1, prob.D), dtype=np.float64),
        num_iters=np.array([10], dtype=np.int32),
        max_constraint_violation=np.array([0.11], dtype=np.float64),
        max_violation_index=np.array([0], dtype=np.int32),
        active_mask=np.array([True], dtype=bool),
    )

    _process_batch_results(
        prob=prob,
        batcher=batcher,
        manager=manager,
        results=results,
        batch_lb=np.zeros((1, prob.D), dtype=np.float64),
        batch_ub=np.ones((1, prob.D), dtype=np.float64),
        base_nodes=[parent],
        stats=stats,
        Np=1,
        recorder=DebugRecorder(None),
        iteration=0,
        incumbent_feas_tol=0.1,
    )

    assert manager.incumbent.solution is None
    assert stats.leaves_reached == 0

if __name__ == "__main__":
    main()
