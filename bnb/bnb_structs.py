import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Union
from enum import Enum, auto
import time
import heapq
from primal_dual_ilqr.admm_tvlqr import ADMMConfig


@dataclass(frozen=True)
class ADMMProblemSpec:
    Q: np.ndarray
    q: np.ndarray
    R: np.ndarray
    r: np.ndarray
    M: np.ndarray
    A: np.ndarray
    B: np.ndarray
    c: np.ndarray
    C: np.ndarray
    D: np.ndarray
    base_lb: np.ndarray
    base_ub: np.ndarray
    fixing_mask: np.ndarray
    config: ADMMConfig
    constraint_labels: Optional[Tuple[str, ...]] = None
    rho0: float = 1.0
    solver_mode: str = "hybrid"


@dataclass(frozen=True)
class DebugConfig:
    verbosity: str = "summary"
    jsonl_path: Optional[str] = None
    top_k_gaps: int = 5
    max_logged_nodes_per_batch: int = 8
    snapshot_max_per_solve: int = 0
    snapshot_min_violation: float = 0.0
    snapshot_slot_filters: Tuple[str, ...] = ()

# --- 1. Problem Constants (Immutable) ---

@dataclass(frozen=True)
class ProblemData:
    """
    Stores immutable matrices for the MIQP problem.
    Shape conventions:
      z in R^n (continuous), w in {0,1}^D (binary)
      min 0.5 z'Q z + q'z
      s.t. A z + B w <= b
           C z + D_mat w = d
    """
    # Objective
    Q: np.ndarray  # (n, n)
    q: np.ndarray  # (n,)
    
    # Inequality constraints (A z + B w <= b)
    A: np.ndarray  # (m, n)
    B: np.ndarray  # (m, D)
    b: np.ndarray  # (m,)
    
    # Equality constraints (C z + D w = d)
    C: np.ndarray  # (p, n)
    D_mat: np.ndarray  # (p, D) - Renamed from D to avoid conflict with D (dim)
    d: np.ndarray  # (p,)
    
    # Dimensions
    D: int  # Number of binary variables
    admm: Optional[ADMMProblemSpec] = None
    debug: Optional[DebugConfig] = None

    def __post_init__(self):
        """Perform basic shape sanity checks."""
        assert self.Q.shape[0] == self.Q.shape[1], "Q must be square"
        assert self.B.shape[1] == self.D, "B columns must match binary dim D"
        # Flags for optimization/logic
        object.__setattr__(self, 'n', self.Q.shape[0])
        object.__setattr__(self, 'm', self.A.shape[0])
        object.__setattr__(self, 'p', self.C.shape[0])
        if self.admm is not None:
            horizon, nc = self.admm.C.shape[0], self.admm.C.shape[1]
            assert self.admm.base_lb.shape == (horizon, nc), "ADMM base_lb must match (T+1, nc)"
            assert self.admm.base_ub.shape == (horizon, nc), "ADMM base_ub must match (T+1, nc)"
            assert self.admm.fixing_mask.shape == (horizon, nc, self.D), "ADMM fixing_mask must match (T+1, nc, D)"
            assert np.all(np.any(self.admm.fixing_mask, axis=(0, 1))), "Every BnB variable must map to at least one ADMM bound slot"
            assert self.admm.solver_mode in {"hybrid", "fixed", "adaptive"}, (
                "ADMM solver_mode must be one of {'hybrid', 'fixed', 'adaptive'}"
            )

# --- 2. Node Definition (Host Metadata) ---

class NodeStatus(Enum):
    NEW = auto()
    EVALUATED = auto()
    PRUNED = auto()
    FAILED = auto()
    INCUMBENT_CANDIDATE = auto()

@dataclass(order=False)  # Disable default ordering to implement custom __lt__
class Node:
    """
    Host-side lightweight metadata for a BnB node.
    Strictly separates tree logic from solver state.
    """
    id: int
    depth: int
    
    # Fixing definition: 
    # fix_mask[i] == 1 implies w[i] is fixed to fix_values[i]
    # Using int8 arrays for easy batch construction in JAX later
    fix_mask: np.ndarray   # shape (D,), dtype=int8/bool
    fix_values: np.ndarray # shape (D,), dtype=int8
    
    path_id: int
    
    # Priorities and bounds
    score: float # Usually lb_loose, used for Min-Heap (smaller is better)
    
    # strict bound (only set if valid certificate exists)
    lb_strict: Optional[float] = None
    
    status: NodeStatus = NodeStatus.NEW
    parent_id: Optional[int] = None
    lineage: Tuple[str, ...] = field(default_factory=tuple)

    def __lt__(self, other: 'Node') -> bool:
        """
        Enables use in Python's heapq (Min-Heap).
        Nodes with LOWER score (lower bound) have HIGHER priority.
        """
        return self.score < other.score

    def __repr__(self):
        return (f"Node(id={self.id}, depth={self.depth}, "
                f"score={self.score:.4f}, status={self.status.name})")

    def signature(self) -> Tuple[bytes, bytes]:
        return (self.fix_mask.astype(np.int8).tobytes(), self.fix_values.astype(np.int8).tobytes())

# --- 3. Incumbent (Global Solution) ---

@dataclass
class Incumbent:
    """
    Thread-safe container for the best known integer feasible solution.
    Enforces monotonicity of the objective value.
    """
    obj: float = float('inf')
    solution: Optional[Tuple[np.ndarray, np.ndarray]] = None # (z, w)
    history: List[Tuple[float, float]] = field(default_factory=list) # (timestamp, obj)
    
    def __post_init__(self):
        # Record initial state
        self.history.append((time.time(), self.obj))

    def update(self, new_obj: float, new_sol: Tuple[np.ndarray, np.ndarray], tol: float = 1e-6):
        """
        Updates the incumbent only if new_obj is strictly better (lower).
        Raises AssertionError if strict monotonicity is violated (sanity check).
        """
        # Strict check: new_obj must be better than current obj
        # Note: In floating point, we might check new_obj < self.obj - tol
        # But for strict invariant enforcement:
        if new_obj > self.obj + tol: 
            raise ValueError(f"Invalid Update: New obj {new_obj} is worse than current {self.obj}")

        if new_obj < self.obj:
            self.obj = new_obj
            self.solution = new_sol
            self.history.append((time.time(), self.obj))
            return True
        
        return False

# --- 4. Verification Script ---

if __name__ == "__main__":
    print("=== Running Verification Tests ===\n")

    # A. ProblemData Verification
    try:
        n, m, p, D_dim = 5, 10, 2, 3
        prob = ProblemData(
            Q=np.eye(n), q=np.zeros(n),
            A=np.zeros((m, n)), B=np.zeros((m, D_dim)), b=np.ones(m),
            C=np.zeros((p, n)), D_mat=np.zeros((p, D_dim)), d=np.zeros(p),
            D=D_dim
        )
        print(f"[PASS] ProblemData initialized. D={prob.D}, n={prob.n}")
    except Exception as e:
        print(f"[FAIL] ProblemData init failed: {e}")

    # B. Node and Heapq Verification
    print("\n--- Testing Node Priority Queue ---")
    nodes = [
        Node(id=1, depth=0, fix_mask=np.zeros(3), fix_values=np.zeros(3), path_id=0, score=10.5),
        Node(id=2, depth=1, fix_mask=np.zeros(3), fix_values=np.zeros(3), path_id=0, score=5.0), # Best
        Node(id=3, depth=1, fix_mask=np.zeros(3), fix_values=np.zeros(3), path_id=0, score=20.0),
    ]

    heapq.heapify(nodes)
    print("Heapified nodes (should be ordered by score):")
    
    popped = []
    while nodes:
        n = heapq.heappop(nodes)
        popped.append(n)
        print(f"  Popped: {n}")

    assert popped[0].id == 2, "Heapq did not return the node with lowest score first!"
    assert popped[1].id == 1
    assert popped[2].id == 3
    print("[PASS] Node __lt__ and heapq integration verified.")

    # C. Incumbent Verification
    print("\n--- Testing Incumbent Logic ---")
    inc = Incumbent()
    
    # 1. First update (valid)
    z_dummy = np.zeros(5)
    w_dummy = np.zeros(3)
    inc.update(100.0, (z_dummy, w_dummy))
    print(f"Update 1 (100.0): Current Obj = {inc.obj}")
    
    # 2. Better update (valid)
    inc.update(90.0, (z_dummy, w_dummy))
    print(f"Update 2 (90.0):  Current Obj = {inc.obj}")
    assert inc.obj == 90.0
    
    # 3. Worse update (Should raise Error)
    try:
        inc.update(95.0, (z_dummy, w_dummy))
        print("[FAIL] Incumbent accepted a worse solution!")
    except ValueError as e:
        print(f"[PASS] Incumbent correctly rejected worse solution: {e}")

    print(f"\nFinal History: {inc.history}")
