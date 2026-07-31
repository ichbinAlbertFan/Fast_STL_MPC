import numpy as np
from typing import List, Tuple, Optional
from bnb_structs import Node, ProblemData 

class BatchBuilder:
    """
    Responsible for converting a set of Host Nodes into GPU-ready Tensor batches.
    Implements 'Layer Skipping' by expanding each node into 2^Ns sub-problems.
    """
    def __init__(self, prob: ProblemData, Np: int, Ns: int):
        self.prob = prob
        self.Np = Np  # Number of Parallel Paths (Queues)
        self.Ns = Ns  # Number of Skipping Layers (Fixing Ns vars at once)
        self.B_per_path = 2 ** Ns
        self.B_total = Np * self.B_per_path
        
        # Pre-compute binary patterns for expansion: Shape (2^Ns, Ns)
        # E.g., for Ns=2: [[0,0], [0,1], [1,0], [1,1]]
        # Using uint8 for efficient broadcasting
        self.bit_patterns = np.array(
            [list(np.binary_repr(i, width=Ns)) for i in range(self.B_per_path)],
            dtype=np.int8
        )

    def _make_batch_y_init(self) -> Optional[np.ndarray]:
        admm = getattr(self.prob, "admm", None)
        if admm is None:
            return None
        horizon, nc = admm.C.shape[0], admm.C.shape[1]
        return np.zeros((self.B_total, horizon, nc), dtype=np.asarray(admm.base_lb).dtype)

    def _make_batch_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        admm = getattr(self.prob, "admm", None)
        if admm is None:
            return (
                np.zeros((self.B_total, self.prob.D), dtype=np.float64),
                np.ones((self.B_total, self.prob.D), dtype=np.float64),
            )
        base_lb = np.asarray(admm.base_lb)
        base_ub = np.asarray(admm.base_ub)
        batch_lb = np.broadcast_to(base_lb[None, :, :], (self.B_total,) + base_lb.shape).copy()
        batch_ub = np.broadcast_to(base_ub[None, :, :], (self.B_total,) + base_ub.shape).copy()
        return batch_lb, batch_ub

    def _apply_fixings(self, batch_lb: np.ndarray, batch_ub: np.ndarray, row_slice: slice, fix_mask: np.ndarray, fix_values: np.ndarray) -> None:
        admm = getattr(self.prob, "admm", None)
        if admm is None:
            fixed = fix_mask.astype(bool)
            batch_lb[row_slice, fixed] = fix_values[fixed]
            batch_ub[row_slice, fixed] = fix_values[fixed]
            return

        mapping = np.asarray(admm.fixing_mask, dtype=bool)
        row_indices = np.arange(batch_lb.shape[0])[row_slice]
        for k in np.where(fix_mask.astype(bool))[0]:
            slot_mask = mapping[:, :, k]
            t_idx, c_idx = np.where(slot_mask)
            for row in row_indices:
                batch_lb[row, t_idx, c_idx] = fix_values[k]
                batch_ub[row, t_idx, c_idx] = fix_values[k]

    def decode_fixings_from_bounds(self, lb: np.ndarray, ub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        admm = getattr(self.prob, "admm", None)
        if admm is None:
            fix_mask = (lb == ub).astype(np.int8)
            fix_values = lb.astype(np.int8)
            return fix_mask, fix_values

        mapping = np.asarray(admm.fixing_mask, dtype=bool)
        fix_mask = np.zeros(self.prob.D, dtype=np.int8)
        fix_values = np.zeros(self.prob.D, dtype=np.int8)
        for k in range(self.prob.D):
            slot_mask = mapping[:, :, k]
            if not np.any(slot_mask):
                continue
            lb_vals = lb[slot_mask]
            ub_vals = ub[slot_mask]
            if np.all(lb_vals == ub_vals) and np.all(lb_vals == lb_vals[0]):
                fix_mask[k] = 1
                fix_values[k] = int(lb_vals[0])
        return fix_mask, fix_values

    def expand_nodes(self,
                     base_nodes: List[Optional[Node]],
                     warm_start_cache: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Expands base nodes into a flat batch of bounds for the QP solver.
        
        Args:
            base_nodes: List of length Np. Can contain None (if queue empty).
            
        Returns:
            batch_lb: (B_total, D) Lower bounds for binary vars
            batch_ub: (B_total, D) Upper bounds for binary vars
            active_mask: (B_total,) True if valid sub-problem, False if padding
        """
        assert len(base_nodes) == self.Np, f"Expected {self.Np} base nodes, got {len(base_nodes)}"

        # Initialize output tensors (Default to 0-1 bounds, inactive)
        # Default State: Unfixed [0, 1], Active=False
        batch_lb, batch_ub = self._make_batch_bounds()
        active_mask = np.zeros(self.B_total, dtype=bool)
        batch_y_init = self._make_batch_y_init()

        for i, node in enumerate(base_nodes):
            # Calculate slice indices for this path in the big batch
            start_idx = i * self.B_per_path
            end_idx = start_idx + self.B_per_path
            
            if node is None:
                # Path is empty/idle: Leave as padding (active=False)
                # Bounds [0, 1] are safe defaults that won't cause numerical errors
                continue

            if batch_y_init is not None and warm_start_cache is not None:
                y_parent = warm_start_cache.get(node.signature())
                if y_parent is not None:
                    batch_y_init[start_idx:end_idx, :, :] = y_parent

            # 1. Identify which variables to fix next
            # Strategy: Pick first Ns variables that are NOT yet fixed in the mask
            # node.fix_mask is 1 where fixed. We want indices where it is 0.
            unfixed_indices = np.where(node.fix_mask == 0)[0]
            
            if len(unfixed_indices) == 0:
                # Edge case: All variables fixed (Leaf node). 
                # Should have been evaluated already, but if passed here:
                # Treat as 1 active child (itself), rest padding.
                active_mask[start_idx] = True
                # Set bounds to existing fixed values
                self._apply_fixings(batch_lb, batch_ub, slice(start_idx, start_idx + 1), node.fix_mask, node.fix_values)
                continue

            # Determine actual number of vars to fix (min of Ns or remaining)
            n_to_fix = min(self.Ns, len(unfixed_indices))
            target_indices = unfixed_indices[:n_to_fix]
            
            # 2. Base Configuration (Inherit from Parent)
            # Apply parent's existing fixed values to the whole slice
            # If parent fixed i to k, then lb[i]=ub[i]=k
            # We construct a base vector first
            self._apply_fixings(batch_lb, batch_ub, slice(start_idx, end_idx), node.fix_mask, node.fix_values)
            
            # 3. Apply New Branching (Layer Skipping)
            # We take the pre-computed bit patterns. 
            # If n_to_fix < Ns, we only use the first 2^n_to_fix patterns
            num_children = 2 ** n_to_fix
            
            # Slice the valid patterns: (num_children, n_to_fix)
            valid_patterns = self.bit_patterns[:num_children, -n_to_fix:] 
            
            # Inject these patterns into the bounds arrays
            # For the rows [start_idx : start_idx + num_children]
            # At columns [target_indices]
            # Set lb = ub = pattern
            
            # Advanced Indexing: 
            # We need to update specific columns for a range of rows.
            # batch_lb[row_slice, col_indices] shape is (num_children, n_to_fix)
            
            # Map valid_patterns (0/1) to bounds
            rows = slice(start_idx, start_idx + num_children)
            
            admm = getattr(self.prob, "admm", None)
            if admm is None:
                batch_lb[rows, target_indices] = valid_patterns
                batch_ub[rows, target_indices] = valid_patterns
            else:
                row_indices = np.arange(start_idx, start_idx + num_children)
                for local_idx, k in enumerate(target_indices):
                    slot_mask = np.asarray(admm.fixing_mask[:, :, k], dtype=bool)
                    t_idx, c_idx = np.where(slot_mask)
                    for row_offset, row in enumerate(row_indices):
                        batch_lb[row, t_idx, c_idx] = valid_patterns[row_offset, local_idx]
                        batch_ub[row, t_idx, c_idx] = valid_patterns[row_offset, local_idx]
            
            # 4. Mark Active
            active_mask[start_idx : start_idx + num_children] = True

        return batch_lb, batch_ub, active_mask, batch_y_init

# --- Verification Script ---

if __name__ == "__main__":
    # Mock imports for standalone testing
    from dataclasses import dataclass
    
    @dataclass(frozen=True)
    class MockProblemData:
        D: int
        
    @dataclass
    class MockNode:
        fix_mask: np.ndarray
        fix_values: np.ndarray

    print("=== Running BatchBuilder Verification ===\n")
    
    # Setup: D=5, Np=1, Ns=2
    # Batch Size should be 1 * 2^2 = 4
    D = 5
    Ns = 2
    Np = 1
    prob = MockProblemData(D=D)
    builder = BatchBuilder(prob, Np, Ns)
    
    print(f"Initialized Builder: B_total={builder.B_total} (Np={Np}, Ns={Ns})")
    
    # Create a Node where index 0 is already fixed to 1
    # fix_mask:   [1, 0, 0, 0, 0]
    # fix_values: [1, 0, 0, 0, 0]
    # Unfixed vars are indices [1, 2, 3, 4]
    # Expand should pick [1, 2] and generate 00, 01, 10, 11
    
    fix_mask = np.array([1, 0, 0, 0, 0], dtype=np.int8)
    fix_values = np.array([1, 0, 0, 0, 0], dtype=np.int8)
    node = MockNode(fix_mask, fix_values)
    
    print(f"Base Node: Fixed indices={np.where(fix_mask)[0]}, Values={fix_values[fix_mask.astype(bool)]}")
    
    # Execute Expansion
    lb, ub, mask, _ = builder.expand_nodes([node])
    
    print("\n--- Output Verification ---")
    print(f"Active Mask: {mask}")
    
    assert np.all(mask), "All 4 children should be active"
    
    # Expected output columns:
    # Col 0: Always 1 (Inherited)
    # Col 1, 2: Cycles 00, 01, 10, 11 (Branched)
    # Col 3, 4: Always [0, 1] (Unfixed)
    
    for b in range(builder.B_total):
        # Format bounds as intervals
        row_str = " | ".join([f"[{int(lb[b,i])},{int(ub[b,i])}]" for i in range(D)])
        print(f"Child {b}: {row_str}")
        
        # Check Inheritance
        assert lb[b, 0] == 1 and ub[b, 0] == 1, f"Child {b} failed to inherit Col 0"
        
        # Check Unfixed
        assert lb[b, 3] == 0 and ub[b, 3] == 1, f"Child {b} Col 3 should be unfixed"
        
        # Check Branching (Col 1, 2 should be equal for fixed)
        assert lb[b, 1] == ub[b, 1], "Col 1 not fixed"
        assert lb[b, 2] == ub[b, 2], "Col 2 not fixed"
    
    # Check uniqueness of branched vars
    branched_vals = lb[:, 1:3]
    unique_rows = np.unique(branched_vals, axis=0)
    print(f"\nUnique branched patterns found: {len(unique_rows)}")
    assert len(unique_rows) == 4, "Did not generate all 4 combinations"
    
    print("\n[PASS] BatchBuilder Logic Verified.")
