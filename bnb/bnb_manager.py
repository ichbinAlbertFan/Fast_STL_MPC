import heapq
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from bnb_structs import Node, NodeStatus, Incumbent, ProblemData
from bnb_solver import QPResult, QPStatus
from bnb_batcher import BatchBuilder

class BnBManager:
    """
    Manages the search tree, priority queues, and node lifecycle.
    Acts as the 'Host' logic coordinator.
    """
    def __init__(self, prob: ProblemData, Np: int, incumbent: Incumbent):
        self.prob = prob
        self.Np = Np
        self.incumbent = incumbent
        self.batcher = BatchBuilder(prob, Np, Ns=1)
        
        # Priority Queues: List of lists (heaps), one per path
        self.queues: List[List[Node]] = [[] for _ in range(Np)]
        self.warm_start_cache = {}
        
        # metrics
        self.nodes_processed = 0
        self.nodes_pruned = 0

    def add_root(self, root_node: Node):
        """Initializes the search with a root node."""
        heapq.heappush(self.queues[0], root_node)

    def select_base_nodes(self) -> List[Optional[Node]]:
        """
        Selects one best node from each queue for the next batch.
        Implements 'Work Stealing' load balancing.
        
        Returns:
            List of size Np. Elements are Node objects or None (if globally empty).
        """
        selected_nodes: List[Optional[Node]] = []
        
        for i in range(self.Np):
            # 1. Try to take from own queue
            if self.queues[i]:
                node = heapq.heappop(self.queues[i])
                selected_nodes.append(node)
            else:
                # 2. Queue empty: Attempt to steal from the largest queue
                # Find index of queue with max length
                lengths = [len(q) for q in self.queues]
                max_len = max(lengths)
                donor_idx = lengths.index(max_len)
                
                if max_len > 0:
                    # Steal!
                    node = heapq.heappop(self.queues[donor_idx])
                    # Update path_id to match the new owner (important for consistency)
                    node.path_id = i 
                    selected_nodes.append(node)
                else:
                    # Globally empty (or at least no work available right now)
                    selected_nodes.append(None)
                    
        return selected_nodes

    def process_results(self, 
                        results: QPResult, 
                        batch_lb: np.ndarray, 
                        batch_ub: np.ndarray, 
                        parents: List[Optional[Node]]) -> None:
        """
        Converts batch QP results into new Nodes or updates Incumbent.
        
        Args:
            results: Output from SolverAdapter
            batch_lb, batch_ub: The bounds used to define these sub-problems
            parents: The list of base nodes (used for depth/lineage tracking)
        """
        # Convert JAX arrays to numpy for host processing
        objs = np.array(results.obj)
        statuses = np.array(results.status)
        active_mask = np.array(results.active_mask)
        # Assuming solution is available for integer check (optional in MVP)
        sols = np.array(results.sol) 
        y_opt = np.array(results.y_opt)
        
        # Batch size
        B = len(objs)
        # Calculate B_per_path to map back to parents
        B_per_path = B // self.Np

        for b in range(B):
            if not active_mask[b]:
                continue
                
            self.nodes_processed += 1
            path_idx = b // B_per_path
            parent = parents[path_idx]
            
            # 1. Check Solver Status
            status = QPStatus(statuses[b])
            
            if status == QPStatus.NUMERIC_FAIL:
                # Log failure, do not prune safely, but drop from queue to avoid loops
                # In robust code, might retry or branch differently. Here we drop.
                continue
                
            if status == QPStatus.INFEASIBLE_DETECTED:
                # Prune (Infeasible)
                self.nodes_pruned += 1
                continue

            # 2. Loose Bound Pruning
            # Optimization: If obj >= incumbent, prune immediately
            # Note: Strict inequality (>) allows keeping nodes with same obj
            # but usually we want obj < incumbent to proceed.
            obj_val = float(objs[b])
            if obj_val >= self.incumbent.obj:
                self.nodes_pruned += 1
                continue

            # 3. Integer Feasibility Check
            # Check if binary vars in solution are actually integers (within tol)
            # Solution layout: [z, w]
            w_sol = sols[b, self.prob.n:] # Extract binary part
            
            # Simple tolerance check
            dist_to_int = np.minimum(np.abs(w_sol - 0), np.abs(w_sol - 1))
            is_integer = np.max(dist_to_int) < 1e-5
            
            if is_integer:
                # Found a candidate!
                updated = self.incumbent.update(obj_val, (sols[b, :self.prob.n], w_sol))
                if updated:
                    print(f"   >>> [Incumbent Updated] New Best: {obj_val:.4f} (Depth: {parent.depth + 1 if parent else 0})")
                # Prune (Fathomed by integrality)
                continue

            # 4. Create New Node (Branch)
            # We need to reconstruct the fix_mask/values from the bounds
            # This is robust: if lb==ub, it's fixed.
            current_lb = batch_lb[b]
            current_ub = batch_ub[b]
            
            new_fix_mask, new_fix_values = self.batcher.decode_fixings_from_bounds(current_lb, current_ub)
            self.warm_start_cache[(new_fix_mask.tobytes(), new_fix_values.tobytes())] = y_opt[b]
            
            # Depth calculation: Parent depth + (new fixes - old fixes)
            # Or just count total fixes
            new_depth = int(np.sum(new_fix_mask))
            
            new_node = Node(
                id=self.nodes_processed, # Simple ID generation
                depth=new_depth,
                fix_mask=new_fix_mask,
                fix_values=new_fix_values,
                path_id=path_idx, # Inherit path/queue ID
                score=obj_val,    # Greedy Best-First: Use loose bound as score
                status=NodeStatus.EVALUATED
            )
            
            # Push to the specific path's queue
            heapq.heappush(self.queues[path_idx], new_node)

# --- Verification Script ---

if __name__ == "__main__":
    print("=== Running BnBManager Verification ===\n")
    
    # Mock Objects
    @dataclass
    class MockProblem:
        n: int = 2
        D: int = 2
        
    prob = MockProblem()
    inc = Incumbent()
    Np = 2
    manager = BnBManager(prob, Np, inc)
    
    print(f"[Init] initialized with Np={Np} queues.")
    
    # 1. Test Select/Steal
    # Add root to Q0
    root = Node(id=0, depth=0, fix_mask=np.zeros(2), fix_values=np.zeros(2), path_id=0, score=10.0)
    manager.add_root(root)
    
    print(f"Q0 size: {len(manager.queues[0])}, Q1 size: {len(manager.queues[1])}")
    
    # Select: Should get root from Q0, and Q1 should steal from Q0?
    # Wait, Q0 only has 1 node. If Q1 steals, Q0 becomes empty.
    # Let's add 2 nodes to Q0 to test stealing properly.
    node2 = Node(id=1, depth=0, fix_mask=np.zeros(2), fix_values=np.zeros(2), path_id=0, score=12.0)
    heapq.heappush(manager.queues[0], node2)
    
    print("Added 2 nodes to Q0. Q1 is empty.")
    selected = manager.select_base_nodes()
    
    print(f"Selected: {[n.id if n else 'None' for n in selected]}")
    # Expectation: 
    # i=0 takes best from Q0 (id=0, score 10)
    # i=1 sees Q1 empty, steals from Q0 (id=1, score 12)
    
    assert selected[0].id == 0, "Path 0 should take best node"
    assert selected[1].id == 1, "Path 1 should steal node"
    assert selected[1].path_id == 1, "Stealed node should have updated path_id"
    assert len(manager.queues[0]) == 0, "Q0 should be empty now"
    print("[PASS] Load Balancing / Stealing logic.")

    # 2. Test Process Results
    print("\n--- Testing Result Processing ---")
    
    # Mock QP Results for 2 items (1 per path)
    # Item 0: Obj 15.0 (Worse than inc inf), Not integer
    # Item 1: Obj 5.0 (Better), Integer
    
    from collections import namedtuple
    # Mocking QPResult tuple
    MockRes = namedtuple('QPResult', ['obj', 'status', 'active_mask', 'sol', 'y_opt'])
    
    objs = [15.0, 5.0]
    status = [QPStatus.CONVERGED, QPStatus.CONVERGED]
    active = [True, True]
    
    # Sol: [z, w] -> z size 2, w size 2
    # Item 0: w=[0.5, 0.5] (fractional)
    # Item 1: w=[1.0, 0.0] (integer)
    sol0 = np.array([0,0, 0.5, 0.5])
    sol1 = np.array([0,0, 1.0, 0.0])
    sols = np.vstack([sol0, sol1])
    
    mock_results = MockRes(objs, status, active, sols, np.zeros((2, prob.D)))
    
    # Dummy bounds (needed for reconstruction)
    batch_lb = np.zeros((2, 2))
    batch_ub = np.ones((2, 2))
    
    parents = [selected[0], selected[1]]
    
    manager.process_results(mock_results, batch_lb, batch_ub, parents)
    
    # Verification:
    # Item 0 should be added to Q0 (score 15)
    # Item 1 should Update Incumbent and NOT be added (Fathomed)
    
    print(f"Q0 size: {len(manager.queues[0])}")
    print(f"Q1 size: {len(manager.queues[1])}")
    print(f"Incumbent: {manager.incumbent.obj}")
    
    assert len(manager.queues[0]) == 1, "Non-int node should be pushed to Q0"
    assert len(manager.queues[1]) == 0, "Int node should be fathomed (not pushed)"
    assert manager.incumbent.obj == 5.0, "Incumbent should update"
    
    print("[PASS] Result processing and Incumbent update.")
