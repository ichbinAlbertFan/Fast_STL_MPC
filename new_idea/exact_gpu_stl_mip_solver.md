# Exact GPU STL-MIP Solver: Current Design and Evidence

## Scope

This branch targets an exact discrete optimization layer rather than a
relaxation-only STL controller. The current fragment supports:

- bounded eventually witnesses and target alternatives;
- dwell, precedence DAGs, global convex predicates, and atomic strong-until;
- sampled-time static or predicted moving AABB avoidance;
- affine linear dynamics, bounded control/velocity, and convex quadratic
  objectives, with a required FP64 `BaseQP`.

Each `(obstacle, knot)` is represented by an equivalent four-cell convex union:
left, right, below within the obstacle x-span, or above within the obstacle
x-span. This union equals the expanded AABB outside-set while removing most
duplicate face witnesses. General STL negation, trigger-response, arbitrary
nested until, nonlinear dynamics, and general polytope obstacles are not yet in
the exact fragment.

## Solver Pipeline

1. Build all event and obstacle categorical domains without enumerating leaves.
2. Apply exact precedence support, fixed-initial-state filtering,
   outward-rounded affine interval reachability, and obstacle cell
   compatibility. Double-integrator-specific transition support is enabled
   only for an exact matrix match.
3. Compile a partial node using mandatory rows plus singleton literals only.
   Every unresolved group is omitted, so the QP is a relaxation of every child.
4. Solve fixed-shape pages with the shared-metric MAPS/RSS kernel. Screening
   pages use a metadata-only JIT result; full trajectories are retained only
   for leaves, bounded primal attempts, or certified-conflict replay.
5. Use conservative quadratic dual bounds for objective pruning.
6. Reuse categorical literal probes as strong-branch lookahead: the minimum
   valid child bound strengthens the parent union, and child-specific bounds
   drive branch ordering and pruning without changing exactness.
7. Promote infeasibility only after an independent FP64 bounded-domain Farkas
   verifier accepts the ray. A metadata-only detection replay is accepted only
   with the replay's own status, bound, certificate flag, and ray.
8. Turn accepted conflicts into no-good clauses and apply global unit
   propagation. Literals whose fixed-layout rows have exactly zero ray
   multipliers are removed only after model/basis ordering, unique row
   ownership, and actual compiled-row equality checks; any mismatch retains the
   original conjunction.
9. Branch categorically on one STL group so its alternatives form a complete
   schedule partition and map naturally to a GPU page.
10. Seed incumbents with preferred event completions and route-guided trajectories;
   these heuristics never remove values or generate lower bounds.
11. Exact-Gram polish and original-unit STL/geometry validation gate every
    incumbent.

The dynamics remain stage-local: all continuous kernels preserve the
`(x_t, u_t, x_{t+1})` structure required by TVLQR/PAS. Logic is handled outside
the QP kernel; it does not introduce dense cross-time rows.

## Certificate Semantics

An accepted cut records:

- the singleton literal no-good and parent domain masks;
- normalized sparse ray and conservative support/roundoff terms;
- verifier version, FP64 dtype, infeasibility tolerance, and a SHA-256 hash of
  `A, B, c, C, D, lb, ub, active`, plus the control domain.

The current claims should be phrased as **numerically verified and
conservative in FP64**. They are not formal machine proofs: XLA reassociation,
subnormal handling, and all internal operations are not enclosed by directed
interval arithmetic.

## Current Complex Result

The checked local smoke run uses `warehouse_dag`, `T=20`, four temporal events,
three obstacles, and 63 obstacle-knot groups. With a 64-node budget it finds a
trajectory that passes continuous obstacle validation and reports a valid open
lower bound. On the current sandbox process JAX cannot initialize CUDA and
falls back to CPU; a representative run reported:

- status `NODE_LIMIT`;
- tracking-objective upper/lower bounds about `11.2023 / 9.6043`, hence a
  full-objective relative gap about `14.265%`;
- 64 processed nodes;
- 78 certificate/literal cuts and 117 bound prunes, including 99 child
  partitions pruned using lookahead bounds;
- Farkas support cores removed 1,514 irrelevant singleton literals, producing
  34 global no-good unit cuts and seven no-good conflicts;
- positive continuous clearance and positive STL robustness.

The previously displayed `0.586%` divided the same absolute gap by the
offset-omitted raw QP objective. Relative gaps are not invariant to additive
constants, so that number is retained only as historical debugging context and
must not be used in comparisons.

The generated JSON and PNG are in `example_outputs/exact_stl_theory/`; filenames
encode the scene, horizon, seed, incumbent obstacle-gate mode, page size, node
budget, iteration budget, and tolerance. Each JSON also records the full solver
configuration, software versions, and Git revision/dirty state. GPU timings
must be rerun in the user's CUDA-visible terminal before they are publication
evidence.

## Publication Gaps

The implementation is now a credible exact-solver prototype, but it is not yet
a complete paper result. Remaining work is:

1. Run clean GPU scaling experiments over horizons, event counts, obstacle
   counts, and page sizes with repeated seeds and warm/cold timing separated.
2. Compare against a commercial MIQP solver, CPU OSQP-based enumeration, the
   heuristic MAPS schedule pool, and ablations for propagation, categorical
   branching, certificates, no-goods, and shared factors.
3. Demonstrate solved instances with a declared optimality tolerance, not only
   good node-limited incumbents.
4. Strengthen the new categorical lookahead and conflict generalization;
   current partial disjunctions still have weak root bounds and the 64-node
   complex run remains far from a publishable gap.
5. Decide whether the paper claims sampled-time exactness only or adds a separate
   exact segment-corridor formulation. Continuous validation alone is a safety
   gate, not completeness for all continuous-time collision-free trajectories.
6. Add environment lockfiles, repeated-run aggregation, and statistical
   analysis around the per-run provenance now written by the exact solver.
