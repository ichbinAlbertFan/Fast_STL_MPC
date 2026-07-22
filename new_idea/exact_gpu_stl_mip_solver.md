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
10. Once all event groups in a node are singleton, treat the remaining obstacle
    groups lazily. Inspect the event-fixed relaxation trajectory against the
    actual fixed-layout rows of every still-allowed obstacle cell, complete the
    satisfied cells under support edges and learned no-goods, then compile and
    validate that complete assignment. If the validated upper bound and the
    event-fixed node lower bound close the requested gap, the whole obstacle
    subtree is closed without enumerating its leaves. This is an exact
    relaxation-completion test, not rounding-based pruning.
11. A bounded exact-Gram refinement is used when the shared-envelope iterate has
    not converged enough to satisfy the fixed event rows. `MAX_ITER` is never
    promoted: only a converged, original-unit validated refinement can become an
    incumbent or close a partition. If a trajectory violates an unresolved
    group, that group may be chosen for the next complete categorical partition,
    but no option is deleted from the violation alone.
12. Build a bounded route-guided candidate pool without changing the search
    partition. Route-specific logic-family envelopes batch the guide solves on
    the accelerator, an original-unit residual score selects a small top set,
    and candidate-specific exact-Gram solves refine only that set. These guides
    never remove values or generate lower bounds.
13. Map a converged route guide back to one exact event/obstacle leaf and require
    original-unit QP feasibility, the complete STL formula, sampled obstacle
    membership, and continuous obstacle clearance before it becomes an
    incumbent. A guide may be stricter than the exact leaf; that is valid for an
    upper bound but never for pruning.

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

## Lazy Obstacle Closure

For an event-fixed partial node, let `R` be the convex QP with all unresolved
obstacle groups omitted and let `U` be the union of its complete obstacle
children. Then `U` is a subset of `R`. If a minimizer candidate of `R` is also
validated in one member of `U`, its objective is an upper bound for `U`; the
dual bound of `R` remains a lower bound for `U`. Closing those two bounds proves
the complete obstacle subtree to the configured tolerance. The completion
search uses only obstacle literals whose real affine rows are satisfied by the
trajectory, and it also enforces domain support and learned no-goods.

This exploits a common STL-MPC case that ordinary eager BnB misses: many
obstacle disjunctions are nonbinding after a temporal schedule is chosen. The
worst-case combinatorics remain exponential when they are binding. An invalid
or unconverged trajectory merely falls back to ordinary branching; it cannot
produce a cut.

## Current Complex Results

The checked CPU experiments use `T=20`, page size 16, 80 probe iterations, one
strong-branch group per round, a 64-node limit, and a `1e-3` full-objective
tolerance. All reported incumbents pass the continuous obstacle gate.

| scene | eager baseline | lazy completion | created / processed | completion polish / closure |
|---|---:|---:|---:|---:|
| `warehouse_dag`, seeds 0/1/7 | `NODE_LIMIT`, 14.2646% gap | `OPTIMAL_TOLERANCE`, 0.0000482% gap | 76 / 64 | 1 / 1 |
| `moving_until`, seed 0 | `NODE_LIMIT`, 8.0106% gap | `OPTIMAL_TOLERANCE`, 0.0879% gap | 31 / 31 | 2 / 1 |
| `multi_task_merge`, seed 0 | `NODE_LIMIT`, 7.6899% gap | `NODE_LIMIT`, 0.1710% gap | 72 / 64 | 6 / 1 |

For `warehouse_dag`, the lazy run reports tracking-objective upper/lower bounds
`9.607139246 / 9.607134614`. An independent exhaustive audit enumerated all
14,080 precedence-valid event assignments with obstacles relaxed. HiGHS found
383 linearly feasible assignments and CLARABEL solved all 383 QPs; the global
event-only optimum is `9.607139265`. The lazy solver returns the same event
assignment and a continuously safe trajectory at that objective, so the
obstacle-union subtree is genuinely closed rather than hidden by a weak gap
normalization.

The same exhaustive audit also gives a useful negative result: the full event
union raises the previous lower bound by only `0.00281845`, or about `0.1764%`
of the old absolute gap. A root-only exhaustive event table would therefore
spend thousands of QP lanes without addressing this instance's bottleneck, so
it is not enabled.

CPU cold solver-call times remained in the same range for the first two scenes
and increased for `multi_task_merge` when several exact refinements were needed.

The previously displayed `0.586%` divided the same absolute gap by the
offset-omitted raw QP objective. Relative gaps are not invariant to additive
constants, so that number is retained only as historical debugging context and
must not be used in comparisons.

The generated JSON and PNG are in `example_outputs/exact_stl_theory/`; filenames
encode the scene, horizon, seed, incumbent obstacle-gate mode, page size, node
budget, iteration budget, and tolerance. Each JSON also records the full solver
configuration, software versions, and Git revision/dirty state.

## Current CPU/CUDA Evidence

A clean paired study at revision `a123a80` used JAX/JAXlib 0.7.2, FP64 on both
backends, an NVIDIA GeForce RTX 4060 Laptop GPU, page size 16, and two timed warm
repetitions for each of three seeds. All 18 CPU/CUDA pairs used the same search
tree: status, event assignment, node counts, and validation result matched. The
maximum CPU/CUDA upper- or lower-bound difference was `1.71e-13`; robustness and
continuous-clearance differences were below `4.5e-15`.

| scene | pairs | CPU median (s) | CUDA median (s) | median CPU/CUDA time |
|---|---:|---:|---:|---:|
| `moving_until` | 6 | 3.506 | 7.945 | 0.458 |
| `warehouse_dag` | 6 | 8.649 | 15.257 | 0.583 |
| `multi_task_merge` | 6 | 15.840 | 27.237 | 0.587 |

Values below one in the last column favor CPU. This is therefore negative
performance evidence, not a GPU-speedup result. Median CUDA probe-device time
was 2.5--3.9 times the CPU probe time, and CUDA also increased setup, refinement,
and host/device synchronization costs. The current pages are too small and too
serial to amortize GPU launch/synchronization overhead, while exact bound and
certificate work requires FP64. The result supports backend correctness but
rules out a GPU acceleration claim for the current execution scheme on this
hardware.

## Publication Experiment Infrastructure

The branch now contains the reproducible machinery needed to execute the main
experimental claims without changing solver semantics:

- `run_exact_stl_study.py` expands scene, horizon, seed, page size, node limit,
  probe-iteration, backend, and ablation grids into isolated benchmark suites.
- The benchmark worker records post-domain-filter event/obstacle group and
  option counts. Its synchronized internal timing separates setup, host
  search/row compilation, batched probe device work, metadata transfer, exact
  refinement, and validation; these disjoint phases sum to internal wall time.
- `analyze_exact_stl_study.py` produces per-run, scaling, multi-seed stability,
  paired ablation, and paired CPU/CUDA tables with strict source/config checks.
  Stability rows distinguish cross-seed task variation from within-seed repeat
  drift and retain minimum robustness/continuous-clearance evidence.
- `plot_exact_stl_study.py` renders warm scaling, solve/incumbent rate,
  ablation, and CPU/CUDA panels without pooling cold and warm records.
- The paired `no-route-screen` variant sets the route candidate pool to zero
  while retaining the remaining exact search and node-local primal machinery.
- `exact_stl_exhaustive_reference.py` completely enumerates bounded small
  event/obstacle partitions and solves every leaf with independent sparse
  OSQP. Any unclassified numerical leaf makes the reference inconclusive.
- `compare_exact_stl_heuristic.py` compares globally solved lazy results with
  validated MAPS candidate-pool incumbents at the same scene/seed/horizon and
  source revision. Different timing scopes are shown but not converted into a
  misleading speedup.

These tools establish the experimental protocol. The first clean CPU/CUDA table
is recorded above; broader scaling and ablation tables are still required.

## Publication Gaps

The implementation is now a credible exact-solver prototype, but it is not yet
a complete paper result. Remaining work is:

1. Redesign GPU execution before making a speedup claim. The first clean paired
   study is slower on CUDA. The next implementation must batch work across
   frontier nodes, retain more queue/metadata state on device, and reduce the
   per-node synchronization path. Page-size and horizon scaling should then be
   rerun on both the available consumer GPU and hardware with stronger FP64.
2. Run the implemented exhaustive OSQP, MAPS heuristic, eager/lazy,
   strong-branch, violation-branch, and route-screen comparisons at publication
   scale. A commercial MIQP solver and deeper propagation/certificate/no-good/
   shared-factor ablations remain outstanding.
3. Scale the solved cases beyond `T=20`. The five-event `weaving_patrol` is
   dynamically infeasible at `T=20`; at `T=48` the route screen now supplies a
   continuously validated incumbent within 64 nodes, but the remaining optimality
   gap is large. Lower-bound/search scaling, rather than incumbent discovery, is
   now the limiting issue on that stress case.
4. Batch event-fixed exact refinements on GPU if their frequency grows. The
   current bounded refinement path uses a node-specific exact Gram factor and
   is intentionally sparse, but it is not yet a panelized throughput path.
5. Decide whether the paper claims sampled-time exactness only or adds a separate
   exact segment-corridor formulation. Continuous validation alone is a safety
   gate, not completeness for all continuous-time collision-free trajectories.
6. Add an environment lockfile. Repeated-run aggregation and provenance-checked
   statistical tables are implemented, but their final clean evidence is not.
