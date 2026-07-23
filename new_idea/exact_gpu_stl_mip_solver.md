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
4. Solve fixed-shape pages with the shared-metric MAPS/RSS kernel. Frontier
   wave, device page, and child-admission sizes are independent. All pages in
   one logical probe round are launched before one synchronization and one
   aggregated metadata transfer; full trajectories are retained only for
   leaves, bounded primal attempts, or accepted-certificate replay.
5. Use conservative quadratic dual bounds for objective pruning.
6. Reuse categorical literal probes as strong-branch lookahead: the minimum
   valid child bound strengthens the parent union, and child-specific bounds
   drive branch ordering and pruning without changing exactness.
7. Optionally generate ADMM multiplier and Farkas candidates in FP32, then
   evaluate every lower bound and certificate against the original FP64
   `BaseQP`, rows, and bounded control domain. FP32 status, objective, or ray is
   never itself a BnB decision. Failed FP32 setup, or a lane with neither an
   accepted FP64 certificate nor a valid FP64 bound, falls back to the original
   FP64 probe.
8. Turn accepted conflicts into no-good clauses and apply global unit
   propagation. Literals whose fixed-layout rows have exactly zero ray
   multipliers are removed only after model/basis ordering, unique row
   ownership, and actual compiled-row equality checks; any mismatch retains the
   original conjunction.
9. Branch categorically on one STL group so its alternatives form a complete
   schedule partition. Child probes and their verified bounds are retained in
   a deferred branch bundle; only a bounded number of best children enter the
   next frontier wave. The bundle's minimum remaining bound stays in the global
   lower-bound calculation, so deferral cannot create false optimality.
10. Once all event groups in a node are singleton, treat the remaining obstacle
    groups lazily. Inspect the event-fixed relaxation trajectory against the
    actual fixed-layout rows of every still-allowed obstacle cell, complete the
    satisfied cells under support edges and learned no-goods, then compile and
    validate that complete assignment. If the validated upper bound and the
    event-fixed node lower bound close the requested gap, the whole obstacle
    subtree is closed without enumerating its leaves. This is an exact
    relaxation-completion test, not rounding-based pruning.
11. A bounded exact-Gram refinement is used when the shared-envelope iterate has
    not converged enough to satisfy the fixed event rows. Node-specific exact
    Grams, TVLQR/PAS factors, and warm states remain distinct, but same-shape
    refinements in one wave are stacked into a heterogeneous batch. An optional
    mixed path solves these refinements in FP32, recomputes the objective and
    validates primal feasibility on the original FP64 QP, and independently
    verifies the FP64 dual lower bound. It labels an accepted primal only as
    `VALIDATED_FEASIBLE`, never as FP64 `QP_CONVERGED`; pruning and partition
    closure still require the verified bound and the ordinary gap test. Invalid
    lanes are collected into one FP64 recovery batch, reusing a finite FP32 warm
    state when available. Results are consumed in the original node order. If a
    trajectory violates an unresolved group, that group may be chosen for the
    next complete categorical partition, but no option is deleted from the
    violation alone.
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

The dynamics remain stage-local: all shared and node-specific kernels preserve the
`(x_t, u_t, x_{t+1})` structure required by TVLQR/PAS. Logic is handled outside
the QP kernel; it does not introduce dense cross-time rows.

## Adaptive Wavefront and Numerical Backpressure

The solver no longer equates a larger GPU page with a larger active search
frontier. `frontier_wave_size` limits nodes selected by best bound,
`device_batch_size` controls fixed-shape accelerator pages, and
`child_admission_budget` limits how many deferred categorical children may enter
one wave. Increasing device width can therefore reduce launches without
unconditionally admitting more low-quality branches.

Numerical outcomes also carry explicit backpressure. A converged FP64 probe may
continue normally. A `MAX_ITER` lane may contribute only an independently
verified FP64 lower bound and remains eligible for a complete categorical
partition. A lane with no valid bound and no verified certificate is parked as
unresolved; it is not silently requeued as evidence and cannot be reported as
optimal or infeasible. Non-finite and other unverified numerical states never
delete a branch.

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
or unconverged trajectory cannot produce a cut. A `MAX_ITER` probe with a
separately valid FP64 bound may still support ordinary complete branching;
without such a bound the node remains unresolved.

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

## Post-redesign CPU/CUDA Evidence

A clean warm comparison at revision `31b22dd` used `T=20`, page/wave size 16,
child-admission budget 4, 80 probe iterations, and the same 64-node limit on
`multi_task_merge`. Each cell contains two timed repetitions after an untimed
warmup. CPU and CUDA used JAX/JAXlib 0.7.2 with FP64 enabled; CUDA ran on an
NVIDIA GeForce RTX 4060 Laptop GPU.

| backend | probe mode | wall median (s) | probe device (s) | exact polish (s) | host search (s) |
|---|---|---:|---:|---:|---:|
| CPU | FP64 | 9.804 | 3.947 | 2.048 | 3.293 |
| CPU | FP32 candidate + FP64 verify | 11.473 | 5.021 | 2.107 | 3.598 |
| CUDA | FP64 | 21.827 | 10.825 | 5.637 | 4.139 |
| CUDA | FP32 candidate + FP64 verify | 18.352 | 4.691 | 6.391 | 5.232 |

All four cells returned `NODE_LIMIT` after 64 nodes with a validated incumbent.
For the same precision mode, CPU/CUDA upper and lower bounds differed by at most
`1.14e-11` and `4.93e-10`, respectively. The mixed path verified all 696 FP32
candidate lanes in FP64 and required zero FP64 probe recoveries.

The redesign establishes a narrower positive claim: on CUDA, mixed precision
reduced probe-device time by `2.31x` and reduced end-to-end time by 15.9%
relative to the CUDA FP64 path (`1.19x` speedup). It does not yet establish an
end-to-end GPU speedup. CUDA mixed remained `1.60x` slower than CPU mixed, and
CUDA FP64 remained `2.23x` slower than CPU FP64. Mixed CUDA also varied from
`16.657s` to `20.047s` across only two repetitions, so more repeats are needed.

The remaining CUDA costs are now exact refinement (`6.39s` median), host search
(`5.23s`), and setup (`1.69s`), rather than the shared probe alone. The nine
exact-refinement lanes were executed in four heterogeneous batches, but their
node-specific factors and solves remain FP64. The versioned medians and SHA-256
hashes of the four raw worker files are recorded in
`exact_gpu_stl_adaptive_results_2026-07-22.csv`.

### Verified mixed-refinement ablation

A second clean warm comparison at revision `aef5bfe` isolated the new
mixed-precision refinement path. Both variants retained FP32 probe candidates
with FP64 bound/certificate verification; only the exact-refinement precision
changed. Each cell again contains two timed repetitions after an untimed
warmup.

| backend | refinement mode | wall median (s) | probe device (s) | refinement (s) |
|---|---|---:|---:|---:|
| CPU | FP64 | 11.419 | 4.996 | 2.111 |
| CPU | FP32 candidate + FP64 verify/recover | 12.370 | 4.972 | 3.033 |
| CUDA | FP64 | 16.356 | 3.883 | 5.581 |
| CUDA | FP32 candidate + FP64 verify/recover | 17.823 | 3.860 | 6.819 |

Four of nine FP32 refinement lanes passed the original FP64 primal and bound
checks. Five boundary-active lanes failed primal validation and were recovered
in three FP64 batches; there were no factor, non-finite, or bound rejections.
The refinement ablation preserved the status, selected assignment, certificate
fingerprints, 64 processed nodes, 18 frontier waves, and all non-refinement
counters. On CUDA it nevertheless increased refinement time by 22.2% and wall
time by 9.0%. Full-budget mixed refinement is therefore negative evidence and
remains disabled by default.

Iteration traces were bimodal: the four accepted lanes stopped between 305 and
404 iterations, while all five rejected lanes reached the 900-iteration limit.
The solver therefore exposes an independent FP32 candidate iteration budget;
FP64 recovery keeps the full refinement budget and all original validation and
bound gates. This is an ablation control, not a claimed optimization: an early
handoff can make the FP64 recovery start worse, so only a paired CUDA result can
justify a non-default cap. The clean medians, rejection counts, revision, and
raw-file hashes are recorded in
`exact_gpu_stl_polish_results_2026-07-22.csv`.

### Device-batched exact factor setup

Revision `399fad9` removes the per-lane Host setup that remained in the FP64
refinement path. Fixed-shape node rows now enter one JAX outer-lane `vmap` that
constructs each exact Gram, computes the bounded numerical jitter, and builds
the node-specific TVLQR/PAS factor. The inner factorization still scans only
along the original stage axis; it does not form a dense horizon-wide QP. Bad
lanes carry explicit setup diagnostics and a finite fallback factor, and no
result is consumed unless the original exact-factor setup is valid. Ordinary
FP64 node-probe pages also dispatch as one macro-wave before synchronized
metadata transfer; accepted-certificate replays form a second aggregate wave
only when required.

A clean five-repetition warm cohort used the same `multi_task_merge`, `T=20`,
64-node configuration and the same RTX 4060 Laptop GPU:

| backend | wall median (s) | probe device (s) | exact refinement (s) | wall range (s) |
|---|---:|---:|---:|---:|
| CPU | 9.313 | 4.789 | 0.314 | 9.250--9.947 |
| CUDA | 13.332 | 4.530 | 1.441 | 12.240--14.191 |

Relative to the clean pre-batching records at `aef5bfe`, refinement improved
from `2.111s` to `0.314s` on CPU (`6.73x`) and from `5.581s` to `1.441s` on
CUDA (`3.87x`). End-to-end time improved by 18.4% on CPU and 18.5% on CUDA.
All records retained the same `NODE_LIMIT` status, assignment, 64 processed
nodes, 18 frontier waves, 67 probe batches, 751 probe lanes, four physical
refinement batches, nine refinement lanes, and full-objective bounds to the
existing CPU/CUDA numerical tolerance.

This is a successful kernel-architecture result, but not yet an end-to-end GPU
speedup: CUDA remains `1.43x` slower than CPU on this consumer GPU. The largest
remaining backend gaps are Host search/row construction, setup, metadata, and
the residual FP64 refinement cost. The medians and raw hashes are appended to
`exact_gpu_stl_polish_results_2026-07-22.csv`.

### Prepared rows and specialized certificate batches

Revisions `61be598` through `7f94e64` replace repeated Host witness-row
construction in the hot search path with a compact prepared basis and normalized
integer selections. Mandatory rows, literal payloads, row ownership, and option
offsets are fixed once. A JIT assembler produces fixed-shape node pages from the
selection masks, while actual `NodeRows` are materialized lazily only for
certificate-core replay, leaf validation, or exact refinement. The legacy path
remains available as an ablation.

The mixed literal-certificate path is now separate from the generic primal probe
path. It consumes the FP32 multiplier/ray candidate and the FP64 verifier output
directly, transfers accepted certificates in page batches, and performs FP64
recovery only for lanes with neither a verified certificate nor a valid bound.
It no longer slices a `MapsResult` per certified lane, casts unused trajectories
to FP64, or evaluates unused primal objectives. All pruning evidence is still
produced by the original FP64 verifier.

On the same three-repetition `multi_task_merge`, `T=20`, 64-node configuration,
the specialized path reduced the CPU median from `7.382s` to `6.442s` and the
CUDA median from `8.556s` to `6.924s`. Host search fell by 30.4% on CPU and 37.4%
on CUDA. Status, upper and lower bounds, selected assignment, all 117 certificate
fingerprints, 64 processed nodes, 18 waves, 67 probe batches, and 751 probe lanes
were unchanged.

A separate clean five-repetition cohort at revision `7f94e64` measured `6.703s`
on CPU and `7.225s` on the RTX 4060 Laptop GPU. CUDA is therefore still 7.8%
slower end to end and no GPU speedup is claimed. The probe phase itself was
`2.06x` faster on CUDA (`2.306s` versus `4.751s`); CUDA setup, Host search, and
FP64 exact refinement still erase that advantage. CPU wall times ranged from
`6.574s` to `6.827s`, while CUDA ranged from `6.931s` to `7.656s`.

The current execution also exposes a conservative adaptive child-admission
controller. Numerical parking halves the admission budget; an underfilled wave
with deferred work increases it by one up to the configured hard cap. No branch
is discarded and the budget never reaches zero. This controller is implemented
and audited, but the current benchmark produced no parked nodes, so it does not
yet have a positive performance result.

Raw hashes, exact medians, and revision identifiers for the legacy/prepared and
generic/specialized cohorts are recorded in
`exact_gpu_stl_prepared_results_2026-07-22.csv`.

### Work-matched normalized-node replay

Revision `05e3773` adds a separate prepared-kernel replay worker. A CPU process
creates one hash-locked workload containing the logical masks, normalized option
indices, `need_full` flags, page boundaries, solver configuration, and prepared
problem fingerprint. CPU and CUDA then reconstruct and replay exactly those
pages without entering branch-and-bound. The timed region includes prepared row
assembly, probe execution, the single aggregated metadata transfer, and Host
orchestration; workload construction, JAX compilation, fingerprinting, and
certificate-summary materialization are outside it.

On `multi_task_merge`, `T=32`, a three-repetition warm cohort replayed 64 lanes
in four 16-lane pages, with 16 full-result lanes. Both backends produced the
same counter deltas and discrete-output hash: four probe batches, 64 prepared
and probe lanes, no padding, one metadata transfer, 64 valid lower bounds, and
no certified lanes. CUDA reduced median replay wall time from `0.504s` to
`0.319s` (`1.58x`) and median synchronized probe-device time from `0.469s` to
`0.153s` (`3.06x`). CUDA Host orchestration remained slower (`0.160s` versus
`0.034s`), which explains the smaller end-to-end replay gain.

This is a work-matched kernel result, not a full-solver speedup claim. It removes
finite-node-budget search divergence from the hardware comparison while leaving
the full branch-and-bound experiments responsible for time-to-incumbent, gap,
and proof progress. Exact hashes and medians are recorded in
`exact_gpu_stl_replay_results_2026-07-22.csv`.

### Complex-scene scale crossover

A clean pilot at revision `0a8b250` used the same prepared mixed-probe and FP64
polish configuration with page/wave/device size 16 and a 64-node limit. It shows
that accelerator benefit depends on temporal horizon and lane work rather than
on the nominal combinatorial leaf count alone.

| scene | horizon | repeats | CPU median (s) | CUDA median (s) | CPU/CUDA |
|---|---:|---:|---:|---:|---:|
| `moving_until` | 20 | 2 | 1.583 | 2.895 | 0.547 |
| `warehouse_dag` | 20 | 2 | 2.662 | 3.875 | 0.687 |
| `multi_task_merge` | 20 | 2 | 6.428 | 7.874 | 0.816 |
| `multi_task_merge` | 32 | 2 | 10.450 | 8.430 | 1.240* |
| `multi_task_merge` | 48 | 2 | 12.820 | 10.631 | 1.206 |
| `weaving_patrol` | 48 | 3 | 13.204 | 8.372 | 1.577 |

Values above one favor CUDA. The `weaving_patrol` pair preserved the selected
assignment, certificate fingerprints, node and lane counts, and a continuously
validated incumbent across backends. Its probe phase improved from `10.751s` on
CPU to `2.982s` on CUDA (`3.60x`), enough to amortize the slower CUDA setup and
FP64 refinement. Both runs stopped at the node limit with a 57.3% gap, so this
is a throughput result on a difficult open search, not evidence of fast
near-optimal solution.

The asterisk marks an invalid direct speedup comparison: at
`multi_task_merge, T=32`, CPU and CUDA reached different validated incumbents
and search structures before the common node limit, with gaps of 8.70% and
19.77%. The row is retained as numerical/search-order evidence rather than
discarded. The `T=20` and `T=48` pairs preserved assignments and search counters;
they exhibit a crossover from CUDA slowdown to a `1.21x` CUDA speedup.

All small-scene and scaling runs had zero numerical parking and zero adaptive
budget changes. The adaptive controller is therefore still unvalidated as a
performance mechanism. These are two- or three-repeat pilots at one seed; final
claims require five repeats and multiple seeds. Pair-level hashes and the
explicit search-structure flags are in
`exact_gpu_stl_complex_results_2026-07-22.csv`.

### Core end-to-end GPU speedup checkpoint

A clean current-revision cohort at `1bf6e75` reran the difficult cases with five
warm repetitions per backend. The comparison is search-matched rather than
merely configuration-matched: every CPU/CUDA repetition has the same status,
event assignment, task complexity, certificate fingerprints, all 73 integer or
boolean search counters, and the complete discrete structure of the anytime
trace. Floating-point bound values and timings are excluded from the search
signature. Both backends use mixed FP32 probe candidates followed by the same
FP64 bound and certificate verification; exact primal acceptance and pruning
remain FP64 validated.

| scene | horizon | logical groups / options | CPU wall median (s) | CUDA wall median (s) | wall speedup | probe speedup |
|---|---:|---:|---:|---:|---:|---:|
| `multi_task_merge` | 48 | 151 / 696 | 12.685 | 8.312 | **1.53x** | **3.96x** |
| `weaving_patrol` | 48 | 152 / 632 | 12.101 | 6.628 | **1.83x** | **4.23x** |
| `weaving_patrol` | 64 | 200 / 831 | 18.960 | 8.446 | **2.24x** | **5.92x** |

All 15 CPU/CUDA repetition pairs stopped at the same 64-node limit and retained
a continuously validated incumbent. For `T=64`, the paired wall-speedup range
was `2.13x--2.31x`. Its CPU and CUDA upper bounds differ by `1.88e-12` and the
lower bounds by `3.21e-6`; these small FP64 ordering differences changed no
discrete search decision. The larger horizon therefore demonstrates an actual
accelerator crossover: more stage-local exact-QP work is amortized by the same
bounded Host search, without increasing the node budget or admitting extra
branches.

This is the current core project claim: an exact categorical STL branch-and-bound
solver achieves reproducible end-to-end GPU acceleration on nontrivial temporal
logic scenes, reaching `2.24x` on an RTX 4060 Laptop GPU at `T=64`. It is not a
claim of solving the full tree to global optimality within 64 nodes, and it is
not a comparison against a commercial MIP solver. The exact medians, ranges,
search-signature hashes, configuration hashes, and raw JSON hashes are recorded
in `exact_gpu_stl_core_speedup_results_2026-07-23.csv`.

### Repeated MPC/SCP prepared session

Revision `e04906f` adds a thin `PreparedTheoryProblem` wrapper around the existing
SLS/MAPS factor primitives. Preparation retains the fixed task domain, witness
basis, normalized prepared rows, envelope metric, FP64 factor templates, and the
optional FP32 candidate templates. A solve may change `q`, `r`, `c`, and the
objective offset. It rebinds those affine terms to the existing factors, then
rebuilds root reachability, route seeds, frontier, deferred bundles, nogoods,
counters, certificates, and the anytime trace. Any change to `Q`, `R`, `M`, `A`,
`B`, shape, or dtype is rejected instead of reusing a stale factor.

The benchmark worker exposes this path with `--reuse-prepared-problem` and records
the one-time preparation separately from each solver call. A clean three-repeat
`weaving_patrol, T=64` cohort produced:

| backend | prepare once (s) | steady wall median (s) | solver setup (s) | probe (s) |
|---|---:|---:|---:|---:|
| CPU | 6.625 | 17.898 | 0.219 | 16.171 |
| CUDA | 12.554 | 5.023 | 0.377 | 2.796 |

All three CPU/CUDA pairs had the same status, event assignment, 73 integer or
boolean counters, certificate fingerprints, and discrete anytime-trace
structure. CUDA is **3.56x faster end to end** for a prepared solver call and
`5.78x` faster in the probe phase. The prior fresh-call medians were `18.960s`
on CPU and `8.446s` on CUDA; the comparison indicates a `1.68x` reduction in
CUDA steady-call time, while the CPU change is small. Because those fresh
records are from the immediately preceding clean revision, this reduction is a
supporting engineering comparison rather than a same-revision ablation.

The `12.554s` CUDA preparation is explicit one-time work and is not included in
the `5.023s` steady-call value. This feature therefore strengthens repeated
MPC/SCP use; it is not a single-shot speedup claim. Exact timings, search
signature, configuration hash, and raw JSON hashes are in
`exact_gpu_stl_prepared_session_results_2026-07-23.csv`.

### Proof trace and adaptive exact partitions

Revision `823c4d5` adds an opt-in proof trace distinct from the existing anytime
trace. The anytime trace answers when the incumbent and global bound changed.
The proof trace answers why: for every expanded branch it records the inherited,
QP, and disjunctive lower bounds, QP status, unresolved group counts, selected
group and partition strategy, verified child-bound distribution, and pruning
count. Each wave also records the global-bound source, deferred backlog,
per-wave strong-probe/prune counts, and the active partition strategy. The
benchmark worker exposes this data through `--record-proof-trace`; the default
solver does not construct trace-only arrays or statistics.

The first `weaving_patrol, T=64` trace separated iteration backpressure from a
weak search partition:

- all 64 node probes and all 540 strong-option probes reached `MAX_ITER`, but
  every lane retained an FP64-verified lower bound;
- no node was numerically parked and no FP64 recovery was required;
- increasing the global probe limit from 80 to 320 more than doubled probe time
  while changing the gap from 56.85% to only 56.45%;
- all 17 wave lower bounds came from `BranchBundle` entries; categorical branch
  sizes were 8, 9, or 18, and the deferred backlog reached 477.

The resulting algorithm is an exact adaptive partition, not an iteration-limit
or scene-specific patch. It begins with the existing complete categorical
partition. After at least two waves it compacts only when all three measured
conditions hold:

1. deferred children exceed the smaller of the remaining node budget and two
   full frontier waves;
2. the cumulative verified strong-prune rate is at most 1%;
3. the current wave's categorical option probes fit within one configured GPU
   batch per active node.

At a switch, every not-yet-admitted categorical bundle is replaced by two
disjoint option-mask unions. Their union is exactly the original remaining
partition, and each composite child inherits the minimum verified lower bound
of its member alternatives. No literal, branch, or feasible integer assignment
is removed. Future branches use balanced binary partitions. The explicit
`categorical`, `balanced`, `guided`, and `hybrid` strategies remain available
for ablation; `adaptive` is the default.

Clean revision `823c4d5` produced the following CUDA prepared-session results
with the same 64-node budget, 16-lane device batch, and 80 probe iterations:

| scene | horizon | strategy | repeats | upper bound | lower bound | gap | wall median (s) | switches |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `weaving_patrol` | 64 | categorical | 3 | 26.3936 | 11.3900 | 56.85% | 4.873 | 0 |
| `weaving_patrol` | 64 | adaptive | 3 | 26.3936 | 16.9445 | **35.80%** | **4.440** | 1 |
| `multi_task_merge` | 48 | categorical | 1 | 14.1497 | 11.3286 | 19.94% | 5.246 | 0 |
| `multi_task_merge` | 48 | adaptive | 1 | 14.1497 | 11.3286 | **19.94%** | 5.490 | 0 |
| `moving_until` | 48 | categorical | 1 | 14.1554 | 10.6265 | 24.93% | 6.040 | 0 |
| `moving_until` | 48 | adaptive | 1 | 14.1554 | 10.6265 | **24.93%** | 6.406 | 0 |

On the target case the gap decreases by 21.04 percentage points, or 37.0%
relative, while the wall median decreases by 8.9%. The adaptive switch is
deterministic in all three repeats, compacts five open bundles, and reduces the
maximum deferred representation from 477 entries to 69. The two regression
scenes retain bit-identical upper bounds, lower bounds, gaps, node counts, and
search counters because their productive strong pruning prevents a switch.
Their one-repeat wall values are recorded only for completeness, not as speed
claims. The full configuration hashes and raw JSON hashes are in
`exact_gpu_stl_adaptive_partition_results_2026-07-23.csv`.

The target still stops at `NODE_LIMIT`; a 35.80% gap is materially better proof
progress, not a claim of global closure.

## Core Project Gaps

The implementation is now a credible exact GPU-solver prototype with a positive
end-to-end result. Remaining core engineering work is:

1. Add a rolling row-bound update only if moving-prediction MPC requires it.
   The prepared session currently supports changed affine QP terms but treats
   the STL task, including predicted obstacle centers and temporal windows, as
   fixed. A changed task intentionally triggers full preparation rather than
   risking stale logic rows.
2. Continue improving proof progress beyond adaptive partition compaction. The
   difficult `T=64` run now reduces its 64-node gap from 56.85% to 35.80%, but
   still does not approach global closure. Stronger exact domain propagation,
   conflict reuse inside one solve, and joint lookahead are still needed before
   these stress scenes can routinely close to a small optimality gap.
3. Exercise numerical backpressure on genuinely difficult cohorts. The current
   speedup runs have no parked nodes or FP64 recovery, so adaptive admission is
   exact but not yet performance-validated. Wider or tighter scenes should show
   whether lane compaction and conservative admission prevent unconverged nodes
   from flooding the frontier.
4. Keep reducing Host orchestration only when it affects wall time. Fixed-shape
   polish batching, prepared rows, specialized certificate batches, and
   macro-wave probe dispatch are successful defaults. Full-result and recovery
   lanes can still be compacted across pages, but prior selected-lane
   materialization batching was neutral and should not be retained without a
   measurable paired improvement.
5. Extend the exact fragment only where it strengthens useful STL control
   problems. General nested until/negation, trigger-response templates, and
   general polytope obstacle unions remain unsupported; each addition must keep
   a complete categorical partition and independently verifiable FP64 bounds.
6. The solver is exact for the sampled-time fragment. Continuous obstacle
   validation is currently an incumbent safety gate, not a complete
   continuous-time feasible-set formulation. An exact segment-corridor model is
   a separate core extension if continuous-time completeness becomes a goal.
