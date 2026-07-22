# Fast STL MPC Research Solver

## MAPS-RSS MVP Branch

The `feature/maps-rss-mvp` branch contains the numerical falsification MVP from
`new_idea/`. It keeps the existing BNB implementation intact while adding a
separate shared-metric semi-proximal ADMM path:

- `primal_dual_ilqr/admm_tvlqr.py` exposes explicit metric factor construction.
- `primal_dual_ilqr/maps_rss.py` implements family envelopes, PSD verification,
  family-common Ruiz scaling, fixed-quantum solves, a finite rho ladder, simple
  `vmap` batching, exact polishing, and original-unit validation helpers.
- `experiments/maps_rss_mvp.py` generates bounded eventually, dwell, ordered
  visit, box-face, and circle-linearization schedules for a 2D double integrator.
- `tests/test_maps_rss.py` checks the primal-step formula against a dense KKT
  solve and covers fixed points, PSD domination, scaling, lane isolation,
  circle geometry, and the polish/validation gate.

Run the focused numerical tests:

```bash
conda run -n bnb python -m pytest tests/test_maps_rss.py -q
```

Run a small end-to-end ablation:

```bash
conda run -n bnb python experiments/maps_rss_mvp.py \
  --quick \
  --scene all \
  --output-csv /tmp/maps_rss_mvp.csv \
  --output-npz /tmp/maps_rss_mvp.npz \
  --plot-dir example_outputs/maps_rss_mvp
```

Run the fixed formal MVP configuration:

```bash
conda run -n bnb python experiments/maps_rss_mvp.py \
  --scene all \
  --T 32 \
  --batch-size 32 \
  --output-csv /tmp/maps_rss_mvp.csv \
  --output-npz /tmp/maps_rss_mvp.npz
```

The experiment reports compile, scaling/envelope, factor, steady iteration,
validation, and total time separately. JIT is excluded from `total_ms`; the
single-run `valid_rate` is one only when the batch produces at least one
original-problem validated trajectory. A `SCREENED` or `MAX_ITER` lane never
becomes an incumbent.

When `--plot-dir` is set, the experiment writes one trajectory comparison PNG
per scene. By default each figure shows the validated `exact` and
`family+polish` incumbents, with labeled obstacles, nominal safety boundaries,
target regions and centers, the agent start, planned end, and path. Panel titles
report planning and first-valid time, original objective, minimum geometric
clearance, iteration count, status, and schedule ID. Select other panels with,
for example, `--plot-methods exact global family family+polish`. The displayed
QP objective omits the trajectory-independent reference constant, so a valid
objective value may be negative.

The current GPU results and gate decision are recorded in
[`new_idea/maps_rss_mvp_gpu_report.md`](new_idea/maps_rss_mvp_gpu_report.md).
The FP64 numerical MVP crosses over at realistic batch sizes, but blocked panel
PAS, device compaction, and the full anytime STL producer remain gated because
three difficult scenes do not yet all improve time-to-first-valid by 2x.

## Complex Bounded STL Experiments

The branch now also contains a bounded event-graph STL path:

- `primal_dual_ilqr/stl_event_graph.py` represents sampled-time positive-normal-
  form tasks with global safety, bounded eventually events, dwell, target
  alternatives, precedence DAGs, atomic strong-until, and static or predicted
  moving boxes.
- Obstacle corridors use one separating face per integration segment. Both
  segment endpoints share that face, transition knots satisfy the old and new
  faces, and a double-integrator `a_max * dt^2 / 8` tightening covers quadratic
  inter-sample motion.
- `experiments/maps_rss_complex.py` provides `warehouse_dag`, `moving_until`,
  `multi_task_merge`, and the five-event `weaving_patrol` stress scene.
- `primal_dual_ilqr/osqp_reference.py` solves the same active-row QP pool with
  high-accuracy CPU OSQP and records solver-reported solved,
  primal-infeasible, and unresolved nodes as a pool-quality reference.

Only a candidate explicitly marked `VALIDATED_FEASIBLE` can be reported or
plotted. It must pass the original-unit QP primal-feasibility check, sampled-knot
STL evaluator, and the continuous double-integrator versus moving-AABB
validator. This is a numerical feasibility certificate under the stated model,
not a KKT, global-optimality, or general continuous-time STL certificate.

Run the complete randomized, process-isolated quality suite:

```bash
conda run -n bnb python experiments/run_maps_rss_suite.py \
  --output-dir example_outputs/maps_rss_complex/reproduced_quality \
  --mode quality --T 48 --batch-size 64 \
  --screen-iterations 16 --top-k 4 --max-families 1 --min-valid 4 \
  --polish-iterations 800 --seeds 7 8 9 --order-seed 20260721
```

Run the post-warmup timing suite with the same solver configuration:

```bash
conda run -n bnb python experiments/run_maps_rss_suite.py \
  --output-dir example_outputs/maps_rss_complex/reproduced_warm \
  --mode warm --T 48 --batch-size 64 \
  --screen-iterations 16 --top-k 4 --max-families 1 --min-valid 4 \
  --polish-iterations 800 --warmups 1 --repeats 5 \
  --seeds 7 8 9 --order-seed 20260722
```

Run the equal-stop first-certificate protocol separately from the full-pool
throughput benchmark:

```bash
conda run -n bnb python experiments/run_maps_rss_suite.py \
  --output-dir example_outputs/maps_rss_complex/reproduced_online \
  --mode online --T 48 --batch-size 64 --page-size 8 \
  --screen-iterations 16 --top-k 8 --polish-iterations 800 \
  --warmups 1 --repeats 5 --seeds 7 8 9 --order-seed 20260723
```

The online protocol sends candidates through fixed-shape GPU pages in the
producer's scene-index order. Padding lanes never enter ranking, validation, or
returned sparse results. For the strict protocol, `top-k` equals `page-size`, so
an unsuccessful run exact-checks every candidate rather than declaring a
screen-only pool exhausted. Family candidates are score-ranked within each page,
while serial follows scene-index order; the comparison shares the pool and stop
event, not an identical exact-solve prefix. Both stop only after the first
original-unit validator certificate, or after their candidate order is
exhausted. Its statistics are paired at the distinct seeded-task cohort level;
within-process repeats are not treated as independent samples. This timing
starts from an already constructed candidate pool, so it is not yet full
STL-spec-to-control streaming.

The runner refuses a dirty source tree, writes raw per-process logs/manifests,
and invokes strict analyzers that require complete method matrices and matching
pool/configuration provenance. The current RTX 4060 results, timing definitions,
supported fragment, plots, environment lock, and gate decision are in
[`new_idea/maps_rss_complex_gpu_report.md`](new_idea/maps_rss_complex_gpu_report.md).
Family+polish found certified trajectories in all runs; its worst absolute
relative tracking-cost numerical difference from the same-pool OSQP reference
was `1.75e-5`. This is a solver-consistency check, not an optimality bound. Its
configured warm workflow finished `9.97x` to `12.95x` faster than the serial
workflow, but first certification remained `3.07x` to `3.55x` slower. The
archived v4 prototype therefore remains `GATED HOLD` for an online-control
claim. Fixed-page equal-stop execution is now implemented, but needs clean GPU
evidence before that gate can be reevaluated; incremental schedule production
and compilation remain the next architecture milestone.

## Exact STL Theory Solver

The `feature/stl-theory-probes` branch adds a separate exact discrete search
layer in `primal_dual_ilqr/stl_theory_solver.py`. Its current problem class is
sampled-time event-graph STL with bounded witness windows, alternatives, dwell,
precedence DAGs, atomic strong-until, global convex predicates, and moving AABB
outside-set disjunctions. It does not use the heuristic route pool as the search
space.

The solver combines exact domain propagation, outward-rounded affine interval
reachability, symmetry-reduced obstacle cells, categorical branching, GPU MAPS
probe pages, conservative dual lower bounds, numerically verified
bounded-domain Farkas cuts, and global no-good learning. Verified rays remove
singleton literals with exactly zero multipliers from learned clauses; fixed-row
ownership is checked against the compiled QP and any mismatch falls back to the
original conjunction. Certificate materialization replays also use the replay's
own status, bound, and certificate metadata. A route producer is used only to
seed a feasible incumbent; it cannot delete a branch or prove infeasibility.
Pure search-node screening pages return metadata only, while full trajectory
state is retained for leaf/primal validation and rare certificate replay. A
separate bounded route pool uses route-specific family envelopes to batch
screen feasible upper-bound guides; only the top candidates are polished, mapped
back to an exact STL leaf, and accepted after original-unit and continuous
validation. The current exact-theory API intentionally requires an FP64
`BaseQP`.

Categorical literal probes also return conservative child bounds. Their minimum
is a valid bound for the parent disjunction, and the corresponding child bounds
are reused for branch selection and pruning. This is strong branching inside an
exact search, not a replacement of the MIP by a relaxation-only controller.

After a temporal event schedule is fixed, the solver applies exact lazy
obstacle completion. It refines the event-only relaxation when necessary,
checks which obstacle cells the trajectory actually satisfies, completes those
cells under support/no-good constraints, and validates the full trajectory. A
non-leaf obstacle subtree is closed only when that feasible upper bound matches
the node's conservative lower bound. A violated obstacle only selects the next
categorical branch; it never deletes a literal by itself.

Run a complex scene and write a JSON result plus a labeled trajectory plot:

```bash
conda run -n bnb python experiments/exact_stl_theory.py \
  --scene warehouse_dag --T 20 --page-size 16 --max-nodes 64 \
  --probe-iterations 80 --lookahead-groups 1 \
  --relaxation-completions 64 --completion-polishes 8
```

The figure includes the path, planning knots, obstacles and safety boundaries,
selected STL target regions and target points, the agent start/final state, the
planning goal, cold solver-call time, objective/lower bound, gap, robustness,
clearance, node count, and cut statistics. The JSON distinguishes the raw
trajectory objective from its conservative upper bound and records solver,
environment, and Git provenance. Configuration-qualified artifacts are written
under `example_outputs/exact_stl_theory/` and are ignored by Git by default.
`TheorySolverConfig.objective_offset` must contain any omitted additive cost
constant; stopping tests and `relative_gap` then use the full objective rather
than the offset-dependent raw QP value. The displayed time is explicitly a cold
solver-call measurement that includes first JAX compilation but excludes process
startup, imports, scene construction, and plotting; warm steady-state timing
remains a separate experiment.

`OPTIMAL_TOLERANCE` is the only normal solved status at present: certificates
and bounds are conservative FP64 numerical checks, not rational or
directed-rounding proofs. `NODE_LIMIT` and `NUMERICAL_UNKNOWN` preserve the
incumbent and a valid lower bound without claiming optimality. See
[`new_idea/exact_gpu_stl_mip_solver.md`](new_idea/exact_gpu_stl_mip_solver.md)
for the supported semantics, current evidence, and remaining publication gaps.

For repeatable cold/warm cohorts, use the stdlib-only coordinator. Each cold
trial starts a fresh worker with an isolated compilation cache; each warm cohort
performs one untimed warmup in a single process. The worker fails if the
requested CUDA backend or FP64 is not actually active.

```bash
conda run -n bnb python experiments/run_exact_stl_suite.py \
  --output-dir /tmp/exact-stl-gpu-suite \
  --backends cuda \
  --scenes warehouse_dag moving_until multi_task_merge \
  --seeds 0 1 2 --cold-repetitions 3 --warm-repetitions 10 \
  --T 20 --page-size 16 --max-nodes 64 --probe-iterations 80
```

The suite refuses a dirty tracked source tree by default and writes an atomic
manifest plus schema-versioned JSONL records containing device, environment,
Git/source fingerprints, full-objective bounds, validation, and solver stats.

For the publication experiment grid, use the stdlib-only study coordinator.
The grid is a Cartesian product, so inspect it with `--dry-run` before launching
large CPU/CUDA cohorts:

```bash
conda run -n bnb python experiments/run_exact_stl_study.py \
  --output-dir /tmp/exact-stl-study-plan \
  --scenes warehouse_dag moving_until multi_task_merge weaving_patrol \
  --T 20 24 32 --seeds 0 1 2 --page-sizes 16 32 \
  --node-limits 64 --probe-iterations 80 \
  --variants lazy eager no-strong-branch no-violation no-route-screen \
  --backends cpu cuda --cold-repetitions 0 --warm-repetitions 3 \
  --dry-run
```

Each cell is a provenance-checked invocation of `run_exact_stl_suite.py`.
`lazy` is the complete method; the other variants disable lazy obstacle
closure, literal lookahead/strong branching, violation-directed branching, or
the batched route-candidate screen.
The worker records exact event/obstacle domain sizes and a synchronized timing
breakdown for setup, host search/row compilation, batched probe device work,
probe metadata transfer, exact refinement, and validation. The phase sum equals
the solver-internal wall time; cold and warm records remain separate.

Validate and aggregate a completed study, then produce the six-panel diagnostic
figure:

```bash
conda run -n bnb python experiments/analyze_exact_stl_study.py \
  --study-dir /tmp/exact-stl-study \
  --output-dir /tmp/exact-stl-study-analysis
conda run -n bnb python experiments/plot_exact_stl_study.py \
  --input-dir /tmp/exact-stl-study-analysis \
  --output /tmp/exact-stl-study-analysis/diagnostics.png
```

The analysis emits per-run, scaling, stability, paired-ablation, and paired
CPU/CUDA CSVs. It rejects incomplete pairings, mixed source states, incompatible
objective semantics, and dirty evidence. It never pools cold and warm timing.
The stability table separates seeded instance variation from repeated-solve
drift: it records repeats per seed, within-seed status/validation consistency,
maximum repeated upper/lower-bound spans, worst validated STL robustness and
continuous clearance, and within-seed wall-time variation. A drift statistic is
left empty when a seed has fewer than two repetitions.

Small-instance exactness is checked by a complete event/obstacle enumeration
using independent sparse OSQP solves. Unknown OSQP leaves make the reference
inconclusive instead of being counted as infeasible:

```bash
conda run -n bnb python experiments/exact_stl_exhaustive_reference.py \
  --scenario compact_precedence \
  --output /tmp/exact-stl-exhaustive-reference.json
```

After producing isolated, current-revision `family+polish` CSVs, compare their
validated candidate-pool incumbents with solved exact lazy cohorts:

```bash
conda run -n bnb python experiments/compare_exact_stl_heuristic.py \
  --exact-study-dir /tmp/exact-stl-study \
  --exact-analysis-dir /tmp/exact-stl-study-analysis \
  --heuristic-dir /tmp/maps-rss-heuristic/isolated \
  --output-csv /tmp/exact-stl-study-analysis/exact_vs_heuristic.csv
```

This comparison reports the two timing scopes side by side and deliberately
does not call their ratio a speedup. The heuristic searches a finite schedule
pool; it is not a global exact baseline.

## Legacy BNB Path

This repository contains a JAX-based branch-and-bound QP solver for STL-style
reach-avoid trajectory optimization. The branch-and-bound layer fixes binary
logic variables, and each continuous node relaxation is solved by the structured
ADMM / TVLQR backend in `primal_dual_ilqr/`.

## Repository Layout

- `bnb/`: branch-and-bound search, node batching, queue management, ADMM adapter,
  incumbent filtering, and debug logging.
- `primal_dual_ilqr/`: low-level structured trajectory QP solvers. The active
  backend is `admm_tvlqr.py`; `fast_sls.py` contains the migrated SLS backend.
- `reach_avoid_bnb.py`: single-target reach-avoid model, SCP loop, MPC loop,
  plotting helpers, and conversion into BNB problem data.
- `ordered_reach_avoid_bnb.py`: ordered multi-target reach-avoid variant.
- `plot_bnb_reach_avoid.py`: main CLI for the reach-avoid MPC/SCP examples.
- `plot_ordered_reach_avoid.py`: CLI for the ordered reach-avoid example.
- `tests/`: regression tests for ADMM wrapping, BNB search behavior, warm starts,
  infeasibility handling, SCP/MPC logic, plotting labels, and repository hygiene.
- `example_outputs/reach_avoid_examples/`: curated example plots and JSONL traces.

## Environment

Run Python through the `bnb` conda environment:

```bash
conda run -n bnb python -V
conda run -n bnb python -m pytest tests -q
```

Use commands from the repository root:

```bash
cd /home/tailinfan/primal_dual_ilqr_stl_solver
```

## Main Example

The primary reach-avoid MPC example is:

```bash
conda run -n bnb python plot_bnb_reach_avoid.py \
  --output example_outputs/reach_avoid_examples/reach_avoid_mpc4.png \
  --Np 2 --Ns 2 \
  --T 20 \
  --dt 1.0 \
  --admm-solver-mode adaptive \
  --rho-update-frequency 10 \
  --scp-max-iterations 4 \
  --mpc-steps 4
```

See `USAGE.md` for the full file guide, test commands, and the exact parameters
used for the three checked example plots and JSONL traces.
