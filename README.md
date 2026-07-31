# Exact GPU STL Planning Solver

Research implementation of an exact sampled-time STL planner with a structured
GPU QP backend. The current release is
`exact-stl-research-release-2026-07-31` on `feature/stl-theory-probes`.

The solver searches finite STL event choices with branch-and-bound (BnB), uses
verified lower bounds for pruning, and accepts an incumbent only after the
original trajectory, STL formula, and continuous obstacle checks pass. The
continuous certificates are conservative FP64 numerical checks; they are not
rational or directed-rounding proofs.

## Current method

The implemented exact path combines:

- finite event options for target alternatives, witness times, and dwell;
- reachability, precedence, arc-consistency, and no-good propagation;
- complete categorical branching with bounded-fair child admission;
- verified unary/additive and compressed segment lower bounds;
- boundary-condensed family sharing (BCFS) for batched GPU option bounds;
- lazy proof-critical MAPS refinement;
- exact lazy obstacle completion; and
- original full-horizon QPs and independent validation at complete leaves.

BCFS constructs one event-row Gram for a fixed trajectory QP, solves padded
boundary-space batches, scatters each candidate multiplier back to the original
time-chain rows, and accepts its contribution only after FP64 verification.
It does not replace leaf optimization or trajectory validation.

The tested anytime configuration is:

```python
TheorySolverConfig(
    boundary_condensed_bounds=True,
    boundary_condensed_iterations=64,
    conditional_bound_refresh=False,
    fair_child_admission_slots=1,
)
```

These experimental features remain opt-in. Library defaults do not silently
select a scene-specific policy.

## Supported problem fragment

The exact finite model supports bounded event witnesses, finite convex target
alternatives, dwell, precedence DAGs, global convex predicates, atomic strong
until, and sampled avoidance of static or predicted moving axis-aligned boxes.
The trajectory model uses affine dynamics, box control/velocity limits, a
convex quadratic objective, and an FP64 `BaseQP`.

General STL negation, arbitrary nested until, nonlinear dynamics, and general
polytope obstacles are outside the current exactness claim.

## Quick start

Run commands from the repository root in the `bnb` conda environment.

```bash
conda run -n bnb python experiments/exact_stl_theory.py \
  --scene warehouse_dag --T 20 --page-size 16 --max-nodes 64 \
  --probe-iterations 80 --lookahead-groups 1 \
  --relaxation-completions 64 --completion-polishes 8
```

Run the focused exact-STL tests:

```bash
conda run -n bnb python -m pytest \
  tests/test_stl_theory_solver.py \
  tests/test_stl_boundary_condensed_bound.py \
  tests/test_exact_stl_benchmark_worker.py \
  tests/test_run_exact_stl_bcfs_scaling.py -q
```

The full suite is intentionally run in two processes to avoid long-process
JAX/XLA resource accumulation:

```bash
conda run -n bnb python -m pytest tests/test_stl_theory_solver.py -q
conda run -n bnb python -m pytest tests \
  --ignore=tests/test_stl_theory_solver.py -q
```

## Reproducing the BCFS result

The primary paired prepared-solve protocol is:

```bash
conda run -n bnb python experiments/run_exact_stl_bcfs_scaling.py \
  --output-dir /tmp/m12-bcfs-fair-holdout-seed3 \
  --backend cuda \
  --suite-id m12-bcfs-fair-holdout-seed3-reproduction \
  --repetitions 3 \
  --fair-child-admission-slots 1 \
  --cell weaving_patrol:64:3 \
  --cell moving_until:48:3 \
  --cell multi_task_merge:48:3 \
  --cell warehouse_dag:48:3
```

The runner checks clean-source provenance, backend and FP64 activation,
configuration parity, validated incumbents, lower/upper-bound order, and every
reported BCFS lane. Compilation and prepared construction are recorded but are
not part of the current algorithmic solve-time metric.

At the release revision, the fair configuration achieved a 1.205x geometric-
mean prepared speedup over eight development cells and 1.355x over the frozen
four-scene seed-3 holdout. All 13,166 reported BCFS lanes across those two
cohorts passed original-chain FP64 verification. See `RESULTS.md` for per-cell
values and the retained negative Weaving T80 result.

## What to read

Read these files in order:

1. `ALGORITHM.md` — canonical end-to-end mathematical and implementation
   record, including BCFS, segment bounds, exact BnB, and validation.
2. `RESULTS.md` — the retained development matrix, frozen holdout, negative
   cells, and final regression result.
3. `primal_dual_ilqr/stl_theory_solver.py` — executable solver definition.

The annotated tag `exact-stl-research-release-2026-07-31` preserves the full
development archive: papers, derivation notes, milestones, frozen protocols,
raw JSON/CSV cohorts, and historical plots. They are intentionally absent from
this lean source snapshot.

## Repository layout

- `primal_dual_ilqr/`: structured QP kernels, event-graph model, verified STL
  bounds, and the exact theory solver.
- `experiments/`: runnable diagnostics, isolated benchmark workers, cohort
  coordinators, analyzers, and plotting tools.
- `tests/`: focused mathematical, numerical, and workflow checks.
- `bnb/` and the top-level reach-avoid scripts: the earlier BnB-QP workflow,
  retained as a working baseline.

Primary implementation files:

- `primal_dual_ilqr/stl_theory_solver.py`
- `primal_dual_ilqr/stl_boundary_condensed_bound.py`
- `primal_dual_ilqr/stl_segment_bound.py`
- `primal_dual_ilqr/stl_event_graph.py`
- `experiments/exact_stl_benchmark_worker.py`
- `experiments/run_exact_stl_bcfs_scaling.py`

## Status and limitations

The release contains a complete research implementation and reproducible
internal scaling evidence. It does not yet claim a commercial MIQP comparison,
multi-GPU scaling, or publication-scale H100/H200 results. Dense Gram and
segment prepared construction are recorded future engineering targets. BnB is
still exponential in the worst case, and a node-limited result is not a global
optimality claim.

For the complete research archive, use the annotated tag
`exact-stl-research-release-2026-07-31`. The current branch tip is the compact
source distribution.
