# M12 BCFS scaling and bounded-fair admission results

Date: 2026-07-31

Backend: RTX 4060 CUDA, FP64 certificate verification

Primary metric: synchronized prepared solver time; compilation and prepared
construction excluded

## 1. Compared configurations

The frozen broad scaling matrix compared:

- **reference**: BCFS off, conditional refresh on;
- **BCFS**: 64 BCFS iterations, conditional refresh off.

Both used 64 nodes, page/frontier/device batch size 16, child-admission budget
4, 80 MAPS iterations, deterministic bound ordering, root unary/additive
bounds, three timed repetitions after an untimed warmup, the same full-QP
leaf solver, and the unchanged trajectory validator.  Segment bounds were
disabled.

The follow-up bounded-fair candidate added exactly one oldest-bundle admission
slot per wave:

- **BCFS-fair1**: BCFS on, conditional refresh off, one fair slot out of the
  existing four child-admission slots.

The fair value was fixed globally.  No scene or seed used a different value.

## 2. Frozen eight-cell BCFS scaling

| Cell | Reference / BCFS median (s) | Speedup | Reference / BCFS gap | MAPS lanes |
|---|---:|---:|---:|---:|
| Moving T48 seed2 | 7.291 / 7.095 | 1.028x | 1.392 / 13.931% | 808 / 193 |
| Merge T48 seed2 | 14.183 / 10.015 | 1.416x | 7.549 / 0.0002% | 842 / 89 |
| Warehouse T48 seed0 | 14.851 / 12.939 | 1.148x | 18.701 / 18.701% | 1495 / 187 |
| Weaving T64 seed2 | 9.613 / 6.439 | 1.493x | 35.049 / 35.049% | 773 / 128 |
| Moving T56 seed0 | 9.778 / 6.722 | 1.455x | 24.729 / 0.0005% | 788 / 137 |
| Merge T56 seed0 | 18.430 / 13.497 | 1.365x | 9.398 / 0.0003% | 1080 / 92 |
| Warehouse T56 seed0 | 19.734 / 19.068 | 1.035x | 24.431 / 24.431% | 1836 / 187 |
| Weaving T80 seed0 | 12.936 / 10.214 | 1.266x | 38.259 / 38.288% | 712 / 138 |

Aggregate:

- 8/8 prepared speed wins;
- geometric-mean speedup: **1.263x**;
- MAPS lanes: 8334 to 1151, **13.81% retained**;
- 9515/9515 BCFS lanes passed the original FP64 time-chain verifier;
- zero invalid BCFS lanes;
- 6/8 final gaps were no worse.

The two quality exceptions are important:

1. Moving seed2 had a stronger LB, but BCFS-guided search missed the
   reference's good incumbent within 64 nodes; its UB changed from 10.9362 to
   12.6674.
2. Weaving T80 lost a small conditional-refresh contribution: LB
   18.187155 to 18.178805, worsening gap by 0.0283 percentage points.

These are finite-node search effects, not weak-duality failures.  A stronger
node bound does not imply monotone run-level UB or gap when it changes the
explored frontier.

## 3. Conditional-refresh causal ablation

Notation: `B` is the original MAPS backend, `L` is lazy BCFS, `+C/-C`
enables/disables conditional refresh.

### Moving T48 seed2

| Variant | Median (s) | LB | UB | Gap | MAPS | Conditional lifts |
|---|---:|---:|---:|---:|---:|---:|
| B+C | 7.291 | 10.784046 | 10.936243 | 1.392% | 808 | 6 |
| B-C | 6.396 | 10.754603 | 10.922998 | 1.542% | 672 | 0 |
| L-C | 7.095 | 10.902721 | 12.667394 | 13.931% | 193 | 0 |
| L+C | 7.281 | 10.902721 | 12.667394 | 13.931% | 265 | 0 |
| L-C + fair1 | 7.028 | 10.902721 | 10.916322 | 0.125% | 197 | 0 |

Baseline without conditional still found a good incumbent.  BCFS with
conditional did not, and its 72 additional conditional lanes produced zero
lifts.  Therefore the severe regression came from deferred-child ordering,
not from disabling conditional refresh.

### Weaving T80 seed0

| Variant | Median (s) | LB | UB | Gap | MAPS | Conditional lifts |
|---|---:|---:|---:|---:|---:|---:|
| B+C | 12.936 | 18.187155 | 29.457347 | 38.259% | 712 | 4 |
| B-C | 10.175 | 18.178805 | 29.457347 | 38.288% | 506 | 0 |
| L-C | 10.214 | 18.178805 | 29.457347 | 38.288% | 138 | 0 |
| L+C | 13.236 | 18.187155 | 29.457347 | 38.259% | 315 | 4 |
| L-C + fair1 | 11.154 | 18.174804 | 29.457347 | 38.301% | 137 | 0 |

Here conditional refresh really supplies the small missing LB lift, but
combining it with BCFS is slower than the reference.  Conditional refresh is
therefore neither a general repair nor free proof strength.

## 4. Bounded-fair eight-cell development matrix

One oldest open branch bundle per wave was admitted before ordinary best-bound
admissions.  All pruning and bound calculations were unchanged.

| Cell | Reference / fair1 median (s) | Speedup | Reference / fair1 gap | MAPS lanes |
|---|---:|---:|---:|---:|
| Moving T48 seed2 | 7.291 / 7.028 | 1.037x | 1.392 / 0.125% | 808 / 197 |
| Merge T48 seed2 | 14.183 / 10.989 | 1.291x | 7.549 / 0.0002% | 842 / 88 |
| Warehouse T48 seed0 | 14.851 / 13.597 | 1.092x | 18.701 / 9.956% | 1495 / 189 |
| Weaving T64 seed2 | 9.613 / 6.811 | 1.411x | 35.049 / 35.049% | 773 / 128 |
| Moving T56 seed0 | 9.778 / 7.455 | 1.312x | 24.729 / 0.0005% | 788 / 153 |
| Merge T56 seed0 | 18.430 / 13.284 | 1.387x | 9.398 / 0.0003% | 1080 / 91 |
| Warehouse T56 seed0 | 19.734 / 19.275 | 1.024x | 24.431 / 14.349% | 1836 / 188 |
| Weaving T80 seed0 | 12.936 / 11.154 | 1.160x | 38.259 / 38.301% | 712 / 137 |

Aggregate:

- 8/8 speed wins;
- geometric-mean speedup: **1.205x**;
- MAPS work retained: **14.05%**;
- 9259/9259 BCFS lanes verified; zero invalid;
- 7/8 gaps no worse;
- 101 fair admissions over 101 waves.

Compared with the fastest no-fair BCFS variant, fair1 costs 4.8% geometric
mean time.  It repairs the severe Moving seed2 failure and improves both
Warehouse incumbents, while the retained negative is the small Weaving T80
gap change: +0.0419 percentage points relative to the reference.

## 5. Frozen unseen-seed3 holdout

The fair rule and slot count were committed before any seed3 run.

| Cell | Reference / fair1 median (s) | Speedup | Reference / fair1 gap | MAPS lanes |
|---|---:|---:|---:|---:|
| Moving T48 seed3 | 7.141 / 4.840 | 1.475x | 1.392 / 0.0003% | 808 / 111 |
| Merge T48 seed3 | 14.640 / 10.429 | 1.404x | 7.512 / 0.0002% | 842 / 88 |
| Warehouse T48 seed3 | 14.530 / 13.330 | 1.090x | 18.740 / 9.956% | 1495 / 189 |
| Weaving T64 seed3 | 9.677 / 6.489 | 1.491x | 34.949 / 34.949% | 773 / 128 |

Holdout aggregate:

- 4/4 speed wins;
- geometric-mean speedup: **1.355x**;
- MAPS lanes 3918 to 516, **13.17% retained**;
- 4/4 gaps no worse;
- 3907/3907 BCFS lanes verified; zero invalid;
- Moving and Merge reached tolerance in 21 and 17 nodes.

Warehouse uses the seed only for a small pickup-position offset, so its seed3
cell is a weak random perturbation rather than a fully different formula.
Moving, Merge, and Weaving provide the more meaningful unseen-seed evidence.

## 6. Interpretation

BCFS is now supported as a research-grade proof backend over four logical
structures and larger horizons:

- it consistently removes roughly 86% of expensive MAPS lanes;
- it produces a 1.20--1.35x geometric-mean prepared solve speedup depending
  on whether the anytime-fairness safeguard is charged;
- Merge closes in 17 nodes across seeds 0--3 and at T56;
- fair admission converts one severe incumbent-order failure into a positive
  result and independently passes seed3.

The fair scheduler is an anytime-search contribution, not a stronger lower
bound.  It changes only order and cannot guarantee a better finite-budget gap.
The Weaving T80 negative result remains the evidence for that limitation.

No claim is made about compilation or cold preparation.  Dense Gram and
prepared construction remain recorded engineering targets.  No external
formulation baseline is included in this stage.

## 7. Regression

The final suite was split to avoid the already documented long-process
JAX/XLA resource accumulation:

- `test_stl_theory_solver.py`: 132 passed;
- all remaining tests: 365 passed before two plotting-fixture constructor
  failures;
- after adding explicit zeros for the two new fair-admission counters, the
  failed plotting file passed 6/6 and the worker/runner focus passed 9/9.

The resulting split total is **499 passed**.  The two intermediate failures
were missing fixture fields, not solver or numerical failures.

## 8. Reproduction and archive

The retained runner is `experiments/run_exact_stl_bcfs_scaling.py`; the exact
reproduction command is in `README.md`.  The annotated tag
`exact-stl-research-release-2026-07-31` preserves the frozen protocol, raw
worker JSON, paired CSV cohorts, environment fingerprints, and all earlier
positive and negative diagnostics.
