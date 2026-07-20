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
