# BNB-QP Solver Usage Guide

This project solves STL-style reach-avoid trajectory optimization problems by
combining a branch-and-bound binary search layer with a structured ADMM QP
solver. The main workflow is:

1. Build a finite-horizon reach-avoid QP around a nominal trajectory.
2. Encode STL reach/avoid logic through bounded slack slots and binary witnesses.
3. Use BNB to branch on the binary witnesses.
4. Use ADMM / TVLQR to solve each continuous relaxation.
5. Run SCP line search to accept a safe nominal trajectory.
6. Optionally repeat the process in an MPC loop.

## Environment

Use the `bnb` conda environment for all Python commands:

```bash
cd /home/tailinfan/primal_dual_ilqr_stl_solver
conda run -n bnb python -V
```

Run the full regression suite:

```bash
conda run -n bnb python -m pytest tests -q
```

## Important Files

`bnb/`

- `bnb_main.py`: top-level BNB loop, incumbent handling, pruning decisions, and
  JSONL debug events.
- `bnb_solver.py`: node relaxation solves and ADMM result postprocessing.
- `bnb_batcher.py`: construction of fixed-bound batches for parallel node solves.
- `bnb_manager.py`: queue and node bookkeeping.
- `bnb_structs.py`: data structures for problem data, incumbents, and debugging.
- `admm_wrapper.py`: batched JAX wrapper around the ADMM backend.
- `primal_heuristics.py`: disabled/standalone heuristic candidate generation.

`primal_dual_ilqr/`

- `admm_tvlqr.py`: active low-level structured ADMM trajectory QP solver.
- `fast_sls.py`: migrated SLS backend from `gpu_sls`.
- `optimizers.py`: higher-level optimizer utilities.
- `primal_tvlqr.py`, `dual_tvlqr.py`: TVLQR helper recursions.
- `kkt_helpers.py`, `linalg_helpers.py`: numerical linear algebra utilities.
- `old_optimazers.py`, `optimizers_old.py`, `constrained_optimizers.py`: legacy
  solver code kept for reference; they are not the primary BNB-QP path.

Top-level scripts

- `reach_avoid_bnb.py`: reach-avoid model construction, SCP, MPC, plotting, and
  BNB problem conversion.
- `plot_bnb_reach_avoid.py`: primary CLI for reach-avoid experiments.
- `ordered_reach_avoid_bnb.py`: ordered reach-avoid model.
- `plot_ordered_reach_avoid.py`: CLI for ordered reach-avoid experiments.

## Running the Main Reach-Avoid CLI

Basic MPC/SCP run:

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

Useful parameters:

- `--T`: horizon length. Larger values produce denser trajectories but make BNB
  much harder because there are more binary slots.
- `--dt`: discretization time step.
- `--Np`, `--Ns`: BNB parallel path and sibling expansion settings.
- `--bnb-max-iter`: maximum BNB batches per solve.
- `--admm-max-iterations`: maximum ADMM iterations per node.
- `--admm-eps-abs`, `--admm-eps-rel`: ADMM stopping tolerances.
- `--scp-max-iterations`: number of SCP linearization/line-search iterations.
- `--mpc-steps`: number of receding-horizon execution steps.

The current curated examples were generated with `incumbent_feas_tol = 0.12` in
`ReachAvoidConfig`. The CLI examples below pass `--T` and `--dt` explicitly so
they do not depend on the programmatic `ReachAvoidConfig` defaults. If the
incumbent tolerance is changed, the exact BNB incumbent history and final plotted
trajectories may differ.

## Curated Example Outputs

The checked examples live in:

```text
example_outputs/reach_avoid_examples/
```

Each experiment has one PNG plot and one JSONL trace. The JSONL trace contains
the per-node BNB decisions, ADMM status, integrality gap, and maximum constraint
violation. These files are intentionally large enough to support debugging.

### 1. MPC-2, T=20

Files:

- `reach_avoid_mpc2.png`
- `reach_avoid_mpc2_trace.jsonl`

Command:

```bash
conda run -n bnb python plot_bnb_reach_avoid.py \
  --output example_outputs/reach_avoid_examples/reach_avoid_mpc2.png \
  --Np 2 --Ns 2 \
  --T 20 \
  --dt 1.0 \
  --admm-solver-mode adaptive \
  --rho-update-frequency 10 \
  --scp-max-iterations 4 \
  --mpc-steps 2
```

Key settings recorded in the trace:

- `T=20`, `dt=1.0`
- one circular obstacle at `(2.5, 2.5)` with radius `1.5`
- target box centered at `(5.0, 5.0)` with tolerance `0.25`
- `Np=2`, `Ns=2`, `bnb_max_iter=64`
- `admm_eps_abs=1e-2`, `admm_eps_rel=1e-2`
- six BNB solves were logged across the MPC/SCP loop

### 2. MPC-4, T=20

Files:

- `reach_avoid_mpc4.png`
- `reach_avoid_mpc4_trace.jsonl`

Command:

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

Key settings recorded in the trace:

- `T=20`, `dt=1.0`
- same obstacle and target as the MPC-2 example
- `Np=2`, `Ns=2`, `bnb_max_iter=64`
- `admm_eps_abs=1e-2`, `admm_eps_rel=1e-2`
- seven BNB solves were logged across the MPC/SCP loop

### 3. MPC-4, T=60, dt=0.35

Files:

- `reach_avoid_mpc4_T60_dt035.png`
- `reach_avoid_mpc4_T60_dt035_trace.jsonl`

Command:

```bash
conda run -n bnb python plot_bnb_reach_avoid.py \
  --output example_outputs/reach_avoid_examples/reach_avoid_mpc4_T60_dt035.png \
  --Np 2 --Ns 2 \
  --T 60 \
  --dt 0.35 \
  --admm-solver-mode adaptive \
  --rho-update-frequency 10 \
  --scp-max-iterations 4 \
  --mpc-steps 4
```

Key settings recorded in the trace:

- `T=60`, `dt=0.35`
- same obstacle and target as the T=20 examples
- `Np=2`, `Ns=2`, `bnb_max_iter=64`
- `admm_eps_abs=1e-2`, `admm_eps_rel=1e-2`
- six BNB solves were logged across the MPC/SCP loop
- the last BNB solve did not find an incumbent within `bnb_max_iter=64`; the
  plotted MPC execution therefore stops after the successful executed steps

## Plot Semantics

For MPC plots:

- `Last Raw BnB-QP Trajectory`: direct trajectory from the last BNB-QP solve.
- `Last Accepted SCP Trajectory`: trajectory accepted by SCP line search.
- `Executed MPC Trajectory`: actual receding-horizon states executed so far.

For SCP-only plots:

- `Raw BnB-QP Trajectory`: direct BNB-QP output.
- `Accepted SCP Trajectory`: line-search accepted trajectory.

## Testing

Focused ADMM/BNB tests:

```bash
conda run -n bnb python -m pytest \
  tests/test_admm_cached_split.py \
  tests/test_batched_admm_wrapper.py \
  tests/test_bnb_solver_modes.py \
  -q
```

Reach-avoid tests:

```bash
conda run -n bnb python -m pytest \
  tests/test_reach_avoid_scp_linearization.py \
  tests/test_reach_avoid_mpc_loop.py \
  tests/test_reach_avoid_plotting.py \
  -q
```

Full suite:

```bash
conda run -n bnb python -m pytest tests -q
```

## Cleanup Notes

Runtime-generated files are ignored by default:

- `__pycache__/`
- `.pytest_cache/`
- root-level `*.jsonl`
- ad hoc files under `example_outputs/`

Only the curated example files listed above are intended to be kept in git.
