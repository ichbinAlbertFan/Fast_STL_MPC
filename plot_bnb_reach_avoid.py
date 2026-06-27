from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from reach_avoid_bnb import (
    ReachAvoidConfig,
    ReachAvoidBnBSolution,
    ReachAvoidMPCSolution,
    ReachAvoidSCPSolution,
    _fixed_bounds_from_branch_solution,
    build_reach_avoid_subproblem,
    convert_to_problem_data,
    plot_reach_avoid_bnb_solution,
    plot_reach_avoid_mpc_solution,
    plot_reach_avoid_scp_solution,
    solve_reach_avoid_bnb,
    solve_reach_avoid_mpc,
    solve_reach_avoid_scp,
)
from bnb_solver import FixedADMMResult, QPStatus, SolverAdapter


def parse_args():
    parser = argparse.ArgumentParser(description="Solve and plot the BnB-ADMM reach-avoid trajectory.")
    parser.add_argument("--output", type=Path, default=Path("bnb_reach_avoid_trajectory.png"))
    parser.add_argument("--time-limit", type=float, default=3600.0)
    parser.add_argument("--bnb-max-iter", type=int, default=64)
    parser.add_argument("--admm-max-iterations", type=int, default=400)
    parser.add_argument("--rho0", type=float, default=0.1)
    parser.add_argument("--rho-update-frequency", type=int, default=10_000)
    parser.add_argument(
        "--admm-solver-mode",
        type=str,
        choices=("hybrid", "fixed", "adaptive"),
        default="hybrid",
    )
    parser.add_argument("--allow-approx-maxiter-pruning", action="store_true")
    parser.add_argument("--approx-maxiter-primal-tol", type=float, default=1e-2)
    parser.add_argument("--approx-maxiter-dual-tol", type=float, default=1e-2)
    parser.add_argument("--approx-maxiter-violation-tol", type=float, default=1e-2)
    parser.add_argument("--Np", type=int, default=1)
    parser.add_argument("--Ns", type=int, default=1)
    parser.add_argument("--T", type=int, default=20)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument(
        "--space-scale",
        type=float,
        default=1.0,
        help="Uniformly scale spatial geometry and spatial dynamics limits.",
    )
    parser.add_argument("--v-max", type=float, default=3.0)
    parser.add_argument("--a-max", type=float, default=2.0)
    parser.add_argument("--big-m", type=float, default=5.0)
    parser.add_argument("--obs-clearance", type=float, default=0.0)
    parser.add_argument("--nominal-obs-pad", type=float, default=0.05)
    parser.add_argument("--pos-tr-radius", type=float, default=None)
    parser.add_argument("--vel-tr-radius", type=float, default=None)
    parser.add_argument("--trust-region-start", type=int, default=1)
    parser.add_argument("--state-constraint-start", type=int, default=0)
    parser.add_argument("--obstacle-constraint-start", type=int, default=0)
    parser.add_argument("--admm-eps-abs", type=float, default=1e-2)
    parser.add_argument("--admm-eps-rel", type=float, default=1e-2)
    parser.add_argument("--stop-on-first-incumbent", action="store_true")
    parser.add_argument("--incumbent-objective-target", type=float, default=None)
    parser.add_argument("--scp-max-iterations", type=int, default=1)
    parser.add_argument("--scp-step-tol", type=float, default=1e-3)
    parser.add_argument("--line-search-decay", type=float, default=0.5)
    parser.add_argument("--line-search-min-alpha", type=float, default=1e-2)
    parser.add_argument("--mpc-steps", type=int, default=1)
    parser.add_argument("--debug-snapshot-max-per-solve", type=int, default=0)
    parser.add_argument("--debug-snapshot-min-violation", type=float, default=0.0)
    parser.add_argument("--debug-snapshot-slot-filter", action="append", default=[])
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def _scale_optional(value: float | None, scale: float) -> float | None:
    return None if value is None else value * scale


def _load_last_branch_from_debug_jsonl(jsonl_path: Path) -> np.ndarray:
    last_branch = None
    if not jsonl_path.exists():
        raise FileNotFoundError(f"debug trace not found: {jsonl_path}")

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("event") != "node_result":
                continue
            branch = record.get("branch")
            if branch is None:
                continue
            branch_arr = np.asarray(branch, dtype=np.float64)
            if branch_arr.ndim != 1 or branch_arr.size == 0 or not np.all(np.isfinite(branch_arr)):
                continue
            last_branch = branch_arr

    if last_branch is None:
        raise RuntimeError(f"no usable node_result branch found in {jsonl_path}")

    return last_branch


def _recover_last_relaxation_solution(
    cfg: ReachAvoidConfig,
    rho0: float,
    admm_max_iterations: int,
    rho_update_frequency: int,
    admm_solver_mode: str,
) -> ReachAvoidBnBSolution:
    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    model_data = build_reach_avoid_subproblem(x0, cfg, x_bar=None, nominal_side=+1.0)
    prob = convert_to_problem_data(
        model_data,
        cfg=cfg,
        rho0=rho0,
        max_iterations=admm_max_iterations,
        rho_update_frequency=rho_update_frequency,
        admm_solver_mode=admm_solver_mode,
    )

    debug_jsonl = None if cfg.debug_jsonl_path is None else (Path(__file__).resolve().parent / cfg.debug_jsonl_path).resolve()
    if debug_jsonl is None:
        raise RuntimeError("debug_jsonl_path is disabled, cannot recover the last explored node")

    branch = _load_last_branch_from_debug_jsonl(debug_jsonl)
    rounded_branch = np.rint(branch).astype(np.float64)
    fixed_lb, fixed_ub = _fixed_bounds_from_branch_solution(prob, rounded_branch)

    adapter = SolverAdapter(prob, batch_size=1)
    full: FixedADMMResult = adapter.solve_fixed_admm(fixed_lb, fixed_ub)

    return ReachAvoidBnBSolution(
        cfg=cfg,
        x0=x0,
        objective=float(full.obj),
        incumbent_found=False,
        branch=rounded_branch,
        initial_x_traj=np.asarray(model_data["x_bar"]),
        x_traj=np.asarray(full.x),
        u_traj=np.asarray(full.u),
        w_traj=np.asarray(full.w),
        y_traj=np.asarray(full.y),
        admm_status=QPStatus(full.status).name,
        admm_num_iters=int(full.num_iters),
        incumbent_terminal_state=np.asarray(full.x[-1]),
    )


def main():
    args = parse_args()
    jax.config.update("jax_enable_x64", True)
    if args.space_scale <= 0.0:
        raise ValueError("--space-scale must be positive")
    scale = args.space_scale
    cfg = ReachAvoidConfig(
        T=args.T,
        dt=args.dt,
        v_max=args.v_max * scale,
        a_max=args.a_max * scale,
        target_pos=(5.0 * scale, 5.0 * scale),
        target_tol=0.25 * scale,
        obs_c=(2.5 * scale, 2.5 * scale),
        obs_r=1.5 * scale,
        big_m=args.big_m * scale,
        obs_clearance=args.obs_clearance * scale,
        nominal_obs_pad=args.nominal_obs_pad * scale,
        pos_tr_radius=_scale_optional(args.pos_tr_radius, scale),
        vel_tr_radius=_scale_optional(args.vel_tr_radius, scale),
        trust_region_start=args.trust_region_start,
        state_constraint_start=args.state_constraint_start,
        obstacle_constraint_start=args.obstacle_constraint_start,
        admm_eps_abs=args.admm_eps_abs,
        admm_eps_rel=args.admm_eps_rel,
        stop_on_first_incumbent=args.stop_on_first_incumbent,
        incumbent_objective_target=args.incumbent_objective_target,
        debug_snapshot_max_per_solve=args.debug_snapshot_max_per_solve,
        debug_snapshot_min_violation=args.debug_snapshot_min_violation,
        debug_snapshot_slot_filters=tuple(args.debug_snapshot_slot_filter),
        allow_approx_maxiter_pruning=args.allow_approx_maxiter_pruning,
        approx_maxiter_primal_tol=args.approx_maxiter_primal_tol,
        approx_maxiter_dual_tol=args.approx_maxiter_dual_tol,
        approx_maxiter_violation_tol=args.approx_maxiter_violation_tol,
    )

    if args.mpc_steps > 1:
        mpc_solution: ReachAvoidMPCSolution = solve_reach_avoid_mpc(
            cfg=cfg,
            rho0=args.rho0,
            admm_max_iterations=args.admm_max_iterations,
            admm_rho_update_frequency=args.rho_update_frequency,
            admm_solver_mode=args.admm_solver_mode,
            Np=args.Np,
            Ns=args.Ns,
            bnb_max_iter=args.bnb_max_iter,
            time_limit=args.time_limit,
            scp_max_iterations=args.scp_max_iterations,
            scp_step_tol=args.scp_step_tol,
            line_search_decay=args.line_search_decay,
            line_search_min_alpha=args.line_search_min_alpha,
            mpc_steps=args.mpc_steps,
        )
        output_path = plot_reach_avoid_mpc_solution(mpc_solution, args.output, show=args.show)
        print(f"saved_plot={output_path}")
        print(f"mode=mpc steps={max(0, mpc_solution.executed_x_traj.shape[0] - 1)} reached_target={int(mpc_solution.reached_target)}")
        print(f"terminal_state={mpc_solution.executed_x_traj[-1]}")
        return

    if args.scp_max_iterations > 1:
        scp_solution: ReachAvoidSCPSolution = solve_reach_avoid_scp(
            cfg=cfg,
            rho0=args.rho0,
            admm_max_iterations=args.admm_max_iterations,
            admm_rho_update_frequency=args.rho_update_frequency,
            admm_solver_mode=args.admm_solver_mode,
            Np=args.Np,
            Ns=args.Ns,
            bnb_max_iter=args.bnb_max_iter,
            time_limit=args.time_limit,
            scp_max_iterations=args.scp_max_iterations,
            scp_step_tol=args.scp_step_tol,
            line_search_decay=args.line_search_decay,
            line_search_min_alpha=args.line_search_min_alpha,
        )
        solution = scp_solution.final_solution
        if solution.x_traj is None:
            raise RuntimeError("SCP ended without a usable BnB trajectory; increase BnB limits before plotting.")
        output_path = plot_reach_avoid_scp_solution(scp_solution, args.output, show=args.show)
        print(f"saved_plot={output_path}")
        print(f"mode=scp iterations={len(scp_solution.iteration_solutions)} converged={int(scp_solution.converged)}")
        print(f"line_search_alphas={scp_solution.line_search_alphas}")
        print(f"objective={solution.objective:.6f}")
        print(f"terminal_state={solution.incumbent_terminal_state}")
        print(f"branch={solution.branch}")
        return

    solution = solve_reach_avoid_bnb(
        cfg=cfg,
        rho0=args.rho0,
        admm_max_iterations=args.admm_max_iterations,
        admm_rho_update_frequency=args.rho_update_frequency,
        admm_solver_mode=args.admm_solver_mode,
        Np=args.Np,
        Ns=args.Ns,
        bnb_max_iter=args.bnb_max_iter,
        time_limit=args.time_limit,
    )

    if not solution.incumbent_found:
        print("BnB did not find an incumbent within the requested limits.")
        print("Falling back to the last explored node from the debug trace.")
        solution = _recover_last_relaxation_solution(
            cfg,
            args.rho0,
            args.admm_max_iterations,
            args.rho_update_frequency,
            args.admm_solver_mode,
        )

    output_path = plot_reach_avoid_bnb_solution(solution, args.output, show=args.show)
    print(f"saved_plot={output_path}")
    print(f"objective={solution.objective:.6f}")
    print(f"admm_solver_mode={args.admm_solver_mode} rho0={args.rho0} rho_update_frequency={args.rho_update_frequency}")
    print(
        "approx_maxiter_pruning="
        f"{int(args.allow_approx_maxiter_pruning)} "
        f"primal_tol={args.approx_maxiter_primal_tol} "
        f"dual_tol={args.approx_maxiter_dual_tol} "
        f"viol_tol={args.approx_maxiter_violation_tol}"
    )
    print(f"admm_status={solution.admm_status} admm_num_iters={solution.admm_num_iters}")
    print(f"terminal_state={solution.incumbent_terminal_state}")
    print(f"branch={solution.branch}")


if __name__ == "__main__":
    main()
