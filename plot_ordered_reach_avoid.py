from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import jax

from ordered_reach_avoid_bnb import (
    OrderedReachAvoidConfig,
    first_target_hit_time,
    ordered_obstacle_distances,
    plot_ordered_reach_avoid_mpc_solution,
    plot_ordered_reach_avoid_solution,
    reset_order_trace,
    solve_ordered_reach_avoid_bnb,
    solve_ordered_reach_avoid_fixed_witness,
    solve_ordered_reach_avoid_mpc,
    solve_ordered_reach_avoid_scp,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Solve and plot the ordered two-target reach-avoid test case.")
    parser.add_argument("--output", type=Path, default=Path("ordered_reach_avoid_two_targets.png"))
    parser.add_argument("--target1-time", type=int, default=20)
    parser.add_argument("--target2-time", type=int, default=34)
    parser.add_argument("--admm-max-iterations", type=int, default=30000)
    parser.add_argument("--rho0", type=float, default=0.1)
    parser.add_argument("--Np", type=int, default=2)
    parser.add_argument("--Ns", type=int, default=2)
    parser.add_argument("--bnb-max-iter", type=int, default=64)
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument("--fixed-witness", action="store_true")
    parser.add_argument("--scp-max-iterations", type=int, default=1)
    parser.add_argument("--scp-step-tol", type=float, default=1e-3)
    parser.add_argument("--mpc-steps", type=int, default=1)
    parser.add_argument(
        "--admm-solver-mode",
        type=str,
        choices=("hybrid", "fixed", "adaptive"),
        default="hybrid",
    )
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    jax.config.update("jax_enable_x64", True)
    cfg = OrderedReachAvoidConfig()
    trace_path = reset_order_trace()

    if args.mpc_steps > 1:
        mpc_solution = solve_ordered_reach_avoid_mpc(
            cfg=cfg,
            target1_time=args.target1_time,
            target2_time=args.target2_time,
            mpc_steps=args.mpc_steps,
            scp_max_iterations=args.scp_max_iterations,
            scp_step_tol=args.scp_step_tol,
            admm_max_iterations=args.admm_max_iterations,
            rho0=args.rho0,
            admm_solver_mode=args.admm_solver_mode,
            use_bnb=not args.fixed_witness,
            Np=args.Np,
            Ns=args.Ns,
            bnb_max_iter=args.bnb_max_iter,
            time_limit=args.time_limit,
        )
        output = plot_ordered_reach_avoid_mpc_solution(mpc_solution, args.output, show=args.show)
        min_dists = ordered_obstacle_distances(mpc_solution.executed_x_traj, cfg).min(axis=0)
        print(f"saved_plot={output}")
        print(f"trace_jsonl={trace_path}")
        print(f"mode=mpc steps={max(0, mpc_solution.executed_x_traj.shape[0] - 1)}")
        print(f"completed_target1={int(mpc_solution.completed_target1)} completed_target2={int(mpc_solution.completed_target2)}")
        print(f"min_obstacle_distance={min_dists[0]:.6f}")
        print(f"current_state={mpc_solution.executed_x_traj[-1]}")
        return

    if args.scp_max_iterations > 1:
        scp_solution = solve_ordered_reach_avoid_scp(
            cfg=cfg,
            target1_time=args.target1_time,
            target2_time=args.target2_time,
            scp_max_iterations=args.scp_max_iterations,
            scp_step_tol=args.scp_step_tol,
            admm_max_iterations=args.admm_max_iterations,
            rho0=args.rho0,
            admm_solver_mode=args.admm_solver_mode,
            use_bnb=not args.fixed_witness,
            Np=args.Np,
            Ns=args.Ns,
            bnb_max_iter=args.bnb_max_iter,
            time_limit=args.time_limit,
        )
        solution = scp_solution.final_solution
        output = plot_ordered_reach_avoid_solution(solution, args.output, show=args.show)
        t1_hit = first_target_hit_time(solution.x_traj, cfg.target1_pos, cfg.target1_tol, atol=2e-3)
        t2_hit = first_target_hit_time(solution.x_traj, cfg.target2_pos, cfg.target2_tol, atol=2e-3)
        min_dists = ordered_obstacle_distances(solution.x_traj, cfg).min(axis=0)
        print(f"saved_plot={output}")
        print(f"trace_jsonl={trace_path}")
        print(f"mode=scp iterations={len(scp_solution.iteration_solutions)} converged={int(scp_solution.converged)}")
        print(f"admm_status={solution.admm_status} admm_num_iters={solution.admm_num_iters}")
        print(f"objective={solution.objective:.6f}")
        print(f"target_hit_times=t1:{t1_hit} t2:{t2_hit}")
        print(f"min_obstacle_distance={min_dists[0]:.6f}")
        print(f"branch={solution.branch}")
        return

    if args.fixed_witness:
        solution = solve_ordered_reach_avoid_fixed_witness(
            cfg=cfg,
            target1_time=args.target1_time,
            target2_time=args.target2_time,
            admm_max_iterations=args.admm_max_iterations,
            rho0=args.rho0,
            admm_solver_mode=args.admm_solver_mode,
        )
    else:
        solution = solve_ordered_reach_avoid_bnb(
            cfg=cfg,
            admm_max_iterations=args.admm_max_iterations,
            rho0=args.rho0,
            admm_solver_mode=args.admm_solver_mode,
            Np=args.Np,
            Ns=args.Ns,
            bnb_max_iter=args.bnb_max_iter,
            time_limit=args.time_limit,
        )
    output = plot_ordered_reach_avoid_solution(solution, args.output, show=args.show)

    t1_hit = first_target_hit_time(solution.x_traj, cfg.target1_pos, cfg.target1_tol, atol=2e-3)
    t2_hit = first_target_hit_time(solution.x_traj, cfg.target2_pos, cfg.target2_tol, atol=2e-3)
    min_dists = ordered_obstacle_distances(solution.x_traj, cfg).min(axis=0)
    print(f"saved_plot={output}")
    print(f"trace_jsonl={trace_path}")
    print(f"admm_status={solution.admm_status} admm_num_iters={solution.admm_num_iters}")
    print(f"objective={solution.objective:.6f}")
    print(f"target_hit_times=t1:{t1_hit} t2:{t2_hit}")
    print(f"min_obstacle_distance={min_dists[0]:.6f}")
    print(f"branch={solution.branch}")


if __name__ == "__main__":
    main()
