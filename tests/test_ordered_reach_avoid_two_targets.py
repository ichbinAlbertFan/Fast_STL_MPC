from pathlib import Path
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ordered_reach_avoid_bnb as ordered_mod
from ordered_reach_avoid_bnb import (
    OrderedReachAvoidConfig,
    OrderedReachAvoidSolution,
    _default_ordered_x0,
    build_ordered_reach_avoid_subproblem,
    first_target_hit_time,
    ordered_obstacle_distances,
    plot_ordered_reach_avoid_solution,
    solve_ordered_reach_avoid_fixed_witness,
)


def _cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def test_two_targets_two_obstacles_ordered_reach_avoid_plots_result(tmp_path):
    jax.config.update("jax_enable_x64", True)
    cfg = OrderedReachAvoidConfig()
    target1_time = 20
    target2_time = 34

    assert cfg.T == 40
    assert np.isclose(cfg.dt, 0.25)
    assert np.allclose(cfg.initial_pos, (-4.0, 0.0))
    assert np.allclose(cfg.target1_pos, (-0.5, 2.2))
    assert np.allclose(cfg.target2_pos, (4.0, 0.0))
    assert np.allclose(cfg.obs_c, (0.0, 0.2))
    assert np.isclose(cfg.obs_r + cfg.obs_clearance, 1.1)
    start = np.asarray(cfg.initial_pos, dtype=np.float64)
    target1 = np.asarray(cfg.target1_pos, dtype=np.float64)
    target2 = np.asarray(cfg.target2_pos, dtype=np.float64)
    obs = np.asarray(cfg.obs_c, dtype=np.float64)
    assert _cross2(target2 - start, obs - start) > 0.0
    assert cfg.target1_pos[1] > cfg.obs_c[1]

    solution = solve_ordered_reach_avoid_fixed_witness(
        cfg=cfg,
        target1_time=target1_time,
        target2_time=target2_time,
        admm_max_iterations=30000,
    )

    assert solution.admm_status == "CONVERGED"
    assert np.isclose(solution.u_traj[target1_time, 2], 1.0, atol=2e-3)
    assert np.isclose(solution.u_traj[target2_time, 3], 1.0, atol=2e-3)
    assert np.allclose(solution.u_traj[:target2_time, 3], 0.0, atol=2e-3)
    assert solution.x_traj[-1, 4] >= 1.0 - 2e-3
    assert solution.x_traj[-1, 5] >= 1.0 - 2e-3

    t1_hit = first_target_hit_time(solution.x_traj, cfg.target1_pos, cfg.target1_tol, atol=2e-3)
    t2_hit = first_target_hit_time(solution.x_traj, cfg.target2_pos, cfg.target2_tol, atol=2e-3)
    assert t1_hit is not None
    assert t2_hit is not None
    assert t1_hit < t2_hit

    dists = ordered_obstacle_distances(solution.x_traj, cfg)
    safe_radii = np.asarray([cfg.obs_r + cfg.obs_clearance], dtype=np.float64)
    assert np.all(dists >= safe_radii[None, :] - 2e-3)

    nominal = np.asarray(build_ordered_reach_avoid_subproblem(_default_ordered_x0(cfg), cfg)["x_bar"])
    nominal_t1_hit = first_target_hit_time(nominal, cfg.target1_pos, cfg.target1_tol)
    assert nominal_t1_hit is None
    assert first_target_hit_time(nominal, cfg.target2_pos, cfg.target2_tol) is not None
    assert np.all(ordered_obstacle_distances(nominal, cfg) >= safe_radii[None, :] - 1e-8)

    output = plot_ordered_reach_avoid_solution(
        solution,
        tmp_path / "ordered_reach_avoid_two_targets.png",
    )
    assert output.exists()
    assert output.stat().st_size > 0


def test_ordered_scp_uses_bnb_search_by_default(monkeypatch):
    cfg = OrderedReachAvoidConfig()
    calls = []

    def fail_fixed_witness(*args, **kwargs):
        raise AssertionError("SCP should not use fixed witness times by default")

    def fake_bnb(**kwargs):
        calls.append(kwargs)
        x0 = np.asarray(kwargs["x0"], dtype=np.float64)
        x = np.zeros((cfg.T + 1, 6), dtype=np.float64)
        x[0] = x0
        for k in range(1, 11):
            alpha = k / 10.0
            x[k, :2] = (1.0 - alpha) * x0[:2] + alpha * np.asarray(cfg.target1_pos, dtype=np.float64)
        for k in range(11, cfg.T + 1):
            alpha = (k - 10) / (cfg.T - 10)
            x[k, :2] = (1.0 - alpha) * np.asarray(cfg.target1_pos, dtype=np.float64) + alpha * np.asarray(
                cfg.target2_pos,
                dtype=np.float64,
            )
        x[10, :2] = np.asarray(cfg.target1_pos, dtype=np.float64)
        x[30:, :2] = np.asarray(cfg.target2_pos, dtype=np.float64)
        x[-1, 4:6] = 1.0
        return OrderedReachAvoidSolution(
            cfg=cfg,
            x0=x0,
            branch=np.zeros((2 * cfg.T,), dtype=np.float64),
            initial_x_traj=x.copy(),
            x_traj=x,
            u_traj=np.zeros((cfg.T, 4), dtype=np.float64),
            objective=0.0,
            admm_status="CONVERGED",
            admm_num_iters=1,
        )

    monkeypatch.setattr(ordered_mod, "solve_ordered_reach_avoid_fixed_witness", fail_fixed_witness)
    monkeypatch.setattr(ordered_mod, "solve_ordered_reach_avoid_bnb", fake_bnb)

    scp_solution = ordered_mod.solve_ordered_reach_avoid_scp(cfg=cfg, scp_max_iterations=1)

    assert len(calls) == 1
    assert "target1_time" not in calls[0]
    assert "target2_time" not in calls[0]
    assert scp_solution.final_solution.admm_status == "CONVERGED"
