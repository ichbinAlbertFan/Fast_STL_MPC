from pathlib import Path
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import reach_avoid_bnb as rab


def test_build_reach_avoid_subproblem_preserves_external_x0():
    jax.config.update("jax_enable_x64", True)
    cfg = rab.ReachAvoidConfig(T=4, obs_c=(100.0, 100.0))
    x0 = np.array([1.0, -2.0, 0.1, -0.1, 0.0], dtype=np.float64)
    x_bar = np.zeros((cfg.T + 1, 5), dtype=np.float64)
    x_bar[0] = np.array([9.0, 9.0, 9.0, 9.0, 9.0], dtype=np.float64)

    model = rab.build_reach_avoid_subproblem(x0, cfg, x_bar=x_bar)

    assert np.allclose(np.asarray(model["x_bar"])[0], x0)


def test_line_search_nominal_update_accepts_improving_candidate():
    jax.config.update("jax_enable_x64", True)
    cfg = rab.ReachAvoidConfig(T=2, target_pos=(2.0, 2.0), obs_c=(100.0, 100.0))
    x0 = np.zeros((5,), dtype=np.float64)
    current = np.zeros((cfg.T + 1, 5), dtype=np.float64)
    current[0] = x0
    candidate = current.copy()
    candidate[-1, 0] = 2.0
    candidate[-1, 1] = 2.0
    candidate[-1, 4] = 1.0

    updated, alpha, merit = rab._line_search_nominal_update(
        x0=x0,
        current_nominal=current,
        candidate_x=candidate,
        cfg=cfg,
        decay=0.5,
        min_alpha=1e-3,
    )

    assert alpha == 1.0
    assert np.allclose(updated[0], x0)
    assert np.allclose(updated[-1, :2], candidate[-1, :2])
    assert merit < rab._trajectory_merit(current, cfg)


def test_shift_nominal_for_mpc_keeps_length_and_next_state():
    jax.config.update("jax_enable_x64", True)
    cfg = rab.ReachAvoidConfig(T=3, obs_c=(100.0, 100.0))
    planned = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.1, 0.0, 0.0],
            [2.0, 0.5, 0.1, 0.0, 1.0],
            [3.0, 1.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    shifted = rab._shift_nominal_for_mpc(planned[1], planned, cfg)

    assert shifted.shape == planned.shape
    assert np.allclose(shifted[0], planned[1])


def test_scp_loop_uses_updated_nominal(monkeypatch):
    jax.config.update("jax_enable_x64", True)
    cfg = rab.ReachAvoidConfig(T=2, target_pos=(2.0, 2.0), obs_c=(100.0, 100.0))
    x0 = np.zeros((5,), dtype=np.float64)
    seen_nominals = []

    def fake_solve_reach_avoid_bnb(*, cfg, x0, x_bar=None, **kwargs):
        nominal = np.asarray(x_bar, dtype=np.float64)
        seen_nominals.append(np.array(nominal, copy=True))
        candidate = nominal.copy()
        candidate[-1, 0] = cfg.target_pos[0]
        candidate[-1, 1] = cfg.target_pos[1]
        candidate[-1, 4] = 1.0
        return rab.ReachAvoidBnBSolution(
            cfg=cfg,
            x0=np.asarray(x0, dtype=np.float64),
            objective=0.0,
            incumbent_found=True,
            branch=np.ones((cfg.T,), dtype=np.float64),
            initial_x_traj=np.array(nominal, copy=True),
            x_traj=candidate,
            u_traj=np.zeros((cfg.T, 3), dtype=np.float64),
            w_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            y_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            admm_status="CONVERGED",
            admm_num_iters=10,
            incumbent_terminal_state=candidate[-1],
        )

    monkeypatch.setattr(rab, "solve_reach_avoid_bnb", fake_solve_reach_avoid_bnb)

    scp_solution = rab.solve_reach_avoid_scp(
        cfg=cfg,
        x0=x0,
        scp_max_iterations=2,
    )

    assert len(scp_solution.iteration_solutions) >= 1
    assert scp_solution.line_search_alphas[0] == 1.0
    assert np.allclose(scp_solution.nominal_history[-1][-1, :2], np.asarray(cfg.target_pos))
    assert np.allclose(seen_nominals[0][0], x0)


def test_scp_solution_exposes_line_search_accepted_trajectory(monkeypatch):
    jax.config.update("jax_enable_x64", True)
    cfg = rab.ReachAvoidConfig(T=2, target_pos=(2.0, 2.0), obs_c=(100.0, 100.0))
    x0 = np.zeros((5,), dtype=np.float64)

    def fake_solve_reach_avoid_bnb(*, cfg, x0, x_bar=None, **kwargs):
        nominal = np.asarray(x_bar, dtype=np.float64)
        candidate = nominal.copy()
        candidate[-1, 0] = cfg.target_pos[0]
        candidate[-1, 1] = cfg.target_pos[1]
        candidate[-1, 4] = 1.0
        return rab.ReachAvoidBnBSolution(
            cfg=cfg,
            x0=np.asarray(x0, dtype=np.float64),
            objective=0.0,
            incumbent_found=True,
            branch=np.ones((cfg.T,), dtype=np.float64),
            initial_x_traj=np.array(nominal, copy=True),
            x_traj=candidate,
            u_traj=np.zeros((cfg.T, 3), dtype=np.float64),
            w_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            y_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            admm_status="CONVERGED",
            admm_num_iters=10,
            incumbent_terminal_state=candidate[-1],
        )

    monkeypatch.setattr(rab, "solve_reach_avoid_bnb", fake_solve_reach_avoid_bnb)

    scp_solution = rab.solve_reach_avoid_scp(cfg=cfg, x0=x0, scp_max_iterations=1)

    assert scp_solution.accepted_x_traj is not None
    assert np.allclose(scp_solution.accepted_x_traj, scp_solution.nominal_history[-1])


def test_mpc_executes_line_search_accepted_first_state(monkeypatch):
    jax.config.update("jax_enable_x64", True)
    cfg = rab.ReachAvoidConfig(T=2, target_pos=(10.0, 10.0), obs_c=(100.0, 100.0))
    x0 = np.zeros((5,), dtype=np.float64)
    raw = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [5.0, 5.0, 0.0, 0.0, 0.0],
            [10.0, 10.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    accepted = raw.copy()
    accepted[1, :2] = np.array([1.0, 1.0])

    def fake_solve_reach_avoid_scp(*args, **kwargs):
        plan = rab.ReachAvoidBnBSolution(
            cfg=cfg,
            x0=x0,
            objective=0.0,
            incumbent_found=True,
            branch=np.ones((cfg.T,), dtype=np.float64),
            initial_x_traj=raw,
            x_traj=raw,
            u_traj=np.zeros((cfg.T, 3), dtype=np.float64),
            w_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            y_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            admm_status="CONVERGED",
            admm_num_iters=10,
            incumbent_terminal_state=raw[-1],
        )
        return rab.ReachAvoidSCPSolution(
            cfg=cfg,
            x0=x0,
            nominal_history=[raw, accepted],
            line_search_alphas=[0.25],
            iteration_solutions=[plan],
            final_solution=plan,
            converged=False,
            accepted_x_traj=accepted,
        )

    monkeypatch.setattr(rab, "solve_reach_avoid_scp", fake_solve_reach_avoid_scp)

    mpc_solution = rab.solve_reach_avoid_mpc(cfg=cfg, x0=x0, mpc_steps=1)

    assert np.allclose(mpc_solution.executed_x_traj[-1], accepted[1])


def test_mpc_executes_line_search_accepted_first_control(monkeypatch):
    jax.config.update("jax_enable_x64", True)
    cfg = rab.ReachAvoidConfig(T=2, target_pos=(10.0, 10.0), obs_c=(100.0, 100.0))
    x0 = np.zeros((5,), dtype=np.float64)
    raw = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [5.0, 5.0, 0.0, 0.0, 0.0],
            [10.0, 10.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    accepted = raw.copy()
    accepted[1, :2] = np.array([1.0, 1.0])
    raw_u = np.array([[9.0, 9.0, 1.0], [8.0, 8.0, 0.0]], dtype=np.float64)
    accepted_u = np.array([[0.25, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def fake_solve_reach_avoid_scp(*args, **kwargs):
        plan = rab.ReachAvoidBnBSolution(
            cfg=cfg,
            x0=x0,
            objective=0.0,
            incumbent_found=True,
            branch=np.ones((cfg.T,), dtype=np.float64),
            initial_x_traj=raw,
            x_traj=raw,
            u_traj=raw_u,
            w_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            y_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            admm_status="CONVERGED",
            admm_num_iters=10,
            incumbent_terminal_state=raw[-1],
        )
        return rab.ReachAvoidSCPSolution(
            cfg=cfg,
            x0=x0,
            nominal_history=[raw, accepted],
            line_search_alphas=[0.25],
            iteration_solutions=[plan],
            final_solution=plan,
            converged=False,
            accepted_x_traj=accepted,
            accepted_u_traj=accepted_u,
        )

    monkeypatch.setattr(rab, "solve_reach_avoid_scp", fake_solve_reach_avoid_scp)

    mpc_solution = rab.solve_reach_avoid_mpc(cfg=cfg, x0=x0, mpc_steps=1)

    assert np.allclose(mpc_solution.executed_u_traj[0], accepted_u[0])


def test_mpc_does_not_execute_obstacle_violating_accepted_state(monkeypatch):
    jax.config.update("jax_enable_x64", True)
    cfg = rab.ReachAvoidConfig(
        T=2,
        target_pos=(10.0, 10.0),
        obs_c=(1.0, 1.0),
        obs_r=0.5,
        mpc_execute_clearance_tol=0.0,
    )
    x0 = np.zeros((5,), dtype=np.float64)
    accepted = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0],
            [10.0, 10.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    def fake_solve_reach_avoid_scp(*args, **kwargs):
        plan = rab.ReachAvoidBnBSolution(
            cfg=cfg,
            x0=x0,
            objective=0.0,
            incumbent_found=True,
            branch=np.ones((cfg.T,), dtype=np.float64),
            initial_x_traj=accepted,
            x_traj=accepted,
            u_traj=np.zeros((cfg.T, 3), dtype=np.float64),
            w_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            y_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            admm_status="CONVERGED",
            admm_num_iters=10,
            incumbent_terminal_state=accepted[-1],
        )
        return rab.ReachAvoidSCPSolution(
            cfg=cfg,
            x0=x0,
            nominal_history=[accepted],
            line_search_alphas=[1.0],
            iteration_solutions=[plan],
            final_solution=plan,
            converged=False,
            accepted_x_traj=accepted,
        )

    monkeypatch.setattr(rab, "solve_reach_avoid_scp", fake_solve_reach_avoid_scp)

    mpc_solution = rab.solve_reach_avoid_mpc(cfg=cfg, x0=x0, mpc_steps=1)

    assert mpc_solution.executed_x_traj.shape[0] == 1
    assert np.allclose(mpc_solution.executed_x_traj[0], x0)


def test_mpc_does_not_execute_obstacle_violating_accepted_prediction(monkeypatch):
    jax.config.update("jax_enable_x64", True)
    cfg = rab.ReachAvoidConfig(
        T=2,
        target_pos=(10.0, 10.0),
        obs_c=(5.0, 5.0),
        obs_r=0.5,
        mpc_execute_clearance_tol=0.0,
    )
    x0 = np.zeros((5,), dtype=np.float64)
    accepted = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0],
            [5.0, 5.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    def fake_solve_reach_avoid_scp(*args, **kwargs):
        plan = rab.ReachAvoidBnBSolution(
            cfg=cfg,
            x0=x0,
            objective=0.0,
            incumbent_found=True,
            branch=np.ones((cfg.T,), dtype=np.float64),
            initial_x_traj=accepted,
            x_traj=accepted,
            u_traj=np.zeros((cfg.T, 3), dtype=np.float64),
            w_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            y_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
            admm_status="CONVERGED",
            admm_num_iters=10,
            incumbent_terminal_state=accepted[-1],
        )
        return rab.ReachAvoidSCPSolution(
            cfg=cfg,
            x0=x0,
            nominal_history=[accepted],
            line_search_alphas=[1.0],
            iteration_solutions=[plan],
            final_solution=plan,
            converged=False,
            accepted_x_traj=accepted,
        )

    monkeypatch.setattr(rab, "solve_reach_avoid_scp", fake_solve_reach_avoid_scp)

    mpc_solution = rab.solve_reach_avoid_mpc(cfg=cfg, x0=x0, mpc_steps=1)

    assert mpc_solution.executed_x_traj.shape[0] == 1
    assert np.allclose(mpc_solution.executed_x_traj[0], x0)
