from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import reach_avoid_bnb as rab


def _make_bnb_solution(cfg: rab.ReachAvoidConfig, x: np.ndarray, *, initial: np.ndarray | None = None) -> rab.ReachAvoidBnBSolution:
    return rab.ReachAvoidBnBSolution(
        cfg=cfg,
        x0=x[0],
        objective=0.0,
        incumbent_found=True,
        branch=np.ones((cfg.T,), dtype=np.float64),
        initial_x_traj=x if initial is None else initial,
        x_traj=x,
        u_traj=np.zeros((cfg.T, 3), dtype=np.float64),
        w_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
        y_traj=np.zeros((cfg.T + 1, 1), dtype=np.float64),
        admm_status="CONVERGED",
        admm_num_iters=10,
        incumbent_terminal_state=x[-1],
    )


def _labels_from_last_axis() -> set[str]:
    return {artist.get_label() for artist in plt.gcf().axes[0].get_children()}


def test_scp_plot_labels_raw_and_accepted_trajectories(tmp_path, monkeypatch):
    monkeypatch.setattr(plt, "close", lambda fig=None: None)
    cfg = rab.ReachAvoidConfig(T=2, obs_c=(100.0, 100.0))
    raw = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0, 0.0],
            [2.0, 2.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    accepted = raw.copy()
    accepted[1, :2] = [1.0, 1.0]
    bnb_solution = _make_bnb_solution(cfg, raw)
    scp_solution = rab.ReachAvoidSCPSolution(
        cfg=cfg,
        x0=raw[0],
        nominal_history=[raw, accepted],
        line_search_alphas=[0.5],
        iteration_solutions=[bnb_solution],
        final_solution=bnb_solution,
        converged=True,
        accepted_x_traj=accepted,
    )

    try:
        rab.plot_reach_avoid_scp_solution(scp_solution, tmp_path / "scp.png")
        labels = _labels_from_last_axis()
    finally:
        plt.close("all")

    assert "Raw BnB-QP Trajectory" in labels
    assert "Accepted SCP Trajectory" in labels
    assert "Trajectory" not in labels


def test_mpc_plot_labels_last_raw_and_last_accepted_trajectories(tmp_path, monkeypatch):
    monkeypatch.setattr(plt, "close", lambda fig=None: None)
    cfg = rab.ReachAvoidConfig(T=2, obs_c=(100.0, 100.0))
    raw = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0, 0.0],
            [2.0, 2.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    accepted = raw.copy()
    accepted[1, :2] = [1.0, 1.0]
    bnb_solution = _make_bnb_solution(cfg, raw)
    scp_solution = rab.ReachAvoidSCPSolution(
        cfg=cfg,
        x0=raw[0],
        nominal_history=[raw, accepted],
        line_search_alphas=[0.5],
        iteration_solutions=[bnb_solution],
        final_solution=bnb_solution,
        converged=True,
        accepted_x_traj=accepted,
    )
    mpc_solution = rab.ReachAvoidMPCSolution(
        cfg=cfg,
        x0=raw[0],
        executed_x_traj=accepted[:2],
        executed_u_traj=np.zeros((1, 3), dtype=np.float64),
        scp_solutions=[scp_solution],
        reached_target=False,
    )

    try:
        rab.plot_reach_avoid_mpc_solution(mpc_solution, tmp_path / "mpc.png")
        labels = _labels_from_last_axis()
    finally:
        plt.close("all")

    assert "Last Raw BnB-QP Trajectory" in labels
    assert "Last Accepted SCP Trajectory" in labels
    assert "Last Planned Trajectory" not in labels
