from pathlib import Path
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BNB_ROOT = ROOT / "bnb"
if str(BNB_ROOT) not in sys.path:
    sys.path.insert(0, str(BNB_ROOT))

import reach_avoid_bnb as rab
from bnb_main import solve as bnb_solve
from bnb_solver import FixedADMMResult, QPStatus
from bnb_structs import Incumbent, ProblemData
from primal_heuristics import generate_primal_heuristic_candidates


def test_round_repair_forces_single_one_when_rounding_is_all_zero():
    candidates = generate_primal_heuristic_candidates(
        np.array([0.07, 0.08, 0.06], dtype=np.float64),
        "round_repair",
    )

    assert len(candidates) == 1
    assert np.isclose(np.sum(candidates[0].branch), 1.0)
    assert int(np.argmax(candidates[0].branch)) == 1


def test_late_topk_only_activates_late_window():
    candidates = generate_primal_heuristic_candidates(
        np.array([0.9, 0.8, 0.1, 0.7, 0.6], dtype=np.float64),
        "late_topk",
        topk_values=(2,),
        late_start=3,
    )

    assert len(candidates) == 1
    assert np.allclose(candidates[0].branch[:3], 0.0)
    assert np.allclose(candidates[0].branch[3:], np.array([1.0, 1.0]))


def test_bnb_solve_can_start_from_existing_incumbent():
    prob = ProblemData(
        Q=np.eye(1),
        q=np.zeros(1),
        A=np.zeros((1, 1)),
        B=np.zeros((1, 1)),
        b=np.zeros(1),
        C=np.zeros((0, 1)),
        D_mat=np.zeros((0, 1)),
        d=np.zeros(0),
        D=1,
    )
    incumbent = Incumbent(obj=1.25, solution=(np.array([0.0]), np.array([1.0])))

    result = bnb_solve(prob, Np=1, Ns=1, max_iter=0, time_limit=1.0, initial_incumbent=incumbent)

    assert result is incumbent
    assert result.obj == 1.25
    assert result.solution is not None


def test_solve_reach_avoid_bnb_does_not_build_primal_heuristic_incumbent(monkeypatch):
    jax.config.update("jax_enable_x64", True)
    cfg = rab.ReachAvoidConfig(
        T=2,
        obs_c=(100.0, 100.0),
        primal_heuristic="topk",
        debug_jsonl_path=None,
    )
    captured = {}

    def fake_build_initial(prob, cfg, debug_jsonl_path=None):
        raise AssertionError("main BnB flow should not run primal heuristic")

    def fake_bnb_solve(prob, **kwargs):
        captured["initial_incumbent"] = kwargs.get("initial_incumbent")
        return Incumbent()

    class FakeAdapter:
        def __init__(self, *args, **kwargs):
            pass

        def solve_fixed_admm(self, lb_w, ub_w, y_init=None, w_init=None):
            x = np.zeros((cfg.T + 1, 5), dtype=np.float64)
            u = np.zeros((cfg.T, 3), dtype=np.float64)
            w = np.zeros((cfg.T + 1, 1), dtype=np.float64)
            y = np.zeros((cfg.T + 1, 1), dtype=np.float64)
            return FixedADMMResult(
                obj=2.5,
                status=int(QPStatus.CONVERGED),
                primal_res=0.0,
                dual_res=0.0,
                branch=np.array([0.0, 1.0], dtype=np.float64),
                x=x,
                u=u,
                v=np.zeros((cfg.T, 5, 3), dtype=np.float64),
                w=w,
                y=y,
                rho=np.array(0.1, dtype=np.float64),
                mu=np.array(0.0, dtype=np.float64),
                converged=True,
                num_iters=5,
            )

    monkeypatch.setattr(rab, "_build_initial_incumbent_from_primal_heuristic", fake_build_initial)
    monkeypatch.setattr(rab, "bnb_solve", fake_bnb_solve)
    monkeypatch.setattr(rab, "SolverAdapter", FakeAdapter)

    solution = rab.solve_reach_avoid_bnb(cfg=cfg, bnb_max_iter=0, time_limit=0.0)

    assert captured["initial_incumbent"] is None
    assert not solution.incumbent_found
    assert solution.branch is None
