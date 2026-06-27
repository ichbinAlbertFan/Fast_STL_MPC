import json
from pathlib import Path
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BNB_ROOT = ROOT / "bnb"
if str(BNB_ROOT) not in sys.path:
    sys.path.insert(0, str(BNB_ROOT))

from bnb_solver import SolverAdapter, _top_constraint_violations
from bnb_main import DebugRecorder
from bnb_structs import ADMMProblemSpec, DebugConfig, ProblemData
from primal_dual_ilqr.admm_tvlqr import ADMMConfig
from reach_avoid_bnb import ReachAvoidConfig, build_reach_avoid_subproblem, convert_to_problem_data


def _make_small_problem(solver_mode: str, debug: DebugConfig | None = None) -> ProblemData:
    T = 3
    nx = 2
    nu = 1
    nc = 1

    admm_A = jnp.tile(jnp.array([[[1.0, 0.1], [0.0, 1.0]]]), (T, 1, 1))
    admm_B = jnp.tile(jnp.array([[[0.0], [0.15]]]), (T, 1, 1))
    admm_c = jnp.concatenate([jnp.array([[-0.25, 0.0]]), jnp.zeros((T, nx))], axis=0)

    q_stage = jnp.array([-0.5, 0.0])
    q_term = jnp.array([-1.0, 0.0])
    admm_Q = jnp.tile(jnp.diag(jnp.array([1.0, 0.1]))[None, :, :], (T + 1, 1, 1))
    admm_q = jnp.tile(q_stage[None, :], (T + 1, 1)).at[T].set(q_term)
    admm_R = jnp.tile(jnp.array([[[0.25]]]), (T, 1, 1))
    admm_r = jnp.zeros((T, nu))
    admm_M = jnp.zeros((T, nx, nu))

    admm_C = jnp.zeros((T + 1, nc, nx))
    admm_D = jnp.zeros((T + 1, nc, nu)).at[:, 0, 0].set(1.0)
    base_lb = jnp.zeros((T + 1, nc))
    base_ub = jnp.ones((T + 1, nc))
    fixing_mask = jnp.ones((T + 1, nc, 1), dtype=bool)

    admm = ADMMProblemSpec(
        Q=np.array(admm_Q),
        q=np.array(admm_q),
        R=np.array(admm_R),
        r=np.array(admm_r),
        M=np.array(admm_M),
        A=np.array(admm_A),
        B=np.array(admm_B),
        c=np.array(admm_c),
        C=np.array(admm_C),
        D=np.array(admm_D),
        base_lb=np.array(base_lb),
        base_ub=np.array(base_ub),
        fixing_mask=np.array(fixing_mask),
        config=ADMMConfig(max_iterations=8, rho_update_frequency=2, eps_abs=1e-4, eps_rel=1e-4, rho_max=1e6),
        rho0=1.0,
        solver_mode=solver_mode,
    )

    return ProblemData(
        Q=np.eye(nx),
        q=np.zeros(nx),
        A=np.zeros((1, nx)),
        B=np.zeros((1, 1)),
        b=np.zeros(1),
        C=np.zeros((0, nx)),
        D_mat=np.zeros((0, 1)),
        d=np.zeros(0),
        D=1,
        admm=admm,
        debug=debug,
    )


def test_solve_batch_dispatches_by_solver_mode():
    jax.config.update("jax_enable_x64", True)
    lb = np.zeros((1, 4, 1), dtype=np.float64)
    ub = np.ones((1, 4, 1), dtype=np.float64)
    mask = np.array([True], dtype=bool)

    for mode in ("hybrid", "fixed", "adaptive"):
        adapter = SolverAdapter(_make_small_problem(mode), batch_size=1)
        calls = {"fixed_batch": 0, "adaptive_batch": 0}

        fixed_impl = adapter._solve_admm_batch
        adaptive_impl = adapter._solve_adaptive_batch

        def fixed_wrapper(*args, **kwargs):
            calls["fixed_batch"] += 1
            return fixed_impl(*args, **kwargs)

        def adaptive_wrapper(*args, **kwargs):
            calls["adaptive_batch"] += 1
            return adaptive_impl(*args, **kwargs)

        adapter._solve_admm_batch = fixed_wrapper
        adapter._solve_adaptive_batch = adaptive_wrapper
        adapter.solve_batch(lb, ub, mask)

        if mode == "adaptive":
            assert calls["adaptive_batch"] == 1
            assert calls["fixed_batch"] == 0
        else:
            assert calls["fixed_batch"] == 1
            assert calls["adaptive_batch"] == 0


def test_adaptive_solve_batch_uses_batched_kernel_not_serial_loop():
    jax.config.update("jax_enable_x64", True)
    adapter = SolverAdapter(_make_small_problem("adaptive"), batch_size=1)
    lb = np.zeros((1, 4, 1), dtype=np.float64)
    ub = np.ones((1, 4, 1), dtype=np.float64)
    mask = np.array([True], dtype=bool)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("serial adaptive path should not be used in solve_batch")

    adapter._run_one_adaptive_admm = fail_if_called
    adapter.solve_batch(lb, ub, mask)


def test_solve_fixed_admm_dispatches_by_solver_mode():
    jax.config.update("jax_enable_x64", True)

    for mode, expected in (("fixed", "fixed"), ("hybrid", "adaptive"), ("adaptive", "adaptive")):
        adapter = SolverAdapter(_make_small_problem(mode), batch_size=1)
        lb = np.array(adapter.prob.admm.base_lb, copy=True)
        ub = np.array(adapter.prob.admm.base_ub, copy=True)
        calls = {"fixed": 0, "adaptive": 0}

        fixed_impl = adapter._run_one_fixed_admm
        adaptive_impl = adapter._run_one_adaptive_admm

        def fixed_wrapper(*args, **kwargs):
            calls["fixed"] += 1
            return fixed_impl(*args, **kwargs)

        def adaptive_wrapper(*args, **kwargs):
            calls["adaptive"] += 1
            return adaptive_impl(*args, **kwargs)

        adapter._run_one_fixed_admm = fixed_wrapper
        adapter._run_one_adaptive_admm = adaptive_wrapper
        adapter.solve_fixed_admm(lb, ub)

        if expected == "fixed":
            assert calls["fixed"] == 1
            assert calls["adaptive"] == 0
        else:
            assert calls["fixed"] == 0
            assert calls["adaptive"] == 1


def test_reach_avoid_problem_data_exposes_solver_mode_and_rho_updates():
    jax.config.update("jax_enable_x64", True)
    cfg = ReachAvoidConfig(T=4)
    x0 = np.zeros((5,), dtype=np.float64)
    model_data = build_reach_avoid_subproblem(x0, cfg)
    prob = convert_to_problem_data(
        model_data,
        cfg=cfg,
        rho0=0.3,
        max_iterations=25,
        rho_update_frequency=7,
        admm_solver_mode="fixed",
    )

    assert prob.admm.solver_mode == "fixed"
    assert prob.admm.rho0 == 0.3
    assert prob.admm.config.rho_update_frequency == 7
    assert prob.admm.config.max_iterations == 25


def test_reach_avoid_problem_data_exposes_snapshot_debug_config():
    jax.config.update("jax_enable_x64", True)
    cfg = ReachAvoidConfig(
        T=4,
        debug_snapshot_max_per_solve=2,
        debug_snapshot_min_violation=0.05,
        debug_snapshot_slot_filters=("obstacle_halfspace", "bnb_logic_fixing"),
    )
    x0 = np.zeros((5,), dtype=np.float64)
    model_data = build_reach_avoid_subproblem(x0, cfg)
    prob = convert_to_problem_data(model_data, cfg=cfg)

    assert prob.debug is not None
    assert prob.debug.snapshot_max_per_solve == 2
    assert prob.debug.snapshot_min_violation == 0.05
    assert prob.debug.snapshot_slot_filters == ("obstacle_halfspace", "bnb_logic_fixing")


def test_solver_profile_exposes_timing_breakdown():
    jax.config.update("jax_enable_x64", True)
    adapter = SolverAdapter(_make_small_problem("fixed"), batch_size=1)
    lb = np.zeros((1, 4, 1), dtype=np.float64)
    ub = np.ones((1, 4, 1), dtype=np.float64)
    mask = np.array([True], dtype=bool)

    adapter.solve_batch(lb, ub, mask)
    profile = adapter.last_profile

    assert profile is not None
    assert profile.solver_mode == "fixed"
    assert profile.solve_call_index >= 1
    assert profile.compile_and_run_s >= 0.0
    assert profile.input_prep_s >= 0.0
    assert profile.core_solve_s >= 0.0
    assert profile.postprocess_s >= 0.0
    assert profile.debug_emit_s >= 0.0
    assert profile.mean_core_s_per_active_node >= 0.0


def test_snapshot_debug_export_writes_full_node_payload():
    jax.config.update("jax_enable_x64", True)
    with tempfile.TemporaryDirectory() as tmpdir:
        jsonl_path = Path(tmpdir) / "debug.jsonl"
        debug = DebugConfig(
            jsonl_path=str(jsonl_path),
            snapshot_max_per_solve=1,
            snapshot_min_violation=0.0,
        )
        adapter = SolverAdapter(
            _make_small_problem("adaptive", debug=debug),
            batch_size=1,
            debug_recorder=DebugRecorder(debug),
        )
        lb = np.zeros((1, 4, 1), dtype=np.float64)
        ub = np.ones((1, 4, 1), dtype=np.float64)
        mask = np.array([True], dtype=bool)

        adapter.solve_batch(lb, ub, mask)

        records = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        snapshots = [record for record in records if record.get("event") == "admm_node_snapshot"]
        assert len(snapshots) == 1
        snapshot = snapshots[0]
        assert snapshot["batch_index"] == 0
        assert "rho_final" in snapshot
        assert "objective_breakdown" in snapshot
        assert "x_traj" in snapshot
        assert "u_traj" in snapshot
        assert "w_traj" in snapshot
        assert "y_traj" in snapshot
        assert "z_traj" in snapshot
        assert "lower_violation_traj" in snapshot
        assert "upper_violation_traj" in snapshot
        assert "max_violation_per_stage" in snapshot


def test_top_constraint_violations_exports_slot_and_bounds():
    prob = _make_small_problem("fixed")
    x = np.zeros((4, 2), dtype=np.float64)
    u = np.full((3, 1), 2.0, dtype=np.float64)
    lb = np.zeros((4, 1), dtype=np.float64)
    ub = np.ones((4, 1), dtype=np.float64)

    details = _top_constraint_violations(prob, x, u, lb, ub, top_k=2)

    assert len(details) == 2
    assert details[0]["slot"].startswith("t=")
    assert details[0]["ub"] == 1.0
    assert details[0]["violation"] > 0.0
