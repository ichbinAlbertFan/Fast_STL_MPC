from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parent
ORDER_TRACE_PATH = ROOT / "example_outputs" / "ordered_reach_avoid" / "bnb_order_trace.jsonl"
BNB_ROOT = ROOT / "bnb"
if str(BNB_ROOT) not in sys.path:
    sys.path.insert(0, str(BNB_ROOT))

from bnb_main import solve as bnb_solve
from bnb_solver import FixedADMMResult, QPStatus, SolverAdapter
from bnb_structs import ADMMProblemSpec, DebugConfig, ProblemData
from primal_dual_ilqr.admm_tvlqr import ADMMConfig


@dataclass
class OrderedReachAvoidConfig:
    T: int = 40
    dt: float = 0.25
    v_max: float = 2.5
    a_max: float = 1.8
    initial_pos: Tuple[float, float] = (-4.0, 0.0)
    initial_vel: Tuple[float, float] = (0.0, 0.0)
    target1_pos: Tuple[float, float] = (-0.5, 2.2)
    target2_pos: Tuple[float, float] = (4.0, 0.0)
    target1_tol: float = 0.25
    target2_tol: float = 0.25
    obs_c: Tuple[float, float] = (0.0, 0.2)
    obs_r: float = 0.9
    obs_clearance: float = 0.2
    nominal_obs_pad: float = 0.05
    obstacle_eps: float = 1e-6
    big_m: float = 8.0
    q_vel: float = 0.05
    r_acc: float = 0.05
    r_logic: float = 1e-4
    terminal_scale: float = 25.0
    trust_weight_pos: float = 0.2
    trust_weight_vel: float = 0.05
    trust_weight_logic: float = 0.0
    admm_eps_abs: float = 1e-4
    admm_eps_rel: float = 1e-4


@dataclass
class OrderedReachAvoidSolution:
    cfg: OrderedReachAvoidConfig
    x0: np.ndarray
    branch: np.ndarray
    initial_x_traj: np.ndarray
    x_traj: np.ndarray
    u_traj: np.ndarray
    objective: float
    admm_status: str
    admm_num_iters: int


@dataclass
class OrderedReachAvoidSCPSolution:
    cfg: OrderedReachAvoidConfig
    x0: np.ndarray
    nominal_history: List[np.ndarray]
    iteration_solutions: List[OrderedReachAvoidSolution]
    final_solution: OrderedReachAvoidSolution
    converged: bool


@dataclass
class OrderedReachAvoidMPCSolution:
    cfg: OrderedReachAvoidConfig
    x0: np.ndarray
    executed_x_traj: np.ndarray
    executed_u_traj: np.ndarray
    scp_solutions: List[OrderedReachAvoidSCPSolution]
    completed_target1: bool
    completed_target2: bool


def reset_order_trace() -> Path:
    ORDER_TRACE_PATH.write_text("", encoding="utf-8")
    return ORDER_TRACE_PATH


def _json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    return value


def _append_order_trace(event: str, payload: dict) -> None:
    ORDER_TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": time.time(), "event": event, **_json_ready(payload)}
    with ORDER_TRACE_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, allow_nan=True) + "\n")


def _default_ordered_x0(cfg: OrderedReachAvoidConfig) -> np.ndarray:
    return np.array(
        [
            cfg.initial_pos[0],
            cfg.initial_pos[1],
            cfg.initial_vel[0],
            cfg.initial_vel[1],
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )


def build_ordered_dynamics(cfg: OrderedReachAvoidConfig):
    dt = cfg.dt
    A = jnp.array(
        [
            [1.0, 0.0, dt, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, dt, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=jnp.float64,
    )
    B = jnp.array(
        [
            [0.5 * dt**2, 0.0, 0.0, 0.0],
            [0.0, 0.5 * dt**2, 0.0, 0.0],
            [dt, 0.0, 0.0, 0.0],
            [0.0, dt, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=jnp.float64,
    )
    return A, B


def _resample_polyline(points: np.ndarray, count: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    seg = points[1:] - points[:-1]
    lens = np.linalg.norm(seg, axis=1)
    keep = np.concatenate([[True], lens > 1e-12])
    points = points[keep]
    seg = points[1:] - points[:-1]
    lens = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    if cum[-1] <= 1e-12:
        return np.repeat(points[:1], count, axis=0)

    sample_s = np.linspace(0.0, cum[-1], count)
    out = np.zeros((count, 2), dtype=np.float64)
    for i, s in enumerate(sample_s):
        idx = min(np.searchsorted(cum, s, side="right") - 1, len(lens) - 1)
        alpha = (s - cum[idx]) / max(lens[idx], 1e-12)
        out[i] = (1.0 - alpha) * points[idx] + alpha * points[idx + 1]
    return out


def make_ordered_nominal_path(
    x0: np.ndarray,
    cfg: OrderedReachAvoidConfig,
    points_per_arc: int = 12,
) -> np.ndarray:
    """Seed trajectory: avoid the obstacle from below and go directly to target 2."""
    waypoints = np.asarray(
        [
            x0[:2],
            (-1.5, -1.3),
            (1.5, -1.3),
            cfg.target2_pos,
        ],
        dtype=np.float64,
    )
    p = _resample_polyline(waypoints, cfg.T + 1)
    v = np.zeros((cfg.T + 1, 2), dtype=np.float64)
    v[:-1] = (p[1:] - p[:-1]) / cfg.dt
    s = np.zeros((cfg.T + 1, 2), dtype=np.float64)
    x_nom = np.concatenate([p, v, s], axis=1)
    x_nom[0] = np.asarray(x0, dtype=np.float64)
    return sanitize_ordered_nominal_trajectory(x_nom, cfg)


def make_ordered_obstacle_reference_path(x0: np.ndarray, cfg: OrderedReachAvoidConfig) -> np.ndarray:
    waypoints = np.asarray(
        [
            x0[:2],
            cfg.target1_pos,
            cfg.target2_pos,
        ],
        dtype=np.float64,
    )
    p = _resample_polyline(waypoints, cfg.T + 1)
    v = np.zeros((cfg.T + 1, 2), dtype=np.float64)
    v[:-1] = (p[1:] - p[:-1]) / cfg.dt
    s = np.zeros((cfg.T + 1, 2), dtype=np.float64)
    x_ref = np.concatenate([p, v, s], axis=1)
    x_ref[0] = np.asarray(x0, dtype=np.float64)
    return sanitize_ordered_nominal_trajectory(x_ref, cfg)


def _project_outside_one_obstacle(
    p: np.ndarray,
    center: np.ndarray,
    min_dist: float,
    fallback: np.ndarray,
    eps: float,
) -> np.ndarray:
    diff = p - center[None, :]
    dist = np.linalg.norm(diff, axis=1)
    normals = diff / np.maximum(dist, eps)[:, None]
    fallback_unit = fallback / max(np.linalg.norm(fallback), eps)
    normals[dist <= eps] = fallback_unit
    return center[None, :] + np.maximum(dist, min_dist)[:, None] * normals


def sanitize_ordered_nominal_trajectory(x_bar: np.ndarray, cfg: OrderedReachAvoidConfig) -> np.ndarray:
    x_safe = np.asarray(x_bar, dtype=np.float64).copy()
    target2 = np.asarray(cfg.target2_pos, dtype=np.float64)
    for _ in range(3):
        center = np.asarray(cfg.obs_c, dtype=np.float64)
        fallback = target2 - center
        min_dist = cfg.obs_r + cfg.obs_clearance + cfg.nominal_obs_pad
        x_safe[:, :2] = _project_outside_one_obstacle(
            x_safe[:, :2],
            center,
            min_dist,
            fallback,
            cfg.obstacle_eps,
        )
    x_safe[:, 2:4] = 0.0
    x_safe[:-1, 2:4] = (x_safe[1:, :2] - x_safe[:-1, :2]) / cfg.dt
    return x_safe


def compute_ordered_obstacle_halfspaces(p_bar: np.ndarray, cfg: OrderedReachAvoidConfig):
    p_bar = np.asarray(p_bar, dtype=np.float64)
    center = np.asarray(cfg.obs_c, dtype=np.float64)
    diff = p_bar - center[None, :]
    dist = np.linalg.norm(diff, axis=1)
    normals = diff / np.maximum(dist, cfg.obstacle_eps)[:, None]
    fallback = np.asarray(cfg.target2_pos, dtype=np.float64) - center
    fallback = fallback / max(np.linalg.norm(fallback), cfg.obstacle_eps)
    normals[dist <= cfg.obstacle_eps] = fallback
    r_safe = cfg.obs_r + cfg.obs_clearance

    g = np.zeros((cfg.T + 1, 1, 6), dtype=np.float64)
    g[:, 0, 0] = -normals[:, 0]
    g[:, 0, 1] = -normals[:, 1]
    h = -(np.sum(normals * center[None, :], axis=1) + r_safe)
    return g, h[:, None], normals[:, None, :]


def _target_rows(target: np.ndarray, tol: float, M: float, logic_control_idx: int):
    rows_g = []
    rows_w = []
    rows_h = []
    g0 = np.zeros((6,), dtype=np.float64)
    w0 = np.zeros((4,), dtype=np.float64)
    for state_idx, sign, bound in [
        (0, 1.0, target[0] + tol + M),
        (0, -1.0, -target[0] + tol + M),
        (1, 1.0, target[1] + tol + M),
        (1, -1.0, -target[1] + tol + M),
    ]:
        rows_g.append(g0.copy())
        rows_g[-1][state_idx] = sign
        rows_w.append(w0.copy())
        rows_w[-1][logic_control_idx] = M
        rows_h.append(bound)
    return rows_g, rows_w, rows_h


def build_ordered_stage_inequalities(x_bar: np.ndarray, cfg: OrderedReachAvoidConfig):
    T = cfg.T
    G_obs_full, h_obs_full, normals = compute_ordered_obstacle_halfspaces(x_bar[:, :2], cfg)
    target1 = np.asarray(cfg.target1_pos, dtype=np.float64)
    target2 = np.asarray(cfg.target2_pos, dtype=np.float64)

    G_list, W_list, h_list = [], [], []
    for t in range(T):
        rows_G, rows_W, rows_h = [], [], []
        z6 = np.zeros((6,), dtype=np.float64)
        z4 = np.zeros((4,), dtype=np.float64)

        for idx in [2, 3]:
            for sign in [1.0, -1.0]:
                g = z6.copy()
                g[idx] = sign
                rows_G.append(g)
                rows_W.append(z4.copy())
                rows_h.append(cfg.v_max)

        for idx in [0, 1]:
            for sign in [1.0, -1.0]:
                w = z4.copy()
                w[idx] = sign
                rows_G.append(z6.copy())
                rows_W.append(w)
                rows_h.append(cfg.a_max)

        for idx in [2, 3]:
            w_upper = z4.copy()
            w_upper[idx] = 1.0
            w_lower = z4.copy()
            w_lower[idx] = -1.0
            rows_G.extend([z6.copy(), z6.copy()])
            rows_W.extend([w_upper, w_lower])
            rows_h.extend([1.0, 0.0])

        g, w, h = _target_rows(target1, cfg.target1_tol, cfg.big_m, logic_control_idx=2)
        rows_G.extend(g)
        rows_W.extend(w)
        rows_h.extend(h)
        g, w, h = _target_rows(target2, cfg.target2_tol, cfg.big_m, logic_control_idx=3)
        rows_G.extend(g)
        rows_W.extend(w)
        rows_h.extend(h)

        order_g = z6.copy()
        order_g[4] = -1.0
        order_w = z4.copy()
        order_w[3] = 1.0
        rows_G.append(order_g)
        rows_W.append(order_w)
        rows_h.append(0.0)

        for obs_idx in range(1):
            rows_G.append(G_obs_full[t, obs_idx])
            rows_W.append(z4.copy())
            rows_h.append(h_obs_full[t, obs_idx])

        G_list.append(np.stack(rows_G, axis=0))
        W_list.append(np.stack(rows_W, axis=0))
        h_list.append(np.asarray(rows_h, dtype=np.float64))

    G_T = G_obs_full[T]
    h_T = h_obs_full[T]
    return (
        jnp.asarray(np.stack(G_list, axis=0), dtype=jnp.float64),
        jnp.asarray(np.stack(W_list, axis=0), dtype=jnp.float64),
        jnp.asarray(np.stack(h_list, axis=0), dtype=jnp.float64),
        jnp.asarray(G_T, dtype=jnp.float64),
        jnp.asarray(h_T, dtype=jnp.float64),
        jnp.asarray(normals, dtype=jnp.float64),
    )


def build_ordered_costs(
    cfg: OrderedReachAvoidConfig,
    objective_target_pos: Optional[Tuple[float, float]] = None,
):
    T = cfg.T
    target = cfg.target2_pos if objective_target_pos is None else objective_target_pos
    x_ref = jnp.array([target[0], target[1], 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    Q_stage = jnp.diag(
        jnp.array(
            [
                cfg.trust_weight_pos,
                cfg.trust_weight_pos,
                cfg.q_vel,
                cfg.q_vel,
                cfg.trust_weight_logic,
                cfg.trust_weight_logic,
            ],
            dtype=jnp.float64,
        )
    )
    R_stage = jnp.diag(jnp.array([cfg.r_acc, cfg.r_acc, cfg.r_logic, cfg.r_logic], dtype=jnp.float64))
    q = jnp.tile((-Q_stage @ x_ref)[None, :], (T, 1))
    r = jnp.zeros((T, 4), dtype=jnp.float64)
    P_term = cfg.terminal_scale * Q_stage
    q_T = -P_term @ x_ref
    Q = jnp.tile(Q_stage[None, :, :], (T, 1, 1))
    R = jnp.tile(R_stage[None, :, :], (T, 1, 1))
    return Q, q, R, r, P_term, q_T


def build_ordered_reach_avoid_subproblem(
    x0: np.ndarray,
    cfg: OrderedReachAvoidConfig,
    x_bar: Optional[np.ndarray] = None,
    obstacle_x_bar: Optional[np.ndarray] = None,
    objective_target_pos: Optional[Tuple[float, float]] = None,
    require_terminal_s1: bool = True,
    require_terminal_s2: bool = True,
):
    x0 = jnp.asarray(x0, dtype=jnp.float64)
    if x_bar is None:
        x_bar_np = make_ordered_nominal_path(np.asarray(x0), cfg)
    else:
        x_bar_np = sanitize_ordered_nominal_trajectory(np.asarray(x_bar, dtype=np.float64), cfg)
        x_bar_np[0] = np.asarray(x0, dtype=np.float64)
    if obstacle_x_bar is None:
        obstacle_x_bar_np = x_bar_np
    else:
        obstacle_x_bar_np = sanitize_ordered_nominal_trajectory(np.asarray(obstacle_x_bar, dtype=np.float64), cfg)
        obstacle_x_bar_np[0] = np.asarray(x0, dtype=np.float64)
    x_bar_jnp = jnp.asarray(x_bar_np, dtype=jnp.float64)

    A, B = build_ordered_dynamics(cfg)
    Q, q, R, r, P_term, q_T = build_ordered_costs(cfg, objective_target_pos=objective_target_pos)
    G, W, h, G_T, h_T, normals = build_ordered_stage_inequalities(obstacle_x_bar_np, cfg)
    logic_rows = []
    logic_h = []
    if require_terminal_s1:
        row = np.zeros((6,), dtype=np.float64)
        row[4] = -1.0
        logic_rows.append(row)
        logic_h.append(-1.0)
    if require_terminal_s2:
        row = np.zeros((6,), dtype=np.float64)
        row[5] = -1.0
        logic_rows.append(row)
        logic_h.append(-1.0)
    if logic_rows:
        Glogic_T = jnp.asarray(np.stack(logic_rows, axis=0), dtype=jnp.float64)
        hlogic_T = jnp.asarray(np.asarray(logic_h, dtype=np.float64), dtype=jnp.float64)
    else:
        Glogic_T = jnp.zeros((0, 6), dtype=jnp.float64)
        hlogic_T = jnp.zeros((0,), dtype=jnp.float64)

    return {
        "T": jnp.array(cfg.T),
        "A": A,
        "B": B,
        "x0": x0,
        "Q": Q,
        "q": q,
        "R": R,
        "r": r,
        "P_term": P_term,
        "q_T": q_T,
        "G": G,
        "W": W,
        "h": h,
        "G_T": G_T,
        "h_T": h_T,
        "Glogic_T": Glogic_T,
        "hlogic_T": hlogic_T,
        "x_bar": x_bar_jnp,
        "obstacle_x_bar": jnp.asarray(obstacle_x_bar_np, dtype=jnp.float64),
        "obs_normals": normals,
        "constraint_labels": build_ordered_constraint_labels(
            require_terminal_s1=require_terminal_s1,
            require_terminal_s2=require_terminal_s2,
        ),
    }


def build_ordered_constraint_labels(
    require_terminal_s1: bool = True,
    require_terminal_s2: bool = True,
) -> Tuple[str, ...]:
    labels = [
        "vx_upper",
        "vx_lower",
        "vy_upper",
        "vy_lower",
        "ax_upper",
        "ax_lower",
        "ay_upper",
        "ay_lower",
        "b1_upper",
        "b1_lower",
        "b2_upper",
        "b2_lower",
        "target1_x_upper_bigm",
        "target1_x_lower_bigm",
        "target1_y_upper_bigm",
        "target1_y_lower_bigm",
        "target2_x_upper_bigm",
        "target2_x_lower_bigm",
        "target2_y_upper_bigm",
        "target2_y_lower_bigm",
        "ordered_b2_after_s1",
        "obstacle_halfspace",
        "bnb_b1_fixing",
        "bnb_b2_fixing",
        "terminal_obstacle_halfspace",
    ]
    if require_terminal_s1:
        labels.append("terminal_s1_ge_1")
    if require_terminal_s2:
        labels.append("terminal_s2_ge_1")
    return tuple(labels)


def convert_ordered_to_problem_data(
    model_data,
    cfg: OrderedReachAvoidConfig,
    rho0: float = 0.1,
    max_iterations: int = 800,
    rho_update_frequency: int = 10_000,
    admm_solver_mode: str = "hybrid",
) -> ProblemData:
    T = int(model_data["T"])
    A = np.asarray(model_data["A"])
    B = np.asarray(model_data["B"])
    Q_stage = np.asarray(model_data["Q"])
    R_stage = np.asarray(model_data["R"])
    P_term = np.asarray(model_data["P_term"])
    q_stage = np.asarray(model_data["q"])
    q_T = np.asarray(model_data["q_T"])
    r_stage = np.asarray(model_data["r"])
    x0 = np.asarray(model_data["x0"])
    G = np.asarray(model_data["G"])
    W = np.asarray(model_data["W"])
    h = np.asarray(model_data["h"])
    G_T = np.asarray(model_data["G_T"])
    h_T = np.asarray(model_data["h_T"])
    Glogic_T = np.asarray(model_data["Glogic_T"])
    hlogic_T = np.asarray(model_data["hlogic_T"])

    nx = A.shape[0]
    nu = B.shape[1]
    stage_ineq = G.shape[1]
    logic_row = stage_ineq
    terminal_start = stage_ineq + 2
    term_ineq = G_T.shape[0] + Glogic_T.shape[0]
    nc = stage_ineq + 2 + term_ineq
    D_bin = 2 * T

    A_tv = np.broadcast_to(A[None, :, :], (T, nx, nx)).copy()
    B_tv = np.broadcast_to(B[None, :, :], (T, nx, nu)).copy()
    Q_tv = np.zeros((T + 1, nx, nx), dtype=np.float64)
    Q_tv[:-1] = Q_stage
    Q_tv[-1] = P_term
    q_tv = np.zeros((T + 1, nx), dtype=np.float64)
    q_tv[:-1] = q_stage
    q_tv[-1] = q_T
    R_tv = R_stage.copy()
    r_tv = r_stage.copy()
    M_tv = np.zeros((T, nx, nu), dtype=np.float64)
    c_tv = np.zeros((T + 1, nx), dtype=np.float64)
    c_tv[0] = x0

    C_tv = np.zeros((T + 1, nc, nx), dtype=np.float64)
    D_tv = np.zeros((T + 1, nc, nu), dtype=np.float64)
    base_lb = np.full((T + 1, nc), -np.inf, dtype=np.float64)
    base_ub = np.full((T + 1, nc), np.inf, dtype=np.float64)
    fixing_mask = np.zeros((T + 1, nc, D_bin), dtype=bool)

    for t in range(T):
        C_tv[t, :stage_ineq, :] = G[t]
        D_tv[t, :stage_ineq, :] = W[t]
        base_ub[t, :stage_ineq] = h[t]

        D_tv[t, logic_row, 2] = 1.0
        base_lb[t, logic_row] = 0.0
        base_ub[t, logic_row] = 1.0
        fixing_mask[t, logic_row, t] = True

        D_tv[t, logic_row + 1, 3] = 1.0
        base_lb[t, logic_row + 1] = 0.0
        base_ub[t, logic_row + 1] = 1.0
        fixing_mask[t, logic_row + 1, T + t] = True

    cursor = terminal_start
    C_tv[T, cursor : cursor + G_T.shape[0], :] = G_T
    base_ub[T, cursor : cursor + G_T.shape[0]] = h_T
    cursor += G_T.shape[0]
    C_tv[T, cursor : cursor + Glogic_T.shape[0], :] = Glogic_T
    base_ub[T, cursor : cursor + Glogic_T.shape[0]] = hlogic_T

    admm = ADMMProblemSpec(
        Q=Q_tv,
        q=q_tv,
        R=R_tv,
        r=r_tv,
        M=M_tv,
        A=A_tv,
        B=B_tv,
        c=c_tv,
        C=C_tv,
        D=D_tv,
        base_lb=base_lb,
        base_ub=base_ub,
        fixing_mask=fixing_mask,
        constraint_labels=tuple(model_data.get("constraint_labels", build_ordered_constraint_labels())),
        config=ADMMConfig(
            max_iterations=max_iterations,
            rho_update_frequency=rho_update_frequency,
            eps_abs=cfg.admm_eps_abs,
            eps_rel=cfg.admm_eps_rel,
            rho_max=1e6,
        ),
        rho0=rho0,
        solver_mode=admm_solver_mode,
    )
    return ProblemData(
        Q=np.eye(nx),
        q=np.zeros(nx),
        A=np.zeros((1, nx)),
        B=np.zeros((1, D_bin)),
        b=np.zeros(1),
        C=np.zeros((0, nx)),
        D_mat=np.zeros((0, D_bin)),
        d=np.zeros(0),
        D=D_bin,
        admm=admm,
        debug=DebugConfig(verbosity="summary", jsonl_path=str(ORDER_TRACE_PATH)),
    )


def make_ordered_witness_branch(
    T: int,
    target1_time: Optional[int],
    target2_time: Optional[int],
) -> np.ndarray:
    if target1_time is not None and not (0 <= target1_time < T):
        raise ValueError("target1_time must satisfy 0 <= target1_time < T")
    if target2_time is not None and not (0 <= target2_time < T):
        raise ValueError("target2_time must satisfy 0 <= target2_time < T")
    if target1_time is not None and target2_time is not None and not (target1_time < target2_time):
        raise ValueError("witness times must satisfy target1_time < target2_time")
    branch = np.zeros((2 * T,), dtype=np.float64)
    if target1_time is not None:
        branch[target1_time] = 1.0
    if target2_time is not None:
        branch[T + target2_time] = 1.0
    return branch


def fixed_bounds_from_ordered_branch(prob: ProblemData, branch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lb = np.array(prob.admm.base_lb, copy=True)
    ub = np.array(prob.admm.base_ub, copy=True)
    rounded = np.rint(np.asarray(branch, dtype=np.float64)).astype(np.int8)
    fixing_mask = np.asarray(prob.admm.fixing_mask, dtype=bool)
    for k, val in enumerate(rounded):
        slot_mask = fixing_mask[:, :, k]
        lb[slot_mask] = val
        ub[slot_mask] = val
    return lb, ub


def _logic_done(value: float, tol: float = 2e-3) -> bool:
    return bool(float(value) >= 1.0 - tol)


def _canonicalize_ordered_state(x: np.ndarray, tol: float = 2e-3) -> np.ndarray:
    out = np.asarray(x, dtype=np.float64).copy()
    for idx in [4, 5]:
        if out[idx] >= 1.0 - tol:
            out[idx] = 1.0
        elif abs(out[idx]) <= tol:
            out[idx] = 0.0
    return out


def _shift_ordered_nominal_for_mpc(x0_next: np.ndarray, planned_x: np.ndarray) -> np.ndarray:
    shifted = np.concatenate([np.asarray(planned_x)[1:], np.asarray(planned_x)[-1:]], axis=0)
    shifted[0] = np.asarray(x0_next, dtype=np.float64)
    return shifted


def _pending_witness_times(
    x0: np.ndarray,
    cfg: OrderedReachAvoidConfig,
    target1_time: int,
    target2_time: int,
    elapsed_steps: int = 0,
) -> tuple[Optional[int], Optional[int]]:
    s1_done = _logic_done(np.asarray(x0)[4])
    s2_done = _logic_done(np.asarray(x0)[5])

    current = np.asarray(x0, dtype=np.float64)
    in_target1 = first_target_hit_time(current[None, :], cfg.target1_pos, cfg.target1_tol, atol=2e-3) == 0
    in_target2 = first_target_hit_time(current[None, :], cfg.target2_pos, cfg.target2_tol, atol=2e-3) == 0

    t1 = None if s1_done else (0 if in_target1 else int(np.clip(target1_time, 0, cfg.T - 2)))
    if s2_done:
        t2 = None
    elif s1_done and in_target2:
        t2 = 0
    else:
        t2 = int(np.clip(target2_time, 0, cfg.T - 1))
    if t1 is not None and t2 is not None and t2 <= t1:
        t2 = min(cfg.T - 1, t1 + 1)
    return t1, t2


def solve_ordered_reach_avoid_fixed_witness(
    cfg: Optional[OrderedReachAvoidConfig] = None,
    x0: Optional[np.ndarray] = None,
    target1_time: Optional[int] = 20,
    target2_time: Optional[int] = 34,
    x_bar: Optional[np.ndarray] = None,
    obstacle_x_bar: Optional[np.ndarray] = None,
    objective_target_pos: Optional[Tuple[float, float]] = None,
    require_terminal_s1: bool = True,
    require_terminal_s2: bool = True,
    rho0: float = 0.1,
    admm_max_iterations: int = 1200,
    rho_update_frequency: int = 10_000,
    admm_solver_mode: str = "hybrid",
    trace_context: str = "single",
) -> OrderedReachAvoidSolution:
    cfg = OrderedReachAvoidConfig() if cfg is None else cfg
    if x0 is None:
        x0 = _default_ordered_x0(cfg)
    else:
        x0 = np.asarray(x0, dtype=np.float64)
    x0 = _canonicalize_ordered_state(x0)

    if target1_time is None and require_terminal_s1 and not _logic_done(x0[4]):
        raise ValueError("target1_time can be None only after s1 is complete in x0")
    if target2_time is None and require_terminal_s2 and not _logic_done(x0[5]):
        raise ValueError("target2_time can be None only after s2 is complete in x0")
    if obstacle_x_bar is None and require_terminal_s1:
        obstacle_x_bar = make_ordered_obstacle_reference_path(x0, cfg)

    model_data = build_ordered_reach_avoid_subproblem(
        x0,
        cfg,
        x_bar=x_bar,
        obstacle_x_bar=obstacle_x_bar,
        objective_target_pos=objective_target_pos,
        require_terminal_s1=require_terminal_s1,
        require_terminal_s2=require_terminal_s2,
    )
    x_bar_np = np.asarray(model_data["x_bar"], dtype=np.float64)
    _append_order_trace(
        "ordered_model",
        {
            "context": trace_context,
            "T": cfg.T,
            "dt": cfg.dt,
            "x0": x0,
            "target1_pos": cfg.target1_pos,
            "target2_pos": cfg.target2_pos,
            "target1_tol": cfg.target1_tol,
            "target2_tol": cfg.target2_tol,
            "obs_c": cfg.obs_c,
            "obs_r": cfg.obs_r,
            "obs_clearance": cfg.obs_clearance,
            "target1_time": target1_time,
            "target2_time": target2_time,
            "require_terminal_s1": require_terminal_s1,
            "require_terminal_s2": require_terminal_s2,
            "objective_target_pos": cfg.target2_pos if objective_target_pos is None else objective_target_pos,
            "nominal_target1_hit_time": first_target_hit_time(x_bar_np, cfg.target1_pos, cfg.target1_tol),
            "nominal_target2_hit_time": first_target_hit_time(x_bar_np, cfg.target2_pos, cfg.target2_tol),
            "nominal_min_obstacle_distances": ordered_obstacle_distances(x_bar_np, cfg).min(axis=0),
        },
    )
    prob = convert_ordered_to_problem_data(
        model_data,
        cfg=cfg,
        rho0=rho0,
        max_iterations=admm_max_iterations,
        rho_update_frequency=rho_update_frequency,
        admm_solver_mode=admm_solver_mode,
    )
    branch = make_ordered_witness_branch(cfg.T, target1_time, target2_time)
    fixed_lb, fixed_ub = fixed_bounds_from_ordered_branch(prob, branch)
    full: FixedADMMResult = SolverAdapter(prob, batch_size=1).solve_fixed_admm(fixed_lb, fixed_ub)
    x_full = np.asarray(full.x, dtype=np.float64)
    _append_order_trace(
        "ordered_solve",
        {
            "context": trace_context,
            "status": QPStatus(full.status).name,
            "objective": float(full.obj),
            "admm_num_iters": int(full.num_iters),
            "target1_hit_time": first_target_hit_time(x_full, cfg.target1_pos, cfg.target1_tol, atol=2e-3),
            "target2_hit_time": first_target_hit_time(x_full, cfg.target2_pos, cfg.target2_tol, atol=2e-3),
            "min_obstacle_distances": ordered_obstacle_distances(x_full, cfg).min(axis=0),
            "terminal_state": x_full[-1],
            "branch": branch,
        },
    )

    return OrderedReachAvoidSolution(
        cfg=cfg,
        x0=x0,
        branch=branch,
        initial_x_traj=np.asarray(model_data["x_bar"], dtype=np.float64),
        x_traj=np.asarray(full.x, dtype=np.float64),
        u_traj=np.asarray(full.u, dtype=np.float64),
        objective=float(full.obj),
        admm_status=QPStatus(full.status).name,
        admm_num_iters=int(full.num_iters),
    )


def solve_ordered_reach_avoid_bnb(
    cfg: Optional[OrderedReachAvoidConfig] = None,
    x0: Optional[np.ndarray] = None,
    x_bar: Optional[np.ndarray] = None,
    obstacle_x_bar: Optional[np.ndarray] = None,
    objective_target_pos: Optional[Tuple[float, float]] = None,
    require_terminal_s1: bool = True,
    require_terminal_s2: bool = True,
    rho0: float = 0.1,
    admm_max_iterations: int = 1200,
    rho_update_frequency: int = 10_000,
    admm_solver_mode: str = "hybrid",
    Np: int = 2,
    Ns: int = 2,
    bnb_max_iter: int = 64,
    time_limit: float = 120.0,
    trace_context: str = "bnb",
) -> OrderedReachAvoidSolution:
    cfg = OrderedReachAvoidConfig() if cfg is None else cfg
    if x0 is None:
        x0 = _default_ordered_x0(cfg)
    else:
        x0 = np.asarray(x0, dtype=np.float64)
    x0 = _canonicalize_ordered_state(x0)
    if obstacle_x_bar is None and require_terminal_s1:
        obstacle_x_bar = make_ordered_obstacle_reference_path(x0, cfg)

    model_data = build_ordered_reach_avoid_subproblem(
        x0,
        cfg,
        x_bar=x_bar,
        obstacle_x_bar=obstacle_x_bar,
        objective_target_pos=objective_target_pos,
        require_terminal_s1=require_terminal_s1,
        require_terminal_s2=require_terminal_s2,
    )
    x_bar_np = np.asarray(model_data["x_bar"], dtype=np.float64)
    _append_order_trace(
        "ordered_model",
        {
            "context": trace_context,
            "mode": "bnb",
            "T": cfg.T,
            "dt": cfg.dt,
            "x0": x0,
            "target1_pos": cfg.target1_pos,
            "target2_pos": cfg.target2_pos,
            "target1_tol": cfg.target1_tol,
            "target2_tol": cfg.target2_tol,
            "obs_c": cfg.obs_c,
            "obs_r": cfg.obs_r,
            "obs_clearance": cfg.obs_clearance,
            "require_terminal_s1": require_terminal_s1,
            "require_terminal_s2": require_terminal_s2,
            "objective_target_pos": cfg.target2_pos if objective_target_pos is None else objective_target_pos,
            "nominal_target1_hit_time": first_target_hit_time(x_bar_np, cfg.target1_pos, cfg.target1_tol),
            "nominal_target2_hit_time": first_target_hit_time(x_bar_np, cfg.target2_pos, cfg.target2_tol),
            "nominal_min_obstacle_distances": ordered_obstacle_distances(x_bar_np, cfg).min(axis=0),
        },
    )
    prob = convert_ordered_to_problem_data(
        model_data,
        cfg=cfg,
        rho0=rho0,
        max_iterations=admm_max_iterations,
        rho_update_frequency=rho_update_frequency,
        admm_solver_mode=admm_solver_mode,
    )
    incumbent = bnb_solve(
        prob,
        Np=Np,
        Ns=Ns,
        max_iter=bnb_max_iter,
        time_limit=time_limit,
    )
    if incumbent.solution is None:
        raise RuntimeError("ordered BnB did not find an incumbent within the requested limits")

    _, branch = incumbent.solution
    branch = np.asarray(branch, dtype=np.float64)
    fixed_lb, fixed_ub = fixed_bounds_from_ordered_branch(prob, branch)
    full: FixedADMMResult = SolverAdapter(prob, batch_size=1).solve_fixed_admm(fixed_lb, fixed_ub)
    x_full = np.asarray(full.x, dtype=np.float64)
    _append_order_trace(
        "ordered_solve",
        {
            "context": trace_context,
            "mode": "bnb",
            "status": QPStatus(full.status).name,
            "objective": float(full.obj),
            "admm_num_iters": int(full.num_iters),
            "target1_hit_time": first_target_hit_time(x_full, cfg.target1_pos, cfg.target1_tol, atol=2e-3),
            "target2_hit_time": first_target_hit_time(x_full, cfg.target2_pos, cfg.target2_tol, atol=2e-3),
            "min_obstacle_distances": ordered_obstacle_distances(x_full, cfg).min(axis=0),
            "terminal_state": x_full[-1],
            "branch": branch,
        },
    )
    return OrderedReachAvoidSolution(
        cfg=cfg,
        x0=x0,
        branch=branch,
        initial_x_traj=np.asarray(model_data["x_bar"], dtype=np.float64),
        x_traj=x_full,
        u_traj=np.asarray(full.u, dtype=np.float64),
        objective=float(full.obj),
        admm_status=QPStatus(full.status).name,
        admm_num_iters=int(full.num_iters),
    )


def solve_ordered_reach_avoid_scp(
    cfg: Optional[OrderedReachAvoidConfig] = None,
    x0: Optional[np.ndarray] = None,
    target1_time: Optional[int] = 20,
    target2_time: Optional[int] = 34,
    x_bar_init: Optional[np.ndarray] = None,
    objective_target_pos: Optional[Tuple[float, float]] = None,
    require_terminal_s1: bool = True,
    require_terminal_s2: bool = True,
    accept_semantic_status: bool = False,
    scp_max_iterations: int = 4,
    scp_step_tol: float = 1e-3,
    rho0: float = 0.1,
    admm_max_iterations: int = 1200,
    rho_update_frequency: int = 10_000,
    admm_solver_mode: str = "hybrid",
    use_bnb: bool = True,
    Np: int = 2,
    Ns: int = 2,
    bnb_max_iter: int = 64,
    time_limit: float = 120.0,
    trace_context: str = "scp",
) -> OrderedReachAvoidSCPSolution:
    cfg = OrderedReachAvoidConfig() if cfg is None else cfg
    if x0 is None:
        x0 = _default_ordered_x0(cfg)
    x0 = _canonicalize_ordered_state(np.asarray(x0, dtype=np.float64))

    if x_bar_init is None:
        nominal = make_ordered_nominal_path(x0, cfg)
        obstacle_nominal = make_ordered_obstacle_reference_path(x0, cfg) if require_terminal_s1 else nominal
    else:
        nominal = sanitize_ordered_nominal_trajectory(np.asarray(x_bar_init, dtype=np.float64), cfg)
        nominal[0] = x0
        obstacle_nominal = nominal

    nominal_history: List[np.ndarray] = [np.array(nominal, copy=True)]
    iteration_solutions: List[OrderedReachAvoidSolution] = []
    converged = False

    for it in range(max(1, scp_max_iterations)):
        common_kwargs = {
            "cfg": cfg,
            "x0": x0,
            "x_bar": nominal,
            "obstacle_x_bar": obstacle_nominal,
            "objective_target_pos": objective_target_pos,
            "require_terminal_s1": require_terminal_s1,
            "require_terminal_s2": require_terminal_s2,
            "rho0": rho0,
            "admm_max_iterations": admm_max_iterations,
            "rho_update_frequency": rho_update_frequency,
            "admm_solver_mode": admm_solver_mode,
            "trace_context": f"{trace_context}:iter_{it}",
        }
        if use_bnb:
            plan = solve_ordered_reach_avoid_bnb(
                **common_kwargs,
                Np=Np,
                Ns=Ns,
                bnb_max_iter=bnb_max_iter,
                time_limit=time_limit,
            )
        else:
            plan = solve_ordered_reach_avoid_fixed_witness(
                **common_kwargs,
                target1_time=target1_time,
                target2_time=target2_time,
            )
        plan_ok = plan.admm_status == "CONVERGED" or (
            accept_semantic_status
            and _ordered_plan_semantically_valid(
                plan,
                require_target1=require_terminal_s1,
                require_target2=require_terminal_s2,
            )
        )
        if plan_ok and require_terminal_s1 and require_terminal_s2:
            plan_ok = _physical_target_order_valid(plan.x_traj, cfg)
        if not plan_ok:
            _append_order_trace(
                "ordered_scp_reject",
                {
                    "context": trace_context,
                    "iteration": it,
                    "status": plan.admm_status,
                    "physical_order_valid": _physical_target_order_valid(plan.x_traj, cfg)
                    if require_terminal_s1 and require_terminal_s2
                    else None,
                },
            )
            break
        iteration_solutions.append(plan)

        updated = sanitize_ordered_nominal_trajectory(plan.x_traj, cfg)
        updated[0] = x0
        delta = float(np.max(np.abs(updated[:, :4] - nominal[:, :4])))
        nominal_history.append(np.array(updated, copy=True))
        nominal = updated
        obstacle_nominal = updated
        if delta <= scp_step_tol:
            converged = True
            break

    if not iteration_solutions:
        raise RuntimeError("ordered SCP did not produce a semantically valid planning iteration")

    _append_order_trace(
        "ordered_scp_summary",
        {
            "context": trace_context,
            "iterations": len(iteration_solutions),
            "converged": converged,
            "final_status": iteration_solutions[-1].admm_status,
        },
    )

    return OrderedReachAvoidSCPSolution(
        cfg=cfg,
        x0=x0,
        nominal_history=nominal_history,
        iteration_solutions=iteration_solutions,
        final_solution=iteration_solutions[-1],
        converged=converged,
    )


def solve_ordered_reach_avoid_mpc(
    cfg: Optional[OrderedReachAvoidConfig] = None,
    x0: Optional[np.ndarray] = None,
    target1_time: int = 20,
    target2_time: int = 34,
    mpc_steps: int = 8,
    scp_max_iterations: int = 4,
    scp_step_tol: float = 1e-3,
    rho0: float = 0.1,
    admm_max_iterations: int = 1200,
    rho_update_frequency: int = 10_000,
    admm_solver_mode: str = "hybrid",
    use_bnb: bool = True,
    Np: int = 2,
    Ns: int = 2,
    bnb_max_iter: int = 64,
    time_limit: float = 120.0,
) -> OrderedReachAvoidMPCSolution:
    cfg = OrderedReachAvoidConfig() if cfg is None else cfg
    if x0 is None:
        current_x = _default_ordered_x0(cfg)
    else:
        current_x = np.asarray(x0, dtype=np.float64)
    current_x = _canonicalize_ordered_state(current_x)

    executed_x = [np.array(current_x, copy=True)]
    executed_u: List[np.ndarray] = []
    scp_solutions: List[OrderedReachAvoidSCPSolution] = []
    nominal: Optional[np.ndarray] = None

    for step in range(max(1, mpc_steps)):
        if _logic_done(current_x[5]):
            break
        local_t1, local_t2 = _pending_witness_times(
            current_x,
            cfg,
            target1_time=target1_time,
            target2_time=target2_time,
            elapsed_steps=step,
        )
        s1_done = _logic_done(current_x[4])
        objective_target = cfg.target2_pos if s1_done else cfg.target1_pos
        require_terminal_s1 = not s1_done
        require_terminal_s2 = s1_done
        if not s1_done:
            local_t2 = None
        scp_solution = solve_ordered_reach_avoid_scp(
            cfg=cfg,
            x0=current_x,
            target1_time=local_t1,
            target2_time=local_t2,
            x_bar_init=nominal,
            objective_target_pos=objective_target,
            require_terminal_s1=require_terminal_s1,
            require_terminal_s2=require_terminal_s2,
            accept_semantic_status=True,
            scp_max_iterations=scp_max_iterations,
            scp_step_tol=scp_step_tol,
            rho0=rho0,
            admm_max_iterations=admm_max_iterations,
            rho_update_frequency=rho_update_frequency,
            admm_solver_mode=admm_solver_mode,
            use_bnb=use_bnb,
            Np=Np,
            Ns=Ns,
            bnb_max_iter=bnb_max_iter,
            time_limit=time_limit,
            trace_context=f"mpc_step_{step}",
        )
        scp_solutions.append(scp_solution)
        plan = scp_solution.final_solution
        plan_ok = plan.admm_status == "CONVERGED" or _ordered_plan_semantically_valid(
            plan,
            require_target1=require_terminal_s1,
            require_target2=require_terminal_s2,
        )
        if not plan_ok or plan.x_traj.shape[0] < 2 or plan.u_traj.shape[0] < 1:
            _append_order_trace(
                "ordered_mpc_break",
                {
                    "step": step,
                    "status": plan.admm_status,
                    "require_terminal_s1": require_terminal_s1,
                    "require_terminal_s2": require_terminal_s2,
                    "current_state": current_x,
                },
            )
            break

        was_s1_done = _logic_done(current_x[4])
        u0 = np.asarray(plan.u_traj[0], dtype=np.float64)
        next_x = _canonicalize_ordered_state(np.asarray(plan.x_traj[1], dtype=np.float64))
        executed_u.append(u0)
        executed_x.append(next_x)
        _append_order_trace(
            "ordered_mpc_step",
            {
                "step": step,
                "local_target1_time": local_t1,
                "local_target2_time": local_t2,
                "objective_target_pos": objective_target,
                "state_before": current_x,
                "control": u0,
                "state_after": next_x,
                "completed_target1": _logic_done(next_x[4]),
                "completed_target2": _logic_done(next_x[5]),
            },
        )
        if not was_s1_done and _logic_done(next_x[4]):
            nominal = None
        else:
            nominal = _shift_ordered_nominal_for_mpc(next_x, plan.x_traj)
        current_x = next_x

    executed_x_arr = np.asarray(executed_x, dtype=np.float64)
    executed_u_arr = np.asarray(executed_u, dtype=np.float64) if executed_u else np.zeros((0, 4), dtype=np.float64)
    result = OrderedReachAvoidMPCSolution(
        cfg=cfg,
        x0=np.asarray(executed_x[0], dtype=np.float64),
        executed_x_traj=executed_x_arr,
        executed_u_traj=executed_u_arr,
        scp_solutions=scp_solutions,
        completed_target1=_logic_done(executed_x_arr[-1, 4]),
        completed_target2=_logic_done(executed_x_arr[-1, 5]),
    )
    _append_order_trace(
        "ordered_mpc_summary",
        {
            "steps": max(0, executed_x_arr.shape[0] - 1),
            "completed_target1": result.completed_target1,
            "completed_target2": result.completed_target2,
            "min_obstacle_distances": ordered_obstacle_distances(executed_x_arr, cfg).min(axis=0),
            "terminal_state": executed_x_arr[-1],
        },
    )
    return result


def _ordered_plan_semantically_valid(
    solution: OrderedReachAvoidSolution,
    require_target1: bool,
    require_target2: bool,
    tol: float = 5e-3,
) -> bool:
    cfg = solution.cfg
    x = np.asarray(solution.x_traj, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        return False
    safe_radii = np.asarray([cfg.obs_r + cfg.obs_clearance], dtype=np.float64)
    if np.any(ordered_obstacle_distances(x, cfg) < safe_radii[None, :] - tol):
        return False
    if require_target1:
        if not _logic_done(x[-1, 4], tol=tol):
            return False
        if first_target_hit_time(x, cfg.target1_pos, cfg.target1_tol, atol=tol) is None:
            return False
    if require_target2:
        if not _logic_done(x[-1, 5], tol=tol):
            return False
        if first_target_hit_time(x, cfg.target2_pos, cfg.target2_tol, atol=tol) is None:
            return False
    return True


def _physical_target_order_valid(
    x_traj: np.ndarray,
    cfg: OrderedReachAvoidConfig,
    tol: float = 5e-3,
) -> bool:
    t1 = first_target_hit_time(x_traj, cfg.target1_pos, cfg.target1_tol, atol=tol)
    t2 = first_target_hit_time(x_traj, cfg.target2_pos, cfg.target2_tol, atol=tol)
    return t1 is not None and t2 is not None and t1 < t2


def ordered_obstacle_distances(x_traj: np.ndarray, cfg: OrderedReachAvoidConfig) -> np.ndarray:
    pos = np.asarray(x_traj, dtype=np.float64)[:, :2]
    centers = np.asarray([cfg.obs_c], dtype=np.float64)
    return np.linalg.norm(pos[:, None, :] - centers[None, :, :], axis=2)


def first_target_hit_time(
    x_traj: np.ndarray,
    target: Tuple[float, float],
    tol: float,
    atol: float = 1e-6,
) -> Optional[int]:
    pos = np.asarray(x_traj, dtype=np.float64)[:, :2]
    hit = np.max(np.abs(pos - np.asarray(target, dtype=np.float64)[None, :]), axis=1) <= tol + atol
    indices = np.flatnonzero(hit)
    return None if indices.size == 0 else int(indices[0])


def plot_ordered_reach_avoid_solution(
    solution: OrderedReachAvoidSolution,
    output_path: str | Path,
    show: bool = False,
) -> Path:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    cfg = solution.cfg
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(solution.x_traj)
    x_init = np.asarray(solution.initial_x_traj)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.add_patch(patches.Circle(cfg.obs_c, cfg.obs_r, color="salmon", alpha=0.45, label="Obstacle"))
    ax.add_patch(
        patches.Circle(
            cfg.obs_c,
            cfg.obs_r + cfg.obs_clearance,
            edgecolor="salmon",
            facecolor="none",
            linestyle="--",
            linewidth=1.2,
            label="Obstacle clearance",
        )
    )

    for label, target, tol, color in [
        ("Target 1", cfg.target1_pos, cfg.target1_tol, "forestgreen"),
        ("Target 2", cfg.target2_pos, cfg.target2_tol, "royalblue"),
    ]:
        ax.add_patch(
            patches.Rectangle(
                (target[0] - tol, target[1] - tol),
                2.0 * tol,
                2.0 * tol,
                edgecolor=color,
                facecolor="none",
                linewidth=2.0,
                label=label,
            )
        )

    ax.plot(x_init[:, 0], x_init[:, 1], "--", color="0.45", linewidth=1.8, label="Initial nominal")
    ax.plot(x[:, 0], x[:, 1], ".-", color="tab:blue", linewidth=2.0, label="Final planned trajectory")
    ax.plot(solution.x0[0], solution.x0[1], "ko", markersize=7, label="Start")
    ax.plot(x[-1, 0], x[-1, 1], "o", color="tab:red", markersize=7, label="End")
    ax.grid(True)
    ax.axis("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Ordered Reach-Avoid | obj={solution.objective:.4f} | status={solution.admm_status}")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)

    if show:
        plt.show()
    else:
        plt.close(fig)
    return output_path


def plot_ordered_reach_avoid_mpc_solution(
    solution: OrderedReachAvoidMPCSolution,
    output_path: str | Path,
    show: bool = False,
) -> Path:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    cfg = solution.cfg
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x_exec = np.asarray(solution.executed_x_traj)
    last_plan = None if not solution.scp_solutions else solution.scp_solutions[-1].final_solution
    last_nominal = None if not solution.scp_solutions else solution.scp_solutions[-1].nominal_history[0]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.add_patch(patches.Circle(cfg.obs_c, cfg.obs_r, color="salmon", alpha=0.45, label="Obstacle"))
    ax.add_patch(
        patches.Circle(
            cfg.obs_c,
            cfg.obs_r + cfg.obs_clearance,
            edgecolor="salmon",
            facecolor="none",
            linestyle="--",
            linewidth=1.2,
            label="Obstacle clearance",
        )
    )

    for label, target, tol, color in [
        ("Target 1", cfg.target1_pos, cfg.target1_tol, "forestgreen"),
        ("Target 2", cfg.target2_pos, cfg.target2_tol, "royalblue"),
    ]:
        ax.add_patch(
            patches.Rectangle(
                (target[0] - tol, target[1] - tol),
                2.0 * tol,
                2.0 * tol,
                edgecolor=color,
                facecolor="none",
                linewidth=2.0,
                label=label,
            )
        )

    if last_nominal is not None:
        ax.plot(last_nominal[:, 0], last_nominal[:, 1], "--", color="0.55", linewidth=1.5, label="Last nominal")
    if last_plan is not None and last_plan.admm_status == "CONVERGED":
        ax.plot(last_plan.x_traj[:, 0], last_plan.x_traj[:, 1], ".-", color="tab:blue", linewidth=1.6, label="Last planned")
    ax.plot(x_exec[:, 0], x_exec[:, 1], "o-", color="tab:orange", linewidth=2.4, label="Executed MPC")
    ax.plot(solution.x0[0], solution.x0[1], "ko", markersize=7, label="Start")
    ax.plot(x_exec[-1, 0], x_exec[-1, 1], "o", color="tab:red", markersize=7, label="Current")
    ax.grid(True)
    ax.axis("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(
        f"Ordered MPC | steps={max(0, x_exec.shape[0] - 1)} "
        f"s1={int(solution.completed_target1)} s2={int(solution.completed_target2)}"
    )
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)

    if show:
        plt.show()
    else:
        plt.close(fig)
    return output_path
