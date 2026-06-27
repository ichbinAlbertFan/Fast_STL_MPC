from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import List, Optional, Tuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parent
BNB_ROOT = ROOT / "bnb"
if str(BNB_ROOT) not in sys.path:
    sys.path.insert(0, str(BNB_ROOT))

from bnb_main import solve as bnb_solve
from bnb_solver import FixedADMMResult, QPStatus, SolverAdapter
from bnb_structs import ADMMProblemSpec, DebugConfig, Incumbent, ProblemData
from primal_heuristics import HeuristicCandidate, generate_primal_heuristic_candidates
from primal_dual_ilqr.admm_tvlqr import ADMMConfig


@dataclass
class ReachAvoidConfig:
    T: int = 60
    dt: float = 0.35
    v_max: float = 3
    a_max: float = 2
    target_pos: Tuple[float, float] = (5, 5)
    target_tol: float = 0.25
    obs_c: Tuple[float, float] = (2.5, 2.5)
    obs_r: float = 1.5
    obstacles: Optional[Tuple[Tuple[float, float, float], ...]] = None
    obs_clearance: float = 0.0
    nominal_obs_pad: float = 0.05
    obstacle_eps: float = 1e-5
    big_m: float = 5.0
    state_constraint_start: int = 0
    obstacle_constraint_start: int = 0
    pos_tr_radius: Optional[float] = None
    vel_tr_radius: Optional[float] = None
    trust_region_start: int = 1
    q_vel: float = 0.1
    r_acc: float = 0.1
    r_logic: float = 1e-4
    terminal_scale: float = 10.0
    trust_weight_pos: float = 2.0
    trust_weight_vel: float = 0.5
    trust_weight_logic: float = 0.0
    logic_mode: str = "eventually"
    debug_verbosity: str = "node"
    debug_jsonl_path: Optional[str] = "bnb_debug_trace.jsonl"
    debug_top_k_gaps: int = 5
    debug_max_logged_nodes_per_batch: int = 8
    debug_snapshot_max_per_solve: int = 0
    debug_snapshot_min_violation: float = 0.0
    debug_snapshot_slot_filters: Tuple[str, ...] = ()
    primal_heuristic: str = "none"
    primal_heuristic_topk: Tuple[int, ...] = (1, 2, 4, 6)
    primal_heuristic_late_start: Optional[int] = None
    primal_heuristic_max_candidates: int = 8
    allow_approx_maxiter_pruning: bool = False
    approx_maxiter_primal_tol: float = 1e-2
    approx_maxiter_dual_tol: float = 1e-2
    approx_maxiter_violation_tol: float = 1e-2
    incumbent_feas_tol: float = 0.12
    mpc_execute_clearance_tol: float = 0.0
    admm_eps_abs: float = 1e-2
    admm_eps_rel: float = 1e-2
    stop_on_first_incumbent: bool = False
    incumbent_objective_target: Optional[float] = None


@dataclass
class ReachAvoidBnBSolution:
    cfg: ReachAvoidConfig
    x0: np.ndarray
    objective: float
    incumbent_found: bool
    branch: Optional[np.ndarray]
    initial_x_traj: Optional[np.ndarray]
    x_traj: Optional[np.ndarray]
    u_traj: Optional[np.ndarray]
    w_traj: Optional[np.ndarray]
    y_traj: Optional[np.ndarray]
    admm_status: Optional[str]
    admm_num_iters: Optional[int]
    incumbent_terminal_state: Optional[np.ndarray]


@dataclass
class ReachAvoidSCPSolution:
    cfg: ReachAvoidConfig
    x0: np.ndarray
    nominal_history: List[np.ndarray]
    line_search_alphas: List[float]
    iteration_solutions: List[ReachAvoidBnBSolution]
    final_solution: ReachAvoidBnBSolution
    converged: bool
    accepted_x_traj: Optional[np.ndarray] = None
    accepted_u_traj: Optional[np.ndarray] = None


@dataclass
class ReachAvoidMPCSolution:
    cfg: ReachAvoidConfig
    x0: np.ndarray
    executed_x_traj: np.ndarray
    executed_u_traj: np.ndarray
    scp_solutions: List[ReachAvoidSCPSolution]
    reached_target: bool


def build_dynamics(cfg: ReachAvoidConfig):
    dt = cfg.dt
    A = jnp.array([
        [1.0, 0.0, dt, 0.0, 0.0],
        [0.0, 1.0, 0.0, dt, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ], dtype=jnp.float64)
    B = jnp.array([
        [0.5 * dt**2, 0.0, 0.0],
        [0.0, 0.5 * dt**2, 0.0],
        [dt, 0.0, 0.0],
        [0.0, dt, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=jnp.float64)
    return A, B


def _normalize(v: jnp.ndarray, eps: float = 1e-12) -> jnp.ndarray:
    nrm = jnp.linalg.norm(v)
    return v / jnp.maximum(nrm, eps)


def _obstacle_specs(cfg: ReachAvoidConfig) -> tuple[jnp.ndarray, jnp.ndarray]:
    if cfg.obstacles is None:
        return (
            jnp.asarray([cfg.obs_c], dtype=jnp.float64),
            jnp.asarray([cfg.obs_r], dtype=jnp.float64),
        )
    obs = jnp.asarray(cfg.obstacles, dtype=jnp.float64)
    return obs[:, :2], obs[:, 2]


def _obstacle_specs_np(cfg: ReachAvoidConfig) -> tuple[np.ndarray, np.ndarray]:
    if cfg.obstacles is None:
        return (
            np.asarray([cfg.obs_c], dtype=np.float64),
            np.asarray([cfg.obs_r], dtype=np.float64),
        )
    obs = np.asarray(cfg.obstacles, dtype=np.float64)
    return obs[:, :2], obs[:, 2]


def _default_obstacle_direction(
    cfg: ReachAvoidConfig,
    center: jnp.ndarray,
    start: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    pg = jnp.array(cfg.target_pos, dtype=jnp.float64)
    primary = pg - center
    if start is not None:
        secondary = start - center
        primary = jax.lax.cond(
            jnp.linalg.norm(primary) >= 1e-8,
            lambda _: primary,
            lambda _: secondary,
            operand=None,
        )
    return _normalize(primary)


def _project_positions_outside_circle(
    p: jnp.ndarray,
    cfg: ReachAvoidConfig,
    center: jnp.ndarray,
    min_dist: float,
    fallback_dir: Optional[jnp.ndarray] = None,
):
    center = jnp.asarray(center, dtype=jnp.float64)
    if fallback_dir is None:
        fallback_dir = _default_obstacle_direction(cfg, center, start=p[0])

    diffs = p - center[None, :]
    dists = jnp.linalg.norm(diffs, axis=1)
    safe_dists = jnp.maximum(dists, cfg.obstacle_eps)

    def one_normal(diff, safe_dist):
        raw = jax.lax.cond(
            safe_dist <= cfg.obstacle_eps,
            lambda _: fallback_dir,
            lambda _: diff / safe_dist,
            operand=None,
        )
        return _normalize(raw)

    normals = jax.vmap(one_normal)(diffs, safe_dists)
    projected = center[None, :] + jnp.maximum(dists, min_dist)[:, None] * normals
    return projected, normals, dists


def sanitize_nominal_trajectory(x_bar: jnp.ndarray, cfg: ReachAvoidConfig) -> jnp.ndarray:
    x_bar = jnp.asarray(x_bar, dtype=jnp.float64)
    centers, radii = _obstacle_specs(cfg)
    p_safe = x_bar[:, :2]
    for obs_idx in range(int(centers.shape[0])):
        min_dist = float(radii[obs_idx]) + cfg.obs_clearance + cfg.nominal_obs_pad
        p_safe, _, _ = _project_positions_outside_circle(
            p_safe,
            cfg,
            centers[obs_idx],
            min_dist=min_dist,
        )

    v_safe = jnp.zeros((cfg.T + 1, 2), dtype=jnp.float64)
    v_safe = v_safe.at[:-1].set((p_safe[1:] - p_safe[:-1]) / cfg.dt)

    x_safe = x_bar.at[:, :2].set(p_safe)
    x_safe = x_safe.at[:, 2:4].set(v_safe)
    return x_safe


def prepare_nominal_trajectory(
    x0: jnp.ndarray,
    cfg: ReachAvoidConfig,
    x_bar: Optional[jnp.ndarray] = None,
    side: float = +1.0,
) -> jnp.ndarray:
    x0 = jnp.asarray(x0, dtype=jnp.float64)
    if x_bar is None:
        x_nom = make_nominal_path(x0, cfg, side=side)
    else:
        x_nom = sanitize_nominal_trajectory(jnp.asarray(x_bar, dtype=jnp.float64), cfg)
    x_nom = x_nom.at[0].set(x0)
    return x_nom


def make_nominal_path(x0: jnp.ndarray, cfg: ReachAvoidConfig, side: float = +1.0) -> jnp.ndarray:
    T = cfg.T
    p0 = x0[:2]
    pg = jnp.array(cfg.target_pos, dtype=jnp.float64)
    centers, radii = _obstacle_specs(cfg)
    c = centers[0]
    r0 = radii[0]
    ts = jnp.linspace(0.0, 1.0, T + 1)

    chord = pg - p0
    chord_nrm = jnp.linalg.norm(chord)
    chord_dir = chord / jnp.maximum(chord_nrm, 1e-12)
    proj = jnp.dot(c - p0, chord_dir)
    proj_clamped = jnp.clip(proj, 0.0, chord_nrm)
    closest = p0 + proj_clamped * chord_dir
    closest_dist = jnp.linalg.norm(closest - c)
    intersects_obstacle = closest_dist <= (r0 + cfg.obs_clearance)

    def straight_nominal():
        return (1.0 - ts[:, None]) * p0[None, :] + ts[:, None] * pg[None, :]

    def obstacle_aware_nominal():
        perp = jnp.array([-chord_dir[1], chord_dir[0]], dtype=jnp.float64)
        waypoint = c + side * (r0 + cfg.obs_clearance + cfg.nominal_obs_pad) * perp
        split = 0.5

        def interp_piece(t):
            def first_half():
                alpha = t / split
                return (1.0 - alpha) * p0 + alpha * waypoint

            def second_half():
                alpha = (t - split) / (1.0 - split)
                return (1.0 - alpha) * waypoint + alpha * pg

            return jax.lax.cond(t <= split, first_half, second_half)

        return jax.vmap(interp_piece)(ts)

    # Only bend the seed when the straight line intersects the obstacle.
    p_nom = jax.lax.cond(intersects_obstacle, lambda _: obstacle_aware_nominal(), lambda _: straight_nominal(), operand=None)
    v_nom = jnp.zeros((T + 1, 2), dtype=jnp.float64)
    s_nom = jnp.zeros((T + 1, 1), dtype=jnp.float64)
    x_nom = jnp.concatenate([p_nom, v_nom, s_nom], axis=1)
    return sanitize_nominal_trajectory(x_nom, cfg)


def compute_obstacle_halfspaces(
    p_bar: jnp.ndarray,
    cfg: ReachAvoidConfig,
    fallback_dir: Optional[jnp.ndarray] = None,
):
    centers, radii = _obstacle_specs(cfg)
    G_blocks = []
    h_blocks = []
    normal_blocks = []

    for obs_idx in range(int(centers.shape[0])):
        center = centers[obs_idx]
        r_safe = float(radii[obs_idx]) + cfg.obs_clearance
        local_fallback = fallback_dir
        if local_fallback is None:
            local_fallback = _default_obstacle_direction(cfg, center, start=p_bar[0])
        _, normals, _ = _project_positions_outside_circle(
            p_bar,
            cfg,
            center,
            min_dist=r_safe,
            fallback_dir=local_fallback,
        )
        G_obs = jnp.zeros((cfg.T + 1, 5), dtype=jnp.float64)
        G_obs = G_obs.at[:, 0].set(-normals[:, 0])
        G_obs = G_obs.at[:, 1].set(-normals[:, 1])
        h_obs = -(jnp.sum(normals * center[None, :], axis=1) + r_safe)
        G_blocks.append(G_obs)
        h_blocks.append(h_obs)
        normal_blocks.append(normals)

    return (
        jnp.stack(G_blocks, axis=1),
        jnp.stack(h_blocks, axis=1),
        jnp.stack(normal_blocks, axis=1),
    )


def build_stage_inequalities(x_bar: jnp.ndarray, cfg: ReachAvoidConfig):
    T = cfg.T
    v_max = cfg.v_max
    a_max = cfg.a_max
    M = cfg.big_m
    target = jnp.array(cfg.target_pos, dtype=jnp.float64)
    tol = cfg.target_tol
    G_obs_full, h_obs_full, normals = compute_obstacle_halfspaces(x_bar[:, :2], cfg)

    G_list, W_list, h_list = [], [], []
    for t in range(T):
        rows_G, rows_W, rows_h = [], [], []

        for idx in [2, 3]:
            g = jnp.zeros((5,), dtype=jnp.float64)
            w = jnp.zeros((3,), dtype=jnp.float64)
            rows_G += [g.at[idx].set(1.0), g.at[idx].set(-1.0)]
            rows_W += [w, w]
            v_bound = v_max if t >= cfg.state_constraint_start else 1e6
            rows_h += [jnp.array(v_bound), jnp.array(v_bound)]

        for idx in [0, 1]:
            g = jnp.zeros((5,), dtype=jnp.float64)
            w = jnp.zeros((3,), dtype=jnp.float64)
            rows_G += [g, g]
            rows_W += [w.at[idx].set(1.0), w.at[idx].set(-1.0)]
            rows_h += [jnp.array(a_max), jnp.array(a_max)]

        g = jnp.zeros((5,), dtype=jnp.float64)
        w = jnp.zeros((3,), dtype=jnp.float64)
        rows_G += [g, g]
        rows_W += [w.at[2].set(1.0), w.at[2].set(-1.0)]
        rows_h += [jnp.array(1.0), jnp.array(0.0)]

        rows_G += [
            g.at[0].set(1.0),
            g.at[0].set(-1.0),
            g.at[1].set(1.0),
            g.at[1].set(-1.0),
        ]
        rows_W += [w.at[2].set(M), w.at[2].set(M), w.at[2].set(M), w.at[2].set(M)]
        rows_h += [
            jnp.array(target[0] + tol + M),
            jnp.array(-target[0] + tol + M),
            jnp.array(target[1] + tol + M),
            jnp.array(-target[1] + tol + M),
        ]

        obstacle_active = t >= cfg.obstacle_constraint_start
        for obs_idx in range(G_obs_full.shape[1]):
            rows_G += [G_obs_full[t, obs_idx] if obstacle_active else jnp.zeros((5,), dtype=jnp.float64)]
            rows_W += [jnp.zeros((3,), dtype=jnp.float64)]
            rows_h += [h_obs_full[t, obs_idx] if obstacle_active else jnp.array(1e6)]

        pxb, pyb, vxb, vyb = x_bar[t, 0], x_bar[t, 1], x_bar[t, 2], x_bar[t, 3]
        tr_slack = 1e6 if t < cfg.trust_region_start else 0.0

        if cfg.pos_tr_radius is not None:
            dp = cfg.pos_tr_radius
            gpx = jnp.zeros((5,), dtype=jnp.float64).at[0].set(1.0)
            gpy = jnp.zeros((5,), dtype=jnp.float64).at[1].set(1.0)
            rows_G += [gpx, -gpx, gpy, -gpy]
            rows_W += [jnp.zeros((3,), dtype=jnp.float64) for _ in range(4)]
            rows_h += [
                jnp.array(pxb + dp + tr_slack), jnp.array(-pxb + dp + tr_slack),
                jnp.array(pyb + dp + tr_slack), jnp.array(-pyb + dp + tr_slack),
            ]

        if cfg.vel_tr_radius is not None:
            dv = cfg.vel_tr_radius
            gvx = jnp.zeros((5,), dtype=jnp.float64).at[2].set(1.0)
            gvy = jnp.zeros((5,), dtype=jnp.float64).at[3].set(1.0)
            rows_G += [gvx, -gvx, gvy, -gvy]
            rows_W += [jnp.zeros((3,), dtype=jnp.float64) for _ in range(4)]
            rows_h += [
                jnp.array(vxb + dv + tr_slack), jnp.array(-vxb + dv + tr_slack),
                jnp.array(vyb + dv + tr_slack), jnp.array(-vyb + dv + tr_slack),
            ]

        G_list.append(jnp.stack(rows_G, axis=0))
        W_list.append(jnp.stack(rows_W, axis=0))
        h_list.append(jnp.stack(rows_h, axis=0))

    G = jnp.stack(G_list, axis=0)
    W = jnp.stack(W_list, axis=0)
    h = jnp.stack(h_list, axis=0)

    term_rows_G = [G_obs_full[T, obs_idx] for obs_idx in range(G_obs_full.shape[1])]
    term_rows_h = [h_obs_full[T, obs_idx] for obs_idx in range(h_obs_full.shape[1])]
    pxb, pyb, vxb, vyb = x_bar[T, 0], x_bar[T, 1], x_bar[T, 2], x_bar[T, 3]
    if cfg.pos_tr_radius is not None:
        dp = cfg.pos_tr_radius
        gpx = jnp.zeros((5,), dtype=jnp.float64).at[0].set(1.0)
        gpy = jnp.zeros((5,), dtype=jnp.float64).at[1].set(1.0)
        term_rows_G += [gpx, -gpx, gpy, -gpy]
        term_rows_h += [
            jnp.array(pxb + dp), jnp.array(-pxb + dp),
            jnp.array(pyb + dp), jnp.array(-pyb + dp),
        ]
    if cfg.vel_tr_radius is not None:
        dv = cfg.vel_tr_radius
        gvx = jnp.zeros((5,), dtype=jnp.float64).at[2].set(1.0)
        gvy = jnp.zeros((5,), dtype=jnp.float64).at[3].set(1.0)
        term_rows_G += [gvx, -gvx, gvy, -gvy]
        term_rows_h += [
            jnp.array(vxb + dv), jnp.array(-vxb + dv),
            jnp.array(vyb + dv), jnp.array(-vyb + dv),
        ]
    return G, W, h, jnp.stack(term_rows_G, axis=0), jnp.stack(term_rows_h, axis=0), normals


def build_costs(x_bar: jnp.ndarray, cfg: ReachAvoidConfig):
    T = cfg.T
    x_ref = jnp.array([
        cfg.target_pos[0],
        cfg.target_pos[1],
        0.0,
        0.0,
        0.0,
    ], dtype=jnp.float64)
    Q_stage = jnp.diag(jnp.array([
        cfg.trust_weight_pos,
        cfg.trust_weight_pos,
        cfg.q_vel,
        cfg.q_vel,
        cfg.trust_weight_logic,
    ], dtype=jnp.float64))
    R_stage = jnp.diag(jnp.array([cfg.r_acc, cfg.r_acc, cfg.r_logic], dtype=jnp.float64))
    q = jnp.tile((-Q_stage @ x_ref)[None, :], (T, 1))
    r = jnp.zeros((T, 3), dtype=jnp.float64)
    P_term = cfg.terminal_scale * Q_stage
    q_T = -P_term @ x_ref
    Q = jnp.tile(Q_stage[None, :, :], (T, 1, 1))
    R = jnp.tile(R_stage[None, :, :], (T, 1, 1))
    return Q, q, R, r, P_term, q_T


def build_terminal_logic_constraints(cfg: ReachAvoidConfig):
    if cfg.logic_mode == "eventually":
        Aeq_T = jnp.zeros((0, 5), dtype=jnp.float64)
        beq_T = jnp.zeros((0,), dtype=jnp.float64)
        Glogic_T = jnp.zeros((1, 5), dtype=jnp.float64).at[0, 4].set(-1.0)
        hlogic_T = jnp.array([-1.0], dtype=jnp.float64)
    elif cfg.logic_mode == "exactly_once":
        Aeq_T = jnp.zeros((1, 5), dtype=jnp.float64).at[0, 4].set(1.0)
        beq_T = jnp.array([1.0], dtype=jnp.float64)
        Glogic_T = jnp.zeros((0, 5), dtype=jnp.float64)
        hlogic_T = jnp.zeros((0,), dtype=jnp.float64)
    else:
        raise ValueError(f"Unsupported logic_mode: {cfg.logic_mode}")
    return Aeq_T, beq_T, Glogic_T, hlogic_T


def build_constraint_labels(cfg: ReachAvoidConfig) -> Tuple[str, ...]:
    centers, _ = _obstacle_specs_np(cfg)
    n_obstacles = int(centers.shape[0])
    labels = [
        "vx_upper",
        "vx_lower",
        "vy_upper",
        "vy_lower",
        "ax_upper",
        "ax_lower",
        "ay_upper",
        "ay_lower",
        "logic_u_upper",
        "logic_u_lower",
        "target_x_upper_bigm",
        "target_x_lower_bigm",
        "target_y_upper_bigm",
        "target_y_lower_bigm",
    ]
    if n_obstacles == 1:
        labels.append("obstacle_halfspace")
    else:
        labels.extend([f"obstacle_halfspace_{idx}" for idx in range(n_obstacles)])
    if cfg.pos_tr_radius is not None:
        labels.extend(["trust_pos_x_upper", "trust_pos_x_lower", "trust_pos_y_upper", "trust_pos_y_lower"])
    if cfg.vel_tr_radius is not None:
        labels.extend(["trust_vel_x_upper", "trust_vel_x_lower", "trust_vel_y_upper", "trust_vel_y_lower"])
    labels.append("bnb_logic_fixing")
    if n_obstacles == 1:
        labels.append("terminal_obstacle_halfspace")
    else:
        labels.extend([f"terminal_obstacle_halfspace_{idx}" for idx in range(n_obstacles)])
    if cfg.pos_tr_radius is not None:
        labels.extend(["terminal_trust_pos_x_upper", "terminal_trust_pos_x_lower", "terminal_trust_pos_y_upper", "terminal_trust_pos_y_lower"])
    if cfg.vel_tr_radius is not None:
        labels.extend(["terminal_trust_vel_x_upper", "terminal_trust_vel_x_lower", "terminal_trust_vel_y_upper", "terminal_trust_vel_y_lower"])
    if cfg.logic_mode == "eventually":
        labels.append("terminal_logic_ge_1")
    return tuple(labels)


def _emit_model_debug(cfg: ReachAvoidConfig, model_data: dict, jsonl_path: Optional[str]) -> None:
    if jsonl_path is None:
        return
    centers, radii = _obstacle_specs_np(cfg)
    x_bar_pos = np.asarray(model_data["x_bar"])[:, :2]
    obs_dists = np.linalg.norm(x_bar_pos[:, None, :] - centers[None, :, :], axis=-1)
    obs_margins = obs_dists - (radii[None, :] + cfg.obs_clearance)
    payload = {
        "event": "model_summary",
        "T": int(model_data["T"]),
        "dt": float(model_data["dt"]),
        "obstacles": [
            {"center": centers[idx].tolist(), "radius": float(radii[idx])}
            for idx in range(int(centers.shape[0]))
        ],
        "obs_clearance": float(cfg.obs_clearance),
        "target_pos": list(cfg.target_pos),
        "target_tol": float(cfg.target_tol),
        "state_constraint_start": int(cfg.state_constraint_start),
        "obstacle_constraint_start": int(cfg.obstacle_constraint_start),
        "trust_region_enabled": bool(cfg.pos_tr_radius is not None or cfg.vel_tr_radius is not None),
        "pos_tr_radius": None if cfg.pos_tr_radius is None else float(cfg.pos_tr_radius),
        "vel_tr_radius": None if cfg.vel_tr_radius is None else float(cfg.vel_tr_radius),
        "admm_eps_abs": float(cfg.admm_eps_abs),
        "admm_eps_rel": float(cfg.admm_eps_rel),
        "stop_on_first_incumbent": bool(cfg.stop_on_first_incumbent),
        "incumbent_objective_target": None if cfg.incumbent_objective_target is None else float(cfg.incumbent_objective_target),
        "logic_mode": cfg.logic_mode,
        "nominal_min_obs_dist": float(np.min(obs_dists)),
        "nominal_min_obs_margin": float(np.min(obs_margins)),
        "nominal_terminal_state": np.asarray(model_data["x_bar"])[-1].tolist(),
        "obstacle_normals_sample": np.asarray(model_data["obs_normals"])[: min(3, cfg.T + 1)].tolist(),
    }
    path = Path(jsonl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, allow_nan=False) + "\n")
    print(
        "ModelSummary | "
        f"T={payload['T']} dt={payload['dt']:.2f} "
        f"n_obs={len(payload['obstacles'])} clearance={payload['obs_clearance']:.2f} "
        f"nominal_min_obs_dist={payload['nominal_min_obs_dist']:.4f} "
        f"trust_enabled={int(payload['trust_region_enabled'])}"
    )


def _append_debug_jsonl_event(jsonl_path: Optional[str], payload: dict) -> None:
    if jsonl_path is None:
        return
    path = Path(jsonl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, allow_nan=True) + "\n")


def _solve_root_relaxation(prob: ProblemData, adapter: SolverAdapter) -> tuple[QPStatus, np.ndarray, np.ndarray]:
    solve_dtype = np.asarray(prob.admm.base_lb).dtype
    batch_lb = np.asarray(prob.admm.base_lb, dtype=solve_dtype)[None, :, :]
    batch_ub = np.asarray(prob.admm.base_ub, dtype=solve_dtype)[None, :, :]
    result = adapter.solve_batch(batch_lb, batch_ub, np.array([True], dtype=bool))
    status = QPStatus(int(np.asarray(result.status)[0]))
    branch = np.asarray(result.sol)[0, prob.n:]
    y_opt = np.asarray(result.y_opt)[0]
    return status, branch, y_opt


def _validate_primal_heuristic_candidate(
    prob: ProblemData,
    adapter: SolverAdapter,
    candidate: HeuristicCandidate,
    *,
    y_init: Optional[np.ndarray] = None,
) -> dict:
    fixed_lb, fixed_ub = _fixed_bounds_from_branch_solution(prob, candidate.branch)
    full: FixedADMMResult = adapter.solve_fixed_admm(fixed_lb, fixed_ub, y_init=y_init)
    status = QPStatus(full.status)
    rounded_branch = np.rint(np.asarray(candidate.branch, dtype=np.float64)).astype(np.float64)
    return {
        "candidate": candidate,
        "objective": float(full.obj),
        "status": status,
        "num_iters": int(full.num_iters),
        "branch": rounded_branch,
        "x_terminal": np.asarray(full.x[-1], dtype=np.float64),
        "full_result": full,
    }


def _build_initial_incumbent_from_primal_heuristic(
    prob: ProblemData,
    cfg: ReachAvoidConfig,
    *,
    debug_jsonl_path: Optional[str] = None,
) -> Optional[Incumbent]:
    if cfg.primal_heuristic == "none":
        return None

    adapter = SolverAdapter(prob, batch_size=1)
    root_status, relaxed_branch, root_y = _solve_root_relaxation(prob, adapter)
    candidates = generate_primal_heuristic_candidates(
        relaxed_branch,
        cfg.primal_heuristic,
        topk_values=cfg.primal_heuristic_topk,
        late_start=cfg.primal_heuristic_late_start,
        max_candidates=cfg.primal_heuristic_max_candidates,
    )

    attempted = []
    best: Optional[dict] = None
    for candidate in candidates:
        validation = _validate_primal_heuristic_candidate(prob, adapter, candidate, y_init=root_y)
        attempted.append(
            {
                "name": candidate.name,
                "score": float(candidate.score),
                "meta": dict(candidate.meta),
                "branch": np.asarray(validation["branch"]).tolist(),
                "status": validation["status"].name,
                "objective": validation["objective"],
                "num_iters": validation["num_iters"],
            }
        )
        if validation["status"] != QPStatus.CONVERGED:
            continue
        if best is None or validation["objective"] < best["objective"]:
            best = validation

    _append_debug_jsonl_event(
        debug_jsonl_path,
        {
            "event": "primal_heuristic",
            "mode": cfg.primal_heuristic,
            "root_relaxation_status": root_status.name,
            "relaxed_branch": np.asarray(relaxed_branch, dtype=np.float64).tolist(),
            "candidates": attempted,
            "accepted_candidate": None if best is None else {
                "name": best["candidate"].name,
                "objective": float(best["objective"]),
                "branch": np.asarray(best["branch"]).tolist(),
                "num_iters": int(best["num_iters"]),
            },
        },
    )

    if best is None:
        return None

    return Incumbent(
        obj=float(best["objective"]),
        solution=(np.asarray(best["x_terminal"], dtype=np.float64), np.asarray(best["branch"], dtype=np.float64)),
    )


def build_reach_avoid_subproblem(
    x0: jnp.ndarray,
    cfg: ReachAvoidConfig,
    x_bar: Optional[jnp.ndarray] = None,
    nominal_side: float = +1.0,
):
    x0 = jnp.asarray(x0, dtype=jnp.float64)
    x_bar = prepare_nominal_trajectory(x0, cfg, x_bar=x_bar, side=nominal_side)

    A, B = build_dynamics(cfg)
    Q, q, R, r, P_term, q_T = build_costs(x_bar, cfg)
    G, W, h, G_T, h_T, normals = build_stage_inequalities(x_bar, cfg)
    Aeq_T, beq_T, Glogic_T, hlogic_T = build_terminal_logic_constraints(cfg)

    return {
        "T": jnp.array(cfg.T),
        "dt": jnp.array(cfg.dt),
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
        "Aeq_T": Aeq_T,
        "beq_T": beq_T,
        "Glogic_T": Glogic_T,
        "hlogic_T": hlogic_T,
        "x_bar": x_bar,
        "obs_normals": normals,
        "constraint_labels": build_constraint_labels(cfg),
    }


def convert_to_problem_data(
    model_data,
    cfg: ReachAvoidConfig,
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
    term_ineq = G_T.shape[0] + Glogic_T.shape[0]
    logic_row = stage_ineq
    terminal_start = stage_ineq + 1
    nc = stage_ineq + 1 + term_ineq
    D_bin = T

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
    constraint_labels = build_constraint_labels(cfg)

    for t in range(T):
        C_tv[t, :stage_ineq, :] = G[t]
        D_tv[t, :stage_ineq, :] = W[t]
        base_ub[t, :stage_ineq] = h[t]

        D_tv[t, logic_row, 2] = 1.0
        base_lb[t, logic_row] = 0.0
        base_ub[t, logic_row] = 1.0
        fixing_mask[t, logic_row, t] = True

    cursor = terminal_start
    if G_T.shape[0] > 0:
        C_tv[T, cursor:cursor + G_T.shape[0], :] = G_T
        base_ub[T, cursor:cursor + G_T.shape[0]] = h_T
        cursor += G_T.shape[0]
    if Glogic_T.shape[0] > 0:
        C_tv[T, cursor:cursor + Glogic_T.shape[0], :] = Glogic_T
        base_ub[T, cursor:cursor + Glogic_T.shape[0]] = hlogic_T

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
        constraint_labels=constraint_labels,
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
        debug=DebugConfig(
            verbosity=cfg.debug_verbosity,
            jsonl_path=str((ROOT / cfg.debug_jsonl_path).resolve()) if cfg.debug_jsonl_path is not None else None,
            top_k_gaps=cfg.debug_top_k_gaps,
            max_logged_nodes_per_batch=cfg.debug_max_logged_nodes_per_batch,
            snapshot_max_per_solve=cfg.debug_snapshot_max_per_solve,
            snapshot_min_violation=cfg.debug_snapshot_min_violation,
            snapshot_slot_filters=cfg.debug_snapshot_slot_filters,
        ),
    )


def _fixed_bounds_from_branch_solution(prob: ProblemData, branch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lb = np.array(prob.admm.base_lb, copy=True)
    ub = np.array(prob.admm.base_ub, copy=True)
    fixing_mask = np.asarray(prob.admm.fixing_mask, dtype=bool)
    rounded = np.rint(np.asarray(branch)).astype(np.int8)

    for k, val in enumerate(rounded):
        slot_mask = fixing_mask[:, :, k]
        lb[slot_mask] = val
        ub[slot_mask] = val

    return lb, ub


def _trajectory_obstacle_violation(x_traj: np.ndarray, cfg: ReachAvoidConfig) -> np.ndarray:
    pos = np.asarray(x_traj)[:, :2]
    centers, radii = _obstacle_specs_np(cfg)
    dists = np.linalg.norm(pos[:, None, :] - centers[None, :, :], axis=-1)
    return np.maximum(radii[None, :] + cfg.obs_clearance - dists, 0.0)


def _trajectory_min_obstacle_margin(x_traj: np.ndarray, cfg: ReachAvoidConfig) -> float:
    pos = np.asarray(x_traj, dtype=np.float64)[:, :2]
    centers, radii = _obstacle_specs_np(cfg)
    dists = np.linalg.norm(pos[:, None, :] - centers[None, :, :], axis=-1)
    return float(np.min(dists - (radii[None, :] + cfg.obs_clearance)))


def _state_obstacle_margin(x: np.ndarray, cfg: ReachAvoidConfig) -> float:
    pos = np.asarray(x, dtype=np.float64)[:2]
    centers, radii = _obstacle_specs_np(cfg)
    dists = np.linalg.norm(pos[None, :] - centers, axis=-1)
    return float(np.min(dists - (radii + cfg.obs_clearance)))


def _trajectory_merit(x_traj: np.ndarray, cfg: ReachAvoidConfig) -> float:
    x_arr = np.asarray(x_traj, dtype=np.float64)
    vel = x_arr[:, 2:4]
    target = np.asarray(cfg.target_pos, dtype=np.float64)
    terminal_pos_error = float(np.sum((x_arr[-1, :2] - target) ** 2))
    velocity_cost = float(cfg.q_vel * np.sum(vel * vel))
    obstacle_violation = _trajectory_obstacle_violation(x_arr, cfg)
    obstacle_penalty = float(1e5 * np.sum(obstacle_violation * obstacle_violation))
    if cfg.logic_mode == "eventually":
        logic_penalty = float(1e4 * max(1.0 - x_arr[-1, 4], 0.0) ** 2)
    else:
        logic_penalty = float(1e4 * (x_arr[-1, 4] - 1.0) ** 2)
    return cfg.terminal_scale * terminal_pos_error + velocity_cost + obstacle_penalty + logic_penalty


def _control_from_trajectory(x_traj: np.ndarray, cfg: ReachAvoidConfig) -> np.ndarray:
    x_arr = np.asarray(x_traj, dtype=np.float64)
    u = np.zeros((cfg.T, 3), dtype=np.float64)
    if x_arr.shape[0] < 2:
        return u
    usable = min(cfg.T, x_arr.shape[0] - 1)
    dt = float(cfg.dt)
    if dt <= 0.0:
        return u
    u[:usable, :2] = (
        2.0 * (x_arr[1:usable + 1, :2] - x_arr[:usable, :2] - dt * x_arr[:usable, 2:4])
        / (dt * dt)
    )
    u[:usable, 2] = x_arr[1:usable + 1, 4] - x_arr[:usable, 4]
    return u


def _prepare_nominal_control(
    x_traj: np.ndarray,
    cfg: ReachAvoidConfig,
    u_bar: Optional[np.ndarray] = None,
) -> np.ndarray:
    if u_bar is None:
        return _control_from_trajectory(x_traj, cfg)
    u_arr = np.asarray(u_bar, dtype=np.float64)
    if u_arr.shape != (cfg.T, 3) or not np.all(np.isfinite(u_arr)):
        return _control_from_trajectory(x_traj, cfg)
    return np.array(u_arr, copy=True)


def _line_search_trajectory_update(
    x0: np.ndarray,
    current_nominal_x: np.ndarray,
    current_nominal_u: np.ndarray,
    candidate_x: np.ndarray,
    candidate_u: np.ndarray,
    cfg: ReachAvoidConfig,
    decay: float = 0.5,
    min_alpha: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    current_nominal_x = np.asarray(current_nominal_x, dtype=np.float64)
    current_nominal_u = _prepare_nominal_control(current_nominal_x, cfg, current_nominal_u)
    candidate_x = np.asarray(candidate_x, dtype=np.float64)
    candidate_u = _prepare_nominal_control(candidate_x, cfg, candidate_u)
    current_merit = _trajectory_merit(current_nominal_x, cfg)
    alpha = 1.0

    while alpha >= min_alpha:
        trial = current_nominal_x + alpha * (candidate_x - current_nominal_x)
        trial = np.asarray(prepare_nominal_trajectory(x0, cfg, x_bar=trial), dtype=np.float64)
        trial_merit = _trajectory_merit(trial, cfg)
        if trial_merit <= current_merit:
            trial_u = current_nominal_u + alpha * (candidate_u - current_nominal_u)
            return trial, np.asarray(trial_u, dtype=np.float64), float(alpha), float(trial_merit)
        alpha *= decay

    return current_nominal_x, current_nominal_u, 0.0, float(current_merit)


def _line_search_nominal_update(
    x0: np.ndarray,
    current_nominal: np.ndarray,
    candidate_x: np.ndarray,
    cfg: ReachAvoidConfig,
    decay: float = 0.5,
    min_alpha: float = 1e-2,
) -> tuple[np.ndarray, float, float]:
    current_u = _control_from_trajectory(current_nominal, cfg)
    candidate_u = _control_from_trajectory(candidate_x, cfg)
    updated_x, _, alpha, merit = _line_search_trajectory_update(
        x0=x0,
        current_nominal_x=current_nominal,
        current_nominal_u=current_u,
        candidate_x=candidate_x,
        candidate_u=candidate_u,
        cfg=cfg,
        decay=decay,
        min_alpha=min_alpha,
    )
    return updated_x, alpha, merit


def _shift_nominal_for_mpc(
    x0_next: np.ndarray,
    planned_x: np.ndarray,
    cfg: ReachAvoidConfig,
) -> np.ndarray:
    shifted = np.concatenate([np.asarray(planned_x)[1:], np.asarray(planned_x)[-1:]], axis=0)
    return np.asarray(prepare_nominal_trajectory(x0_next, cfg, x_bar=shifted), dtype=np.float64)


def _shift_control_for_mpc(planned_u: np.ndarray, cfg: ReachAvoidConfig) -> np.ndarray:
    u_arr = _prepare_nominal_control(np.zeros((cfg.T + 1, 5), dtype=np.float64), cfg, planned_u)
    if u_arr.shape[0] == 0:
        return u_arr
    return np.concatenate([u_arr[1:], u_arr[-1:]], axis=0)


def _target_reached(x: np.ndarray, cfg: ReachAvoidConfig) -> bool:
    pos_err = np.max(np.abs(np.asarray(x)[:2] - np.asarray(cfg.target_pos, dtype=np.float64)))
    logic_ok = float(np.asarray(x)[4]) >= 1.0 - 1e-6 if cfg.logic_mode == "eventually" else abs(float(np.asarray(x)[4]) - 1.0) <= 1e-6
    return bool(pos_err <= cfg.target_tol and logic_ok)


def solve_reach_avoid_bnb(
    cfg: ReachAvoidConfig,
    x0: Optional[np.ndarray] = None,
    rho0: float = 0.1,
    admm_max_iterations: int = 800,
    admm_rho_update_frequency: int = 10_000,
    admm_solver_mode: str = "hybrid",
    Np: int = 1,
    Ns: int = 1,
    bnb_max_iter: int = 64,
    time_limit: float = 120.0,
    nominal_side: float = +1.0,
    x_bar: Optional[np.ndarray] = None,
    reset_debug_trace: bool = True,
) -> ReachAvoidBnBSolution:
    if x0 is None:
        x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        x0 = np.asarray(x0, dtype=np.float64)

    model_data = build_reach_avoid_subproblem(x0, cfg, x_bar=x_bar, nominal_side=nominal_side)
    initial_x_traj = np.asarray(model_data["x_bar"])
    debug_jsonl = None if cfg.debug_jsonl_path is None else str((ROOT / cfg.debug_jsonl_path).resolve())
    if debug_jsonl is not None and reset_debug_trace:
        Path(debug_jsonl).write_text("", encoding="utf-8")
    if debug_jsonl is not None:
        _emit_model_debug(cfg, model_data, debug_jsonl)
    prob = convert_to_problem_data(
        model_data,
        cfg=cfg,
        rho0=rho0,
        max_iterations=admm_max_iterations,
        rho_update_frequency=admm_rho_update_frequency,
        admm_solver_mode=admm_solver_mode,
    )
    # Primal heuristics are kept as standalone experimental utilities, but the
    # main BnB flow intentionally starts without a heuristic incumbent.
    initial_incumbent = None
    incumbent = bnb_solve(
        prob,
        Np=Np,
        Ns=Ns,
        max_iter=bnb_max_iter,
        time_limit=time_limit,
        initial_incumbent=initial_incumbent,
        allow_approx_maxiter_pruning=cfg.allow_approx_maxiter_pruning,
        approx_maxiter_primal_tol=cfg.approx_maxiter_primal_tol,
        approx_maxiter_dual_tol=cfg.approx_maxiter_dual_tol,
        approx_maxiter_violation_tol=cfg.approx_maxiter_violation_tol,
        incumbent_feas_tol=cfg.incumbent_feas_tol,
        stop_on_first_incumbent=cfg.stop_on_first_incumbent,
        incumbent_objective_target=cfg.incumbent_objective_target,
    )

    if incumbent.solution is None:
        return ReachAvoidBnBSolution(
            cfg=cfg,
            x0=x0,
            objective=float(incumbent.obj),
            incumbent_found=False,
            branch=None,
            initial_x_traj=initial_x_traj,
            x_traj=None,
            u_traj=None,
            w_traj=None,
            y_traj=None,
            admm_status=None,
            admm_num_iters=None,
            incumbent_terminal_state=None,
        )

    x_term, branch = incumbent.solution
    branch = np.asarray(branch, dtype=np.float64)
    fixed_lb, fixed_ub = _fixed_bounds_from_branch_solution(prob, branch)

    adapter = SolverAdapter(prob, batch_size=1)
    full: FixedADMMResult = adapter.solve_fixed_admm(fixed_lb, fixed_ub)

    return ReachAvoidBnBSolution(
        cfg=cfg,
        x0=x0,
        objective=float(incumbent.obj),
        incumbent_found=True,
        branch=branch,
        initial_x_traj=initial_x_traj,
        x_traj=np.asarray(full.x),
        u_traj=np.asarray(full.u),
        w_traj=np.asarray(full.w),
        y_traj=np.asarray(full.y),
        admm_status=QPStatus(full.status).name,
        admm_num_iters=int(full.num_iters),
        incumbent_terminal_state=np.asarray(x_term),
    )


def solve_reach_avoid_scp(
    cfg: ReachAvoidConfig,
    x0: Optional[np.ndarray] = None,
    rho0: float = 0.1,
    admm_max_iterations: int = 800,
    admm_rho_update_frequency: int = 10_000,
    admm_solver_mode: str = "hybrid",
    Np: int = 1,
    Ns: int = 1,
    bnb_max_iter: int = 64,
    time_limit: float = 120.0,
    nominal_side: float = +1.0,
    x_bar_init: Optional[np.ndarray] = None,
    u_bar_init: Optional[np.ndarray] = None,
    scp_max_iterations: int = 4,
    scp_step_tol: float = 1e-3,
    line_search_decay: float = 0.5,
    line_search_min_alpha: float = 1e-2,
    reset_debug_trace: bool = True,
) -> ReachAvoidSCPSolution:
    if x0 is None:
        x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        x0 = np.asarray(x0, dtype=np.float64)

    nominal = np.asarray(prepare_nominal_trajectory(x0, cfg, x_bar=x_bar_init, side=nominal_side), dtype=np.float64)
    nominal_u = _prepare_nominal_control(nominal, cfg, u_bar_init)
    nominal_history: List[np.ndarray] = [np.array(nominal, copy=True)]
    line_search_alphas: List[float] = []
    iteration_solutions: List[ReachAvoidBnBSolution] = []
    accepted_x_traj: Optional[np.ndarray] = np.array(nominal, copy=True)
    accepted_u_traj: Optional[np.ndarray] = np.array(nominal_u, copy=True)
    converged = False

    for it in range(max(1, scp_max_iterations)):
        plan = solve_reach_avoid_bnb(
            cfg=cfg,
            x0=x0,
            rho0=rho0,
            admm_max_iterations=admm_max_iterations,
            admm_rho_update_frequency=admm_rho_update_frequency,
            admm_solver_mode=admm_solver_mode,
            Np=Np,
            Ns=Ns,
            bnb_max_iter=bnb_max_iter,
            time_limit=time_limit,
            nominal_side=nominal_side,
            x_bar=nominal,
            reset_debug_trace=bool(reset_debug_trace and it == 0),
        )
        iteration_solutions.append(plan)
        if plan.x_traj is None or plan.u_traj is None:
            break

        updated_nominal, updated_u, alpha, _ = _line_search_trajectory_update(
            x0=x0,
            current_nominal_x=nominal,
            current_nominal_u=nominal_u,
            candidate_x=plan.x_traj,
            candidate_u=plan.u_traj,
            cfg=cfg,
            decay=line_search_decay,
            min_alpha=line_search_min_alpha,
        )
        line_search_alphas.append(alpha)
        nominal_history.append(np.array(updated_nominal, copy=True))
        accepted_x_traj = np.array(updated_nominal, copy=True)
        accepted_u_traj = np.array(updated_u, copy=True)
        delta = float(np.max(np.abs(updated_nominal - nominal)))
        nominal = updated_nominal
        nominal_u = updated_u
        if alpha <= 0.0 or delta <= scp_step_tol:
            converged = True
            break

    final_solution = iteration_solutions[-1]
    return ReachAvoidSCPSolution(
        cfg=cfg,
        x0=x0,
        nominal_history=nominal_history,
        line_search_alphas=line_search_alphas,
        iteration_solutions=iteration_solutions,
        final_solution=final_solution,
        converged=converged,
        accepted_x_traj=accepted_x_traj,
        accepted_u_traj=accepted_u_traj,
    )


def solve_reach_avoid_mpc(
    cfg: ReachAvoidConfig,
    x0: Optional[np.ndarray] = None,
    rho0: float = 0.1,
    admm_max_iterations: int = 800,
    admm_rho_update_frequency: int = 10_000,
    admm_solver_mode: str = "hybrid",
    Np: int = 1,
    Ns: int = 1,
    bnb_max_iter: int = 64,
    time_limit: float = 120.0,
    nominal_side: float = +1.0,
    scp_max_iterations: int = 4,
    scp_step_tol: float = 1e-3,
    line_search_decay: float = 0.5,
    line_search_min_alpha: float = 1e-2,
    mpc_steps: int = 8,
) -> ReachAvoidMPCSolution:
    if x0 is None:
        current_x = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        current_x = np.asarray(x0, dtype=np.float64)

    nominal = None
    nominal_u = None
    executed_x = [np.array(current_x, copy=True)]
    executed_u: List[np.ndarray] = []
    scp_solutions: List[ReachAvoidSCPSolution] = []
    reached_target = False

    for step in range(max(1, mpc_steps)):
        scp_solution = solve_reach_avoid_scp(
            cfg=cfg,
            x0=current_x,
            rho0=rho0,
            admm_max_iterations=admm_max_iterations,
            admm_rho_update_frequency=admm_rho_update_frequency,
            admm_solver_mode=admm_solver_mode,
            Np=Np,
            Ns=Ns,
            bnb_max_iter=bnb_max_iter,
            time_limit=time_limit,
            nominal_side=nominal_side,
            x_bar_init=nominal,
            u_bar_init=nominal_u,
            scp_max_iterations=scp_max_iterations,
            scp_step_tol=scp_step_tol,
            line_search_decay=line_search_decay,
            line_search_min_alpha=line_search_min_alpha,
            reset_debug_trace=(step == 0),
        )
        scp_solutions.append(scp_solution)
        plan = scp_solution.final_solution
        if plan.x_traj is None or plan.u_traj is None or plan.x_traj.shape[0] < 2 or plan.u_traj.shape[0] < 1:
            break

        execution_traj = scp_solution.accepted_x_traj if scp_solution.accepted_x_traj is not None else plan.x_traj
        execution_u = scp_solution.accepted_u_traj if scp_solution.accepted_u_traj is not None else plan.u_traj
        if execution_traj is None or execution_traj.shape[0] < 2:
            break
        if execution_u is None or execution_u.shape[0] < 1:
            break
        if _trajectory_min_obstacle_margin(execution_traj, cfg) < cfg.mpc_execute_clearance_tol:
            break
        u0 = np.asarray(execution_u[0], dtype=np.float64)
        x_next = np.asarray(execution_traj[1], dtype=np.float64)
        if _state_obstacle_margin(x_next, cfg) < cfg.mpc_execute_clearance_tol:
            break
        executed_u.append(u0)
        executed_x.append(x_next)
        reached_target = _target_reached(x_next, cfg)
        if reached_target:
            current_x = x_next
            break

        nominal = _shift_nominal_for_mpc(x_next, execution_traj, cfg)
        nominal_u = _shift_control_for_mpc(execution_u, cfg)
        current_x = x_next

    executed_u_arr = np.asarray(executed_u, dtype=np.float64) if executed_u else np.zeros((0, 3), dtype=np.float64)
    executed_x_arr = np.asarray(executed_x, dtype=np.float64)
    return ReachAvoidMPCSolution(
        cfg=cfg,
        x0=np.asarray(executed_x[0], dtype=np.float64),
        executed_x_traj=executed_x_arr,
        executed_u_traj=executed_u_arr,
        scp_solutions=scp_solutions,
        reached_target=reached_target,
    )


def _draw_obstacles(ax, cfg: ReachAvoidConfig) -> None:
    import matplotlib.patches as patches

    centers, radii = _obstacle_specs_np(cfg)
    for idx, (center, radius) in enumerate(zip(centers, radii)):
        ax.add_patch(
            patches.Circle(
                center,
                radius,
                color="salmon",
                alpha=0.45,
                label="Obstacle" if idx == 0 else None,
            )
        )
        if cfg.obs_clearance > 0.0:
            ax.add_patch(
                patches.Circle(
                    center,
                    radius + cfg.obs_clearance,
                    edgecolor="salmon",
                    facecolor="none",
                    linestyle="--",
                    linewidth=1.5,
                    label="Clearance Boundary" if idx == 0 else None,
                )
            )


def plot_reach_avoid_bnb_solution(solution: ReachAvoidBnBSolution, output_path: str | Path, show: bool = False) -> Path:
    if solution.x_traj is None:
        raise ValueError("Cannot plot a solution before any trajectory is available.")

    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    x = np.asarray(solution.x_traj)
    x_init = None if solution.initial_x_traj is None else np.asarray(solution.initial_x_traj)
    cfg = solution.cfg

    fig, ax = plt.subplots(figsize=(8, 8))
    _draw_obstacles(ax, cfg)
    ax.add_patch(
        patches.Rectangle(
            (cfg.target_pos[0] - cfg.target_tol, cfg.target_pos[1] - cfg.target_tol),
            2.0 * cfg.target_tol,
            2.0 * cfg.target_tol,
            edgecolor="forestgreen",
            facecolor="none",
            linewidth=2.0,
            label="Target Box",
        )
    )
    if x_init is not None:
        ax.plot(
            x_init[:, 0],
            x_init[:, 1],
            "--",
            color="0.45",
            linewidth=1.8,
            alpha=0.9,
            label="Initial Trajectory",
        )
    ax.plot(x[:, 0], x[:, 1], ".-", color="tab:blue", linewidth=2.0, label="Trajectory")
    ax.plot(solution.x0[0], solution.x0[1], "ko", markersize=8, label="Start")
    ax.plot(x[-1, 0], x[-1, 1], "o", color="tab:red", markersize=8, label="End")
    ax.grid(True)
    ax.axis("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title_prefix = "BnB-ADMM Reach-Avoid Trajectory" if solution.incumbent_found else "Last Explored BnB Node Trajectory"
    ax.set_title(f"{title_prefix} | obj={solution.objective:.4f}")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return output_path


def plot_reach_avoid_scp_solution(solution: ReachAvoidSCPSolution, output_path: str | Path, show: bool = False) -> Path:
    raw_solution = solution.final_solution
    if raw_solution.x_traj is None:
        raise ValueError("Cannot plot a SCP solution before any raw BnB trajectory is available.")

    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = solution.cfg
    raw_x = np.asarray(raw_solution.x_traj)
    accepted_x = None if solution.accepted_x_traj is None else np.asarray(solution.accepted_x_traj)

    fig, ax = plt.subplots(figsize=(8, 8))
    _draw_obstacles(ax, cfg)
    ax.add_patch(
        patches.Rectangle(
            (cfg.target_pos[0] - cfg.target_tol, cfg.target_pos[1] - cfg.target_tol),
            2.0 * cfg.target_tol,
            2.0 * cfg.target_tol,
            edgecolor="forestgreen",
            facecolor="none",
            linewidth=2.0,
            label="Target Box",
        )
    )
    ax.plot(
        raw_x[:, 0],
        raw_x[:, 1],
        ".--",
        color="0.45",
        linewidth=1.5,
        markersize=3,
        alpha=0.9,
        label="Raw BnB-QP Trajectory",
    )
    if accepted_x is not None:
        ax.plot(
            accepted_x[:, 0],
            accepted_x[:, 1],
            "o-",
            color="tab:blue",
            linewidth=2.4,
            markersize=4,
            label="Accepted SCP Trajectory",
        )
        end_x = accepted_x[-1]
    else:
        end_x = raw_x[-1]
    ax.plot(solution.x0[0], solution.x0[1], "ko", markersize=8, label="Start")
    ax.plot(end_x[0], end_x[1], "o", color="tab:red", markersize=8, label="End")
    ax.grid(True)
    ax.axis("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(
        f"SCP Reach-Avoid | iterations={len(solution.iteration_solutions)} "
        f"converged={int(solution.converged)}"
    )
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return output_path


def plot_reach_avoid_mpc_solution(solution: ReachAvoidMPCSolution, output_path: str | Path, show: bool = False) -> Path:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = solution.cfg
    x_exec = np.asarray(solution.executed_x_traj)
    last_plan = None if not solution.scp_solutions else solution.scp_solutions[-1].final_solution
    last_accepted = None if not solution.scp_solutions else solution.scp_solutions[-1].accepted_x_traj

    fig, ax = plt.subplots(figsize=(8, 8))
    _draw_obstacles(ax, cfg)
    ax.add_patch(
        patches.Rectangle(
            (cfg.target_pos[0] - cfg.target_tol, cfg.target_pos[1] - cfg.target_tol),
            2.0 * cfg.target_tol,
            2.0 * cfg.target_tol,
            edgecolor="forestgreen",
            facecolor="none",
            linewidth=2.0,
            label="Target Box",
        )
    )
    if last_plan is not None and last_plan.x_traj is not None:
        raw_x = np.asarray(last_plan.x_traj)
        ax.plot(
            raw_x[:, 0],
            raw_x[:, 1],
            ".--",
            color="0.45",
            linewidth=1.5,
            markersize=3,
            alpha=0.9,
            label="Last Raw BnB-QP Trajectory",
        )
    if last_accepted is not None:
        accepted_x = np.asarray(last_accepted)
        ax.plot(
            accepted_x[:, 0],
            accepted_x[:, 1],
            "o-",
            color="tab:blue",
            linewidth=2.2,
            markersize=3.5,
            label="Last Accepted SCP Trajectory",
        )
    ax.plot(x_exec[:, 0], x_exec[:, 1], "o-", color="tab:orange", linewidth=2.4, label="Executed MPC Trajectory")
    ax.plot(solution.x0[0], solution.x0[1], "ko", markersize=8, label="Start")
    ax.plot(x_exec[-1, 0], x_exec[-1, 1], "o", color="tab:red", markersize=8, label="Current State")
    ax.grid(True)
    ax.axis("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(
        f"MPC Reach-Avoid | steps={max(0, x_exec.shape[0] - 1)} "
        f"target_reached={int(solution.reached_target)}"
    )
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return output_path
