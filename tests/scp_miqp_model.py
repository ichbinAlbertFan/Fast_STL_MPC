import jax
import jax.numpy as jnp
from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass
class SCPMIQPConfig:
    T: int = 40
    dt: float = 0.2
    v_max: float = 2.0
    a_max: float = 3.0
    target_pos: Tuple[float, float] = (5.0, 5.0)
    target_tol: float = 1.0
    obs_c: Tuple[float, float] = (2.5, 2.5)
    obs_r: float = 1.0
    obs_clearance: float = 0.05
    nominal_obs_pad: float = 0.05
    obstacle_eps: float = 1e-5
    big_m: float = 100.0
    pos_tr_radius: float = 0.75
    vel_tr_radius: float = 3.0
    trust_region_start: int = 1
    q_vel: float = 0.1
    r_acc: float = 0.1
    r_logic: float = 1e-4
    terminal_scale: float = 10.0
    trust_weight_pos: float = 2.0
    trust_weight_vel: float = 0.5
    trust_weight_logic: float = 0.0
    logic_mode: str = "eventually"


def build_dynamics(cfg: SCPMIQPConfig):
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


def _default_obstacle_direction(
    cfg: SCPMIQPConfig,
    start: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    c = jnp.array(cfg.obs_c, dtype=jnp.float64)
    pg = jnp.array(cfg.target_pos, dtype=jnp.float64)
    primary = pg - c
    if start is not None:
        secondary = start - c
        primary = jax.lax.cond(
            jnp.linalg.norm(primary) >= 1e-8,
            lambda _: primary,
            lambda _: secondary,
            operand=None,
        )
    return _normalize(primary)


def _project_positions_outside_obstacle(
    p: jnp.ndarray,
    cfg: SCPMIQPConfig,
    min_dist: float,
    fallback_dir: Optional[jnp.ndarray] = None,
):
    c = jnp.array(cfg.obs_c, dtype=jnp.float64)
    if fallback_dir is None:
        fallback_dir = _default_obstacle_direction(cfg, start=p[0])

    diffs = p - c[None, :]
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
    projected = c[None, :] + jnp.maximum(dists, min_dist)[:, None] * normals
    return projected, normals, dists


def sanitize_nominal_trajectory(x_bar: jnp.ndarray, cfg: SCPMIQPConfig) -> jnp.ndarray:
    x_bar = jnp.asarray(x_bar, dtype=jnp.float64)
    r_nominal = cfg.obs_r + cfg.obs_clearance + cfg.nominal_obs_pad
    p_safe, _, _ = _project_positions_outside_obstacle(x_bar[:, :2], cfg, min_dist=r_nominal)

    v_safe = jnp.zeros((cfg.T + 1, 2), dtype=jnp.float64)
    v_safe = v_safe.at[:-1].set((p_safe[1:] - p_safe[:-1]) / cfg.dt)

    x_safe = x_bar.at[:, :2].set(p_safe)
    x_safe = x_safe.at[:, 2:4].set(v_safe)
    return x_safe


def make_safe_nominal_path(x0: jnp.ndarray, cfg: SCPMIQPConfig, side: float = +1.0) -> jnp.ndarray:
    T = cfg.T
    p0 = x0[:2]
    pg = jnp.array(cfg.target_pos, dtype=jnp.float64)
    c = jnp.array(cfg.obs_c, dtype=jnp.float64)
    r = cfg.obs_r + cfg.obs_clearance + max(cfg.nominal_obs_pad, 0.5)

    chord = pg - p0
    chord_dir = _normalize(chord)
    perp = jnp.array([-chord_dir[1], chord_dir[0]], dtype=jnp.float64)
    waypoint = c + side * r * perp

    ts = jnp.linspace(0.0, 1.0, T + 1)
    split = 0.5

    def interp_piece(t):
        def first_half():
            alpha = t / split
            return (1.0 - alpha) * p0 + alpha * waypoint

        def second_half():
            alpha = (t - split) / (1.0 - split)
            return (1.0 - alpha) * waypoint + alpha * pg

        return jax.lax.cond(t <= split, first_half, second_half)

    p_nom = jax.vmap(interp_piece)(ts)
    v_nom = jnp.zeros((T + 1, 2), dtype=jnp.float64)
    s_nom = jnp.zeros((T + 1, 1), dtype=jnp.float64)
    x_nom = jnp.concatenate([p_nom, v_nom, s_nom], axis=1)
    return sanitize_nominal_trajectory(x_nom, cfg)


def compute_obstacle_halfspaces(
    p_bar: jnp.ndarray,
    cfg: SCPMIQPConfig,
    fallback_dir: Optional[jnp.ndarray] = None,
):
    r_safe = cfg.obs_r + cfg.obs_clearance

    if fallback_dir is None:
        fallback_dir = _default_obstacle_direction(cfg, start=p_bar[0])

    _, normals, _ = _project_positions_outside_obstacle(
        p_bar,
        cfg,
        min_dist=r_safe,
        fallback_dir=fallback_dir,
    )
    c = jnp.array(cfg.obs_c, dtype=jnp.float64)

    G_obs = jnp.zeros((cfg.T + 1, 1, 5), dtype=jnp.float64)
    G_obs = G_obs.at[:, 0, 0].set(-normals[:, 0])
    G_obs = G_obs.at[:, 0, 1].set(-normals[:, 1])
    h_obs = -(jnp.sum(normals * c[None, :], axis=1) + r_safe)
    return G_obs, h_obs[:, None], normals


def build_stage_inequalities(x_bar: jnp.ndarray, cfg: SCPMIQPConfig):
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
            rows_h += [jnp.array(v_max), jnp.array(v_max)]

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

        rows_G += [G_obs_full[t, 0]]
        rows_W += [jnp.zeros((3,), dtype=jnp.float64)]
        rows_h += [h_obs_full[t, 0]]

        pxb, pyb, vxb, vyb = x_bar[t, 0], x_bar[t, 1], x_bar[t, 2], x_bar[t, 3]
        dp = cfg.pos_tr_radius
        dv = cfg.vel_tr_radius
        tr_slack = 1e6 if t < cfg.trust_region_start else 0.0

        gpx = jnp.zeros((5,), dtype=jnp.float64).at[0].set(1.0)
        gpy = jnp.zeros((5,), dtype=jnp.float64).at[1].set(1.0)
        gvx = jnp.zeros((5,), dtype=jnp.float64).at[2].set(1.0)
        gvy = jnp.zeros((5,), dtype=jnp.float64).at[3].set(1.0)
        rows_G += [gpx, -gpx, gpy, -gpy, gvx, -gvx, gvy, -gvy]
        rows_W += [jnp.zeros((3,), dtype=jnp.float64) for _ in range(8)]
        rows_h += [
            jnp.array(pxb + dp + tr_slack), jnp.array(-pxb + dp + tr_slack),
            jnp.array(pyb + dp + tr_slack), jnp.array(-pyb + dp + tr_slack),
            jnp.array(vxb + dv + tr_slack), jnp.array(-vxb + dv + tr_slack),
            jnp.array(vyb + dv + tr_slack), jnp.array(-vyb + dv + tr_slack),
        ]

        G_list.append(jnp.stack(rows_G, axis=0))
        W_list.append(jnp.stack(rows_W, axis=0))
        h_list.append(jnp.stack(rows_h, axis=0))

    G = jnp.stack(G_list, axis=0)
    W = jnp.stack(W_list, axis=0)
    h = jnp.stack(h_list, axis=0)

    term_rows_G = [G_obs_full[T, 0]]
    term_rows_h = [h_obs_full[T, 0]]
    pxb, pyb, vxb, vyb = x_bar[T, 0], x_bar[T, 1], x_bar[T, 2], x_bar[T, 3]
    dp = cfg.pos_tr_radius
    dv = cfg.vel_tr_radius
    gpx = jnp.zeros((5,), dtype=jnp.float64).at[0].set(1.0)
    gpy = jnp.zeros((5,), dtype=jnp.float64).at[1].set(1.0)
    gvx = jnp.zeros((5,), dtype=jnp.float64).at[2].set(1.0)
    gvy = jnp.zeros((5,), dtype=jnp.float64).at[3].set(1.0)
    term_rows_G += [gpx, -gpx, gpy, -gpy, gvx, -gvx, gvy, -gvy]
    term_rows_h += [
        jnp.array(pxb + dp), jnp.array(-pxb + dp),
        jnp.array(pyb + dp), jnp.array(-pyb + dp),
        jnp.array(vxb + dv), jnp.array(-vxb + dv),
        jnp.array(vyb + dv), jnp.array(-vyb + dv),
    ]
    return G, W, h, jnp.stack(term_rows_G, axis=0), jnp.stack(term_rows_h, axis=0), normals


def build_costs(x_bar: jnp.ndarray, cfg: SCPMIQPConfig):
    T = cfg.T
    Q_stage = jnp.diag(jnp.array([
        cfg.trust_weight_pos,
        cfg.trust_weight_pos,
        cfg.q_vel + cfg.trust_weight_vel,
        cfg.q_vel + cfg.trust_weight_vel,
        cfg.trust_weight_logic,
    ], dtype=jnp.float64))
    R_stage = jnp.diag(jnp.array([cfg.r_acc, cfg.r_acc, cfg.r_logic], dtype=jnp.float64))
    q = jax.vmap(lambda x: -Q_stage @ x)(x_bar[:-1])
    r = jnp.zeros((T, 3), dtype=jnp.float64)
    P_term = cfg.terminal_scale * Q_stage
    q_T = -P_term @ x_bar[T]
    Q = jnp.tile(Q_stage[None, :, :], (T, 1, 1))
    R = jnp.tile(R_stage[None, :, :], (T, 1, 1))
    return Q, q, R, r, P_term, q_T


def build_terminal_logic_constraints(cfg: SCPMIQPConfig):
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


def build_scp_miqp_subproblem(
    x0: jnp.ndarray,
    cfg: SCPMIQPConfig,
    x_bar: Optional[jnp.ndarray] = None,
    nominal_side: float = +1.0,
) -> Dict[str, jnp.ndarray]:
    x0 = jnp.asarray(x0, dtype=jnp.float64)
    if x_bar is None:
        x_bar = make_safe_nominal_path(x0, cfg, side=nominal_side)
    else:
        x_bar = sanitize_nominal_trajectory(x_bar, cfg)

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
    }
