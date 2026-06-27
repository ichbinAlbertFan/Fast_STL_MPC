from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reach_avoid_bnb import (
    ReachAvoidConfig,
    build_reach_avoid_subproblem,
    compute_obstacle_halfspaces,
    make_nominal_path,
    sanitize_nominal_trajectory,
)


def test_nominal_path_is_projected_outside_obstacle():
    cfg = ReachAvoidConfig(
        T=20,
        target_pos=(5.0, 5.0),
        obs_c=(2.5, 2.5),
        obs_r=1.0,
        obs_clearance=0.0,
        nominal_obs_pad=0.05,
    )
    x0 = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)

    x_bar = make_nominal_path(x0, cfg, side=+1.0)
    dists = np.linalg.norm(np.asarray(x_bar[:, :2]) - np.asarray(cfg.obs_c)[None, :], axis=1)

    assert np.all(dists >= cfg.obs_r + cfg.obs_clearance + cfg.nominal_obs_pad - 1e-8)


def test_halfspace_linearization_is_finite_at_obstacle_center():
    cfg = ReachAvoidConfig(
        T=4,
        obs_c=(1.0, -2.0),
        obs_r=0.75,
        obstacle_eps=1e-5,
    )
    p_bar = jnp.tile(jnp.array(cfg.obs_c, dtype=jnp.float64), (cfg.T + 1, 1))

    G_obs, h_obs, normals = compute_obstacle_halfspaces(p_bar, cfg)

    assert np.isfinite(np.asarray(G_obs)).all()
    assert np.isfinite(np.asarray(h_obs)).all()
    assert np.isfinite(np.asarray(normals)).all()
    assert np.allclose(np.linalg.norm(np.asarray(normals), axis=-1), 1.0, atol=1e-8)


def test_infeasible_nominal_is_sanitized_before_subproblem_build():
    cfg = ReachAvoidConfig(
        T=6,
        obs_c=(2.0, 0.0),
        obs_r=0.5,
        obs_clearance=0.1,
        nominal_obs_pad=0.05,
    )
    x_bar_bad = jnp.zeros((cfg.T + 1, 5), dtype=jnp.float64)
    x_bar_bad = x_bar_bad.at[:, 0].set(cfg.obs_c[0])
    x_bar_bad = x_bar_bad.at[:, 1].set(cfg.obs_c[1])

    x_bar_safe = sanitize_nominal_trajectory(x_bar_bad, cfg)
    dists = np.linalg.norm(np.asarray(x_bar_safe[:, :2]) - np.asarray(cfg.obs_c)[None, :], axis=1)
    min_dist = cfg.obs_r + cfg.obs_clearance + cfg.nominal_obs_pad
    assert np.all(dists >= min_dist - 1e-8)

    model_data = build_reach_avoid_subproblem(jnp.zeros((5,), dtype=jnp.float64), cfg, x_bar=x_bar_bad)
    model_x_bar = np.asarray(model_data["x_bar"])
    model_dists = np.linalg.norm(model_x_bar[:, :2] - np.asarray(cfg.obs_c)[None, :], axis=1)
    assert np.all(model_dists >= min_dist - 1e-8)
    assert np.isfinite(np.asarray(model_data["G"])).all()
    assert np.isfinite(np.asarray(model_data["h"])).all()


def test_multiple_obstacles_are_linearized_and_labeled():
    cfg = ReachAvoidConfig(
        T=3,
        obstacles=((1.0, 0.0, 0.25), (2.0, 1.0, 0.4)),
        obs_clearance=0.1,
        nominal_obs_pad=0.05,
    )
    x0 = jnp.zeros((5,), dtype=jnp.float64)
    model_data = build_reach_avoid_subproblem(x0, cfg)

    assert np.asarray(model_data["obs_normals"]).shape == (cfg.T + 1, 2, 2)
    assert "obstacle_halfspace_0" in model_data["constraint_labels"]
    assert "obstacle_halfspace_1" in model_data["constraint_labels"]
    assert "terminal_obstacle_halfspace_0" in model_data["constraint_labels"]
    assert "terminal_obstacle_halfspace_1" in model_data["constraint_labels"]

    x_bar = np.asarray(model_data["x_bar"])
    centers = np.asarray([[1.0, 0.0], [2.0, 1.0]], dtype=np.float64)
    radii = np.asarray([0.25, 0.4], dtype=np.float64) + cfg.obs_clearance + cfg.nominal_obs_pad
    dists = np.linalg.norm(x_bar[:, None, :2] - centers[None, :, :], axis=-1)

    assert np.all(dists >= radii[None, :] - 1e-8)
