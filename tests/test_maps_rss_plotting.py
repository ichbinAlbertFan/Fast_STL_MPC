from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jax.numpy as jnp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import maps_rss_mvp as mvp
from primal_dual_ilqr.maps_rss import MapsResult, MapsStatus


def _fake_batched_result(scene: mvp.Scene) -> MapsResult:
    trajectory = mvp.corridor_anchor(scene.base, scene.schedules[0].side)
    T = scene.base.A.shape[0]
    m_cap = scene.nodes[0].C.shape[1]
    return MapsResult(
        x=jnp.asarray(trajectory[None, ...]),
        u=jnp.zeros((1, T, 2), dtype=jnp.float64),
        w=jnp.zeros((1, T + 1, m_cap), dtype=jnp.float64),
        y=jnp.zeros((1, T + 1, m_cap), dtype=jnp.float64),
        iterations=jnp.asarray([17], dtype=jnp.int32),
        primal_residual=jnp.asarray([1e-6]),
        dual_residual=jnp.asarray([2e-6]),
        status=jnp.asarray(
            [MapsStatus.VALIDATED_FEASIBLE], dtype=jnp.int32
        ),
        objective=jnp.asarray([4.25]),
    )


def test_plot_scene_results_has_required_legend_and_metrics(
    tmp_path, monkeypatch
):
    scene = mvp.make_scene("simple", T=8, batch_size=1, seed=7)
    results = _fake_batched_result(scene)
    summary = {
        "method": "exact",
        "total_ms": 12.5,
        "time_first_valid_ms": 8.25,
    }
    monkeypatch.setattr(
        mvp,
        "validate_scene_result",
        lambda scene, index, result, tolerance: (True, 0.125),
    )
    real_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: None)

    output_path = tmp_path / "simple_trajectories.png"
    try:
        returned = mvp.plot_scene_results(
            scene,
            [summary],
            {"exact": results},
            output_path,
            methods=("exact",),
        )
        figure = plt.gcf()
        labels = {
            label
            for axis in figure.axes
            for label in axis.get_legend_handles_labels()[1]
        }
        titles = " ".join(axis.get_title() for axis in figure.axes)
    finally:
        real_close("all")

    assert returned == output_path
    assert output_path.stat().st_size > 1_000
    assert {
        "Planned path",
        "Obstacle",
        "Nominal safety boundary",
        "Target region",
        "Target center",
        "Agent (start)",
        "Planned end",
    } <= labels
    assert "Solve: 12.5 ms" in titles
    assert "End-to-end: 12.5 ms" in titles
    assert "First valid (E2E): 8.2 ms" in titles
    assert "Objective: 4.25" in titles
    assert "Clearance: 0.1250" in titles
