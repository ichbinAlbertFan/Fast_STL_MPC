from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jax.numpy as jnp
import numpy as np
import pytest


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


@pytest.mark.parametrize(
    ("objective_offset", "objective_text"),
    (
        (0.0, "Objective: 4.25"),
        (1.5, "Tracking objective: 5.75"),
    ),
)
def test_plot_scene_results_has_required_legend_and_metrics(
    tmp_path, monkeypatch, objective_offset, objective_text
):
    scene = replace(
        mvp.make_scene("simple", T=8, batch_size=1, seed=7),
        objective_offset=objective_offset,
    )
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
    assert "Precompiled pipeline: 12.5 ms" in titles
    assert "First valid (precompiled): 8.2 ms" in titles
    assert objective_text in titles
    assert "Clearance: 0.1250" in titles


def test_plot_selection_does_not_promote_unvalidated_qp(monkeypatch):
    scene = mvp.make_scene("simple", T=8, batch_size=1, seed=7)
    results = _fake_batched_result(scene)._replace(
        status=jnp.asarray([MapsStatus.QP_CONVERGED], dtype=jnp.int32)
    )

    def unexpected_validation(*_args, **_kwargs):
        raise AssertionError("QP_CONVERGED must not be revalidated by plotting")

    monkeypatch.setattr(mvp, "validate_scene_result", unexpected_validation)

    assert mvp.select_scene_incumbent(scene, results) is None


def test_shared_family_marks_independently_validated_lane(monkeypatch):
    scene = mvp.make_scene("simple", T=8, batch_size=1, seed=7)
    converged = _fake_batched_result(scene)._replace(
        status=jnp.asarray([MapsStatus.QP_CONVERGED], dtype=jnp.int32)
    )

    def fake_kernel_builder(*_args, **_kwargs):
        return lambda *_kernel_args: converged

    validation = mvp.ValidationStats(
        valid_indices=(0,),
        clearances=(0.125,),
        elapsed_ms=0.2,
        time_first_valid_ms=1.2,
    )
    monkeypatch.setattr(mvp, "build_maps_batch_kernel", fake_kernel_builder)
    monkeypatch.setattr(
        mvp,
        "build_metric_factor",
        lambda *_args, **_kwargs: SimpleNamespace(
            control_cholesky=jnp.ones(1, dtype=jnp.float64)
        ),
    )
    monkeypatch.setattr(
        mvp, "validate_result_batch", lambda *_args, **_kwargs: validation
    )
    monkeypatch.setattr(
        mvp,
        "validate_scene_result",
        lambda *_args, **_kwargs: (True, 0.125),
    )

    summary, results = mvp.run_shared_family(
        scene,
        mvp.MapsConfig(family_iterations=1),
        family_indices=((0,),),
        method="family",
    )

    assert np.asarray(results.status).tolist() == [
        MapsStatus.VALIDATED_FEASIBLE
    ]
    assert '"VALIDATED_FEASIBLE": 1' in summary["status_counts"]
    assert mvp.select_scene_incumbent(scene, results) is not None
