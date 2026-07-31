from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.exact_stl_theory import (
    _filename_float,
    _json_safe,
    _output_stem,
    _target_bounds,
    parse_args,
    plot_theory_result,
    result_summary,
)
from primal_dual_ilqr.maps_rss import MapsConfig
from primal_dual_ilqr.maps_rss import MapsResult, MapsStatus
from primal_dual_ilqr.stl_event_graph import (
    EventAssignment,
    EventGraphTask,
    LinearPredicate,
    ObstacleFace,
    ObstacleFaceAssignment,
    TemporalEvent,
    TrajectoryValidation,
    box_predicate,
    static_box_obstacle,
)
from primal_dual_ilqr.stl_theory_solver import (
    TheorySolveResult,
    TheorySolveStats,
    TheorySolveStatus,
    TheorySolverConfig,
)


def _plot_result() -> tuple[EventGraphTask, TheorySolveResult]:
    task = EventGraphTask(
        name="plot-theory",
        horizon=2,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=(
            TemporalEvent(
                "target",
                (2, 2),
                1,
                (box_predicate("target-box", (1.0, 0.8), (0.2, 0.2)),),
            ),
        ),
        obstacles=(
            static_box_obstacle(
                "box",
                (0.0, 0.0),
                (0.2, 0.35),
                horizon=2,
                margin=0.05,
            ),
        ),
        certification_margin=0.02,
    )
    trajectory = MapsResult(
        x=jnp.asarray(
            [
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.8, 0.0, 0.0],
                [1.0, 0.8, 0.0, 0.0],
            ],
            dtype=jnp.float64,
        ),
        u=jnp.zeros((3, 2), dtype=jnp.float64),
        w=jnp.zeros((3, 1), dtype=jnp.float64),
        y=jnp.zeros((3, 1), dtype=jnp.float64),
        iterations=jnp.asarray(25, dtype=jnp.int32),
        primal_residual=jnp.asarray(1e-7),
        dual_residual=jnp.asarray(2e-7),
        status=jnp.asarray(MapsStatus.VALIDATED_FEASIBLE, dtype=jnp.int32),
        objective=jnp.asarray(3.25),
    )
    validation = TrajectoryValidation(
        valid=True,
        dynamics_valid=True,
        bounds_valid=True,
        formula_valid=True,
        obstacle_valid=True,
        sampled_obstacle_valid=True,
        continuous_obstacle_valid=True,
        minimum_stl_robustness=0.12,
        certified_obstacle_clearance_lower_bound=0.08,
        reasons=(),
    )
    stats = TheorySolveStats(
        nodes_created=20,
        nodes_processed=12,
        logical_conflicts=1,
        certificate_prunes=2,
        bound_prunes=3,
        literal_probes=16,
        literal_cuts=4,
        strong_branch_bound_probes=12,
        strong_branch_groups=3,
        strong_branch_bound_prunes=2,
        farkas_core_literals_removed=5,
        learned_nogoods=4,
        nogood_unit_cuts=1,
        nogood_conflicts=0,
        primal_heuristic_attempts=1,
        primal_heuristic_successes=1,
        primal_guide_polishes=1,
        primal_leaf_polishes=1,
        primal_screen_candidates=4,
        primal_screen_batches=1,
        relaxation_completion_attempts=2,
        relaxation_completion_polishes=1,
        relaxation_completion_successes=1,
        relaxation_completion_closures=1,
        violation_branch_choices=1,
        leaf_attempts=2,
        validated_leaves=1,
        unresolved_leaves=0,
        numerical_conflicts=0,
        probe_batches=3,
        probe_lanes=12,
        prepared_batches=0,
        prepared_lanes=0,
        padded_lanes=0,
        materialization_replays=0,
        probe_metadata_transfers=3,
        fp32_candidate_batches=0,
        fp32_candidate_lanes=0,
        fp32_polish_batches=0,
        fp32_polish_lanes=0,
        fp32_polish_accepted_lanes=0,
        fp32_polish_factor_failures=0,
        fp32_polish_numerical_rejections=0,
        fp32_polish_primal_rejections=0,
        fp32_polish_bound_rejections=0,
        fp64_bound_verifications=0,
        fp64_certificate_verifications=0,
        fp64_probe_recoveries=0,
        fp64_polish_recovery_batches=0,
        fp64_polish_recoveries=0,
        exact_polish_batches=0,
        exact_polish_lanes=0,
        frontier_waves=3,
        max_frontier_size=8,
        max_wave_nodes=4,
        branch_bundles_created=2,
        deferred_child_admissions=6,
        fair_child_admissions=0,
        fair_child_admission_waves=0,
        max_deferred_children=5,
        adaptive_partition_switches=0,
        compacted_branch_bundles=0,
        compacted_deferred_children=0,
        admission_budget_increases=0,
        admission_budget_decreases=0,
        min_child_admission_budget=4,
        max_child_admission_budget=4,
        numerical_nodes_parked=0,
        numerical_nodes_with_valid_bounds=1,
        setup_ms=1.5,
        search_host_ms=2.0,
        probe_device_ms=5.0,
        probe_metadata_transfer_ms=0.5,
        polish_refinement_ms=2.75,
        validation_host_ms=0.75,
        elapsed_ms=12.5,
    )
    return task, TheorySolveResult(
        status=TheorySolveStatus.OPTIMAL_TOLERANCE,
        objective=3.25,
        lower_bound=3.24,
        relative_gap=0.003,
        assignments=(EventAssignment("target", 2, 0),),
        obstacle_assignments=tuple(
            ObstacleFaceAssignment("box", knot, int(ObstacleFace.ABOVE))
            for knot in range(3)
        ),
        trajectory=trajectory,
        validation=validation,
        conflicts=(),
        stats=stats,
    )


def test_theory_plot_contains_required_geometry_and_metrics(tmp_path: Path, monkeypatch):
    task, result = _plot_result()
    real_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: None)
    output = tmp_path / "theory.png"
    try:
        returned = plot_theory_result(
            task,
            (1.2, 0.8, 0.0, 0.0),
            result,
            output,
        )
        figure = plt.gcf()
        labels = {
            label
            for axis in figure.axes
            for label in axis.get_legend_handles_labels()[1]
        }
        titles = " ".join(axis.get_title() for axis in figure.axes)
        safety_boundary = next(
            patch
            for axis in figure.axes
            for patch in axis.patches
            if patch.get_label() == "Safety boundary"
        )
    finally:
        real_close("all")

    assert returned == output
    assert output.stat().st_size > 1_000
    assert {
        "Planned path",
        "Obstacle",
        "Safety boundary",
        "Target region",
        "Target point",
        "Agent start",
        "Agent final state",
        "Planning goal",
    } <= labels
    assert "Cold solver call (incl. JIT): 12.5 ms" in titles
    assert "objective: 3.25" in titles
    assert "lower bound: 3.24" in titles
    assert "full-objective gap: 0.3%" in titles
    assert (
        "route screen candidates / batches / guide polishes / leaf polishes / "
        "successes: 4 / 1 / 1 / 1 / 1"
        in titles
    )
    assert "lazy completion attempts / polishes / closures: 2 / 1 / 1" in titles
    assert safety_boundary.get_width() == pytest.approx(2.0 * (0.2 + 0.05 + 0.02))


def test_json_safe_replaces_nonfinite_values():
    assert _json_safe({"a": float("inf"), "b": [float("nan"), 1.0]}) == {
        "a": None,
        "b": [None, 1.0],
    }


def test_theory_cli_parses_independent_wave_and_batch_controls(tmp_path: Path):
    args = parse_args(
        (
            "--output-dir",
            str(tmp_path),
            "--frontier-wave-size",
            "12",
            "--device-batch-size",
            "64",
            "--child-admission-budget",
            "5",
            "--mixed-precision-probes",
            "--mixed-precision-polish",
            "--mixed-precision-polish-iterations",
            "240",
        )
    )

    assert args.frontier_wave_size == 12
    assert args.device_batch_size == 64
    assert args.child_admission_budget == 5
    assert args.mixed_precision_probes is True
    assert args.mixed_precision_polish is True
    assert args.mixed_precision_polish_iterations == 240
    assert "_mr1" in _output_stem(args)
    assert "_mi240" in _output_stem(args)

    disabled = parse_args(("--no-mixed-precision-polish",))
    assert disabled.mixed_precision_polish is False
    assert disabled.mixed_precision_polish_iterations is None
    assert "_mr0" in _output_stem(disabled)
    assert "_mi" not in _output_stem(disabled)


def test_theory_cli_rejects_polish_cap_above_full_budget():
    with pytest.raises(SystemExit):
        parse_args(("--mixed-precision-polish-iterations", "901"))


def test_summary_records_configuration_and_objective_semantics():
    _, result = _plot_result()
    result = replace(result, objective=3.250001)
    config = TheorySolverConfig(
        maps=MapsConfig(rho_ladder=(1.0,)),
        page_size=7,
        frontier_wave_size=11,
        device_batch_size=32,
        child_admission_budget=4,
        mixed_precision_probes=True,
        mixed_precision_polish=True,
        mixed_precision_polish_iterations=240,
        max_nodes=23,
        objective_offset=1.5,
    )

    summary = result_summary(
        result,
        scene="plot-theory",
        horizon=2,
        seed=11,
        objective_offset=1.5,
        config=config,
        sampled_only=False,
    )

    assert summary["seed"] == 11
    assert summary["incumbent_obstacle_gate"] == "continuous"
    assert summary["solver_config"]["page_size"] == 7
    assert summary["solver_config"]["frontier_wave_size"] == 11
    assert summary["solver_config"]["device_batch_size"] == 32
    assert summary["solver_config"]["child_admission_budget"] == 4
    assert summary["solver_config"]["mixed_precision_probes"] is True
    assert summary["solver_config"]["mixed_precision_polish"] is True
    assert summary["solver_config"]["mixed_precision_polish_iterations"] == 240
    assert summary["solver_config"]["max_nodes"] == 23
    assert summary["raw_trajectory_objective"] == pytest.approx(3.25)
    assert summary["objective_upper_bound"] == pytest.approx(3.250001)
    assert summary["tracking_objective"] == pytest.approx(4.75)
    assert summary["tracking_objective_upper_bound"] == pytest.approx(4.750001)
    assert summary["timing_scope"] == "cold_solver_call_including_first_jax_compilation"
    assert set(summary["versions"]) == {"python", "jax", "jaxlib", "numpy"}
    assert set(summary["git"]) == {"revision", "dirty"}


def test_non_axis_aligned_target_is_not_drawn_as_box():
    predicate = LinearPredicate(
        "rotated",
        ((1.0, 1.0, 0.0, 0.0), (1.0, -1.0, 0.0, 0.0)),
        (-1.0, -1.0),
        (1.0, 1.0),
        representative=(0.0, 0.0),
    )

    assert _target_bounds(predicate) is None
    assert _filename_float(1e-3) == "0p001"
