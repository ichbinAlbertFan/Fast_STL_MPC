from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Sequence

import jax
import jaxlib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

jax.config.update("jax_enable_x64", True)

from experiments.maps_rss_complex import SCENE_BUILDERS
from experiments.maps_rss_mvp import make_double_integrator_base
from primal_dual_ilqr.maps_rss import MapsConfig
from primal_dual_ilqr.stl_event_graph import EventGraphTask
from primal_dual_ilqr.stl_theory_solver import (
    TheorySolveResult,
    TheorySolverConfig,
    solve_event_stl_miqp,
)


POLISH_ITERATIONS = 900
LEAF_POLISH_ITERATIONS = 900


def _finite_text(value: float, precision: int = 5) -> str:
    return f"{value:.{precision}g}" if np.isfinite(value) else "n/a"


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _target_bounds(
    predicate,
    position_indices: tuple[int, int] = (0, 1),
) -> tuple[np.ndarray, np.ndarray] | None:
    if predicate.representative is None or predicate.row_count != 2:
        return None
    vectors = np.asarray(predicate.vectors, dtype=np.float64)
    expected = np.zeros_like(vectors)
    expected[0, position_indices[0]] = 1.0
    expected[1, position_indices[1]] = 1.0
    if vectors.shape != expected.shape or not np.array_equal(vectors, expected):
        return None
    lower = np.asarray(predicate.lower, dtype=np.float64)
    upper = np.asarray(predicate.upper, dtype=np.float64)
    if lower.shape != (2,) or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        return None
    return lower, upper


def plot_theory_result(
    task: EventGraphTask,
    goal: tuple[float, ...],
    result: TheorySolveResult,
    output_path: str | Path,
    *,
    objective_offset: float = 0.0,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    obstacle_labeled = False
    boundary_labeled = False
    for obstacle in task.obstacles:
        centers = np.asarray(obstacle.centers, dtype=np.float64)
        half = np.asarray(obstacle.half_extent, dtype=np.float64)
        moving = not np.allclose(centers, centers[0])
        stages = (0, task.horizon // 2, task.horizon) if moving else (0,)
        if moving:
            ax.plot(
                centers[:, 0],
                centers[:, 1],
                color="#a33d49",
                linestyle=":",
                linewidth=1.3,
                label="Obstacle motion",
                zorder=1,
            )
        for snapshot, stage in enumerate(dict.fromkeys(stages)):
            center = centers[stage]
            ax.add_patch(
                patches.Rectangle(
                    center - half,
                    2.0 * half[0],
                    2.0 * half[1],
                    facecolor="#df6b74",
                    edgecolor="#91323d",
                    linewidth=1.2,
                    alpha=0.28 + 0.12 * snapshot,
                    label="Obstacle" if not obstacle_labeled else None,
                    zorder=1,
                )
            )
            obstacle_labeled = True
            expanded = half + obstacle.margin + task.certification_margin
            ax.add_patch(
                patches.Rectangle(
                    center - expanded,
                    2.0 * expanded[0],
                    2.0 * expanded[1],
                    fill=False,
                    edgecolor="#91323d",
                    linestyle="--",
                    linewidth=1.0,
                    label="Safety boundary" if not boundary_labeled else None,
                    zorder=2,
                )
            )
            boundary_labeled = True

    event_by_name = {event.name: event for event in task.events}
    colors = ("#16855b", "#7556a5", "#d07a16", "#287c8e", "#b84c82")
    for index, assignment in enumerate(result.assignments):
        event = event_by_name[assignment.event_name]
        predicate = event.alternatives[assignment.alternative]
        bounds = _target_bounds(predicate, task.position_indices)
        if bounds is None:
            continue
        lower, upper = bounds
        color = colors[index % len(colors)]
        ax.add_patch(
            patches.Rectangle(
                lower,
                *(upper - lower),
                facecolor=color,
                edgecolor=color,
                alpha=0.12,
                linewidth=1.8,
                label="Target region" if index == 0 else None,
                zorder=2,
            )
        )
        center = 0.5 * (lower + upper)
        ax.scatter(
            center[0],
            center[1],
            marker="*",
            s=190,
            color=color,
            edgecolors="white",
            linewidths=0.8,
            label="Target point" if index == 0 else None,
            zorder=7,
        )
        ax.annotate(
            f"{assignment.event_name}\nt={assignment.witness}",
            center,
            xytext=(5, 7 if index % 2 == 0 else -29),
            textcoords="offset points",
            fontsize=8,
            color=color,
            fontweight="bold",
            zorder=8,
        )

    trajectory_points: list[np.ndarray] = []
    if result.trajectory is not None:
        state = np.asarray(jax.device_get(result.trajectory.x), dtype=np.float64)
        position = state[:, list(task.position_indices)]
        trajectory_points.append(position)
        ax.plot(
            position[:, 0],
            position[:, 1],
            color="#1769aa",
            linewidth=2.5,
            label="Planned path",
            zorder=5,
        )
        ax.scatter(
            position[:, 0],
            position[:, 1],
            s=13,
            color="#1769aa",
            alpha=0.6,
            label="Planning knots",
            zorder=5,
        )
        ax.scatter(
            position[0, 0],
            position[0, 1],
            s=95,
            marker="o",
            color="#f0b429",
            edgecolors="#202124",
            linewidths=1.0,
            label="Agent start",
            zorder=8,
        )
        ax.scatter(
            position[-1, 0],
            position[-1, 1],
            s=95,
            marker="D",
            color="#1769aa",
            edgecolors="#202124",
            linewidths=0.9,
            label="Agent final state",
            zorder=8,
        )

    goal_position = np.asarray(goal, dtype=np.float64)[list(task.position_indices)]
    ax.scatter(
        goal_position[0],
        goal_position[1],
        marker="X",
        s=120,
        color="#202124",
        label="Planning goal",
        zorder=7,
    )

    point_sets = [goal_position[None]] + trajectory_points
    for obstacle in task.obstacles:
        centers = np.asarray(obstacle.centers, dtype=np.float64)
        extent = (
            np.asarray(obstacle.half_extent)
            + obstacle.margin
            + task.certification_margin
        )
        point_sets.extend((centers - extent, centers + extent))
    for event in task.events:
        for predicate in event.alternatives:
            bounds = _target_bounds(predicate, task.position_indices)
            if bounds is not None:
                point_sets.append(np.stack(bounds))
    points = np.concatenate(point_sets, axis=0)
    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    padding = np.maximum(0.12 * np.maximum(upper - lower, 1.0), 0.3)
    ax.set_xlim(float(lower[0] - padding[0]), float(upper[0] + padding[0]))
    ax.set_ylim(float(lower[1] - padding[1]), float(upper[1] + padding[1]))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x position")
    ax.set_ylabel("y position")
    ax.grid(True, color="#d7dce1", linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)

    displayed_objective = (
        result.objective + objective_offset
        if np.isfinite(result.objective)
        else result.objective
    )
    displayed_lower_bound = (
        result.lower_bound + objective_offset
        if np.isfinite(result.lower_bound)
        else result.lower_bound
    )
    absolute_gap = (
        displayed_objective - displayed_lower_bound
        if np.isfinite(displayed_objective) and np.isfinite(displayed_lower_bound)
        else np.inf
    )
    validation = result.validation
    raw_objective = (
        float(np.asarray(jax.device_get(result.trajectory.objective)))
        if result.trajectory is not None
        else np.inf
    )
    displayed_raw_objective = (
        raw_objective + objective_offset
        if np.isfinite(raw_objective)
        else raw_objective
    )
    robustness = validation.minimum_stl_robustness if validation is not None else np.nan
    clearance = (
        validation.certified_obstacle_clearance_lower_bound
        if validation is not None
        else np.nan
    )
    ax.set_title(
        f"Exact STL theory solver | backend={jax.default_backend()} | "
        f"{task.name} | {result.status.name}\n"
        f"Cold solver call (incl. JIT): {result.stats.elapsed_ms:,.1f} ms | "
        f"tracking objective: {_finite_text(displayed_raw_objective)} | "
        f"objective UB: {_finite_text(displayed_objective)} | "
        f"tracking lower bound: {_finite_text(displayed_lower_bound)} | "
        f"absolute gap: {_finite_text(absolute_gap)} | "
        f"full-objective gap: {_finite_text(100.0 * result.relative_gap, 4)}%\n"
        f"nodes: {result.stats.nodes_processed:,} | "
        f"certificate cuts: {result.stats.certificate_prunes + result.stats.literal_cuts:,} | "
        f"bound prunes: {result.stats.bound_prunes:,} | "
        f"STL robustness: {_finite_text(robustness, 4)} | "
        f"clearance: {_finite_text(clearance, 4)}\n"
        f"route screen candidates / batches / guide polishes / leaf polishes / successes: "
        f"{result.stats.primal_screen_candidates:,} / "
        f"{result.stats.primal_screen_batches:,} / "
        f"{result.stats.primal_guide_polishes:,} / "
        f"{result.stats.primal_leaf_polishes:,} / "
        f"{result.stats.primal_heuristic_successes:,}\n"
        f"lazy completion attempts / polishes / closures: "
        f"{result.stats.relaxation_completion_attempts:,} / "
        f"{result.stats.relaxation_completion_polishes:,} / "
        f"{result.stats.relaxation_completion_closures:,}",
        fontsize=11,
        pad=11,
    )
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(
        unique.values(),
        unique.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def result_summary(
    result: TheorySolveResult,
    *,
    scene: str,
    horizon: int,
    seed: int,
    objective_offset: float,
    config: TheorySolverConfig,
    sampled_only: bool,
) -> dict[str, object]:
    raw_objective = (
        float(np.asarray(jax.device_get(result.trajectory.objective)))
        if result.trajectory is not None
        else np.inf
    )
    try:
        revision = subprocess.run(
            ("git", "rev-parse", "HEAD"),
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ("git", "status", "--porcelain", "--untracked-files=no"),
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        revision = None
        dirty = None
    return {
        "scene": scene,
        "horizon": horizon,
        "seed": seed,
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "versions": {
            "python": platform.python_version(),
            "jax": jax.__version__,
            "jaxlib": jaxlib.__version__,
            "numpy": np.__version__,
        },
        "git": {"revision": revision, "dirty": dirty},
        "solver_config": asdict(config),
        "incumbent_obstacle_gate": "sampled" if sampled_only else "continuous",
        "timing_scope": "cold_solver_call_including_first_jax_compilation",
        "status": result.status.name,
        "objective": result.objective,
        "objective_upper_bound": result.objective,
        "raw_trajectory_objective": raw_objective,
        "objective_offset": objective_offset,
        "tracking_objective": (
            raw_objective + objective_offset
            if np.isfinite(raw_objective)
            else raw_objective
        ),
        "tracking_objective_upper_bound": (
            result.objective + objective_offset
            if np.isfinite(result.objective)
            else result.objective
        ),
        "lower_bound": result.lower_bound,
        "tracking_lower_bound": (
            result.lower_bound + objective_offset
            if np.isfinite(result.lower_bound)
            else result.lower_bound
        ),
        "absolute_gap": (
            result.objective - result.lower_bound
            if np.isfinite(result.objective) and np.isfinite(result.lower_bound)
            else np.inf
        ),
        "relative_gap": result.relative_gap,
        "full_objective_relative_gap": result.relative_gap,
        "assignments": [asdict(item) for item in result.assignments],
        "obstacle_assignments": [
            asdict(item) for item in result.obstacle_assignments
        ],
        "validation": asdict(result.validation) if result.validation is not None else None,
        "stats": asdict(result.stats),
        "certificate_fingerprints": [
            conflict.problem_fingerprint for conflict in result.conflicts
        ],
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run exact event/obstacle STL branch-and-bound and plot the incumbent"
    )
    parser.add_argument("--scene", choices=tuple(SCENE_BUILDERS), default="warehouse_dag")
    parser.add_argument("--T", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--page-size", type=int, default=32)
    parser.add_argument("--frontier-wave-size", type=int)
    parser.add_argument("--device-batch-size", type=int)
    parser.add_argument("--child-admission-budget", type=int)
    parser.add_argument(
        "--mixed-precision-probes",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--mixed-precision-polish",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--mixed-precision-polish-iterations", type=int)
    parser.add_argument("--max-nodes", type=int, default=4096)
    parser.add_argument("--probe-iterations", type=int, default=120)
    parser.add_argument("--lookahead-groups", type=int, default=1)
    parser.add_argument("--primal-heuristic-attempts", type=int, default=4)
    parser.add_argument("--primal-heuristic-candidates", type=int, default=64)
    parser.add_argument("--relaxation-completions", type=int, default=64)
    parser.add_argument("--completion-polishes", type=int, default=8)
    parser.add_argument(
        "--completion-max-unresolved-events",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--violation-branching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--objective-tolerance", type=float, default=1e-3)
    parser.add_argument(
        "--sampled-only",
        action="store_true",
        help="validate incumbents with the exact sampled obstacle semantics only",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "example_outputs" / "exact_stl_theory",
    )
    args = parser.parse_args(argv)
    if (
        args.mixed_precision_polish_iterations is not None
        and args.mixed_precision_polish_iterations
        > max(POLISH_ITERATIONS, LEAF_POLISH_ITERATIONS)
    ):
        parser.error(
            "--mixed-precision-polish-iterations must not exceed the full "
            "polish iteration budget"
        )
    return args


def _filename_float(value: float) -> str:
    return format(value, ".4g").replace("-", "m").replace("+", "p").replace(".", "p")


def _output_stem(args: argparse.Namespace) -> str:
    validation_mode = "sampled_gate" if args.sampled_only else "continuous_gate"
    stem = (
        f"{args.scene}_T{args.T}_seed{args.seed}_{validation_mode}"
        f"_p{args.page_size}_n{args.max_nodes}_i{args.probe_iterations}"
        f"_h{args.primal_heuristic_attempts}_c{args.primal_heuristic_candidates}"
        f"_sb{args.lookahead_groups}_tol{_filename_float(args.objective_tolerance)}"
        f"_rc{args.relaxation_completions}"
        f"_rp{args.completion_polishes}"
        f"_ru{args.completion_max_unresolved_events}"
        f"_vb{int(args.violation_branching)}"
        f"_mp{int(args.mixed_precision_probes)}"
        f"_mr{int(args.mixed_precision_polish)}"
    )
    optional_stem = "".join(
        f"_{label}{value}"
        for label, value in (
            ("fw", args.frontier_wave_size),
            ("db", args.device_batch_size),
            ("ca", args.child_admission_budget),
            ("mi", args.mixed_precision_polish_iterations),
        )
        if value is not None
    )
    return stem + optional_stem


def main() -> None:
    args = parse_args()
    if args.T <= 0 or args.page_size <= 0 or args.max_nodes <= 0:
        raise ValueError("T, page-size, and max-nodes must be positive")
    optional_capacities = (
        args.frontier_wave_size,
        args.device_batch_size,
        args.child_admission_budget,
        args.mixed_precision_polish_iterations,
    )
    if any(value is not None and value <= 0 for value in optional_capacities):
        raise ValueError("optional capacities and iteration limits must be positive")
    if (
        args.lookahead_groups < 0
        or args.primal_heuristic_attempts < 0
        or args.primal_heuristic_candidates < 0
    ):
        raise ValueError("lookahead and primal heuristic controls must be nonnegative")
    if (
        args.relaxation_completions < 0
        or args.completion_polishes < 0
        or args.completion_max_unresolved_events < 0
    ):
        raise ValueError("completion controls must be nonnegative")
    task, initial, goal, _, _ = SCENE_BUILDERS[args.scene](args.T, args.seed)
    base = make_double_integrator_base(
        args.T,
        task.dt,
        initial_state=initial,
        goal_state=goal,
    )
    goal_value = np.asarray(goal, dtype=np.float64)
    objective_offset = 0.5 * float(
        np.einsum("i,tij,j->", goal_value, np.asarray(base.Q), goal_value)
    )
    config = TheorySolverConfig(
        maps=MapsConfig(
            rho_ladder=(1.0,),
            max_iterations=args.probe_iterations,
            polish_iterations=POLISH_ITERATIONS,
            eps_abs=1e-6,
            eps_rel=1e-6,
            original_tolerance=1e-5,
        ),
        page_size=args.page_size,
        frontier_wave_size=args.frontier_wave_size,
        device_batch_size=args.device_batch_size,
        child_admission_budget=args.child_admission_budget,
        mixed_precision_probes=args.mixed_precision_probes,
        mixed_precision_polish=args.mixed_precision_polish,
        mixed_precision_polish_iterations=(
            args.mixed_precision_polish_iterations
        ),
        max_nodes=args.max_nodes,
        probe_iterations=args.probe_iterations,
        objective_tolerance=args.objective_tolerance,
        objective_offset=objective_offset,
        literal_events_per_round=args.lookahead_groups,
        primal_heuristic_attempts=args.primal_heuristic_attempts,
        primal_heuristic_candidates=args.primal_heuristic_candidates,
        relaxation_completion_attempts=args.relaxation_completions,
        relaxation_completion_polish_attempts=args.completion_polishes,
        relaxation_completion_max_unresolved_events=(
            args.completion_max_unresolved_events
        ),
        use_violation_branching=args.violation_branching,
        leaf_polish_iterations=LEAF_POLISH_ITERATIONS,
        require_continuous_obstacle_validation=not args.sampled_only,
    )
    result = solve_event_stl_miqp(base, task, config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = _output_stem(args)
    summary_path = args.output_dir / f"{stem}.json"
    plot_path = args.output_dir / f"{stem}.png"
    summary_path.write_text(
        json.dumps(
            _json_safe(
                result_summary(
                    result,
                    scene=args.scene,
                    horizon=args.T,
                    seed=args.seed,
                    objective_offset=objective_offset,
                    config=config,
                    sampled_only=args.sampled_only,
                )
            ),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    plot_theory_result(
        task,
        goal,
        result,
        plot_path,
        objective_offset=objective_offset,
    )
    print(
        f"status={result.status.name} objective={result.objective:.9g} "
        f"lower_bound={result.lower_bound:.9g} gap={result.relative_gap:.3%}"
    )
    print(f"summary={summary_path}")
    print(f"plot={plot_path}")


if __name__ == "__main__":
    main()
