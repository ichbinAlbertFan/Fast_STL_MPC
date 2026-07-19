from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import sys
import time
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

jax.config.update("jax_enable_x64", True)

from primal_dual_ilqr.maps_rss import (
    BaseQP,
    FamilyScaling,
    MapsConfig,
    MapsResult,
    MapsStatus,
    NodeRows,
    apply_base_scaling,
    apply_family_scaling,
    apply_node_scaling,
    build_family_gershgorin_envelope,
    build_family_ruiz_scaling,
    build_maps_batch_kernel,
    build_metric_factor,
    exact_gram_metric,
    exact_polish,
    exact_top_k_polish,
    mark_validated,
    repair_envelope_roundoff,
    solve_maps_node,
    stack_nodes,
    unscale_result,
    validate_circle_trajectory,
    validate_qp_result,
    verify_envelope,
)


@dataclass(frozen=True)
class EventSpec:
    start: int
    dwell: int
    center: tuple[float, float]
    tolerance: float


@dataclass(frozen=True)
class ScheduleSpec:
    schedule_id: int
    side: float
    events: tuple[EventSpec, ...]


@dataclass(frozen=True)
class BoxObstacle:
    center: tuple[float, float]
    half_extent: tuple[float, float]


@dataclass(frozen=True)
class Scene:
    name: str
    base: BaseQP
    nodes: tuple[NodeRows, ...]
    schedules: tuple[ScheduleSpec, ...]
    boxes: tuple[BoxObstacle, ...] = ()
    circles: tuple[tuple[tuple[float, float], float], ...] = ()


RESULT_COLUMNS = (
    "method",
    "scene",
    "device",
    "T",
    "B",
    "family_count",
    "median_family_size",
    "jit_compile_ms",
    "envelope_build_ms",
    "factor_ms",
    "iteration_ms",
    "validation_ms",
    "total_ms",
    "median_iterations",
    "p95_iterations",
    "time_first_valid_ms",
    "valid_rate",
    "objective",
    "min_clearance",
    "status_counts",
)


def make_double_integrator_base(T: int, dt: float = 0.2) -> BaseQP:
    nx = 4
    nu = 2
    A_stage = jnp.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=jnp.float64,
    )
    B_stage = jnp.array(
        [
            [0.5 * dt * dt, 0.0],
            [0.0, 0.5 * dt * dt],
            [dt, 0.0],
            [0.0, dt],
        ],
        dtype=jnp.float64,
    )
    A = jnp.tile(A_stage[None, :, :], (T, 1, 1))
    B = jnp.tile(B_stage[None, :, :], (T, 1, 1))
    Q_stage = jnp.diag(jnp.array([0.05, 0.05, 0.03, 0.03]))
    Q_terminal = jnp.diag(jnp.array([60.0, 60.0, 8.0, 8.0]))
    Q = jnp.tile(Q_stage[None, :, :], (T + 1, 1, 1)).at[-1].set(Q_terminal)
    goal = jnp.array([2.0, 0.0, 0.0, 0.0])
    q = -jnp.einsum("tij,j->ti", Q, goal)
    R = jnp.tile((0.08 * jnp.eye(nu))[None, :, :], (T, 1, 1))
    c = jnp.zeros((T + 1, nx)).at[0].set(
        jnp.array([-2.0, 0.0, 0.0, 0.0])
    )
    return BaseQP(
        Q=Q,
        q=q,
        R=R,
        r=jnp.zeros((T, nu)),
        M=jnp.zeros((T, nx, nu)),
        A=A,
        B=B,
        c=c,
    )


def corridor_anchor(base: BaseQP, side: float) -> np.ndarray:
    T = base.A.shape[0]
    tau = np.linspace(0.0, 1.0, T + 1)
    position = np.column_stack(
        [-2.0 + 4.0 * tau, side * 1.15 * np.sin(np.pi * tau)]
    )
    dt = float(base.A[0, 0, 2])
    velocity = np.gradient(position, dt, axis=0)
    velocity[0] = 0.0
    velocity[-1] = 0.0
    return np.column_stack([position, velocity])


def _box_face_row(
    point: np.ndarray,
    obstacle: BoxObstacle,
    margin: float,
) -> tuple[np.ndarray, float, float]:
    center = np.asarray(obstacle.center)
    half = np.asarray(obstacle.half_extent) + margin
    lower = center - half
    upper = center + half
    candidates = (
        (lower[0] - point[0], np.array([1.0, 0.0]), -np.inf, lower[0]),
        (point[0] - upper[0], np.array([1.0, 0.0]), upper[0], np.inf),
        (lower[1] - point[1], np.array([0.0, 1.0]), -np.inf, lower[1]),
        (point[1] - upper[1], np.array([0.0, 1.0]), upper[1], np.inf),
    )
    _, normal, lb, ub = max(candidates, key=lambda candidate: candidate[0])
    return normal, float(lb), float(ub)


def build_schedule_node(
    base: BaseQP,
    schedule: ScheduleSpec,
    *,
    boxes: Sequence[BoxObstacle],
    circles: Sequence[tuple[tuple[float, float], float]],
    anchor: np.ndarray | None = None,
    obstacle_margin: float = 0.05,
    m_cap: int = 16,
) -> NodeRows:
    T = base.A.shape[0]
    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    if anchor is None:
        anchor = corridor_anchor(base, schedule.side)
    C = np.zeros((T + 1, m_cap, nx), dtype=np.float64)
    D = np.zeros((T + 1, m_cap, nu), dtype=np.float64)
    lb = np.full((T + 1, m_cap), -np.inf, dtype=np.float64)
    ub = np.full((T + 1, m_cap), np.inf, dtype=np.float64)
    active = np.zeros((T + 1, m_cap), dtype=bool)

    D[:-1, 0, 0] = 1.0
    D[:-1, 1, 1] = 1.0
    lb[:-1, :2] = -3.5
    ub[:-1, :2] = 3.5
    active[:-1, :2] = True

    C[:, 2, 2] = 1.0
    C[:, 3, 3] = 1.0
    lb[:, 2:4] = -3.0
    ub[:, 2:4] = 3.0
    active[:, 2:4] = True

    for event_index, event in enumerate(schedule.events):
        x_slot = 4 + 2 * event_index
        y_slot = x_slot + 1
        if y_slot >= 8:
            raise ValueError("the MVP supports at most two ordered events")
        end = min(event.start + event.dwell, T + 1)
        for stage in range(event.start, end):
            C[stage, x_slot, 0] = 1.0
            C[stage, y_slot, 1] = 1.0
            lb[stage, x_slot] = event.center[0] - event.tolerance
            ub[stage, x_slot] = event.center[0] + event.tolerance
            lb[stage, y_slot] = event.center[1] - event.tolerance
            ub[stage, y_slot] = event.center[1] + event.tolerance
            active[stage, x_slot:y_slot + 1] = True

    obstacle_slot = 8
    for obstacle_index, obstacle in enumerate(boxes):
        slot = obstacle_slot + obstacle_index
        if slot >= m_cap:
            raise ValueError("box obstacle count exceeds m_cap")
        for stage in range(T + 1):
            normal, row_lb, row_ub = _box_face_row(
                anchor[stage, :2], obstacle, obstacle_margin
            )
            C[stage, slot, :2] = normal
            lb[stage, slot] = row_lb
            ub[stage, slot] = row_ub
            active[stage, slot] = True

    circle_slot = obstacle_slot + len(boxes)
    for obstacle_index, (center_value, radius) in enumerate(circles):
        slot = circle_slot + obstacle_index
        if slot >= m_cap:
            raise ValueError("circle obstacle count exceeds m_cap")
        center = np.asarray(center_value, dtype=np.float64)
        for stage in range(T + 1):
            displacement = anchor[stage, :2] - center
            norm = float(np.linalg.norm(displacement))
            if norm < 1e-6:
                displacement = np.asarray([0.0, np.sign(schedule.side) or 1.0])
                norm = 1.0
            normal = displacement / norm
            C[stage, slot, :2] = normal
            lb[stage, slot] = float(radius + obstacle_margin + normal @ center)
            active[stage, slot] = True

    return NodeRows(
        C=jnp.asarray(C),
        D=jnp.asarray(D),
        lb=jnp.asarray(lb),
        ub=jnp.asarray(ub),
        active=jnp.asarray(active),
        schedule_id=jnp.asarray(schedule.schedule_id, dtype=jnp.int32),
    )


def generate_schedules(
    T: int,
    batch_size: int,
    *,
    ordered: bool,
    seed: int,
) -> tuple[ScheduleSpec, ...]:
    witness_start = max(2, int(0.72 * T))
    witnesses = tuple(range(witness_start, T + 1))
    sides = (-1.0, 1.0, -1.35, 1.35)
    dwell_values = (1, 2)
    alternatives = ((2.0, 0.0), (2.0, 0.2))
    candidates: list[ScheduleSpec] = []
    for witness, side, dwell, target in product(
        witnesses, sides, dwell_values, alternatives
    ):
        if witness + dwell > T + 1:
            continue
        events: list[EventSpec] = []
        if ordered:
            first_time = max(2, witness // 2)
            first_target = (-0.5, 0.9 * np.sign(side))
            if first_time + 1 >= witness:
                continue
            events.append(EventSpec(first_time, 1, first_target, 0.3))
        events.append(EventSpec(witness, dwell, target, 0.22))
        candidates.append(
            ScheduleSpec(
                schedule_id=len(candidates),
                side=side,
                events=tuple(events),
            )
        )

    rng = np.random.default_rng(seed)
    if len(candidates) > batch_size:
        keep = np.sort(rng.choice(len(candidates), size=batch_size, replace=False))
        candidates = [candidates[index] for index in keep]
    return tuple(
        ScheduleSpec(index, item.side, item.events)
        for index, item in enumerate(candidates)
    )


def make_scene(name: str, T: int, batch_size: int, seed: int) -> Scene:
    base = make_double_integrator_base(T)
    if name == "simple":
        boxes = (BoxObstacle((0.0, 0.0), (0.42, 0.42)),)
        circles = ()
        ordered = False
    elif name == "narrow":
        boxes = (
            BoxObstacle((-0.35, 0.55), (0.42, 0.38)),
            BoxObstacle((0.35, -0.55), (0.42, 0.38)),
        )
        circles = ()
        ordered = True
    elif name == "circle_scp":
        boxes = ()
        circles = (((0.0, 0.0), 0.7),)
        ordered = False
    elif name == "ill_scaled":
        boxes = (BoxObstacle((0.0, 0.0), (0.42, 0.42)),)
        circles = ()
        ordered = False
    else:
        raise ValueError(f"unknown scene: {name}")

    schedules = generate_schedules(T, batch_size, ordered=ordered, seed=seed)
    nodes = tuple(
        build_schedule_node(base, schedule, boxes=boxes, circles=circles)
        for schedule in schedules
    )
    if name == "ill_scaled":
        row_pattern = jnp.asarray(
            [0.1, 10.0, 0.3, 3.0] + [1.0] * 12, dtype=jnp.float64
        )
        imposed = FamilyScaling(
            Sx=jnp.asarray([0.02, 20.0, 0.1, 10.0]),
            Su=jnp.asarray([5.0, 0.2]),
            row_scale=jnp.tile(row_pattern[None, :], (T + 1, 1)),
            objective_scale=jnp.asarray(1.0),
        )
        base = apply_base_scaling(base, imposed)
        nodes = tuple(apply_node_scaling(node, imposed) for node in nodes)
        boxes = ()
    return Scene(name, base, nodes, schedules, boxes=boxes, circles=circles)


def _result_lane(result: MapsResult, index: int) -> MapsResult:
    return jax.tree.map(lambda value: value[index], result)


def _stack_results(results: Sequence[MapsResult]) -> MapsResult:
    return jax.tree.map(lambda *values: jnp.stack(values), *results)


def _block_result(result: MapsResult) -> None:
    jax.block_until_ready(result.status)


def _box_clearance(position: np.ndarray, obstacle: BoxObstacle) -> float:
    center = np.asarray(obstacle.center)
    half = np.asarray(obstacle.half_extent)
    delta = np.abs(position - center) - half
    outside = np.linalg.norm(np.maximum(delta, 0.0), axis=-1)
    inside = np.minimum(np.max(delta, axis=-1), 0.0)
    return float(np.min(outside + inside))


def validate_scene_result(
    scene: Scene,
    node_index: int,
    result: MapsResult,
    tolerance: float,
) -> tuple[bool, float]:
    status = MapsStatus(int(np.asarray(result.status)))
    if status not in (MapsStatus.QP_CONVERGED, MapsStatus.VALIDATED_FEASIBLE):
        return False, -np.inf
    node = scene.nodes[node_index]
    if scene.circles:
        node = build_schedule_node(
            scene.base,
            scene.schedules[node_index],
            boxes=scene.boxes,
            circles=(),
        )
    qp = validate_qp_result(scene.base, node, result, tolerance)
    if not qp.valid:
        return False, -np.inf
    x = np.asarray(result.x)
    minimum_clearance = np.inf
    if scene.circles:
        geometry = validate_circle_trajectory(
            result.x, scene.circles, tolerance=tolerance
        )
        minimum_clearance = min(
            geometry.minimum_knot_clearance, geometry.minimum_segment_clearance
        )
        if not geometry.valid:
            return False, minimum_clearance
    if scene.boxes:
        samples = []
        for start, end in zip(x[:-1, :2], x[1:, :2]):
            alpha = np.linspace(0.0, 1.0, 9)[:, None]
            samples.append((1.0 - alpha) * start + alpha * end)
        sampled_position = np.concatenate(samples, axis=0)
        for obstacle in scene.boxes:
            minimum_clearance = min(
                minimum_clearance, _box_clearance(sampled_position, obstacle)
            )
        if minimum_clearance < -tolerance:
            return False, minimum_clearance
    schedule = scene.schedules[node_index]
    for event in schedule.events:
        end = event.start + event.dwell
        error = np.abs(x[event.start:end, :2] - np.asarray(event.center))
        if np.any(error > event.tolerance + tolerance):
            return False, minimum_clearance
    return True, minimum_clearance


def summarize_results(
    scene: Scene,
    method: str,
    results: MapsResult,
    timings: dict[str, float],
    family_sizes: Sequence[int],
) -> dict[str, object]:
    started = time.perf_counter()
    valid_indices: list[int] = []
    clearances: list[float] = []
    for index in range(len(scene.nodes)):
        valid, clearance = validate_scene_result(
            scene, index, _result_lane(results, index), tolerance=2e-4
        )
        if valid:
            valid_indices.append(index)
            clearances.append(clearance)
    validation_ms = 1e3 * (time.perf_counter() - started)
    statuses = np.asarray(results.status, dtype=np.int32)
    counts = {
        MapsStatus(value).name: int(np.sum(statuses == value))
        for value in np.unique(statuses)
    }
    iterations = np.asarray(results.iterations, dtype=np.float64)
    objectives = np.asarray(results.objective, dtype=np.float64)
    best_objective = (
        float(np.min(objectives[valid_indices])) if valid_indices else np.inf
    )
    minimum_clearance = (
        float(np.min(clearances)) if clearances else np.nan
    )
    total_ms = sum(timings.values()) + validation_ms
    return {
        "method": method,
        "scene": scene.name,
        "device": jax.default_backend(),
        "T": scene.base.A.shape[0],
        "B": len(scene.nodes),
        "family_count": len(family_sizes),
        "median_family_size": float(np.median(family_sizes)),
        "jit_compile_ms": timings.get("jit_compile_ms", 0.0),
        "envelope_build_ms": timings.get("envelope_build_ms", 0.0),
        "factor_ms": timings.get("factor_ms", 0.0),
        "iteration_ms": timings.get("iteration_ms", 0.0),
        "validation_ms": validation_ms,
        "total_ms": total_ms,
        "median_iterations": float(np.median(iterations)),
        "p95_iterations": float(np.percentile(iterations, 95)),
        "time_first_valid_ms": total_ms if valid_indices else np.inf,
        "valid_rate": len(valid_indices) / len(scene.nodes),
        "objective": best_objective,
        "min_clearance": minimum_clearance,
        "status_counts": json.dumps(counts, sort_keys=True),
    }


def run_exact(scene: Scene, cfg: MapsConfig) -> tuple[dict[str, object], MapsResult]:
    envelope_ms = 0.0
    factor_ms = 0.0
    iteration_ms = 0.0
    results = []
    solve_cfg = MapsConfig(**{**cfg.__dict__, "max_iterations": cfg.polish_iterations})
    for node in scene.nodes:
        started = time.perf_counter()
        metric = exact_gram_metric(node)
        check = verify_envelope(metric, (node,), cfg.psd_tol)
        if not check.valid:
            raise RuntimeError(f"exact metric failed PSD check: {check}")
        envelope_ms += 1e3 * (time.perf_counter() - started)

        started = time.perf_counter()
        factor = build_metric_factor(scene.base, metric, rho=1.0)
        factor_ms += 1e3 * (time.perf_counter() - started)

        started = time.perf_counter()
        result = solve_maps_node(solve_cfg, scene.base, node, metric, factor)
        _block_result(result)
        iteration_ms += 1e3 * (time.perf_counter() - started)
        results.append(result)
    batched = _stack_results(results)
    timings = {
        "envelope_build_ms": envelope_ms,
        "factor_ms": factor_ms,
        "iteration_ms": iteration_ms,
        "jit_compile_ms": 0.0,
    }
    return summarize_results(scene, "exact", batched, timings, [1] * len(results)), batched


def run_shared_family(
    scene: Scene,
    cfg: MapsConfig,
    *,
    family_indices: Sequence[Sequence[int]],
    method: str,
) -> tuple[dict[str, object], MapsResult]:
    envelope_ms = 0.0
    factor_ms = 0.0
    first_run_ms = 0.0
    steady_ms = 0.0
    indexed_results: dict[int, MapsResult] = {}
    for indices in family_indices:
        original_nodes = tuple(scene.nodes[index] for index in indices)
        started = time.perf_counter()
        scaling = build_family_ruiz_scaling(
            scene.base, original_nodes, iterations=cfg.ruiz_iterations
        )
        base_scaled, nodes_scaled = apply_family_scaling(
            scene.base, original_nodes, scaling
        )
        metric = build_family_gershgorin_envelope(nodes_scaled)
        metric = repair_envelope_roundoff(
            metric, nodes_scaled, tol=cfg.psd_tol
        )
        check = verify_envelope(metric, nodes_scaled, cfg.psd_tol)
        if not check.valid:
            raise RuntimeError(f"family metric failed PSD check: {check}")
        envelope_ms += 1e3 * (time.perf_counter() - started)

        started = time.perf_counter()
        factor = build_metric_factor(base_scaled, metric, rho=1.0)
        factor_ms += 1e3 * (time.perf_counter() - started)
        kernel = build_maps_batch_kernel(
            cfg, iteration_limit=cfg.family_iterations
        )
        batched_nodes = stack_nodes(nodes_scaled)

        started = time.perf_counter()
        first = kernel(base_scaled, batched_nodes, metric, factor)
        _block_result(first)
        first_elapsed = 1e3 * (time.perf_counter() - started)
        first_run_ms += first_elapsed

        started = time.perf_counter()
        solved = kernel(base_scaled, batched_nodes, metric, factor)
        _block_result(solved)
        steady_elapsed = 1e3 * (time.perf_counter() - started)
        steady_ms += steady_elapsed
        for local_index, original_index in enumerate(indices):
            indexed_results[original_index] = unscale_result(
                _result_lane(solved, local_index), scaling
            )

    ordered = _stack_results(
        [indexed_results[index] for index in range(len(scene.nodes))]
    )
    timings = {
        "envelope_build_ms": envelope_ms,
        "factor_ms": factor_ms,
        "iteration_ms": steady_ms,
        "jit_compile_ms": max(0.0, first_run_ms - steady_ms),
    }
    sizes = [len(indices) for indices in family_indices]
    return summarize_results(scene, method, ordered, timings, sizes), ordered


def automatic_family_indices(scene: Scene, max_families: int = 4):
    active_counts = np.asarray(
        [int(np.sum(np.asarray(node.active))) for node in scene.nodes]
    )
    order = np.argsort(active_counts, kind="stable")
    family_count = min(max_families, max(1, len(scene.nodes) // 4))
    return tuple(
        tuple(int(index) for index in split)
        for split in np.array_split(order, family_count)
        if len(split)
    )


def run_family_polish(
    scene: Scene,
    cfg: MapsConfig,
    family_result: MapsResult,
    family_summary: dict[str, object],
) -> tuple[dict[str, object], MapsResult]:
    started = time.perf_counter()
    candidates = exact_top_k_polish(
        cfg,
        scene.base,
        scene.nodes,
        family_result,
        k=min(4, len(scene.nodes)),
    )
    results = [_result_lane(family_result, index) for index in range(len(scene.nodes))]
    by_schedule = {
        int(np.asarray(node.schedule_id)): index
        for index, node in enumerate(scene.nodes)
    }
    for candidate in candidates:
        index = by_schedule[candidate.schedule_id]
        result = candidate.result
        if scene.circles:
            final_rows = scene.nodes[index]
            for scp_iteration in range(5):
                valid, _ = validate_scene_result(
                    scene, index, result, tolerance=cfg.original_tolerance
                )
                if valid:
                    break
                final_rows = build_schedule_node(
                    scene.base,
                    scene.schedules[index],
                    boxes=scene.boxes,
                    circles=scene.circles,
                    anchor=np.asarray(result.x),
                    obstacle_margin=0.05 + 0.01 * scp_iteration,
                )
                result = exact_polish(
                    cfg, scene.base, final_rows, result, rho=1.0
                )
            valid, _ = validate_scene_result(
                scene, index, result, tolerance=cfg.original_tolerance
            )
            if valid:
                validation = validate_qp_result(
                    scene.base, final_rows, result, cfg.original_tolerance
                )
                result = mark_validated(result, validation)
            else:
                result = result._replace(
                    status=jnp.asarray(MapsStatus.UNKNOWN_SCP, dtype=jnp.int32)
                )
        results[index] = result
    polished_ms = 1e3 * (time.perf_counter() - started)
    batched = _stack_results(results)
    timings = {
        "jit_compile_ms": float(family_summary["jit_compile_ms"]),
        "envelope_build_ms": float(family_summary["envelope_build_ms"]),
        "factor_ms": float(family_summary["factor_ms"]),
        "iteration_ms": float(family_summary["iteration_ms"]) + polished_ms,
    }
    sizes = [
        int(round(float(family_summary["median_family_size"])))
    ] * int(family_summary["family_count"])
    return summarize_results(
        scene, "family+polish", batched, timings, sizes
    ), batched


def run_scene(scene: Scene, cfg: MapsConfig) -> tuple[list[dict[str, object]], dict[str, MapsResult]]:
    all_indices = (tuple(range(len(scene.nodes))),)
    exact_summary, exact_result = run_exact(scene, cfg)
    global_summary, global_result = run_shared_family(
        scene, cfg, family_indices=all_indices, method="global"
    )
    family_indices = automatic_family_indices(scene)
    family_summary, family_result = run_shared_family(
        scene, cfg, family_indices=family_indices, method="family"
    )
    polish_summary, polish_result = run_family_polish(
        scene, cfg, family_result, family_summary
    )
    summaries = [exact_summary, global_summary, family_summary, polish_summary]
    results = {
        "exact": exact_result,
        "global": global_result,
        "family": family_result,
        "family+polish": polish_result,
    }
    return summaries, results


def print_table(rows: Sequence[dict[str, object]]) -> None:
    display = (
        "method", "scene", "T", "B", "family_count",
        "envelope_build_ms", "factor_ms", "iteration_ms",
        "median_iterations", "valid_rate", "objective", "min_clearance",
    )
    def format_value(value):
        return f"{value:.4g}" if isinstance(value, float) else str(value)

    widths = {
        column: max(
            len(column), max(len(format_value(row[column])) for row in rows)
        )
        for column in display
    }
    print("  ".join(column.ljust(widths[column]) for column in display))
    for row in rows:
        values = []
        for column in display:
            values.append(format_value(row[column]).ljust(widths[column]))
        print("  ".join(values))


def save_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def save_npz(path: Path, artifacts: dict[str, MapsResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, result in artifacts.items():
        safe_key = key.replace("+", "_plus_")
        arrays[f"{safe_key}_x"] = np.asarray(result.x)
        arrays[f"{safe_key}_u"] = np.asarray(result.u)
        arrays[f"{safe_key}_status"] = np.asarray(result.status)
        arrays[f"{safe_key}_objective"] = np.asarray(result.objective)
    np.savez(path, **arrays)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the MAPS-RSS numerical MVP")
    parser.add_argument(
        "--scene",
        choices=("simple", "ill_scaled", "narrow", "circle_scp", "all"),
        default="simple",
    )
    parser.add_argument("--T", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--output-npz", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    T = 12 if args.quick else args.T
    batch_size = 4 if args.quick else args.batch_size
    if T < 8:
        raise ValueError("T must be at least 8")
    if batch_size <= 0:
        raise ValueError("batch-size must be positive")
    cfg = MapsConfig(
        max_iterations=100 if args.quick else 200,
        family_iterations=40 if args.quick else 100,
        polish_iterations=160 if args.quick else 400,
        screen_iterations=8 if args.quick else 16,
        eps_abs=2e-5,
        eps_rel=2e-5,
    )
    scene_names = (
        ("simple", "ill_scaled", "narrow", "circle_scp")
        if args.scene == "all"
        else (args.scene,)
    )
    summaries: list[dict[str, object]] = []
    artifacts: dict[str, MapsResult] = {}
    print(f"backend={jax.default_backend()} devices={jax.devices()}")
    for offset, scene_name in enumerate(scene_names):
        scene = make_scene(scene_name, T, batch_size, args.seed + offset)
        scene_summaries, scene_results = run_scene(scene, cfg)
        summaries.extend(scene_summaries)
        artifacts.update(
            {f"{scene_name}_{method}": result for method, result in scene_results.items()}
        )
    print_table(summaries)
    if args.output_csv is not None:
        save_csv(args.output_csv, summaries)
    if args.output_npz is not None:
        save_npz(args.output_npz, artifacts)


if __name__ == "__main__":
    main()
