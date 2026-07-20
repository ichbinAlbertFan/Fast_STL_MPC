from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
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
    MapsState,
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
    initialize_maps_state,
    repair_envelope_roundoff,
    scale_state,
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


@dataclass(frozen=True)
class ValidationStats:
    valid_indices: tuple[int, ...]
    clearances: tuple[float, ...]
    elapsed_ms: float
    time_first_valid_ms: float


VALIDATION_TOLERANCE = 2e-4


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
            [1e-3, 1e3, 1e-2, 1e2] + [1.0] * 12,
            dtype=jnp.float64,
        )
        imposed = FamilyScaling(
            Sx=jnp.ones(4, dtype=jnp.float64),
            Su=jnp.ones(2, dtype=jnp.float64),
            row_scale=jnp.tile(row_pattern[None, :], (T + 1, 1)),
            objective_scale=jnp.asarray(1.0),
        )
        nodes = tuple(apply_node_scaling(node, imposed) for node in nodes)
    return Scene(name, base, nodes, schedules, boxes=boxes, circles=circles)


def _result_lane(result: MapsResult, index: int) -> MapsResult:
    return jax.tree.map(lambda value: value[index], result)


def _stack_results(results: Sequence[MapsResult]) -> MapsResult:
    return jax.tree.map(lambda *values: jnp.stack(values), *results)


def _block_result(result: MapsResult) -> None:
    jax.block_until_ready(result.status)


def build_adaptive_scaling(
    base: BaseQP,
    nodes: Sequence[NodeRows],
    cfg: MapsConfig,
    *,
    row_dynamic_range_trigger: float = 100.0,
    variable_dynamic_range_trigger: float = 1e6,
) -> FamilyScaling:
    T = base.A.shape[0]
    m_cap = nodes[0].C.shape[1]
    positive_norms: list[np.ndarray] = []
    maximum_row_norm = np.zeros((T + 1, m_cap), dtype=np.float64)
    for node in nodes:
        active = np.asarray(node.active, dtype=bool)
        row_norm = np.sqrt(
            np.sum(np.asarray(node.C) ** 2, axis=-1)
            + np.sum(np.asarray(node.D) ** 2, axis=-1)
        )
        positive_norms.append(row_norm[active & (row_norm > 1e-12)])
        maximum_row_norm = np.maximum(
            maximum_row_norm, np.where(active, row_norm, 0.0)
        )
    nonempty = [values for values in positive_norms if values.size]
    if nonempty:
        combined = np.concatenate(nonempty)
        dynamic_range = float(np.max(combined) / np.min(combined))
    else:
        dynamic_range = 1.0
    if dynamic_range <= row_dynamic_range_trigger:
        return FamilyScaling(
            Sx=jnp.ones(base.Q.shape[-1], dtype=base.Q.dtype),
            Su=jnp.ones(base.R.shape[-1], dtype=base.Q.dtype),
            row_scale=jnp.ones((T + 1, m_cap), dtype=base.Q.dtype),
            objective_scale=jnp.asarray(1.0, dtype=base.Q.dtype),
        )
    row_scale = np.ones_like(maximum_row_norm)
    nonzero = maximum_row_norm > 1e-12
    row_scale[nonzero] = 1.0 / maximum_row_norm[nonzero]
    row_equilibration = FamilyScaling(
        Sx=jnp.ones(base.Q.shape[-1], dtype=base.Q.dtype),
        Su=jnp.ones(base.R.shape[-1], dtype=base.Q.dtype),
        row_scale=jnp.asarray(row_scale, dtype=base.Q.dtype),
        objective_scale=jnp.asarray(1.0, dtype=base.Q.dtype),
    )
    normalized_nodes = tuple(
        apply_node_scaling(node, row_equilibration) for node in nodes
    )
    coefficient_blocks = (base.Q, base.R, base.M, base.A, base.B)
    positive_coefficients: list[np.ndarray] = []
    for block in coefficient_blocks:
        absolute = np.abs(np.asarray(block))
        values = absolute[absolute > 1e-12]
        if values.size:
            positive_coefficients.append(values)
    for node in normalized_nodes:
        active = np.asarray(node.active, dtype=bool)
        for block in (node.C, node.D):
            values = np.where(
                active[..., None], np.abs(np.asarray(block)), 0.0
            ).ravel()
            values = values[values > 1e-12]
            if values.size:
                positive_coefficients.append(values)
    coefficients = np.concatenate(positive_coefficients)
    coefficient_range = float(np.max(coefficients) / np.min(coefficients))
    if coefficient_range <= variable_dynamic_range_trigger:
        return row_equilibration

    variable_scaling = build_family_ruiz_scaling(
        base, normalized_nodes, iterations=cfg.ruiz_iterations
    )
    return FamilyScaling(
        Sx=variable_scaling.Sx,
        Su=variable_scaling.Su,
        row_scale=row_equilibration.row_scale * variable_scaling.row_scale,
        objective_scale=variable_scaling.objective_scale,
    )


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


def validate_result_batch(
    scene: Scene,
    results: MapsResult,
    *,
    indices: Sequence[int] | None = None,
    ready_ms: float = 0.0,
) -> ValidationStats:
    if indices is None:
        indices = range(len(scene.nodes))
    started = time.perf_counter()
    valid_indices: list[int] = []
    clearances: list[float] = []
    first_valid_ms = np.inf
    for index in indices:
        valid, clearance = validate_scene_result(
            scene,
            index,
            _result_lane(results, index),
            tolerance=VALIDATION_TOLERANCE,
        )
        if valid:
            valid_indices.append(index)
            clearances.append(clearance)
            if not np.isfinite(first_valid_ms):
                first_valid_ms = ready_ms + 1e3 * (
                    time.perf_counter() - started
                )
    return ValidationStats(
        valid_indices=tuple(valid_indices),
        clearances=tuple(clearances),
        elapsed_ms=1e3 * (time.perf_counter() - started),
        time_first_valid_ms=float(first_valid_ms),
    )


def summarize_results(
    scene: Scene,
    method: str,
    results: MapsResult,
    timings: dict[str, float],
    family_sizes: Sequence[int],
    validation: ValidationStats | None = None,
) -> dict[str, object]:
    compute_ms = sum(
        timings.get(key, 0.0)
        for key in ("envelope_build_ms", "factor_ms", "iteration_ms")
    )
    if validation is None:
        validation = validate_result_batch(scene, results, ready_ms=compute_ms)
    valid_indices = validation.valid_indices
    clearances = validation.clearances
    statuses = np.asarray(results.status, dtype=np.int32)
    counts = {
        MapsStatus(value).name: int(np.sum(statuses == value))
        for value in np.unique(statuses)
    }
    iterations = np.asarray(results.iterations, dtype=np.float64)
    objectives = np.asarray(results.objective, dtype=np.float64)
    if valid_indices:
        valid_objectives = objectives[list(valid_indices)]
        incumbent_offset = int(np.argmin(valid_objectives))
        best_objective = float(valid_objectives[incumbent_offset])
        minimum_clearance = float(clearances[incumbent_offset])
    else:
        best_objective = np.inf
        minimum_clearance = np.nan
    total_ms = compute_ms + validation.elapsed_ms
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
        "validation_ms": validation.elapsed_ms,
        "total_ms": total_ms,
        "median_iterations": float(np.median(iterations)),
        "p95_iterations": float(np.percentile(iterations, 95)),
        "time_first_valid_ms": validation.time_first_valid_ms,
        "valid_rate": float(bool(valid_indices)),
        "objective": best_objective,
        "min_clearance": minimum_clearance,
        "status_counts": json.dumps(counts, sort_keys=True),
    }


def run_exact(scene: Scene, cfg: MapsConfig) -> tuple[dict[str, object], MapsResult]:
    warm_scaling = build_adaptive_scaling(
        scene.base, (scene.nodes[0],), cfg
    )
    warm_base, (warm_node,) = apply_family_scaling(
        scene.base, (scene.nodes[0],), warm_scaling
    )
    warm_metric = exact_gram_metric(warm_node)
    warm_check = verify_envelope(warm_metric, (warm_node,), cfg.psd_tol)
    if not warm_check.valid:
        raise RuntimeError(f"exact metric failed PSD check: {warm_check}")
    started = time.perf_counter()
    warm_factor = build_metric_factor(warm_base, warm_metric, rho=1.0)
    factor_warm_ms = 1e3 * (time.perf_counter() - started)

    solve_cfg = replace(cfg, max_iterations=cfg.polish_iterations)
    kernel = jax.jit(
        lambda base, node, metric, factor: solve_maps_node(
            solve_cfg, base, node, metric, factor
        )
    )
    started = time.perf_counter()
    warm_result = kernel(
        warm_base, warm_node, warm_metric, warm_factor
    )
    _block_result(warm_result)
    solve_warm_ms = 1e3 * (time.perf_counter() - started)

    envelope_ms = 0.0
    factor_times: list[float] = []
    iteration_times: list[float] = []
    validation_ms = 0.0
    cumulative_ms = 0.0
    first_valid_ms = np.inf
    valid_indices: list[int] = []
    clearances: list[float] = []
    results: list[MapsResult] = []
    for index, node in enumerate(scene.nodes):
        started = time.perf_counter()
        scaling = build_adaptive_scaling(
            scene.base, (node,), cfg
        )
        base_scaled, (node_scaled,) = apply_family_scaling(
            scene.base, (node,), scaling
        )
        metric = exact_gram_metric(node_scaled)
        check = verify_envelope(metric, (node_scaled,), cfg.psd_tol)
        if not check.valid:
            raise RuntimeError(f"exact metric failed PSD check: {check}")
        elapsed = 1e3 * (time.perf_counter() - started)
        envelope_ms += elapsed
        cumulative_ms += elapsed

        started = time.perf_counter()
        factor = build_metric_factor(base_scaled, metric, rho=1.0)
        elapsed = 1e3 * (time.perf_counter() - started)
        factor_times.append(elapsed)
        cumulative_ms += elapsed

        started = time.perf_counter()
        result = kernel(base_scaled, node_scaled, metric, factor)
        _block_result(result)
        result = unscale_result(result, scaling)
        elapsed = 1e3 * (time.perf_counter() - started)
        iteration_times.append(elapsed)
        cumulative_ms += elapsed

        started = time.perf_counter()
        valid, clearance = validate_scene_result(
            scene, index, result, tolerance=VALIDATION_TOLERANCE
        )
        elapsed = 1e3 * (time.perf_counter() - started)
        validation_ms += elapsed
        cumulative_ms += elapsed
        if scene.circles:
            final_rows = node
            for scp_iteration in range(5):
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
                started = time.perf_counter()
                scaling = build_adaptive_scaling(
                    scene.base, (final_rows,), cfg
                )
                base_scaled, (rows_scaled,) = apply_family_scaling(
                    scene.base, (final_rows,), scaling
                )
                metric = exact_gram_metric(rows_scaled)
                check = verify_envelope(metric, (rows_scaled,), cfg.psd_tol)
                if not check.valid:
                    raise RuntimeError(
                        f"circle exact metric failed PSD check: {check}"
                    )
                state = scale_state(
                    initialize_maps_state(
                        scene.base,
                        final_rows,
                        x=result.x,
                        u=result.u,
                    ),
                    scaling,
                )
                elapsed = 1e3 * (time.perf_counter() - started)
                envelope_ms += elapsed
                cumulative_ms += elapsed

                started = time.perf_counter()
                factor = build_metric_factor(base_scaled, metric, rho=1.0)
                elapsed = 1e3 * (time.perf_counter() - started)
                factor_times.append(elapsed)
                cumulative_ms += elapsed

                started = time.perf_counter()
                result = kernel(base_scaled, rows_scaled, metric, factor)
                _block_result(result)
                result = unscale_result(result, scaling)
                elapsed = 1e3 * (time.perf_counter() - started)
                iteration_times.append(elapsed)
                cumulative_ms += elapsed

                started = time.perf_counter()
                valid, clearance = validate_scene_result(
                    scene,
                    index,
                    result,
                    tolerance=VALIDATION_TOLERANCE,
                )
                elapsed = 1e3 * (time.perf_counter() - started)
                validation_ms += elapsed
                cumulative_ms += elapsed
            if not valid:
                result = result._replace(
                    status=jnp.asarray(MapsStatus.UNKNOWN_SCP, dtype=jnp.int32)
                )
        if valid:
            valid_indices.append(index)
            clearances.append(clearance)
            result = result._replace(
                status=jnp.asarray(
                    MapsStatus.VALIDATED_FEASIBLE, dtype=jnp.int32
                )
            )
            if not np.isfinite(first_valid_ms):
                first_valid_ms = cumulative_ms
        results.append(result)
    batched = _stack_results(results)
    factor_ms = float(np.sum(factor_times))
    iteration_ms = float(np.sum(iteration_times))
    factor_compile_ms = max(0.0, factor_warm_ms - float(np.median(factor_times)))
    solve_compile_ms = max(0.0, solve_warm_ms - iteration_times[0])
    timings = {
        "envelope_build_ms": envelope_ms,
        "factor_ms": factor_ms,
        "iteration_ms": iteration_ms,
        "jit_compile_ms": factor_compile_ms + solve_compile_ms,
    }
    validation = ValidationStats(
        valid_indices=tuple(valid_indices),
        clearances=tuple(clearances),
        elapsed_ms=validation_ms,
        time_first_valid_ms=float(first_valid_ms),
    )
    summary = summarize_results(
        scene,
        "exact",
        batched,
        timings,
        [1] * len(results),
        validation,
    )
    return summary, batched


def run_shared_family(
    scene: Scene,
    cfg: MapsConfig,
    *,
    family_indices: Sequence[Sequence[int]],
    method: str,
    screened: bool = False,
    setup_ms: float = 0.0,
) -> tuple[dict[str, object], MapsResult]:
    envelope_ms = setup_ms
    factor_ms = 0.0
    first_run_ms = 0.0
    steady_ms = 0.0
    indexed_results: dict[int, MapsResult] = {}
    kernel = build_maps_batch_kernel(
        cfg,
        iteration_limit=cfg.family_iterations,
        screened=screened,
    )
    for indices in family_indices:
        original_nodes = tuple(scene.nodes[index] for index in indices)
        started = time.perf_counter()
        scaling = build_adaptive_scaling(
            scene.base, original_nodes, cfg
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
    if screened:
        return {
            **timings,
            "family_count": len(sizes),
            "median_family_size": float(np.median(sizes)),
        }, ordered
    return summarize_results(scene, method, ordered, timings, sizes), ordered


def automatic_family_indices(
    scene: Scene,
    max_families: int = 4,
    min_family_size: int = 16,
):
    if max_families <= 0 or min_family_size <= 0:
        raise ValueError("family sizing parameters must be positive")
    active_counts = np.asarray(
        [int(np.sum(np.asarray(node.active))) for node in scene.nodes]
    )
    order = np.argsort(active_counts, kind="stable")
    family_count = min(
        max_families,
        max(1, len(scene.nodes) // min_family_size),
    )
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
    *,
    top_k: int = 4,
) -> tuple[dict[str, object], MapsResult]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    selection_started = time.perf_counter()
    results = [_result_lane(family_result, index) for index in range(len(scene.nodes))]
    objective = np.asarray(family_result.objective, dtype=np.float64)
    primal = np.asarray(family_result.primal_residual, dtype=np.float64)
    dual = np.asarray(family_result.dual_residual, dtype=np.float64)
    finite = np.isfinite(objective) & np.isfinite(primal) & np.isfinite(dual)
    score = np.where(
        finite,
        objective + cfg.screen_residual_weight * (primal + dual),
        np.inf,
    )
    selected = [
        int(index)
        for index in np.argsort(score, kind="stable")[: min(top_k, len(scene.nodes))]
        if finite[index]
    ]

    polish_envelope_ms = 1e3 * (time.perf_counter() - selection_started)
    polish_factor_ms = 0.0
    polish_iteration_ms = 0.0
    polish_compile_ms = 0.0
    polish_validation_ms = 0.0
    valid_indices: list[int] = []
    clearances: list[float] = []
    first_valid_ms = np.inf
    if selected:
        warm_index = selected[0]
        warm_scaling = build_adaptive_scaling(
            scene.base,
            (scene.nodes[warm_index],),
            cfg,
        )
        warm_base, (warm_node,) = apply_family_scaling(
            scene.base, (scene.nodes[warm_index],), warm_scaling
        )
        warm_metric = exact_gram_metric(warm_node)
        warm_factor = build_metric_factor(warm_base, warm_metric, rho=1.0)
        screened_lane = results[warm_index]
        warm_state = scale_state(
            MapsState(
                screened_lane.x,
                screened_lane.u,
                screened_lane.w,
                screened_lane.y,
            ),
            warm_scaling,
        )
        polish_cfg = replace(cfg, max_iterations=cfg.polish_iterations)
        kernel = jax.jit(
            lambda base, node, metric, factor, state: solve_maps_node(
                polish_cfg,
                base,
                node,
                metric,
                factor,
                state,
            )
        )
        started = time.perf_counter()
        warm_result = kernel(
            warm_base,
            warm_node,
            warm_metric,
            warm_factor,
            warm_state,
        )
        _block_result(warm_result)
        warm_ms = 1e3 * (time.perf_counter() - started)

    for selected_offset, index in enumerate(selected):
        node = scene.nodes[index]
        started = time.perf_counter()
        scaling = build_adaptive_scaling(
            scene.base, (node,), cfg
        )
        base_scaled, (node_scaled,) = apply_family_scaling(
            scene.base, (node,), scaling
        )
        metric = exact_gram_metric(node_scaled)
        check = verify_envelope(metric, (node_scaled,), cfg.psd_tol)
        if not check.valid:
            raise RuntimeError(f"polish exact metric failed PSD check: {check}")
        screened_lane = results[index]
        state = scale_state(
            MapsState(
                screened_lane.x,
                screened_lane.u,
                screened_lane.w,
                screened_lane.y,
            ),
            scaling,
        )
        polish_envelope_ms += 1e3 * (time.perf_counter() - started)
        started = time.perf_counter()
        factor = build_metric_factor(base_scaled, metric, rho=1.0)
        polish_factor_ms += 1e3 * (time.perf_counter() - started)
        started = time.perf_counter()
        result = kernel(base_scaled, node_scaled, metric, factor, state)
        _block_result(result)
        result = unscale_result(result, scaling)
        solve_ms = 1e3 * (time.perf_counter() - started)
        polish_iteration_ms += solve_ms
        if selected_offset == 0:
            polish_compile_ms = max(0.0, warm_ms - solve_ms)

        started = time.perf_counter()
        valid, clearance = validate_scene_result(
            scene, index, result, tolerance=VALIDATION_TOLERANCE
        )
        polish_validation_ms += 1e3 * (time.perf_counter() - started)
        if scene.circles:
            final_rows = node
            for scp_iteration in range(5):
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
                started = time.perf_counter()
                scaling = build_adaptive_scaling(
                    scene.base,
                    (final_rows,),
                    cfg,
                )
                base_scaled, (rows_scaled,) = apply_family_scaling(
                    scene.base, (final_rows,), scaling
                )
                metric = exact_gram_metric(rows_scaled)
                check = verify_envelope(metric, (rows_scaled,), cfg.psd_tol)
                if not check.valid:
                    raise RuntimeError(
                        f"circle polish metric failed PSD check: {check}"
                    )
                state = scale_state(
                    initialize_maps_state(
                        scene.base,
                        final_rows,
                        x=result.x,
                        u=result.u,
                    ),
                    scaling,
                )
                polish_envelope_ms += 1e3 * (time.perf_counter() - started)
                started = time.perf_counter()
                factor = build_metric_factor(base_scaled, metric, rho=1.0)
                polish_factor_ms += 1e3 * (time.perf_counter() - started)
                started = time.perf_counter()
                result = kernel(
                    base_scaled, rows_scaled, metric, factor, state
                )
                _block_result(result)
                result = unscale_result(result, scaling)
                polish_iteration_ms += 1e3 * (time.perf_counter() - started)
                started = time.perf_counter()
                valid, clearance = validate_scene_result(
                    scene,
                    index,
                    result,
                    tolerance=VALIDATION_TOLERANCE,
                )
                polish_validation_ms += 1e3 * (
                    time.perf_counter() - started
                )
            if not valid:
                result = result._replace(
                    status=jnp.asarray(MapsStatus.UNKNOWN_SCP, dtype=jnp.int32)
                )
        if valid:
            valid_indices.append(index)
            clearances.append(clearance)
            result = result._replace(
                status=jnp.asarray(
                    MapsStatus.VALIDATED_FEASIBLE, dtype=jnp.int32
                )
            )
            if not np.isfinite(first_valid_ms):
                first_valid_ms = (
                    float(family_summary["envelope_build_ms"])
                    + float(family_summary["factor_ms"])
                    + float(family_summary["iteration_ms"])
                    + polish_envelope_ms
                    + polish_factor_ms
                    + polish_iteration_ms
                    + polish_validation_ms
                )
        results[index] = result
    batched = _stack_results(results)
    timings = {
        "jit_compile_ms": (
            float(family_summary["jit_compile_ms"]) + polish_compile_ms
        ),
        "envelope_build_ms": (
            float(family_summary["envelope_build_ms"]) + polish_envelope_ms
        ),
        "factor_ms": float(family_summary["factor_ms"]) + polish_factor_ms,
        "iteration_ms": (
            float(family_summary["iteration_ms"]) + polish_iteration_ms
        ),
    }
    sizes = [
        int(round(float(family_summary["median_family_size"])))
    ] * int(family_summary["family_count"])
    validation = ValidationStats(
        valid_indices=tuple(valid_indices),
        clearances=tuple(clearances),
        elapsed_ms=polish_validation_ms,
        time_first_valid_ms=float(first_valid_ms),
    )
    return summarize_results(
        scene, "family+polish", batched, timings, sizes, validation
    ), batched


def run_scene(
    scene: Scene,
    cfg: MapsConfig,
    *,
    top_k: int = 4,
) -> tuple[list[dict[str, object]], dict[str, MapsResult]]:
    all_indices = (tuple(range(len(scene.nodes))),)
    exact_summary, exact_result = run_exact(scene, cfg)
    global_summary, global_result = run_shared_family(
        scene, cfg, family_indices=all_indices, method="global"
    )
    started = time.perf_counter()
    family_indices = automatic_family_indices(scene)
    family_setup_ms = 1e3 * (time.perf_counter() - started)
    family_summary, family_result = run_shared_family(
        scene,
        cfg,
        family_indices=family_indices,
        method="family",
        setup_ms=family_setup_ms,
    )
    screen_cfg = replace(cfg, family_iterations=cfg.screen_iterations)
    screen_summary, screen_result = run_shared_family(
        scene,
        screen_cfg,
        family_indices=family_indices,
        method="family-screen",
        screened=True,
        setup_ms=family_setup_ms,
    )
    polish_summary, polish_result = run_family_polish(
        scene, cfg, screen_result, screen_summary, top_k=top_k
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
        "jit_compile_ms", "envelope_build_ms", "factor_ms", "iteration_ms",
        "total_ms", "median_iterations", "p95_iterations",
        "time_first_valid_ms", "valid_rate", "objective", "min_clearance",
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
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--screen-iterations", type=int)
    parser.add_argument("--screen-residual-weight", type=float, default=1.0)
    parser.add_argument("--family-iterations", type=int)
    parser.add_argument("--polish-iterations", type=int)
    parser.add_argument("--top-k", type=int, default=4)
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
    if args.top_k <= 0:
        raise ValueError("top-k must be positive")
    if args.screen_residual_weight < 0.0:
        raise ValueError("screen-residual-weight must be nonnegative")
    for name in (
        "max_iterations",
        "screen_iterations",
        "family_iterations",
        "polish_iterations",
    ):
        value = getattr(args, name)
        if value is not None and value <= 0:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    default_max_iterations = 100 if args.quick else 200
    default_screen_iterations = 16 if args.quick else 64
    default_family_iterations = 100 if args.quick else 400
    default_polish_iterations = 400
    cfg = MapsConfig(
        max_iterations=(
            args.max_iterations
            if args.max_iterations is not None
            else default_max_iterations
        ),
        family_iterations=(
            args.family_iterations
            if args.family_iterations is not None
            else default_family_iterations
        ),
        polish_iterations=(
            args.polish_iterations
            if args.polish_iterations is not None
            else default_polish_iterations
        ),
        screen_iterations=(
            args.screen_iterations
            if args.screen_iterations is not None
            else default_screen_iterations
        ),
        screen_residual_weight=args.screen_residual_weight,
        eps_abs=2e-5,
        eps_rel=2e-5,
        original_tolerance=VALIDATION_TOLERANCE,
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
        scene_summaries, scene_results = run_scene(
            scene, cfg, top_k=args.top_k
        )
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
