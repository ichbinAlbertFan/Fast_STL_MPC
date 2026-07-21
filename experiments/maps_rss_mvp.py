from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
from itertools import product
import json
from pathlib import Path
import sys
import time
from typing import Mapping, Sequence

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
    original_candidate_scores,
    repair_envelope_roundoff,
    scale_state,
    solve_maps_node,
    stack_nodes,
    unscale_result,
    validate_circle_trajectory,
    validate_qp_result,
    verify_envelope,
)
from primal_dual_ilqr.stl_event_graph import (
    CompiledSchedule,
    EventGraphSchedule,
    EventGraphTask,
    build_logic_group_envelope,
    validate_trajectory as validate_event_graph_trajectory,
)


@dataclass(frozen=True)
class EventSpec:
    start: int
    dwell: int
    center: tuple[float, float]
    tolerance: float
    name: str = ""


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
    logic_task: EventGraphTask | None = None
    logic_schedules: tuple[EventGraphSchedule, ...] = ()
    compiled_schedules: tuple[CompiledSchedule, ...] = ()
    logic_label: str = ""
    schedule_space_count: int | None = None
    event_assignments_exhaustive: bool = False
    obstacle_faces_exhaustive: bool = False
    producer_exhaustive: bool = False
    model_setup_ms: float = 0.0
    logic_compile_ms: float = 0.0
    objective_offset: float = 0.0
    candidate_pool_hash: str = ""


@dataclass(frozen=True)
class ValidationStats:
    valid_indices: tuple[int, ...]
    clearances: tuple[float, ...]
    elapsed_ms: float
    time_first_valid_ms: float


@dataclass(frozen=True)
class SceneIncumbent:
    node_index: int
    result: MapsResult
    clearance: float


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


def make_double_integrator_base(
    T: int,
    dt: float = 0.2,
    *,
    initial_state: Sequence[float] = (-2.0, 0.0, 0.0, 0.0),
    goal_state: Sequence[float] = (2.0, 0.0, 0.0, 0.0),
) -> BaseQP:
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
    goal = jnp.asarray(goal_state, dtype=jnp.float64)
    if goal.shape != (nx,):
        raise ValueError("goal_state must have shape (4,)")
    q = -jnp.einsum("tij,j->ti", Q, goal)
    R = jnp.tile((0.08 * jnp.eye(nu))[None, :, :], (T, 1, 1))
    initial = jnp.asarray(initial_state, dtype=jnp.float64)
    if initial.shape != (nx,):
        raise ValueError("initial_state must have shape (4,)")
    c = jnp.zeros((T + 1, nx)).at[0].set(initial)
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
    coefficient_blocks = jax.device_get(
        (base.Q, base.q, base.R, base.r, base.M, base.A, base.B)
    )
    positive_coefficients: list[np.ndarray] = []
    for block in coefficient_blocks:
        absolute = np.abs(np.asarray(block))
        values = absolute[absolute > 1e-12]
        if values.size:
            positive_coefficients.append(values)
    coefficient_range = (
        float(np.max(np.concatenate(positive_coefficients))
              / np.min(np.concatenate(positive_coefficients)))
        if positive_coefficients
        else 1.0
    )
    if (
        dynamic_range <= row_dynamic_range_trigger
        and coefficient_range <= variable_dynamic_range_trigger
    ):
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


def _apply_base_scaling_host(base: BaseQP, scaling: FamilyScaling) -> BaseQP:
    Q, q, R, r, M, A, B, c, sx, su, gamma = jax.device_get(
        (
            base.Q,
            base.q,
            base.R,
            base.r,
            base.M,
            base.A,
            base.B,
            base.c,
            scaling.Sx,
            scaling.Su,
            scaling.objective_scale,
        )
    )
    sx = np.asarray(sx)
    su = np.asarray(su)
    gamma = float(np.asarray(gamma))
    return BaseQP(
        Q=jnp.asarray(gamma * np.asarray(Q) * sx[None, :, None] * sx[None, None, :]),
        q=jnp.asarray(gamma * np.asarray(q) * sx[None, :]),
        R=jnp.asarray(gamma * np.asarray(R) * su[None, :, None] * su[None, None, :]),
        r=jnp.asarray(gamma * np.asarray(r) * su[None, :]),
        M=jnp.asarray(gamma * np.asarray(M) * sx[None, :, None] * su[None, None, :]),
        A=jnp.asarray(np.asarray(A) * sx[None, None, :] / sx[None, :, None]),
        B=jnp.asarray(np.asarray(B) * su[None, None, :] / sx[None, :, None]),
        c=jnp.asarray(np.asarray(c) / sx[None, :]),
    )


def _stack_scaled_nodes_host(
    nodes: Sequence[NodeRows], scaling: FamilyScaling
) -> NodeRows:
    payload = jax.device_get(
        tuple(
            (node.C, node.D, node.lb, node.ub, node.active, node.schedule_id)
            for node in nodes
        )
    )
    sx, su, row_scale = jax.device_get(
        (scaling.Sx, scaling.Su, scaling.row_scale)
    )
    sx = np.asarray(sx)
    su = np.asarray(su)
    row_scale = np.asarray(row_scale)
    C = np.stack([np.asarray(item[0]) for item in payload])
    D = np.stack([np.asarray(item[1]) for item in payload])
    lb = np.stack([np.asarray(item[2]) for item in payload])
    ub = np.stack([np.asarray(item[3]) for item in payload])
    active = np.stack([np.asarray(item[4]) for item in payload])
    schedule_id = np.asarray([item[5] for item in payload], dtype=np.int32)
    return NodeRows(
        C=jnp.asarray(C * sx[None, None, None, :] * row_scale[None, ..., None]),
        D=jnp.asarray(D * su[None, None, None, :] * row_scale[None, ..., None]),
        lb=jnp.asarray(lb * row_scale[None, ...]),
        ub=jnp.asarray(ub * row_scale[None, ...]),
        active=jnp.asarray(active),
        schedule_id=jnp.asarray(schedule_id),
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
    if scene.logic_task is not None:
        validation = validate_event_graph_trajectory(
            scene.logic_task,
            x,
            np.asarray(result.u),
            scene.base,
            tolerance=tolerance,
        )
        return (
            validation.valid
            and validation.minimum_stl_robustness >= 0.0
            and validation.certified_obstacle_clearance_lower_bound >= 0.0,
            validation.certified_obstacle_clearance_lower_bound,
        )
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


def select_scene_incumbent(
    scene: Scene,
    results: MapsResult,
    *,
    tolerance: float = VALIDATION_TOLERANCE,
) -> SceneIncumbent | None:
    """Return the lowest-objective certified candidate that passes revalidation."""
    best: SceneIncumbent | None = None
    best_objective = np.inf
    for index in range(len(scene.nodes)):
        lane = _result_lane(results, index)
        if (
            MapsStatus(int(np.asarray(lane.status)))
            != MapsStatus.VALIDATED_FEASIBLE
        ):
            continue
        valid, clearance = validate_scene_result(
            scene, index, lane, tolerance=tolerance
        )
        objective = float(np.asarray(lane.objective))
        if valid and np.isfinite(objective) and objective < best_objective:
            best = SceneIncumbent(index, lane, float(clearance))
            best_objective = objective
    return best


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
    use_logic_groups: bool = False,
) -> tuple[dict[str, object], MapsResult]:
    envelope_ms = setup_ms
    factor_ms = 0.0
    first_run_ms = 0.0
    steady_ms = 0.0
    factor_compile_ms = 0.0
    scaling_ms = 0.0
    packing_ms = 0.0
    metric_ms = 0.0
    indexed_results: dict[int, MapsResult] = {}
    kernel = build_maps_batch_kernel(
        cfg,
        iteration_limit=cfg.family_iterations,
        screened=screened,
    )
    for family_offset, indices in enumerate(family_indices):
        original_nodes = tuple(scene.nodes[index] for index in indices)
        started = time.perf_counter()
        scaling = build_adaptive_scaling(
            scene.base, original_nodes, cfg
        )
        scaling_ms += 1e3 * (time.perf_counter() - started)
        if use_logic_groups and scene.compiled_schedules:
            started = time.perf_counter()
            base_scaled = _apply_base_scaling_host(scene.base, scaling)
            batched_nodes = _stack_scaled_nodes_host(original_nodes, scaling)
            packing_ms += 1e3 * (time.perf_counter() - started)
            compiled_family = tuple(
                scene.compiled_schedules[index] for index in indices
            )
            started = time.perf_counter()
            metric = build_logic_group_envelope(
                compiled_family,
                scaling=scaling,
                psd_tol=cfg.psd_tol,
            )
            metric_ms += 1e3 * (time.perf_counter() - started)
            check = None
        else:
            base_scaled, nodes_scaled = apply_family_scaling(
                scene.base, original_nodes, scaling
            )
            batched_nodes = stack_nodes(nodes_scaled)
            metric = build_family_gershgorin_envelope(nodes_scaled)
            metric = repair_envelope_roundoff(
                metric, nodes_scaled, tol=cfg.psd_tol
            )
            check = verify_envelope(metric, nodes_scaled, cfg.psd_tol)
        if check is not None and not check.valid:
            raise RuntimeError(f"family metric failed PSD check: {check}")
        if use_logic_groups and scene.compiled_schedules:
            envelope_ms = setup_ms + scaling_ms + packing_ms + metric_ms
        else:
            envelope_ms += 1e3 * (time.perf_counter() - started)

        if family_offset == 0:
            started = time.perf_counter()
            warm_factor = build_metric_factor(base_scaled, metric, rho=1.0)
            jax.block_until_ready(warm_factor.control_cholesky)
            warm_factor_ms = 1e3 * (time.perf_counter() - started)
        started = time.perf_counter()
        factor = build_metric_factor(base_scaled, metric, rho=1.0)
        jax.block_until_ready(factor.control_cholesky)
        elapsed_factor_ms = 1e3 * (time.perf_counter() - started)
        factor_ms += elapsed_factor_ms
        if family_offset == 0:
            factor_compile_ms = max(0.0, warm_factor_ms - elapsed_factor_ms)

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
        "jit_compile_ms": (
            factor_compile_ms + max(0.0, first_run_ms - steady_ms)
        ),
        "scaling_ms": scaling_ms,
        "packing_ms": packing_ms,
        "metric_ms": metric_ms,
    }
    sizes = [len(indices) for indices in family_indices]
    if screened:
        return {
            **timings,
            "family_count": len(sizes),
            "median_family_size": float(np.median(sizes)),
        }, ordered
    compute_ms = sum(
        timings[key]
        for key in ("envelope_build_ms", "factor_ms", "iteration_ms")
    )
    validation = validate_result_batch(scene, ordered, ready_ms=compute_ms)
    if validation.valid_indices:
        valid_indices = set(validation.valid_indices)
        ordered = _stack_results(
            [
                _result_lane(ordered, index)._replace(
                    status=jnp.asarray(
                        MapsStatus.VALIDATED_FEASIBLE, dtype=jnp.int32
                    )
                )
                if index in valid_indices
                else _result_lane(ordered, index)
                for index in range(len(scene.nodes))
            ]
        )
    return (
        summarize_results(
            scene, method, ordered, timings, sizes, validation
        ),
        ordered,
    )


def automatic_family_indices(
    scene: Scene,
    max_families: int = 4,
    min_family_size: int = 16,
):
    if max_families <= 0 or min_family_size <= 0:
        raise ValueError("family sizing parameters must be positive")
    active_counts = [int(np.sum(np.asarray(node.active))) for node in scene.nodes]
    if scene.compiled_schedules:
        order = np.asarray(
            sorted(
                range(len(scene.nodes)),
                key=lambda index: (
                    scene.compiled_schedules[index].family_signature,
                    active_counts[index],
                    index,
                ),
            ),
            dtype=np.int64,
        )
    else:
        order = np.argsort(np.asarray(active_counts), kind="stable")
    family_count = min(
        max_families,
        max(1, len(scene.nodes) // min_family_size),
    )
    return tuple(
        tuple(int(index) for index in split)
        for split in np.array_split(order, family_count)
        if len(split)
    )


def _diverse_top_k_indices(
    scene: Scene,
    score: np.ndarray,
    top_k: int,
) -> list[int]:
    ordered = [int(index) for index in np.argsort(score, kind="stable") if np.isfinite(score[index])]
    if not scene.logic_schedules:
        return ordered[:top_k]
    selected: list[int] = []
    seen: set[tuple[object, ...]] = set()
    for index in ordered:
        schedule = scene.logic_schedules[index]
        key: tuple[object, ...] = (
            schedule.route_id,
            tuple(assignment.alternative for assignment in schedule.assignments),
        )
        if key in seen:
            continue
        seen.add(key)
        selected.append(index)
        if len(selected) == top_k:
            return selected
    for index in ordered:
        if index not in selected:
            selected.append(index)
            if len(selected) == top_k:
                break
    return selected


def _ranked_top_k_indices(score: np.ndarray, top_k: int) -> list[int]:
    """Return the best finite scores without changing objective rank order."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    return [
        int(index)
        for index in np.argsort(score, kind="stable")
        if np.isfinite(score[index])
    ][:top_k]


def run_family_polish(
    scene: Scene,
    cfg: MapsConfig,
    family_result: MapsResult,
    family_summary: dict[str, object],
    *,
    top_k: int = 4,
    stop_after_valid: int | None = None,
) -> tuple[dict[str, object], MapsResult]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if stop_after_valid is not None and stop_after_valid <= 0:
        raise ValueError("stop_after_valid must be positive")
    selection_started = time.perf_counter()
    host_family_result = jax.device_get(family_result)
    results = [
        MapsResult(
            *(getattr(host_family_result, field)[index] for field in MapsResult._fields)
        )
        for index in range(len(scene.nodes))
    ]
    score = original_candidate_scores(
        scene.base,
        scene.nodes,
        host_family_result,
        residual_weight=cfg.screen_residual_weight,
    )
    finite = np.isfinite(score)
    selected = _ranked_top_k_indices(
        np.where(finite, score, np.inf), min(top_k, len(scene.nodes))
    )

    polish_envelope_ms = 1e3 * (time.perf_counter() - selection_started)
    polish_factor_ms = 0.0
    polish_iteration_ms = 0.0
    polish_compile_ms = 0.0
    polish_validation_ms = 0.0
    valid_indices: list[int] = []
    clearances: list[float] = []
    first_valid_ms = np.inf
    processed_count = 0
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
        processed_count += 1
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
        if (
            stop_after_valid is not None
            and len(valid_indices) >= stop_after_valid
        ):
            break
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
    summary = summarize_results(
        scene, "family+polish", batched, timings, sizes, validation
    )
    if scene.logic_task is not None:
        summary["screen_scaling_ms"] = float(
            family_summary.get("scaling_ms", 0.0)
        )
        summary["screen_packing_ms"] = float(
            family_summary.get("packing_ms", 0.0)
        )
        summary["screen_metric_ms"] = float(
            family_summary.get("metric_ms", 0.0)
        )
        summary["polish_envelope_ms"] = polish_envelope_ms
    if stop_after_valid is not None:
        summary["polished_count"] = processed_count
    return summary, batched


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
        use_logic_groups=bool(scene.compiled_schedules),
    )
    screen_cfg = replace(cfg, family_iterations=cfg.screen_iterations)
    screen_summary, screen_result = run_shared_family(
        scene,
        screen_cfg,
        family_indices=family_indices,
        method="family-screen",
        screened=True,
        setup_ms=family_setup_ms,
        use_logic_groups=bool(scene.compiled_schedules),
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
        writer = csv.DictWriter(
            handle, fieldnames=RESULT_COLUMNS, lineterminator="\n"
        )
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


def _format_plot_ms(value: object | None) -> str:
    if value is None:
        return "n/a"
    numeric = float(value)
    if not np.isfinite(numeric):
        return "n/a"
    return f"{numeric:,.1f} ms"


def _draw_scene_geometry(ax, scene: Scene, schedule: ScheduleSpec) -> None:
    import matplotlib.patches as patches

    safety_margin = 0.05
    obstacle_labeled = False
    safety_labeled = False
    for obstacle in scene.boxes:
        center = np.asarray(obstacle.center, dtype=np.float64)
        half = np.asarray(obstacle.half_extent, dtype=np.float64)
        ax.add_patch(
            patches.Rectangle(
                center - half,
                2.0 * half[0],
                2.0 * half[1],
                edgecolor="#a83d47",
                facecolor="#e76f76",
                linewidth=1.5,
                alpha=0.48,
                label="Obstacle" if not obstacle_labeled else None,
                zorder=1,
            )
        )
        obstacle_labeled = True
        expanded = half + safety_margin
        ax.add_patch(
            patches.Rectangle(
                center - expanded,
                2.0 * expanded[0],
                2.0 * expanded[1],
                edgecolor="#a83d47",
                facecolor="none",
                linestyle="--",
                linewidth=1.2,
                label=(
                    "Nominal safety boundary"
                    if not safety_labeled
                    else None
                ),
                zorder=2,
            )
        )
        safety_labeled = True

    if scene.logic_task is not None:
        task = scene.logic_task
        for obstacle in task.obstacles:
            centers = np.asarray(obstacle.centers, dtype=np.float64)
            half = np.asarray(obstacle.half_extent, dtype=np.float64)
            moving = not np.allclose(centers, centers[0])
            snapshot_stages = (
                tuple(dict.fromkeys((0, task.horizon // 2, task.horizon)))
                if moving
                else (0,)
            )
            if moving:
                ax.plot(
                    centers[:, 0],
                    centers[:, 1],
                    linestyle=":",
                    linewidth=1.2,
                    color="#8b2635",
                    label="Obstacle motion" if not obstacle_labeled else None,
                    zorder=1,
                )
            for snapshot_index, stage in enumerate(snapshot_stages):
                center = centers[stage]
                alpha = 0.24 + 0.16 * snapshot_index
                ax.add_patch(
                    patches.Rectangle(
                        center - half,
                        2.0 * half[0],
                        2.0 * half[1],
                        edgecolor="#a83d47",
                        facecolor="#e76f76",
                        linewidth=1.2,
                        alpha=alpha,
                        label=(
                            "Moving obstacle" if moving else "Obstacle"
                        ) if not obstacle_labeled else None,
                        zorder=1,
                    )
                )
                obstacle_labeled = True
                expanded = half + obstacle.margin
                ax.add_patch(
                    patches.Rectangle(
                        center - expanded,
                        2.0 * expanded[0],
                        2.0 * expanded[1],
                        edgecolor="#a83d47",
                        facecolor="none",
                        linestyle="--",
                        linewidth=0.9,
                        alpha=0.75,
                        label=(
                            "Safety boundary" if not safety_labeled else None
                        ),
                        zorder=2,
                    )
                )
                safety_labeled = True
                if moving:
                    ax.annotate(
                        f"t={stage}",
                        xy=center,
                        xytext=(4, 4),
                        textcoords="offset points",
                        fontsize=7,
                        color="#8b2635",
                    )

        guard_labeled = False
        for until in task.strong_until:
            predicate = until.guard
            if predicate.representative is None or predicate.row_count != 2:
                continue
            lower = np.asarray(predicate.lower, dtype=np.float64)
            upper = np.asarray(predicate.upper, dtype=np.float64)
            if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
                continue
            center = np.asarray(predicate.representative, dtype=np.float64)
            half = 0.5 * (upper - lower)
            ax.add_patch(
                patches.Rectangle(
                    center - half,
                    2.0 * half[0],
                    2.0 * half[1],
                    edgecolor="#287c8e",
                    facecolor="#287c8e",
                    linewidth=1.2,
                    linestyle="-.",
                    alpha=0.08,
                    label="Strong-until guard" if not guard_labeled else None,
                    zorder=0,
                )
            )
            guard_labeled = True

    for center_value, radius in scene.circles:
        center = np.asarray(center_value, dtype=np.float64)
        ax.add_patch(
            patches.Circle(
                center,
                radius,
                edgecolor="#a83d47",
                facecolor="#e76f76",
                linewidth=1.5,
                alpha=0.48,
                label="Obstacle" if not obstacle_labeled else None,
                zorder=1,
            )
        )
        obstacle_labeled = True
        ax.add_patch(
            patches.Circle(
                center,
                radius + safety_margin,
                edgecolor="#a83d47",
                facecolor="none",
                linestyle="--",
                linewidth=1.2,
                label=(
                    "Nominal safety boundary"
                    if not safety_labeled
                    else None
                ),
                zorder=2,
            )
        )
        safety_labeled = True

    target_colors = ("#238b57", "#7251a3", "#cf7c16")
    for event_index, event in enumerate(schedule.events):
        color = target_colors[event_index % len(target_colors)]
        center = np.asarray(event.center, dtype=np.float64)
        ax.add_patch(
            patches.Rectangle(
                center - event.tolerance,
                2.0 * event.tolerance,
                2.0 * event.tolerance,
                edgecolor=color,
                facecolor=color,
                alpha=0.12,
                linewidth=2.0,
                label="Target region" if event_index == 0 else None,
                zorder=2,
            )
        )
        ax.scatter(
            center[0],
            center[1],
            marker="*",
            s=240,
            color=color,
            edgecolors="white",
            linewidths=0.8,
            label="Target center" if event_index == 0 else None,
            zorder=6,
        )
        final_stage = event.start + event.dwell - 1
        if center[1] > 0.65:
            label_offset = (6, -31 - 12 * (event_index % 2))
        else:
            label_offset = (6, 7) if event_index % 2 == 0 else (6, -38)
        event_label = event.name or f"Target {event_index + 1}"
        ax.annotate(
            f"{event_label}\nt={event.start}:{final_stage}",
            xy=center,
            xytext=label_offset,
            textcoords="offset points",
            color=color,
            fontsize=8,
            fontweight="bold",
            zorder=7,
        )


def _scene_plot_limits(
    scene: Scene,
    incumbents: Sequence[SceneIncumbent | None],
) -> tuple[tuple[float, float], tuple[float, float]]:
    point_sets: list[np.ndarray] = [
        np.asarray(scene.base.c[0, :2], dtype=np.float64)[None, :]
    ]
    selected_schedules: list[ScheduleSpec] = []
    for incumbent in incumbents:
        if incumbent is None:
            continue
        point_sets.append(np.asarray(incumbent.result.x[:, :2], dtype=np.float64))
        selected_schedules.append(scene.schedules[incumbent.node_index])
    if not selected_schedules and scene.schedules:
        selected_schedules.append(scene.schedules[0])

    for schedule in selected_schedules:
        for event in schedule.events:
            center = np.asarray(event.center, dtype=np.float64)
            extent = np.full(2, event.tolerance)
            point_sets.append(np.stack((center - extent, center + extent)))
    for obstacle in scene.boxes:
        center = np.asarray(obstacle.center, dtype=np.float64)
        extent = np.asarray(obstacle.half_extent, dtype=np.float64) + 0.05
        point_sets.append(np.stack((center - extent, center + extent)))
    if scene.logic_task is not None:
        for obstacle in scene.logic_task.obstacles:
            centers = np.asarray(obstacle.centers, dtype=np.float64)
            extent = np.asarray(obstacle.half_extent, dtype=np.float64) + obstacle.margin
            point_sets.append(centers - extent)
            point_sets.append(centers + extent)
        for until in scene.logic_task.strong_until:
            predicate = until.guard
            if predicate.representative is None or predicate.row_count != 2:
                continue
            lower = np.asarray(predicate.lower, dtype=np.float64)
            upper = np.asarray(predicate.upper, dtype=np.float64)
            if np.all(np.isfinite(lower)) and np.all(np.isfinite(upper)):
                point_sets.append(np.stack((lower, upper)))
    for center_value, radius in scene.circles:
        center = np.asarray(center_value, dtype=np.float64)
        extent = np.full(2, radius + 0.05)
        point_sets.append(np.stack((center - extent, center + extent)))

    points = np.concatenate(point_sets, axis=0)
    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    span = np.maximum(upper - lower, 1.0)
    padding = np.maximum(0.12 * span, 0.35)
    return (
        (float(lower[0] - padding[0]), float(upper[0] + padding[0])),
        (float(lower[1] - padding[1]), float(upper[1] + padding[1])),
    )


def plot_scene_results(
    scene: Scene,
    summaries: Sequence[Mapping[str, object]],
    results: Mapping[str, MapsResult],
    output_path: str | Path,
    *,
    methods: Sequence[str] = ("exact", "family+polish"),
    show: bool = False,
) -> Path:
    """Plot validated incumbents and benchmark metadata for one scene."""
    import matplotlib.pyplot as plt

    if not methods:
        raise ValueError("at least one plot method is required")
    missing = [method for method in methods if method not in results]
    if missing:
        raise ValueError(f"plot methods are missing results: {missing}")

    summary_by_method = {
        str(summary["method"]): summary for summary in summaries
    }
    incumbents = [
        select_scene_incumbent(scene, results[method]) for method in methods
    ]
    x_limits, y_limits = _scene_plot_limits(scene, incumbents)
    panel_width = 6.2
    fig, axes_grid = plt.subplots(
        1,
        len(methods),
        figsize=(panel_width * len(methods), 5.6),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    axes = axes_grid[0]

    for ax, method, incumbent in zip(axes, methods, incumbents):
        summary = summary_by_method.get(method, {})
        schedule = (
            scene.schedules[incumbent.node_index]
            if incumbent is not None
            else scene.schedules[0]
        )
        _draw_scene_geometry(ax, scene, schedule)
        if incumbent is None:
            ax.text(
                0.5,
                0.5,
                "No validated trajectory",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=12,
                color="#8b2635",
                fontweight="bold",
            )
            ax.set_title(
                f"{method} | no incumbent\n"
                f"Solve: {_format_plot_ms(summary.get('total_ms'))} | "
                f"Precompiled pipeline: {_format_plot_ms(summary.get('precompiled_pipeline_ms', summary.get('total_ms')))}\n"
                f"First valid (precompiled): {_format_plot_ms(summary.get('precompiled_first_valid_ms', summary.get('time_first_valid_ms')))}",
                fontsize=10,
                pad=10,
            )
        else:
            trajectory = np.asarray(incumbent.result.x, dtype=np.float64)
            ax.plot(
                trajectory[:, 0],
                trajectory[:, 1],
                "o-",
                color="#2166ac",
                linewidth=2.2,
                markersize=3.2,
                markerfacecolor="white",
                markeredgewidth=0.8,
                label="Planned path",
                zorder=4,
            )
            ax.scatter(
                trajectory[0, 0],
                trajectory[0, 1],
                s=85,
                marker="o",
                color="#202124",
                edgecolors="white",
                linewidths=1.0,
                label="Agent (start)",
                zorder=7,
            )
            ax.scatter(
                trajectory[-1, 0],
                trajectory[-1, 1],
                s=72,
                marker="D",
                color="#e6a117",
                edgecolors="#202124",
                linewidths=0.8,
                label="Planned end",
                zorder=7,
            )
            objective = (
                float(np.asarray(incumbent.result.objective))
                + scene.objective_offset
            )
            objective_label = (
                "Tracking objective"
                if scene.objective_offset != 0.0
                else "Objective"
            )
            iterations = int(np.asarray(incumbent.result.iterations))
            status = MapsStatus(int(np.asarray(incumbent.result.status))).name
            robustness_value = summary.get("stl_robustness")
            robustness = (
                float(robustness_value)
                if robustness_value is not None
                else np.nan
            )
            quality_line = (
                f"{objective_label}: {objective:.6g} | STL robustness: {robustness:.4f}\n"
                f"Certified clearance: {incumbent.clearance:.4f} | "
                f"Iterations: {iterations}"
                if np.isfinite(robustness)
                else f"{objective_label}: {objective:.6g} | "
                f"Clearance: {incumbent.clearance:.4f} | Iterations: {iterations}"
            )
            ax.set_title(
                f"{method} | {status} | schedule {incumbent.node_index}\n"
                f"Solve: {_format_plot_ms(summary.get('total_ms'))} | "
                f"Precompiled pipeline: {_format_plot_ms(summary.get('precompiled_pipeline_ms', summary.get('total_ms')))} | "
                f"First valid (precompiled): {_format_plot_ms(summary.get('precompiled_first_valid_ms', summary.get('time_first_valid_ms')))}\n"
                f"{quality_line}",
                fontsize=10,
                pad=10,
            )

        ax.set_xlim(*x_limits)
        ax.set_ylim(*y_limits)
        ax.set_aspect("equal", adjustable="box")
        ax.set_anchor("N")
        ax.set_xlabel("x position")
        ax.set_ylabel("y position")
        ax.grid(True, color="#d8dde3", linewidth=0.7, alpha=0.85)
        ax.set_axisbelow(True)

    handles: list[object] = []
    labels: list[str] = []
    seen: set[str] = set()
    for ax in axes:
        panel_handles, panel_labels = ax.get_legend_handles_labels()
        for handle, label in zip(panel_handles, panel_labels):
            if label and label not in seen:
                handles.append(handle)
                labels.append(label)
                seen.add(label)
    logic_suffix = f" | {scene.logic_label}" if scene.logic_label else ""
    fig.suptitle(
        f"MAPS-RSS trajectory result | scene={scene.name}{logic_suffix} | "
        f"T={scene.base.A.shape[0]} | B={len(scene.nodes)} | "
        f"backend={jax.default_backend()}",
        fontsize=13,
        fontweight="bold",
    )
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(4, len(labels)),
            frameon=False,
            fontsize=9,
            bbox_to_anchor=(0.5, 0.05),
        )
    objective_note = (
        "Tracking objective includes the configured reference offset."
        if scene.objective_offset != 0.0
        else "Objective uses original QP units with the constant offset omitted."
    )
    fig.text(
        0.5,
        0.012,
        "Solve excludes JIT; precompiled pipeline also includes logic production "
        "and compilation. Cold-start estimates additionally include measured JIT. "
        f"{objective_note}",
        ha="center",
        fontsize=8,
        color="#4d5358",
    )
    fig.tight_layout(rect=(0.01, 0.21, 0.99, 0.91))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return output_path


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
    parser.add_argument(
        "--plot-dir",
        type=Path,
        help="save one validated trajectory comparison plot per scene",
    )
    parser.add_argument(
        "--plot-methods",
        nargs="+",
        choices=("exact", "global", "family", "family+polish"),
        default=("exact", "family+polish"),
        help="methods to include in each trajectory plot",
    )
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
    plot_paths: list[Path] = []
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
        if args.plot_dir is not None:
            plot_paths.append(
                plot_scene_results(
                    scene,
                    scene_summaries,
                    scene_results,
                    args.plot_dir / f"{scene_name}_trajectories.png",
                    methods=args.plot_methods,
                )
            )
    print_table(summaries)
    if args.output_csv is not None:
        save_csv(args.output_csv, summaries)
    if args.output_npz is not None:
        save_npz(args.output_npz, artifacts)
    for plot_path in plot_paths:
        print(f"saved plot={plot_path}")


if __name__ == "__main__":
    main()
