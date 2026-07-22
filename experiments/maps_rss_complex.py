from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable, Sequence

import jax
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

jax.config.update("jax_enable_x64", True)

from experiments import maps_rss_mvp as mvp
from primal_dual_ilqr.maps_rss import MapsConfig, MapsResult, MapsStatus
from primal_dual_ilqr.osqp_reference import solve_osqp_node
from primal_dual_ilqr.stl_event_graph import (
    AtomicStrongUntil,
    EventGraphTask,
    MovingBoxObstacle,
    Precedence,
    RouteSeed,
    TemporalEvent,
    box_predicate,
    compile_schedules,
    count_event_assignments,
    produce_schedules,
    validate_trajectory,
)


SceneBuilder = Callable[
    [int, int],
    tuple[EventGraphTask, tuple[float, ...], tuple[float, ...], tuple[RouteSeed, ...], str],
]


def _window(T: int, lower: float, upper: float, dwell: int) -> tuple[int, int]:
    start = max(0, int(round(lower * T)))
    end = min(T - dwell + 1, int(round(upper * T)))
    if end < start:
        raise ValueError("horizon is too short for the requested temporal window")
    return start, end


def _moving_centers(
    T: int,
    start: tuple[float, float],
    end: tuple[float, float],
) -> tuple[tuple[float, float], ...]:
    alpha = np.linspace(0.0, 1.0, T + 1)
    start_value = np.asarray(start, dtype=np.float64)
    end_value = np.asarray(end, dtype=np.float64)
    centers = (1.0 - alpha[:, None]) * start_value + alpha[:, None] * end_value
    return tuple(tuple(float(value) for value in center) for center in centers)


def build_warehouse_dag(
    T: int,
    seed: int,
) -> tuple[EventGraphTask, tuple[float, ...], tuple[float, ...], tuple[RouteSeed, ...], str]:
    rng = np.random.default_rng(seed)
    offset = float(rng.uniform(-0.05, 0.05))
    workspace = box_predicate("workspace", (0.0, 0.0), (3.5, 2.0))
    pickup = (
        box_predicate("pickup-low", (-2.2, -1.22 + offset), (0.28, 0.22)),
        box_predicate("pickup-high", (-2.2, 1.22 + offset), (0.28, 0.22)),
    )
    inspect = (
        box_predicate("inspect-low", (-0.8, -1.28), (0.26, 0.22)),
        box_predicate("inspect-high", (-0.8, 1.28), (0.26, 0.22)),
    )
    calibrate = (
        box_predicate("calibrate-low", (0.65, -1.30), (0.26, 0.22)),
        box_predicate("calibrate-high", (0.65, 1.30), (0.26, 0.22)),
    )
    dropoff = (
        box_predicate("dropoff-low", (2.25, -0.78), (0.30, 0.24)),
        box_predicate("dropoff-high", (2.25, 0.78), (0.30, 0.24)),
    )
    events = (
        TemporalEvent(
            "pickup", _window(T, 0.12, 0.29, 2), 2, pickup, int(0.20 * T)
        ),
        TemporalEvent(
            "inspect", _window(T, 0.31, 0.52, 2), 2, inspect, int(0.40 * T)
        ),
        TemporalEvent(
            "calibrate", _window(T, 0.28, 0.64, 1), 1, calibrate, int(0.58 * T)
        ),
        TemporalEvent(
            "dropoff", _window(T, 0.69, 0.92, 2), 2, dropoff, int(0.82 * T)
        ),
    )
    obstacles = (
        MovingBoxObstacle(
            "rack-west",
            centers=((-1.52, 0.0),) * (T + 1),
            half_extent=(0.22, 0.68),
            margin=0.07,
        ),
        MovingBoxObstacle(
            "rack-center",
            centers=((-0.05, 0.0),) * (T + 1),
            half_extent=(0.25, 0.76),
            margin=0.07,
        ),
        MovingBoxObstacle(
            "rack-east",
            centers=((1.30, 0.0),) * (T + 1),
            half_extent=(0.24, 0.70),
            margin=0.07,
        ),
    )
    task = EventGraphTask(
        name="warehouse_dag",
        horizon=T,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=events,
        precedence=(
            Precedence("pickup", "inspect"),
            Precedence("inspect", "dropoff", min_gap=1),
            Precedence("calibrate", "dropoff"),
        ),
        always=(workspace,),
        obstacles=obstacles,
        control_limit=(4.0, 4.0),
        velocity_limit=(3.2, 3.2),
        certification_margin=2e-3,
    )
    routes = tuple(
        RouteSeed(name, bias)
        for name, bias in (
            ("direct", 0.0),
            ("upper", 0.35),
            ("lower", -0.35),
            ("wide-upper", 0.75),
            ("wide-lower", -0.75),
        )
    )
    return (
        task,
        (-3.05, -1.45, 0.0, 0.0),
        (3.05, 0.0, 0.0, 0.0),
        routes,
        "4 events | target OR | dwell | merge precedence DAG | 3 obstacles",
    )


def build_moving_until(
    T: int,
    seed: int,
) -> tuple[EventGraphTask, tuple[float, ...], tuple[float, ...], tuple[RouteSeed, ...], str]:
    rng = np.random.default_rng(seed)
    crossing_shift = float(rng.uniform(-0.08, 0.08))
    workspace = box_predicate("workspace", (0.0, 0.0), (3.8, 1.75))
    approach = box_predicate("approach-guard", (-2.10, 0.0), (1.55, 1.5))
    gates = (
        box_predicate("gate-low", (-0.52, -0.78), (0.20, 0.20)),
        box_predicate("gate-high", (-0.52, 0.78), (0.20, 0.20)),
    )
    deliveries = (
        box_predicate("delivery-low", (2.75, -0.76), (0.28, 0.23)),
        box_predicate("delivery-high", (2.75, 0.76), (0.28, 0.23)),
    )
    gate_window = _window(T, 0.20, 0.42, 1)
    events = (
        TemporalEvent("gate", gate_window, 1, gates),
        TemporalEvent("delivery", _window(T, 0.62, 0.90, 3), 3, deliveries),
    )
    obstacles = (
        MovingBoxObstacle(
            "crossing-a",
            centers=_moving_centers(
                T, (0.35, -2.05 + crossing_shift), (0.35, 2.05 + crossing_shift)
            ),
            half_extent=(0.24, 0.32),
            margin=0.08,
        ),
        MovingBoxObstacle(
            "crossing-b",
            centers=_moving_centers(
                T, (1.45, 2.00 - crossing_shift), (1.45, -2.00 - crossing_shift)
            ),
            half_extent=(0.24, 0.30),
            margin=0.08,
        ),
    )
    task = EventGraphTask(
        name="moving_until",
        horizon=T,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=events,
        precedence=(Precedence("gate", "delivery", min_gap=2),),
        always=(workspace,),
        strong_until=(AtomicStrongUntil(approach, "gate", start=0),),
        obstacles=obstacles,
        control_limit=(4.2, 4.2),
        velocity_limit=(3.4, 3.4),
        certification_margin=2e-3,
    )
    routes = tuple(
        RouteSeed(name, bias)
        for name, bias in (
            ("direct", 0.0),
            ("upper", 0.35),
            ("lower", -0.35),
            ("wide-upper", 0.80),
            ("wide-lower", -0.80),
        )
    )
    return (
        task,
        (-3.25, 0.0, 0.0, 0.0),
        (3.25, 0.0, 0.0, 0.0),
        routes,
        "atomic strong-until | target OR | dwell | 2 moving obstacles",
    )


def build_multi_task_merge(
    T: int,
    seed: int,
) -> tuple[EventGraphTask, tuple[float, ...], tuple[float, ...], tuple[RouteSeed, ...], str]:
    rng = np.random.default_rng(seed)
    offset = float(rng.uniform(-0.06, 0.06))
    workspace = box_predicate("workspace", (0.0, 0.0), (3.6, 2.05))
    survey = (
        box_predicate("survey-low", (-2.05, -1.22), (0.25, 0.22)),
        box_predicate("survey-high", (-2.05, 1.22), (0.25, 0.22)),
    )
    scan = (
        box_predicate("scan-low", (-0.45, -1.30 + offset), (0.25, 0.22)),
        box_predicate("scan-high", (-0.45, 1.30 + offset), (0.25, 0.22)),
    )
    charge = (
        box_predicate("charge-low", (1.10, -1.25), (0.26, 0.23)),
        box_predicate("charge-high", (1.10, 1.25), (0.26, 0.23)),
    )
    finish = (
        box_predicate("finish-low", (2.65, -0.62), (0.28, 0.24)),
        box_predicate("finish-high", (2.65, 0.62), (0.28, 0.24)),
    )
    events = (
        TemporalEvent("survey", _window(T, 0.10, 0.34, 1), 1, survey),
        TemporalEvent("scan", _window(T, 0.26, 0.56, 2), 2, scan),
        TemporalEvent("charge", _window(T, 0.44, 0.72, 2), 2, charge),
        TemporalEvent("finish", _window(T, 0.74, 0.95, 1), 1, finish),
    )
    obstacles = (
        MovingBoxObstacle(
            "divider-west",
            centers=((-1.25, 0.0),) * (T + 1),
            half_extent=(0.22, 0.72),
            margin=0.07,
        ),
        MovingBoxObstacle(
            "divider-center",
            centers=((0.30, 0.0),) * (T + 1),
            half_extent=(0.24, 0.74),
            margin=0.07,
        ),
        MovingBoxObstacle(
            "divider-east",
            centers=((1.78, 0.0),) * (T + 1),
            half_extent=(0.22, 0.62),
            margin=0.07,
        ),
    )
    task = EventGraphTask(
        name="multi_task_merge",
        horizon=T,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=events,
        precedence=(
            Precedence("survey", "finish"),
            Precedence("scan", "finish"),
            Precedence("charge", "finish"),
        ),
        always=(workspace,),
        obstacles=obstacles,
        control_limit=(4.0, 4.0),
        velocity_limit=(3.2, 3.2),
        certification_margin=2e-3,
    )
    routes = tuple(
        RouteSeed(name, bias)
        for name, bias in (
            ("direct", 0.0),
            ("upper", 0.42),
            ("lower", -0.42),
            ("wide-upper", 0.82),
            ("wide-lower", -0.82),
        )
    )
    return (
        task,
        (-3.10, -1.50, 0.0, 0.0),
        (3.15, 0.0, 0.0, 0.0),
        routes,
        "4 events | 3 independent obligations -> finish | dwell | 3 obstacles",
    )


def build_weaving_patrol(
    T: int,
    seed: int,
) -> tuple[EventGraphTask, tuple[float, ...], tuple[float, ...], tuple[RouteSeed, ...], str]:
    rng = np.random.default_rng(seed)
    offset = float(rng.uniform(-0.04, 0.04))
    workspace = box_predicate("workspace", (0.0, 0.0), (3.7, 1.75))
    approach = box_predicate("entry-guard", (-2.72, 0.0), (0.88, 1.58))
    events = (
        TemporalEvent(
            "entry",
            _window(T, 0.13, 0.24, 1),
            1,
            (box_predicate("entry-high", (-2.35, 1.10), (0.24, 0.20)),),
            int(0.19 * T),
        ),
        TemporalEvent(
            "sample",
            _window(T, 0.29, 0.41, 2),
            2,
            (box_predicate("sample-low", (-1.05, -1.10), (0.24, 0.20)),),
            int(0.35 * T),
        ),
        TemporalEvent(
            "inspect",
            _window(T, 0.45, 0.57, 1),
            1,
            (box_predicate("inspect-high", (0.25, 1.10 + offset), (0.24, 0.20)),),
            int(0.51 * T),
        ),
        TemporalEvent(
            "handoff",
            _window(T, 0.61, 0.74, 2),
            2,
            (box_predicate("handoff-low", (1.48, -1.08), (0.24, 0.20)),),
            int(0.67 * T),
        ),
        TemporalEvent(
            "dock",
            _window(T, 0.78, 0.91, 2),
            2,
            (
                box_predicate("dock-low", (2.62, -0.70), (0.26, 0.22)),
                box_predicate("dock-high", (2.62, 0.70), (0.26, 0.22)),
            ),
            int(0.84 * T),
        ),
    )
    obstacles = (
        MovingBoxObstacle(
            "slalom-west",
            centers=((-1.68, 0.08),) * (T + 1),
            half_extent=(0.20, 0.42),
            margin=0.07,
        ),
        MovingBoxObstacle(
            "slalom-center",
            centers=((-0.38, -0.05),) * (T + 1),
            half_extent=(0.20, 0.44),
            margin=0.07,
        ),
        MovingBoxObstacle(
            "slalom-east",
            centers=((0.88, 0.06),) * (T + 1),
            half_extent=(0.20, 0.42),
            margin=0.07,
        ),
    )
    task = EventGraphTask(
        name="weaving_patrol",
        horizon=T,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=events,
        precedence=(
            Precedence("entry", "sample", min_gap=1),
            Precedence("sample", "inspect", min_gap=1),
            Precedence("inspect", "handoff", min_gap=1),
            Precedence("handoff", "dock", min_gap=1),
        ),
        always=(workspace,),
        strong_until=(AtomicStrongUntil(approach, "entry", start=0),),
        obstacles=obstacles,
        control_limit=(5.0, 5.0),
        velocity_limit=(3.8, 3.8),
        certification_margin=2e-3,
    )
    routes = tuple(
        RouteSeed(name, bias)
        for name, bias in (
            ("direct", 0.0),
            ("soft-upper", 0.22),
            ("soft-lower", -0.22),
            ("wide-upper", 0.48),
            ("wide-lower", -0.48),
        )
    )
    return (
        task,
        (-3.28, 0.0, 0.0, 0.0),
        (3.25, 0.0, 0.0, 0.0),
        routes,
        "5 ordered events | forced weave | strong-until | target OR | dwell | 3 obstacles",
    )


def _build_alternating_service_gate(
    T: int,
    seed: int,
    *,
    lateral_control_limit: float,
) -> tuple[EventGraphTask, tuple[float, ...], tuple[float, ...], tuple[RouteSeed, ...], str]:
    """Build one member of the shared alternating-service benchmark family."""
    del seed
    workspace = box_predicate("workspace", (0.0, 0.0), (3.4, 1.45))
    events = (
        TemporalEvent(
            "upper_service",
            _window(T, 0.20, 0.30, 2),
            2,
            (
                box_predicate(
                    "upper-service-bay",
                    (-2.05, 0.82),
                    (0.15, 0.035),
                ),
            ),
            int(round(0.20 * T)),
        ),
        TemporalEvent(
            "lower_transfer",
            _window(T, 0.50, 0.60, 2),
            2,
            (
                box_predicate(
                    "lower-transfer-bay",
                    (-0.45, -0.82),
                    (0.15, 0.035),
                ),
            ),
            int(round(0.50 * T)),
        ),
        TemporalEvent(
            "exit_bay",
            _window(T, 0.75, 0.90, 2),
            2,
            (
                box_predicate(
                    "exit-bay-near",
                    (1.15, -0.82),
                    (0.15, 0.08),
                ),
                box_predicate(
                    "exit-bay-far",
                    (1.45, -0.82),
                    (0.15, 0.08),
                ),
            ),
            int(round(0.85 * T)),
        ),
    )
    task = EventGraphTask(
        name="alternating_service_gate",
        horizon=T,
        state_dim=4,
        control_dim=2,
        dt=0.2,
        events=events,
        precedence=(
            Precedence("upper_service", "lower_transfer", min_gap=1),
            Precedence("lower_transfer", "exit_bay", min_gap=1),
        ),
        always=(workspace,),
        obstacles=(
            MovingBoxObstacle(
                "service_cart",
                centers=((0.35, -0.82),) * (T + 1),
                half_extent=(0.18, 0.22),
                margin=0.05,
            ),
        ),
        control_limit=(4.0, lateral_control_limit),
        velocity_limit=(3.2, 3.2),
        certification_margin=2e-3,
    )
    routes = tuple(
        RouteSeed(name, bias)
        for name, bias in (
            ("upper", 0.32),
            ("direct", 0.0),
            ("lower", -0.32),
            ("wide-upper", 0.72),
            ("wide-lower", -0.72),
        )
    )
    return (
        task,
        (-3.0, 0.0, 0.0, 0.0),
        (2.5, -0.82, 0.0, 0.0),
        routes,
        "3 ordered events | alternating narrow service gates | target OR | obstacle",
    )


def build_alternating_service_gate_high(
    T: int,
    seed: int,
) -> tuple[EventGraphTask, tuple[float, ...], tuple[float, ...], tuple[RouteSeed, ...], str]:
    return _build_alternating_service_gate(
        T,
        seed,
        lateral_control_limit=5.0,
    )


def build_alternating_service_gate_mid(
    T: int,
    seed: int,
) -> tuple[EventGraphTask, tuple[float, ...], tuple[float, ...], tuple[RouteSeed, ...], str]:
    return _build_alternating_service_gate(
        T,
        seed,
        lateral_control_limit=3.4,
    )


def build_alternating_service_gate_low(
    T: int,
    seed: int,
) -> tuple[EventGraphTask, tuple[float, ...], tuple[float, ...], tuple[RouteSeed, ...], str]:
    return _build_alternating_service_gate(
        T,
        seed,
        lateral_control_limit=2.2,
    )


SCENE_BUILDERS: dict[str, SceneBuilder] = {
    "warehouse_dag": build_warehouse_dag,
    "moving_until": build_moving_until,
    "multi_task_merge": build_multi_task_merge,
    "weaving_patrol": build_weaving_patrol,
    "alternating_service_gate_high": build_alternating_service_gate_high,
    "alternating_service_gate_mid": build_alternating_service_gate_mid,
    "alternating_service_gate_low": build_alternating_service_gate_low,
}

ASSIGNMENT_COUNT_LIMIT = 1_000_000
BENCHMARK_SCHEMA_VERSION = "maps-rss-complex-v3"
OSQP_REFERENCE_CONFIG = {
    "eps_abs": 1e-7,
    "eps_rel": 1e-7,
    "max_iterations": 100_000,
    "polishing": True,
}


def _hash_array(digest, name: str, value, dtype) -> None:
    array = np.ascontiguousarray(np.asarray(jax.device_get(value), dtype=dtype))
    digest.update(name.encode("ascii"))
    digest.update(json.dumps(array.shape).encode("ascii"))
    digest.update(array.tobytes())


def _candidate_pool_hash(base: mvp.BaseQP, compiled: Sequence) -> str:
    digest = hashlib.sha256()
    for field in ("Q", "q", "R", "r", "M", "A", "B", "c"):
        _hash_array(digest, f"base:{field}", getattr(base, field), "<f8")
    for index, item in enumerate(compiled):
        schedule = item.schedule
        digest.update(
            json.dumps(
                {
                    "index": index,
                    "schedule_id": schedule.schedule_id,
                    "route_id": schedule.route_id,
                    "assignments": [
                        [assignment.event_name, assignment.witness, assignment.alternative]
                        for assignment in schedule.assignments
                    ],
                    "obstacle_faces": schedule.obstacle_faces,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("ascii")
        )
        for field, dtype in (
            ("C", "<f8"),
            ("D", "<f8"),
            ("lb", "<f8"),
            ("ub", "<f8"),
            ("active", np.uint8),
        ):
            _hash_array(
                digest,
                f"node:{index}:{field}",
                getattr(item.rows, field),
                dtype,
            )
    return digest.hexdigest()


def _source_revision() -> str:
    try:
        return subprocess.check_output(
            ("git", "rev-parse", "HEAD"),
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _source_tree_dirty() -> bool:
    try:
        output = subprocess.check_output(
            (
                "git",
                "status",
                "--porcelain",
                "--untracked-files=normal",
            ),
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    return bool(output.strip())


def _package_version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unavailable"


def _jax_device_label() -> str:
    device = jax.devices()[0]
    return str(getattr(device, "device_kind", device))


def _display_schedule(
    task: EventGraphTask,
    schedule,
    routes: Sequence[RouteSeed],
) -> mvp.ScheduleSpec:
    events = {event.name: event for event in task.events}
    display: list[mvp.EventSpec] = []
    for assignment in sorted(schedule.assignments, key=lambda item: item.witness):
        event = events[assignment.event_name]
        predicate = event.alternatives[assignment.alternative]
        if predicate.representative is None:
            continue
        lower = np.asarray(predicate.lower, dtype=np.float64)
        upper = np.asarray(predicate.upper, dtype=np.float64)
        tolerance = float(np.min(0.5 * (upper - lower)))
        display.append(
            mvp.EventSpec(
                start=assignment.witness,
                dwell=event.dwell,
                center=predicate.representative,
                tolerance=tolerance,
                name=predicate.name,
            )
        )
    side = float(np.sign(routes[schedule.route_id].lateral_bias) or 1.0)
    return mvp.ScheduleSpec(schedule.schedule_id, side, tuple(display))


def make_complex_scene(
    name: str,
    T: int,
    batch_size: int,
    seed: int,
) -> mvp.Scene:
    task, initial, goal, routes, label = SCENE_BUILDERS[name](T, seed)
    model_started = time.perf_counter()
    base = mvp.make_double_integrator_base(
        T,
        task.dt,
        initial_state=initial,
        goal_state=goal,
    )
    jax.block_until_ready(base)
    model_setup_ms = 1e3 * (time.perf_counter() - model_started)
    started = time.perf_counter()
    event_space = count_event_assignments(task, limit=ASSIGNMENT_COUNT_LIMIT)
    production = produce_schedules(
        task,
        routes,
        initial_state=initial,
        terminal_position=goal[:2],
        limit=batch_size,
    )
    compiled = compile_schedules(base, task, production.schedules)
    logic_compile_ms = 1e3 * (time.perf_counter() - started)
    schedules = tuple(
        _display_schedule(task, schedule, routes) for schedule in production.schedules
    )
    goal_value = np.asarray(goal, dtype=np.float64)
    objective_offset = 0.5 * float(
        np.einsum("i,tij,j->", goal_value, np.asarray(base.Q), goal_value)
    )
    return mvp.Scene(
        name=name,
        base=base,
        nodes=tuple(item.rows for item in compiled),
        schedules=schedules,
        logic_task=task,
        logic_schedules=production.schedules,
        compiled_schedules=compiled,
        logic_label=label,
        schedule_space_count=event_space,
        event_assignments_exhaustive=production.event_assignments_exhaustive,
        obstacle_faces_exhaustive=production.obstacle_faces_exhaustive,
        producer_exhaustive=production.exhaustive,
        model_setup_ms=model_setup_ms,
        logic_compile_ms=logic_compile_ms,
        objective_offset=objective_offset,
        candidate_pool_hash=_candidate_pool_hash(base, compiled),
    )


def _validated_indices(scene: mvp.Scene, result: MapsResult) -> tuple[int, ...]:
    statuses = np.asarray(result.status, dtype=np.int32)
    return tuple(
        index
        for index in range(len(scene.nodes))
        if statuses[index] == MapsStatus.VALIDATED_FEASIBLE
        and mvp.validate_scene_result(
            scene,
            index,
            mvp._result_lane(result, index),
            tolerance=mvp.VALIDATION_TOLERANCE,
        )[0]
    )


def run_osqp_reference(
    scene: mvp.Scene,
    *,
    stop_after_valid: int = 2,
) -> tuple[dict[str, object], MapsResult]:
    if stop_after_valid <= 0:
        raise ValueError("stop_after_valid must be positive")
    results: list[MapsResult] = []
    valid_indices: list[int] = []
    clearances: list[float] = []
    setup_ms = 0.0
    solve_ms = 0.0
    validation_ms = 0.0
    first_valid_ms = np.inf
    osqp_status_values: list[int] = []
    osqp_status_text: list[str] = []
    for node in scene.nodes:
        result, timing = solve_osqp_node(
            scene.base,
            node,
            eps_abs=float(OSQP_REFERENCE_CONFIG["eps_abs"]),
            eps_rel=float(OSQP_REFERENCE_CONFIG["eps_rel"]),
            max_iterations=int(OSQP_REFERENCE_CONFIG["max_iterations"]),
            polishing=bool(OSQP_REFERENCE_CONFIG["polishing"]),
        )
        setup_ms += timing.setup_ms
        solve_ms += timing.solve_ms
        osqp_status_values.append(timing.status_val)
        osqp_status_text.append(timing.status_text)
        results.append(result)

    qp_converged_count = sum(
        MapsStatus(int(np.asarray(result.status))) == MapsStatus.QP_CONVERGED
        for result in results
    )
    qp_infeasible_count = sum(
        MapsStatus(int(np.asarray(result.status))) == MapsStatus.QP_INFEASIBLE
        for result in results
    )
    pool_classified_count = qp_converged_count + qp_infeasible_count
    ranking_started = time.perf_counter()
    candidate_indices = sorted(
        (
            index
            for index, result in enumerate(results)
            if MapsStatus(int(np.asarray(result.status)))
            == MapsStatus.QP_CONVERGED
            and np.isfinite(float(np.asarray(result.objective)))
        ),
        key=lambda index: float(np.asarray(results[index].objective)),
    )
    ranking_ms = 1e3 * (time.perf_counter() - ranking_started)
    validation_attempt_count = 0
    for index in candidate_indices:
        validation_attempt_count += 1
        result = results[index]
        started = time.perf_counter()
        valid, clearance = mvp.validate_scene_result(
            scene,
            index,
            result,
            tolerance=mvp.VALIDATION_TOLERANCE,
        )
        elapsed = 1e3 * (time.perf_counter() - started)
        validation_ms += elapsed
        if valid:
            valid_indices.append(index)
            clearances.append(clearance)
            result = result._replace(
                status=np.asarray(MapsStatus.VALIDATED_FEASIBLE, dtype=np.int32)
            )
            if not np.isfinite(first_valid_ms):
                first_valid_ms = (
                    setup_ms + solve_ms + ranking_ms + validation_ms
                )
            results[index] = result
            if len(valid_indices) >= stop_after_valid:
                break
    packing_started = time.perf_counter()
    batched = MapsResult(
        *(
            np.stack([getattr(result, field) for result in results])
            for field in MapsResult._fields
        )
    )
    packing_ms = 1e3 * (time.perf_counter() - packing_started)
    validation = mvp.ValidationStats(
        valid_indices=tuple(valid_indices),
        clearances=tuple(clearances),
        elapsed_ms=validation_ms,
        time_first_valid_ms=float(first_valid_ms),
    )
    summary = mvp.summarize_results(
        scene,
        "osqp-pool-reference",
        batched,
        {
            "jit_compile_ms": 0.0,
            "envelope_build_ms": 0.0,
            "factor_ms": setup_ms,
            "iteration_ms": solve_ms,
        },
        [1] * len(scene.nodes),
        validation,
    )
    summary["device"] = "cpu"
    summary["total_ms"] = float(summary["total_ms"]) + ranking_ms + packing_ms
    summary["pipeline_overhead_ms"] = ranking_ms + packing_ms
    summary["ranking_ms"] = ranking_ms
    summary["packing_ms"] = packing_ms
    summary["polished_count"] = qp_converged_count
    summary["solved_count"] = qp_converged_count
    summary["solve_attempt_count"] = len(scene.nodes)
    summary["qp_converged_count"] = qp_converged_count
    summary["qp_infeasible_count"] = qp_infeasible_count
    summary["pool_classified_count"] = pool_classified_count
    summary["pool_reference_complete"] = (
        pool_classified_count == len(scene.nodes)
    )
    summary["osqp_status_counts"] = json.dumps(
        {
            status: osqp_status_text.count(status)
            for status in sorted(set(osqp_status_text))
        },
        sort_keys=True,
    )
    summary["osqp_status_value_counts"] = json.dumps(
        {
            str(value): osqp_status_values.count(value)
            for value in sorted(set(osqp_status_values))
        },
        sort_keys=True,
    )
    summary["validation_attempt_count"] = validation_attempt_count
    summary["validator_rejections"] = validation_attempt_count - len(valid_indices)
    return summary, batched


def _enrich_summary(
    scene: mvp.Scene,
    summary: dict[str, object],
    result: MapsResult,
    *,
    pool_reference_objective: float | None,
) -> dict[str, object]:
    valid_indices = _validated_indices(scene, result)
    statuses = np.asarray(result.status, dtype=np.int32)
    claimed_validated_count = int(
        np.sum(statuses == MapsStatus.VALIDATED_FEASIBLE)
    )
    validation_attempt_count = int(
        summary.get("validation_attempt_count", len(scene.nodes))
    )
    validator_rejections = int(
        summary.get(
            "validator_rejections",
            max(0, validation_attempt_count - claimed_validated_count),
        )
    )
    if claimed_validated_count != len(valid_indices):
        raise RuntimeError(
            "a VALIDATED_FEASIBLE candidate failed independent validation"
        )
    incumbent: mvp.SceneIncumbent | None = None
    if valid_indices:
        incumbent_index = min(
            valid_indices,
            key=lambda index: float(
                np.asarray(mvp._result_lane(result, index).objective)
            ),
        )
        incumbent_result = mvp._result_lane(result, incumbent_index)
        _, incumbent_clearance = mvp.validate_scene_result(
            scene,
            incumbent_index,
            incumbent_result,
            tolerance=mvp.VALIDATION_TOLERANCE,
        )
        incumbent = mvp.SceneIncumbent(
            incumbent_index, incumbent_result, incumbent_clearance
        )
    robustness = np.nan
    clearance = incumbent.clearance if incumbent is not None else np.nan
    objective = (
        float(incumbent.result.objective) if incumbent is not None else np.inf
    )
    tracking_objective = (
        objective + scene.objective_offset if np.isfinite(objective) else objective
    )
    if incumbent is not None and scene.logic_task is not None:
        validation = validate_trajectory(
            scene.logic_task,
            np.asarray(incumbent.result.x),
            np.asarray(incumbent.result.u),
            scene.base,
            tolerance=mvp.VALIDATION_TOLERANCE,
        )
        robustness = validation.minimum_stl_robustness
        clearance = validation.certified_obstacle_clearance_lower_bound
    objective_delta = np.nan
    signed_objective_gap = np.nan
    absolute_objective_gap = np.nan
    reference_tracking_objective = np.nan
    if (
        pool_reference_objective is not None
        and np.isfinite(objective)
        and np.isfinite(pool_reference_objective)
    ):
        reference_tracking_objective = (
            pool_reference_objective + scene.objective_offset
        )
        objective_delta = objective - pool_reference_objective
        objective_scale = max(1.0, abs(reference_tracking_objective))
        signed_objective_gap = objective_delta / objective_scale
        absolute_objective_gap = abs(objective_delta) / objective_scale
    solve_first_valid_ms = (
        float(summary["time_first_valid_ms"]) if valid_indices else np.inf
    )
    if valid_indices and not np.isfinite(solve_first_valid_ms):
        raise RuntimeError("validated candidates require a finite first-valid time")
    precompiled_pipeline_ms = scene.logic_compile_ms + float(summary["total_ms"])
    precompiled_first_valid_ms = (
        scene.logic_compile_ms + solve_first_valid_ms
        if np.isfinite(solve_first_valid_ms)
        else np.inf
    )
    polished_count = int(summary.get("polished_count", len(scene.nodes)))
    solved_count = int(summary.get("solved_count", polished_count))
    solve_attempt_count = int(summary.get("solve_attempt_count", solved_count))
    qp_converged_count = int(summary.get("qp_converged_count", solved_count))
    qp_infeasible_count = int(summary.get("qp_infeasible_count", 0))
    pool_classified_count = int(
        summary.get(
            "pool_classified_count",
            qp_converged_count + qp_infeasible_count,
        )
    )
    validated_polished_count = len(valid_indices)
    return {
        **summary,
        "objective": objective,
        "objective_offset": scene.objective_offset,
        "tracking_objective": tracking_objective,
        "pool_reference_tracking_objective": reference_tracking_objective,
        "pool_objective_delta": objective_delta,
        "signed_relative_pool_incumbent_gap": signed_objective_gap,
        "absolute_relative_pool_incumbent_gap": absolute_objective_gap,
        "min_clearance": clearance,
        "logic_compile_ms": scene.logic_compile_ms,
        "model_setup_ms": scene.model_setup_ms,
        "precompiled_pipeline_ms": precompiled_pipeline_ms,
        "precompiled_first_valid_ms": precompiled_first_valid_ms,
        "cold_start_estimate_ms": (
            scene.model_setup_ms
            + precompiled_pipeline_ms
            + float(summary["jit_compile_ms"])
        ),
        "cold_first_valid_estimate_ms": (
            scene.model_setup_ms
            + precompiled_first_valid_ms
            + float(summary["jit_compile_ms"])
        ),
        "observed_method_wall_ms": float(
            summary.get(
                "observed_method_wall_ms",
                float(summary["total_ms"]) + float(summary["jit_compile_ms"]),
            )
        ),
        "observed_pipeline_wall_ms": scene.model_setup_ms
        + scene.logic_compile_ms
        + float(
            summary.get(
                "observed_method_wall_ms",
                float(summary["total_ms"]) + float(summary["jit_compile_ms"]),
            )
        ),
        "event_count": len(scene.logic_task.events) if scene.logic_task else 0,
        "precedence_count": len(scene.logic_task.precedence) if scene.logic_task else 0,
        "until_count": len(scene.logic_task.strong_until) if scene.logic_task else 0,
        "obstacle_count": len(scene.logic_task.obstacles) if scene.logic_task else 0,
        "event_assignment_space": scene.schedule_space_count,
        "event_assignment_count_exact": scene.schedule_space_count is not None,
        "event_assignment_count_limit": ASSIGNMENT_COUNT_LIMIT,
        "event_assignments_exhaustive": scene.event_assignments_exhaustive,
        "obstacle_faces_exhaustive": scene.obstacle_faces_exhaustive,
        "overall_search_exhaustive": scene.producer_exhaustive,
        "generated_schedules": len(scene.nodes),
        "m_cap": scene.nodes[0].C.shape[1],
        "candidate_pool_hash": scene.candidate_pool_hash,
        "benchmark_schema_version": BENCHMARK_SCHEMA_VERSION,
        "source_revision": _source_revision(),
        "source_tree_dirty": _source_tree_dirty(),
        "validated_count": len(valid_indices),
        "certified_over_generated": len(valid_indices) / len(scene.nodes),
        "polished_count": polished_count,
        "solved_count": solved_count,
        "solve_attempt_count": solve_attempt_count,
        "qp_converged_count": qp_converged_count,
        "qp_infeasible_count": qp_infeasible_count,
        "pool_classified_count": pool_classified_count,
        "pool_reference_complete": bool(
            summary.get("pool_reference_complete", False)
        ),
        "validated_polished_count": validated_polished_count,
        "validation_claim_count": claimed_validated_count,
        "validation_audit_failures": claimed_validated_count - len(valid_indices),
        "validation_attempt_count": validation_attempt_count,
        "valid_per_polished": (
            validated_polished_count / polished_count
            if polished_count and validation_attempt_count == polished_count
            else np.nan
        ),
        "certified_per_validation_attempt": (
            validated_polished_count / validation_attempt_count
            if validation_attempt_count
            else np.nan
        ),
        "run_success": float(bool(valid_indices)),
        "valid_rate": float(bool(valid_indices)),
        "validator_rejections": validator_rejections,
        "stl_robustness": robustness,
        "certified_clearance_lb": clearance,
        "relative_pool_incumbent_gap": absolute_objective_gap,
        "pipeline_overhead_ms": float(summary.get("pipeline_overhead_ms", 0.0)),
        "scout_count": int(summary.get("scout_count", 0)),
        "scout_setup_ms": float(summary.get("scout_setup_ms", 0.0)),
        "merge_ms": float(summary.get("merge_ms", 0.0)),
        "scout_total_ms": float(summary.get("scout_total_ms", np.nan)),
        "scout_time_first_valid_ms": float(
            summary.get("scout_time_first_valid_ms", np.nan)
        ),
        "maps_time_first_valid_ms": float(
            summary.get("maps_time_first_valid_ms", np.nan)
        ),
        "scout_validated_count": int(summary.get("scout_validated_count", 0)),
    }


def _run_family_pipeline(
    scene: mvp.Scene,
    cfg: MapsConfig,
    *,
    top_k: int,
    max_families: int,
    min_valid_polish: int,
) -> tuple[dict[str, object], MapsResult]:
    wall_started = time.perf_counter()
    started = time.perf_counter()
    families = mvp.automatic_family_indices(scene, max_families=max_families)
    family_setup_ms = 1e3 * (time.perf_counter() - started)
    screen_cfg = replace(cfg, family_iterations=cfg.screen_iterations)
    screen_summary, screen_result = mvp.run_shared_family(
        scene,
        screen_cfg,
        family_indices=families,
        method="logic-family-screen",
        screened=True,
        setup_ms=family_setup_ms,
        use_logic_groups=True,
    )
    polish_summary, polish_result = mvp.run_family_polish(
        scene,
        cfg,
        screen_result,
        screen_summary,
        top_k=top_k,
        stop_after_valid=min_valid_polish,
    )
    polish_summary.setdefault("polished_count", min(top_k, len(scene.nodes)))
    polished_count = int(polish_summary["polished_count"])
    validated_count = int(
        np.sum(
            np.asarray(polish_result.status, dtype=np.int32)
            == MapsStatus.VALIDATED_FEASIBLE
        )
    )
    polish_summary["validation_attempt_count"] = polished_count
    polish_summary["validator_rejections"] = polished_count - validated_count
    polish_summary["solved_count"] = polished_count
    polish_summary["observed_method_wall_ms"] = 1e3 * (
        time.perf_counter() - wall_started
    )
    return polish_summary, polish_result


def run_complex_scene(
    scene: mvp.Scene,
    cfg: MapsConfig,
    *,
    top_k: int,
    scout_count: int,
    run_exact_baseline: bool,
    run_osqp_baseline: bool = True,
    run_family_pipeline: bool = True,
    max_families: int = 1,
    min_valid_polish: int = 4,
) -> tuple[list[dict[str, object]], dict[str, MapsResult]]:
    raw: list[tuple[dict[str, object], MapsResult]] = []
    pool_reference_objective: float | None = None
    results: dict[str, MapsResult] = {}
    scout_summary: dict[str, object] | None = None
    scout_result: MapsResult | None = None
    scout_indices: list[int] = []
    scout_setup_ms = 0.0
    scout_wall_ms = 0.0
    if run_osqp_baseline:
        wall_started = time.perf_counter()
        osqp_summary, osqp_result = run_osqp_reference(
            scene, stop_after_valid=min_valid_polish
        )
        osqp_summary["observed_method_wall_ms"] = 1e3 * (
            time.perf_counter() - wall_started
        )
        raw.append((osqp_summary, osqp_result))
        results["osqp-pool-reference"] = osqp_result
        if bool(osqp_summary["pool_reference_complete"]):
            pool_reference_objective = float(osqp_summary["objective"])
    if scout_count > 0:
        scout_wall_started = time.perf_counter()
        started = time.perf_counter()
        scout_indices = mvp._diverse_top_k_indices(
            scene,
            np.arange(len(scene.nodes), dtype=np.float64),
            min(scout_count, len(scene.nodes)),
        )
        scout_scene = replace(
            scene,
            nodes=tuple(scene.nodes[index] for index in scout_indices),
            schedules=tuple(scene.schedules[index] for index in scout_indices),
            logic_schedules=tuple(
                scene.logic_schedules[index] for index in scout_indices
            ),
            compiled_schedules=tuple(
                scene.compiled_schedules[index] for index in scout_indices
            ),
        )
        scout_setup_ms = 1e3 * (time.perf_counter() - started)
        scout_summary, scout_result = mvp.run_exact(scout_scene, cfg)
        scout_wall_ms = 1e3 * (time.perf_counter() - scout_wall_started)

    if run_exact_baseline:
        wall_started = time.perf_counter()
        exact_summary, exact_result = mvp.run_exact(scene, cfg)
        exact_summary["observed_method_wall_ms"] = 1e3 * (
            time.perf_counter() - wall_started
        )
        exact_summary["method"] = "serial-active-gram"
        exact_summary["polished_count"] = len(scene.nodes)
        exact_summary["solved_count"] = len(scene.nodes)
        exact_validated_count = int(
            np.sum(
                np.asarray(exact_result.status, dtype=np.int32)
                == MapsStatus.VALIDATED_FEASIBLE
            )
        )
        exact_summary["validation_attempt_count"] = len(scene.nodes)
        exact_summary["validator_rejections"] = (
            len(scene.nodes) - exact_validated_count
        )
        exact_statuses = np.asarray(exact_result.status, dtype=np.int32)
        exact_converged_count = int(
            np.sum(
                (exact_statuses == MapsStatus.QP_CONVERGED)
                | (exact_statuses == MapsStatus.VALIDATED_FEASIBLE)
            )
        )
        exact_summary["solve_attempt_count"] = len(scene.nodes)
        exact_summary["qp_converged_count"] = exact_converged_count
        exact_summary["pool_reference_complete"] = (
            exact_converged_count == len(scene.nodes)
        )
        raw.append((exact_summary, exact_result))
        results["serial-active-gram"] = exact_result
        if (
            pool_reference_objective is None
            and bool(exact_summary["pool_reference_complete"])
        ):
            pool_reference_objective = float(exact_summary["objective"])

    polish_summary: dict[str, object] | None = None
    polish_result: MapsResult | None = None
    if run_family_pipeline:
        polish_summary, polish_result = _run_family_pipeline(
            scene,
            cfg,
            top_k=top_k,
            max_families=max_families,
            min_valid_polish=min_valid_polish,
        )
        raw.append((polish_summary, polish_result))
        results["family+polish"] = polish_result

    if (
        scout_summary is not None
        and scout_result is not None
        and polish_summary is not None
        and polish_result is not None
    ):
        merge_started = time.perf_counter()
        combined_lanes = [
            mvp._result_lane(polish_result, index) for index in range(len(scene.nodes))
        ]
        for local_index, global_index in enumerate(scout_indices):
            candidate = mvp._result_lane(scout_result, local_index)
            candidate_valid = (
                MapsStatus(int(np.asarray(candidate.status)))
                == MapsStatus.VALIDATED_FEASIBLE
            )
            current_valid = (
                MapsStatus(int(np.asarray(combined_lanes[global_index].status)))
                == MapsStatus.VALIDATED_FEASIBLE
            )
            if candidate_valid and (
                not current_valid
                or float(candidate.objective)
                < float(combined_lanes[global_index].objective)
            ):
                combined_lanes[global_index] = candidate
        combined = mvp._stack_results(combined_lanes)
        jax.block_until_ready(combined.status)
        merge_ms = 1e3 * (time.perf_counter() - merge_started)
        hybrid = dict(polish_summary)
        hybrid["method"] = "scout+family+polish"
        for key in (
            "envelope_build_ms",
            "factor_ms",
            "iteration_ms",
            "jit_compile_ms",
        ):
            hybrid[key] = float(polish_summary[key]) + float(scout_summary[key])
        hybrid["validation_ms"] = (
            float(polish_summary["validation_ms"])
            + float(scout_summary["validation_ms"])
        )
        hybrid["pipeline_overhead_ms"] = scout_setup_ms + merge_ms
        hybrid["total_ms"] = (
            float(polish_summary["total_ms"])
            + float(scout_summary["total_ms"])
            + scout_setup_ms
            + merge_ms
        )
        scout_first = float(scout_summary["time_first_valid_ms"])
        maps_first = float(polish_summary["time_first_valid_ms"])
        hybrid["time_first_valid_ms"] = min(
            scout_setup_ms + scout_first,
            scout_setup_ms + float(scout_summary["total_ms"]) + maps_first,
        )
        hybrid["scout_count"] = len(scout_indices)
        hybrid["scout_setup_ms"] = scout_setup_ms
        hybrid["merge_ms"] = merge_ms
        hybrid["scout_total_ms"] = float(scout_summary["total_ms"])
        hybrid["scout_time_first_valid_ms"] = scout_first
        hybrid["maps_time_first_valid_ms"] = maps_first
        scout_statuses = np.asarray(scout_result.status, dtype=np.int32)
        hybrid["scout_validated_count"] = int(
            np.sum(scout_statuses == MapsStatus.VALIDATED_FEASIBLE)
        )
        hybrid["validation_attempt_count"] = int(
            polish_summary["validation_attempt_count"]
        ) + len(scout_indices)
        hybrid["validator_rejections"] = int(
            polish_summary["validator_rejections"]
        ) + (
            len(scout_indices) - int(hybrid["scout_validated_count"])
        )
        hybrid["polished_count"] = min(
            len(scene.nodes),
            int(polish_summary["polished_count"]) + len(scout_indices),
        )
        hybrid["solved_count"] = int(
            polish_summary.get(
                "solved_count", polish_summary["polished_count"]
            )
        ) + len(scout_indices)
        statuses = np.asarray(combined.status, dtype=np.int32)
        hybrid["status_counts"] = json.dumps(
            {
                MapsStatus(value).name: int(np.sum(statuses == value))
                for value in np.unique(statuses)
            },
            sort_keys=True,
        )
        iterations = np.asarray(combined.iterations, dtype=np.float64)
        hybrid["median_iterations"] = float(np.median(iterations))
        hybrid["p95_iterations"] = float(np.percentile(iterations, 95))
        validated = statuses == MapsStatus.VALIDATED_FEASIBLE
        hybrid["valid_rate"] = float(np.any(validated))
        hybrid["objective"] = (
            float(np.min(np.asarray(combined.objective)[validated]))
            if np.any(validated)
            else np.inf
        )
        hybrid["min_clearance"] = np.nan
        hybrid["observed_method_wall_ms"] = (
            scout_wall_ms
            + float(polish_summary["observed_method_wall_ms"])
            + merge_ms
        )
        raw.append((hybrid, combined))
        results["scout+family+polish"] = combined
    return (
        [
            _enrich_summary(
                scene,
                summary,
                result,
                pool_reference_objective=pool_reference_objective,
            )
            for summary, result in raw
        ],
        results,
    )


def _print_run_table(rows: Sequence[dict[str, object]]) -> None:
    columns = (
        "scene",
        "seed",
        "method",
        "T",
        "B",
        "event_assignment_space",
        "family_count",
        "median_family_size",
        "logic_compile_ms",
        "model_setup_ms",
        "total_ms",
        "precompiled_pipeline_ms",
        "precompiled_first_valid_ms",
        "cold_start_estimate_ms",
        "observed_pipeline_wall_ms",
        "timing_isolated",
        "validated_count",
        "tracking_objective",
        "objective",
        "relative_pool_incumbent_gap",
        "stl_robustness",
        "certified_clearance_lb",
    )

    def format_value(value: object) -> str:
        if isinstance(value, float):
            if np.isnan(value):
                return "nan"
            if np.isposinf(value):
                return "inf"
            if np.isneginf(value):
                return "-inf"
            return f"{value:.5g}"
        return str(value)

    widths = {
        column: max(len(column), max(len(format_value(row[column])) for row in rows))
        for column in columns
    }
    print("  ".join(column.ljust(widths[column]) for column in columns))
    for row in rows:
        print(
            "  ".join(
                format_value(row[column]).ljust(widths[column]) for column in columns
            )
        )


def _print_aggregate(rows: Sequence[dict[str, object]]) -> None:
    isolated = all(bool(row.get("timing_isolated", False)) for row in rows)
    heading = (
        "Aggregate across isolated runs"
        if isolated
        else "Exploratory aggregate (timings may share process caches)"
    )
    print(f"\n{heading}")
    print(
        "scene  method  success  median_precompiled_first_valid_ms  "
        "p95_precompiled_first_valid_ms  median_pool_gap"
    )
    keys = sorted({(str(row["scene"]), str(row["method"])) for row in rows})
    for scene, method in keys:
        group = [row for row in rows if row["scene"] == scene and row["method"] == method]
        first = np.asarray(
            [float(row["precompiled_first_valid_ms"]) for row in group]
        )
        finite_first = first[np.isfinite(first)]
        gap = np.asarray(
            [float(row["relative_pool_incumbent_gap"]) for row in group]
        )
        finite_gap = gap[np.isfinite(gap)]
        median_gap = float(np.median(finite_gap)) if finite_gap.size else np.nan
        median_first = (
            float(np.median(finite_first)) if finite_first.size else np.nan
        )
        p95_first = (
            float(np.percentile(finite_first, 95)) if finite_first.size else np.nan
        )
        print(
            f"{scene}  {method}  {np.mean(np.isfinite(first)):.3f}  "
            f"{median_first:.5g}  {p95_first:.5g}  {median_gap:.5g}"
        )


def save_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(
        dict.fromkeys(key for row in rows for key in row)
    )
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run complex bounded event-graph STL benchmarks with MAPS-RSS"
    )
    parser.add_argument(
        "--scene",
        choices=tuple(SCENE_BUILDERS) + ("all",),
        default="all",
    )
    parser.add_argument(
        "--skip-osqp-pool-reference",
        "--skip-osqp-reference",
        dest="skip_osqp_pool_reference",
        action="store_true",
    )
    parser.add_argument("--T", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", nargs="+", type=int, default=(7,))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--screen-iterations", type=int)
    parser.add_argument("--polish-iterations", type=int)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-families", type=int, default=1)
    parser.add_argument("--min-valid-polish", type=int, default=4)
    parser.add_argument("--scout-count", type=int, default=2)
    parser.add_argument(
        "--method",
        choices=(
            "all",
            "osqp-pool-reference",
            "serial-active-gram",
            "family+polish",
            "scout+family+polish",
        ),
        default="all",
        help="select one method for isolated-process timing",
    )
    parser.add_argument(
        "--skip-serial-baseline",
        "--skip-exact",
        dest="skip_serial_baseline",
        action="store_true",
    )
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--plot-dir", type=Path)
    return parser.parse_args()


def _timing_is_isolated(
    requested_method: str,
    row_method: str,
    *,
    scene_count: int,
    seed_count: int,
) -> bool:
    return (
        requested_method != "all"
        and row_method == requested_method
        and scene_count == 1
        and seed_count == 1
    )


def main() -> None:
    args = parse_args()
    T = 24 if args.quick else args.T
    batch_size = 16 if args.quick else args.batch_size
    if T < 20:
        raise ValueError("complex scenes require T >= 20")
    if (
        batch_size <= 0
        or args.top_k <= 0
        or args.max_families <= 0
        or args.min_valid_polish <= 0
        or args.min_valid_polish > args.top_k
        or args.scout_count < 0
    ):
        raise ValueError(
            "batch-size/top-k/max-families/min-valid-polish must be positive, "
            "min-valid-polish cannot exceed top-k, and scout-count must be nonnegative"
        )
    cfg = MapsConfig(
        max_iterations=200,
        screen_iterations=(
            args.screen_iterations
            if args.screen_iterations is not None
            else 16
        ),
        family_iterations=64,
        polish_iterations=(
            args.polish_iterations
            if args.polish_iterations is not None
            else (500 if args.quick else 800)
        ),
        eps_abs=2e-5,
        eps_rel=2e-5,
        original_tolerance=mvp.VALIDATION_TOLERANCE,
    )
    scene_names = tuple(SCENE_BUILDERS) if args.scene == "all" else (args.scene,)
    all_rows: list[dict[str, object]] = []
    print(f"backend={jax.default_backend()} devices={jax.devices()}")
    for scene_name in scene_names:
        for seed in args.seeds:
            revision_before = _source_revision()
            dirty_before = _source_tree_dirty()
            scene = make_complex_scene(scene_name, T, batch_size, seed)
            run_all = args.method == "all"
            run_hybrid = args.method == "scout+family+polish"
            rows, results = run_complex_scene(
                scene,
                cfg,
                top_k=args.top_k,
                scout_count=(
                    args.scout_count if run_all or run_hybrid else 0
                ),
                run_exact_baseline=(
                    (run_all and not args.skip_serial_baseline)
                    or args.method == "serial-active-gram"
                ),
                run_osqp_baseline=(
                    (run_all and not args.skip_osqp_pool_reference)
                    or args.method == "osqp-pool-reference"
                ),
                run_family_pipeline=(
                    run_all
                    or args.method in (
                        "family+polish",
                        "scout+family+polish",
                    )
                ),
                max_families=args.max_families,
                min_valid_polish=args.min_valid_polish,
            )
            revision_after = _source_revision()
            dirty_after = _source_tree_dirty()
            if args.method != "all":
                rows = [row for row in rows if row["method"] == args.method]
                results = {args.method: results[args.method]}
            for row in rows:
                row["seed"] = seed
                row["source_revision"] = revision_before
                row["source_tree_dirty"] = (
                    dirty_before
                    or dirty_after
                    or revision_before != revision_after
                )
                row["solver_config"] = json.dumps(
                    asdict(cfg), sort_keys=True, separators=(",", ":")
                )
                row["osqp_config"] = json.dumps(
                    OSQP_REFERENCE_CONFIG,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                row["top_k"] = args.top_k
                row["max_families"] = args.max_families
                row["min_valid_polish"] = args.min_valid_polish
                row["scout_count_config"] = args.scout_count
                row["backend"] = (
                    "osqp-cpu"
                    if row["method"] == "osqp-pool-reference"
                    else jax.default_backend()
                )
                row["device_kind"] = (
                    "CPU via OSQP"
                    if row["method"] == "osqp-pool-reference"
                    else _jax_device_label()
                )
                row["jax_backend"] = jax.default_backend()
                row["jax_device_kind"] = _jax_device_label()
                row["jax_version"] = jax.__version__
                row["numpy_version"] = np.__version__
                row["scipy_version"] = _package_version("scipy")
                row["osqp_version"] = _package_version("osqp")
                row["python_version"] = sys.version.split()[0]
                row["timing_isolated"] = _timing_is_isolated(
                    args.method,
                    str(row["method"]),
                    scene_count=len(scene_names),
                    seed_count=len(args.seeds),
                )
            all_rows.extend(rows)
            if args.plot_dir is not None:
                methods = tuple(
                    method
                    for method in (
                        "osqp-pool-reference",
                        "serial-active-gram",
                        "family+polish",
                        "scout+family+polish",
                    )
                    if method in results
                )
                mvp.plot_scene_results(
                    scene,
                    rows,
                    results,
                    args.plot_dir / f"{scene_name}_seed{seed}_trajectories.png",
                    methods=methods,
                )
    _print_run_table(all_rows)
    _print_aggregate(all_rows)
    if args.output_csv is not None:
        save_csv(args.output_csv, all_rows)


if __name__ == "__main__":
    main()
