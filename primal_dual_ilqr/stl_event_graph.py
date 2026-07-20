from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from heapq import heappop, heappush
from itertools import product
from math import prod
from typing import Iterable, Iterator, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .maps_rss import (
    BaseQP,
    FamilyScaling,
    MetricBlocks,
    NodeRows,
    apply_node_scaling,
    build_group_gershgorin_envelope,
    repair_envelope_roundoff,
    verify_envelope,
)


class ObstacleFace(IntEnum):
    LEFT = 0
    RIGHT = 1
    BELOW = 2
    ABOVE = 3


@dataclass(frozen=True)
class LinearPredicate:
    """A sampled convex predicate ``lower <= vectors @ x <= upper``."""

    name: str
    vectors: tuple[tuple[float, ...], ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    representative: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("predicate name must be nonempty")
        if not self.vectors:
            raise ValueError(f"predicate {self.name!r} must contain at least one row")
        if len(self.lower) != len(self.vectors) or len(self.upper) != len(self.vectors):
            raise ValueError(f"predicate {self.name!r} row/bound counts do not match")
        width = len(self.vectors[0])
        if width <= 0 or any(len(row) != width for row in self.vectors):
            raise ValueError(f"predicate {self.name!r} has inconsistent row widths")
        if not np.all(np.isfinite(np.asarray(self.vectors, dtype=np.float64))):
            raise ValueError(f"predicate {self.name!r} has non-finite rows")
        for lower, upper in zip(self.lower, self.upper):
            if np.isnan(lower) or np.isnan(upper) or lower > upper:
                raise ValueError(f"predicate {self.name!r} has invalid bounds")

    @property
    def row_count(self) -> int:
        return len(self.vectors)

    @property
    def state_dim(self) -> int:
        return len(self.vectors[0])


def box_predicate(
    name: str,
    center: Sequence[float],
    half_extent: Sequence[float],
    *,
    state_dim: int = 4,
    position_indices: tuple[int, int] = (0, 1),
) -> LinearPredicate:
    center_value = np.asarray(center, dtype=np.float64)
    half_value = np.asarray(half_extent, dtype=np.float64)
    if center_value.shape != (2,) or half_value.shape != (2,):
        raise ValueError("box center and half_extent must be two-dimensional")
    if np.any(half_value <= 0.0):
        raise ValueError("box half extents must be positive")
    vectors = np.zeros((2, state_dim), dtype=np.float64)
    vectors[0, position_indices[0]] = 1.0
    vectors[1, position_indices[1]] = 1.0
    return LinearPredicate(
        name=name,
        vectors=tuple(tuple(float(value) for value in row) for row in vectors),
        lower=tuple(float(value) for value in center_value - half_value),
        upper=tuple(float(value) for value in center_value + half_value),
        representative=(float(center_value[0]), float(center_value[1])),
    )


@dataclass(frozen=True)
class TemporalEvent:
    name: str
    window: tuple[int, int]
    dwell: int
    alternatives: tuple[LinearPredicate, ...]
    preferred_time: int | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("event name must be nonempty")
        if self.window[0] < 0 or self.window[1] < self.window[0]:
            raise ValueError(f"event {self.name!r} has an invalid window")
        if self.dwell <= 0:
            raise ValueError(f"event {self.name!r} dwell must be positive")
        if not self.alternatives:
            raise ValueError(f"event {self.name!r} needs at least one alternative")


@dataclass(frozen=True)
class Precedence:
    before: str
    after: str
    min_gap: int = 0

    def __post_init__(self) -> None:
        if self.min_gap < 0:
            raise ValueError("precedence min_gap must be nonnegative")


@dataclass(frozen=True)
class AtomicStrongUntil:
    guard: LinearPredicate
    target_event: str
    start: int = 0

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError("strong-until start must be nonnegative")


@dataclass(frozen=True)
class MovingBoxObstacle:
    name: str
    centers: tuple[tuple[float, float], ...]
    half_extent: tuple[float, float]
    margin: float = 0.05

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("obstacle name must be nonempty")
        if not self.centers:
            raise ValueError(f"obstacle {self.name!r} needs a center at every knot")
        if any(len(center) != 2 for center in self.centers):
            raise ValueError(f"obstacle {self.name!r} centers must be two-dimensional")
        if len(self.half_extent) != 2 or any(value <= 0.0 for value in self.half_extent):
            raise ValueError(f"obstacle {self.name!r} half extents must be positive")
        if self.margin < 0.0:
            raise ValueError(f"obstacle {self.name!r} margin must be nonnegative")


def static_box_obstacle(
    name: str,
    center: Sequence[float],
    half_extent: Sequence[float],
    *,
    horizon: int,
    margin: float = 0.05,
) -> MovingBoxObstacle:
    center_value = (float(center[0]), float(center[1]))
    return MovingBoxObstacle(
        name=name,
        centers=(center_value,) * (horizon + 1),
        half_extent=(float(half_extent[0]), float(half_extent[1])),
        margin=margin,
    )


@dataclass(frozen=True)
class EventGraphTask:
    name: str
    horizon: int
    state_dim: int
    control_dim: int
    dt: float
    events: tuple[TemporalEvent, ...]
    precedence: tuple[Precedence, ...] = ()
    always: tuple[LinearPredicate, ...] = ()
    strong_until: tuple[AtomicStrongUntil, ...] = ()
    obstacles: tuple[MovingBoxObstacle, ...] = ()
    control_limit: tuple[float, ...] = ()
    velocity_limit: tuple[float, ...] = ()
    position_indices: tuple[int, int] = (0, 1)
    velocity_indices: tuple[int, int] = (2, 3)

    def __post_init__(self) -> None:
        if not self.name or self.horizon <= 0 or self.dt <= 0.0:
            raise ValueError("task name, horizon, and dt must be valid")
        if self.state_dim <= 0 or self.control_dim <= 0:
            raise ValueError("task dimensions must be positive")
        if self.control_limit and len(self.control_limit) != self.control_dim:
            raise ValueError("control_limit must match control_dim")
        if self.velocity_limit and len(self.velocity_limit) != len(self.velocity_indices):
            raise ValueError("velocity_limit must match velocity_indices")
        if any(value <= 0.0 for value in self.control_limit + self.velocity_limit):
            raise ValueError("control and velocity limits must be positive")

        names = [event.name for event in self.events]
        if len(set(names)) != len(names):
            raise ValueError("event names must be unique")
        event_by_name = {event.name: event for event in self.events}
        for event in self.events:
            if event.window[1] + event.dwell - 1 > self.horizon:
                raise ValueError(f"event {event.name!r} dwell crosses the horizon")
            for predicate in event.alternatives:
                self._check_predicate(predicate)
        for predicate in self.always:
            self._check_predicate(predicate)
        for edge in self.precedence:
            if edge.before not in event_by_name or edge.after not in event_by_name:
                raise ValueError("precedence references an unknown event")
            if edge.before == edge.after:
                raise ValueError("precedence self-cycle is invalid")
        for until in self.strong_until:
            self._check_predicate(until.guard)
            if until.target_event not in event_by_name:
                raise ValueError("strong-until references an unknown target event")
            if until.start > event_by_name[until.target_event].window[1]:
                raise ValueError("strong-until starts after its target window")
        for obstacle in self.obstacles:
            if len(obstacle.centers) != self.horizon + 1:
                raise ValueError(
                    f"obstacle {obstacle.name!r} needs horizon + 1 centers"
                )
        _topological_event_order(self)

    def _check_predicate(self, predicate: LinearPredicate) -> None:
        if predicate.state_dim != self.state_dim:
            raise ValueError(
                f"predicate {predicate.name!r} has state dimension "
                f"{predicate.state_dim}, expected {self.state_dim}"
            )


@dataclass(frozen=True)
class EventAssignment:
    event_name: str
    witness: int
    alternative: int


@dataclass(frozen=True)
class RouteSeed:
    name: str
    lateral_bias: float = 0.0


@dataclass(frozen=True)
class EventGraphSchedule:
    schedule_id: int
    assignments: tuple[EventAssignment, ...]
    route_id: int
    obstacle_faces: tuple[tuple[int, ...], ...]

    def assignment_map(self) -> dict[str, EventAssignment]:
        return {assignment.event_name: assignment for assignment in self.assignments}


@dataclass(frozen=True)
class ScheduleProduction:
    schedules: tuple[EventGraphSchedule, ...]
    total_schedule_count: int
    exhaustive: bool


@dataclass(frozen=True)
class LogicRowChoice:
    group_name: str
    choice_key: tuple[object, ...]
    rows: NodeRows


@dataclass(frozen=True)
class CompiledSchedule:
    schedule: EventGraphSchedule
    rows: NodeRows
    mandatory_rows: NodeRows
    group_choices: tuple[LogicRowChoice, ...]
    row_keys: tuple[str, ...]
    family_signature: tuple[object, ...]


@dataclass(frozen=True)
class FormulaEvaluation:
    valid: bool
    robustness: float
    witnesses: tuple[EventAssignment, ...]
    reason: str


@dataclass(frozen=True)
class TrajectoryValidation:
    valid: bool
    formula_valid: bool
    obstacle_valid: bool
    minimum_stl_robustness: float
    minimum_obstacle_clearance: float
    reasons: tuple[str, ...]


def _event_map(task: EventGraphTask) -> dict[str, TemporalEvent]:
    return {event.name: event for event in task.events}


def _topological_event_order(task: EventGraphTask) -> tuple[str, ...]:
    names = [event.name for event in task.events]
    outgoing = {name: [] for name in names}
    indegree = {name: 0 for name in names}
    for edge in task.precedence:
        outgoing[edge.before].append(edge.after)
        indegree[edge.after] += 1
    ready = [name for name in names if indegree[name] == 0]
    ordered: list[str] = []
    while ready:
        name = ready.pop(0)
        ordered.append(name)
        for successor in outgoing[name]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
    if len(ordered) != len(names):
        raise ValueError("precedence graph must be acyclic")
    return tuple(ordered)


def _center_out_values(lower: int, upper: int, preferred: int | None) -> tuple[int, ...]:
    center = (lower + upper) // 2 if preferred is None else int(preferred)
    center = min(max(center, lower), upper)
    return tuple(sorted(range(lower, upper + 1), key=lambda value: (abs(value - center), value)))


def _event_options(event: TemporalEvent) -> tuple[EventAssignment, ...]:
    options: list[EventAssignment] = []
    witnesses = _center_out_values(event.window[0], event.window[1], event.preferred_time)
    for witness_rank, witness in enumerate(witnesses):
        alternative_order = tuple(
            (witness_rank + offset) % len(event.alternatives)
            for offset in range(len(event.alternatives))
        )
        options.extend(
            EventAssignment(event.name, witness, alternative)
            for alternative in alternative_order
        )
    return tuple(options)


def _assignments_obey_precedence(
    task: EventGraphTask,
    assignments: Sequence[EventAssignment],
) -> bool:
    by_name = {assignment.event_name: assignment for assignment in assignments}
    events = _event_map(task)
    if set(by_name) != set(events):
        return False
    for edge in task.precedence:
        before = by_name[edge.before]
        after = by_name[edge.after]
        required = before.witness + events[edge.before].dwell + edge.min_gap
        if after.witness < required:
            return False
    return True


def iter_event_assignments(task: EventGraphTask) -> Iterator[tuple[EventAssignment, ...]]:
    """Enumerate every legal event choice in deterministic best-first order."""
    order = _topological_event_order(task)
    events = _event_map(task)
    option_sets = tuple(_event_options(events[name]) for name in order)
    if not option_sets:
        yield ()
        return
    initial = (0,) * len(option_sets)
    heap: list[tuple[int, tuple[int, ...]]] = [(0, initial)]
    visited = {initial}
    while heap:
        _, indices = heappop(heap)
        assignments = tuple(
            option_sets[axis][index] for axis, index in enumerate(indices)
        )
        if _assignments_obey_precedence(task, assignments):
            yield assignments
        for axis in range(len(indices)):
            if indices[axis] + 1 >= len(option_sets[axis]):
                continue
            neighbor = list(indices)
            neighbor[axis] += 1
            key = tuple(neighbor)
            if key not in visited:
                visited.add(key)
                heappush(heap, (sum(key), key))


def count_event_assignments(task: EventGraphTask) -> int:
    events = tuple(task.events)
    if not events:
        return 1
    witness_domains = [range(event.window[0], event.window[1] + 1) for event in events]
    witness_count = 0
    for witnesses in product(*witness_domains):
        assignments = tuple(
            EventAssignment(event.name, witness, 0)
            for event, witness in zip(events, witnesses)
        )
        if _assignments_obey_precedence(task, assignments):
            witness_count += 1
    return witness_count * prod(len(event.alternatives) for event in events)


def _predicate_center(predicate: LinearPredicate) -> np.ndarray:
    if predicate.representative is None:
        raise ValueError(
            f"predicate {predicate.name!r} needs a representative for route generation"
        )
    return np.asarray(predicate.representative, dtype=np.float64)


def build_route_anchor(
    task: EventGraphTask,
    assignments: Sequence[EventAssignment],
    route: RouteSeed,
    *,
    initial_state: Sequence[float],
    terminal_position: Sequence[float],
) -> np.ndarray:
    initial = np.asarray(initial_state, dtype=np.float64)
    terminal = np.asarray(terminal_position, dtype=np.float64)
    if initial.shape != (task.state_dim,) or terminal.shape != (2,):
        raise ValueError("route endpoints have invalid shapes")
    events = _event_map(task)
    waypoints: list[tuple[int, np.ndarray]] = [
        (0, initial[list(task.position_indices)])
    ]
    for assignment in sorted(assignments, key=lambda item: (item.witness, item.event_name)):
        predicate = events[assignment.event_name].alternatives[assignment.alternative]
        waypoints.append((assignment.witness, _predicate_center(predicate)))
    waypoints.append((task.horizon, terminal))

    merged: list[tuple[int, np.ndarray]] = []
    for stage, point in waypoints:
        if merged and merged[-1][0] == stage:
            merged[-1] = (stage, 0.5 * (merged[-1][1] + point))
        else:
            merged.append((stage, point))
    position = np.zeros((task.horizon + 1, 2), dtype=np.float64)
    for segment_index, ((start, p0), (end, p1)) in enumerate(zip(merged[:-1], merged[1:])):
        if end <= start:
            continue
        stages = np.arange(start, end + 1)
        alpha = (stages - start) / float(end - start)
        values = (1.0 - alpha[:, None]) * p0 + alpha[:, None] * p1
        sign = -1.0 if segment_index % 2 else 1.0
        values[:, 1] += sign * route.lateral_bias * np.sin(np.pi * alpha)
        position[stages] = values
    velocity = np.gradient(position, task.dt, axis=0)
    velocity[0] = initial[list(task.velocity_indices)]
    velocity[-1] = 0.0
    anchor = np.zeros((task.horizon + 1, task.state_dim), dtype=np.float64)
    anchor[:, list(task.position_indices)] = position
    anchor[:, list(task.velocity_indices)] = velocity
    return anchor


def choose_obstacle_faces(
    task: EventGraphTask,
    anchor: np.ndarray,
) -> tuple[tuple[int, ...], ...]:
    position = anchor[:, list(task.position_indices)]
    choices: list[tuple[int, ...]] = []
    for obstacle in task.obstacles:
        centers = np.asarray(obstacle.centers, dtype=np.float64)
        half = np.asarray(obstacle.half_extent, dtype=np.float64) + obstacle.margin
        relative = position - centers
        clearance = np.column_stack(
            [
                -half[0] - relative[:, 0],
                relative[:, 0] - half[0],
                -half[1] - relative[:, 1],
                relative[:, 1] - half[1],
            ]
        )
        choices.append(tuple(int(face) for face in np.argmax(clearance, axis=1)))
    return tuple(choices)


def produce_schedules(
    task: EventGraphTask,
    routes: Sequence[RouteSeed],
    *,
    initial_state: Sequence[float],
    terminal_position: Sequence[float],
    limit: int | None = None,
) -> ScheduleProduction:
    if not routes:
        raise ValueError("at least one route seed is required")
    if limit is not None and limit <= 0:
        raise ValueError("schedule limit must be positive")
    total = count_event_assignments(task) * len(routes)
    schedules: list[EventGraphSchedule] = []
    for assignments in iter_event_assignments(task):
        for route_id, route in enumerate(routes):
            anchor = build_route_anchor(
                task,
                assignments,
                route,
                initial_state=initial_state,
                terminal_position=terminal_position,
            )
            schedules.append(
                EventGraphSchedule(
                    schedule_id=len(schedules),
                    assignments=assignments,
                    route_id=route_id,
                    obstacle_faces=choose_obstacle_faces(task, anchor),
                )
            )
            if limit is not None and len(schedules) >= limit:
                return ScheduleProduction(tuple(schedules), total, len(schedules) == total)
    return ScheduleProduction(tuple(schedules), total, True)


def schedule_pages(
    production: ScheduleProduction,
    page_sizes: Sequence[int],
) -> tuple[tuple[EventGraphSchedule, ...], ...]:
    if not page_sizes or any(size <= 0 for size in page_sizes):
        raise ValueError("page sizes must be positive")
    pages: list[tuple[EventGraphSchedule, ...]] = []
    cursor = 0
    size_index = 0
    while cursor < len(production.schedules):
        size = page_sizes[min(size_index, len(page_sizes) - 1)]
        pages.append(production.schedules[cursor:cursor + size])
        cursor += size
        size_index += 1
    return tuple(pages)


def _empty_rows(base: BaseQP, m_cap: int, schedule_id: int) -> NodeRows:
    T = base.A.shape[0]
    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    dtype = np.asarray(base.Q).dtype
    return NodeRows(
        C=jnp.zeros((T + 1, m_cap, nx), dtype=base.Q.dtype),
        D=jnp.zeros((T + 1, m_cap, nu), dtype=base.Q.dtype),
        lb=jnp.full((T + 1, m_cap), -jnp.inf, dtype=base.Q.dtype),
        ub=jnp.full((T + 1, m_cap), jnp.inf, dtype=base.Q.dtype),
        active=jnp.zeros((T + 1, m_cap), dtype=bool),
        schedule_id=jnp.asarray(schedule_id, dtype=jnp.int32),
    )


def _capacity_bucket(required: int) -> int:
    for capacity in (8, 16, 24, 32, 48, 64):
        if required <= capacity:
            return capacity
    raise ValueError(f"required row capacity {required} exceeds supported bucket 64")


def required_row_capacity(task: EventGraphTask) -> int:
    count = 0
    if task.control_limit:
        count += task.control_dim
    if task.velocity_limit:
        count += len(task.velocity_indices)
    count += sum(predicate.row_count for predicate in task.always)
    count += sum(
        max(predicate.row_count for predicate in event.alternatives)
        for event in task.events
    )
    count += sum(until.guard.row_count for until in task.strong_until)
    count += len(task.obstacles)
    return _capacity_bucket(count)


def _set_predicate_rows(
    rows: NodeRows,
    predicate: LinearPredicate,
    slot: int,
    stages: Iterable[int],
) -> NodeRows:
    C, lb, ub, active = rows.C, rows.lb, rows.ub, rows.active
    vectors = jnp.asarray(predicate.vectors, dtype=C.dtype)
    lower = jnp.asarray(predicate.lower, dtype=lb.dtype)
    upper = jnp.asarray(predicate.upper, dtype=ub.dtype)
    for stage in stages:
        destination = slice(slot, slot + predicate.row_count)
        C = C.at[stage, destination].set(vectors)
        lb = lb.at[stage, destination].set(lower)
        ub = ub.at[stage, destination].set(upper)
        active = active.at[stage, destination].set(True)
    return NodeRows(C, rows.D, lb, ub, active, rows.schedule_id)


def _combine_disjoint_rows(parts: Sequence[NodeRows], schedule_id: int) -> NodeRows:
    if not parts:
        raise ValueError("at least one row part is required")
    reference = parts[0]
    C = jnp.zeros_like(reference.C)
    D = jnp.zeros_like(reference.D)
    lb = jnp.full_like(reference.lb, -jnp.inf)
    ub = jnp.full_like(reference.ub, jnp.inf)
    active = jnp.zeros_like(reference.active)
    for part in parts:
        overlap = np.asarray(active & part.active)
        if np.any(overlap):
            raise ValueError("compiled row groups overlap in the fixed layout")
        mask = part.active
        C = jnp.where(mask[..., None], part.C, C)
        D = jnp.where(mask[..., None], part.D, D)
        lb = jnp.where(mask, part.lb, lb)
        ub = jnp.where(mask, part.ub, ub)
        active = active | mask
    return NodeRows(C, D, lb, ub, active, jnp.asarray(schedule_id, dtype=jnp.int32))


def compile_schedule(
    base: BaseQP,
    task: EventGraphTask,
    schedule: EventGraphSchedule,
    *,
    m_cap: int | None = None,
) -> CompiledSchedule:
    if base.A.shape[0] != task.horizon:
        raise ValueError("base horizon and event-graph horizon do not match")
    if base.Q.shape[-1] != task.state_dim or base.R.shape[-1] != task.control_dim:
        raise ValueError("base dimensions and event-graph dimensions do not match")
    assignments = schedule.assignment_map()
    if set(assignments) != {event.name for event in task.events}:
        raise ValueError("schedule must assign every event exactly once")
    if not _assignments_obey_precedence(task, schedule.assignments):
        raise ValueError("schedule violates event precedence")
    if len(schedule.obstacle_faces) != len(task.obstacles):
        raise ValueError("schedule obstacle-face count does not match the task")
    for faces in schedule.obstacle_faces:
        if len(faces) != task.horizon + 1:
            raise ValueError("each obstacle needs one face at every knot")
        if any(face not in tuple(item.value for item in ObstacleFace) for face in faces):
            raise ValueError("schedule contains an invalid obstacle face")

    required = required_row_capacity(task)
    capacity = required if m_cap is None else m_cap
    if capacity < required:
        raise ValueError(f"m_cap {capacity} is smaller than required capacity {required}")
    mandatory = _empty_rows(base, capacity, -1)
    row_keys: list[str] = []
    slot = 0
    if task.control_limit:
        D = mandatory.D
        lb = mandatory.lb
        ub = mandatory.ub
        active = mandatory.active
        for index, limit in enumerate(task.control_limit):
            D = D.at[:-1, slot + index, index].set(1.0)
            lb = lb.at[:-1, slot + index].set(-limit)
            ub = ub.at[:-1, slot + index].set(limit)
            active = active.at[:-1, slot + index].set(True)
            row_keys.append(f"control:{index}")
        mandatory = NodeRows(
            mandatory.C, D, lb, ub, active, mandatory.schedule_id
        )
        slot += task.control_dim
    if task.velocity_limit:
        C = mandatory.C
        lb = mandatory.lb
        ub = mandatory.ub
        active = mandatory.active
        for offset, (state_index, limit) in enumerate(
            zip(task.velocity_indices, task.velocity_limit)
        ):
            C = C.at[:, slot + offset, state_index].set(1.0)
            lb = lb.at[:, slot + offset].set(-limit)
            ub = ub.at[:, slot + offset].set(limit)
            active = active.at[:, slot + offset].set(True)
            row_keys.append(f"velocity:{state_index}")
        mandatory = NodeRows(
            C, mandatory.D, lb, ub, active, mandatory.schedule_id
        )
        slot += len(task.velocity_indices)
    for predicate in task.always:
        mandatory = _set_predicate_rows(
            mandatory, predicate, slot, range(task.horizon + 1)
        )
        row_keys.extend(
            f"always:{predicate.name}:{row}" for row in range(predicate.row_count)
        )
        slot += predicate.row_count

    group_choices: list[LogicRowChoice] = []
    event_slots: dict[str, int] = {}
    event_widths: dict[str, int] = {}
    for event in task.events:
        width = max(predicate.row_count for predicate in event.alternatives)
        event_slots[event.name] = slot
        event_widths[event.name] = width
        row_keys.extend(f"event:{event.name}:{row}" for row in range(width))
        slot += width
    until_slots: list[int] = []
    for until_index, until in enumerate(task.strong_until):
        until_slots.append(slot)
        row_keys.extend(
            f"until:{until.target_event}:{until_index}:{row}"
            for row in range(until.guard.row_count)
        )
        slot += until.guard.row_count
    obstacle_slot = slot
    row_keys.extend(f"obstacle:{obstacle.name}" for obstacle in task.obstacles)
    slot += len(task.obstacles)
    if slot > capacity:
        raise ValueError("internal row layout exceeds m_cap")
    row_keys.extend(f"unused:{index}" for index in range(slot, capacity))

    events = _event_map(task)
    until_by_target: dict[str, list[tuple[int, AtomicStrongUntil]]] = {}
    for index, until in enumerate(task.strong_until):
        until_by_target.setdefault(until.target_event, []).append((index, until))
    for event in task.events:
        assignment = assignments[event.name]
        if not event.window[0] <= assignment.witness <= event.window[1]:
            raise ValueError(f"event {event.name!r} witness is outside its window")
        if not 0 <= assignment.alternative < len(event.alternatives):
            raise ValueError(f"event {event.name!r} alternative is invalid")
        predicate = event.alternatives[assignment.alternative]
        part = _empty_rows(base, capacity, schedule.schedule_id)
        part = _set_predicate_rows(
            part,
            predicate,
            event_slots[event.name],
            range(assignment.witness, assignment.witness + event.dwell),
        )
        for until_index, until in until_by_target.get(event.name, []):
            part = _set_predicate_rows(
                part,
                until.guard,
                until_slots[until_index],
                range(until.start, assignment.witness),
            )
        group_choices.append(
            LogicRowChoice(
                group_name=f"event:{event.name}",
                choice_key=(assignment.witness, assignment.alternative),
                rows=part,
            )
        )

    if task.obstacles:
        part = _empty_rows(base, capacity, schedule.schedule_id)
        C, lb, ub, active = part.C, part.lb, part.ub, part.active
        position_x, position_y = task.position_indices
        for obstacle_index, obstacle in enumerate(task.obstacles):
            half = np.asarray(obstacle.half_extent, dtype=np.float64) + obstacle.margin
            centers = np.asarray(obstacle.centers, dtype=np.float64)
            destination = obstacle_slot + obstacle_index
            for stage, face_value in enumerate(schedule.obstacle_faces[obstacle_index]):
                face = ObstacleFace(face_value)
                if face == ObstacleFace.LEFT:
                    C = C.at[stage, destination, position_x].set(1.0)
                    ub = ub.at[stage, destination].set(centers[stage, 0] - half[0])
                elif face == ObstacleFace.RIGHT:
                    C = C.at[stage, destination, position_x].set(1.0)
                    lb = lb.at[stage, destination].set(centers[stage, 0] + half[0])
                elif face == ObstacleFace.BELOW:
                    C = C.at[stage, destination, position_y].set(1.0)
                    ub = ub.at[stage, destination].set(centers[stage, 1] - half[1])
                else:
                    C = C.at[stage, destination, position_y].set(1.0)
                    lb = lb.at[stage, destination].set(centers[stage, 1] + half[1])
                active = active.at[stage, destination].set(True)
        part = NodeRows(C, part.D, lb, ub, active, part.schedule_id)
        flat_faces = tuple(face for obstacle in schedule.obstacle_faces for face in obstacle)
        group_choices.append(
            LogicRowChoice(
                group_name="obstacle-route",
                choice_key=(schedule.route_id,) + flat_faces,
                rows=part,
            )
        )

    full = _combine_disjoint_rows(
        (mandatory,) + tuple(choice.rows for choice in group_choices),
        schedule.schedule_id,
    )
    active_counts = np.sum(np.asarray(full.active), axis=1)
    bins = np.array_split(active_counts, min(8, len(active_counts)))
    occupancy = tuple(int(round(float(np.mean(values)))) for values in bins)
    face_histogram = [0, 0, 0, 0]
    for faces in schedule.obstacle_faces:
        for face in faces:
            face_histogram[int(face)] += 1
    signature: tuple[object, ...] = (
        capacity,
        tuple(event.dwell for event in task.events),
        occupancy,
        tuple(value // max(1, task.horizon // 4) for value in face_histogram),
    )
    return CompiledSchedule(
        schedule=schedule,
        rows=full,
        mandatory_rows=mandatory,
        group_choices=tuple(group_choices),
        row_keys=tuple(row_keys),
        family_signature=signature,
    )


def compile_schedules(
    base: BaseQP,
    task: EventGraphTask,
    schedules: Iterable[EventGraphSchedule],
) -> tuple[CompiledSchedule, ...]:
    schedules = tuple(schedules)
    if not schedules:
        raise ValueError("at least one schedule is required")
    capacity = required_row_capacity(task)
    return tuple(
        compile_schedule(base, task, schedule, m_cap=capacity)
        for schedule in schedules
    )


def build_logic_group_envelope(
    compiled: Sequence[CompiledSchedule],
    *,
    scaling: FamilyScaling | None = None,
    psd_tol: float = 1e-9,
) -> MetricBlocks:
    if not compiled:
        raise ValueError("at least one compiled schedule is required")
    mandatory = compiled[0].mandatory_rows
    if scaling is not None:
        mandatory = apply_node_scaling(mandatory, scaling)
    alternatives: dict[str, dict[tuple[object, ...], NodeRows]] = {}
    for item in compiled:
        for choice in item.group_choices:
            rows = choice.rows
            if scaling is not None:
                rows = apply_node_scaling(rows, scaling)
            alternatives.setdefault(choice.group_name, {}).setdefault(
                choice.choice_key, rows
            )
    metric = build_group_gershgorin_envelope(
        mandatory,
        tuple(tuple(group.values()) for group in alternatives.values()),
    )
    nodes = tuple(item.rows for item in compiled)
    if scaling is not None:
        nodes = tuple(apply_node_scaling(node, scaling) for node in nodes)
    metric = repair_envelope_roundoff(metric, nodes, tol=psd_tol)
    check = verify_envelope(metric, nodes, psd_tol)
    if not check.valid:
        raise RuntimeError(
            "logic-group envelope failed PSD coverage: "
            f"schedule={check.worst_schedule_id} stage={check.worst_stage} "
            f"lambda_min={check.worst_eigenvalue:.3e}"
        )
    return metric


def _predicate_margin(predicate: LinearPredicate, state: np.ndarray) -> np.ndarray:
    values = state @ np.asarray(predicate.vectors, dtype=np.float64).T
    lower = values - np.asarray(predicate.lower, dtype=np.float64)
    upper = np.asarray(predicate.upper, dtype=np.float64) - values
    return np.minimum(lower, upper)


def _event_satisfying_options(
    task: EventGraphTask,
    event: TemporalEvent,
    state: np.ndarray,
    tolerance: float,
) -> tuple[tuple[EventAssignment, float], ...]:
    untils = tuple(item for item in task.strong_until if item.target_event == event.name)
    options: list[tuple[EventAssignment, float]] = []
    for witness in range(event.window[0], event.window[1] + 1):
        for alternative, predicate in enumerate(event.alternatives):
            margin = float(
                np.min(_predicate_margin(predicate, state[witness:witness + event.dwell]))
            )
            if margin < -tolerance:
                continue
            until_margin = np.inf
            valid = True
            for until in untils:
                if witness <= until.start:
                    continue
                value = float(
                    np.min(_predicate_margin(until.guard, state[until.start:witness]))
                )
                until_margin = min(until_margin, value)
                if value < -tolerance:
                    valid = False
                    break
            if valid:
                options.append(
                    (
                        EventAssignment(event.name, witness, alternative),
                        min(margin, until_margin),
                    )
                )
    return tuple(options)


def evaluate_formula(
    task: EventGraphTask,
    state: np.ndarray,
    *,
    tolerance: float = 1e-6,
) -> FormulaEvaluation:
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (task.horizon + 1, task.state_dim) or not np.all(np.isfinite(state)):
        return FormulaEvaluation(False, -np.inf, (), "invalid trajectory shape or values")
    robustness = np.inf
    for predicate in task.always:
        margin = float(np.min(_predicate_margin(predicate, state)))
        robustness = min(robustness, margin)
        if margin < -tolerance:
            return FormulaEvaluation(False, robustness, (), f"always:{predicate.name}")

    options = {
        event.name: _event_satisfying_options(task, event, state, tolerance)
        for event in task.events
    }
    missing = [name for name, values in options.items() if not values]
    if missing:
        return FormulaEvaluation(False, -np.inf, (), f"unsatisfied event:{missing[0]}")
    order = _topological_event_order(task)
    option_sets = [options[name] for name in order]
    if not option_sets:
        return FormulaEvaluation(True, robustness, (), "")
    best: tuple[EventAssignment, ...] | None = None
    best_margin = -np.inf
    for combination in product(*option_sets):
        assignments = tuple(item[0] for item in combination)
        if not _assignments_obey_precedence(task, assignments):
            continue
        margin = min(item[1] for item in combination)
        if margin > best_margin:
            best = assignments
            best_margin = margin
    if best is None:
        return FormulaEvaluation(False, -np.inf, (), "precedence has no satisfying witnesses")
    return FormulaEvaluation(True, min(robustness, best_margin), best, "")


def _point_box_signed_clearance(point: np.ndarray, half: np.ndarray) -> float:
    delta = np.abs(point) - half
    outside = float(np.linalg.norm(np.maximum(delta, 0.0)))
    inside = float(min(np.max(delta), 0.0))
    return outside + inside


def _subdivide_quadratic(control: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    first = 0.5 * (control[0] + control[1])
    second = 0.5 * (control[1] + control[2])
    middle = 0.5 * (first + second)
    return np.asarray([control[0], first, middle]), np.asarray([middle, second, control[2]])


def _certify_quadratic_outside_box(
    control: np.ndarray,
    half: np.ndarray,
    *,
    depth: int,
) -> tuple[bool, float]:
    lower = np.min(control, axis=0)
    upper = np.max(control, axis=0)
    gaps = np.maximum(np.maximum(-half - upper, lower - half), 0.0)
    if np.any(gaps > 0.0):
        return True, float(np.linalg.norm(gaps))
    if depth <= 0:
        return False, min(_point_box_signed_clearance(point, half) for point in control)
    left, right = _subdivide_quadratic(control)
    left_valid, left_clearance = _certify_quadratic_outside_box(
        left, half, depth=depth - 1
    )
    right_valid, right_clearance = _certify_quadratic_outside_box(
        right, half, depth=depth - 1
    )
    return left_valid and right_valid, min(left_clearance, right_clearance)


def validate_continuous_obstacles(
    task: EventGraphTask,
    state: np.ndarray,
    *,
    tolerance: float = 1e-6,
    subdivision_depth: int = 12,
) -> tuple[bool, float]:
    if not task.obstacles:
        return True, np.inf
    position = state[:, list(task.position_indices)]
    velocity = state[:, list(task.velocity_indices)]
    minimum = np.inf
    valid = True
    for obstacle in task.obstacles:
        centers = np.asarray(obstacle.centers, dtype=np.float64)
        half = np.asarray(obstacle.half_extent, dtype=np.float64) + obstacle.margin
        certified_half = np.maximum(half - tolerance, 0.0)
        relative = position - centers
        for point in relative:
            minimum = min(minimum, _point_box_signed_clearance(point, half))
        for stage in range(task.horizon):
            derivative = task.dt * velocity[stage] - (centers[stage + 1] - centers[stage])
            control = np.asarray(
                [
                    relative[stage],
                    relative[stage] + 0.5 * derivative,
                    relative[stage + 1],
                ]
            )
            segment_valid, clearance = _certify_quadratic_outside_box(
                control,
                certified_half,
                depth=subdivision_depth,
            )
            minimum = min(minimum, clearance)
            valid = valid and segment_valid
    return valid, float(minimum)


def validate_trajectory(
    task: EventGraphTask,
    state: np.ndarray,
    *,
    tolerance: float = 1e-6,
) -> TrajectoryValidation:
    formula = evaluate_formula(task, state, tolerance=tolerance)
    obstacle_valid, clearance = validate_continuous_obstacles(
        task, np.asarray(state), tolerance=tolerance
    )
    reasons: list[str] = []
    if not formula.valid:
        reasons.append(formula.reason)
    if not obstacle_valid:
        reasons.append("continuous obstacle clearance")
    return TrajectoryValidation(
        valid=formula.valid and obstacle_valid,
        formula_valid=formula.valid,
        obstacle_valid=obstacle_valid,
        minimum_stl_robustness=formula.robustness,
        minimum_obstacle_clearance=clearance,
        reasons=tuple(reasons),
    )
