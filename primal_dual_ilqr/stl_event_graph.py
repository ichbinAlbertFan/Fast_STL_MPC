from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from heapq import heappop, heappush
from math import prod
from typing import Iterable, Iterator, Sequence

import numpy as np

from .maps_rss import (
    BaseQP,
    FamilyScaling,
    MetricBlocks,
    NodeRows,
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
    """Known AABB motion with centers linearly interpolated between knots."""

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
        if not np.all(np.isfinite(np.asarray(self.centers, dtype=np.float64))):
            raise ValueError(f"obstacle {self.name!r} centers must be finite")
        if len(self.half_extent) != 2 or any(
            not np.isfinite(value) or value <= 0.0 for value in self.half_extent
        ):
            raise ValueError(f"obstacle {self.name!r} half extents must be positive")
        if not np.isfinite(self.margin) or self.margin < 0.0:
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
    certification_margin: float = 0.0

    def __post_init__(self) -> None:
        if (
            not self.name
            or self.horizon <= 0
            or not np.isfinite(self.dt)
            or self.dt <= 0.0
        ):
            raise ValueError("task name, horizon, and dt must be valid")
        if self.state_dim <= 0 or self.control_dim <= 0:
            raise ValueError("task dimensions must be positive")
        if not np.isfinite(self.certification_margin) or self.certification_margin < 0.0:
            raise ValueError("certification_margin must be finite and nonnegative")
        if self.control_limit and len(self.control_limit) != self.control_dim:
            raise ValueError("control_limit must match control_dim")
        if self.velocity_limit and len(self.velocity_limit) != len(self.velocity_indices):
            raise ValueError("velocity_limit must match velocity_indices")
        if any(
            not np.isfinite(value) or value <= 0.0
            for value in self.control_limit + self.velocity_limit
        ):
            raise ValueError("control and velocity limits must be positive")
        indices = self.position_indices + self.velocity_indices
        if (
            len(self.position_indices) != 2
            or len(self.velocity_indices) != 2
            or len(set(indices)) != 4
            or any(index < 0 or index >= self.state_dim for index in indices)
        ):
            raise ValueError(
                "position_indices and velocity_indices must be distinct valid pairs"
            )

        names = [event.name for event in self.events]
        if len(set(names)) != len(names):
            raise ValueError("event names must be unique")
        obstacle_names = [obstacle.name for obstacle in self.obstacles]
        if len(set(obstacle_names)) != len(obstacle_names):
            raise ValueError("obstacle names must be unique")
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
class ObstacleFaceAssignment:
    obstacle_name: str
    knot: int
    face: int


@dataclass(frozen=True)
class RouteSeed:
    name: str
    lateral_bias: float = 0.0

    def __post_init__(self) -> None:
        if not self.name or not np.isfinite(self.lateral_bias):
            raise ValueError("route seed name and lateral bias must be valid")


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
    total_schedule_count: int | None
    event_assignments_exhaustive: bool
    obstacle_faces_exhaustive: bool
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
class WitnessProbeBasis:
    """Fixed layout and all event/obstacle literals, without full schedules."""

    event_order: tuple[str, ...]
    mandatory_rows: NodeRows
    event_groups: tuple[tuple[LogicRowChoice, ...], ...]
    obstacle_group_keys: tuple[tuple[str, int], ...]
    obstacle_groups: tuple[tuple[LogicRowChoice, ...], ...]
    row_keys: tuple[str, ...]
    m_cap: int


@dataclass(frozen=True)
class CompiledWitnessProbe:
    probe_id: int
    assignments: tuple[EventAssignment, ...]
    obstacle_assignments: tuple[ObstacleFaceAssignment, ...]
    rows: NodeRows


@dataclass(frozen=True)
class FormulaEvaluation:
    valid: bool
    robustness: float
    witnesses: tuple[EventAssignment, ...]
    reason: str


@dataclass(frozen=True)
class TrajectoryValidation:
    valid: bool
    dynamics_valid: bool
    bounds_valid: bool
    formula_valid: bool
    obstacle_valid: bool
    sampled_obstacle_valid: bool
    continuous_obstacle_valid: bool
    minimum_stl_robustness: float
    certified_obstacle_clearance_lower_bound: float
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


def _event_lower_bound(task: EventGraphTask, event: TemporalEvent) -> int:
    return max(
        (until.start for until in task.strong_until if until.target_event == event.name),
        default=event.window[0],
    )


def _event_options(
    task: EventGraphTask, event: TemporalEvent
) -> tuple[EventAssignment, ...]:
    options: list[EventAssignment] = []
    witnesses = _center_out_values(
        max(event.window[0], _event_lower_bound(task, event)),
        event.window[1],
        event.preferred_time,
    )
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


def _prefix_can_complete(
    task: EventGraphTask,
    order: Sequence[str],
    assignments: Sequence[EventAssignment],
) -> bool:
    events = _event_map(task)
    fixed = {assignment.event_name: assignment.witness for assignment in assignments}
    earliest: dict[str, int] = {}
    incoming: dict[str, list[Precedence]] = {name: [] for name in order}
    for edge in task.precedence:
        incoming[edge.after].append(edge)
    for name in order:
        event = events[name]
        required = max(event.window[0], _event_lower_bound(task, event))
        for edge in incoming[name]:
            required = max(
                required,
                earliest[edge.before] + events[edge.before].dwell + edge.min_gap,
            )
        if name in fixed:
            if fixed[name] < required or fixed[name] > event.window[1]:
                return False
            earliest[name] = fixed[name]
        else:
            if required > event.window[1]:
                return False
            earliest[name] = required
    return True


def iter_event_assignments(task: EventGraphTask) -> Iterator[tuple[EventAssignment, ...]]:
    """Enumerate every legal event choice in deterministic best-first order."""
    order = _topological_event_order(task)
    events = _event_map(task)
    option_sets = tuple(_event_options(task, events[name]) for name in order)
    if not option_sets:
        yield ()
        return
    heap: list[tuple[int, int, tuple[EventAssignment, ...]]] = [(0, 0, ())]
    serial = 1
    while heap:
        priority, _, assignments = heappop(heap)
        depth = len(assignments)
        if depth == len(order):
            yield assignments
            continue
        for rank, assignment in enumerate(option_sets[depth]):
            extended = assignments + (assignment,)
            if not _prefix_can_complete(task, order, extended):
                continue
            heappush(heap, (priority + rank, serial, extended))
            serial += 1


def count_event_assignments(
    task: EventGraphTask, *, limit: int | None = None
) -> int | None:
    """Count legal event assignments, returning None once a caller cap is exceeded."""
    if limit is not None and limit <= 0:
        raise ValueError("assignment count limit must be positive")
    order = _topological_event_order(task)
    if not order:
        return 1
    events = _event_map(task)
    alternative_count = prod(len(event.alternatives) for event in task.events)
    witness_limit = None if limit is None else limit // alternative_count

    def visit(
        assignments: tuple[EventAssignment, ...], budget: int | None
    ) -> int | None:
        depth = len(assignments)
        if depth == len(order):
            return 1
        event = events[order[depth]]
        count = 0
        lower = max(event.window[0], _event_lower_bound(task, event))
        for witness in range(lower, event.window[1] + 1):
            extended = assignments + (EventAssignment(event.name, witness, 0),)
            if _prefix_can_complete(task, order, extended):
                child = visit(
                    extended, None if budget is None else budget - count
                )
                if child is None:
                    return None
                count += child
                if budget is not None and count > budget:
                    return None
        return count

    witness_count = visit((), witness_limit)
    if witness_count is None:
        return None
    total = witness_count * alternative_count
    return None if limit is not None and total > limit else total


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
    waypoint_groups: dict[int, list[np.ndarray]] = {}
    for assignment in sorted(assignments, key=lambda item: (item.witness, item.event_name)):
        predicate = events[assignment.event_name].alternatives[assignment.alternative]
        waypoint_groups.setdefault(assignment.witness, []).append(
            _predicate_center(predicate)
        )
    waypoint_groups[0] = [initial[list(task.position_indices)]]
    waypoint_groups[task.horizon] = [terminal]
    merged = [
        (stage, np.mean(np.stack(points), axis=0))
        for stage, points in sorted(waypoint_groups.items())
    ]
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
    """Choose a common separating face for each integration segment."""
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
        segment_clearance = np.minimum(clearance[:-1], clearance[1:])
        segment_faces = tuple(
            int(face) for face in np.argmax(segment_clearance, axis=1)
        )
        choices.append(segment_faces + (segment_faces[-1],))
    return tuple(choices)


def _route_anchor_score(task: EventGraphTask, anchor: np.ndarray) -> float:
    position = anchor[:, list(task.position_indices)]
    velocity = anchor[:, list(task.velocity_indices)]
    acceleration = np.diff(velocity, axis=0) / task.dt
    score = float(np.mean(np.sum(acceleration * acceleration, axis=1)))
    score += 0.01 * float(np.sum(np.linalg.norm(np.diff(position, axis=0), axis=1)))
    if task.velocity_limit:
        violation = np.maximum(
            np.abs(velocity) - np.asarray(task.velocity_limit)[None, :], 0.0
        )
        score += 1e3 * float(np.sum(violation * violation))
    if task.control_limit and task.control_dim == 2:
        violation = np.maximum(
            np.abs(acceleration) - np.asarray(task.control_limit)[None, :], 0.0
        )
        score += 1e3 * float(np.sum(violation * violation))
    return score


def produce_schedules(
    task: EventGraphTask,
    routes: Sequence[RouteSeed],
    *,
    initial_state: Sequence[float],
    terminal_position: Sequence[float],
    limit: int | None = None,
    lookahead_multiplier: int = 8,
) -> ScheduleProduction:
    if not routes:
        raise ValueError("at least one route seed is required")
    if limit is not None and limit <= 0:
        raise ValueError("schedule limit must be positive")
    if lookahead_multiplier <= 0:
        raise ValueError("lookahead_multiplier must be positive")
    ranked: list[tuple[float, int, EventGraphSchedule]] = []
    seen: set[
        tuple[tuple[EventAssignment, ...], tuple[tuple[int, ...], ...]]
    ] = set()
    pool_limit = None if limit is None else limit * lookahead_multiplier
    enumeration_complete = True
    for assignments in iter_event_assignments(task):
        route_items = tuple(enumerate(routes)) if task.obstacles else ((0, routes[0]),)
        for route_id, route in route_items:
            anchor: np.ndarray | None = None
            try:
                anchor = build_route_anchor(
                    task,
                    assignments,
                    route,
                    initial_state=initial_state,
                    terminal_position=terminal_position,
                )
            except ValueError:
                if task.obstacles:
                    raise
            if task.obstacles:
                assert anchor is not None
                obstacle_faces = choose_obstacle_faces(task, anchor)
            else:
                obstacle_faces = ()
            identity = (assignments, obstacle_faces)
            if identity in seen:
                continue
            seen.add(identity)
            schedule = EventGraphSchedule(
                schedule_id=len(ranked),
                assignments=assignments,
                route_id=route_id,
                obstacle_faces=obstacle_faces,
            )
            score = _route_anchor_score(task, anchor) if anchor is not None else 0.0
            ranked.append((score, len(ranked), schedule))
            if pool_limit is not None and len(ranked) >= pool_limit:
                enumeration_complete = False
                break
        if not enumeration_complete:
            break
    ranked.sort(key=lambda item: (item[0], item[1]))
    selected = ranked if limit is None else ranked[:limit]
    schedules = tuple(
        EventGraphSchedule(
            schedule_id=index,
            assignments=item[2].assignments,
            route_id=item[2].route_id,
            obstacle_faces=item[2].obstacle_faces,
        )
        for index, item in enumerate(selected)
    )
    face_complete = not task.obstacles
    returned_all_candidates = enumeration_complete and len(selected) == len(ranked)
    return ScheduleProduction(
        schedules=schedules,
        total_schedule_count=len(ranked) if enumeration_complete else None,
        event_assignments_exhaustive=returned_all_candidates,
        obstacle_faces_exhaustive=face_complete,
        exhaustive=returned_all_candidates and face_complete,
    )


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
    dtype = np.dtype(base.Q.dtype)
    return NodeRows(
        C=np.zeros((T + 1, m_cap, nx), dtype=dtype),
        D=np.zeros((T + 1, m_cap, nu), dtype=dtype),
        lb=np.full((T + 1, m_cap), -np.inf, dtype=dtype),
        ub=np.full((T + 1, m_cap), np.inf, dtype=dtype),
        active=np.zeros((T + 1, m_cap), dtype=bool),
        schedule_id=np.asarray(schedule_id, dtype=np.int32),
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
    count += 3 * len(task.obstacles)
    return _capacity_bucket(count)


def _set_predicate_rows(
    rows: NodeRows,
    predicate: LinearPredicate,
    slot: int,
    stages: Iterable[int],
    inward_margin: float = 0.0,
) -> NodeRows:
    C = np.array(rows.C, copy=True)
    lb = np.array(rows.lb, copy=True)
    ub = np.array(rows.ub, copy=True)
    active = np.array(rows.active, copy=True)
    vectors = np.asarray(predicate.vectors, dtype=C.dtype)
    lower = np.asarray(predicate.lower, dtype=lb.dtype)
    upper = np.asarray(predicate.upper, dtype=ub.dtype)
    row_margin = inward_margin * np.linalg.norm(vectors, axis=1)
    lower = lower + row_margin
    upper = upper - row_margin
    if np.any(lower > upper):
        raise ValueError(
            f"predicate {predicate.name!r} is empty after certification tightening"
        )
    for stage in stages:
        destination = slice(slot, slot + predicate.row_count)
        C[stage, destination] = vectors
        lb[stage, destination] = lower
        ub[stage, destination] = upper
        active[stage, destination] = True
    return NodeRows(C, rows.D, lb, ub, active, rows.schedule_id)


def _combine_disjoint_rows(parts: Sequence[NodeRows], schedule_id: int) -> NodeRows:
    if not parts:
        raise ValueError("at least one row part is required")
    reference = parts[0]
    C = np.zeros_like(reference.C)
    D = np.zeros_like(reference.D)
    lb = np.full_like(reference.lb, -np.inf)
    ub = np.full_like(reference.ub, np.inf)
    active = np.zeros_like(reference.active)
    for part in parts:
        overlap = np.asarray(active & part.active)
        if np.any(overlap):
            raise ValueError("compiled row groups overlap in the fixed layout")
        mask = np.asarray(part.active, dtype=bool)
        C[mask] = np.asarray(part.C)[mask]
        D[mask] = np.asarray(part.D)[mask]
        lb[mask] = np.asarray(part.lb)[mask]
        ub[mask] = np.asarray(part.ub)[mask]
        active |= mask
    return NodeRows(C, D, lb, ub, active, np.asarray(schedule_id, dtype=np.int32))


@dataclass(frozen=True)
class _FixedRowLayout:
    capacity: int
    mandatory_rows: NodeRows
    row_keys: tuple[str, ...]
    event_slots: tuple[tuple[str, int], ...]
    until_slots: tuple[int, ...]
    obstacle_slot: int


def _validate_base_task_dimensions(base: BaseQP, task: EventGraphTask) -> None:
    if base.A.shape[0] != task.horizon:
        raise ValueError("base horizon and event-graph horizon do not match")
    if base.Q.shape[-1] != task.state_dim or base.R.shape[-1] != task.control_dim:
        raise ValueError("base dimensions and event-graph dimensions do not match")


def _build_fixed_row_layout(
    base: BaseQP,
    task: EventGraphTask,
    m_cap: int | None,
) -> _FixedRowLayout:
    _validate_base_task_dimensions(base, task)
    required = required_row_capacity(task)
    capacity = required if m_cap is None else m_cap
    if capacity < required:
        raise ValueError(f"m_cap {capacity} is smaller than required capacity {required}")

    mandatory = _empty_rows(base, capacity, -1)
    row_keys: list[str] = []
    slot = 0
    if task.control_limit:
        D = np.array(mandatory.D, copy=True)
        lb = np.array(mandatory.lb, copy=True)
        ub = np.array(mandatory.ub, copy=True)
        active = np.array(mandatory.active, copy=True)
        for index, limit in enumerate(task.control_limit):
            D[:-1, slot + index, index] = 1.0
            lb[:-1, slot + index] = -limit
            ub[:-1, slot + index] = limit
            active[:-1, slot + index] = True
            row_keys.append(f"control:{index}")
        mandatory = NodeRows(
            mandatory.C, D, lb, ub, active, mandatory.schedule_id
        )
        slot += task.control_dim
    if task.velocity_limit:
        C = np.array(mandatory.C, copy=True)
        lb = np.array(mandatory.lb, copy=True)
        ub = np.array(mandatory.ub, copy=True)
        active = np.array(mandatory.active, copy=True)
        for offset, (state_index, limit) in enumerate(
            zip(task.velocity_indices, task.velocity_limit)
        ):
            C[:, slot + offset, state_index] = 1.0
            lb[:, slot + offset] = -limit
            ub[:, slot + offset] = limit
            active[:, slot + offset] = True
            row_keys.append(f"velocity:{state_index}")
        mandatory = NodeRows(
            C, mandatory.D, lb, ub, active, mandatory.schedule_id
        )
        slot += len(task.velocity_indices)
    for predicate in task.always:
        mandatory = _set_predicate_rows(
            mandatory,
            predicate,
            slot,
            range(task.horizon + 1),
            task.certification_margin,
        )
        row_keys.extend(
            f"always:{predicate.name}:{row}" for row in range(predicate.row_count)
        )
        slot += predicate.row_count

    event_slots: list[tuple[str, int]] = []
    for event in task.events:
        width = max(predicate.row_count for predicate in event.alternatives)
        event_slots.append((event.name, slot))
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
    for obstacle in task.obstacles:
        row_keys.append(f"obstacle:{obstacle.name}:segment")
        row_keys.append(f"obstacle:{obstacle.name}:transition")
        row_keys.append(f"sampled-partition:{obstacle.name}")
    slot += 3 * len(task.obstacles)
    if slot > capacity:
        raise ValueError("internal row layout exceeds m_cap")
    row_keys.extend(f"unused:{index}" for index in range(slot, capacity))
    return _FixedRowLayout(
        capacity=capacity,
        mandatory_rows=mandatory,
        row_keys=tuple(row_keys),
        event_slots=tuple(event_slots),
        until_slots=tuple(until_slots),
        obstacle_slot=obstacle_slot,
    )


def _compile_event_choice(
    base: BaseQP,
    task: EventGraphTask,
    layout: _FixedRowLayout,
    assignment: EventAssignment,
    schedule_id: int,
) -> LogicRowChoice:
    events = _event_map(task)
    if assignment.event_name not in events:
        raise ValueError(f"assignment references unknown event {assignment.event_name!r}")
    event = events[assignment.event_name]
    if not event.window[0] <= assignment.witness <= event.window[1]:
        raise ValueError(f"event {event.name!r} witness is outside its window")
    if not 0 <= assignment.alternative < len(event.alternatives):
        raise ValueError(f"event {event.name!r} alternative is invalid")
    attached_until = tuple(
        (index, until)
        for index, until in enumerate(task.strong_until)
        if until.target_event == event.name
    )
    if any(assignment.witness < until.start for _, until in attached_until):
        raise ValueError(f"event {event.name!r} occurs before its strong-until start")

    event_slots = dict(layout.event_slots)
    predicate = event.alternatives[assignment.alternative]
    part = _empty_rows(base, layout.capacity, schedule_id)
    part = _set_predicate_rows(
        part,
        predicate,
        event_slots[event.name],
        range(assignment.witness, assignment.witness + event.dwell),
        task.certification_margin,
    )
    for until_index, until in attached_until:
        part = _set_predicate_rows(
            part,
            until.guard,
            layout.until_slots[until_index],
            range(until.start, assignment.witness),
            task.certification_margin,
        )
    return LogicRowChoice(
        group_name=f"event:{event.name}",
        choice_key=(assignment.witness, assignment.alternative),
        rows=part,
    )


def _compile_sampled_obstacle_choice(
    base: BaseQP,
    task: EventGraphTask,
    layout: _FixedRowLayout,
    assignment: ObstacleFaceAssignment,
    schedule_id: int,
) -> LogicRowChoice:
    obstacle_index_by_name = {
        obstacle.name: index for index, obstacle in enumerate(task.obstacles)
    }
    if assignment.obstacle_name not in obstacle_index_by_name:
        raise ValueError("obstacle literal references an unknown obstacle")
    if not 0 <= assignment.knot <= task.horizon:
        raise ValueError("obstacle literal knot is outside the horizon")
    try:
        face = ObstacleFace(assignment.face)
    except ValueError as error:
        raise ValueError("obstacle literal has an invalid face") from error

    obstacle_index = obstacle_index_by_name[assignment.obstacle_name]
    obstacle = task.obstacles[obstacle_index]
    center = np.asarray(obstacle.centers[assignment.knot], dtype=np.float64)
    half = (
        np.asarray(obstacle.half_extent, dtype=np.float64)
        + obstacle.margin
        + task.certification_margin
    )
    slot = layout.obstacle_slot + 3 * obstacle_index
    part = _empty_rows(base, layout.capacity, schedule_id)
    C = np.array(part.C, copy=True)
    lb = np.array(part.lb, copy=True)
    ub = np.array(part.ub, copy=True)
    active = np.array(part.active, copy=True)
    position_x, position_y = task.position_indices
    if face == ObstacleFace.LEFT:
        C[assignment.knot, slot, position_x] = 1.0
        ub[assignment.knot, slot] = center[0] - half[0]
    elif face == ObstacleFace.RIGHT:
        C[assignment.knot, slot, position_x] = 1.0
        lb[assignment.knot, slot] = center[0] + half[0]
    elif face == ObstacleFace.BELOW:
        C[assignment.knot, slot, position_y] = 1.0
        ub[assignment.knot, slot] = center[1] - half[1]
        C[assignment.knot, slot + 1, position_x] = 1.0
        lb[assignment.knot, slot + 1] = center[0] - half[0]
        C[assignment.knot, slot + 2, position_x] = 1.0
        ub[assignment.knot, slot + 2] = center[0] + half[0]
        active[assignment.knot, slot + 1:slot + 3] = True
    else:
        C[assignment.knot, slot, position_y] = 1.0
        lb[assignment.knot, slot] = center[1] + half[1]
        C[assignment.knot, slot + 1, position_x] = 1.0
        lb[assignment.knot, slot + 1] = center[0] - half[0]
        C[assignment.knot, slot + 2, position_x] = 1.0
        ub[assignment.knot, slot + 2] = center[0] + half[0]
        active[assignment.knot, slot + 1:slot + 3] = True
    active[assignment.knot, slot] = True
    part = NodeRows(C, part.D, lb, ub, active, part.schedule_id)
    return LogicRowChoice(
        group_name=f"obstacle:{obstacle.name}:{assignment.knot}",
        choice_key=(int(face),),
        rows=part,
    )


def compile_witness_probe_basis(
    base: BaseQP,
    task: EventGraphTask,
    *,
    m_cap: int | None = None,
) -> WitnessProbeBasis:
    """Compile all exact sampled-time literals without enumerating leaves."""
    layout = _build_fixed_row_layout(base, task, m_cap)
    event_by_name = _event_map(task)
    event_order = _topological_event_order(task)
    groups = tuple(
        tuple(
            _compile_event_choice(base, task, layout, option, -1)
            for option in _event_options(task, event_by_name[event_name])
        )
        for event_name in event_order
    )
    obstacle_group_keys = tuple(
        (obstacle.name, knot)
        for obstacle in task.obstacles
        for knot in range(task.horizon + 1)
    )
    obstacle_groups = tuple(
        tuple(
            _compile_sampled_obstacle_choice(
                base,
                task,
                layout,
                ObstacleFaceAssignment(obstacle_name, knot, int(face)),
                -1,
            )
            for face in ObstacleFace
        )
        for obstacle_name, knot in obstacle_group_keys
    )
    return WitnessProbeBasis(
        event_order=event_order,
        mandatory_rows=layout.mandatory_rows,
        event_groups=groups,
        obstacle_group_keys=obstacle_group_keys,
        obstacle_groups=obstacle_groups,
        row_keys=layout.row_keys,
        m_cap=layout.capacity,
    )


def compile_witness_probe(
    task: EventGraphTask,
    basis: WitnessProbeBasis,
    assignments: Sequence[EventAssignment],
    obstacle_assignments: Sequence[ObstacleFaceAssignment] = (),
    *,
    probe_id: int,
) -> CompiledWitnessProbe:
    """Compile a relaxation containing mandatory rows and fixed event literals."""
    assignments = tuple(assignments)
    names = tuple(assignment.event_name for assignment in assignments)
    if len(set(names)) != len(names):
        raise ValueError("a witness probe may assign an event at most once")
    if any(name not in basis.event_order for name in names):
        raise ValueError("witness probe references an unknown event")
    if not _prefix_can_complete(task, basis.event_order, assignments):
        raise ValueError("witness probe cannot be completed under precedence")

    obstacle_assignments = tuple(obstacle_assignments)
    obstacle_keys = tuple(
        (assignment.obstacle_name, assignment.knot)
        for assignment in obstacle_assignments
    )
    if len(set(obstacle_keys)) != len(obstacle_keys):
        raise ValueError("an obstacle probe may assign a knot group at most once")
    if any(key not in basis.obstacle_group_keys for key in obstacle_keys):
        raise ValueError("obstacle probe references an unknown knot group")

    selected: list[NodeRows] = [basis.mandatory_rows]
    group_by_name = dict(zip(basis.event_order, basis.event_groups))
    for assignment in assignments:
        key = (assignment.witness, assignment.alternative)
        matches = tuple(
            choice
            for choice in group_by_name[assignment.event_name]
            if choice.choice_key == key
        )
        if len(matches) != 1:
            raise ValueError(
                f"invalid literal for event {assignment.event_name!r}: {key}"
            )
        selected.append(matches[0].rows)
    obstacle_group_by_key = dict(
        zip(basis.obstacle_group_keys, basis.obstacle_groups)
    )
    for assignment in obstacle_assignments:
        key = (assignment.obstacle_name, assignment.knot)
        matches = tuple(
            choice
            for choice in obstacle_group_by_key[key]
            if choice.choice_key == (assignment.face,)
        )
        if len(matches) != 1:
            raise ValueError(
                f"invalid obstacle literal for {assignment.obstacle_name!r} "
                f"at knot {assignment.knot}: {assignment.face}"
            )
        selected.append(matches[0].rows)
    rows = _combine_disjoint_rows(selected, probe_id)
    return CompiledWitnessProbe(
        probe_id,
        assignments,
        obstacle_assignments,
        rows,
    )


def compile_witness_probes(
    task: EventGraphTask,
    basis: WitnessProbeBasis,
    assignments: Iterable[Sequence[EventAssignment]],
) -> tuple[CompiledWitnessProbe, ...]:
    return tuple(
        compile_witness_probe(task, basis, item, probe_id=index)
        for index, item in enumerate(assignments)
    )


def compile_schedule(
    base: BaseQP,
    task: EventGraphTask,
    schedule: EventGraphSchedule,
    *,
    m_cap: int | None = None,
) -> CompiledSchedule:
    """Compile one convex candidate with a certified obstacle corridor.

    Continuous obstacle rows require exact zero-order-hold planar double-integrator
    dynamics, bounded acceleration, and the piecewise-linear obstacle motion declared
    by :class:`MovingBoxObstacle`. Unsupported obstacle models fail closed here; every
    returned trajectory must still pass :func:`validate_trajectory`.
    """
    _validate_base_task_dimensions(base, task)
    if task.obstacles and (
        not task.control_limit
        or not _double_integrator_dynamics_supported(task, base, tolerance=1e-10)
    ):
        raise ValueError(
            "continuous obstacle compilation requires bounded exact "
            "double-integrator dynamics"
        )
    assignments = schedule.assignment_map()
    if (
        len(schedule.assignments) != len(task.events)
        or len(assignments) != len(schedule.assignments)
        or set(assignments) != {event.name for event in task.events}
    ):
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

    layout = _build_fixed_row_layout(base, task, m_cap)
    capacity = layout.capacity
    mandatory = layout.mandatory_rows
    row_keys = list(layout.row_keys)
    group_choices: list[LogicRowChoice] = []
    for event in task.events:
        assignment = assignments[event.name]
        group_choices.append(
            _compile_event_choice(base, task, layout, assignment, schedule.schedule_id)
        )

    if task.obstacles:
        part = _empty_rows(base, capacity, schedule.schedule_id)
        C = np.array(part.C, copy=True)
        lb = np.array(part.lb, copy=True)
        ub = np.array(part.ub, copy=True)
        active = np.array(part.active, copy=True)
        position_x, position_y = task.position_indices
        inter_sample_padding = np.zeros(2, dtype=np.float64)
        if task.control_limit and _double_integrator_dynamics_supported(
            task, base, tolerance=1e-10
        ):
            # Endpoints tightened by this amount cover the quadratic segment bow.
            inter_sample_padding = (
                0.125
                * task.dt
                * task.dt
                * np.asarray(task.control_limit, dtype=np.float64)
            )

        def set_face_row(
            stage: int,
            destination: int,
            face: ObstacleFace,
            centers: np.ndarray,
            half: np.ndarray,
        ) -> None:
            if face == ObstacleFace.LEFT:
                C[stage, destination, position_x] = 1.0
                ub[stage, destination] = (
                    centers[stage, 0] - half[0] - inter_sample_padding[0]
                )
            elif face == ObstacleFace.RIGHT:
                C[stage, destination, position_x] = 1.0
                lb[stage, destination] = (
                    centers[stage, 0] + half[0] + inter_sample_padding[0]
                )
            elif face == ObstacleFace.BELOW:
                C[stage, destination, position_y] = 1.0
                ub[stage, destination] = (
                    centers[stage, 1] - half[1] - inter_sample_padding[1]
                )
            else:
                C[stage, destination, position_y] = 1.0
                lb[stage, destination] = (
                    centers[stage, 1] + half[1] + inter_sample_padding[1]
                )
            active[stage, destination] = True

        for obstacle_index, obstacle in enumerate(task.obstacles):
            half = (
                np.asarray(obstacle.half_extent, dtype=np.float64)
                + obstacle.margin
                + task.certification_margin
            )
            centers = np.asarray(obstacle.centers, dtype=np.float64)
            segment_slot = layout.obstacle_slot + 3 * obstacle_index
            transition_slot = segment_slot + 1
            for stage, face_value in enumerate(schedule.obstacle_faces[obstacle_index]):
                face = ObstacleFace(face_value)
                set_face_row(stage, segment_slot, face, centers, half)
                if stage > 0:
                    previous_face = ObstacleFace(
                        schedule.obstacle_faces[obstacle_index][stage - 1]
                    )
                    if previous_face != face:
                        set_face_row(
                            stage,
                            transition_slot,
                            previous_face,
                            centers,
                            half,
                        )
        part = NodeRows(C, part.D, lb, ub, active, part.schedule_id)
        flat_faces = tuple(face for obstacle in schedule.obstacle_faces for face in obstacle)
        group_choices.append(
            LogicRowChoice(
                group_name="obstacle-route",
                choice_key=flat_faces,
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
    if scaling is None:
        sx = su = row_scale = None
    else:
        sx = np.asarray(scaling.Sx)
        su = np.asarray(scaling.Su)
        row_scale = np.asarray(scaling.row_scale)

    def full_grams(rows: Sequence[NodeRows]) -> np.ndarray:
        active = np.stack(
            [np.asarray(item.active, dtype=bool) for item in rows]
        )
        C = np.stack([np.asarray(item.C) for item in rows])
        D = np.stack([np.asarray(item.D) for item in rows])
        if scaling is not None:
            assert sx is not None and su is not None and row_scale is not None
            C = C * sx[None, None, None, :] * row_scale[None, ..., None]
            D = D * su[None, None, None, :] * row_scale[None, ..., None]
        C = np.where(active[..., None], C, 0.0)
        D = np.where(active[..., None], D, 0.0)
        full = np.concatenate((C, D), axis=-1)
        return np.einsum("btmi,btmj->btij", full, full)

    mandatory = compiled[0].mandatory_rows
    alternatives: dict[str, dict[tuple[object, ...], NodeRows]] = {}
    for item in compiled:
        for choice in item.group_choices:
            group = alternatives.setdefault(choice.group_name, {})
            if choice.choice_key not in group:
                group[choice.choice_key] = choice.rows
    full_metric = full_grams((mandatory,))[0]
    for group in alternatives.values():
        grams = full_grams(tuple(group.values()))
        diagonal = np.diagonal(grams, axis1=-2, axis2=-1)
        radius = np.sum(np.abs(grams), axis=-1) - np.abs(diagonal)
        envelope_diagonal = np.max(diagonal + radius, axis=0)
        full_metric += envelope_diagonal[..., :, None] * np.eye(
            full_metric.shape[-1], dtype=full_metric.dtype
        )
    grams = full_grams(tuple(item.rows for item in compiled))
    difference = full_metric[None, ...] - grams
    difference = 0.5 * (difference + np.swapaxes(difference, -1, -2))
    minimum = np.linalg.eigvalsh(difference)[..., 0]
    stage_worst = np.min(minimum, axis=0)
    invalid_stages = np.flatnonzero(stage_worst < -psd_tol)
    if invalid_stages.size:
        stage = int(invalid_stages[0])
        raise RuntimeError(
            "logic-group envelope failed PSD coverage before repair: "
            f"stage={stage} lambda_min={stage_worst[stage]:.3e}"
        )
    full_metric = 0.5 * (full_metric + np.swapaxes(full_metric, -1, -2))
    spectral_scale = np.maximum(
        np.linalg.norm(full_metric, ord=2, axis=(-2, -1)), 1.0
    )
    delta = np.maximum(0.0, -stage_worst) + 1e-10 * spectral_scale
    margin_eye = np.broadcast_to(
        np.eye(full_metric.shape[-1], dtype=full_metric.dtype),
        full_metric.shape,
    ).copy()
    nx = mandatory.C.shape[-1]
    margin_eye[-1, nx:, :] = 0.0
    margin_eye[-1, :, nx:] = 0.0
    full_metric += delta[:, None, None] * margin_eye

    repaired_difference = full_metric[None, ...] - grams
    repaired_difference = 0.5 * (
        repaired_difference + np.swapaxes(repaired_difference, -1, -2)
    )
    repaired_minimum = np.linalg.eigvalsh(repaired_difference)[..., 0]
    worst_flat = int(np.argmin(repaired_minimum))
    node_index, stage = np.unravel_index(worst_flat, repaired_minimum.shape)
    if repaired_minimum[node_index, stage] < -psd_tol:
        raise RuntimeError(
            "logic-group envelope failed PSD coverage after repair: "
            f"schedule={compiled[node_index].schedule.schedule_id} stage={stage} "
            f"lambda_min={repaired_minimum[node_index, stage]:.3e}"
        )
    return MetricBlocks(
        Exx=full_metric[:, :nx, :nx],
        Euu=full_metric[:, nx:, nx:],
        Exu=full_metric[:, :nx, nx:],
    )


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
                if witness < until.start:
                    valid = False
                    break
                if witness == until.start:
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
    if not order:
        return FormulaEvaluation(True, robustness, (), "")
    best: tuple[EventAssignment, ...] | None = None
    best_margin = -np.inf

    def visit(
        chosen: tuple[EventAssignment, ...],
        margin: float,
    ) -> None:
        nonlocal best, best_margin
        depth = len(chosen)
        if depth == len(order):
            if margin > best_margin:
                best = chosen
                best_margin = margin
            return
        name = order[depth]
        for assignment, option_margin in options[name]:
            extended = chosen + (assignment,)
            if not _prefix_can_complete(task, order, extended):
                continue
            visit(extended, min(margin, option_margin))

    visit((), np.inf)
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
            certified_clearance = clearance - np.sqrt(2.0) * tolerance
            if not segment_valid:
                certified_clearance = min(certified_clearance, -tolerance)
            minimum = min(minimum, certified_clearance)
            valid = valid and segment_valid
    return valid, float(minimum)


def validate_sampled_obstacles(
    task: EventGraphTask,
    state: np.ndarray,
    *,
    tolerance: float = 1e-6,
) -> tuple[bool, float]:
    """Validate the exact knot-wise AABB outside-set semantics."""
    if not task.obstacles:
        return True, np.inf
    position = np.asarray(state, dtype=np.float64)[:, list(task.position_indices)]
    minimum = np.inf
    valid = True
    for obstacle in task.obstacles:
        centers = np.asarray(obstacle.centers, dtype=np.float64)
        half = np.asarray(obstacle.half_extent, dtype=np.float64) + obstacle.margin
        clearances = np.asarray(
            [
                _point_box_signed_clearance(point, half)
                for point in position - centers
            ],
            dtype=np.float64,
        )
        minimum = min(minimum, float(np.min(clearances)))
        valid = valid and bool(np.all(clearances >= -tolerance))
    return valid, float(minimum)


def _double_integrator_dynamics_supported(
    task: EventGraphTask,
    base: BaseQP,
    tolerance: float,
) -> bool:
    if task.state_dim != 4 or task.control_dim != 2:
        return False
    px, py = task.position_indices
    vx, vy = task.velocity_indices
    expected_A = np.eye(4, dtype=np.float64)
    expected_A[px, vx] = task.dt
    expected_A[py, vy] = task.dt
    expected_B = np.zeros((4, 2), dtype=np.float64)
    expected_B[px, 0] = 0.5 * task.dt * task.dt
    expected_B[py, 1] = 0.5 * task.dt * task.dt
    expected_B[vx, 0] = task.dt
    expected_B[vy, 1] = task.dt
    return bool(
        np.allclose(np.asarray(base.A), expected_A[None], atol=tolerance, rtol=0.0)
        and np.allclose(np.asarray(base.B), expected_B[None], atol=tolerance, rtol=0.0)
        and np.allclose(np.asarray(base.c[1:]), 0.0, atol=tolerance, rtol=0.0)
    )


def validate_trajectory(
    task: EventGraphTask,
    state: np.ndarray,
    control: np.ndarray,
    base: BaseQP,
    *,
    tolerance: float = 1e-6,
    require_continuous_obstacles: bool = True,
) -> TrajectoryValidation:
    state = np.asarray(state, dtype=np.float64)
    control = np.asarray(control, dtype=np.float64)
    if control.shape == (task.horizon + 1, task.control_dim):
        stage_control = control[:-1]
    elif control.shape == (task.horizon, task.control_dim):
        stage_control = control
    else:
        stage_control = np.full((task.horizon, task.control_dim), np.nan)
    state_shape_valid = state.shape == (task.horizon + 1, task.state_dim)
    finite = state_shape_valid and np.all(np.isfinite(state)) and np.all(np.isfinite(stage_control))
    dynamics_valid = False
    bounds_valid = False
    if finite:
        predicted = (
            np.einsum("tij,tj->ti", np.asarray(base.A), state[:-1])
            + np.einsum("tij,tj->ti", np.asarray(base.B), stage_control)
            + np.asarray(base.c[1:])
        )
        dynamics_valid = bool(
            np.max(np.abs(state[0] - np.asarray(base.c[0]))) <= tolerance
            and np.max(np.abs(state[1:] - predicted)) <= tolerance
        )
        bounds_valid = True
        if task.control_limit:
            bounds_valid = bounds_valid and bool(
                np.all(
                    np.abs(stage_control)
                    <= np.asarray(task.control_limit)[None, :] + tolerance
                )
            )
        if task.velocity_limit:
            bounds_valid = bounds_valid and bool(
                np.all(
                    np.abs(state[:, list(task.velocity_indices)])
                    <= np.asarray(task.velocity_limit)[None, :] + tolerance
                )
            )
    formula = evaluate_formula(task, state, tolerance=tolerance)
    if finite:
        sampled_obstacle_valid, sampled_clearance = validate_sampled_obstacles(
            task,
            state,
            tolerance=tolerance,
        )
    else:
        sampled_obstacle_valid = not task.obstacles
        sampled_clearance = np.inf if sampled_obstacle_valid else np.nan
    continuous_model_valid = _double_integrator_dynamics_supported(task, base, tolerance)
    if continuous_model_valid and finite:
        continuous_obstacle_valid, clearance = validate_continuous_obstacles(
            task, state, tolerance=tolerance
        )
    else:
        continuous_obstacle_valid = not task.obstacles
        clearance = np.inf if continuous_obstacle_valid else np.nan
    obstacle_valid = (
        continuous_obstacle_valid
        if require_continuous_obstacles
        else sampled_obstacle_valid
    )
    reasons: list[str] = []
    if not dynamics_valid:
        reasons.append("discrete dynamics")
    if not bounds_valid:
        reasons.append("state/control bounds")
    if not formula.valid:
        reasons.append(formula.reason)
    if task.obstacles and require_continuous_obstacles and not continuous_model_valid:
        reasons.append("unsupported continuous dynamics model")
    if not obstacle_valid:
        reasons.append(
            "continuous obstacle clearance"
            if require_continuous_obstacles
            else "sampled obstacle clearance"
        )
    return TrajectoryValidation(
        valid=dynamics_valid and bounds_valid and formula.valid and obstacle_valid,
        dynamics_valid=dynamics_valid,
        bounds_valid=bounds_valid,
        formula_valid=formula.valid,
        obstacle_valid=obstacle_valid,
        sampled_obstacle_valid=sampled_obstacle_valid,
        continuous_obstacle_valid=continuous_obstacle_valid,
        minimum_stl_robustness=formula.robustness,
        certified_obstacle_clearance_lower_bound=(
            clearance if require_continuous_obstacles else sampled_clearance
        ),
        reasons=tuple(reasons),
    )
