from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .maps_rss import BaseQP
from .stl_event_graph import (
    EventAssignment,
    EventGraphTask,
    LinearPredicate,
    ObstacleFace,
    ObstacleFaceAssignment,
    Precedence,
    TemporalEvent,
    _event_map,
    _event_options,
    _double_integrator_dynamics_supported,
    _topological_event_order,
)


TheoryLiteral = EventAssignment | ObstacleFaceAssignment


def _exact_double_integrator_dynamics_supported(
    task: EventGraphTask,
    base: BaseQP,
) -> bool:
    """Recognize the model exactly before applying domain-deleting shortcuts."""
    return _double_integrator_dynamics_supported(task, base, tolerance=0.0)


def _outward_affine_interval(
    coefficients: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    offset: float = 0.0,
) -> tuple[float, float]:
    """Enclose an affine form using directed one-ulp rounding per operation."""
    result_lower = float(offset)
    result_upper = float(offset)
    with np.errstate(over="ignore", invalid="ignore"):
        for coefficient, item_lower, item_upper in zip(
            np.asarray(coefficients, dtype=np.float64),
            np.asarray(lower, dtype=np.float64),
            np.asarray(upper, dtype=np.float64),
        ):
            coefficient = float(coefficient)
            if coefficient == 0.0:
                continue
            if coefficient > 0.0:
                term_lower = coefficient * float(item_lower)
                term_upper = coefficient * float(item_upper)
            else:
                term_lower = coefficient * float(item_upper)
                term_upper = coefficient * float(item_lower)
            term_lower = float(np.nextafter(term_lower, -np.inf))
            term_upper = float(np.nextafter(term_upper, np.inf))
            result_lower = float(
                np.nextafter(result_lower + term_lower, -np.inf)
            )
            result_upper = float(
                np.nextafter(result_upper + term_upper, np.inf)
            )
    if np.isnan(result_lower) or np.isnan(result_upper):
        return -np.inf, np.inf
    return result_lower, result_upper


def _outward_nonnegative_dot(
    coefficients: np.ndarray,
    magnitudes: np.ndarray,
) -> float:
    zeros = np.zeros_like(np.asarray(magnitudes, dtype=np.float64))
    _, upper = _outward_affine_interval(
        np.abs(np.asarray(coefficients, dtype=np.float64)),
        zeros,
        np.asarray(magnitudes, dtype=np.float64),
    )
    return upper


@dataclass(frozen=True)
class EdgeSupport:
    before_index: int
    after_index: int
    before_to_after: tuple[int, ...]
    after_to_before: tuple[int, ...]


@dataclass(frozen=True)
class EventDomainModel:
    event_order: tuple[str, ...]
    event_group_count: int
    group_names: tuple[str, ...]
    options: tuple[tuple[TheoryLiteral, ...], ...]
    full_masks: tuple[int, ...]
    incoming_edges: tuple[tuple[int, ...], ...]
    edges: tuple[EdgeSupport, ...]
    event_reachability_edges: int = 0
    event_reachability_incompatibilities: int = 0


@dataclass(frozen=True)
class PartialAssignment:
    """Allowed event literals, aligned with ``EventDomainModel.event_order``."""

    allowed_masks: tuple[int, ...]


@dataclass(frozen=True)
class DomainProbe:
    event_index: int
    keep_mask: int


@dataclass(frozen=True)
class DomainPropagation:
    state: PartialAssignment
    conflict: bool
    removed: tuple[tuple[int, int], ...]


def _support_for_edge(
    before_index: int,
    after_index: int,
    before_options: tuple[EventAssignment, ...],
    after_options: tuple[EventAssignment, ...],
    before_event: TemporalEvent,
    edge: Precedence,
) -> EdgeSupport:
    before_to_after: list[int] = []
    for before in before_options:
        required = before.witness + before_event.dwell + edge.min_gap
        mask = 0
        for after_option_index, after in enumerate(after_options):
            if after.witness >= required:
                mask |= 1 << after_option_index
        before_to_after.append(mask)

    after_to_before: list[int] = []
    for after in after_options:
        mask = 0
        for before_option_index, before in enumerate(before_options):
            required = before.witness + before_event.dwell + edge.min_gap
            if after.witness >= required:
                mask |= 1 << before_option_index
        after_to_before.append(mask)
    return EdgeSupport(
        before_index=before_index,
        after_index=after_index,
        before_to_after=tuple(before_to_after),
        after_to_before=tuple(after_to_before),
    )


def _obstacle_cell_bounds(
    task: EventGraphTask,
    assignment: ObstacleFaceAssignment,
) -> tuple[np.ndarray, np.ndarray]:
    obstacle = next(
        item for item in task.obstacles if item.name == assignment.obstacle_name
    )
    center = np.asarray(obstacle.centers[assignment.knot], dtype=np.float64)
    half = (
        np.asarray(obstacle.half_extent, dtype=np.float64)
        + obstacle.margin
        + task.certification_margin
    )
    lower = np.full(2, -np.inf, dtype=np.float64)
    upper = np.full(2, np.inf, dtype=np.float64)
    face = ObstacleFace(assignment.face)
    if face == ObstacleFace.LEFT:
        upper[0] = center[0] - half[0]
    elif face == ObstacleFace.RIGHT:
        lower[0] = center[0] + half[0]
    elif face == ObstacleFace.BELOW:
        lower[0] = center[0] - half[0]
        upper[0] = center[0] + half[0]
        upper[1] = center[1] - half[1]
    else:
        lower[0] = center[0] - half[0]
        upper[0] = center[0] + half[0]
        lower[1] = center[1] + half[1]
    return lower, upper


def _obstacle_pair_support(
    task: EventGraphTask,
    before_index: int,
    after_index: int,
    before_options: tuple[TheoryLiteral, ...],
    after_options: tuple[TheoryLiteral, ...],
    maximum_displacement: np.ndarray,
) -> EdgeSupport:
    forward: list[int] = []
    for before in before_options:
        assert isinstance(before, ObstacleFaceAssignment)
        before_lower, before_upper = _obstacle_cell_bounds(task, before)
        mask = 0
        for option_index, after in enumerate(after_options):
            assert isinstance(after, ObstacleFaceAssignment)
            after_lower, after_upper = _obstacle_cell_bounds(task, after)
            with np.errstate(over="ignore", invalid="ignore"):
                forward_gap = np.nextafter(
                    after_lower - before_upper,
                    -np.inf,
                )
                reverse_gap = np.nextafter(
                    before_lower - after_upper,
                    -np.inf,
                )
            gap = np.maximum(
                np.maximum(
                    np.nan_to_num(
                        forward_gap,
                        nan=-np.inf,
                        posinf=np.inf,
                        neginf=-np.inf,
                    ),
                    np.nan_to_num(
                        reverse_gap,
                        nan=-np.inf,
                        posinf=np.inf,
                        neginf=-np.inf,
                    ),
                ),
                0.0,
            )
            scale = max(
                1.0,
                float(np.max(np.abs(gap))),
                float(np.max(maximum_displacement)),
            )
            margin = 64.0 * np.finfo(np.float64).eps * scale
            if np.all(gap <= maximum_displacement + margin):
                mask |= 1 << option_index
        forward.append(mask)
    reverse: list[int] = []
    for after_option_index in range(len(after_options)):
        mask = 0
        for before_option_index, support in enumerate(forward):
            if support & (1 << after_option_index):
                mask |= 1 << before_option_index
        reverse.append(mask)
    return EdgeSupport(
        before_index=before_index,
        after_index=after_index,
        before_to_after=tuple(forward),
        after_to_before=tuple(reverse),
    )


def _intersect_state_predicate_box(
    predicate: LinearPredicate,
    lower: np.ndarray,
    upper: np.ndarray,
    inward_margin: float,
) -> bool:
    if not _predicate_intersects_box(
        predicate,
        lower[None],
        upper[None],
        inward_margin,
    ):
        return False
    boxed_lower = lower[None].copy()
    boxed_upper = upper[None].copy()
    _axis_aligned_predicate_bounds(
        predicate,
        boxed_lower,
        boxed_upper,
        inward_margin,
    )
    lower[:] = boxed_lower[0]
    upper[:] = boxed_upper[0]
    return bool(np.all(lower <= upper))


def _clip_mandatory_state_bounds(
    task: EventGraphTask,
    lower: np.ndarray,
    upper: np.ndarray,
) -> bool:
    if task.velocity_limit:
        velocity_limit = np.asarray(task.velocity_limit, dtype=np.float64)
        velocity_indices = list(task.velocity_indices)
        lower[velocity_indices] = np.maximum(
            lower[velocity_indices],
            -velocity_limit,
        )
        upper[velocity_indices] = np.minimum(
            upper[velocity_indices],
            velocity_limit,
        )
    for predicate in task.always:
        if not _intersect_state_predicate_box(
            predicate,
            lower,
            upper,
            task.certification_margin,
        ):
            return False
    return bool(np.all(lower <= upper))


def _propagate_state_box(
    dynamics: np.ndarray,
    controls: np.ndarray,
    offsets: np.ndarray,
    task: EventGraphTask,
    knot: int,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    control_limit = np.asarray(task.control_limit, dtype=np.float64)
    control_lower = -control_limit
    control_upper = control_limit
    input_lower = np.concatenate((lower, control_lower))
    input_upper = np.concatenate((upper, control_upper))
    stage_dynamics = dynamics[knot]
    stage_controls = controls[knot]
    offset = offsets[knot + 1]
    next_lower = np.empty_like(lower)
    next_upper = np.empty_like(upper)
    for state_index in range(task.state_dim):
        coefficients = np.concatenate(
            (
                stage_dynamics[state_index],
                stage_controls[state_index],
            )
        )
        next_lower[state_index], next_upper[state_index] = (
            _outward_affine_interval(
                coefficients,
                input_lower,
                input_upper,
                float(offset[state_index]),
            )
        )
    return next_lower, next_upper


def _event_option_pair_reachable(
    task: EventGraphTask,
    dynamics: np.ndarray,
    controls: np.ndarray,
    offsets: np.ndarray,
    first: EventAssignment,
    second: EventAssignment,
) -> bool:
    """Return False only when interval reachability proves incompatibility."""
    event_by_name = _event_map(task)
    first_event = event_by_name[first.event_name]
    second_event = event_by_name[second.event_name]
    first_predicate = first_event.alternatives[first.alternative]
    second_predicate = second_event.alternatives[second.alternative]
    first_interval = (
        first.witness,
        first.witness + first_event.dwell - 1,
    )
    second_interval = (
        second.witness,
        second.witness + second_event.dwell - 1,
    )

    if first_interval[1] < second_interval[0]:
        early_predicate = first_predicate
        early_end = first_interval[1]
        late_event = second_event
        late_predicate = second_predicate
        late_start = second_interval[0]
    elif second_interval[1] < first_interval[0]:
        early_predicate = second_predicate
        early_end = second_interval[1]
        late_event = first_event
        late_predicate = first_predicate
        late_start = first_interval[0]
    else:
        lower = np.full(task.state_dim, -np.inf, dtype=np.float64)
        upper = np.full(task.state_dim, np.inf, dtype=np.float64)
        if not _intersect_state_predicate_box(
            first_predicate,
            lower,
            upper,
            task.certification_margin,
        ):
            return False
        return _intersect_state_predicate_box(
            second_predicate,
            lower,
            upper,
            task.certification_margin,
        )

    if not task.control_limit:
        return True
    lower = np.full(task.state_dim, -np.inf, dtype=np.float64)
    upper = np.full(task.state_dim, np.inf, dtype=np.float64)
    if not _intersect_state_predicate_box(
        early_predicate,
        lower,
        upper,
        task.certification_margin,
    ):
        return False
    if not _clip_mandatory_state_bounds(task, lower, upper):
        return False

    for knot in range(early_end, late_start):
        lower, upper = _propagate_state_box(
            dynamics,
            controls,
            offsets,
            task,
            knot,
            lower,
            upper,
        )
        if not _clip_mandatory_state_bounds(task, lower, upper):
            return False

    for dwell_offset in range(late_event.dwell):
        if not _intersect_state_predicate_box(
            late_predicate,
            lower,
            upper,
            task.certification_margin,
        ):
            return False
        if dwell_offset + 1 == late_event.dwell:
            break
        knot = late_start + dwell_offset
        lower, upper = _propagate_state_box(
            dynamics,
            controls,
            offsets,
            task,
            knot,
            lower,
            upper,
        )
        if not _clip_mandatory_state_bounds(task, lower, upper):
            return False
    return True


def _event_reachability_support(
    task: EventGraphTask,
    dynamics: np.ndarray,
    controls: np.ndarray,
    offsets: np.ndarray,
    before_index: int,
    after_index: int,
    before_options: tuple[TheoryLiteral, ...],
    after_options: tuple[TheoryLiteral, ...],
) -> tuple[EdgeSupport, int]:
    forward: list[int] = []
    incompatibilities = 0
    for before in before_options:
        assert isinstance(before, EventAssignment)
        mask = 0
        for option_index, after in enumerate(after_options):
            assert isinstance(after, EventAssignment)
            if _event_option_pair_reachable(
                task,
                dynamics,
                controls,
                offsets,
                before,
                after,
            ):
                mask |= 1 << option_index
            else:
                incompatibilities += 1
        forward.append(mask)
    reverse: list[int] = []
    for after_option_index in range(len(after_options)):
        mask = 0
        for before_option_index, support in enumerate(forward):
            if support & (1 << after_option_index):
                mask |= 1 << before_option_index
        reverse.append(mask)
    return (
        EdgeSupport(
            before_index=before_index,
            after_index=after_index,
            before_to_after=tuple(forward),
            after_to_before=tuple(reverse),
        ),
        incompatibilities,
    )


def build_event_domain_model(
    task: EventGraphTask,
    *,
    base: BaseQP | None = None,
    event_reachability: bool = False,
) -> EventDomainModel:
    """Build exact event and sampled-obstacle literal domains for a task."""
    event_order = _topological_event_order(task)
    event_by_name = _event_map(task)
    event_options = tuple(
        _event_options(task, event_by_name[event_name])
        for event_name in event_order
    )
    obstacle_group_names = tuple(
        f"obstacle:{obstacle.name}:{knot}"
        for obstacle in task.obstacles
        for knot in range(task.horizon + 1)
    )
    obstacle_options = tuple(
        tuple(
            ObstacleFaceAssignment(obstacle.name, knot, int(face))
            for face in ObstacleFace
        )
        for obstacle in task.obstacles
        for knot in range(task.horizon + 1)
    )
    options: tuple[tuple[TheoryLiteral, ...], ...] = (
        tuple(event_options) + tuple(obstacle_options)
    )
    full_masks = tuple((1 << len(items)) - 1 for items in options)
    index_by_name = {name: index for index, name in enumerate(event_order)}

    supports: list[EdgeSupport] = []
    incoming: list[list[int]] = [[] for _ in options]
    for edge in task.precedence:
        before_index = index_by_name[edge.before]
        after_index = index_by_name[edge.after]
        support = _support_for_edge(
            before_index,
            after_index,
            options[before_index],
            options[after_index],
            event_by_name[edge.before],
            edge,
        )
        incoming[after_index].append(len(supports))
        supports.append(support)

    event_group_count = len(event_order)
    event_reachability_edges = 0
    event_reachability_incompatibilities = 0
    if base is not None and event_reachability:
        dynamics = np.asarray(base.A, dtype=np.float64)
        controls = np.asarray(base.B, dtype=np.float64)
        offsets = np.asarray(base.c, dtype=np.float64)
        for before_index in range(event_group_count):
            for after_index in range(before_index + 1, event_group_count):
                support, incompatibilities = _event_reachability_support(
                    task,
                    dynamics,
                    controls,
                    offsets,
                    before_index,
                    after_index,
                    options[before_index],
                    options[after_index],
                )
                if incompatibilities:
                    # These edges participate in arc consistency only. Adding
                    # them to incoming_edges would invalidate the precedence-
                    # specific greedy completion check.
                    supports.append(support)
                    event_reachability_edges += 1
                    event_reachability_incompatibilities += incompatibilities

    knots = task.horizon + 1
    zero_displacement = np.zeros(2, dtype=np.float64)
    for first_obstacle in range(len(task.obstacles)):
        for second_obstacle in range(first_obstacle + 1, len(task.obstacles)):
            for knot in range(knots):
                before_index = event_group_count + first_obstacle * knots + knot
                after_index = event_group_count + second_obstacle * knots + knot
                support = _obstacle_pair_support(
                    task,
                    before_index,
                    after_index,
                    options[before_index],
                    options[after_index],
                    zero_displacement,
                )
                incoming[after_index].append(len(supports))
                supports.append(support)

    if (
        base is not None
        and task.obstacles
        and task.control_limit
        and task.velocity_limit
        and _exact_double_integrator_dynamics_supported(task, base)
    ):
        dynamics = np.asarray(base.A, dtype=np.float64)
        controls = np.asarray(base.B, dtype=np.float64)
        velocity_limit = np.asarray(task.velocity_limit, dtype=np.float64)
        control_limit = np.asarray(task.control_limit, dtype=np.float64)
        maximum_displacement = np.empty(2, dtype=np.float64)
        for axis, (position_index, velocity_index) in enumerate(
            zip(task.position_indices, task.velocity_indices)
        ):
            coefficients = np.concatenate(
                (
                    np.asarray(
                        [dynamics[0, position_index, velocity_index]],
                        dtype=np.float64,
                    ),
                    controls[0, position_index],
                )
            )
            magnitudes = np.concatenate(
                (
                    np.asarray([velocity_limit[axis]], dtype=np.float64),
                    control_limit,
                )
            )
            maximum_displacement[axis] = _outward_nonnegative_dot(
                coefficients,
                magnitudes,
            )
        for obstacle_index in range(len(task.obstacles)):
            for knot in range(task.horizon):
                before_index = event_group_count + obstacle_index * knots + knot
                after_index = before_index + 1
                support = _obstacle_pair_support(
                    task,
                    before_index,
                    after_index,
                    options[before_index],
                    options[after_index],
                    maximum_displacement,
                )
                incoming[after_index].append(len(supports))
                supports.append(support)
    return EventDomainModel(
        event_order=event_order,
        event_group_count=event_group_count,
        group_names=event_order + obstacle_group_names,
        options=options,
        full_masks=full_masks,
        incoming_edges=tuple(tuple(indices) for indices in incoming),
        edges=tuple(supports),
        event_reachability_edges=event_reachability_edges,
        event_reachability_incompatibilities=(
            event_reachability_incompatibilities
        ),
    )


def root_assignment(model: EventDomainModel) -> PartialAssignment:
    return PartialAssignment(model.full_masks)


def restrict_initial_obstacle_domains(
    model: EventDomainModel,
    task: EventGraphTask,
    state: PartialAssignment,
    initial_state,
) -> PartialAssignment:
    """Delete knot-zero faces contradicted by the fixed initial state."""
    _validate_state(model, state)
    value = np.asarray(initial_state, dtype=np.float64)
    if value.shape != (task.state_dim,) or not np.all(np.isfinite(value)):
        raise ValueError("initial_state must be a finite task state")
    obstacle_by_name = {obstacle.name: obstacle for obstacle in task.obstacles}
    px, py = task.position_indices
    masks = list(state.allowed_masks)
    for group_index in range(model.event_group_count, len(model.options)):
        options = model.options[group_index]
        first = options[0]
        assert isinstance(first, ObstacleFaceAssignment)
        if first.knot != 0:
            continue
        obstacle = obstacle_by_name[first.obstacle_name]
        center = np.asarray(obstacle.centers[0], dtype=np.float64)
        half = (
            np.asarray(obstacle.half_extent, dtype=np.float64)
            + obstacle.margin
            + task.certification_margin
        )
        keep_mask = 0
        for option_index, option in enumerate(options):
            assert isinstance(option, ObstacleFaceAssignment)
            face = ObstacleFace(option.face)
            satisfied = (
                value[px] <= center[0] - half[0]
                if face == ObstacleFace.LEFT
                else value[px] >= center[0] + half[0]
                if face == ObstacleFace.RIGHT
                else (
                    center[0] - half[0] <= value[px] <= center[0] + half[0]
                    and value[py] <= center[1] - half[1]
                )
                if face == ObstacleFace.BELOW
                else (
                    center[0] - half[0] <= value[px] <= center[0] + half[0]
                    and value[py] >= center[1] + half[1]
                )
            )
            if satisfied:
                keep_mask |= 1 << option_index
        masks[group_index] &= keep_mask
    return PartialAssignment(tuple(masks))


def _axis_aligned_predicate_bounds(
    predicate: LinearPredicate,
    lower: np.ndarray,
    upper: np.ndarray,
    inward_margin: float,
) -> None:
    vectors = np.asarray(predicate.vectors, dtype=np.float64)
    row_margins = inward_margin * np.linalg.norm(vectors, axis=1)
    for vector, row_lower, row_upper, margin in zip(
        vectors,
        predicate.lower,
        predicate.upper,
        row_margins,
    ):
        indices = np.flatnonzero(vector)
        if len(indices) != 1:
            continue
        index = int(indices[0])
        coefficient = float(vector[index])
        effective_lower = row_lower + margin
        effective_upper = row_upper - margin
        with np.errstate(over="ignore", invalid="ignore"):
            if coefficient > 0.0:
                row_state_lower = np.nextafter(
                    effective_lower / coefficient,
                    -np.inf,
                )
                row_state_upper = np.nextafter(
                    effective_upper / coefficient,
                    np.inf,
                )
            else:
                row_state_lower = np.nextafter(
                    effective_upper / coefficient,
                    -np.inf,
                )
                row_state_upper = np.nextafter(
                    effective_lower / coefficient,
                    np.inf,
                )
        lower[:, index] = np.maximum(lower[:, index], row_state_lower)
        upper[:, index] = np.minimum(upper[:, index], row_state_upper)


def _predicate_intersects_box(
    predicate: LinearPredicate,
    lower: np.ndarray,
    upper: np.ndarray,
    inward_margin: float,
) -> bool:
    vectors = np.asarray(predicate.vectors, dtype=np.float64)
    row_lower = np.asarray(predicate.lower, dtype=np.float64)
    row_upper = np.asarray(predicate.upper, dtype=np.float64)
    row_margin = inward_margin * np.linalg.norm(vectors, axis=1)
    effective_lower = row_lower + row_margin
    effective_upper = row_upper - row_margin
    for stage_lower, stage_upper in zip(lower, upper):
        for row, bound_lower, bound_upper in zip(
            vectors,
            effective_lower,
            effective_upper,
        ):
            minimum, maximum = _outward_affine_interval(
                row,
                stage_lower,
                stage_upper,
            )
            if maximum < bound_lower or minimum > bound_upper:
                return False
    return True


def restrict_reachable_domains(
    model: EventDomainModel,
    task: EventGraphTask,
    state: PartialAssignment,
    base: BaseQP,
) -> PartialAssignment:
    """Apply sound outward-rounded interval reachability filters."""
    _validate_state(model, state)
    if not task.control_limit:
        return state
    initial = np.asarray(base.c[0], dtype=np.float64)
    lower = np.empty((task.horizon + 1, task.state_dim), dtype=np.float64)
    upper = np.empty_like(lower)
    lower[0] = initial
    upper[0] = initial
    dynamics = np.asarray(base.A, dtype=np.float64)
    controls = np.asarray(base.B, dtype=np.float64)
    offsets = np.asarray(base.c, dtype=np.float64)
    control_limit = np.asarray(task.control_limit, dtype=np.float64)
    control_lower = -control_limit
    control_upper = control_limit
    for knot in range(task.horizon):
        input_lower = np.concatenate((lower[knot], control_lower))
        input_upper = np.concatenate((upper[knot], control_upper))
        for state_index in range(task.state_dim):
            coefficients = np.concatenate(
                (
                    dynamics[knot, state_index],
                    controls[knot, state_index],
                )
            )
            lower[knot + 1, state_index], upper[knot + 1, state_index] = (
                _outward_affine_interval(
                    coefficients,
                    input_lower,
                    input_upper,
                    float(offsets[knot + 1, state_index]),
                )
            )
    px, py = task.position_indices
    vx, vy = task.velocity_indices
    if task.velocity_limit:
        velocity_limit = np.asarray(task.velocity_limit, dtype=np.float64)
        lower[:, [vx, vy]] = np.maximum(
            lower[:, [vx, vy]],
            -velocity_limit[None],
        )
        upper[:, [vx, vy]] = np.minimum(
            upper[:, [vx, vy]],
            velocity_limit[None],
        )
    for predicate in task.always:
        _axis_aligned_predicate_bounds(
            predicate,
            lower,
            upper,
            task.certification_margin,
        )

    event_by_name = _event_map(task)
    masks = list(state.allowed_masks)
    for event_index in range(model.event_group_count):
        keep_mask = 0
        for option_index, literal in enumerate(model.options[event_index]):
            assert isinstance(literal, EventAssignment)
            predicate = event_by_name[literal.event_name].alternatives[
                literal.alternative
            ]
            event = event_by_name[literal.event_name]
            stages = slice(literal.witness, literal.witness + event.dwell)
            feasible = _predicate_intersects_box(
                predicate,
                lower[stages],
                upper[stages],
                task.certification_margin,
            )
            for until in task.strong_until:
                if not feasible or until.target_event != literal.event_name:
                    continue
                feasible = _predicate_intersects_box(
                    until.guard,
                    lower[until.start:literal.witness],
                    upper[until.start:literal.witness],
                    task.certification_margin,
                )
            if feasible:
                keep_mask |= 1 << option_index
        masks[event_index] &= keep_mask

    position_lower = lower[:, [px, py]]
    position_upper = upper[:, [px, py]]
    for group_index in range(model.event_group_count, len(model.options)):
        keep_mask = 0
        for option_index, literal in enumerate(model.options[group_index]):
            assert isinstance(literal, ObstacleFaceAssignment)
            cell_lower, cell_upper = _obstacle_cell_bounds(task, literal)
            knot = literal.knot
            intersects = np.all(
                np.maximum(position_lower[knot], cell_lower)
                <= np.minimum(position_upper[knot], cell_upper)
            )
            if intersects:
                keep_mask |= 1 << option_index
        masks[group_index] &= keep_mask
    return PartialAssignment(tuple(masks))


def _validate_state(model: EventDomainModel, state: PartialAssignment) -> None:
    if len(state.allowed_masks) != len(model.options):
        raise ValueError("partial assignment does not match the domain model")
    for mask, full_mask in zip(state.allowed_masks, model.full_masks):
        if mask < 0 or mask & ~full_mask:
            raise ValueError("partial assignment contains an invalid option mask")


def _iter_indices(mask: int) -> Iterable[int]:
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _filter_supported(mask: int, supports: tuple[int, ...], other_mask: int) -> int:
    kept = 0
    for option_index in _iter_indices(mask):
        if supports[option_index] & other_mask:
            kept |= 1 << option_index
    return kept


def _arc_fixpoint(model: EventDomainModel, masks: list[int]) -> None:
    changed = True
    while changed and all(masks):
        changed = False
        for edge in model.edges:
            before_mask = masks[edge.before_index]
            after_mask = masks[edge.after_index]
            new_before = _filter_supported(
                before_mask,
                edge.before_to_after,
                after_mask,
            )
            new_after = _filter_supported(
                after_mask,
                edge.after_to_before,
                new_before,
            )
            if new_before != before_mask:
                masks[edge.before_index] = new_before
                changed = True
            if new_after != after_mask:
                masks[edge.after_index] = new_after
                changed = True


def _earliest_completion(
    model: EventDomainModel,
    masks: tuple[int, ...] | list[int],
) -> tuple[int, ...] | None:
    """Exact feasibility check for the current scalar precedence-gap fragment."""
    chosen: list[int] = []
    for event_index in range(model.event_group_count):
        mask = masks[event_index]
        options = model.options[event_index]
        candidates: list[int] = []
        for option_index in _iter_indices(mask):
            supported = True
            for edge_index in model.incoming_edges[event_index]:
                edge = model.edges[edge_index]
                predecessor_option = chosen[edge.before_index]
                if not edge.before_to_after[predecessor_option] & (1 << option_index):
                    supported = False
                    break
            if supported:
                candidates.append(option_index)
        if not candidates:
            return None
        chosen.append(
            min(
                candidates,
                key=lambda index: (
                    options[index].witness
                    if isinstance(options[index], EventAssignment)
                    else index,
                    index,
                ),
            )
        )
    if not all(masks[model.event_group_count:]):
        return None
    chosen.extend(
        min(_iter_indices(mask))
        for mask in masks[model.event_group_count:]
    )
    return tuple(chosen)


def has_completion(model: EventDomainModel, state: PartialAssignment) -> bool:
    _validate_state(model, state)
    if not all(state.allowed_masks):
        return False
    return _earliest_completion(model, state.allowed_masks) is not None


def propagate_domains(
    model: EventDomainModel,
    state: PartialAssignment,
    probe: DomainProbe | None = None,
    *,
    option_consistency: bool = True,
) -> DomainPropagation:
    """Apply sound precedence propagation without enumerating full schedules."""
    _validate_state(model, state)
    before = state.allowed_masks
    masks = list(before)
    if probe is not None:
        if not 0 <= probe.event_index < len(masks):
            raise ValueError("domain probe event index is out of range")
        if probe.keep_mask <= 0 or probe.keep_mask & ~model.full_masks[probe.event_index]:
            raise ValueError("domain probe keep mask is invalid")
        masks[probe.event_index] &= probe.keep_mask

    _arc_fixpoint(model, masks)
    if all(masks) and option_consistency:
        if _earliest_completion(model, masks) is None:
            masks[0] = 0
        else:
            # Arc propagation handles obstacle supports; completion reasons over events.
            for event_index in range(model.event_group_count):
                mask = masks[event_index]
                kept = 0
                for option_index in _iter_indices(mask):
                    trial = list(masks)
                    trial[event_index] = 1 << option_index
                    if _earliest_completion(model, trial) is not None:
                        kept |= 1 << option_index
                masks[event_index] = kept

    removed: list[tuple[int, int]] = []
    for event_index, (old_mask, new_mask) in enumerate(zip(before, masks)):
        for option_index in _iter_indices(old_mask & ~new_mask):
            removed.append((event_index, option_index))
    propagated = PartialAssignment(tuple(masks))
    return DomainPropagation(
        state=propagated,
        conflict=not all(masks),
        removed=tuple(removed),
    )


def singleton_assignments(
    model: EventDomainModel,
    state: PartialAssignment,
) -> tuple[EventAssignment, ...]:
    _validate_state(model, state)
    assignments: list[EventAssignment] = []
    for mask, options in zip(
        state.allowed_masks[:model.event_group_count],
        model.options[:model.event_group_count],
    ):
        if mask and mask & (mask - 1) == 0:
            option_index = mask.bit_length() - 1
            assignment = options[option_index]
            assert isinstance(assignment, EventAssignment)
            assignments.append(assignment)
    return tuple(assignments)


def singleton_obstacle_assignments(
    model: EventDomainModel,
    state: PartialAssignment,
) -> tuple[ObstacleFaceAssignment, ...]:
    _validate_state(model, state)
    assignments: list[ObstacleFaceAssignment] = []
    for mask, options in zip(
        state.allowed_masks[model.event_group_count:],
        model.options[model.event_group_count:],
    ):
        if mask and mask & (mask - 1) == 0:
            option_index = mask.bit_length() - 1
            assignment = options[option_index]
            assert isinstance(assignment, ObstacleFaceAssignment)
            assignments.append(assignment)
    return tuple(assignments)


def singleton_literals(
    model: EventDomainModel,
    state: PartialAssignment,
) -> tuple[TheoryLiteral, ...]:
    _validate_state(model, state)
    result: list[TheoryLiteral] = []
    for mask, options in zip(state.allowed_masks, model.options):
        if mask and mask & (mask - 1) == 0:
            result.append(options[mask.bit_length() - 1])
    return tuple(result)


def preferred_event_completion(
    model: EventDomainModel,
    state: PartialAssignment,
) -> tuple[EventAssignment, ...] | None:
    """Return the first option-ordered event completion, with exact backtracking."""
    _validate_state(model, state)
    chosen: list[int] = []

    def visit(event_index: int) -> bool:
        if event_index == model.event_group_count:
            return True
        for option_index in _iter_indices(state.allowed_masks[event_index]):
            if any(
                not model.edges[edge_index].before_to_after[
                    chosen[model.edges[edge_index].before_index]
                ]
                & (1 << option_index)
                for edge_index in model.incoming_edges[event_index]
            ):
                continue
            chosen.append(option_index)
            if visit(event_index + 1):
                return True
            chosen.pop()
        return False

    if not visit(0):
        return None
    result: list[EventAssignment] = []
    for event_index, option_index in enumerate(chosen):
        assignment = model.options[event_index][option_index]
        assert isinstance(assignment, EventAssignment)
        result.append(assignment)
    return tuple(result)


def partition_domain(
    model: EventDomainModel,
    state: PartialAssignment,
    event_index: int | None = None,
) -> tuple[DomainProbe, DomainProbe]:
    """Return a disjoint, complete binary partition of one unresolved domain."""
    _validate_state(model, state)
    if event_index is None:
        unresolved = tuple(
            (mask.bit_count(), index)
            for index, mask in enumerate(state.allowed_masks)
            if mask.bit_count() > 1
        )
        if not unresolved:
            raise ValueError("partial assignment has no unresolved event")
        unresolved_events = tuple(
            item for item in unresolved if item[1] < model.event_group_count
        )
        _, event_index = max(unresolved_events or unresolved)
    if not 0 <= event_index < len(state.allowed_masks):
        raise ValueError("branch event index is out of range")
    mask = state.allowed_masks[event_index]
    indices = tuple(_iter_indices(mask))
    if len(indices) < 2:
        raise ValueError("branch event must contain at least two options")
    midpoint = len(indices) // 2
    left = sum(1 << index for index in indices[:midpoint])
    right = mask ^ left
    return DomainProbe(event_index, left), DomainProbe(event_index, right)


def branch_domain(
    model: EventDomainModel,
    state: PartialAssignment,
    group_index: int | None = None,
) -> tuple[DomainProbe, ...]:
    """Return the complete categorical partition of one unresolved group."""
    _validate_state(model, state)
    if group_index is None:
        unresolved = tuple(
            (mask.bit_count(), index)
            for index, mask in enumerate(state.allowed_masks)
            if mask.bit_count() > 1
        )
        if not unresolved:
            raise ValueError("partial assignment has no unresolved group")
        unresolved_events = tuple(
            item for item in unresolved if item[1] < model.event_group_count
        )
        _, group_index = max(unresolved_events or unresolved)
    if not 0 <= group_index < len(state.allowed_masks):
        raise ValueError("branch group index is out of range")
    mask = state.allowed_masks[group_index]
    if mask.bit_count() < 2:
        raise ValueError("branch group must contain at least two options")
    return tuple(
        DomainProbe(group_index, 1 << option_index)
        for option_index in _iter_indices(mask)
    )
