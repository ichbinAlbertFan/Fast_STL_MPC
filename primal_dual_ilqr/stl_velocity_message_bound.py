"""Cheap boundary-velocity messages for compressed STL segment factors."""

from __future__ import annotations

import math
from dataclasses import dataclass
import itertools
from typing import Any, Mapping, Sequence

import numpy as np

from .maps_rss import BaseQP
from .stl_event_graph import EventAssignment, EventGraphTask, LinearPredicate
from .stl_segment_bound import (
    SegmentFactorMaps,
    SegmentProblem,
    StarSubsetFactorMaps,
    _bits,
)
from .stl_theory import EventDomainModel, PartialAssignment


@dataclass(frozen=True)
class VelocityMessageResult:
    full_lower_bound: float
    path: tuple[Any, ...]
    velocity_bins: tuple[int, ...]
    message_state_count: int
    factor_evaluations: int
    motion_cache_entries: int


def velocity_message_boxes(
    task: EventGraphTask,
    bins_per_axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a Cartesian partition of the configured velocity box."""
    if bins_per_axis <= 0:
        raise ValueError("bins_per_axis must be positive")
    if len(task.velocity_limit) != 2:
        raise ValueError("velocity messages require two finite velocity limits")
    axis_intervals = []
    for limit in task.velocity_limit:
        edges = np.linspace(-limit, limit, bins_per_axis + 1)
        axis_intervals.append(tuple(zip(edges[:-1], edges[1:])))
    lower = []
    upper = []
    for first in axis_intervals[0]:
        for second in axis_intervals[1]:
            lower.append((first[0], second[0]))
            upper.append((first[1], second[1]))
    return np.asarray(lower), np.asarray(upper)


def _predicate_position_box(
    task: EventGraphTask,
    predicate: LinearPredicate,
    *,
    tolerance: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.full(2, -np.inf, dtype=np.float64)
    upper = np.full(2, np.inf, dtype=np.float64)
    position = {
        state_index: axis
        for axis, state_index in enumerate(task.position_indices)
    }
    for vector, row_lower, row_upper in zip(
        np.asarray(predicate.vectors, dtype=np.float64),
        np.asarray(predicate.lower, dtype=np.float64),
        np.asarray(predicate.upper, dtype=np.float64),
    ):
        margin = task.certification_margin * np.linalg.norm(vector)
        row_lower += margin
        row_upper -= margin
        nonzero = np.flatnonzero(np.abs(vector) > tolerance)
        if len(nonzero) != 1 or int(nonzero[0]) not in position:
            continue
        state_index = int(nonzero[0])
        axis = position[state_index]
        coefficient = float(vector[state_index])
        if coefficient > 0.0:
            candidate_lower = row_lower / coefficient
            candidate_upper = row_upper / coefficient
        else:
            candidate_lower = row_upper / coefficient
            candidate_upper = row_lower / coefficient
        lower[axis] = max(lower[axis], candidate_lower)
        upper[axis] = min(upper[axis], candidate_upper)
    if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
        raise ValueError(
            "velocity-message diagnostic requires bounded axis-aligned "
            "position predicates"
        )
    if np.any(lower > upper):
        raise ValueError("an event position predicate is empty")
    return lower, upper


def _option_position_box(
    task: EventGraphTask,
    option: EventAssignment,
) -> tuple[np.ndarray, np.ndarray]:
    event = next(item for item in task.events if item.name == option.event_name)
    return _predicate_position_box(
        task,
        event.alternatives[option.alternative],
    )


def _validate_separable_double_integrator(
    task: EventGraphTask,
    base: BaseQP,
    *,
    tolerance: float = 1e-11,
) -> None:
    """Fail clearly unless the closed-form motion relaxation applies."""
    if (
        task.control_dim != 2
        or len(task.position_indices) != 2
        or len(task.velocity_indices) != 2
    ):
        raise ValueError("velocity messages currently require two motion axes")
    A = np.asarray(base.A, dtype=np.float64)
    B = np.asarray(base.B, dtype=np.float64)
    R = np.asarray(base.R, dtype=np.float64)
    r = np.asarray(base.r, dtype=np.float64)
    M = np.asarray(base.M, dtype=np.float64)
    c = np.asarray(base.c, dtype=np.float64)
    for stage in range(A.shape[0]):
        expected_A = np.eye(task.state_dim)
        expected_B = np.zeros((task.state_dim, task.control_dim))
        for axis, (position, velocity) in enumerate(
            zip(task.position_indices, task.velocity_indices)
        ):
            expected_A[position, velocity] = task.dt
            expected_B[position, axis] = 0.5 * task.dt**2
            expected_B[velocity, axis] = task.dt
        if (
            not np.allclose(A[stage], expected_A, atol=tolerance, rtol=0.0)
            or not np.allclose(B[stage], expected_B, atol=tolerance, rtol=0.0)
        ):
            raise ValueError(
                "velocity messages require separable discrete double-integrator "
                "dynamics"
            )
    if (
        np.max(np.abs(R - np.eye(task.control_dim)[None] * np.diagonal(
            R,
            axis1=1,
            axis2=2,
        )[:, None, :]))
        > tolerance
        or np.any(np.diagonal(R, axis1=1, axis2=2) <= 0.0)
    ):
        raise ValueError("velocity messages require positive diagonal control cost")
    if (
        np.max(np.abs(r), initial=0.0) > tolerance
        or np.max(np.abs(M), initial=0.0) > tolerance
    ):
        raise ValueError(
            "velocity messages require zero control-linear and cross terms"
        )
    if np.max(np.abs(c[1:]), initial=0.0) > tolerance:
        raise ValueError("velocity messages require zero affine motion drift")


def _axis_motion_lower_bound(
    base: BaseQP,
    task: EventGraphTask,
    *,
    begin: int,
    end: int,
    axis: int,
    source_position: tuple[float, float],
    target_position: tuple[float, float],
    source_velocity: tuple[float, float],
    target_velocity: tuple[float, float],
    geometry_cache: dict[tuple[int, int, int], np.ndarray],
) -> float:
    """Lower-bound one-axis control energy with a three-variable box dual."""
    duration = end - begin
    if duration <= 0:
        return 0.0
    geometry_key = (begin, end, axis)
    hessian = geometry_cache.get(geometry_key)
    if hessian is None:
        weights = duration - np.arange(duration, dtype=np.float64) - 0.5
        moment = np.vstack(
            (
                np.full(duration, task.dt),
                task.dt**2 * weights,
            )
        )
        control_weights = np.asarray(
            base.R[begin:end, axis, axis],
            dtype=np.float64,
        )
        gram = (moment / control_weights[None]) @ moment.T
        inverse = np.linalg.inv(gram)
        inverse_error = (
            4096.0
            * np.finfo(np.float64).eps
            * max(1.0, float(np.linalg.cond(gram)))
            * max(1.0, float(np.linalg.norm(inverse, ord=2)))
        )
        inverse = inverse - inverse_error * np.eye(2)
        eigenvalue = float(np.linalg.eigvalsh(inverse)[0])
        if eigenvalue < 0.0:
            inverse = np.zeros((2, 2), dtype=np.float64)
        moment_map = np.asarray(
            (
                (-1.0, 1.0, 0.0),
                (-duration * task.dt, 0.0, 1.0),
            )
        )
        hessian = moment_map.T @ inverse @ moment_map
        hessian = 0.5 * (hessian + hessian.T)
        geometry_cache[geometry_key] = hessian

    displacement = (
        target_position[0] - source_position[1],
        target_position[1] - source_position[0],
    )
    lower = np.asarray(
        (
            source_velocity[0],
            target_velocity[0],
            displacement[0],
        ),
        dtype=np.float64,
    )
    upper = np.asarray(
        (
            source_velocity[1],
            target_velocity[1],
            displacement[1],
        ),
        dtype=np.float64,
    )
    return _box_quadratic_dual_lower_bound(hessian, lower, upper)


def _box_quadratic_dual_lower_bound(
    hessian: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Maximize legal box-dual values over finite active-set candidates."""
    dimension = len(lower)
    candidates = [np.minimum(np.maximum(np.zeros(dimension), lower), upper)]
    for status in itertools.product((-1, 0, 1), repeat=dimension):
        fixed = [index for index, value in enumerate(status) if value]
        free = [index for index, value in enumerate(status) if not value]
        candidate = np.zeros(dimension, dtype=np.float64)
        for index in fixed:
            candidate[index] = lower[index] if status[index] < 0 else upper[index]
        if free:
            matrix = hessian[np.ix_(free, free)]
            right_hand_side = -hessian[np.ix_(free, fixed)] @ candidate[fixed]
            solution, _, _, _ = np.linalg.lstsq(
                matrix,
                right_hand_side,
                rcond=None,
            )
            residual = matrix @ solution - right_hand_side
            scale = max(
                1.0,
                float(np.linalg.norm(matrix, ord=2)),
                float(np.linalg.norm(right_hand_side)),
            )
            if np.linalg.norm(residual) > 1e-10 * scale:
                continue
            candidate[free] = solution
        if np.any(candidate < lower - 1e-10) or np.any(
            candidate > upper + 1e-10
        ):
            continue
        candidates.append(np.minimum(np.maximum(candidate, lower), upper))

    best = 0.0
    for candidate in candidates:
        multiplier = -hessian @ candidate
        support = np.sum(
            upper * np.maximum(multiplier, 0.0)
            + lower * np.minimum(multiplier, 0.0)
        )
        value = -0.5 * candidate @ hessian @ candidate - support
        scale = max(
            1.0,
            abs(value),
            abs(support),
            float(np.linalg.norm(hessian, ord=2))
            * float(np.linalg.norm(candidate)) ** 2,
        )
        rounding = 4096.0 * np.finfo(np.float64).eps * scale
        best = max(best, float(value - rounding))
    return max(0.0, best)


def _motion_lower_bound(
    base: BaseQP,
    task: EventGraphTask,
    *,
    begin: int,
    end: int,
    source_position: tuple[np.ndarray, np.ndarray],
    target_position: tuple[np.ndarray, np.ndarray],
    source_velocity: tuple[np.ndarray, np.ndarray],
    target_velocity: tuple[np.ndarray, np.ndarray],
    geometry_cache: dict[tuple[int, int, int], np.ndarray],
) -> float:
    return sum(
        _axis_motion_lower_bound(
            base,
            task,
            begin=begin,
            end=end,
            axis=axis,
            source_position=(
                float(source_position[0][axis]),
                float(source_position[1][axis]),
            ),
            target_position=(
                float(target_position[0][axis]),
                float(target_position[1][axis]),
            ),
            source_velocity=(
                float(source_velocity[0][axis]),
                float(source_velocity[1][axis]),
            ),
            target_velocity=(
                float(target_velocity[0][axis]),
                float(target_velocity[1][axis]),
            ),
            geometry_cache=geometry_cache,
        )
        for axis in range(2)
    )


def _message_costs(
    task: EventGraphTask,
    base: BaseQP,
    model: EventDomainModel,
    problems: Mapping[str, SegmentProblem],
    scalar_bounds: Mapping[str, float],
    *,
    bins_per_axis: int,
):
    _validate_separable_double_integrator(task, base)
    bin_lower, bin_upper = velocity_message_boxes(task, bins_per_axis)
    initial = np.asarray(base.c[0], dtype=np.float64)
    initial_position = initial[np.asarray(task.position_indices)]
    initial_velocity = initial[np.asarray(task.velocity_indices)]
    fixed_position = (initial_position, initial_position)
    fixed_velocity = (initial_velocity, initial_velocity)
    option_positions = {
        (group, option): _option_position_box(
            task,
            assignment,
        )
        for group, options in enumerate(model.options)
        for option, assignment in enumerate(options)
        if isinstance(assignment, EventAssignment)
    }
    geometry_cache: dict[tuple[int, int, int], np.ndarray] = {}
    motion_cache: dict[tuple[Any, ...], float] = {}

    def start(group: int, option: int, velocity_bin: int, class_id: str) -> float:
        key = ("start", class_id, velocity_bin)
        if key not in motion_cache:
            assignment = model.options[group][option]
            assert isinstance(assignment, EventAssignment)
            motion_cache[key] = _motion_lower_bound(
                base,
                task,
                begin=0,
                end=assignment.witness,
                source_position=fixed_position,
                target_position=option_positions[group, option],
                source_velocity=fixed_velocity,
                target_velocity=(
                    bin_lower[velocity_bin],
                    bin_upper[velocity_bin],
                ),
                geometry_cache=geometry_cache,
            )
        return float(scalar_bounds[class_id]) + motion_cache[key]

    def transition(
        left_group: int,
        right_group: int,
        left_option: int,
        right_option: int,
        left_bin: int,
        right_bin: int,
        class_id: str,
    ) -> float:
        key = ("transition", class_id, left_bin, right_bin)
        if key not in motion_cache:
            source = model.options[left_group][left_option]
            target = model.options[right_group][right_option]
            assert isinstance(source, EventAssignment)
            assert isinstance(target, EventAssignment)
            motion_cache[key] = _motion_lower_bound(
                base,
                task,
                begin=source.witness,
                end=target.witness,
                source_position=option_positions[left_group, left_option],
                target_position=option_positions[right_group, right_option],
                source_velocity=(bin_lower[left_bin], bin_upper[left_bin]),
                target_velocity=(bin_lower[right_bin], bin_upper[right_bin]),
                geometry_cache=geometry_cache,
            )
        return float(scalar_bounds[class_id]) + motion_cache[key]

    return range(len(bin_lower)), start, transition, motion_cache


def chain_velocity_message_bound(
    task: EventGraphTask,
    base: BaseQP,
    model: EventDomainModel,
    state: PartialAssignment,
    factor_maps: SegmentFactorMaps,
    problems: Mapping[str, SegmentProblem],
    scalar_bounds: Mapping[str, float],
    *,
    bins_per_axis: int = 3,
) -> VelocityMessageResult:
    """Run chain min-sum DP over event options and shared velocity bins."""
    bins, start_cost, transition_cost, motion_cache = _message_costs(
        task,
        base,
        model,
        problems,
        scalar_bounds,
        bins_per_axis=bins_per_axis,
    )
    bins = tuple(bins)
    chain = factor_maps.chain
    domains = {
        group: _bits(state.allowed_masks[group])
        for group in chain
    }
    evaluations = 0
    values: dict[tuple[int, int], tuple[float, tuple[Any, ...]]] = {}
    first = chain[0]
    for option in domains[first]:
        class_id = factor_maps.start[option]
        for velocity_bin in bins:
            cost = start_cost(first, option, velocity_bin, class_id)
            evaluations += 1
            values[option, velocity_bin] = (
                cost,
                ((option, velocity_bin),),
            )
    for table, left_group, right_group in zip(
        factor_maps.transitions,
        chain[:-1],
        chain[1:],
    ):
        next_values: dict[
            tuple[int, int],
            tuple[float, tuple[Any, ...]],
        ] = {}
        for right_option in domains[right_group]:
            for right_bin in bins:
                best = (math.inf, ())
                for (left_option, left_bin), (prefix, path) in values.items():
                    class_id = table[left_option, right_option]
                    if class_id is None:
                        continue
                    edge = transition_cost(
                        left_group,
                        right_group,
                        left_option,
                        right_option,
                        left_bin,
                        right_bin,
                        class_id,
                    )
                    evaluations += 1
                    candidate = (
                        prefix + edge,
                        path + ((right_option, right_bin),),
                    )
                    if candidate < best:
                        best = candidate
                if math.isfinite(best[0]):
                    next_values[right_option, right_bin] = best
        values = next_values
    best = min(
        (
            prefix + float(scalar_bounds[factor_maps.terminal[option]]),
            path,
        )
        for (option, _), (prefix, path) in values.items()
    )
    return VelocityMessageResult(
        full_lower_bound=float(best[0]),
        path=tuple(option for option, _ in best[1]),
        velocity_bins=tuple(velocity_bin for _, velocity_bin in best[1]),
        message_state_count=len(values),
        factor_evaluations=evaluations,
        motion_cache_entries=len(motion_cache),
    )


def star_velocity_message_bound(
    task: EventGraphTask,
    base: BaseQP,
    model: EventDomainModel,
    state: PartialAssignment,
    factor_maps: StarSubsetFactorMaps,
    problems: Mapping[str, SegmentProblem],
    scalar_bounds: Mapping[str, float],
    *,
    bins_per_axis: int = 3,
) -> VelocityMessageResult:
    """Run chronological subset DP with a shared velocity-bin message."""
    bins, start_cost, transition_cost, motion_cache = _message_costs(
        task,
        base,
        model,
        problems,
        scalar_bounds,
        bins_per_axis=bins_per_axis,
    )
    bins = tuple(bins)
    obligations = factor_maps.obligations
    position = {group: index for index, group in enumerate(obligations)}
    domains = {
        group: _bits(state.allowed_masks[group])
        for group in (*obligations, factor_maps.finish)
    }
    values: dict[
        tuple[int, int, int, int],
        tuple[float, tuple[tuple[int, int, int], ...]],
    ] = {}
    evaluations = 0
    for group in obligations:
        mask = 1 << position[group]
        for option in domains[group]:
            class_id = factor_maps.start[group, option]
            for velocity_bin in bins:
                cost = start_cost(group, option, velocity_bin, class_id)
                evaluations += 1
                values[mask, group, option, velocity_bin] = (
                    cost,
                    ((group, option, velocity_bin),),
                )

    full_mask = (1 << len(obligations)) - 1
    for subset_size in range(1, len(obligations)):
        current = tuple(
            (key, partial)
            for key, partial in values.items()
            if key[0].bit_count() == subset_size
        )
        additions: dict[
            tuple[int, int, int, int],
            tuple[float, tuple[tuple[int, int, int], ...]],
        ] = {}
        for (
            mask,
            left_group,
            left_option,
            left_bin,
        ), (prefix, path) in current:
            for right_group in obligations:
                right_bit = 1 << position[right_group]
                if mask & right_bit:
                    continue
                for right_option in domains[right_group]:
                    class_id = factor_maps.transitions[
                        left_group,
                        right_group,
                        left_option,
                        right_option,
                    ]
                    if class_id is None:
                        continue
                    for right_bin in bins:
                        edge = transition_cost(
                            left_group,
                            right_group,
                            left_option,
                            right_option,
                            left_bin,
                            right_bin,
                            class_id,
                        )
                        evaluations += 1
                        key = (
                            mask | right_bit,
                            right_group,
                            right_option,
                            right_bin,
                        )
                        candidate = (
                            prefix + edge,
                            path + ((right_group, right_option, right_bin),),
                        )
                        if key not in additions or candidate < additions[key]:
                            additions[key] = candidate
        values.update(additions)

    finish = factor_maps.finish
    candidates = []
    for (
        mask,
        left_group,
        left_option,
        left_bin,
    ), (prefix, path) in values.items():
        if mask != full_mask:
            continue
        for finish_option in domains[finish]:
            class_id = factor_maps.transitions[
                left_group,
                finish,
                left_option,
                finish_option,
            ]
            if class_id is None:
                continue
            terminal = float(
                scalar_bounds[factor_maps.terminal[finish_option]]
            )
            for finish_bin in bins:
                edge = transition_cost(
                    left_group,
                    finish,
                    left_option,
                    finish_option,
                    left_bin,
                    finish_bin,
                    class_id,
                )
                evaluations += 1
                candidates.append(
                    (
                        prefix + edge + terminal,
                        path + ((finish, finish_option, finish_bin),),
                    )
                )
    if not candidates:
        return VelocityMessageResult(
            full_lower_bound=math.inf,
            path=(),
            velocity_bins=(),
            message_state_count=len(values),
            factor_evaluations=evaluations,
            motion_cache_entries=len(motion_cache),
        )
    best = min(candidates)
    return VelocityMessageResult(
        full_lower_bound=float(best[0]),
        path=tuple((group, option) for group, option, _ in best[1]),
        velocity_bins=tuple(item[2] for item in best[1]),
        message_state_count=len(values),
        factor_evaluations=evaluations,
        motion_cache_entries=len(motion_cache),
    )
