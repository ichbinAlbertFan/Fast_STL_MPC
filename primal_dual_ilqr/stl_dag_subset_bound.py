"""Chronological subset-DP segment bounds for general precedence DAGs."""

from __future__ import annotations

import collections
import itertools
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .maps_rss import BaseQP
from .stl_event_graph import EventAssignment, EventGraphTask
from .stl_segment_bound import (
    SegmentProblem,
    _bits,
    _pair_has_completion,
    _register_problem,
    _segment_problem,
)
from .stl_theory import EventDomainModel, PartialAssignment


@dataclass(frozen=True)
class DAGSubsetFactorMaps:
    events: tuple[int, ...]
    predecessor_masks: tuple[int, ...]
    start: Mapping[tuple[int, int], str]
    transitions: Mapping[tuple[int, int, int, int], str | None]
    terminal: Mapping[tuple[int, int], str]
    raw_factor_count: int
    raw_transition_pair_count: int
    logical_conflicts: int


def event_dag_structure(
    task: EventGraphTask,
    model: EventDomainModel,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return event groups and direct-predecessor masks in model order."""
    events = tuple(range(model.event_group_count))
    position = {name: index for index, name in enumerate(model.event_order)}
    predecessor_masks = [0] * len(events)
    for edge in task.precedence:
        before = position[edge.before]
        after = position[edge.after]
        predecessor_masks[after] |= 1 << before
    return events, tuple(predecessor_masks)


def _structural_order_factors(
    predecessor_masks: Sequence[int],
) -> tuple[set[int], set[tuple[int, int]], set[int]]:
    """Find first, consecutive, and last groups in some topological order."""
    count = len(predecessor_masks)
    states: set[tuple[int, int]] = set()
    first = set()
    consecutive = set()
    for group, predecessors in enumerate(predecessor_masks):
        if predecessors == 0:
            first.add(group)
            states.add((1 << group, group))

    full_mask = (1 << count) - 1
    for subset_size in range(1, count):
        current = tuple(
            state for state in states if state[0].bit_count() == subset_size
        )
        for mask, left in current:
            for right, predecessors in enumerate(predecessor_masks):
                bit = 1 << right
                if mask & bit or predecessors & ~mask:
                    continue
                consecutive.add((left, right))
                states.add((mask | bit, right))
    last = {group for mask, group in states if mask == full_mask}
    if not first or not last:
        raise ValueError("precedence event graph has no topological order")
    return first, consecutive, last


def build_dag_subset_catalog(
    task: EventGraphTask,
    base: BaseQP,
    model: EventDomainModel,
    state: PartialAssignment,
    events: Sequence[int],
    predecessor_masks: Sequence[int],
    stage_offsets,
    *,
    duration_bucket_size: int = 1,
) -> tuple[
    dict[str, SegmentProblem],
    collections.Counter[str],
    DAGSubsetFactorMaps,
]:
    """Build local segment factors used by the general precedence-DAG DP."""
    events = tuple(events)
    predecessor_masks = tuple(predecessor_masks)
    if events != tuple(range(len(predecessor_masks))):
        raise ValueError("DAG events and predecessor masks are inconsistent")

    registry: dict[str, SegmentProblem] = {}
    use_counts: collections.Counter[str] = collections.Counter()
    domains = {
        group: _bits(state.allowed_masks[group])
        for group in events
    }
    first_groups, consecutive_groups, last_groups = (
        _structural_order_factors(predecessor_masks)
    )

    start: dict[tuple[int, int], str] = {}
    for group in sorted(first_groups):
        for option_index in domains[group]:
            option = model.options[group][option_index]
            assert isinstance(option, EventAssignment)
            problem = _segment_problem(
                task=task,
                base=base,
                stage_offsets=stage_offsets,
                kind="start",
                begin=0,
                end=option.witness,
                source=None,
                target=option,
                example=repr(option),
                duration_bucket_size=duration_bucket_size,
            )
            start[group, option_index] = _register_problem(
                registry,
                use_counts,
                problem,
            )

    transitions: dict[tuple[int, int, int, int], str | None] = {}
    raw_transition_pairs = 0
    logical_conflicts = 0
    for left_group, right_group in sorted(consecutive_groups):
        for left_option, right_option in itertools.product(
            domains[left_group],
            domains[right_group],
        ):
            raw_transition_pairs += 1
            key = left_group, right_group, left_option, right_option
            source = model.options[left_group][left_option]
            target = model.options[right_group][right_option]
            assert isinstance(source, EventAssignment)
            assert isinstance(target, EventAssignment)
            if (
                target.witness < source.witness
                or not _pair_has_completion(
                    state,
                    model,
                    left_group,
                    left_option,
                    right_group,
                    right_option,
                )
            ):
                transitions[key] = None
                logical_conflicts += 1
                continue
            problem = _segment_problem(
                task=task,
                base=base,
                stage_offsets=stage_offsets,
                kind="transition",
                begin=source.witness,
                end=target.witness,
                source=source,
                target=target,
                example=f"{source!r} -> {target!r}",
                duration_bucket_size=duration_bucket_size,
                truncate_source_dwell=True,
            )
            transitions[key] = _register_problem(
                registry,
                use_counts,
                problem,
            )

    terminal: dict[tuple[int, int], str] = {}
    for group in sorted(last_groups):
        for option_index in domains[group]:
            option = model.options[group][option_index]
            assert isinstance(option, EventAssignment)
            problem = _segment_problem(
                task=task,
                base=base,
                stage_offsets=stage_offsets,
                kind="terminal",
                begin=option.witness,
                end=task.horizon,
                source=option,
                target=None,
                example=repr(option),
                duration_bucket_size=duration_bucket_size,
            )
            terminal[group, option_index] = _register_problem(
                registry,
                use_counts,
                problem,
            )

    raw_factor_count = len(start) + raw_transition_pairs + len(terminal)
    return registry, use_counts, DAGSubsetFactorMaps(
        events=events,
        predecessor_masks=predecessor_masks,
        start=start,
        transitions=transitions,
        terminal=terminal,
        raw_factor_count=raw_factor_count,
        raw_transition_pair_count=raw_transition_pairs,
        logical_conflicts=logical_conflicts,
    )


def dag_subset_dynamic_program(
    state: PartialAssignment,
    factor_maps: DAGSubsetFactorMaps,
    bounds: Mapping[str, float],
) -> tuple[
    float,
    tuple[tuple[int, int], ...],
    float,
    float,
]:
    """Return the two best chronological topological event paths."""
    events = factor_maps.events
    position = {group: index for index, group in enumerate(events)}
    domains = {
        group: _bits(state.allowed_masks[group])
        for group in events
    }
    values: dict[
        tuple[int, int, int],
        list[tuple[float, tuple[tuple[int, int], ...]]],
    ] = {}
    for (group, option), class_id in factor_maps.start.items():
        if option not in domains[group]:
            continue
        value = float(bounds[class_id])
        if math.isfinite(value):
            values[1 << position[group], group, option] = [
                (value, ((group, option),))
            ]

    full_mask = (1 << len(events)) - 1
    for subset_size in range(1, len(events)):
        current = tuple(
            (key, partials)
            for key, partials in values.items()
            if key[0].bit_count() == subset_size
        )
        additions: dict[
            tuple[int, int, int],
            list[tuple[float, tuple[tuple[int, int], ...]]],
        ] = collections.defaultdict(list)
        for (mask, left_group, left_option), partials in current:
            for right_group in events:
                right_position = position[right_group]
                right_bit = 1 << right_position
                if (
                    mask & right_bit
                    or factor_maps.predecessor_masks[right_position] & ~mask
                ):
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
                    edge = float(bounds[class_id])
                    if not math.isfinite(edge):
                        continue
                    key = mask | right_bit, right_group, right_option
                    additions[key].extend(
                        (
                            value + edge,
                            path + ((right_group, right_option),),
                        )
                        for value, path in partials
                    )
        for key, candidates in additions.items():
            candidates.sort(key=lambda item: (item[0], item[1]))
            values[key] = candidates[:2]

    candidates = []
    for (mask, group, option), partials in values.items():
        if mask != full_mask:
            continue
        terminal = float(bounds[factor_maps.terminal[group, option]])
        if not math.isfinite(terminal):
            continue
        candidates.extend(
            (value + terminal, path)
            for value, path in partials
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    if not candidates:
        return math.inf, (), math.inf, math.inf
    best, path = candidates[0]
    second = next(
        (
            value
            for value, candidate_path in candidates[1:]
            if candidate_path != path
        ),
        math.inf,
    )
    return float(best), path, float(second), float(second - best)


def dag_path_class_ids(
    path: Sequence[tuple[int, int]],
    factor_maps: DAGSubsetFactorMaps,
) -> tuple[str, ...]:
    if len(path) != len(factor_maps.events):
        raise ValueError("DAG subset path has the wrong event count")
    first_group, first_option = path[0]
    result = [factor_maps.start[first_group, first_option]]
    for (left_group, left_option), (right_group, right_option) in zip(
        path[:-1],
        path[1:],
    ):
        class_id = factor_maps.transitions[
            left_group,
            right_group,
            left_option,
            right_option,
        ]
        if class_id is None:
            raise ValueError("DAG subset path contains an invalid transition")
        result.append(class_id)
    result.append(factor_maps.terminal[path[-1]])
    return tuple(result)
