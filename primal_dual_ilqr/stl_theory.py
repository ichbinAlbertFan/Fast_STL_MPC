from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .stl_event_graph import (
    EventAssignment,
    EventGraphTask,
    Precedence,
    TemporalEvent,
    _event_map,
    _event_options,
    _topological_event_order,
)


@dataclass(frozen=True)
class EdgeSupport:
    before_index: int
    after_index: int
    before_to_after: tuple[int, ...]
    after_to_before: tuple[int, ...]


@dataclass(frozen=True)
class EventDomainModel:
    event_order: tuple[str, ...]
    options: tuple[tuple[EventAssignment, ...], ...]
    full_masks: tuple[int, ...]
    incoming_edges: tuple[tuple[int, ...], ...]
    edges: tuple[EdgeSupport, ...]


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


def build_event_domain_model(task: EventGraphTask) -> EventDomainModel:
    """Build exact literal catalogs and precedence support tables for a task."""
    event_order = _topological_event_order(task)
    event_by_name = _event_map(task)
    options = tuple(
        _event_options(task, event_by_name[event_name])
        for event_name in event_order
    )
    full_masks = tuple((1 << len(items)) - 1 for items in options)
    index_by_name = {name: index for index, name in enumerate(event_order)}

    supports: list[EdgeSupport] = []
    incoming: list[list[int]] = [[] for _ in event_order]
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
    return EventDomainModel(
        event_order=event_order,
        options=options,
        full_masks=full_masks,
        incoming_edges=tuple(tuple(indices) for indices in incoming),
        edges=tuple(supports),
    )


def root_assignment(model: EventDomainModel) -> PartialAssignment:
    return PartialAssignment(model.full_masks)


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
    for event_index, (mask, options) in enumerate(zip(masks, model.options)):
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
                key=lambda index: (options[index].witness, index),
            )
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
            for event_index, mask in enumerate(tuple(masks)):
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
    for mask, options in zip(state.allowed_masks, model.options):
        if mask and mask & (mask - 1) == 0:
            option_index = mask.bit_length() - 1
            assignments.append(options[option_index])
    return tuple(assignments)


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
        _, event_index = max(unresolved)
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
