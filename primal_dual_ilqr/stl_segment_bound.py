"""Core compressed short-horizon segment bounds for exact STL event chains.

The module partitions a tracking objective by half-open event intervals,
constructs a short time-chain QP for every distinct local transition class,
and combines certified lower bounds by dynamic programming.  It has no
dependency on experiment drivers or the main BnB solver.
"""

from __future__ import annotations

import collections
import hashlib
import itertools
import math
import time
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .maps_rss import (
    BaseQP,
    MapsConfig,
    MapsStatus,
    NodeRows,
    build_dual_bound_batch_kernel,
    build_family_gershgorin_envelope,
    build_metric_factor,
    solve_maps_probe_node,
    stack_nodes,
    zero_metric,
)
from .stl_event_graph import (
    EventAssignment,
    EventGraphTask,
    LinearPredicate,
)
from .stl_theory import (
    EventDomainModel,
    PartialAssignment,
    propagate_domains,
    restrict_initial_obstacle_domains,
    restrict_reachable_domains,
    root_assignment,
)


@dataclass(frozen=True)
class SegmentProblem:
    class_id: str
    kind: str
    duration: int
    padded_horizon: int
    base: BaseQP
    rows: NodeRows
    offset: float
    base_fingerprint: str
    row_fingerprint: str
    example: str
    predicate_stages: tuple[int, ...]


@dataclass(frozen=True)
class SegmentFactorMaps:
    chain: tuple[int, ...]
    start: Mapping[int, str]
    transitions: tuple[Mapping[tuple[int, int], str | None], ...]
    terminal: Mapping[int, str]
    raw_factor_count: int
    raw_transition_pair_count: int
    logical_conflicts: int


@dataclass(frozen=True)
class StarSubsetFactorMaps:
    obligations: tuple[int, ...]
    finish: int
    start: Mapping[tuple[int, int], str]
    transitions: Mapping[tuple[int, int, int, int], str | None]
    terminal: Mapping[int, str]
    raw_factor_count: int
    raw_transition_pair_count: int
    logical_conflicts: int


@dataclass
class _BatchRuntime:
    base: BaseQP
    metric: Any
    factor: Any
    dual_factor: Any
    strong_convexity: float
    class_ids: tuple[str, ...]


def _bits(mask: int) -> tuple[int, ...]:
    return tuple(index for index in range(mask.bit_length()) if mask & (1 << index))


def _root_state(
    task: EventGraphTask,
    base: BaseQP,
    model: EventDomainModel,
) -> PartialAssignment:
    state = restrict_initial_obstacle_domains(
        model,
        task,
        root_assignment(model),
        np.asarray(base.c[0], dtype=np.float64),
    )
    state = restrict_reachable_domains(model, task, state, base)
    propagation = propagate_domains(model, state)
    if propagation.conflict:
        raise RuntimeError("root STL domains are infeasible")
    return propagation.state


def event_transition_chain(
    task: EventGraphTask,
    model: EventDomainModel,
) -> tuple[int, ...]:
    """Return event indices in precedence-chain order."""
    count = model.event_group_count
    if count == 0:
        raise ValueError("segment bounds require at least one event")
    event_index = {name: index for index, name in enumerate(model.event_order)}
    successors: list[list[int]] = [[] for _ in range(count)]
    indegree = [0] * count
    edges: set[tuple[int, int]] = set()
    for precedence in task.precedence:
        edge = (
            event_index[precedence.before],
            event_index[precedence.after],
        )
        if edge in edges:
            continue
        edges.add(edge)
        successors[edge[0]].append(edge[1])
        indegree[edge[1]] += 1
    if count == 1:
        if edges:
            raise ValueError("single-event task has precedence edges")
        return (0,)
    starts = tuple(index for index, degree in enumerate(indegree) if degree == 0)
    if (
        len(edges) != count - 1
        or len(starts) != 1
        or any(len(items) > 1 for items in successors)
        or any(degree > 1 for degree in indegree)
    ):
        raise ValueError("segment-bound event graph is not a chain")
    order = []
    current = starts[0]
    while True:
        order.append(current)
        if not successors[current]:
            break
        current = successors[current][0]
    if len(order) != count:
        raise ValueError("segment-bound event graph is disconnected")
    return tuple(order)


def event_star_subset_structure(
    task: EventGraphTask,
    model: EventDomainModel,
) -> tuple[tuple[int, ...], int]:
    """Return independent obligations and the unique finish of a merge star."""
    count = model.event_group_count
    if count < 2:
        raise ValueError("star subset bounds require at least two events")
    event_index = {name: index for index, name in enumerate(model.event_order)}
    edges = {
        (
            event_index[precedence.before],
            event_index[precedence.after],
        )
        for precedence in task.precedence
    }
    indegree = [0] * count
    outdegree = [0] * count
    for before, after in edges:
        indegree[after] += 1
        outdegree[before] += 1
    finishes = tuple(
        index
        for index in range(count)
        if indegree[index] == count - 1 and outdegree[index] == 0
    )
    if len(finishes) != 1:
        raise ValueError("event graph is not an obligation-to-finish star")
    finish = finishes[0]
    obligations = tuple(index for index in range(count) if index != finish)
    expected = {(index, finish) for index in obligations}
    if edges != expected or any(indegree[index] for index in obligations):
        raise ValueError("event graph is not an obligation-to-finish star")
    return obligations, finish


def _hash_arrays(arrays: Iterable[np.ndarray]) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(np.asarray(value))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _base_fingerprint(base: BaseQP) -> str:
    return _hash_arrays(
        (
            base.Q,
            base.q,
            base.R,
            base.r,
            base.M,
            base.A,
            base.B,
            base.c,
        )
    )


def _row_fingerprint(rows: NodeRows) -> str:
    return _hash_arrays((rows.C, rows.D, rows.lb, rows.ub, rows.active))


def _tracking_stage_offsets(
    base: BaseQP,
    goal: np.ndarray,
    *,
    tolerance: float = 1e-10,
) -> np.ndarray:
    """Verify the nonnegative tracking form and return per-state constants."""
    Q = np.asarray(base.Q, dtype=np.float64)
    q = np.asarray(base.q, dtype=np.float64)
    R = np.asarray(base.R, dtype=np.float64)
    r = np.asarray(base.r, dtype=np.float64)
    M = np.asarray(base.M, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    if goal.shape != (Q.shape[-1],):
        raise ValueError("tracking goal does not match the state dimension")
    scale = max(1.0, float(np.max(np.abs(q))), float(np.max(np.abs(Q))))
    if np.max(np.abs(q + np.einsum("tij,j->ti", Q, goal))) > tolerance * scale:
        raise ValueError("segment fallback requires q_k = -Q_k goal")
    if np.max(np.abs(r)) > tolerance or np.max(np.abs(M)) > tolerance:
        raise ValueError("segment fallback currently requires zero r and M")
    if min(float(np.linalg.eigvalsh(block)[0]) for block in Q) < -tolerance:
        raise ValueError("tracking state weights must be positive semidefinite")
    if min(float(np.linalg.eigvalsh(block)[0]) for block in R) < -tolerance:
        raise ValueError("tracking control weights must be positive semidefinite")
    return 0.5 * np.einsum("i,tij,j->t", goal, Q, goal)


def _segment_control_strong_convexity(base: BaseQP) -> float:
    """Lower-bound reduced-control curvature for Q >= 0, M = 0, R > 0.

    Eliminating the state time chain gives
    ``H_reduced = blockdiag(R) + G.T @ blockdiag(Q) @ G``.  The second term is
    positive semidefinite, including when the local endpoint has zero state
    cost, so a roundoff-deflated minimum eigenvalue of the R blocks is valid.
    """
    Q = np.asarray(base.Q, dtype=np.float64)
    R = np.asarray(base.R, dtype=np.float64)
    M = np.asarray(base.M, dtype=np.float64)
    if np.any(M != 0.0):
        raise ValueError("the segment curvature proof currently requires M = 0")
    for block in Q:
        symmetric = 0.5 * (block + block.T)
        scale = max(1.0, float(np.linalg.norm(symmetric, ord=2)))
        rounding = (
            64.0
            * np.finfo(np.float64).eps
            * symmetric.shape[0]
            * scale
        )
        if float(np.linalg.eigvalsh(symmetric)[0]) < -rounding:
            return 0.0
    candidates = []
    for block in R:
        symmetric = 0.5 * (block + block.T)
        scale = max(1.0, float(np.linalg.norm(symmetric, ord=2)))
        rounding = (
            64.0
            * np.finfo(np.float64).eps
            * symmetric.shape[0]
            * scale
        )
        candidates.append(float(np.linalg.eigvalsh(symmetric)[0]) - rounding)
    return max(0.0, min(candidates))


def _fixed_initial_segment_base(base: BaseQP, end: int) -> BaseQP:
    """Slice [0, end), leaving the endpoint state at zero objective weight."""
    if end <= 0:
        raise ValueError("the fixed-start diagnostic requires a positive duration")
    dtype = base.Q.dtype
    nx = base.Q.shape[-1]
    Q = jnp.concatenate(
        (base.Q[:end], jnp.zeros((1, nx, nx), dtype=dtype)),
        axis=0,
    )
    q = jnp.concatenate(
        (base.q[:end], jnp.zeros((1, nx), dtype=dtype)),
        axis=0,
    )
    return BaseQP(
        Q=Q,
        q=q,
        R=base.R[:end],
        r=base.r[:end],
        M=base.M[:end],
        A=base.A[:end],
        B=base.B[:end],
        c=base.c[: end + 1],
    )


def _free_start_segment_base(
    base: BaseQP,
    begin: int,
    end: int,
    *,
    include_terminal_state: bool,
    split: float = 0.5,
    dummy_regularization: float = 1.0,
) -> BaseQP:
    """Represent a free physical start with one virtual TVLQR stage."""
    if not 0.0 < split < 1.0:
        raise ValueError("the free-start quadratic split must lie in (0, 1)")
    if dummy_regularization <= 0.0:
        raise ValueError("dummy regularization must be positive")
    if begin < 0 or end < begin or end > base.A.shape[0]:
        raise ValueError("invalid free-start segment interval")

    duration = end - begin
    horizon = duration + 1
    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    augmented_nu = nx + nu
    dtype = np.dtype(base.Q.dtype)

    Q = np.zeros((horizon + 1, nx, nx), dtype=dtype)
    q = np.zeros((horizon + 1, nx), dtype=dtype)
    R = np.zeros((horizon, augmented_nu, augmented_nu), dtype=dtype)
    r = np.zeros((horizon, augmented_nu), dtype=dtype)
    M = np.zeros((horizon, nx, augmented_nu), dtype=dtype)
    A = np.zeros((horizon, nx, nx), dtype=dtype)
    B = np.zeros((horizon, nx, augmented_nu), dtype=dtype)
    c = np.zeros((horizon + 1, nx), dtype=dtype)

    # y_0 is fixed at zero and y_1 is the free physical boundary state.
    Q[0] = dummy_regularization * np.eye(nx)
    B[0, :, :nx] = np.eye(nx)
    R[0, :nx, :nx] = split * np.asarray(base.Q[begin])
    r[0, :nx] = split * np.asarray(base.q[begin])
    R[0, nx:, nx:] = dummy_regularization * np.eye(nu)
    Q[1] = (1.0 - split) * np.asarray(base.Q[begin])
    q[1] = (1.0 - split) * np.asarray(base.q[begin])

    for local_control, original_stage in enumerate(range(begin, end), start=1):
        A[local_control] = np.asarray(base.A[original_stage])
        B[local_control, :, nx:] = np.asarray(base.B[original_stage])
        c[local_control + 1] = np.asarray(base.c[original_stage + 1])
        R[local_control, :nx, :nx] = (
            dummy_regularization * np.eye(nx)
        )
        R[local_control, nx:, nx:] = np.asarray(base.R[original_stage])
        r[local_control, nx:] = np.asarray(base.r[original_stage])
        M[local_control, :, nx:] = np.asarray(base.M[original_stage])

    last_owned_state = end if include_terminal_state else end - 1
    for original_stage in range(begin + 1, last_owned_state + 1):
        local_state = original_stage - begin + 1
        Q[local_state] = np.asarray(base.Q[original_stage])
        q[local_state] = np.asarray(base.q[original_stage])

    return BaseQP(
        Q=jnp.asarray(Q),
        q=jnp.asarray(q),
        R=jnp.asarray(R),
        r=jnp.asarray(r),
        M=jnp.asarray(M),
        A=jnp.asarray(A),
        B=jnp.asarray(B),
        c=jnp.asarray(c),
    )


def _empty_interval_segment_base(base: BaseQP) -> BaseQP:
    """Return an auxiliary zero-optimum QP for an empty half-open interval."""
    nx = int(base.Q.shape[-1])
    nu = int(base.R.shape[-1])
    dtype = np.dtype(base.Q.dtype)
    return BaseQP(
        Q=jnp.asarray(
            np.repeat(np.eye(nx, dtype=dtype)[None], 2, axis=0)
        ),
        q=jnp.zeros((2, nx), dtype=dtype),
        R=jnp.asarray(np.eye(nu, dtype=dtype)[None]),
        r=jnp.zeros((1, nu), dtype=dtype),
        M=jnp.zeros((1, nx, nu), dtype=dtype),
        A=jnp.zeros((1, nx, nx), dtype=dtype),
        B=jnp.zeros((1, nx, nu), dtype=dtype),
        c=jnp.zeros((2, nx), dtype=dtype),
    )


def _pad_segment_problem(
    base: BaseQP,
    rows: NodeRows,
    *,
    bucket_size: int,
    dummy_regularization: float = 1.0,
) -> tuple[BaseQP, NodeRows]:
    """Embed a local QP into the next fixed horizon bucket at zero optimum cost."""
    if bucket_size <= 0:
        raise ValueError("duration bucket size must be positive")
    horizon = int(base.A.shape[0])
    padded_horizon = (
        ((horizon + bucket_size - 1) // bucket_size) * bucket_size
    )
    if padded_horizon == horizon:
        return base, rows
    if dummy_regularization <= 0.0:
        raise ValueError("dummy regularization must be positive")

    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    dtype = np.dtype(base.Q.dtype)
    Q = np.zeros((padded_horizon + 1, nx, nx), dtype=dtype)
    q = np.zeros((padded_horizon + 1, nx), dtype=dtype)
    R = np.zeros((padded_horizon, nu, nu), dtype=dtype)
    r = np.zeros((padded_horizon, nu), dtype=dtype)
    M = np.zeros((padded_horizon, nx, nu), dtype=dtype)
    A = np.zeros((padded_horizon, nx, nx), dtype=dtype)
    B = np.zeros((padded_horizon, nx, nu), dtype=dtype)
    c = np.zeros((padded_horizon + 1, nx), dtype=dtype)
    Q[: horizon + 1] = np.asarray(base.Q)
    q[: horizon + 1] = np.asarray(base.q)
    R[:horizon] = np.asarray(base.R)
    r[:horizon] = np.asarray(base.r)
    M[:horizon] = np.asarray(base.M)
    A[:horizon] = np.asarray(base.A)
    B[:horizon] = np.asarray(base.B)
    c[: horizon + 1] = np.asarray(base.c)
    for stage in range(horizon, padded_horizon):
        R[stage] = dummy_regularization * np.eye(nu)
        Q[stage + 1] = dummy_regularization * np.eye(nx)

    padded_base = BaseQP(
        Q=jnp.asarray(Q),
        q=jnp.asarray(q),
        R=jnp.asarray(R),
        r=jnp.asarray(r),
        M=jnp.asarray(M),
        A=jnp.asarray(A),
        B=jnp.asarray(B),
        c=jnp.asarray(c),
    )
    capacity = rows.C.shape[1]
    C = np.zeros((padded_horizon + 1, capacity, nx), dtype=dtype)
    D = np.zeros((padded_horizon + 1, capacity, nu), dtype=dtype)
    lb = np.full((padded_horizon + 1, capacity), -np.inf, dtype=dtype)
    ub = np.full((padded_horizon + 1, capacity), np.inf, dtype=dtype)
    active = np.zeros((padded_horizon + 1, capacity), dtype=bool)
    C[: horizon + 1] = np.asarray(rows.C)
    D[: horizon + 1] = np.asarray(rows.D)
    lb[: horizon + 1] = np.asarray(rows.lb)
    ub[: horizon + 1] = np.asarray(rows.ub)
    active[: horizon + 1] = np.asarray(rows.active)
    padded_rows = NodeRows(
        C=jnp.asarray(C),
        D=jnp.asarray(D),
        lb=jnp.asarray(lb),
        ub=jnp.asarray(ub),
        active=jnp.asarray(active),
        schedule_id=rows.schedule_id,
    )
    return padded_base, padded_rows


class _RowsBuilder:
    def __init__(self, horizon: int, state_dim: int, control_dim: int) -> None:
        self.horizon = horizon
        self.state_dim = state_dim
        self.control_dim = control_dim
        self.rows: list[list[tuple[np.ndarray, np.ndarray, float, float]]] = [
            [] for _ in range(horizon + 1)
        ]

    def add(
        self,
        stage: int,
        state_row: np.ndarray,
        control_row: np.ndarray,
        lower: float,
        upper: float,
    ) -> None:
        if not 0 <= stage <= self.horizon:
            raise ValueError("local row stage lies outside the segment")
        if stage == self.horizon and np.any(control_row != 0.0):
            raise ValueError("terminal segment rows cannot depend on control")
        self.rows[stage].append(
            (
                np.asarray(state_row, dtype=np.float64),
                np.asarray(control_row, dtype=np.float64),
                float(lower),
                float(upper),
            )
        )

    def predicate(
        self,
        stage: int,
        predicate: LinearPredicate,
        inward_margin: float,
    ) -> None:
        vectors = np.asarray(predicate.vectors, dtype=np.float64)
        lower = np.asarray(predicate.lower, dtype=np.float64)
        upper = np.asarray(predicate.upper, dtype=np.float64)
        margin = inward_margin * np.linalg.norm(vectors, axis=1)
        for vector, lb, ub in zip(vectors, lower + margin, upper - margin):
            if lb > ub:
                raise ValueError(
                    f"predicate {predicate.name!r} is empty after tightening"
                )
            self.add(
                stage,
                vector,
                np.zeros(self.control_dim),
                float(lb),
                float(ub),
            )

    def build(self, schedule_id: int = 0) -> NodeRows:
        capacity = max(1, max(len(stage_rows) for stage_rows in self.rows))
        C = np.zeros(
            (self.horizon + 1, capacity, self.state_dim),
            dtype=np.float64,
        )
        D = np.zeros(
            (self.horizon + 1, capacity, self.control_dim),
            dtype=np.float64,
        )
        lb = np.full((self.horizon + 1, capacity), -np.inf)
        ub = np.full((self.horizon + 1, capacity), np.inf)
        active = np.zeros((self.horizon + 1, capacity), dtype=bool)
        for stage, stage_rows in enumerate(self.rows):
            for slot, (state_row, control_row, lower, upper) in enumerate(
                stage_rows
            ):
                C[stage, slot] = state_row
                D[stage, slot] = control_row
                lb[stage, slot] = lower
                ub[stage, slot] = upper
                active[stage, slot] = True
        return NodeRows(
            C=jnp.asarray(C),
            D=jnp.asarray(D),
            lb=jnp.asarray(lb),
            ub=jnp.asarray(ub),
            active=jnp.asarray(active),
            schedule_id=jnp.asarray(schedule_id, dtype=jnp.int32),
        )


def _add_physical_bounds(
    builder: _RowsBuilder,
    task: EventGraphTask,
    *,
    physical_state_stages: Iterable[int],
    physical_control_stages: Iterable[int],
    control_offset: int,
) -> None:
    for stage in physical_state_stages:
        for index, limit in zip(task.velocity_indices, task.velocity_limit):
            row = np.zeros(task.state_dim)
            row[index] = 1.0
            builder.add(
                stage,
                row,
                np.zeros(builder.control_dim),
                -limit,
                limit,
            )
    for stage in physical_control_stages:
        for index, limit in enumerate(task.control_limit):
            row = np.zeros(builder.control_dim)
            row[control_offset + index] = 1.0
            builder.add(
                stage,
                np.zeros(task.state_dim),
                row,
                -limit,
                limit,
            )


def _fixed_initial_segment_rows(
    task: EventGraphTask,
    duration: int,
    target: LinearPredicate,
) -> NodeRows:
    builder = _RowsBuilder(duration, task.state_dim, task.control_dim)
    _add_physical_bounds(
        builder,
        task,
        physical_state_stages=range(duration + 1),
        physical_control_stages=range(duration),
        control_offset=0,
    )
    builder.predicate(duration, target, task.certification_margin)
    return builder.build()


def _free_start_segment_rows(
    task: EventGraphTask,
    duration: int,
    source: LinearPredicate,
    source_dwell: int,
    target: LinearPredicate | None,
) -> NodeRows:
    horizon = duration + 1
    nx = task.state_dim
    nu = task.control_dim
    builder = _RowsBuilder(horizon, nx, nx + nu)

    # The virtual control stores the free boundary state; its physical-control
    # block is unused.
    for index in range(nu):
        row = np.zeros(nx + nu)
        row[nx + index] = 1.0
        builder.add(0, np.zeros(nx), row, 0.0, 0.0)

    # Later controls store only the original physical input.
    for stage in range(1, horizon):
        for index in range(nx):
            row = np.zeros(nx + nu)
            row[index] = 1.0
            builder.add(stage, np.zeros(nx), row, 0.0, 0.0)

    _add_physical_bounds(
        builder,
        task,
        physical_state_stages=range(1, horizon + 1),
        physical_control_stages=range(1, horizon),
        control_offset=nx,
    )
    if source_dwell > duration + 1:
        raise ValueError("source dwell crosses the local segment")
    for local_knot in range(source_dwell):
        builder.predicate(
            1 + local_knot,
            source,
            task.certification_margin,
        )
    if target is not None:
        builder.predicate(horizon, target, task.certification_margin)
    return builder.build()


def _event_predicate(
    task: EventGraphTask,
    option: EventAssignment,
) -> LinearPredicate:
    event = next(item for item in task.events if item.name == option.event_name)
    return event.alternatives[option.alternative]


def _event_dwell(task: EventGraphTask, option: EventAssignment) -> int:
    return next(item.dwell for item in task.events if item.name == option.event_name)


def _segment_problem(
    *,
    task: EventGraphTask,
    base: BaseQP,
    stage_offsets: np.ndarray,
    kind: str,
    begin: int,
    end: int,
    source: EventAssignment | None,
    target: EventAssignment | None,
    example: str,
    duration_bucket_size: int,
    truncate_source_dwell: bool = False,
) -> SegmentProblem:
    duration = end - begin
    if kind in ("start", "transition") and duration == 0:
        # The half-open interval [begin, end) is empty.  Dropping both
        # endpoint predicates and their boundary coupling gives a zero lower
        # bound and avoids charging a physical state outside this factor.
        local_base = _empty_interval_segment_base(base)
        local_rows = _RowsBuilder(1, task.state_dim, task.control_dim).build()
        predicate_stages = ()
        owned_stages = range(0)
    elif kind == "start":
        if begin != 0 or target is None or source is not None:
            raise ValueError("invalid initial segment specification")
        local_base = _fixed_initial_segment_base(base, end)
        local_rows = _fixed_initial_segment_rows(
            task,
            duration,
            _event_predicate(task, target),
        )
        predicate_stages = (duration,)
        owned_stages = range(0, end)
    else:
        if source is None:
            raise ValueError("free-start segments require a source event")
        terminal = kind == "terminal"
        if terminal != (target is None):
            raise ValueError("invalid transition/terminal segment specification")
        local_base = _free_start_segment_base(
            base,
            begin,
            end,
            include_terminal_state=terminal,
        )
        source_dwell = _event_dwell(task, source)
        if truncate_source_dwell:
            source_dwell = min(source_dwell, duration + 1)
        local_rows = _free_start_segment_rows(
            task,
            duration,
            _event_predicate(task, source),
            source_dwell,
            None if target is None else _event_predicate(task, target),
        )
        predicate_stages = tuple(
            dict.fromkeys(
                (
                    *(1 + local_knot for local_knot in range(source_dwell)),
                    *((duration + 1,) if target is not None else ()),
                )
            )
        )
        owned_stages = range(begin, end + 1 if terminal else end)

    local_base, local_rows = _pad_segment_problem(
        local_base,
        local_rows,
        bucket_size=duration_bucket_size,
    )
    owned_indices = list(owned_stages)
    offset = float(np.sum(stage_offsets[owned_indices]))
    base_hash = _base_fingerprint(local_base)
    row_hash = _row_fingerprint(local_rows)
    digest = hashlib.sha256()
    digest.update(kind.encode("ascii"))
    digest.update(base_hash.encode("ascii"))
    digest.update(row_hash.encode("ascii"))
    digest.update(np.asarray(offset, dtype=np.float64).tobytes())
    class_id = digest.hexdigest()[:20]
    return SegmentProblem(
        class_id=class_id,
        kind=kind,
        duration=duration,
        padded_horizon=int(local_base.A.shape[0]),
        base=local_base,
        rows=local_rows,
        offset=offset,
        base_fingerprint=base_hash,
        row_fingerprint=row_hash,
        example=example,
        predicate_stages=predicate_stages,
    )


def _register_problem(
    registry: dict[str, SegmentProblem],
    use_counts: collections.Counter[str],
    problem: SegmentProblem,
) -> str:
    existing = registry.get(problem.class_id)
    if existing is not None and (
        existing.kind != problem.kind
        or existing.base_fingerprint != problem.base_fingerprint
        or existing.row_fingerprint != problem.row_fingerprint
        or existing.offset != problem.offset
    ):
        raise RuntimeError("segment class fingerprint collision")
    registry.setdefault(problem.class_id, problem)
    use_counts[problem.class_id] += 1
    return problem.class_id


def _axis_aligned_variable_bounds(
    rows: NodeRows,
    stage: int,
    *,
    state_variable: bool,
    dimension: int,
    tolerance: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract implied coordinate bounds, dropping all coupled rows."""
    return _axis_aligned_bounds_from_stage_arrays(
        np.asarray(rows.C[stage], dtype=np.float64),
        np.asarray(rows.D[stage], dtype=np.float64),
        np.asarray(rows.lb[stage], dtype=np.float64),
        np.asarray(rows.ub[stage], dtype=np.float64),
        np.asarray(rows.active[stage], dtype=bool),
        state_variable=state_variable,
        dimension=dimension,
        tolerance=tolerance,
    )


def _axis_aligned_bounds_from_arrays(
    C_all: np.ndarray,
    D_all: np.ndarray,
    lb_all: np.ndarray,
    ub_all: np.ndarray,
    active_all: np.ndarray,
    stage: int,
    *,
    state_variable: bool,
    dimension: int,
    tolerance: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Host-array implementation used by batched analytic segment bounds."""
    return _axis_aligned_bounds_from_stage_arrays(
        C_all[stage],
        D_all[stage],
        lb_all[stage],
        ub_all[stage],
        active_all[stage],
        state_variable=state_variable,
        dimension=dimension,
        tolerance=tolerance,
    )


def _axis_aligned_bounds_from_stage_arrays(
    C: np.ndarray,
    D: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    active: np.ndarray,
    *,
    state_variable: bool,
    dimension: int,
    tolerance: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.full(dimension, -np.inf, dtype=np.float64)
    upper = np.full(dimension, np.inf, dtype=np.float64)
    for state_row, control_row, row_lb, row_ub in zip(
        C[active],
        D[active],
        lb[active],
        ub[active],
    ):
        vector = state_row if state_variable else control_row
        other = control_row if state_variable else state_row
        if np.max(np.abs(other), initial=0.0) > tolerance:
            continue
        nonzero = np.flatnonzero(np.abs(vector) > tolerance)
        if len(nonzero) != 1:
            continue
        index = int(nonzero[0])
        if index >= dimension:
            continue
        coefficient = float(vector[index])
        if coefficient > 0.0:
            candidate_lower = row_lb / coefficient
            candidate_upper = row_ub / coefficient
        else:
            candidate_lower = row_ub / coefficient
            candidate_upper = row_lb / coefficient
        lower[index] = max(lower[index], candidate_lower)
        upper[index] = min(upper[index], candidate_upper)
    return lower, upper


@dataclass(frozen=True)
class _QuadraticBoxTemplate:
    curvature: np.ndarray
    linear: np.ndarray
    scale: float
    diagonal: bool
    unconstrained_value: float


def _prepare_quadratic_box_template(
    H: np.ndarray,
    h: np.ndarray,
    *,
    tolerance: float = 1e-12,
) -> _QuadraticBoxTemplate:
    """Precompute all box-independent work for one convex quadratic."""
    H = 0.5 * (
        np.asarray(H, dtype=np.float64)
        + np.asarray(H, dtype=np.float64).T
    )
    h = np.asarray(h, dtype=np.float64)
    scale = max(
        1.0,
        float(np.max(np.abs(H), initial=0.0)),
        float(np.max(np.abs(h), initial=0.0)),
    )
    eigenvalues = np.linalg.eigvalsh(H)
    if float(eigenvalues[0]) < -tolerance * scale:
        raise ValueError("analytic segment bound requires convex quadratics")
    off_diagonal = H - np.diag(np.diag(H))
    diagonal = (
        np.max(np.abs(off_diagonal), initial=0.0) <= tolerance * scale
    )
    unconstrained_value = 0.0
    if not diagonal:
        minimizer, _, _, _ = np.linalg.lstsq(H, -h, rcond=None)
        if (
            np.max(np.abs(H @ minimizer + h), initial=0.0)
            > tolerance * scale
        ):
            unconstrained_value = -math.inf
        else:
            unconstrained_value = float(
                0.5 * minimizer @ H @ minimizer + h @ minimizer
            )
    return _QuadraticBoxTemplate(
        curvature=np.diag(H).copy(),
        linear=h.copy(),
        scale=scale,
        diagonal=diagonal,
        unconstrained_value=unconstrained_value,
    )


def _evaluate_quadratic_box_template(
    template: _QuadraticBoxTemplate,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float = 1e-12,
) -> float:
    """Evaluate a preprocessed separable bound for new coordinate bounds."""
    if np.any(lower > upper):
        return math.inf
    if not template.diagonal:
        return template.unconstrained_value

    curvature = template.curvature
    linear = template.linear
    threshold = tolerance * template.scale
    curved = curvature > threshold
    minimizer = np.zeros_like(linear)
    minimizer[curved] = np.clip(
        -linear[curved] / curvature[curved],
        lower[curved],
        upper[curved],
    )
    flat = ~curved
    positive = flat & (linear > threshold)
    negative = flat & (linear < -threshold)
    if np.any(positive & ~np.isfinite(lower)):
        return -math.inf
    if np.any(negative & ~np.isfinite(upper)):
        return -math.inf
    minimizer[positive] = lower[positive]
    minimizer[negative] = upper[negative]
    return float(
        np.sum(0.5 * curvature * minimizer**2 + linear * minimizer)
    )


def _quadratic_box_lower_bound(
    H: np.ndarray,
    h: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float = 1e-12,
) -> float:
    """Lower-bound a convex quadratic over a box without a QP solve."""
    return _evaluate_quadratic_box_template(
        _prepare_quadratic_box_template(H, h, tolerance=tolerance),
        lower,
        upper,
        tolerance=tolerance,
    )


@dataclass(frozen=True)
class _AnalyticSegmentTemplate:
    state_terms: tuple[_QuadraticBoxTemplate, ...]
    control_terms: tuple[_QuadraticBoxTemplate, ...]
    initial_value: float


def _prepare_analytic_segment_template(
    problem: SegmentProblem,
) -> _AnalyticSegmentTemplate | None:
    base = problem.base
    Q = np.asarray(base.Q, dtype=np.float64).copy()
    q = np.asarray(base.q, dtype=np.float64).copy()
    R = np.asarray(base.R, dtype=np.float64).copy()
    r = np.asarray(base.r, dtype=np.float64).copy()
    M = np.asarray(base.M, dtype=np.float64)
    if np.max(np.abs(M), initial=0.0) > 1e-12:
        return None

    horizon = int(base.A.shape[0])
    nx = int(Q.shape[-1])
    nu = int(R.shape[-1])
    virtual_boundary = (
        horizon > 0
        and nu > nx
        and np.allclose(np.asarray(base.A[0]), 0.0)
        and np.allclose(np.asarray(base.B[0])[:, :nx], np.eye(nx))
    )
    if virtual_boundary:
        Q[1] += R[0, :nx, :nx]
        q[1] += r[0, :nx]
        R[0, :nx, :] = 0.0
        R[0, :, :nx] = 0.0
        r[0, :nx] = 0.0
    return _AnalyticSegmentTemplate(
        state_terms=tuple(
            _prepare_quadratic_box_template(Q[stage], q[stage])
            for stage in range(1, horizon + 1)
        ),
        control_terms=tuple(
            _prepare_quadratic_box_template(R[stage], r[stage])
            for stage in range(horizon)
        ),
        initial_value=float(
            0.5
            * np.asarray(base.c[0], dtype=np.float64)
            @ Q[0]
            @ np.asarray(base.c[0], dtype=np.float64)
            + q[0] @ np.asarray(base.c[0], dtype=np.float64)
        ),
    )


def _analytic_segment_lower_bound_from_template(
    problem: SegmentProblem,
    template: _AnalyticSegmentTemplate | None,
) -> float:
    if template is None:
        return 0.0
    horizon = int(problem.base.A.shape[0])
    nx = int(problem.base.Q.shape[-1])
    nu = int(problem.base.R.shape[-1])
    C = np.asarray(problem.rows.C, dtype=np.float64)
    D = np.asarray(problem.rows.D, dtype=np.float64)
    lb = np.asarray(problem.rows.lb, dtype=np.float64)
    ub = np.asarray(problem.rows.ub, dtype=np.float64)
    active = np.asarray(problem.rows.active, dtype=bool)

    raw_bound = template.initial_value
    for stage in range(1, horizon + 1):
        lower, upper = _axis_aligned_bounds_from_arrays(
            C,
            D,
            lb,
            ub,
            active,
            stage,
            state_variable=True,
            dimension=nx,
        )
        value = _evaluate_quadratic_box_template(
            template.state_terms[stage - 1],
            lower,
            upper,
        )
        if not math.isfinite(value):
            return math.inf if value > 0.0 else 0.0
        raw_bound += value

    for stage in range(horizon):
        lower, upper = _axis_aligned_bounds_from_arrays(
            C,
            D,
            lb,
            ub,
            active,
            stage,
            state_variable=False,
            dimension=nu,
        )
        value = _evaluate_quadratic_box_template(
            template.control_terms[stage],
            lower,
            upper,
        )
        if not math.isfinite(value):
            return math.inf if value > 0.0 else 0.0
        raw_bound += value

    full_bound = raw_bound + problem.offset
    scale = max(1.0, abs(raw_bound), abs(problem.offset))
    rounding = (
        256.0
        * np.finfo(np.float64).eps
        * (horizon + 1)
        * (nx + nu)
        * scale
    )
    return max(0.0, float(full_bound - rounding))


def analytic_segment_lower_bound(problem: SegmentProblem) -> float:
    """Return a nonuniform legal bound without solving the time-chain QP."""
    return _analytic_segment_lower_bound_from_template(
        problem,
        _prepare_analytic_segment_template(problem),
    )


def build_analytic_segment_bounds(
    problems: Mapping[str, SegmentProblem],
) -> dict[str, float]:
    """Batch separable bounds while reusing each BaseQP host template."""
    templates: dict[str, _AnalyticSegmentTemplate | None] = {}
    bounds = {}
    for class_id, problem in problems.items():
        if problem.base_fingerprint not in templates:
            templates[problem.base_fingerprint] = (
                _prepare_analytic_segment_template(problem)
            )
        bounds[class_id] = _analytic_segment_lower_bound_from_template(
            problem,
            templates[problem.base_fingerprint],
        )
    return bounds


@dataclass(frozen=True)
class _CondensedDynamics:
    state_offset: np.ndarray
    state_control: np.ndarray
    hessian: np.ndarray
    linear: np.ndarray
    constant: float
    unconstrained_control: np.ndarray


@dataclass(frozen=True)
class _CondensedRows:
    coefficients: np.ndarray
    gram: np.ndarray
    locations: tuple[tuple[int, int, float], ...]


@dataclass(frozen=True)
class _PreparedCondensedDual:
    gram: np.ndarray
    violation: np.ndarray
    locations: tuple[tuple[int, int, float], ...]
    multiplier_shape: tuple[int, int]


def _condense_segment_dynamics(base: BaseQP) -> _CondensedDynamics:
    """Eliminate the exact time chain into the local control sequence."""
    Q = np.asarray(base.Q, dtype=np.float64)
    q = np.asarray(base.q, dtype=np.float64)
    R = np.asarray(base.R, dtype=np.float64)
    r = np.asarray(base.r, dtype=np.float64)
    M = np.asarray(base.M, dtype=np.float64)
    A = np.asarray(base.A, dtype=np.float64)
    B = np.asarray(base.B, dtype=np.float64)
    c = np.asarray(base.c, dtype=np.float64)
    horizon, nx, nu = B.shape
    control_dimension = horizon * nu

    state_offset = np.zeros((horizon + 1, nx), dtype=np.float64)
    state_control = np.zeros(
        (horizon + 1, nx, control_dimension),
        dtype=np.float64,
    )
    state_offset[0] = c[0]
    for stage in range(horizon):
        state_offset[stage + 1] = (
            A[stage] @ state_offset[stage] + c[stage + 1]
        )
        state_control[stage + 1] = A[stage] @ state_control[stage]
        control_slice = slice(stage * nu, (stage + 1) * nu)
        state_control[stage + 1, :, control_slice] += B[stage]

    hessian = np.zeros(
        (control_dimension, control_dimension),
        dtype=np.float64,
    )
    linear = np.zeros(control_dimension, dtype=np.float64)
    constant = 0.0
    for stage in range(horizon + 1):
        response = state_control[stage]
        offset = state_offset[stage]
        hessian += response.T @ Q[stage] @ response
        linear += response.T @ (Q[stage] @ offset + q[stage])
        constant += (
            0.5 * offset @ Q[stage] @ offset + q[stage] @ offset
        )
    for stage in range(horizon):
        control_slice = slice(stage * nu, (stage + 1) * nu)
        hessian[control_slice, control_slice] += R[stage]
        linear[control_slice] += r[stage]
        cross = state_control[stage].T @ M[stage]
        hessian[:, control_slice] += cross
        hessian[control_slice, :] += cross.T
        linear[control_slice] += M[stage].T @ state_offset[stage]
    return _CondensedDynamics(
        state_offset=state_offset,
        state_control=state_control,
        hessian=0.5 * (hessian + hessian.T),
        linear=linear,
        constant=float(constant),
        unconstrained_control=np.linalg.solve(
            0.5 * (hessian + hessian.T),
            -linear,
        ),
    )


def _condense_segment_rows(
    problem: SegmentProblem,
    dynamics: _CondensedDynamics,
) -> tuple[np.ndarray, tuple[tuple[int, int, float, float], ...]]:
    """Return one-sided condensed rows and their original row locations."""
    rows = problem.rows
    C = np.asarray(rows.C, dtype=np.float64)
    D = np.asarray(rows.D, dtype=np.float64)
    lb = np.asarray(rows.lb, dtype=np.float64)
    ub = np.asarray(rows.ub, dtype=np.float64)
    active = np.asarray(rows.active, dtype=bool)
    horizon = int(problem.base.A.shape[0])
    nu = int(problem.base.R.shape[-1])
    coefficients = []
    sides: list[tuple[int, int, float, float]] = []
    for stage, row_index in zip(*np.nonzero(active)):
        coefficient = C[stage, row_index] @ dynamics.state_control[stage]
        if stage < horizon:
            control_slice = slice(stage * nu, (stage + 1) * nu)
            coefficient = coefficient.copy()
            coefficient[control_slice] += D[stage, row_index]
        affine = float(C[stage, row_index] @ dynamics.state_offset[stage])
        if math.isfinite(ub[stage, row_index]):
            coefficients.append(coefficient)
            sides.append(
                (
                    int(stage),
                    int(row_index),
                    float(ub[stage, row_index] - affine),
                    1.0,
                )
            )
        if math.isfinite(lb[stage, row_index]):
            coefficients.append(-coefficient)
            sides.append(
                (
                    int(stage),
                    int(row_index),
                    float(-lb[stage, row_index] + affine),
                    -1.0,
                )
            )
    if not coefficients:
        width = dynamics.hessian.shape[0]
        return np.zeros((0, width), dtype=np.float64), ()
    return np.asarray(coefficients), tuple(sides)


def _prepare_condensed_box_dual(
    problem: SegmentProblem,
    dynamics_cache: dict[str, _CondensedDynamics],
    row_cache: dict[tuple[str, str], _CondensedRows],
) -> _PreparedCondensedDual:
    """Prepare the class-fixed condensed Gram system."""
    dynamics = dynamics_cache.get(problem.base_fingerprint)
    if dynamics is None:
        dynamics = _condense_segment_dynamics(problem.base)
        dynamics_cache[problem.base_fingerprint] = dynamics
    coefficients, sides = _condense_segment_rows(problem, dynamics)
    coefficient_fingerprint = _hash_arrays(
        (
            coefficients,
            np.asarray(
                [(stage, row, sign) for stage, row, _, sign in sides],
                dtype=np.float64,
            ),
        )
    )
    row_key = (problem.base_fingerprint, coefficient_fingerprint)
    condensed_rows = row_cache.get(row_key)
    if condensed_rows is None:
        if len(sides):
            solved = np.linalg.solve(
                dynamics.hessian,
                coefficients.T,
            )
            gram = coefficients @ solved
            gram = 0.5 * (gram + gram.T)
        else:
            gram = np.zeros((0, 0), dtype=np.float64)
        condensed_rows = _CondensedRows(
            coefficients=coefficients,
            gram=gram,
            locations=tuple(
                (stage, row, sign) for stage, row, _, sign in sides
            ),
        )
        row_cache[row_key] = condensed_rows
    elif tuple((stage, row, sign) for stage, row, _, sign in sides) != (
        condensed_rows.locations
    ):
        raise RuntimeError("condensed row cache collision")

    right_hand_side = np.asarray(
        [bound for _, _, bound, _ in sides],
        dtype=np.float64,
    )
    violation = (
        coefficients @ dynamics.unconstrained_control - right_hand_side
    )
    return _PreparedCondensedDual(
        gram=condensed_rows.gram,
        violation=violation,
        locations=condensed_rows.locations,
        multiplier_shape=tuple(np.asarray(problem.rows.lb).shape),
    )


def _prepared_condensed_box_multiplier_batch(
    prepared: Sequence[_PreparedCondensedDual],
    *,
    iterations: int = 64,
) -> np.ndarray:
    """Run batched accelerated projected dual updates for one shared Gram."""
    if not prepared:
        raise ValueError("a condensed-dual batch cannot be empty")
    reference = prepared[0]
    if any(
        item.gram is not reference.gram
        or item.locations != reference.locations
        or item.multiplier_shape != reference.multiplier_shape
        for item in prepared[1:]
    ):
        raise ValueError("condensed-dual batch must share one Gram system")
    batch = len(prepared)
    multipliers = np.zeros(
        (batch, *reference.multiplier_shape),
        dtype=np.float64,
    )
    if not len(reference.locations):
        return multipliers

    gram = reference.gram
    lipschitz = float(np.max(np.sum(np.abs(gram), axis=1)))
    if not math.isfinite(lipschitz) or lipschitz <= 1e-14:
        return multipliers
    violation = np.stack([item.violation for item in prepared])
    dual = np.zeros_like(violation)
    extrapolated = dual.copy()
    acceleration = 1.0
    for _ in range(iterations):
        updated = np.maximum(
            0.0,
            extrapolated
            + (violation - extrapolated @ gram) / lipschitz,
        )
        next_acceleration = 0.5 * (
            1.0 + math.sqrt(1.0 + 4.0 * acceleration**2)
        )
        extrapolated = updated + (
            (acceleration - 1.0) / next_acceleration
        ) * (updated - dual)
        dual = updated
        acceleration = next_acceleration
    for index, (stage, row_index, sign) in enumerate(
        reference.locations
    ):
        multipliers[:, stage, row_index] += sign * dual[:, index]
    return multipliers


def _build_prepared_condensed_duals(
    problems: Mapping[str, SegmentProblem],
) -> dict[str, _PreparedCondensedDual]:
    dynamics_cache: dict[str, _CondensedDynamics] = {}
    row_cache: dict[tuple[str, str], _CondensedRows] = {}
    return {
        class_id: _prepare_condensed_box_dual(
            problem,
            dynamics_cache,
            row_cache,
        )
        for class_id, problem in problems.items()
    }


def _pair_has_completion(
    state: PartialAssignment,
    model: EventDomainModel,
    left_group: int,
    left_option: int,
    right_group: int,
    right_option: int,
) -> bool:
    masks = list(state.allowed_masks)
    masks[left_group] = 1 << left_option
    masks[right_group] = 1 << right_option
    return not propagate_domains(model, PartialAssignment(tuple(masks))).conflict


def build_segment_catalog(
    task: EventGraphTask,
    base: BaseQP,
    model: EventDomainModel,
    state: PartialAssignment,
    chain: Sequence[int],
    stage_offsets: np.ndarray,
    *,
    duration_bucket_size: int = 1,
) -> tuple[
    dict[str, SegmentProblem],
    collections.Counter[str],
    SegmentFactorMaps,
]:
    registry: dict[str, SegmentProblem] = {}
    use_counts: collections.Counter[str] = collections.Counter()
    domains = [_bits(state.allowed_masks[group]) for group in chain]

    start: dict[int, str] = {}
    first_group = chain[0]
    for option_index in domains[0]:
        option = model.options[first_group][option_index]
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
        start[option_index] = _register_problem(registry, use_counts, problem)

    transition_maps: list[dict[tuple[int, int], str | None]] = []
    raw_transition_pairs = 0
    logical_conflicts = 0
    for edge_index, (left_group, right_group) in enumerate(
        zip(chain[:-1], chain[1:])
    ):
        table: dict[tuple[int, int], str | None] = {}
        for left_option, right_option in itertools.product(
            domains[edge_index],
            domains[edge_index + 1],
        ):
            raw_transition_pairs += 1
            key = (left_option, right_option)
            if not _pair_has_completion(
                state,
                model,
                left_group,
                left_option,
                right_group,
                right_option,
            ):
                table[key] = None
                logical_conflicts += 1
                continue
            source = model.options[left_group][left_option]
            target = model.options[right_group][right_option]
            assert isinstance(source, EventAssignment)
            assert isinstance(target, EventAssignment)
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
            )
            table[key] = _register_problem(registry, use_counts, problem)
        transition_maps.append(table)

    terminal: dict[int, str] = {}
    last_group = chain[-1]
    for option_index in domains[-1]:
        option = model.options[last_group][option_index]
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
        terminal[option_index] = _register_problem(registry, use_counts, problem)

    raw_factor_count = (
        len(start)
        + raw_transition_pairs
        + len(terminal)
    )
    return registry, use_counts, SegmentFactorMaps(
        chain=tuple(chain),
        start=start,
        transitions=tuple(transition_maps),
        terminal=terminal,
        raw_factor_count=raw_factor_count,
        raw_transition_pair_count=raw_transition_pairs,
        logical_conflicts=logical_conflicts,
    )


def build_star_subset_catalog(
    task: EventGraphTask,
    base: BaseQP,
    model: EventDomainModel,
    state: PartialAssignment,
    obligations: Sequence[int],
    finish: int,
    stage_offsets: np.ndarray,
    *,
    duration_bucket_size: int = 1,
) -> tuple[
    dict[str, SegmentProblem],
    collections.Counter[str],
    StarSubsetFactorMaps,
]:
    """Build chronological factors for an obligation-to-finish merge star."""
    registry: dict[str, SegmentProblem] = {}
    use_counts: collections.Counter[str] = collections.Counter()
    domains = {
        group: _bits(state.allowed_masks[group])
        for group in (*obligations, finish)
    }

    start: dict[tuple[int, int], str] = {}
    for group in obligations:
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
    for left_group in obligations:
        right_groups = tuple(
            group for group in obligations if group != left_group
        ) + (finish,)
        for right_group in right_groups:
            for left_option, right_option in itertools.product(
                domains[left_group],
                domains[right_group],
            ):
                raw_transition_pairs += 1
                key = (
                    left_group,
                    right_group,
                    left_option,
                    right_option,
                )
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

    terminal: dict[int, str] = {}
    for option_index in domains[finish]:
        option = model.options[finish][option_index]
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
        terminal[option_index] = _register_problem(
            registry,
            use_counts,
            problem,
        )

    raw_factor_count = len(start) + raw_transition_pairs + len(terminal)
    return registry, use_counts, StarSubsetFactorMaps(
        obligations=tuple(obligations),
        finish=finish,
        start=start,
        transitions=transitions,
        terminal=terminal,
        raw_factor_count=raw_factor_count,
        raw_transition_pair_count=raw_transition_pairs,
        logical_conflicts=logical_conflicts,
    )


def _star_subset_dynamic_program(
    state: PartialAssignment,
    factor_maps: StarSubsetFactorMaps,
    bounds: Mapping[str, float],
) -> tuple[
    float,
    tuple[tuple[int, int], ...],
    float,
    float,
]:
    """Return the two best chronological obligation paths."""
    obligations = factor_maps.obligations
    position = {group: index for index, group in enumerate(obligations)}
    domains = {
        group: _bits(state.allowed_masks[group])
        for group in (*obligations, factor_maps.finish)
    }
    values: dict[
        tuple[int, int, int],
        list[tuple[float, tuple[tuple[int, int], ...]]],
    ] = {}
    for group in obligations:
        mask = 1 << position[group]
        for option in domains[group]:
            class_id = factor_maps.start[group, option]
            value = float(bounds[class_id])
            if math.isfinite(value):
                values[mask, group, option] = [
                    (value, ((group, option),))
                ]

    full_mask = (1 << len(obligations)) - 1
    for subset_size in range(1, len(obligations)):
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
                    edge = float(bounds[class_id])
                    if not math.isfinite(edge):
                        continue
                    key = (mask | right_bit, right_group, right_option)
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
    finish = factor_maps.finish
    for (mask, left_group, left_option), partials in values.items():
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
            edge = float(bounds[class_id])
            terminal = float(bounds[factor_maps.terminal[finish_option]])
            if not math.isfinite(edge) or not math.isfinite(terminal):
                continue
            candidates.extend(
                (
                    value + edge + terminal,
                    path + ((finish, finish_option),),
                )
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


def _star_path_class_ids(
    path: Sequence[tuple[int, int]],
    factor_maps: StarSubsetFactorMaps,
) -> tuple[str, ...]:
    if len(path) != len(factor_maps.obligations) + 1:
        raise ValueError("star subset path has the wrong event count")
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
            raise ValueError("star subset path contains an invalid transition")
        result.append(class_id)
    result.append(factor_maps.terminal[path[-1][1]])
    return tuple(result)


def _factor_tables(
    factor_maps: SegmentFactorMaps,
    bounds: Mapping[str, float],
) -> tuple[
    dict[int, float],
    tuple[dict[tuple[int, int], float], ...],
    dict[int, float],
]:
    start = {
        option: float(bounds[class_id])
        for option, class_id in factor_maps.start.items()
    }
    transitions = tuple(
        {
            pair: math.inf if class_id is None else float(bounds[class_id])
            for pair, class_id in table.items()
        }
        for table in factor_maps.transitions
    )
    terminal = {
        option: float(bounds[class_id])
        for option, class_id in factor_maps.terminal.items()
    }
    return start, transitions, terminal


def _two_best_chain_dynamic_program(
    domains: Sequence[Sequence[int]],
    start_cost: Mapping[int, float],
    transition_costs: Sequence[Mapping[tuple[int, int], float]],
    terminal_cost: Mapping[int, float],
) -> tuple[float, tuple[int, ...], float, float]:
    """Return the best path, second distinct path cost, and their margin."""
    if not domains or len(transition_costs) != len(domains) - 1:
        raise ValueError("chain tables do not match the domain count")
    values: dict[int, list[tuple[float, tuple[int, ...]]]] = {
        option: [(float(start_cost[option]), (option,))]
        for option in domains[0]
        if math.isfinite(float(start_cost[option]))
    }
    for next_domain, table in zip(domains[1:], transition_costs):
        next_values: dict[int, list[tuple[float, tuple[int, ...]]]] = {}
        for right in next_domain:
            candidates = []
            for left, partials in values.items():
                edge = float(table[left, right])
                if not math.isfinite(edge):
                    continue
                candidates.extend(
                    (value + edge, path + (right,))
                    for value, path in partials
                )
            candidates.sort(key=lambda item: (item[0], item[1]))
            if candidates:
                next_values[right] = candidates[:2]
        values = next_values
    candidates = sorted(
        (
            prefix + float(terminal_cost[option]),
            path,
        )
        for option, partials in values.items()
        for prefix, path in partials
        if math.isfinite(float(terminal_cost[option]))
    )
    if not candidates:
        return math.inf, (), math.inf, math.inf
    best, path = candidates[0]
    second = next(
        (value for value, candidate in candidates[1:] if candidate != path),
        math.inf,
    )
    return float(best), path, float(second), float(second - best)


def _path_class_ids(
    path: Sequence[int],
    factor_maps: SegmentFactorMaps,
) -> tuple[str, ...]:
    result = [factor_maps.start[path[0]]]
    for table, pair in zip(factor_maps.transitions, zip(path[:-1], path[1:])):
        class_id = table[pair]
        if class_id is None:
            raise RuntimeError("the minimizing path contains a logical conflict")
        result.append(class_id)
    result.append(factor_maps.terminal[path[-1]])
    return tuple(result)


def _evaluate_segment_factors(
    state: PartialAssignment,
    factor_maps: Any,
    bounds: Mapping[str, float],
) -> tuple[float, tuple[Any, ...], float, float]:
    from .stl_dag_subset_bound import (
        DAGSubsetFactorMaps,
        dag_subset_dynamic_program,
    )

    if isinstance(factor_maps, DAGSubsetFactorMaps):
        return dag_subset_dynamic_program(state, factor_maps, bounds)
    if isinstance(factor_maps, StarSubsetFactorMaps):
        return _star_subset_dynamic_program(state, factor_maps, bounds)
    domains = [
        _bits(state.allowed_masks[group])
        for group in factor_maps.chain
    ]
    start, transitions, terminal = _factor_tables(factor_maps, bounds)
    return _two_best_chain_dynamic_program(
        domains,
        start,
        transitions,
        terminal,
    )


def _segment_path_class_ids(
    path: Sequence[Any],
    factor_maps: Any,
) -> tuple[str, ...]:
    from .stl_dag_subset_bound import (
        DAGSubsetFactorMaps,
        dag_path_class_ids,
    )

    if isinstance(factor_maps, DAGSubsetFactorMaps):
        return dag_path_class_ids(path, factor_maps)
    if isinstance(factor_maps, StarSubsetFactorMaps):
        return _star_path_class_ids(path, factor_maps)
    return _path_class_ids(path, factor_maps)


def _validate_path_with_osqp(
    path: Sequence[int],
    factor_maps: SegmentFactorMaps,
    problems: Mapping[str, SegmentProblem],
    bounds: Mapping[str, float],
    *,
    tolerance: float,
) -> dict[str, Any]:
    """Independently solve the proof-critical local QPs with sparse OSQP."""
    from primal_dual_ilqr.osqp_reference import solve_osqp_node

    class_ids = _path_class_ids(path, factor_maps)
    optima: dict[str, float] = {}
    records: dict[str, dict[str, Any]] = {}
    for class_id in sorted(set(class_ids)):
        problem = problems[class_id]
        result, timing = solve_osqp_node(
            problem.base,
            problem.rows,
            eps_abs=1e-8,
            eps_rel=1e-8,
        )
        raw_optimum = float(result.objective)
        full_optimum = raw_optimum + problem.offset
        if not math.isfinite(full_optimum):
            raise RuntimeError("OSQP did not solve a proof-critical segment")
        certified_bound = float(bounds[class_id])
        if certified_bound > full_optimum + tolerance:
            raise RuntimeError(
                "a certified segment lower bound exceeds its OSQP optimum"
            )
        optima[class_id] = full_optimum
        records[class_id] = {
            "raw_optimum": raw_optimum,
            "objective_offset": problem.offset,
            "full_optimum": full_optimum,
            "certified_bound": certified_bound,
            "bound_slack": full_optimum - certified_bound,
            "setup_ms": float(timing.setup_ms),
            "solve_ms": float(timing.solve_ms),
        }
    path_optimum = sum(optima[class_id] for class_id in class_ids)
    path_bound = sum(float(bounds[class_id]) for class_id in class_ids)
    return {
        "path_class_count": len(class_ids),
        "unique_class_count": len(optima),
        "path_segment_optimum": path_optimum,
        "path_certified_bound": path_bound,
        "path_bound_slack": path_optimum - path_bound,
        "class_records": records,
    }


def _build_batch_runtimes(
    problems: Mapping[str, SegmentProblem],
    *,
    rho: float,
) -> tuple[dict[str, _BatchRuntime], dict[str, str]]:
    grouped: dict[str, list[str]] = collections.defaultdict(list)
    for class_id, problem in problems.items():
        row_shape = (
            tuple(problem.rows.C.shape),
            tuple(problem.rows.D.shape),
        )
        runtime_id = hashlib.sha256(
            (
                problem.base_fingerprint
                + repr(row_shape)
            ).encode("ascii")
        ).hexdigest()
        grouped[runtime_id].append(class_id)
    runtimes: dict[str, _BatchRuntime] = {}
    class_to_runtime: dict[str, str] = {}
    for runtime_id, class_ids in grouped.items():
        class_ids = sorted(class_ids)
        base = problems[class_ids[0]].base
        rows = tuple(problems[class_id].rows for class_id in class_ids)
        metric = build_family_gershgorin_envelope(rows)
        factor = build_metric_factor(base, metric, rho=rho)
        dual_factor = build_metric_factor(base, zero_metric(base), rho=1.0)
        strong_convexity = _segment_control_strong_convexity(base)
        if strong_convexity <= 0.0:
            sample = problems[class_ids[0]]
            raise RuntimeError(
                "a segment QP lacks the positive curvature required by "
                "the conservative FP64 dual bound: "
                f"kind={sample.kind}, duration={sample.duration}, "
                f"class={sample.class_id}"
            )
        runtimes[runtime_id] = _BatchRuntime(
            base=base,
            metric=metric,
            factor=factor,
            dual_factor=dual_factor,
            strong_convexity=strong_convexity,
            class_ids=tuple(class_ids),
        )
        class_to_runtime.update(
            (class_id, runtime_id) for class_id in class_ids
        )
    return runtimes, class_to_runtime


def _build_dynamic_probe_batch_kernel(
    maps_config: MapsConfig,
    *,
    certificate_warmup: int,
    certificate_frequency: int,
    eps_infeas: float,
):
    """Build one kernel whose iteration budget is a dynamic scalar input."""

    def solve_one(base, rows, metric, factor, iteration_limit):
        return solve_maps_probe_node(
            maps_config,
            base,
            rows,
            metric,
            factor,
            iteration_limit=iteration_limit,
            certificate_warmup=certificate_warmup,
            certificate_frequency=certificate_frequency,
            eps_infeas=eps_infeas,
        )

    return jax.jit(
        jax.vmap(
            solve_one,
            in_axes=(None, 0, None, None, None),
        )
    )


def _solve_classes(
    class_ids: Iterable[str],
    *,
    problems: Mapping[str, SegmentProblem],
    runtimes: Mapping[str, _BatchRuntime],
    class_to_runtime: Mapping[str, str],
    probe_kernel,
    bound_kernel,
    rho: float,
    iterations: int,
    batch_size: int,
) -> tuple[dict[str, float], dict[str, dict[str, Any]], dict[str, int]]:
    requested = tuple(sorted(set(class_ids)))
    by_runtime: dict[str, list[str]] = collections.defaultdict(list)
    for class_id in requested:
        by_runtime[class_to_runtime[class_id]].append(class_id)
    runtime_shape_keys = {
        runtime_id: (
            tuple(runtime.base.Q.shape),
            tuple(runtime.base.R.shape),
            tuple(problems[runtime.class_ids[0]].rows.C.shape),
            tuple(problems[runtime.class_ids[0]].rows.D.shape),
        )
        for runtime_id, runtime in runtimes.items()
    }
    shape_page_sizes: dict[tuple[tuple[int, ...], ...], int] = (
        collections.defaultdict(int)
    )
    for runtime_id, runtime in runtimes.items():
        shape_key = runtime_shape_keys[runtime_id]
        shape_page_sizes[shape_key] = max(
            shape_page_sizes[shape_key],
            min(batch_size, len(runtime.class_ids)),
        )

    values: dict[str, float] = {}
    records: dict[str, dict[str, Any]] = {}
    counters: collections.Counter[str] = collections.Counter()

    for runtime_id, selected in sorted(by_runtime.items()):
        runtime = runtimes[runtime_id]
        stable_page_size = shape_page_sizes[runtime_shape_keys[runtime_id]]
        for page_start in range(0, len(selected), stable_page_size):
            page_ids = selected[page_start:page_start + stable_page_size]
            padded_ids = page_ids + [page_ids[-1]] * (
                stable_page_size - len(page_ids)
            )
            page_rows = stack_nodes(
                problems[class_id].rows for class_id in padded_ids
            )
            solved = probe_kernel(
                runtime.base,
                page_rows,
                runtime.metric,
                runtime.factor,
                jnp.asarray(iterations, dtype=jnp.int32),
            )
            dual = bound_kernel(
                runtime.base,
                page_rows,
                rho * solved.result.y,
                runtime.dual_factor,
                runtime.strong_convexity,
            )
            host = jax.device_get(
                (
                    solved.result.status,
                    solved.result.iterations,
                    solved.result.primal_residual,
                    solved.result.dual_residual,
                    solved.certificate.certified,
                    solved.numerical_conflict,
                    dual.valid,
                    dual.value,
                    dual.roundoff_bound,
                )
            )
            (
                statuses,
                used_iterations,
                primal_residuals,
                dual_residuals,
                certificates,
                numerical_conflicts,
                valid_bounds,
                raw_bounds,
                roundoff_bounds,
            ) = (np.asarray(item) for item in host)
            for lane, class_id in enumerate(page_ids):
                problem = problems[class_id]
                status = MapsStatus(int(statuses[lane]))
                certified_infeasible = bool(
                    certificates[lane] and not numerical_conflicts[lane]
                )
                valid = bool(valid_bounds[lane])
                if certified_infeasible:
                    bound = math.inf
                    source = "certified_infeasible"
                elif valid:
                    bound = max(
                        0.0,
                        float(raw_bounds[lane]) + problem.offset,
                    )
                    source = "verified_dual"
                else:
                    bound = 0.0
                    source = "nonnegative_tracking_fallback"
                values[class_id] = bound
                counters[f"status:{status.name}"] += 1
                counters[f"source:{source}"] += 1
                records[class_id] = {
                    "status": status.name,
                    "iterations": int(used_iterations[lane]),
                    "primal_residual": float(primal_residuals[lane]),
                    "dual_residual": float(dual_residuals[lane]),
                    "certified_infeasible": certified_infeasible,
                    "valid_dual_bound": valid,
                    "raw_dual_bound": (
                        float(raw_bounds[lane]) if valid else None
                    ),
                    "objective_offset": problem.offset,
                    "full_segment_bound": (
                        None if math.isinf(bound) else bound
                    ),
                    "roundoff_bound": (
                        float(roundoff_bounds[lane]) if valid else None
                    ),
                    "source": source,
                }
                counters["solved_classes"] += 1
                counters["class_lanes"] += 1
            counters["device_lanes"] += stable_page_size
    return values, records, dict(counters)


def _verify_class_multipliers(
    class_ids: Iterable[str],
    multipliers: Mapping[str, np.ndarray],
    *,
    problems: Mapping[str, SegmentProblem],
    runtimes: Mapping[str, _BatchRuntime],
    class_to_runtime: Mapping[str, str],
    bound_kernel,
    batch_size: int,
    source: str,
) -> tuple[dict[str, float], dict[str, dict[str, Any]], dict[str, int]]:
    """Verify supplied signed row multipliers on the original time chains."""
    requested = tuple(sorted(set(class_ids)))
    by_runtime: dict[str, list[str]] = collections.defaultdict(list)
    for class_id in requested:
        by_runtime[class_to_runtime[class_id]].append(class_id)
    values = {}
    records = {}
    counters: collections.Counter[str] = collections.Counter()
    for runtime_id, selected in sorted(by_runtime.items()):
        runtime = runtimes[runtime_id]
        page_size = min(batch_size, len(runtime.class_ids))
        for page_start in range(0, len(selected), page_size):
            page_ids = selected[page_start:page_start + page_size]
            padded_ids = page_ids + [page_ids[-1]] * (
                page_size - len(page_ids)
            )
            page_rows = stack_nodes(
                problems[class_id].rows for class_id in padded_ids
            )
            page_multipliers = jnp.asarray(
                np.stack(
                    [multipliers[class_id] for class_id in padded_ids]
                )
            )
            verified = bound_kernel(
                runtime.base,
                page_rows,
                page_multipliers,
                runtime.dual_factor,
                runtime.strong_convexity,
            )
            valid, raw_bounds, roundoff_bounds, corrections = (
                np.asarray(item)
                for item in jax.device_get(
                    (
                        verified.valid,
                        verified.value,
                        verified.roundoff_bound,
                        verified.correction,
                    )
                )
            )
            for lane, class_id in enumerate(page_ids):
                problem = problems[class_id]
                valid_lane = bool(valid[lane])
                bound = (
                    max(0.0, float(raw_bounds[lane]) + problem.offset)
                    if valid_lane
                    else 0.0
                )
                lane_source = source if valid_lane else "nonnegative_tracking_fallback"
                values[class_id] = bound
                records[class_id] = {
                    "status": "ANALYTIC_DUAL",
                    "iterations": 0,
                    "primal_residual": None,
                    "dual_residual": None,
                    "certified_infeasible": False,
                    "valid_dual_bound": valid_lane,
                    "raw_dual_bound": (
                        float(raw_bounds[lane]) if valid_lane else None
                    ),
                    "objective_offset": problem.offset,
                    "full_segment_bound": bound,
                    "roundoff_bound": (
                        float(roundoff_bounds[lane])
                        if valid_lane
                        else None
                    ),
                    "stationarity_correction": (
                        float(corrections[lane])
                        if valid_lane
                        else None
                    ),
                    "source": lane_source,
                }
                counters[f"source:{lane_source}"] += 1
                counters["analytic_classes"] += 1
                counters["analytic_class_lanes"] += 1
            counters["analytic_device_lanes"] += page_size
    return values, records, dict(counters)


def _solve_verified_analytic_classes(
    class_ids: Iterable[str],
    *,
    problems: Mapping[str, SegmentProblem],
    runtimes: Mapping[str, _BatchRuntime],
    class_to_runtime: Mapping[str, str],
    prepared_duals: Mapping[str, _PreparedCondensedDual],
    bound_kernel,
    batch_size: int,
) -> tuple[dict[str, float], dict[str, dict[str, Any]], dict[str, int]]:
    """Build condensed box duals and verify them on the original time chain."""
    requested = tuple(sorted(set(class_ids)))
    multiplier_groups: dict[
        tuple[int, tuple[tuple[int, int, float], ...], tuple[int, int]],
        list[str],
    ] = collections.defaultdict(list)
    for class_id in requested:
        prepared = prepared_duals[class_id]
        multiplier_groups[
            (
                id(prepared.gram),
                prepared.locations,
                prepared.multiplier_shape,
            )
        ].append(class_id)
    multipliers: dict[str, np.ndarray] = {}
    for selected in multiplier_groups.values():
        batch_multipliers = _prepared_condensed_box_multiplier_batch(
            [prepared_duals[class_id] for class_id in selected]
        )
        multipliers.update(
            (class_id, batch_multipliers[index])
            for index, class_id in enumerate(selected)
        )

    by_runtime: dict[str, list[str]] = collections.defaultdict(list)
    for class_id in requested:
        by_runtime[class_to_runtime[class_id]].append(class_id)
    values: dict[str, float] = {}
    records: dict[str, dict[str, Any]] = {}
    counters: collections.Counter[str] = collections.Counter()
    for runtime_id, selected in sorted(by_runtime.items()):
        runtime = runtimes[runtime_id]
        page_size = min(batch_size, len(runtime.class_ids))
        for page_start in range(0, len(selected), page_size):
            page_ids = selected[page_start:page_start + page_size]
            padded_ids = page_ids + [page_ids[-1]] * (
                page_size - len(page_ids)
            )
            page_rows = stack_nodes(
                problems[class_id].rows for class_id in padded_ids
            )
            page_multipliers = jnp.asarray(
                np.stack(
                    [multipliers[class_id] for class_id in padded_ids]
                )
            )
            verified = bound_kernel(
                runtime.base,
                page_rows,
                page_multipliers,
                runtime.dual_factor,
                runtime.strong_convexity,
            )
            valid, raw_bounds, roundoff_bounds, corrections = (
                np.asarray(item)
                for item in jax.device_get(
                    (
                        verified.valid,
                        verified.value,
                        verified.roundoff_bound,
                        verified.correction,
                    )
                )
            )
            for lane, class_id in enumerate(page_ids):
                problem = problems[class_id]
                separable = analytic_segment_lower_bound(problem)
                dynamic = (
                    max(0.0, float(raw_bounds[lane]) + problem.offset)
                    if bool(valid[lane])
                    else 0.0
                )
                bound = max(separable, dynamic)
                source = (
                    "verified_condensed_dual"
                    if bool(valid[lane]) and dynamic >= separable
                    else "analytic_relaxation"
                )
                values[class_id] = bound
                records[class_id] = {
                    "status": "ANALYTIC_DUAL",
                    "iterations": 0,
                    "primal_residual": None,
                    "dual_residual": None,
                    "certified_infeasible": False,
                    "valid_dual_bound": bool(valid[lane]),
                    "raw_dual_bound": (
                        float(raw_bounds[lane]) if bool(valid[lane]) else None
                    ),
                    "objective_offset": problem.offset,
                    "full_segment_bound": bound,
                    "roundoff_bound": (
                        float(roundoff_bounds[lane])
                        if bool(valid[lane])
                        else None
                    ),
                    "stationarity_correction": (
                        float(corrections[lane])
                        if bool(valid[lane])
                        else None
                    ),
                    "source": source,
                }
                counters[f"source:{source}"] += 1
                counters["analytic_classes"] += 1
                counters["analytic_class_lanes"] += 1
            counters["analytic_device_lanes"] += page_size
    return values, records, dict(counters)


@dataclass(frozen=True)
class SegmentDPResult:
    full_lower_bound: float
    raw_lower_bound: float
    path: tuple[Any, ...]
    second_full_lower_bound: float
    second_path_margin: float


@dataclass(frozen=True)
class SegmentRefinementSnapshot:
    bounds: Mapping[str, float]
    class_records: Mapping[str, Mapping[str, Any]]
    activated_classes: frozenset[str]
    refined_classes: frozenset[str]
    activation_seconds: float
    refinement_seconds: float


@dataclass
class PreparedSegmentBoundTable:
    """Prepared compressed class bounds and chain-DP evaluation state."""

    problems: Mapping[str, SegmentProblem]
    use_counts: Mapping[str, int]
    factor_maps: Any
    objective_offset: float
    bounds: dict[str, float]
    runtimes: Mapping[str, _BatchRuntime]
    class_to_runtime: Mapping[str, str]
    analytic_duals: Mapping[str, _PreparedCondensedDual]
    probe_kernel: Any
    bound_kernel: Any
    rho: float
    batch_size: int
    cheap_iterations: int
    refine_iterations: int
    lazy: bool
    parametric: bool
    parametric_multipliers: Mapping[str, np.ndarray]
    cheap_records: dict[str, Mapping[str, Any]]
    cheap_counters: dict[str, int]
    activation_records: tuple[Mapping[str, Any], ...]
    refinement_records: tuple[Mapping[str, Any], ...]
    activated_classes: set[str]
    refined_classes: set[str]
    catalog_seconds: float
    runtime_build_seconds: float
    analytic_runtime_build_seconds: float
    parametric_build_seconds: float
    analytic_solve_seconds: float
    cheap_solve_seconds: float
    activation_seconds: float
    refinement_seconds: float
    evaluations: int = 0
    lifts: int = 0

    def evaluate(self, state: PartialAssignment) -> SegmentDPResult:
        best, path, second, margin = _evaluate_segment_factors(
            state,
            self.factor_maps,
            self.bounds,
        )
        self.evaluations += 1
        return SegmentDPResult(
            full_lower_bound=best,
            raw_lower_bound=best - self.objective_offset,
            path=path,
            second_full_lower_bound=second,
            second_path_margin=margin,
        )

    def lower_bound(self, state: PartialAssignment) -> float:
        """Return the raw-QP lower bound expected by the exact BnB solver."""
        return self.evaluate(state).raw_lower_bound

    def refinement_snapshot(self) -> SegmentRefinementSnapshot:
        return SegmentRefinementSnapshot(
            bounds=dict(self.bounds),
            class_records=dict(self.cheap_records),
            activated_classes=frozenset(self.activated_classes),
            refined_classes=frozenset(self.refined_classes),
            activation_seconds=self.activation_seconds,
            refinement_seconds=self.refinement_seconds,
        )

    def restore_refinement(
        self,
        snapshot: SegmentRefinementSnapshot,
    ) -> None:
        if snapshot.bounds.keys() != self.bounds.keys():
            raise ValueError("segment refinement snapshot has different classes")
        self.bounds.clear()
        self.bounds.update(snapshot.bounds)
        self.cheap_records.clear()
        self.cheap_records.update(snapshot.class_records)
        self.activated_classes.clear()
        self.activated_classes.update(snapshot.activated_classes)
        self.refined_classes.clear()
        self.refined_classes.update(snapshot.refined_classes)
        self.activation_seconds = snapshot.activation_seconds
        self.refinement_seconds = snapshot.refinement_seconds

    def activate_states(
        self,
        states: Sequence[PartialAssignment],
        *,
        max_new_classes: int | None = None,
        iterations: int | None = None,
    ) -> Mapping[str, Any] | None:
        """Solve unseen classes on the current minimizing paths once."""
        evaluations = tuple(self.evaluate(state) for state in states)
        ordered_critical: list[str] = []
        seen = set(self.activated_classes)
        for evaluation in evaluations:
            if not evaluation.path:
                continue
            for class_id in _segment_path_class_ids(
                evaluation.path,
                self.factor_maps,
            ):
                if class_id in seen:
                    continue
                seen.add(class_id)
                ordered_critical.append(class_id)
        if max_new_classes is not None:
            if max_new_classes < 0:
                raise ValueError("max_new_classes must be nonnegative")
            ordered_critical = ordered_critical[:max_new_classes]
        if not ordered_critical:
            return None

        started = time.perf_counter()
        activated, records, counters = _solve_classes(
            ordered_critical,
            problems=self.problems,
            runtimes=self.runtimes,
            class_to_runtime=self.class_to_runtime,
            probe_kernel=self.probe_kernel,
            bound_kernel=self.bound_kernel,
            rho=self.rho,
            iterations=(
                self.cheap_iterations if iterations is None else iterations
            ),
            batch_size=self.batch_size,
        )
        for class_id, value in activated.items():
            self.bounds[class_id] = max(self.bounds[class_id], value)
        self.cheap_records.update(records)
        self.activated_classes.update(ordered_critical)
        elapsed = time.perf_counter() - started
        self.activation_seconds += elapsed
        after = tuple(self.evaluate(state) for state in states)
        return {
            "critical_classes": tuple(ordered_critical),
            "bounds_before": tuple(
                evaluation.full_lower_bound for evaluation in evaluations
            ),
            "bounds_after": tuple(
                evaluation.full_lower_bound for evaluation in after
            ),
            "paths_before": tuple(
                evaluation.path for evaluation in evaluations
            ),
            "paths_after": tuple(evaluation.path for evaluation in after),
            "solve_seconds": elapsed,
            "counters": counters,
            "class_records": records,
        }

    def refine(
        self,
        state: PartialAssignment,
        *,
        iterations: int | None = None,
    ) -> Mapping[str, Any] | None:
        """Refine previously cheap classes on the state's minimizing path."""
        evaluation = self.evaluate(state)
        critical = (
            set(_segment_path_class_ids(evaluation.path, self.factor_maps))
            - self.refined_classes
        )
        if not critical:
            return None
        started = time.perf_counter()
        refined, records, counters = _solve_classes(
            critical,
            problems=self.problems,
            runtimes=self.runtimes,
            class_to_runtime=self.class_to_runtime,
            probe_kernel=self.probe_kernel,
            bound_kernel=self.bound_kernel,
            rho=self.rho,
            iterations=(
                self.refine_iterations if iterations is None else iterations
            ),
            batch_size=self.batch_size,
        )
        for class_id, value in refined.items():
            self.bounds[class_id] = max(self.bounds[class_id], value)
        self.cheap_records.update(records)
        self.activated_classes.update(critical)
        self.refined_classes.update(critical)
        elapsed = time.perf_counter() - started
        self.refinement_seconds += elapsed
        after = self.evaluate(state)
        return {
            "critical_classes": tuple(sorted(critical)),
            "bound_before": evaluation.full_lower_bound,
            "bound_after": after.full_lower_bound,
            "path_before": evaluation.path,
            "path_after": after.path,
            "margin_before": evaluation.second_path_margin,
            "margin_after": after.second_path_margin,
            "solve_seconds": elapsed,
            "counters": counters,
            "class_records": records,
        }

    def refine_states(
        self,
        states: Sequence[PartialAssignment],
        *,
        max_new_classes: int | None = None,
        iterations: int | None = None,
    ) -> Mapping[str, Any] | None:
        """Deduplicate and refine minimizing-path classes for frontier states."""
        evaluations = tuple(self.evaluate(state) for state in states)
        ordered_critical: list[str] = []
        seen = set(self.refined_classes)
        for evaluation in evaluations:
            if not evaluation.path:
                continue
            for class_id in _segment_path_class_ids(
                evaluation.path,
                self.factor_maps,
            ):
                if class_id in seen:
                    continue
                seen.add(class_id)
                ordered_critical.append(class_id)
        if max_new_classes is not None:
            if max_new_classes < 0:
                raise ValueError("max_new_classes must be nonnegative")
            ordered_critical = ordered_critical[:max_new_classes]
        if not ordered_critical:
            return None

        started = time.perf_counter()
        refined, records, counters = _solve_classes(
            ordered_critical,
            problems=self.problems,
            runtimes=self.runtimes,
            class_to_runtime=self.class_to_runtime,
            probe_kernel=self.probe_kernel,
            bound_kernel=self.bound_kernel,
            rho=self.rho,
            iterations=(
                self.refine_iterations if iterations is None else iterations
            ),
            batch_size=self.batch_size,
        )
        for class_id, value in refined.items():
            self.bounds[class_id] = max(self.bounds[class_id], value)
        self.cheap_records.update(records)
        self.activated_classes.update(ordered_critical)
        self.refined_classes.update(ordered_critical)
        elapsed = time.perf_counter() - started
        self.refinement_seconds += elapsed
        after = tuple(self.evaluate(state) for state in states)
        return {
            "critical_classes": tuple(ordered_critical),
            "bounds_before": tuple(
                evaluation.full_lower_bound for evaluation in evaluations
            ),
            "bounds_after": tuple(
                evaluation.full_lower_bound for evaluation in after
            ),
            "paths_before": tuple(
                evaluation.path for evaluation in evaluations
            ),
            "paths_after": tuple(evaluation.path for evaluation in after),
            "solve_seconds": elapsed,
            "counters": counters,
            "class_records": records,
        }

    def measure_warm_numeric(
        self,
        state: PartialAssignment,
    ) -> Mapping[str, Any]:
        """Rerun compiled class kernels and report numerical solve time only."""
        if self.parametric:
            from .stl_parametric_lqr_bound import (
                build_parametric_segment_bounds,
            )

            analytic_started = time.perf_counter()
            parametric = build_parametric_segment_bounds(self.problems)
            parametric_seconds = time.perf_counter() - analytic_started
            verification_started = time.perf_counter()
            warm_bounds, _, analytic_counters = _verify_class_multipliers(
                self.problems,
                parametric.row_multipliers,
                problems=self.problems,
                runtimes=self.runtimes,
                class_to_runtime=self.class_to_runtime,
                bound_kernel=self.bound_kernel,
                batch_size=self.batch_size,
                source="verified_parametric_lqr",
            )
            verification_seconds = (
                time.perf_counter() - verification_started
            )
            analytic_seconds = parametric_seconds + verification_seconds
        elif self.lazy:
            analytic_started = time.perf_counter()
            warm_bounds, _, analytic_counters = (
                _solve_verified_analytic_classes(
                    self.problems,
                    problems=self.problems,
                    runtimes=self.runtimes,
                    class_to_runtime=self.class_to_runtime,
                    prepared_duals=self.analytic_duals,
                    bound_kernel=self.bound_kernel,
                    batch_size=self.batch_size,
                )
            )
            analytic_seconds = time.perf_counter() - analytic_started
            parametric_seconds = 0.0
            verification_seconds = 0.0
        else:
            warm_bounds = dict.fromkeys(self.problems, 0.0)
            analytic_counters = {}
            analytic_seconds = 0.0
            parametric_seconds = 0.0
            verification_seconds = 0.0
        activated_ids = tuple(
            sorted(
                self.activated_classes
                - (self.refined_classes if self.parametric else set())
            )
        )
        cheap_started = time.perf_counter()
        cheap_counters: Mapping[str, int] = {}
        if activated_ids:
            activated_bounds, _, cheap_counters = _solve_classes(
                activated_ids,
                problems=self.problems,
                runtimes=self.runtimes,
                class_to_runtime=self.class_to_runtime,
                probe_kernel=self.probe_kernel,
                bound_kernel=self.bound_kernel,
                rho=self.rho,
                iterations=self.cheap_iterations,
                batch_size=self.batch_size,
            )
            for class_id, value in activated_bounds.items():
                warm_bounds[class_id] = max(warm_bounds[class_id], value)
        cheap_seconds = time.perf_counter() - cheap_started

        refined_ids = tuple(sorted(self.refined_classes))
        refinement_seconds = 0.0
        refinement_counters: Mapping[str, int] = {}
        if refined_ids:
            refinement_started = time.perf_counter()
            refined_bounds, _, refinement_counters = _solve_classes(
                refined_ids,
                problems=self.problems,
                runtimes=self.runtimes,
                class_to_runtime=self.class_to_runtime,
                probe_kernel=self.probe_kernel,
                bound_kernel=self.bound_kernel,
                rho=self.rho,
                iterations=self.refine_iterations,
                batch_size=self.batch_size,
            )
            refinement_seconds = time.perf_counter() - refinement_started
            for class_id, value in refined_bounds.items():
                warm_bounds[class_id] = max(warm_bounds[class_id], value)

        best, path, second, margin = _evaluate_segment_factors(
            state,
            self.factor_maps,
            warm_bounds,
        )
        return {
            "cheap_class_solve_seconds": cheap_seconds,
            "analytic_bound_seconds": analytic_seconds,
            "parametric_build_seconds": parametric_seconds,
            "parametric_verification_seconds": verification_seconds,
            "proof_critical_refinement_seconds": refinement_seconds,
            "total_numeric_seconds": (
                analytic_seconds + cheap_seconds + refinement_seconds
            ),
            "analytic_class_lanes": int(
                analytic_counters.get("analytic_class_lanes", 0)
            ),
            "analytic_device_lanes": int(
                analytic_counters.get("analytic_device_lanes", 0)
            ),
            "cheap_class_lanes": int(cheap_counters.get("class_lanes", 0)),
            "cheap_device_lanes": int(cheap_counters.get("device_lanes", 0)),
            "activated_class_count": len(activated_ids),
            "refined_class_count": len(refined_ids),
            "refined_class_lanes": int(
                refinement_counters.get("class_lanes", 0)
            ),
            "refined_device_lanes": int(
                refinement_counters.get("device_lanes", 0)
            ),
            "full_lower_bound": best,
            "raw_lower_bound": best - self.objective_offset,
            "path": path,
            "second_full_lower_bound": second,
            "second_path_margin": margin,
        }

    @property
    def transition_class_count(self) -> int:
        return sum(
            problem.kind == "transition"
            for problem in self.problems.values()
        )

    @property
    def fallback_class_count(self) -> int:
        return sum(
            record["source"] == "nonnegative_tracking_fallback"
            for record in self.cheap_records.values()
        )

    @property
    def analytic_class_count(self) -> int:
        return len(self.problems) - len(self.activated_classes)

    @property
    def verified_class_count(self) -> int:
        return sum(
            bool(record["valid_dual_bound"])
            or bool(record["certified_infeasible"])
            for record in self.cheap_records.values()
        )

    @property
    def infeasible_class_count(self) -> int:
        return sum(
            bool(record["certified_infeasible"])
            for record in self.cheap_records.values()
        )

    @property
    def compiled_shape_count(self) -> int:
        return len(
            {
                (
                    tuple(runtime.base.Q.shape),
                    tuple(runtime.base.R.shape),
                    tuple(
                        self.problems[runtime.class_ids[0]].rows.C.shape
                    ),
                    tuple(
                        self.problems[runtime.class_ids[0]].rows.D.shape
                    ),
                )
                for runtime in self.runtimes.values()
            }
        )


def infer_tracking_goal(base: BaseQP, *, tolerance: float = 1e-10) -> np.ndarray:
    """Recover the common tracking reference from q_k = -Q_k goal."""
    Q = np.asarray(base.Q, dtype=np.float64)
    q = np.asarray(base.q, dtype=np.float64)
    matrix = Q.reshape(-1, Q.shape[-1])
    right_hand_side = -q.reshape(-1)
    goal, _, _, _ = np.linalg.lstsq(matrix, right_hand_side, rcond=None)
    scale = max(1.0, float(np.max(np.abs(q))), float(np.max(np.abs(Q))))
    residual = np.max(np.abs(q + np.einsum("tij,j->ti", Q, goal)))
    if residual > tolerance * scale:
        raise ValueError("the BaseQP has no common quadratic tracking reference")
    return goal


def prepare_segment_bound_table(
    task: EventGraphTask,
    base: BaseQP,
    model: EventDomainModel,
    root_state: PartialAssignment,
    maps_config: MapsConfig,
    *,
    rho: float,
    cheap_iterations: int,
    refine_iterations: int,
    refine_rounds: int,
    batch_size: int,
    certificate_warmup: int,
    certificate_frequency: int,
    eps_infeas: float,
    duration_bucket_size: int = 4,
    lazy: bool = False,
    parametric: bool = False,
    lazy_activation_rounds: int = 1,
    lazy_max_classes: int = 32,
) -> PreparedSegmentBoundTable:
    """Build, solve, and optionally refine a compressed root segment table."""
    positive = (
        cheap_iterations,
        refine_iterations,
        batch_size,
        certificate_warmup,
        certificate_frequency,
        duration_bucket_size,
    )
    if (
        any(value <= 0 for value in positive)
        or refine_rounds < 0
        or lazy_activation_rounds < 0
        or lazy_max_classes < 0
    ):
        raise ValueError("segment preparation limits must be positive")
    if parametric and lazy:
        raise ValueError("parametric and condensed-dual lazy seeds are exclusive")
    goal = infer_tracking_goal(base)
    stage_offsets = _tracking_stage_offsets(base, goal)
    objective_offset = float(np.sum(stage_offsets))

    catalog_started = time.perf_counter()
    try:
        chain = event_transition_chain(task, model)
    except ValueError:
        try:
            obligations, finish = event_star_subset_structure(task, model)
        except ValueError:
            from .stl_dag_subset_bound import (
                build_dag_subset_catalog,
                event_dag_structure,
            )

            events, predecessor_masks = event_dag_structure(task, model)
            problems, use_counts, factor_maps = build_dag_subset_catalog(
                task,
                base,
                model,
                root_state,
                events,
                predecessor_masks,
                stage_offsets,
                duration_bucket_size=duration_bucket_size,
            )
        else:
            problems, use_counts, factor_maps = build_star_subset_catalog(
                task,
                base,
                model,
                root_state,
                obligations,
                finish,
                stage_offsets,
                duration_bucket_size=duration_bucket_size,
            )
    else:
        problems, use_counts, factor_maps = build_segment_catalog(
            task,
            base,
            model,
            root_state,
            chain,
            stage_offsets,
            duration_bucket_size=duration_bucket_size,
        )
    catalog_seconds = time.perf_counter() - catalog_started

    runtime_started = time.perf_counter()
    runtimes, class_to_runtime = _build_batch_runtimes(
        problems,
        rho=rho,
    )
    runtime_build_seconds = time.perf_counter() - runtime_started
    analytic_runtime_started = time.perf_counter()
    analytic_duals = (
        _build_prepared_condensed_duals(problems)
        if lazy and not parametric
        else {}
    )
    analytic_runtime_build_seconds = (
        time.perf_counter() - analytic_runtime_started
    )
    probe_kernel = _build_dynamic_probe_batch_kernel(
        replace(
            maps_config,
            max_iterations=max(
                cheap_iterations,
                refine_iterations,
            ),
        ),
        certificate_warmup=certificate_warmup,
        certificate_frequency=certificate_frequency,
        eps_infeas=eps_infeas,
    )
    bound_kernel = build_dual_bound_batch_kernel()

    parametric_multipliers: Mapping[str, np.ndarray] = {}
    parametric_build_seconds = 0.0
    if parametric:
        from .stl_parametric_lqr_bound import (
            build_parametric_segment_bounds,
        )

        parametric_started = time.perf_counter()
        parametric_result = build_parametric_segment_bounds(problems)
        parametric_build_seconds = (
            time.perf_counter() - parametric_started
        )
        parametric_multipliers = parametric_result.row_multipliers
        verification_started = time.perf_counter()
        bounds, cheap_records, cheap_counters = _verify_class_multipliers(
            problems,
            parametric_multipliers,
            problems=problems,
            runtimes=runtimes,
            class_to_runtime=class_to_runtime,
            bound_kernel=bound_kernel,
            batch_size=batch_size,
            source="verified_parametric_lqr",
        )
        analytic_solve_seconds = (
            time.perf_counter() - verification_started
        )
        cheap_counters.update(
            solved_classes=0,
            class_lanes=0,
            device_lanes=0,
        )
        cheap_solve_seconds = 0.0
        activated_classes = set()
    elif lazy:
        analytic_started = time.perf_counter()
        bounds, cheap_records, cheap_counters = (
            _solve_verified_analytic_classes(
                problems,
                problems=problems,
                runtimes=runtimes,
                class_to_runtime=class_to_runtime,
                prepared_duals=analytic_duals,
                bound_kernel=bound_kernel,
                batch_size=batch_size,
            )
        )
        analytic_solve_seconds = time.perf_counter() - analytic_started
        cheap_counters.update(
            solved_classes=0,
            class_lanes=0,
            device_lanes=0,
        )
        cheap_solve_seconds = 0.0
        activated_classes: set[str] = set()
    else:
        analytic_solve_seconds = 0.0
        cheap_started = time.perf_counter()
        bounds, cheap_records, cheap_counters = _solve_classes(
            problems,
            problems=problems,
            runtimes=runtimes,
            class_to_runtime=class_to_runtime,
            probe_kernel=probe_kernel,
            bound_kernel=bound_kernel,
            rho=rho,
            iterations=cheap_iterations,
            batch_size=batch_size,
        )
        cheap_solve_seconds = time.perf_counter() - cheap_started
        activated_classes = set(problems)
    table = PreparedSegmentBoundTable(
        problems=problems,
        use_counts=dict(use_counts),
        factor_maps=factor_maps,
        objective_offset=objective_offset,
        bounds=bounds,
        runtimes=runtimes,
        class_to_runtime=class_to_runtime,
        analytic_duals=analytic_duals,
        probe_kernel=probe_kernel,
        bound_kernel=bound_kernel,
        rho=rho,
        batch_size=batch_size,
        cheap_iterations=cheap_iterations,
        refine_iterations=refine_iterations,
        lazy=lazy,
        parametric=parametric,
        parametric_multipliers=parametric_multipliers,
        cheap_records=cheap_records,
        cheap_counters=cheap_counters,
        activation_records=(),
        refinement_records=(),
        activated_classes=activated_classes,
        refined_classes=set(),
        catalog_seconds=catalog_seconds,
        runtime_build_seconds=runtime_build_seconds,
        analytic_runtime_build_seconds=analytic_runtime_build_seconds,
        parametric_build_seconds=parametric_build_seconds,
        analytic_solve_seconds=analytic_solve_seconds,
        cheap_solve_seconds=cheap_solve_seconds,
        activation_seconds=0.0,
        refinement_seconds=0.0,
    )
    activation_records = []
    for _ in range(lazy_activation_rounds if lazy else 0):
        remaining = lazy_max_classes - len(table.activated_classes)
        if remaining <= 0:
            break
        record = table.activate_states(
            (root_state,),
            max_new_classes=remaining,
        )
        if record is None:
            break
        activation_records.append(record)
        for key, value in record["counters"].items():
            table.cheap_counters[key] = (
                table.cheap_counters.get(key, 0) + int(value)
            )
    table.activation_records = tuple(activation_records)
    if lazy:
        table.cheap_solve_seconds = table.activation_seconds
    records = []
    for _ in range(refine_rounds):
        record = table.refine(root_state)
        if record is None:
            break
        records.append(record)
    table.refinement_records = tuple(records)
    return table
