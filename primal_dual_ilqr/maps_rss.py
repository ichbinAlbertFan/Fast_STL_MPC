from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
import hashlib
from typing import Iterable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.tree_util import register_pytree_node_class

from .admm_tvlqr import (
    FarkasCertificate,
    MetricFactor,
    precompute_metric_factors,
    solve_affine_with_metric_factors,
    verify_box_farkas_ray,
)


Array = jnp.ndarray


class MapsStatus(IntEnum):
    SCREENED = 0
    QP_CONVERGED = 1
    VALIDATED_FEASIBLE = 2
    MAX_ITER = 3
    UNKNOWN_NUMERICAL = 4
    INVALID_ENVELOPE = 5
    MODEL_INVALID = 6
    UNKNOWN_SCP = 7
    QP_INFEASIBLE = 8


STATUS_LABELS = {status.value: status.name for status in MapsStatus}


@dataclass(frozen=True)
class MapsConfig:
    rho_ladder: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
    max_iterations: int = 200
    quantum: int = 8
    eps_abs: float = 1e-5
    eps_rel: float = 1e-5
    psd_tol: float = 1e-9
    jitter_max: float = 1e-6
    ruiz_iterations: int = 5
    screen_iterations: int = 16
    screen_residual_weight: float = 1.0
    family_iterations: int = 400
    polish_iterations: int = 400
    rho_balance: float = 10.0
    max_rho_migrations: int = 2
    original_tolerance: float = 1e-5

    def __post_init__(self):
        if not self.rho_ladder or any(
            not np.isfinite(rho) or rho <= 0.0 for rho in self.rho_ladder
        ):
            raise ValueError("rho_ladder must contain positive values")
        if tuple(sorted(self.rho_ladder)) != self.rho_ladder:
            raise ValueError("rho_ladder must be sorted")
        if self.max_iterations <= 0 or self.quantum <= 0:
            raise ValueError("iteration limits must be positive")
        positive_values = (
            self.eps_abs,
            self.eps_rel,
            self.rho_balance,
            self.original_tolerance,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in positive_values):
            raise ValueError("solver tolerances and scales must be finite and positive")
        nonnegative_values = (
            self.psd_tol,
            self.jitter_max,
            self.screen_residual_weight,
        )
        if any(
            not np.isfinite(value) or value < 0.0
            for value in nonnegative_values
        ):
            raise ValueError("solver margins and weights must be finite and nonnegative")


@register_pytree_node_class
@dataclass(frozen=True)
class BaseQP:
    Q: Array
    q: Array
    R: Array
    r: Array
    M: Array
    A: Array
    B: Array
    c: Array

    def tree_flatten(self):
        return (self.Q, self.q, self.R, self.r, self.M, self.A, self.B, self.c), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@register_pytree_node_class
@dataclass(frozen=True)
class NodeRows:
    C: Array
    D: Array
    lb: Array
    ub: Array
    active: Array
    schedule_id: Array | int

    def tree_flatten(self):
        return (self.C, self.D, self.lb, self.ub, self.active, self.schedule_id), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


@register_pytree_node_class
@dataclass(frozen=True)
class MetricBlocks:
    Exx: Array
    Euu: Array
    Exu: Array

    def tree_flatten(self):
        return (self.Exx, self.Euu, self.Exu), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


class MetricFactorBuildInfo(NamedTuple):
    input_finite: Array
    required_jitter: Array
    jitter_within_limit: Array
    factor_finite: Array
    valid: Array


@register_pytree_node_class
@dataclass(frozen=True)
class FamilyScaling:
    Sx: Array
    Su: Array
    row_scale: Array
    objective_scale: Array

    def tree_flatten(self):
        return (self.Sx, self.Su, self.row_scale, self.objective_scale), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


class MapsState(NamedTuple):
    x: Array
    u: Array
    w: Array
    y: Array


class MapsResult(NamedTuple):
    x: Array
    u: Array
    w: Array
    y: Array
    iterations: Array
    primal_residual: Array
    dual_residual: Array
    status: Array
    objective: Array


class MapsProbeResult(NamedTuple):
    result: MapsResult
    certificate: FarkasCertificate
    numerical_conflict: Array


class MapsProbeCandidate(NamedTuple):
    """Unverified low-precision probe output for a separate verifier."""

    result: MapsResult
    farkas_ray: Array


class DualLowerBound(NamedTuple):
    value: Array
    valid: Array
    lagrangian_value: Array
    box_support: Array
    stationarity_residual_l2: Array
    stationarity_error_l2: Array
    correction: Array
    roundoff_bound: Array


class MapsIterationInfo(NamedTuple):
    primal_residual: Array
    dual_residual: Array
    eps_primal: Array
    eps_dual: Array
    finite: Array


class EnvelopeCheck(NamedTuple):
    valid: bool
    worst_eigenvalue: float
    worst_schedule_id: int
    worst_stage: int


class QPValidation(NamedTuple):
    valid: bool
    finite: bool
    max_initial_violation: float
    max_dynamics_violation: float
    max_constraint_violation: float


class CircleValidation(NamedTuple):
    valid: bool
    minimum_knot_clearance: float
    minimum_segment_clearance: float


class PolishedCandidate(NamedTuple):
    schedule_id: int
    result: MapsResult
    validation: QPValidation


class InvalidEnvelopeError(ValueError):
    pass


class NumericalFactorError(RuntimeError):
    pass


def validate_base_qp(base: BaseQP) -> None:
    T = base.A.shape[0]
    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    expected = {
        "Q": (T + 1, nx, nx),
        "q": (T + 1, nx),
        "R": (T, nu, nu),
        "r": (T, nu),
        "M": (T, nx, nu),
        "A": (T, nx, nx),
        "B": (T, nx, nu),
        "c": (T + 1, nx),
    }
    for name, shape in expected.items():
        actual = getattr(base, name).shape
        if actual != shape:
            raise ValueError(f"{name} must have shape {shape}, got {actual}")
    for name in ("Q", "R"):
        value = np.asarray(getattr(base, name))
        if not np.array_equal(value, np.swapaxes(value, -1, -2)):
            raise ValueError(f"{name} must be exactly symmetric")


def validate_node_rows(base: BaseQP, rows: NodeRows) -> None:
    T = base.A.shape[0]
    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    if rows.C.ndim != 3:
        raise ValueError("C must have shape [T + 1, m_cap, nx]")
    m_cap = rows.C.shape[1]
    expected = {
        "C": (T + 1, m_cap, nx),
        "D": (T + 1, m_cap, nu),
        "lb": (T + 1, m_cap),
        "ub": (T + 1, m_cap),
        "active": (T + 1, m_cap),
    }
    for name, shape in expected.items():
        actual = getattr(rows, name).shape
        if actual != shape:
            raise ValueError(f"{name} must have shape {shape}, got {actual}")
    active = np.asarray(rows.active, dtype=bool)
    lb = np.asarray(rows.lb)
    ub = np.asarray(rows.ub)
    if np.any(lb[active] > ub[active]):
        raise ValueError("active row lower bounds must not exceed upper bounds")
    if np.any(np.asarray(rows.D)[-1, active[-1]] != 0.0):
        raise ValueError("terminal control rows must be zero")


def _nodes_tuple(nodes: Iterable[NodeRows]) -> tuple[NodeRows, ...]:
    result = tuple(nodes)
    if not result:
        raise ValueError("a factor family must contain at least one node")
    return result


def _effective_rows(rows: NodeRows) -> tuple[Array, Array]:
    mask = rows.active[..., None]
    return jnp.where(mask, rows.C, 0.0), jnp.where(mask, rows.D, 0.0)


def apply_rows(rows: NodeRows, x: Array, u: Array) -> Array:
    C, D = _effective_rows(rows)
    return (
        jnp.einsum("tmi,ti->tm", C, x)
        + jnp.einsum("tmi,ti->tm", D, u)
    )


def row_adjoint(rows: NodeRows, value: Array) -> tuple[Array, Array]:
    C, D = _effective_rows(rows)
    value = jnp.where(rows.active, value, 0.0)
    return (
        jnp.einsum("tmi,tm->ti", C, value),
        jnp.einsum("tmi,tm->ti", D, value),
    )


def metric_apply(metric: MetricBlocks, x: Array, u: Array) -> tuple[Array, Array]:
    x_part = (
        jnp.einsum("tij,tj->ti", metric.Exx, x)
        + jnp.einsum("tij,tj->ti", metric.Exu, u)
    )
    u_part = (
        jnp.einsum("tji,tj->ti", metric.Exu, x)
        + jnp.einsum("tij,tj->ti", metric.Euu, u)
    )
    return x_part, u_part


def assemble_metric(metric: MetricBlocks) -> Array:
    top = jnp.concatenate([metric.Exx, metric.Exu], axis=-1)
    bottom = jnp.concatenate(
        [jnp.swapaxes(metric.Exu, -1, -2), metric.Euu], axis=-1
    )
    return jnp.concatenate([top, bottom], axis=-2)


def split_metric(full_metric: Array, nx: int) -> MetricBlocks:
    full_metric = 0.5 * (full_metric + jnp.swapaxes(full_metric, -1, -2))
    return MetricBlocks(
        Exx=full_metric[:, :nx, :nx],
        Euu=full_metric[:, nx:, nx:],
        Exu=full_metric[:, :nx, nx:],
    )


def zero_metric(base: BaseQP) -> MetricBlocks:
    T = base.A.shape[0]
    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    dtype = base.Q.dtype
    return MetricBlocks(
        Exx=jnp.zeros((T + 1, nx, nx), dtype=dtype),
        Euu=jnp.zeros((T + 1, nu, nu), dtype=dtype),
        Exu=jnp.zeros((T + 1, nx, nu), dtype=dtype),
    )


def exact_gram_metric(rows: NodeRows) -> MetricBlocks:
    C, D = _effective_rows(rows)
    return MetricBlocks(
        Exx=jnp.einsum("tmi,tmj->tij", C, C),
        Euu=jnp.einsum("tmi,tmj->tij", D, D),
        Exu=jnp.einsum("tmi,tmj->tij", C, D),
    )


def add_metrics(*metrics: MetricBlocks) -> MetricBlocks:
    if not metrics:
        raise ValueError("at least one metric is required")
    return MetricBlocks(
        Exx=sum((metric.Exx for metric in metrics), jnp.zeros_like(metrics[0].Exx)),
        Euu=sum((metric.Euu for metric in metrics), jnp.zeros_like(metrics[0].Euu)),
        Exu=sum((metric.Exu for metric in metrics), jnp.zeros_like(metrics[0].Exu)),
    )


def _gershgorin_diagonal(grams: Array) -> Array:
    diagonal = jnp.diagonal(grams, axis1=-2, axis2=-1)
    radius = jnp.sum(jnp.abs(grams), axis=-1) - jnp.abs(diagonal)
    envelope_diagonal = jnp.max(diagonal + radius, axis=0)
    eye = jnp.eye(grams.shape[-1], dtype=grams.dtype)
    return envelope_diagonal[..., :, None] * eye


def build_family_gershgorin_envelope(nodes: Iterable[NodeRows]) -> MetricBlocks:
    """Build a valid diagonal envelope over complete family-member Grams."""
    nodes = _nodes_tuple(nodes)
    full_grams = jnp.stack(
        [assemble_metric(exact_gram_metric(node)) for node in nodes], axis=0
    )
    full_metric = _gershgorin_diagonal(full_grams)
    return split_metric(full_metric, nodes[0].C.shape[-1])


def build_group_gershgorin_envelope(
    mandatory: NodeRows | None,
    alternative_groups: Sequence[Sequence[NodeRows]],
    *,
    base: BaseQP | None = None,
) -> MetricBlocks:
    """Build mandatory Gram plus one Gershgorin envelope per logic group.

    Each element of ``alternative_groups`` contains the possible row sets for
    one mutually exclusive group.  A covered node may select at most one row
    set from each group.
    """
    groups = tuple(tuple(group) for group in alternative_groups)
    if not groups and mandatory is None:
        if base is None:
            raise ValueError("base is required when no rows are supplied")
        return zero_metric(base)

    sample = mandatory
    if sample is None:
        sample = next((group[0] for group in groups if group), None)
    if sample is None:
        raise ValueError("logic groups must not be empty")

    nx = sample.C.shape[-1]
    if mandatory is None:
        T = sample.C.shape[0] - 1
        nu = sample.D.shape[-1]
        dtype = sample.C.dtype
        total = MetricBlocks(
            Exx=jnp.zeros((T + 1, nx, nx), dtype=dtype),
            Euu=jnp.zeros((T + 1, nu, nu), dtype=dtype),
            Exu=jnp.zeros((T + 1, nx, nu), dtype=dtype),
        )
    else:
        total = exact_gram_metric(mandatory)

    full_total = assemble_metric(total)
    for group in groups:
        if not group:
            raise ValueError("logic groups must not be empty")
        alternatives = jnp.stack(
            [assemble_metric(exact_gram_metric(rows)) for rows in group], axis=0
        )
        full_total = full_total + _gershgorin_diagonal(alternatives)
    return split_metric(full_total, nx)


def build_circle_direction_envelope(
    base: BaseQP,
    max_active_obstacles: int,
    position_indices: tuple[int, int] = (0, 1),
) -> MetricBlocks:
    if max_active_obstacles < 0:
        raise ValueError("max_active_obstacles must be nonnegative")
    metric = zero_metric(base)
    Exx = metric.Exx
    for index in position_indices:
        Exx = Exx.at[:, index, index].set(float(max_active_obstacles))
    return MetricBlocks(Exx=Exx, Euu=metric.Euu, Exu=metric.Exu)


def _assemble_metric_host(metric: MetricBlocks) -> np.ndarray:
    Exx, Euu, Exu = jax.device_get((metric.Exx, metric.Euu, metric.Exu))
    Exx = np.asarray(Exx, dtype=np.float64)
    Euu = np.asarray(Euu, dtype=np.float64)
    Exu = np.asarray(Exu, dtype=np.float64)
    upper = np.concatenate((Exx, Exu), axis=-1)
    lower = np.concatenate((np.swapaxes(Exu, -1, -2), Euu), axis=-1)
    return np.concatenate((upper, lower), axis=-2)


def _stack_full_grams(nodes: Sequence[NodeRows]) -> np.ndarray:
    payload = jax.device_get(
        tuple((node.C, node.D, node.active) for node in nodes)
    )
    C = np.stack(
        [
            np.where(np.asarray(active)[..., None], np.asarray(C_value), 0.0)
            for C_value, _, active in payload
        ],
        axis=0,
    )
    D = np.stack(
        [
            np.where(np.asarray(active)[..., None], np.asarray(D_value), 0.0)
            for _, D_value, active in payload
        ],
        axis=0,
    )
    full_rows = np.concatenate((C, D), axis=-1)
    return np.einsum("btmi,btmj->btij", full_rows, full_rows)


def verify_envelope(
    metric: MetricBlocks,
    nodes: Iterable[NodeRows],
    tol: float = 1e-9,
) -> EnvelopeCheck:
    nodes = _nodes_tuple(nodes)
    envelope = np.array(_assemble_metric_host(metric), copy=True)
    grams = _stack_full_grams(nodes)
    difference = envelope[None, ...] - grams
    difference = 0.5 * (difference + np.swapaxes(difference, -1, -2))
    minimum_eigenvalues = np.linalg.eigvalsh(difference)[..., 0]
    flat_index = int(np.argmin(minimum_eigenvalues))
    node_index, worst_stage = np.unravel_index(
        flat_index, minimum_eigenvalues.shape
    )
    worst = float(minimum_eigenvalues[node_index, worst_stage])
    raw_id = np.asarray(jax.device_get(nodes[node_index].schedule_id))
    worst_id = int(raw_id) if raw_id.ndim == 0 else int(node_index)
    return EnvelopeCheck(worst >= -tol, worst, worst_id, worst_stage)


def repair_envelope_roundoff(
    metric: MetricBlocks,
    nodes: Iterable[NodeRows],
    *,
    tol: float = 1e-9,
    relative_margin: float = 1e-10,
) -> MetricBlocks:
    nodes = _nodes_tuple(nodes)
    envelope = np.array(_assemble_metric_host(metric), copy=True)
    grams = _stack_full_grams(nodes)
    difference = envelope[None, ...] - grams
    difference = 0.5 * (difference + np.swapaxes(difference, -1, -2))
    stage_worst = np.min(np.linalg.eigvalsh(difference)[..., 0], axis=0)
    invalid_stages = np.flatnonzero(stage_worst < -tol)
    if invalid_stages.size:
        stage = int(invalid_stages[0])
        raise InvalidEnvelopeError(
            f"envelope misses stage {stage}: lambda_min={stage_worst[stage]:.3e}"
        )
    envelope = 0.5 * (envelope + np.swapaxes(envelope, -1, -2))
    spectral_scale = np.maximum(
        np.linalg.norm(envelope, ord=2, axis=(-2, -1)), 1.0
    )
    delta = np.maximum(0.0, -stage_worst) + relative_margin * spectral_scale
    margin_eye = np.broadcast_to(
        np.eye(envelope.shape[-1], dtype=envelope.dtype), envelope.shape
    ).copy()
    margin_eye[-1, metric.Exx.shape[-1]:, :] = 0.0
    margin_eye[-1, :, metric.Exx.shape[-1]:] = 0.0
    envelope += delta[:, None, None] * margin_eye
    return split_metric(jnp.asarray(envelope, dtype=metric.Exx.dtype), metric.Exx.shape[-1])


def envelope_trace_ratio(metric: MetricBlocks, rows: NodeRows) -> float:
    numerator = float(np.trace(np.asarray(assemble_metric(metric)), axis1=-2, axis2=-1).sum())
    denominator = float(
        np.trace(
            np.asarray(assemble_metric(exact_gram_metric(rows))), axis1=-2, axis2=-1
        ).sum()
    )
    return numerator / max(denominator, np.finfo(np.float64).eps)


def metric_factor_signature(
    base: BaseQP,
    metric: MetricBlocks,
    rho: float,
    scaling: FamilyScaling | None = None,
) -> str:
    digest = hashlib.sha256()
    arrays = [
        base.Q, base.R, base.M, base.A, base.B,
        metric.Exx, metric.Euu, metric.Exu,
    ]
    if scaling is not None:
        arrays.extend([scaling.Sx, scaling.Su, scaling.row_scale, scaling.objective_scale])
    for value in arrays:
        host = np.ascontiguousarray(np.asarray(jax.device_get(value)))
        digest.update(str(host.shape).encode("ascii"))
        digest.update(host.dtype.str.encode("ascii"))
        digest.update(host.tobytes())
    digest.update(np.asarray(rho, dtype=np.float64).tobytes())
    return digest.hexdigest()


def _variable_magnitudes(
    base: BaseQP,
    nodes: Sequence[NodeRows],
    sx: np.ndarray,
    su: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Q = np.asarray(base.Q) * sx[None, :, None] * sx[None, None, :]
    R = np.asarray(base.R) * su[None, :, None] * su[None, None, :]
    M = np.asarray(base.M) * sx[None, :, None] * su[None, None, :]
    A = (
        np.asarray(base.A)
        * sx[None, None, :]
        / sx[None, :, None]
    )
    B = (
        np.asarray(base.B)
        * su[None, None, :]
        / sx[None, :, None]
    )
    q = np.asarray(base.q) * sx[None, :]
    r = np.asarray(base.r) * su[None, :]
    x_mag = np.maximum(np.max(np.abs(Q), axis=(0, 2)), np.max(np.abs(Q), axis=(0, 1)))
    x_mag = np.maximum(x_mag, np.max(np.abs(M), axis=(0, 2)))
    x_mag = np.maximum(x_mag, np.max(np.abs(q), axis=0))
    x_mag = np.maximum(x_mag, np.max(np.abs(B), axis=(0, 2)))

    u_mag = np.maximum(np.max(np.abs(R), axis=(0, 2)), np.max(np.abs(R), axis=(0, 1)))
    u_mag = np.maximum(u_mag, np.max(np.abs(M), axis=(0, 1)))
    u_mag = np.maximum(u_mag, np.max(np.abs(B), axis=(0, 1)))
    u_mag = np.maximum(u_mag, np.max(np.abs(r), axis=0))

    for node in nodes:
        active = np.asarray(node.active, dtype=bool)
        C = np.where(active[..., None], np.asarray(node.C) * sx, 0.0)
        D = np.where(active[..., None], np.asarray(node.D) * su, 0.0)
        row_norm = np.sqrt(
            np.sum(C * C, axis=-1) + np.sum(D * D, axis=-1)
        )
        inverse_norm = np.where(
            active & (row_norm > 1e-12),
            1.0 / np.maximum(row_norm, 1e-12),
            0.0,
        )
        C = C * inverse_norm[..., None]
        D = D * inverse_norm[..., None]
        x_mag = np.maximum(x_mag, np.max(np.abs(C), axis=(0, 1)))
        u_mag = np.maximum(u_mag, np.max(np.abs(D), axis=(0, 1)))

    dynamics_row = np.maximum(np.max(np.abs(A), axis=(0, 2)), 1e-12)
    dynamics_column = np.maximum(np.max(np.abs(A), axis=(0, 1)), 1e-12)
    dynamics_balance = np.sqrt(dynamics_row / dynamics_column)
    return (
        np.maximum(x_mag, 1e-12),
        np.maximum(u_mag, 1e-12),
        dynamics_balance,
    )


def build_family_ruiz_scaling(
    base: BaseQP,
    nodes: Iterable[NodeRows],
    iterations: int = 5,
) -> FamilyScaling:
    """Build one conservative diagonal equilibration for an entire family."""
    validate_base_qp(base)
    nodes = _nodes_tuple(nodes)
    for node in nodes:
        validate_node_rows(base, node)
    nx = base.Q.shape[-1]
    nu = base.R.shape[-1]
    sx = np.ones(nx, dtype=np.float64)
    su = np.ones(nu, dtype=np.float64)
    for _ in range(iterations):
        x_mag, u_mag, dynamics_balance = _variable_magnitudes(
            base, nodes, sx, su
        )
        x_update = np.clip(
            dynamics_balance / np.sqrt(x_mag), 0.1, 10.0
        )
        u_update = np.clip(1.0 / np.sqrt(u_mag), 0.1, 10.0)
        sx = np.clip(sx * x_update, 1e-8, 1e8)
        su = np.clip(su * u_update, 1e-8, 1e8)
        if max(np.max(np.abs(np.log(x_update))), np.max(np.abs(np.log(u_update)))) < 1e-3:
            break

    T = base.A.shape[0]
    m_cap = nodes[0].C.shape[1]
    row_norm = np.zeros((T + 1, m_cap), dtype=np.float64)
    for node in nodes:
        if node.C.shape[1] != m_cap:
            raise ValueError("all family nodes must use the same m_cap")
        active = np.asarray(node.active, dtype=bool)
        C = np.asarray(node.C) * sx
        D = np.asarray(node.D) * su
        norm = np.sqrt(np.sum(C * C, axis=-1) + np.sum(D * D, axis=-1))
        row_norm = np.maximum(row_norm, np.where(active, norm, 0.0))
    row_scale = np.ones_like(row_norm)
    nonzero = row_norm > 1e-12
    row_scale[nonzero] = np.clip(1.0 / row_norm[nonzero], 1e-6, 1e6)
    return FamilyScaling(
        Sx=jnp.asarray(sx, dtype=base.Q.dtype),
        Su=jnp.asarray(su, dtype=base.Q.dtype),
        row_scale=jnp.asarray(row_scale, dtype=base.Q.dtype),
        objective_scale=jnp.asarray(1.0, dtype=base.Q.dtype),
    )


def apply_base_scaling(base: BaseQP, scaling: FamilyScaling) -> BaseQP:
    sx = scaling.Sx
    su = scaling.Su
    gamma = scaling.objective_scale
    return BaseQP(
        Q=gamma * base.Q * sx[None, :, None] * sx[None, None, :],
        q=gamma * base.q * sx[None, :],
        R=gamma * base.R * su[None, :, None] * su[None, None, :],
        r=gamma * base.r * su[None, :],
        M=gamma * base.M * sx[None, :, None] * su[None, None, :],
        A=base.A * sx[None, None, :] / sx[None, :, None],
        B=base.B * su[None, None, :] / sx[None, :, None],
        c=base.c / sx[None, :],
    )


def apply_node_scaling(rows: NodeRows, scaling: FamilyScaling) -> NodeRows:
    row_scale = scaling.row_scale
    return NodeRows(
        C=rows.C * scaling.Sx[None, None, :] * row_scale[..., None],
        D=rows.D * scaling.Su[None, None, :] * row_scale[..., None],
        lb=rows.lb * row_scale,
        ub=rows.ub * row_scale,
        active=rows.active,
        schedule_id=rows.schedule_id,
    )


def apply_family_scaling(
    base: BaseQP,
    nodes: Iterable[NodeRows],
    scaling: FamilyScaling,
) -> tuple[BaseQP, tuple[NodeRows, ...]]:
    return apply_base_scaling(base, scaling), tuple(
        apply_node_scaling(node, scaling) for node in nodes
    )


def scale_state(state: MapsState, scaling: FamilyScaling) -> MapsState:
    return MapsState(
        x=state.x / scaling.Sx[None, :],
        u=state.u / scaling.Su[None, :],
        w=state.w * scaling.row_scale,
        y=state.y / scaling.row_scale,
    )


def unscale_state(state: MapsState, scaling: FamilyScaling) -> MapsState:
    return MapsState(
        x=state.x * scaling.Sx[None, :],
        u=state.u * scaling.Su[None, :],
        w=state.w / scaling.row_scale,
        y=state.y * scaling.row_scale,
    )


def unscale_result(result: MapsResult, scaling: FamilyScaling) -> MapsResult:
    state = unscale_state(
        MapsState(result.x, result.u, result.w, result.y), scaling
    )
    objective_scale = scaling.objective_scale
    return result._replace(
        x=state.x,
        u=state.u,
        w=state.w,
        y=state.y,
        objective=result.objective / objective_scale,
    )


def _factor_jitter(
    base: BaseQP,
    metric: MetricBlocks,
    rho: float,
    jitter_max: float,
) -> float:
    R_pad = np.concatenate(
        [np.asarray(base.R), np.zeros((1,) + base.R.shape[1:], dtype=np.asarray(base.R).dtype)],
        axis=0,
    )
    Euu = np.asarray(metric.Euu)
    control_blocks = R_pad[:-1] + float(rho) * Euu[:-1]
    minimum = min(
        float(np.linalg.eigvalsh(0.5 * (block + block.T))[0])
        for block in control_blocks
    )
    target = 1e-10 * max(1.0, float(np.max(np.abs(control_blocks))))
    jitter = max(0.0, target - minimum)
    if jitter > jitter_max:
        raise NumericalFactorError(
            f"required control jitter {jitter:.3e} exceeds {jitter_max:.3e}"
        )
    return jitter


def _factor_jitter_device(
    base: BaseQP,
    metric: MetricBlocks,
    rho: Array | float,
) -> Array:
    """Compute the serial factor jitter rule without leaving the device."""
    dtype = base.R.dtype
    rho = jnp.asarray(rho, dtype=dtype)
    control_blocks = base.R + rho * metric.Euu[:-1]
    control_blocks = 0.5 * (
        control_blocks + jnp.swapaxes(control_blocks, -1, -2)
    )
    minimum = jnp.min(jnp.linalg.eigvalsh(control_blocks)[..., 0])
    scale = jnp.maximum(
        jnp.asarray(1.0, dtype=dtype),
        jnp.max(jnp.abs(control_blocks)),
    )
    target = jnp.asarray(1e-10, dtype=dtype) * scale
    return jnp.maximum(jnp.asarray(0.0, dtype=dtype), target - minimum)


def _metric_is_finite(metric: MetricBlocks) -> Array:
    return (
        jnp.all(jnp.isfinite(metric.Exx))
        & jnp.all(jnp.isfinite(metric.Euu))
        & jnp.all(jnp.isfinite(metric.Exu))
    )


def _select_metric(
    condition: Array,
    selected: MetricBlocks,
    fallback: MetricBlocks,
) -> MetricBlocks:
    return jax.tree.map(
        lambda value, fallback_value: jnp.where(
            condition, value, fallback_value
        ),
        selected,
        fallback,
    )


def build_exact_polish_metric_factor_batch_kernel():
    """Build same-shape node-specific exact metrics and factors on device.

    The outer batch axis is independent of the stage axis used by TVLQR/PAS.
    A lane with invalid metric data, excessive jitter, or a non-finite factor
    returns ``valid=False`` and safe zero-metric fallback inputs. Callers must
    gate every result from such a lane on the returned diagnostics.
    """

    def build_batch(base, rows, rho, jitter_max):
        dtype = base.Q.dtype
        rho = jnp.asarray(rho, dtype=dtype)
        jitter_max = jnp.asarray(jitter_max, dtype=dtype)
        zero = zero_metric(base)
        fallback_jitter = _factor_jitter_device(base, zero, rho)
        fallback_jitter = jnp.where(
            jnp.isfinite(fallback_jitter),
            fallback_jitter,
            jnp.asarray(0.0, dtype=dtype),
        )
        fallback_factor = precompute_metric_factors(
            base.Q,
            base.q,
            base.R,
            base.r,
            base.M,
            base.A,
            base.B,
            base.c,
            zero.Exx,
            zero.Euu,
            zero.Exu,
            rho,
            jitter=fallback_jitter,
        )
        base_finite = jnp.all(
            jnp.stack(
                tuple(
                    jnp.all(jnp.isfinite(value))
                    for value in (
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
            )
        )
        shared_inputs_valid = (
            base_finite
            & jnp.isfinite(rho)
            & jnp.isfinite(jitter_max)
            & (jitter_max >= 0.0)
        )

        def build_one(node):
            exact_metric = exact_gram_metric(node)
            input_finite = shared_inputs_valid & _metric_is_finite(exact_metric)
            finite_metric = _select_metric(input_finite, exact_metric, zero)
            required_jitter = _factor_jitter_device(base, finite_metric, rho)
            reported_jitter = jnp.where(
                input_finite,
                required_jitter,
                jnp.asarray(jnp.inf, dtype=dtype),
            )
            jitter_within_limit = (
                input_finite
                & jnp.isfinite(required_jitter)
                & (required_jitter <= jitter_max)
            )
            factor_metric = _select_metric(
                jitter_within_limit,
                finite_metric,
                zero,
            )
            factor_jitter = jnp.where(
                jitter_within_limit,
                required_jitter,
                fallback_jitter,
            )
            candidate_factor = precompute_metric_factors(
                base.Q,
                base.q,
                base.R,
                base.r,
                base.M,
                base.A,
                base.B,
                base.c,
                factor_metric.Exx,
                factor_metric.Euu,
                factor_metric.Exu,
                rho,
                jitter=factor_jitter,
            )
            factor_finite = jnp.all(
                jnp.isfinite(candidate_factor.control_cholesky)
            )
            valid = jitter_within_limit & factor_finite
            safe_metric = _select_metric(valid, exact_metric, zero)
            safe_factor = jax.tree.map(
                lambda value, fallback_value: jnp.where(
                    valid, value, fallback_value
                ),
                candidate_factor,
                fallback_factor,
            )
            return safe_metric, safe_factor, MetricFactorBuildInfo(
                input_finite=input_finite,
                required_jitter=reported_jitter,
                jitter_within_limit=jitter_within_limit,
                factor_finite=factor_finite,
                valid=valid,
            )

        return jax.vmap(build_one)(rows)

    return jax.jit(build_batch)


def build_metric_factor(
    base: BaseQP,
    metric: MetricBlocks,
    rho: float,
    *,
    jitter_max: float = 1e-6,
) -> MetricFactor:
    validate_base_qp(base)
    arrays = [base.Q, base.q, base.R, base.r, base.M, base.A, base.B, base.c]
    arrays.extend([metric.Exx, metric.Euu, metric.Exu])
    if not all(np.all(np.isfinite(np.asarray(value))) for value in arrays):
        raise NumericalFactorError("base QP and metric must contain finite values")
    jitter = _factor_jitter(base, metric, rho, jitter_max)
    factor = precompute_metric_factors(
        base.Q,
        base.q,
        base.R,
        base.r,
        base.M,
        base.A,
        base.B,
        base.c,
        metric.Exx,
        metric.Euu,
        metric.Exu,
        rho,
        jitter=jitter,
    )
    if not np.all(np.isfinite(np.asarray(jax.device_get(factor.control_cholesky)))):
        raise NumericalFactorError("control Schur Cholesky is not finite")
    return factor


def build_factor_ladder(
    base: BaseQP,
    metric: MetricBlocks,
    cfg: MapsConfig,
) -> tuple[MetricFactor, ...]:
    return tuple(
        build_metric_factor(base, metric, rho, jitter_max=cfg.jitter_max)
        for rho in cfg.rho_ladder
    )


def _pad_r(base: BaseQP) -> Array:
    return jnp.pad(base.r, ((0, 1), (0, 0)))


def initialize_maps_state(
    base: BaseQP,
    rows: NodeRows,
    *,
    x: Array | None = None,
    u: Array | None = None,
) -> MapsState:
    T = base.A.shape[0]
    nu = base.R.shape[-1]
    if u is None:
        u = jnp.zeros((T + 1, nu), dtype=base.Q.dtype)
    elif u.shape == (T, nu):
        u = jnp.pad(u, ((0, 1), (0, 0)))
    if x is None:
        def rollout_step(x_t, inputs):
            A_t, B_t, c_t, u_t = inputs
            x_next = A_t @ x_t + B_t @ u_t + c_t
            return x_next, x_next

        _, tail = lax.scan(
            rollout_step,
            base.c[0],
            (base.A, base.B, base.c[1:], u[:-1]),
        )
        x = jnp.concatenate([base.c[0][None, :], tail], axis=0)
    g = apply_rows(rows, x, u)
    projected = jnp.clip(g, rows.lb, rows.ub)
    w = jnp.where(rows.active, projected, 0.0)
    y = jnp.zeros_like(w)
    return MapsState(x=x, u=u, w=w, y=y)


def semi_proximal_linear_terms(
    base: BaseQP,
    rows: NodeRows,
    metric: MetricBlocks,
    state: MapsState,
    rho: Array,
    jitter: Array | float = 0.0,
) -> tuple[Array, Array]:
    g_previous = apply_rows(rows, state.x, state.u)
    shifted = jnp.where(rows.active, g_previous + state.y - state.w, 0.0)
    row_x, row_u = row_adjoint(rows, shifted)
    metric_x, metric_u = metric_apply(metric, state.x, state.u)
    q_linear = base.q + rho * row_x - rho * metric_x
    r_linear = (
        _pad_r(base)
        + rho * row_u
        - rho * metric_u
        - jnp.asarray(jitter, dtype=base.Q.dtype) * state.u
    )
    return q_linear, r_linear


def _masked_inf_norm(value: Array, mask: Array) -> Array:
    return jnp.max(jnp.where(mask, jnp.abs(value), 0.0))


def _maps_residuals(
    rows: NodeRows,
    metric: MetricBlocks,
    previous: MapsState,
    current: MapsState,
    rho: Array,
    eps_abs: float,
    eps_rel: float,
    jitter: Array | float = 0.0,
) -> MapsIterationInfo:
    g = apply_rows(rows, current.x, current.u)
    primal = _masked_inf_norm(g - current.w, rows.active)

    delta_x = current.x - previous.x
    delta_u = current.u - previous.u
    delta_w = current.w - previous.w
    metric_x, metric_u = metric_apply(metric, delta_x, delta_u)
    row_delta = apply_rows(rows, delta_x, delta_u)
    gram_x, gram_u = row_adjoint(rows, row_delta)
    w_x, w_u = row_adjoint(rows, delta_w)
    dual_x = rho * (w_x + metric_x - gram_x)
    dual_u = (
        rho * (w_u + metric_u - gram_u)
        + jnp.asarray(jitter, dtype=current.u.dtype) * delta_u
    )
    dual = jnp.maximum(jnp.max(jnp.abs(dual_x)), jnp.max(jnp.abs(dual_u)))

    g_norm = _masked_inf_norm(g, rows.active)
    w_norm = _masked_inf_norm(current.w, rows.active)
    dual_y_x, dual_y_u = row_adjoint(rows, rho * current.y)
    dual_scale = jnp.maximum(
        jnp.max(jnp.abs(dual_y_x)), jnp.max(jnp.abs(dual_y_u))
    )
    eps_primal = eps_abs + eps_rel * jnp.maximum(g_norm, w_norm)
    eps_dual = eps_abs + eps_rel * dual_scale
    finite = jnp.logical_and(
        jnp.all(jnp.isfinite(current.x)),
        jnp.logical_and(
            jnp.all(jnp.isfinite(current.u)),
            jnp.logical_and(
                jnp.all(jnp.isfinite(current.w)),
                jnp.logical_and(
                    jnp.all(jnp.isfinite(current.y)),
                    jnp.logical_and(jnp.isfinite(primal), jnp.isfinite(dual)),
                ),
            ),
        ),
    )
    return MapsIterationInfo(primal, dual, eps_primal, eps_dual, finite)


def maps_iteration(
    base: BaseQP,
    rows: NodeRows,
    metric: MetricBlocks,
    factor: MetricFactor,
    state: MapsState,
    cfg: MapsConfig,
) -> tuple[MapsState, MapsIterationInfo]:
    q_linear, r_linear = semi_proximal_linear_terms(
        base, rows, metric, state, factor.rho, factor.jitter
    )
    x_new, u_new, _ = solve_affine_with_metric_factors(
        factor, q_linear, r_linear
    )
    g_new = apply_rows(rows, x_new, u_new)
    projected = jnp.clip(g_new + state.y, rows.lb, rows.ub)
    w_new = jnp.where(rows.active, projected, 0.0)
    y_new = jnp.where(rows.active, state.y + g_new - w_new, 0.0)
    new_state = MapsState(x=x_new, u=u_new, w=w_new, y=y_new)
    info = _maps_residuals(
        rows,
        metric,
        state,
        new_state,
        factor.rho,
        cfg.eps_abs,
        cfg.eps_rel,
        factor.jitter,
    )
    return new_state, info


def quadratic_objective(base: BaseQP, x: Array, u: Array) -> Array:
    stage_u = u[:-1]
    state_cost = 0.5 * jnp.einsum("ti,tij,tj->", x, base.Q, x)
    state_linear = jnp.einsum("ti,ti->", base.q, x)
    control_cost = 0.5 * jnp.einsum("ti,tij,tj->", stage_u, base.R, stage_u)
    control_linear = jnp.einsum("ti,ti->", base.r, stage_u)
    cross = jnp.einsum("ti,tij,tj->", x[:-1], base.M, stage_u)
    return state_cost + state_linear + control_cost + control_linear + cross


def quadratic_objective_roundoff_bound(base: BaseQP, x: Array, u: Array) -> Array:
    """Forward-error allowance for evaluating the quadratic objective in FP64."""
    stage_u = u[:-1]
    scale = (
        0.5
        * jnp.einsum("ti,tij,tj->", jnp.abs(x), jnp.abs(base.Q), jnp.abs(x))
        + jnp.einsum("ti,ti->", jnp.abs(base.q), jnp.abs(x))
        + 0.5
        * jnp.einsum(
            "ti,tij,tj->",
            jnp.abs(stage_u),
            jnp.abs(base.R),
            jnp.abs(stage_u),
        )
        + jnp.einsum("ti,ti->", jnp.abs(base.r), jnp.abs(stage_u))
        + jnp.einsum(
            "ti,tij,tj->",
            jnp.abs(x[:-1]),
            jnp.abs(base.M),
            jnp.abs(stage_u),
        )
    )
    operation_count = float(
        8
        * (base.A.shape[0] + 1)
        * (
            base.Q.shape[-1] * base.Q.shape[-1]
            + base.R.shape[-1] * base.R.shape[-1]
            + base.Q.shape[-1] * base.R.shape[-1]
            + 1
        )
    )
    unit_roundoff = jnp.asarray(jnp.finfo(base.Q.dtype).eps, dtype=base.Q.dtype)
    numerator = operation_count * unit_roundoff
    gamma = numerator / jnp.maximum(1.0 - numerator, 0.5)
    bound = 4.0 * gamma * jnp.maximum(1.0, scale)
    bound = jnp.nextafter(bound, jnp.asarray(jnp.inf, dtype=base.Q.dtype))
    return jnp.where(
        jnp.asarray(jnp.finfo(base.Q.dtype).bits >= 64),
        bound,
        jnp.asarray(jnp.inf, dtype=base.Q.dtype),
    )


def conservative_stage_strong_convexity(base: BaseQP) -> float:
    """Return a roundoff-deflated lower bound for the reduced control Hessian."""
    Q = np.asarray(jax.device_get(base.Q), dtype=np.float64)
    R = np.asarray(jax.device_get(base.R), dtype=np.float64)
    M = np.asarray(jax.device_get(base.M), dtype=np.float64)
    candidates: list[float] = []
    for stage in range(R.shape[0]):
        block = np.block(
            [
                [Q[stage], M[stage]],
                [M[stage].T, R[stage]],
            ]
        )
        eigenvalues = np.linalg.eigvalsh(0.5 * (block + block.T))
        scale = max(1.0, float(np.linalg.norm(block, ord=2)))
        rounding = 64.0 * np.finfo(np.float64).eps * block.shape[0] * scale
        candidates.append(float(eigenvalues[0] - rounding))
    terminal = 0.5 * (Q[-1] + Q[-1].T)
    terminal_eigenvalues = np.linalg.eigvalsh(terminal)
    terminal_scale = max(1.0, float(np.linalg.norm(terminal, ord=2)))
    terminal_rounding = (
        64.0 * np.finfo(np.float64).eps * terminal.shape[0] * terminal_scale
    )
    if terminal_eigenvalues[0] - terminal_rounding < 0.0:
        return 0.0
    return max(0.0, min(candidates))


def _reduced_lagrangian_gradient(
    base: BaseQP,
    x: Array,
    u: Array,
    q_linear: Array,
    r_linear: Array,
) -> Array:
    stage_u = u[:-1]
    state_gradient = jnp.einsum("tij,tj->ti", base.Q, x) + q_linear
    state_gradient = state_gradient.at[:-1].add(
        jnp.einsum("tij,tj->ti", base.M, stage_u)
    )
    control_gradient = (
        jnp.einsum("tij,tj->ti", base.R, stage_u)
        + r_linear[:-1]
        + jnp.einsum("tji,tj->ti", base.M, x[:-1])
    )

    def step(costate_next, elems):
        At, Bt, state_grad_t, control_grad_t = elems
        reduced_gradient = control_grad_t + Bt.T @ costate_next
        costate = state_grad_t + At.T @ costate_next
        return costate, reduced_gradient

    _, reduced_gradient = lax.scan(
        step,
        state_gradient[-1],
        (base.A, base.B, state_gradient[:-1], control_gradient),
        reverse=True,
    )
    return reduced_gradient


def evaluate_dual_lower_bound(
    base: BaseQP,
    rows: NodeRows,
    multiplier: Array,
    unconstrained_factor: MetricFactor,
    strong_convexity: float | Array,
) -> DualLowerBound:
    """Evaluate a roundoff-deflated quadratic dual lower bound."""
    multiplier = jnp.where(rows.active, multiplier, 0.0)
    row_x, row_u = row_adjoint(rows, multiplier)
    q_linear = base.q + row_x
    r_linear = _pad_r(base) + row_u
    _, u, _ = solve_affine_with_metric_factors(
        unconstrained_factor,
        q_linear,
        r_linear,
    )

    dtype = base.Q.dtype
    operation_count = float(
        16
        * (base.A.shape[0] + 1)
        * (
            base.Q.shape[-1] * base.Q.shape[-1]
            + base.R.shape[-1] * base.R.shape[-1]
            + base.Q.shape[-1] * base.R.shape[-1]
            + rows.C.shape[1]
            * (base.Q.shape[-1] + base.R.shape[-1])
            + 1
        )
    )
    unit_roundoff = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    gamma_numerator = operation_count * unit_roundoff
    roundoff_valid = gamma_numerator < 0.25
    gamma = gamma_numerator / jnp.maximum(1.0 - gamma_numerator, 0.5)
    inflation = 8.0 * gamma

    def rollout_step(carry, inputs):
        x_t, error_t = carry
        A_t, B_t, c_t, u_t = inputs
        x_next = A_t @ x_t + B_t @ u_t + c_t
        magnitude = (
            jnp.abs(A_t) @ (jnp.abs(x_t) + error_t)
            + jnp.abs(B_t) @ jnp.abs(u_t)
            + jnp.abs(c_t)
        )
        error_next = jnp.abs(A_t) @ error_t + inflation * magnitude
        return (x_next, error_next), (x_next, error_next)

    _, (x_tail, error_tail) = lax.scan(
        rollout_step,
        (base.c[0], jnp.zeros_like(base.c[0])),
        (base.A, base.B, base.c[1:], u[:-1]),
    )
    x = jnp.concatenate((base.c[0][None], x_tail), axis=0)
    x_error = jnp.concatenate(
        (jnp.zeros_like(base.c[0])[None], error_tail),
        axis=0,
    )
    x_magnitude = jnp.abs(x) + x_error
    u_magnitude = jnp.abs(u[:-1])
    row_values = apply_rows(rows, x, u)
    lagrangian_value = quadratic_objective(base, x, u) + jnp.sum(
        multiplier * row_values
    )

    positive = jnp.maximum(multiplier, 0.0)
    negative = jnp.minimum(multiplier, 0.0)
    upper_finite = jnp.isfinite(rows.ub)
    lower_finite = jnp.isfinite(rows.lb)
    upper_terms = jnp.where(upper_finite, rows.ub * positive, 0.0)
    lower_terms = jnp.where(lower_finite, rows.lb * negative, 0.0)
    box_support = jnp.sum(upper_terms) + jnp.sum(lower_terms)
    support_scale = jnp.maximum(
        1.0,
        jnp.sum(jnp.abs(upper_terms)) + jnp.sum(jnp.abs(lower_terms)),
    )
    multiplier_domain_valid = (
        jnp.max(jnp.where(upper_finite, 0.0, positive)) == 0.0
    ) & (jnp.max(jnp.where(lower_finite, 0.0, -negative)) == 0.0)

    reduced_gradient = _reduced_lagrangian_gradient(
        base,
        x,
        u,
        q_linear,
        r_linear,
    )
    residual_l2 = jnp.linalg.norm(reduced_gradient.reshape(-1), ord=2)

    abs_multiplier = jnp.abs(multiplier)
    row_x_scale = jnp.einsum("tmi,tm->ti", jnp.abs(rows.C), abs_multiplier)
    row_u_scale = jnp.einsum("tmi,tm->ti", jnp.abs(rows.D), abs_multiplier)
    state_gradient_scale = (
        jnp.einsum("tij,tj->ti", jnp.abs(base.Q), x_magnitude)
        + jnp.abs(base.q)
        + row_x_scale
    )
    state_gradient_scale = state_gradient_scale.at[:-1].add(
        jnp.einsum("tij,tj->ti", jnp.abs(base.M), u_magnitude)
    )
    control_gradient_scale = (
        jnp.einsum("tij,tj->ti", jnp.abs(base.R), u_magnitude)
        + jnp.abs(base.r)
        + row_u_scale[:-1]
        + jnp.einsum("tji,tj->ti", jnp.abs(base.M), x_magnitude[:-1])
    )
    state_gradient_input_error = jnp.einsum(
        "tij,tj->ti",
        jnp.abs(base.Q),
        x_error,
    )
    control_gradient_input_error = jnp.einsum(
        "tji,tj->ti",
        jnp.abs(base.M),
        x_error[:-1],
    )

    def gradient_error_step(carry, elems):
        costate_scale_next, costate_error_next = carry
        (
            A_t,
            B_t,
            state_scale_t,
            control_scale_t,
            state_error_t,
            control_error_t,
        ) = elems
        gradient_scale = control_scale_t + B_t.T @ costate_scale_next
        costate_scale = state_scale_t + A_t.T @ costate_scale_next
        gradient_error = (
            control_error_t
            + B_t.T @ costate_error_next
            + inflation * gradient_scale
        )
        costate_error = (
            state_error_t
            + A_t.T @ costate_error_next
            + inflation * costate_scale
        )
        return (costate_scale, costate_error), gradient_error

    terminal_costate_scale = state_gradient_scale[-1]
    terminal_costate_error = (
        state_gradient_input_error[-1]
        + inflation * terminal_costate_scale
    )
    _, gradient_error = lax.scan(
        gradient_error_step,
        (terminal_costate_scale, terminal_costate_error),
        (
            jnp.abs(base.A),
            jnp.abs(base.B),
            state_gradient_scale[:-1],
            control_gradient_scale,
            state_gradient_input_error[:-1],
            control_gradient_input_error,
        ),
        reverse=True,
    )
    gradient_error_l2 = jnp.linalg.norm(gradient_error.reshape(-1), ord=2)
    gradient_upper_l2 = jnp.nextafter(
        (residual_l2 + gradient_error_l2) * (1.0 + 8.0 * unit_roundoff),
        jnp.asarray(jnp.inf, dtype=dtype),
    )
    strong_convexity = jnp.asarray(strong_convexity, dtype=base.Q.dtype)
    correction = jnp.nextafter(
        (
            0.5
            * gradient_upper_l2
            * gradient_upper_l2
            / jnp.maximum(strong_convexity, jnp.finfo(base.Q.dtype).tiny)
        )
        * (1.0 + 8.0 * unit_roundoff),
        jnp.asarray(jnp.inf, dtype=dtype),
    )

    state_quadratic_scale = 0.5 * jnp.einsum(
        "ti,tij,tj->",
        x_magnitude,
        jnp.abs(base.Q),
        x_magnitude,
    )
    state_linear_scale = jnp.einsum(
        "ti,ti->",
        jnp.abs(base.q),
        x_magnitude,
    )
    control_quadratic_scale = 0.5 * jnp.einsum(
        "ti,tij,tj->",
        u_magnitude,
        jnp.abs(base.R),
        u_magnitude,
    )
    control_linear_scale = jnp.einsum(
        "ti,ti->",
        jnp.abs(base.r),
        u_magnitude,
    )
    cross_scale = jnp.einsum(
        "ti,tij,tj->",
        x_magnitude[:-1],
        jnp.abs(base.M),
        u_magnitude,
    )
    row_value_scale = (
        jnp.einsum("tmi,ti->tm", jnp.abs(rows.C), x_magnitude)
        + jnp.einsum(
            "tmi,ti->tm",
            jnp.abs(rows.D),
            jnp.abs(u),
        )
    )
    row_lagrangian_scale = jnp.sum(abs_multiplier * row_value_scale)
    lagrangian_scale = jnp.maximum(
        1.0,
        state_quadratic_scale
        + state_linear_scale
        + control_quadratic_scale
        + control_linear_scale
        + cross_scale
        + row_lagrangian_scale,
    )

    state_quadratic_error = 0.5 * (
        jnp.einsum("ti,tij,tj->", x_error, jnp.abs(base.Q), jnp.abs(x))
        + jnp.einsum("ti,tij,tj->", jnp.abs(x), jnp.abs(base.Q), x_error)
        + jnp.einsum("ti,tij,tj->", x_error, jnp.abs(base.Q), x_error)
    )
    state_linear_error = jnp.einsum(
        "ti,ti->",
        jnp.abs(base.q),
        x_error,
    )
    cross_error = jnp.einsum(
        "ti,tij,tj->",
        x_error[:-1],
        jnp.abs(base.M),
        u_magnitude,
    )
    row_state_error = jnp.sum(
        abs_multiplier
        * jnp.einsum("tmi,ti->tm", jnp.abs(rows.C), x_error)
    )
    base_roundoff_bound = (
        state_quadratic_error
        + state_linear_error
        + cross_error
        + row_state_error
        + inflation * (lagrangian_scale + support_scale)
    )
    final_arithmetic_scale = jnp.maximum(
        1.0,
        jnp.abs(lagrangian_value)
        + jnp.abs(box_support)
        + jnp.abs(correction)
        + jnp.abs(base_roundoff_bound),
    )
    roundoff_bound = jnp.nextafter(
        base_roundoff_bound
        + 16.0 * unit_roundoff * final_arithmetic_scale,
        jnp.asarray(jnp.inf, dtype=dtype),
    )
    candidate = jnp.nextafter(
        lagrangian_value - box_support - correction - roundoff_bound,
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    finite = (
        jnp.all(jnp.isfinite(x))
        & jnp.all(jnp.isfinite(u))
        & jnp.isfinite(lagrangian_value)
        & jnp.isfinite(box_support)
        & jnp.isfinite(residual_l2)
        & jnp.isfinite(gradient_error_l2)
        & jnp.isfinite(correction)
        & jnp.isfinite(roundoff_bound)
    )
    precision_valid = jnp.asarray(jnp.finfo(base.Q.dtype).bits >= 64)
    valid = (
        finite
        & multiplier_domain_valid
        & (strong_convexity > 0.0)
        & precision_valid
        & roundoff_valid
    )
    value = jnp.where(
        valid,
        candidate,
        jnp.asarray(-jnp.inf, dtype=base.Q.dtype),
    )
    return DualLowerBound(
        value=value,
        valid=valid,
        lagrangian_value=lagrangian_value,
        box_support=box_support,
        stationarity_residual_l2=residual_l2,
        stationarity_error_l2=gradient_error_l2,
        correction=correction,
        roundoff_bound=roundoff_bound,
    )


def build_dual_bound_batch_kernel():
    return jax.jit(
        jax.vmap(evaluate_dual_lower_bound, in_axes=(None, 0, 0, None, None))
    )


def solve_maps_node(
    cfg: MapsConfig,
    base: BaseQP,
    rows: NodeRows,
    metric: MetricBlocks,
    factor: MetricFactor,
    initial_state: MapsState | None = None,
    *,
    iteration_limit: int | None = None,
    screened: bool = False,
) -> MapsResult:
    limit = cfg.max_iterations if iteration_limit is None else iteration_limit
    state0 = initialize_maps_state(base, rows) if initial_state is None else initial_state
    finite0 = (
        jnp.all(jnp.isfinite(state0.x))
        & jnp.all(jnp.isfinite(state0.u))
        & jnp.all(jnp.isfinite(state0.w))
        & jnp.all(jnp.isfinite(state0.y))
    )
    scalar_inf = jnp.asarray(jnp.inf, dtype=base.Q.dtype)

    def body(carry):
        iteration, state, _, _, _, _, _, _ = carry
        new_state, info = maps_iteration(base, rows, metric, factor, state, cfg)
        converged = (
            (info.primal_residual <= info.eps_primal)
            & (info.dual_residual <= info.eps_dual)
            & info.finite
        )
        return (
            iteration + 1,
            new_state,
            info.primal_residual,
            info.dual_residual,
            info.eps_primal,
            info.eps_dual,
            info.finite,
            converged,
        )

    def condition(carry):
        iteration, _, _, _, _, _, finite, converged = carry
        return (iteration < limit) & finite & ~converged

    initial = (
        jnp.asarray(0, dtype=jnp.int32),
        state0,
        scalar_inf,
        scalar_inf,
        scalar_inf,
        scalar_inf,
        finite0,
        jnp.asarray(False),
    )
    output = lax.while_loop(condition, body, initial)
    iterations, state, primal, dual, _, _, finite, converged = output
    if screened:
        status = jnp.where(
            finite,
            jnp.asarray(MapsStatus.SCREENED, dtype=jnp.int32),
            jnp.asarray(MapsStatus.UNKNOWN_NUMERICAL, dtype=jnp.int32),
        )
    else:
        status = jnp.where(
            ~finite,
            jnp.asarray(MapsStatus.UNKNOWN_NUMERICAL, dtype=jnp.int32),
            jnp.where(
                converged,
                jnp.asarray(MapsStatus.QP_CONVERGED, dtype=jnp.int32),
                jnp.asarray(MapsStatus.MAX_ITER, dtype=jnp.int32),
            ),
        )
    objective = jnp.where(
        finite,
        quadratic_objective(base, state.x, state.u),
        jnp.asarray(jnp.inf, dtype=base.Q.dtype),
    )
    return MapsResult(
        x=state.x,
        u=state.u,
        w=state.w,
        y=state.y,
        iterations=iterations,
        primal_residual=primal,
        dual_residual=dual,
        status=status,
        objective=objective,
    )


def stack_nodes(nodes: Iterable[NodeRows]) -> NodeRows:
    nodes = _nodes_tuple(nodes)
    return NodeRows(
        C=jnp.stack([node.C for node in nodes]),
        D=jnp.stack([node.D for node in nodes]),
        lb=jnp.stack([node.lb for node in nodes]),
        ub=jnp.stack([node.ub for node in nodes]),
        active=jnp.stack([node.active for node in nodes]),
        schedule_id=jnp.asarray([node.schedule_id for node in nodes], dtype=jnp.int32),
    )


def build_maps_batch_kernel(
    cfg: MapsConfig,
    *,
    iteration_limit: int | None = None,
    screened: bool = False,
):
    solve_one = lambda base, rows, metric, factor: solve_maps_node(
        cfg,
        base,
        rows,
        metric,
        factor,
        iteration_limit=iteration_limit,
        screened=screened,
    )
    return jax.jit(
        jax.vmap(solve_one, in_axes=(None, 0, None, None))
    )


def build_maps_heterogeneous_batch_kernel(
    cfg: MapsConfig,
    *,
    iteration_limit: int | None = None,
):
    """Batch nodes that each carry their own metric, factor, and warm state."""
    solve_one = lambda base, rows, metric, factor, state: solve_maps_node(
        cfg,
        base,
        rows,
        metric,
        factor,
        state,
        iteration_limit=iteration_limit,
    )
    return jax.jit(
        jax.vmap(solve_one, in_axes=(None, 0, 0, 0, 0))
    )


def solve_maps_probe_candidate_node(
    cfg: MapsConfig,
    base: BaseQP,
    rows: NodeRows,
    metric: MetricBlocks,
    factor: MetricFactor,
    initial_state: MapsState | None = None,
    *,
    iteration_limit: int | None = None,
    candidate_warmup: int = 8,
    candidate_frequency: int = 4,
) -> MapsProbeCandidate:
    """Generate primal, dual, and Farkas candidates without certifying them."""
    if candidate_warmup < 1:
        raise ValueError("candidate_warmup must be positive")
    if candidate_frequency < 1:
        raise ValueError("candidate_frequency must be positive")
    limit = cfg.max_iterations if iteration_limit is None else iteration_limit
    state0 = initialize_maps_state(base, rows) if initial_state is None else initial_state
    finite0 = (
        jnp.all(jnp.isfinite(state0.x))
        & jnp.all(jnp.isfinite(state0.u))
        & jnp.all(jnp.isfinite(state0.w))
        & jnp.all(jnp.isfinite(state0.y))
    )
    scalar_inf = jnp.asarray(jnp.inf, dtype=base.Q.dtype)
    zero_ray = jnp.zeros_like(state0.y)

    def body(carry):
        iteration, state, _, _, finite, _, candidate_ray = carry
        new_state, info = maps_iteration(base, rows, metric, factor, state, cfg)
        converged = (
            (info.primal_residual <= info.eps_primal)
            & (info.dual_residual <= info.eps_dual)
            & info.finite
        )
        completed = iteration + 1
        check = (
            (completed >= candidate_warmup)
            & ((completed - candidate_warmup) % candidate_frequency == 0)
        )
        raw_ray = factor.rho * (new_state.y - state.y)
        ray_norm = jnp.linalg.norm(raw_ray.reshape(-1), ord=jnp.inf)
        normalized_ray = raw_ray / jnp.maximum(
            ray_norm,
            jnp.finfo(raw_ray.dtype).tiny,
        )
        candidate_ray = jnp.where(check, normalized_ray, candidate_ray)
        ray_finite = jnp.all(jnp.isfinite(candidate_ray))
        return (
            completed,
            new_state,
            info.primal_residual,
            info.dual_residual,
            finite & info.finite & ray_finite,
            converged,
            candidate_ray,
        )

    def condition(carry):
        iteration, _, _, _, finite, converged, _ = carry
        return (iteration < limit) & finite & ~converged

    initial = (
        jnp.asarray(0, dtype=jnp.int32),
        state0,
        scalar_inf,
        scalar_inf,
        finite0,
        jnp.asarray(False),
        zero_ray,
    )
    output = lax.while_loop(condition, body, initial)
    iterations, state, primal, dual, finite, converged, candidate_ray = output
    status = jnp.where(
        ~finite,
        jnp.asarray(MapsStatus.UNKNOWN_NUMERICAL, dtype=jnp.int32),
        jnp.where(
            converged,
            jnp.asarray(MapsStatus.QP_CONVERGED, dtype=jnp.int32),
            jnp.asarray(MapsStatus.MAX_ITER, dtype=jnp.int32),
        ),
    )
    objective = jnp.where(
        finite,
        quadratic_objective(base, state.x, state.u),
        jnp.asarray(jnp.inf, dtype=base.Q.dtype),
    )
    return MapsProbeCandidate(
        MapsResult(
            x=state.x,
            u=state.u,
            w=state.w,
            y=state.y,
            iterations=iterations,
            primal_residual=primal,
            dual_residual=dual,
            status=status,
            objective=objective,
        ),
        candidate_ray,
    )


def build_maps_probe_candidate_batch_kernel(
    cfg: MapsConfig,
    *,
    iteration_limit: int | None = None,
    candidate_warmup: int = 8,
    candidate_frequency: int = 4,
):
    solve_one = lambda base, rows, metric, factor: solve_maps_probe_candidate_node(
        cfg,
        base,
        rows,
        metric,
        factor,
        iteration_limit=iteration_limit,
        candidate_warmup=candidate_warmup,
        candidate_frequency=candidate_frequency,
    )
    return jax.jit(jax.vmap(solve_one, in_axes=(None, 0, None, None)))


def solve_maps_probe_node(
    cfg: MapsConfig,
    base: BaseQP,
    rows: NodeRows,
    metric: MetricBlocks,
    factor: MetricFactor,
    initial_state: MapsState | None = None,
    *,
    iteration_limit: int | None = None,
    certificate_warmup: int = 8,
    certificate_frequency: int = 4,
    eps_infeas: float = 1e-7,
    control_lower: Array | None = None,
    control_upper: Array | None = None,
) -> MapsProbeResult:
    """Solve a theory probe and expose an independently checked Farkas ray."""
    if certificate_warmup < 1:
        raise ValueError("certificate_warmup must be positive")
    if certificate_frequency < 1:
        raise ValueError("certificate_frequency must be positive")
    if eps_infeas <= 0.0:
        raise ValueError("eps_infeas must be positive")
    limit = cfg.max_iterations if iteration_limit is None else iteration_limit
    state0 = initialize_maps_state(base, rows) if initial_state is None else initial_state
    zero_ray = jnp.zeros_like(state0.y)
    certificate0 = verify_box_farkas_ray(
        base.A,
        base.B,
        rows.C,
        rows.D,
        base.c,
        rows.lb,
        rows.ub,
        zero_ray,
        atol=eps_infeas,
        rtol=eps_infeas,
        control_lower=control_lower,
        control_upper=control_upper,
    )
    finite0 = (
        jnp.all(jnp.isfinite(state0.x))
        & jnp.all(jnp.isfinite(state0.u))
        & jnp.all(jnp.isfinite(state0.w))
        & jnp.all(jnp.isfinite(state0.y))
        & certificate0.finite
    )
    scalar_inf = jnp.asarray(jnp.inf, dtype=base.Q.dtype)

    def body(carry):
        iteration, state, _, _, _, finite, _, certificate = carry
        new_state, info = maps_iteration(base, rows, metric, factor, state, cfg)
        converged = (
            (info.primal_residual <= info.eps_primal)
            & (info.dual_residual <= info.eps_dual)
            & info.finite
        )
        completed = iteration + 1
        check = (
            (completed >= certificate_warmup)
            & ((completed - certificate_warmup) % certificate_frequency == 0)
        )

        def verify_candidate(_):
            return verify_box_farkas_ray(
                base.A,
                base.B,
                rows.C,
                rows.D,
                base.c,
                rows.lb,
                rows.ub,
                factor.rho * (new_state.y - state.y),
                atol=eps_infeas,
                rtol=eps_infeas,
                control_lower=control_lower,
                control_upper=control_upper,
            )

        new_certificate = lax.cond(
            check,
            verify_candidate,
            lambda _: certificate,
            operand=None,
        )
        return (
            completed,
            new_state,
            info.primal_residual,
            info.dual_residual,
            converged,
            finite & info.finite & new_certificate.finite,
            check,
            new_certificate,
        )

    def condition(carry):
        iteration, _, _, _, converged, finite, _, certificate = carry
        return (
            (iteration < limit)
            & finite
            & ~converged
            & ~certificate.certified
        )

    initial = (
        jnp.asarray(0, dtype=jnp.int32),
        state0,
        scalar_inf,
        scalar_inf,
        jnp.asarray(False),
        finite0,
        jnp.asarray(False),
        certificate0,
    )
    output = lax.while_loop(condition, body, initial)
    iterations, state, primal, dual, converged, finite, _, certificate = output
    numerical_conflict = converged & certificate.certified
    status = jnp.where(
        ~finite | numerical_conflict,
        jnp.asarray(MapsStatus.UNKNOWN_NUMERICAL, dtype=jnp.int32),
        jnp.where(
            certificate.certified,
            jnp.asarray(MapsStatus.QP_INFEASIBLE, dtype=jnp.int32),
            jnp.where(
                converged,
                jnp.asarray(MapsStatus.QP_CONVERGED, dtype=jnp.int32),
                jnp.asarray(MapsStatus.MAX_ITER, dtype=jnp.int32),
            ),
        ),
    )
    objective = jnp.where(
        finite & ~certificate.certified,
        quadratic_objective(base, state.x, state.u),
        jnp.asarray(jnp.inf, dtype=base.Q.dtype),
    )
    result = MapsResult(
        x=state.x,
        u=state.u,
        w=state.w,
        y=state.y,
        iterations=iterations,
        primal_residual=primal,
        dual_residual=dual,
        status=status,
        objective=objective,
    )
    return MapsProbeResult(result, certificate, numerical_conflict)


def build_maps_probe_batch_kernel(
    cfg: MapsConfig,
    *,
    iteration_limit: int | None = None,
    certificate_warmup: int = 8,
    certificate_frequency: int = 4,
    eps_infeas: float = 1e-7,
    control_lower: Array | None = None,
    control_upper: Array | None = None,
):
    solve_one = lambda base, rows, metric, factor: solve_maps_probe_node(
        cfg,
        base,
        rows,
        metric,
        factor,
        iteration_limit=iteration_limit,
        certificate_warmup=certificate_warmup,
        certificate_frequency=certificate_frequency,
        eps_infeas=eps_infeas,
        control_lower=control_lower,
        control_upper=control_upper,
    )
    return jax.jit(jax.vmap(solve_one, in_axes=(None, 0, None, None)))


def rescale_scaled_dual(y: Array, old_rho: float, new_rho: float) -> Array:
    if old_rho <= 0.0 or new_rho <= 0.0:
        raise ValueError("rho values must be positive")
    return (old_rho / new_rho) * y


def _rho_destination(
    current: int,
    primal_residual: float,
    dual_residual: float,
    cfg: MapsConfig,
) -> int:
    if primal_residual > cfg.rho_balance * max(dual_residual, 1e-30):
        return min(current + 1, len(cfg.rho_ladder) - 1)
    if dual_residual > cfg.rho_balance * max(primal_residual, 1e-30):
        return max(current - 1, 0)
    return current


def solve_maps_with_rho_ladder(
    cfg: MapsConfig,
    base: BaseQP,
    rows: NodeRows,
    metric: MetricBlocks,
    factors: Sequence[MetricFactor],
    initial_state: MapsState | None = None,
) -> tuple[MapsResult, int, int]:
    """Run fixed quanta with bounded migrations between prefactored rhos."""
    if len(factors) != len(cfg.rho_ladder):
        raise ValueError("factor ladder does not match rho_ladder")
    bucket = min(
        range(len(cfg.rho_ladder)),
        key=lambda index: abs(np.log(cfg.rho_ladder[index])),
    )
    state = initialize_maps_state(base, rows) if initial_state is None else initial_state
    total_iterations = 0
    migrations = 0
    last_result = None
    while total_iterations < cfg.max_iterations:
        quantum = min(cfg.quantum, cfg.max_iterations - total_iterations)
        last_result = solve_maps_node(
            cfg,
            base,
            rows,
            metric,
            factors[bucket],
            state,
            iteration_limit=quantum,
        )
        used = int(np.asarray(jax.device_get(last_result.iterations)))
        total_iterations += used
        state = MapsState(last_result.x, last_result.u, last_result.w, last_result.y)
        status = MapsStatus(int(np.asarray(jax.device_get(last_result.status))))
        if status in (MapsStatus.QP_CONVERGED, MapsStatus.UNKNOWN_NUMERICAL):
            return last_result._replace(
                iterations=jnp.asarray(total_iterations, dtype=jnp.int32)
            ), bucket, migrations
        if used == 0:
            break
        primal = float(np.asarray(jax.device_get(last_result.primal_residual)))
        dual = float(np.asarray(jax.device_get(last_result.dual_residual)))
        destination = _rho_destination(bucket, primal, dual, cfg)
        if destination != bucket and migrations < cfg.max_rho_migrations:
            state = state._replace(
                y=rescale_scaled_dual(
                    state.y, cfg.rho_ladder[bucket], cfg.rho_ladder[destination]
                )
            )
            bucket = destination
            migrations += 1
    assert last_result is not None
    return last_result._replace(
        iterations=jnp.asarray(total_iterations, dtype=jnp.int32),
        status=jnp.asarray(MapsStatus.MAX_ITER, dtype=jnp.int32),
    ), bucket, migrations


def build_exact_polish_metric_factor(
    cfg: MapsConfig,
    base: BaseQP,
    rows: NodeRows,
    *,
    rho: float = 1.0,
) -> tuple[MetricBlocks, MetricFactor]:
    """Build and verify the node-specific exact Gram factorization."""
    metric = exact_gram_metric(rows)
    check = verify_envelope(metric, (rows,), cfg.psd_tol)
    if not check.valid:
        raise InvalidEnvelopeError(
            f"exact Gram failed PSD verification: {check.worst_eigenvalue:.3e}"
        )
    factor = build_metric_factor(
        base,
        metric,
        rho,
        jitter_max=cfg.jitter_max,
    )
    return metric, factor


def exact_polish(
    cfg: MapsConfig,
    base: BaseQP,
    rows: NodeRows,
    warm_start: MapsState | MapsResult | None = None,
    *,
    rho: float = 1.0,
) -> MapsResult:
    metric, factor = build_exact_polish_metric_factor(
        cfg,
        base,
        rows,
        rho=rho,
    )
    if isinstance(warm_start, MapsResult):
        state = MapsState(
            warm_start.x, warm_start.u, warm_start.w, warm_start.y
        )
    else:
        state = warm_start
    polish_cfg = replace(cfg, max_iterations=cfg.polish_iterations)
    return solve_maps_node(polish_cfg, base, rows, metric, factor, state)


def validate_qp_result(
    base: BaseQP,
    rows: NodeRows,
    result: MapsResult,
    tolerance: float = 1e-5,
) -> QPValidation:
    x = np.asarray(jax.device_get(result.x), dtype=np.float64)
    u = np.asarray(jax.device_get(result.u), dtype=np.float64)
    finite = bool(np.all(np.isfinite(x)) and np.all(np.isfinite(u)))
    if not finite:
        return QPValidation(False, False, np.inf, np.inf, np.inf)
    initial = float(np.max(np.abs(x[0] - np.asarray(base.c[0]))))
    predicted = (
        np.einsum("tij,tj->ti", np.asarray(base.A), x[:-1])
        + np.einsum("tij,tj->ti", np.asarray(base.B), u[:-1])
        + np.asarray(base.c[1:])
    )
    dynamics = float(np.max(np.abs(x[1:] - predicted)))
    g = np.asarray(jax.device_get(apply_rows(rows, result.x, result.u)))
    active = np.asarray(rows.active, dtype=bool)
    lower = np.maximum(np.asarray(rows.lb) - g, 0.0)
    upper = np.maximum(g - np.asarray(rows.ub), 0.0)
    constraint = float(np.max(np.where(active, np.maximum(lower, upper), 0.0)))
    valid = initial <= tolerance and dynamics <= tolerance and constraint <= tolerance
    return QPValidation(valid, True, initial, dynamics, constraint)


def original_candidate_score(
    base: BaseQP,
    rows: NodeRows,
    result: MapsResult,
    *,
    residual_weight: float = 1.0,
) -> float:
    """Rank a screen candidate using only original-unit quantities."""
    if residual_weight < 0.0:
        raise ValueError("residual_weight must be nonnegative")
    objective = float(np.asarray(jax.device_get(result.objective)))
    validation = validate_qp_result(base, rows, result, tolerance=np.inf)
    violation = max(
        validation.max_initial_violation,
        validation.max_dynamics_violation,
        validation.max_constraint_violation,
    )
    if not validation.finite or not np.isfinite(objective) or not np.isfinite(violation):
        return np.inf
    return objective + residual_weight * violation


def original_candidate_scores(
    base: BaseQP,
    nodes: Sequence[NodeRows],
    results: MapsResult,
    *,
    residual_weight: float = 1.0,
) -> np.ndarray:
    """Vectorized original-unit screen scores for a candidate batch."""
    if residual_weight < 0.0:
        raise ValueError("residual_weight must be nonnegative")
    if not nodes:
        raise ValueError("at least one node is required")
    x, u, objective, A, B, c = jax.device_get(
        (results.x, results.u, results.objective, base.A, base.B, base.c)
    )
    x = np.asarray(x, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    objective = np.asarray(objective, dtype=np.float64)
    if x.shape[0] != len(nodes):
        raise ValueError("result batch and node count do not match")
    initial = np.max(np.abs(x[:, 0] - np.asarray(c)[0]), axis=1)
    predicted = (
        np.einsum("tij,btj->bti", np.asarray(A), x[:, :-1])
        + np.einsum("tij,btj->bti", np.asarray(B), u[:, :-1])
        + np.asarray(c)[None, 1:]
    )
    dynamics = np.max(np.abs(x[:, 1:] - predicted), axis=(1, 2))
    payload = jax.device_get(
        tuple((node.C, node.D, node.lb, node.ub, node.active) for node in nodes)
    )
    C = np.stack([np.asarray(item[0]) for item in payload])
    D = np.stack([np.asarray(item[1]) for item in payload])
    lower_bound = np.stack([np.asarray(item[2]) for item in payload])
    upper_bound = np.stack([np.asarray(item[3]) for item in payload])
    active = np.stack([np.asarray(item[4], dtype=bool) for item in payload])
    values = np.einsum("btmn,btn->btm", C, x) + np.einsum(
        "btmu,btu->btm", D, u
    )
    lower_violation = np.maximum(lower_bound - values, 0.0)
    upper_violation = np.maximum(values - upper_bound, 0.0)
    constraint = np.max(
        np.where(active, np.maximum(lower_violation, upper_violation), 0.0),
        axis=(1, 2),
    )
    violation = np.maximum.reduce((initial, dynamics, constraint))
    finite = (
        np.all(np.isfinite(x), axis=(1, 2))
        & np.all(np.isfinite(u), axis=(1, 2))
        & np.isfinite(objective)
        & np.isfinite(violation)
    )
    return np.where(
        finite, objective + residual_weight * violation, np.inf
    )


def mark_validated(result: MapsResult, validation: QPValidation) -> MapsResult:
    if not validation.valid:
        return result
    if MapsStatus(int(np.asarray(jax.device_get(result.status)))) != MapsStatus.QP_CONVERGED:
        return result
    return result._replace(
        status=jnp.asarray(MapsStatus.VALIDATED_FEASIBLE, dtype=jnp.int32)
    )


def exact_top_k_polish(
    cfg: MapsConfig,
    base: BaseQP,
    nodes: Sequence[NodeRows],
    screened: MapsResult,
    *,
    k: int = 4,
    rho: float = 1.0,
) -> tuple[PolishedCandidate, ...]:
    """Polish only the best screen lanes and validate in original units."""
    if k <= 0:
        raise ValueError("k must be positive")
    if screened.objective.ndim != 1 or screened.objective.shape[0] != len(nodes):
        raise ValueError("screened results and nodes must have matching batch size")
    score = np.asarray(
        [
            original_candidate_score(
                base,
                node,
                jax.tree.map(lambda value: value[index], screened),
                residual_weight=cfg.screen_residual_weight,
            )
            for index, node in enumerate(nodes)
        ],
        dtype=np.float64,
    )
    finite = np.isfinite(score)
    selected = np.argsort(score, kind="stable")[: min(k, len(nodes))]

    polished: list[PolishedCandidate] = []
    for index in selected:
        if not finite[index]:
            continue
        warm_start = MapsState(
            screened.x[index],
            screened.u[index],
            screened.w[index],
            screened.y[index],
        )
        result = exact_polish(cfg, base, nodes[index], warm_start, rho=rho)
        validation = validate_qp_result(
            base, nodes[index], result, tolerance=cfg.original_tolerance
        )
        result = mark_validated(result, validation)
        polished.append(
            PolishedCandidate(
                schedule_id=int(np.asarray(jax.device_get(nodes[index].schedule_id))),
                result=result,
                validation=validation,
            )
        )
    return tuple(polished)


def select_validated_incumbent(
    candidates: Sequence[PolishedCandidate],
) -> PolishedCandidate | None:
    valid = [
        candidate
        for candidate in candidates
        if MapsStatus(int(np.asarray(jax.device_get(candidate.result.status))))
        == MapsStatus.VALIDATED_FEASIBLE
    ]
    if not valid:
        return None
    return min(
        valid,
        key=lambda candidate: float(
            np.asarray(jax.device_get(candidate.result.objective))
        ),
    )


def family_active_count_signature(rows: NodeRows) -> tuple[int, ...]:
    counts = np.sum(np.asarray(rows.active, dtype=np.int32), axis=1)
    return tuple((counts // 2).tolist())


def partition_by_active_count(
    nodes: Iterable[NodeRows],
    max_families: int = 4,
) -> tuple[tuple[NodeRows, ...], ...]:
    nodes = _nodes_tuple(nodes)
    if max_families <= 0:
        raise ValueError("max_families must be positive")
    ordered = sorted(
        nodes,
        key=lambda node: int(np.sum(np.asarray(node.active, dtype=np.int32))),
    )
    family_count = min(max_families, len(ordered))
    splits = np.array_split(np.asarray(ordered, dtype=object), family_count)
    return tuple(tuple(split.tolist()) for split in splits if len(split))


def segment_point_distance(start: Array, end: Array, point: Array) -> float:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)
    direction = end - start
    denominator = float(direction @ direction)
    if denominator <= np.finfo(np.float64).eps:
        return float(np.linalg.norm(start - point))
    alpha = float(np.clip((point - start) @ direction / denominator, 0.0, 1.0))
    return float(np.linalg.norm(start + alpha * direction - point))


def validate_circle_trajectory(
    x: Array,
    circles: Sequence[tuple[Sequence[float], float]],
    *,
    position_indices: tuple[int, int] = (0, 1),
    tolerance: float = 1e-6,
) -> CircleValidation:
    position = np.asarray(jax.device_get(x))[:, position_indices]
    knot_clearance = np.inf
    segment_clearance = np.inf
    for center_value, radius in circles:
        center = np.asarray(center_value, dtype=np.float64)
        knot_clearance = min(
            knot_clearance,
            float(np.min(np.linalg.norm(position - center[None, :], axis=1) - radius)),
        )
        for start, end in zip(position[:-1], position[1:]):
            segment_clearance = min(
                segment_clearance,
                segment_point_distance(start, end, center) - radius,
            )
    if not circles:
        knot_clearance = segment_clearance = np.inf
    valid = knot_clearance >= -tolerance and segment_clearance >= -tolerance
    return CircleValidation(valid, knot_clearance, segment_clearance)


def linearize_circle_rows(
    anchor_x: Array,
    circles: Sequence[tuple[Sequence[float], float]],
    *,
    nx: int,
    nu: int,
    m_cap: int,
    margin: float = 0.0,
    position_indices: tuple[int, int] = (0, 1),
    fallback_side: float = 1.0,
    schedule_id: int = 0,
) -> NodeRows:
    anchor = np.asarray(jax.device_get(anchor_x), dtype=np.float64)
    T_plus_one = anchor.shape[0]
    if len(circles) > m_cap:
        raise ValueError("circle count exceeds m_cap")
    C = np.zeros((T_plus_one, m_cap, nx), dtype=anchor.dtype)
    D = np.zeros((T_plus_one, m_cap, nu), dtype=anchor.dtype)
    lb = np.full((T_plus_one, m_cap), -np.inf, dtype=anchor.dtype)
    ub = np.full((T_plus_one, m_cap), np.inf, dtype=anchor.dtype)
    active = np.zeros((T_plus_one, m_cap), dtype=bool)
    for slot, (center_value, radius) in enumerate(circles):
        center = np.asarray(center_value, dtype=np.float64)
        for stage in range(T_plus_one):
            displacement = anchor[stage, position_indices] - center
            norm = float(np.linalg.norm(displacement))
            if norm < 1e-6:
                displacement = np.asarray([0.0, fallback_side], dtype=np.float64)
                norm = 1.0
            normal = displacement / norm
            C[stage, slot, position_indices[0]] = normal[0]
            C[stage, slot, position_indices[1]] = normal[1]
            lb[stage, slot] = float(radius + margin + normal @ center)
            active[stage, slot] = True
    dtype = anchor_x.dtype
    return NodeRows(
        C=jnp.asarray(C, dtype=dtype),
        D=jnp.asarray(D, dtype=dtype),
        lb=jnp.asarray(lb, dtype=dtype),
        ub=jnp.asarray(ub, dtype=dtype),
        active=jnp.asarray(active),
        schedule_id=jnp.asarray(schedule_id, dtype=jnp.int32),
    )


def merge_rows(
    parts: Sequence[NodeRows],
    *,
    m_cap: int,
    schedule_id: int,
) -> NodeRows:
    if not parts:
        raise ValueError("at least one row part is required")
    T_plus_one = parts[0].C.shape[0]
    nx = parts[0].C.shape[-1]
    nu = parts[0].D.shape[-1]
    dtype = parts[0].C.dtype
    C = np.zeros((T_plus_one, m_cap, nx), dtype=np.asarray(parts[0].C).dtype)
    D = np.zeros((T_plus_one, m_cap, nu), dtype=np.asarray(parts[0].D).dtype)
    lb = np.full((T_plus_one, m_cap), -np.inf, dtype=np.asarray(parts[0].lb).dtype)
    ub = np.full((T_plus_one, m_cap), np.inf, dtype=np.asarray(parts[0].ub).dtype)
    active = np.zeros((T_plus_one, m_cap), dtype=bool)
    for stage in range(T_plus_one):
        cursor = 0
        for part in parts:
            mask = np.asarray(part.active[stage], dtype=bool)
            count = int(np.sum(mask))
            if cursor + count > m_cap:
                raise ValueError(f"active rows at stage {stage} exceed m_cap")
            if count:
                destination = slice(cursor, cursor + count)
                C[stage, destination] = np.asarray(part.C[stage])[mask]
                D[stage, destination] = np.asarray(part.D[stage])[mask]
                lb[stage, destination] = np.asarray(part.lb[stage])[mask]
                ub[stage, destination] = np.asarray(part.ub[stage])[mask]
                active[stage, destination] = True
                cursor += count
    return NodeRows(
        C=jnp.asarray(C, dtype=dtype),
        D=jnp.asarray(D, dtype=dtype),
        lb=jnp.asarray(lb, dtype=dtype),
        ub=jnp.asarray(ub, dtype=dtype),
        active=jnp.asarray(active),
        schedule_id=jnp.asarray(schedule_id, dtype=jnp.int32),
    )
