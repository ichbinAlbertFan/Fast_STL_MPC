"""Boundary-condensed lower bounds for fixed STL event literals.

This module is intentionally independent of the exact BnB solver.  It builds
one condensed Gram matrix for every event-literal row in a witness basis, then
evaluates nodes by selecting the rows belonging to singleton event groups.
Mandatory physical/always rows and obstacle rows are deliberately omitted, so
every value produced here is a relaxation bound rather than a full node-QP
value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .maps_rss import BaseQP, NodeRows
from .stl_event_graph import WitnessProbeBasis
from .stl_segment_bound import _condense_segment_dynamics


@dataclass(frozen=True)
class BoundaryRowSource:
    """Original event literal and one-sided row represented in the Gram."""

    group_index: int
    option_index: int
    stage: int
    row_index: int
    sign: float


@dataclass(frozen=True)
class BoundaryCondensedFamily:
    """One universal event-row Gram for a fixed BaseQP and witness basis."""

    coefficients: np.ndarray
    right_hand_side: np.ndarray
    solved_coefficients: np.ndarray
    gram: np.ndarray
    violation: np.ndarray
    unconstrained_value: float
    sources: tuple[BoundaryRowSource, ...]
    option_rows: tuple[tuple[np.ndarray, ...], ...]
    multiplier_shape: tuple[int, int]
    solve_residual_relative: float


@dataclass(frozen=True)
class BoundaryDualResult:
    """A feasible condensed-dual candidate and its raw lower bound."""

    value: float
    gain: float
    active_rows: np.ndarray
    multipliers: np.ndarray
    iterations: int


class BoundaryDualBatchResult(NamedTuple):
    """Batched padded boundary-dual values and active-row multipliers."""

    value: jax.Array
    gain: jax.Array
    multipliers: jax.Array


def _condensed_row(
    *,
    C: np.ndarray,
    D: np.ndarray,
    stage: int,
    state_control: np.ndarray,
    horizon: int,
    control_dim: int,
) -> np.ndarray:
    coefficient = C @ state_control[stage]
    if stage < horizon:
        coefficient = coefficient.copy()
        control_slice = slice(stage * control_dim, (stage + 1) * control_dim)
        coefficient[control_slice] += D
    return coefficient


def build_boundary_condensed_family(
    base: BaseQP,
    basis: WitnessProbeBasis,
) -> BoundaryCondensedFamily:
    """Condense every one-sided event row, excluding mandatory and obstacles."""
    dynamics = _condense_segment_dynamics(base)
    horizon = int(base.A.shape[0])
    control_dim = int(base.R.shape[-1])
    coefficients: list[np.ndarray] = []
    right_hand_side: list[float] = []
    sources: list[BoundaryRowSource] = []
    option_rows: list[tuple[np.ndarray, ...]] = []

    for group_index, group in enumerate(basis.event_groups):
        group_rows: list[np.ndarray] = []
        for option_index, choice in enumerate(group):
            rows = choice.rows
            C = np.asarray(rows.C, dtype=np.float64)
            D = np.asarray(rows.D, dtype=np.float64)
            lower = np.asarray(rows.lb, dtype=np.float64)
            upper = np.asarray(rows.ub, dtype=np.float64)
            active = np.asarray(rows.active, dtype=bool)
            indices: list[int] = []
            for stage, row_index in zip(*np.nonzero(active)):
                coefficient = _condensed_row(
                    C=C[stage, row_index],
                    D=D[stage, row_index],
                    stage=int(stage),
                    state_control=dynamics.state_control,
                    horizon=horizon,
                    control_dim=control_dim,
                )
                affine = float(
                    C[stage, row_index] @ dynamics.state_offset[stage]
                )
                if math.isfinite(upper[stage, row_index]):
                    indices.append(len(coefficients))
                    coefficients.append(coefficient)
                    right_hand_side.append(
                        float(upper[stage, row_index] - affine)
                    )
                    sources.append(
                        BoundaryRowSource(
                            group_index,
                            option_index,
                            int(stage),
                            int(row_index),
                            1.0,
                        )
                    )
                if math.isfinite(lower[stage, row_index]):
                    indices.append(len(coefficients))
                    coefficients.append(-coefficient)
                    right_hand_side.append(
                        float(-lower[stage, row_index] + affine)
                    )
                    sources.append(
                        BoundaryRowSource(
                            group_index,
                            option_index,
                            int(stage),
                            int(row_index),
                            -1.0,
                        )
                    )
            group_rows.append(np.asarray(indices, dtype=np.int32))
        option_rows.append(tuple(group_rows))

    control_width = int(dynamics.hessian.shape[0])
    if coefficients:
        coefficient_array = np.asarray(coefficients, dtype=np.float64)
        right_hand_side_array = np.asarray(
            right_hand_side,
            dtype=np.float64,
        )
        solved = np.linalg.solve(
            dynamics.hessian,
            coefficient_array.T,
        )
        residual = dynamics.hessian @ solved - coefficient_array.T
        residual_relative = float(
            np.linalg.norm(residual)
            / max(1.0, float(np.linalg.norm(coefficient_array.T)))
        )
        gram = coefficient_array @ solved
        gram = 0.5 * (gram + gram.T)
        violation = (
            coefficient_array @ dynamics.unconstrained_control
            - right_hand_side_array
        )
    else:
        coefficient_array = np.zeros((0, control_width), dtype=np.float64)
        right_hand_side_array = np.zeros(0, dtype=np.float64)
        solved = np.zeros((control_width, 0), dtype=np.float64)
        gram = np.zeros((0, 0), dtype=np.float64)
        violation = np.zeros(0, dtype=np.float64)
        residual_relative = 0.0

    unconstrained_value = float(
        dynamics.constant
        + 0.5 * dynamics.linear @ dynamics.unconstrained_control
    )
    return BoundaryCondensedFamily(
        coefficients=coefficient_array,
        right_hand_side=right_hand_side_array,
        solved_coefficients=solved,
        gram=gram,
        violation=violation,
        unconstrained_value=unconstrained_value,
        sources=tuple(sources),
        option_rows=tuple(option_rows),
        multiplier_shape=tuple(np.asarray(basis.mandatory_rows.active).shape),
        solve_residual_relative=residual_relative,
    )


def fixed_event_row_indices(
    family: BoundaryCondensedFamily,
    option_indices: Sequence[int],
) -> np.ndarray:
    """Return universal Gram rows selected by singleton event literals."""
    if len(option_indices) < len(family.option_rows):
        raise ValueError("event selection does not contain every event group")
    selected: list[np.ndarray] = []
    for group_index, group in enumerate(family.option_rows):
        option_index = int(option_indices[group_index])
        if option_index < 0:
            continue
        if option_index >= len(group):
            raise ValueError("event selection contains an invalid option")
        selected.append(group[option_index])
    if not selected:
        return np.zeros(0, dtype=np.int32)
    result = np.concatenate(selected).astype(np.int32, copy=False)
    if len(np.unique(result)) != len(result):
        raise RuntimeError("different event literals share a universal Gram row")
    return result


def solve_boundary_dual(
    family: BoundaryCondensedFamily,
    active_rows: Sequence[int] | np.ndarray,
    *,
    iterations: int,
    initial_multipliers: np.ndarray | None = None,
) -> BoundaryDualResult:
    """Run a fixed number of projected dual steps in boundary space.

    Every retained iterate is nonnegative, hence dual feasible.  The best
    evaluated iterate is returned, including the zero multiplier baseline.
    """
    if iterations < 0:
        raise ValueError("boundary dual iterations must be nonnegative")
    active = np.asarray(active_rows, dtype=np.int32)
    if active.ndim != 1:
        raise ValueError("active boundary rows must be one-dimensional")
    if active.size and (
        np.any(active < 0) or np.any(active >= family.gram.shape[0])
    ):
        raise ValueError("active boundary row index is out of range")
    if len(np.unique(active)) != len(active):
        raise ValueError("active boundary rows must be unique")

    gram = family.gram[np.ix_(active, active)]
    violation = family.violation[active]
    if initial_multipliers is None:
        dual = np.zeros(len(active), dtype=np.float64)
    else:
        dual = np.asarray(initial_multipliers, dtype=np.float64).copy()
        if dual.shape != (len(active),):
            raise ValueError("initial boundary multiplier shape does not match")
        if np.any(~np.isfinite(dual)) or np.any(dual < 0.0):
            raise ValueError("initial boundary multipliers must be finite and nonnegative")

    def dual_gain(candidate: np.ndarray) -> float:
        return float(
            candidate @ violation - 0.5 * candidate @ gram @ candidate
        )

    best = np.zeros_like(dual)
    best_gain = 0.0
    initial_gain = dual_gain(dual)
    if initial_gain > best_gain:
        best = dual.copy()
        best_gain = initial_gain

    lipschitz = (
        0.0
        if not len(active)
        else float(np.max(np.sum(np.abs(gram), axis=1)))
    )
    extrapolated = dual.copy()
    acceleration = 1.0
    if math.isfinite(lipschitz) and lipschitz > 1e-15:
        for _ in range(iterations):
            updated = np.maximum(
                0.0,
                extrapolated + (violation - gram @ extrapolated) / lipschitz,
            )
            gain = dual_gain(updated)
            if gain > best_gain:
                best = updated.copy()
                best_gain = gain
            next_acceleration = 0.5 * (
                1.0 + math.sqrt(1.0 + 4.0 * acceleration**2)
            )
            extrapolated = updated + (
                (acceleration - 1.0) / next_acceleration
            ) * (updated - dual)
            dual = updated
            acceleration = next_acceleration

    return BoundaryDualResult(
        value=float(family.unconstrained_value + best_gain),
        gain=float(best_gain),
        active_rows=active,
        multipliers=best,
        iterations=iterations,
    )


def pack_active_boundary_rows(
    active_rows: Sequence[Sequence[int] | np.ndarray],
    *,
    width: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad variable event-row subsets for one shape-stable batch."""
    active_rows = tuple(np.asarray(rows, dtype=np.int32) for rows in active_rows)
    if not active_rows:
        raise ValueError("a boundary batch must contain at least one node")
    if any(rows.ndim != 1 for rows in active_rows):
        raise ValueError("active boundary rows must be one-dimensional")
    required_width = max(1, max(len(rows) for rows in active_rows))
    if width is None:
        width = required_width
    elif width < required_width:
        raise ValueError("boundary batch width is smaller than an active row set")
    if width <= 0:
        raise ValueError("boundary batch width must be positive")
    indices = np.zeros((len(active_rows), width), dtype=np.int32)
    mask = np.zeros((len(active_rows), width), dtype=bool)
    for lane, rows in enumerate(active_rows):
        indices[lane, : len(rows)] = rows
        mask[lane, : len(rows)] = True
    return indices, mask


def build_boundary_dual_batch_kernel(iterations: int):
    """Build a shape-stable GPU/CPU kernel for padded event-row subsets."""
    if iterations < 0:
        raise ValueError("boundary dual iterations must be nonnegative")

    def solve(
        gram: jax.Array,
        violation: jax.Array,
        unconstrained_value: jax.Array,
        active_indices: jax.Array,
        active_mask: jax.Array,
    ) -> BoundaryDualBatchResult:
        safe_indices = jnp.where(active_mask, active_indices, 0)
        selected_gram = gram[
            safe_indices[:, :, None],
            safe_indices[:, None, :],
        ]
        selected_gram = jnp.where(
            active_mask[:, :, None] & active_mask[:, None, :],
            selected_gram,
            0.0,
        )
        selected_violation = jnp.where(
            active_mask,
            violation[safe_indices],
            0.0,
        )
        lipschitz = jnp.max(
            jnp.sum(jnp.abs(selected_gram), axis=2),
            axis=1,
        )
        safe_lipschitz = jnp.maximum(
            lipschitz,
            jnp.asarray(1e-15, dtype=gram.dtype),
        )
        zeros = jnp.zeros_like(selected_violation)
        one = jnp.ones((selected_violation.shape[0],), dtype=gram.dtype)

        def body(_, carry):
            dual, extrapolated, acceleration, best, best_gain = carry
            gradient = selected_violation - jnp.einsum(
                "bij,bj->bi",
                selected_gram,
                extrapolated,
            )
            updated = jnp.maximum(
                0.0,
                extrapolated + gradient / safe_lipschitz[:, None],
            )
            updated = jnp.where(active_mask, updated, 0.0)
            gain = (
                jnp.einsum("bi,bi->b", updated, selected_violation)
                - 0.5
                * jnp.einsum(
                    "bi,bij,bj->b",
                    updated,
                    selected_gram,
                    updated,
                )
            )
            improve = gain > best_gain
            best = jnp.where(improve[:, None], updated, best)
            best_gain = jnp.maximum(best_gain, gain)
            next_acceleration = 0.5 * (
                1.0 + jnp.sqrt(1.0 + 4.0 * acceleration**2)
            )
            extrapolated = updated + (
                (acceleration - 1.0) / next_acceleration
            )[:, None] * (updated - dual)
            return (
                updated,
                extrapolated,
                next_acceleration,
                best,
                best_gain,
            )

        _, _, _, best, best_gain = jax.lax.fori_loop(
            0,
            iterations,
            body,
            (zeros, zeros, one, zeros, one * 0.0),
        )
        return BoundaryDualBatchResult(
            value=unconstrained_value + best_gain,
            gain=best_gain,
            multipliers=best,
        )

    return jax.jit(solve)


def original_row_multiplier_batch(
    family: BoundaryCondensedFamily,
    active_indices: np.ndarray,
    active_mask: np.ndarray,
    multipliers: np.ndarray,
) -> np.ndarray:
    """Map a padded batch of one-sided multipliers to original event rows."""
    active_indices = np.asarray(active_indices, dtype=np.int32)
    active_mask = np.asarray(active_mask, dtype=bool)
    multipliers = np.asarray(multipliers, dtype=np.float64)
    if (
        active_indices.shape != active_mask.shape
        or active_indices.shape != multipliers.shape
        or active_indices.ndim != 2
    ):
        raise ValueError("padded boundary multiplier arrays do not match")
    result = np.zeros(
        (active_indices.shape[0], *family.multiplier_shape),
        dtype=np.float64,
    )
    for lane in range(active_indices.shape[0]):
        for column in np.flatnonzero(active_mask[lane]):
            source = family.sources[int(active_indices[lane, column])]
            result[lane, source.stage, source.row_index] += (
                source.sign * multipliers[lane, column]
            )
    return result


def boundary_source_arrays(
    family: BoundaryCondensedFamily,
) -> tuple[np.ndarray, np.ndarray]:
    """Return flat original-row locations and signs for universal Gram rows."""
    row_width = family.multiplier_shape[1]
    locations = np.asarray(
        [
            source.stage * row_width + source.row_index
            for source in family.sources
        ],
        dtype=np.int32,
    )
    signs = np.asarray(
        [source.sign for source in family.sources],
        dtype=np.float64,
    )
    return locations, signs


def build_original_row_multiplier_batch_kernel(
    multiplier_shape: tuple[int, int],
):
    """Build a device scatter from padded boundary to original row multipliers."""
    row_count = int(multiplier_shape[0] * multiplier_shape[1])

    def scatter(
        active_indices: jax.Array,
        active_mask: jax.Array,
        multipliers: jax.Array,
        source_locations: jax.Array,
        source_signs: jax.Array,
    ) -> jax.Array:
        safe_indices = jnp.where(active_mask, active_indices, 0)
        locations = source_locations[safe_indices]
        values = jnp.where(
            active_mask,
            source_signs[safe_indices] * multipliers,
            0.0,
        )
        lanes = jnp.broadcast_to(
            jnp.arange(active_indices.shape[0])[:, None],
            active_indices.shape,
        )
        flat = jnp.zeros(
            (active_indices.shape[0], row_count),
            dtype=multipliers.dtype,
        )
        flat = flat.at[lanes, locations].add(values)
        return jnp.reshape(
            flat,
            (active_indices.shape[0], *multiplier_shape),
        )

    return jax.jit(scatter)


def original_row_multipliers(
    family: BoundaryCondensedFamily,
    result: BoundaryDualResult,
) -> np.ndarray:
    """Map one-sided condensed multipliers to signed original-row multipliers."""
    multiplier = np.zeros(family.multiplier_shape, dtype=np.float64)
    for bank_index, value in zip(result.active_rows, result.multipliers):
        source = family.sources[int(bank_index)]
        multiplier[source.stage, source.row_index] += source.sign * float(value)
    return multiplier


def assemble_event_rows(
    basis: WitnessProbeBasis,
    option_indices: Sequence[int],
) -> NodeRows:
    """Assemble only singleton event rows, excluding mandatory and obstacles."""
    if len(option_indices) < len(basis.event_groups):
        raise ValueError("event selection does not contain every event group")
    mandatory = basis.mandatory_rows
    C = np.zeros_like(np.asarray(mandatory.C))
    D = np.zeros_like(np.asarray(mandatory.D))
    lower = np.full_like(np.asarray(mandatory.lb), -np.inf)
    upper = np.full_like(np.asarray(mandatory.ub), np.inf)
    active = np.zeros_like(np.asarray(mandatory.active), dtype=bool)
    for group_index, group in enumerate(basis.event_groups):
        option_index = int(option_indices[group_index])
        if option_index < 0:
            continue
        if option_index >= len(group):
            raise ValueError("event selection contains an invalid option")
        rows = group[option_index].rows
        choice_active = np.asarray(rows.active, dtype=bool)
        if np.any(active & choice_active):
            raise RuntimeError("different event literal rows overlap")
        C[choice_active] = np.asarray(rows.C)[choice_active]
        D[choice_active] = np.asarray(rows.D)[choice_active]
        lower[choice_active] = np.asarray(rows.lb)[choice_active]
        upper[choice_active] = np.asarray(rows.ub)[choice_active]
        active |= choice_active
    return NodeRows(
        C=jnp.asarray(C),
        D=jnp.asarray(D),
        lb=jnp.asarray(lower),
        ub=jnp.asarray(upper),
        active=jnp.asarray(active),
        schedule_id=jnp.asarray(-1, dtype=jnp.int32),
    )


def aggregate_unary_bounds(
    option_bounds: Sequence[Sequence[float]],
    allowed_masks: Sequence[int],
) -> float:
    """Apply the sound min-within-group, max-across-groups unary aggregation."""
    if len(option_bounds) > len(allowed_masks):
        raise ValueError("unary domains do not contain every bound group")
    group_bounds: list[float] = []
    for group_index, bounds in enumerate(option_bounds):
        mask = int(allowed_masks[group_index])
        selected = [
            float(value)
            for option_index, value in enumerate(bounds)
            if mask & (1 << option_index)
        ]
        if not selected:
            raise ValueError("unary aggregation received an empty domain")
        group_bounds.append(min(selected))
    if not group_bounds:
        return -math.inf
    return max(group_bounds)
