"""Duration-shared parametric LQR bounds for STL segment classes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .stl_segment_bound import (
    SegmentProblem,
    _axis_aligned_bounds_from_arrays,
    _condense_segment_dynamics,
)


@dataclass(frozen=True)
class ParametricBoundaryValue:
    quadratic: np.ndarray
    linear: np.ndarray
    constant: float
    boundary_stages: tuple[int, ...]


@dataclass(frozen=True)
class ParametricBoundResult:
    bounds: Mapping[str, float]
    row_multipliers: Mapping[str, np.ndarray]
    value_function_count: int
    box_dual_evaluations: int


def _boundary_stages(problem: SegmentProblem) -> tuple[int, ...]:
    if not problem.predicate_stages:
        raise ValueError("parametric LQR requires predicate boundary stages")
    return problem.predicate_stages


def _parametric_boundary_value(
    problem: SegmentProblem,
) -> ParametricBoundaryValue:
    """Eliminate the local time chain while retaining selected boundary states."""
    dynamics = _condense_segment_dynamics(problem.base)
    stages = _boundary_stages(problem)
    response = np.concatenate(
        [dynamics.state_control[stage] for stage in stages],
        axis=0,
    )
    affine = np.concatenate(
        [dynamics.state_offset[stage] for stage in stages]
    )
    solved_response = np.linalg.solve(
        dynamics.hessian,
        response.T,
    )
    gram = response @ solved_response
    gram = 0.5 * (gram + gram.T)
    inverse = np.linalg.pinv(gram, rcond=1e-12)
    inverse = 0.5 * (inverse + inverse.T)
    eigenvalues, eigenvectors = np.linalg.eigh(inverse)
    scale = max(1.0, float(np.linalg.norm(inverse, ord=2)))
    deflation = (
        4096.0
        * np.finfo(np.float64).eps
        * max(1.0, float(np.linalg.cond(dynamics.hessian)))
        * scale
    )
    inverse = (
        eigenvectors
        * np.maximum(eigenvalues - deflation, 0.0)[None]
    ) @ eigenvectors.T

    unconstrained = dynamics.unconstrained_control
    center = affine + response @ unconstrained
    raw_unconstrained = (
        dynamics.constant
        - 0.5
        * dynamics.linear
        @ np.linalg.solve(dynamics.hessian, dynamics.linear)
    )
    quadratic = inverse
    linear = -inverse @ center
    constant = (
        raw_unconstrained
        + 0.5 * center @ inverse @ center
    )
    rounding = (
        4096.0
        * np.finfo(np.float64).eps
        * max(
            1.0,
            abs(constant),
            float(np.linalg.norm(quadratic, ord=2))
            * max(1.0, float(np.linalg.norm(center)) ** 2),
        )
    )
    return ParametricBoundaryValue(
        quadratic=0.5 * (quadratic + quadratic.T),
        linear=linear,
        constant=float(constant - rounding),
        boundary_stages=stages,
    )


def _boundary_box(
    problem: SegmentProblem,
    value: ParametricBoundaryValue,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[tuple[int, int, float] | None, ...],
    tuple[tuple[int, int, float] | None, ...],
]:
    nx = int(problem.base.Q.shape[-1])
    C_all = np.asarray(problem.rows.C, dtype=np.float64)
    D_all = np.asarray(problem.rows.D, dtype=np.float64)
    row_lower_all = np.asarray(problem.rows.lb, dtype=np.float64)
    row_upper_all = np.asarray(problem.rows.ub, dtype=np.float64)
    active_all = np.asarray(problem.rows.active, dtype=bool)
    lower_parts = []
    upper_parts = []
    lower_owners = []
    upper_owners = []
    for stage in value.boundary_stages:
        lower, upper = _axis_aligned_bounds_from_arrays(
            C_all,
            D_all,
            row_lower_all,
            row_upper_all,
            active_all,
            stage,
            state_variable=True,
            dimension=nx,
        )
        stage_lower_owners: list[tuple[int, int, float] | None] = [None] * nx
        stage_upper_owners: list[tuple[int, int, float] | None] = [None] * nx
        C = C_all[stage]
        D = D_all[stage]
        row_lower = row_lower_all[stage]
        row_upper = row_upper_all[stage]
        active = active_all[stage]
        for row_index in np.flatnonzero(active):
            if np.max(np.abs(D[row_index]), initial=0.0) > 1e-12:
                continue
            nonzero = np.flatnonzero(np.abs(C[row_index]) > 1e-12)
            if len(nonzero) != 1:
                continue
            coordinate = int(nonzero[0])
            coefficient = float(C[row_index, coordinate])
            if coefficient > 0.0:
                candidate_lower = row_lower[row_index] / coefficient
                candidate_upper = row_upper[row_index] / coefficient
            else:
                candidate_lower = row_upper[row_index] / coefficient
                candidate_upper = row_lower[row_index] / coefficient
            tolerance = 1e-10 * max(
                1.0,
                abs(lower[coordinate]),
                abs(upper[coordinate]),
            )
            if abs(candidate_lower - lower[coordinate]) <= tolerance:
                stage_lower_owners[coordinate] = (
                    stage,
                    int(row_index),
                    coefficient,
                )
            if abs(candidate_upper - upper[coordinate]) <= tolerance:
                stage_upper_owners[coordinate] = (
                    stage,
                    int(row_index),
                    coefficient,
                )
        lower_parts.append(lower)
        upper_parts.append(upper)
        lower_owners.extend(stage_lower_owners)
        upper_owners.extend(stage_upper_owners)
    lower = np.concatenate(lower_parts)
    upper = np.concatenate(upper_parts)
    if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
        raise ValueError(
            "parametric LQR diagnostic requires finite boundary-state boxes"
        )
    if np.any(lower > upper):
        return lower, upper, tuple(lower_owners), tuple(upper_owners)
    if any(owner is None for owner in lower_owners + upper_owners):
        raise RuntimeError("a finite boundary bound has no original row owner")
    return lower, upper, tuple(lower_owners), tuple(upper_owners)


def _box_dual_lower_bound(
    value: ParametricBoundaryValue,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    iterations: int = 256,
) -> tuple[float, np.ndarray]:
    """Generate and evaluate a legal signed dual of a small quadratic box."""
    if np.any(lower > upper):
        return math.inf, np.zeros_like(lower)
    quadratic = value.quadratic
    linear = value.linear
    candidate, _, _, _ = np.linalg.lstsq(
        quadratic,
        -linear,
        rcond=None,
    )
    candidate = np.minimum(np.maximum(candidate, lower), upper)
    lipschitz = max(
        1e-15,
        float(np.max(np.sum(np.abs(quadratic), axis=1))),
    )
    extrapolated = candidate.copy()
    acceleration = 1.0
    for _ in range(iterations):
        updated = np.minimum(
            np.maximum(
                extrapolated
                - (quadratic @ extrapolated + linear) / lipschitz,
                lower,
            ),
            upper,
        )
        next_acceleration = 0.5 * (
            1.0 + math.sqrt(1.0 + 4.0 * acceleration**2)
        )
        extrapolated = updated + (
            (acceleration - 1.0) / next_acceleration
        ) * (updated - candidate)
        candidate = updated
        acceleration = next_acceleration

    multiplier = -(quadratic @ candidate + linear)
    support = np.sum(
        upper * np.maximum(multiplier, 0.0)
        + lower * np.minimum(multiplier, 0.0)
    )
    dual = (
        value.constant
        - 0.5 * candidate @ quadratic @ candidate
        - support
    )
    scale = max(
        1.0,
        abs(dual),
        abs(value.constant),
        abs(support),
        float(np.linalg.norm(quadratic, ord=2))
        * max(1.0, float(np.linalg.norm(candidate)) ** 2),
    )
    rounding = 4096.0 * np.finfo(np.float64).eps * scale
    return float(dual - rounding), multiplier


def build_parametric_segment_bounds(
    problems: Mapping[str, SegmentProblem],
    *,
    baseline_bounds: Mapping[str, float] | None = None,
) -> ParametricBoundResult:
    """Build one value function per local BaseQP and bound every class box."""
    values: dict[
        tuple[str, str, int, tuple[int, ...]],
        ParametricBoundaryValue,
    ] = {}
    bounds = {}
    row_multipliers = {}
    box_dual_evaluations = 0
    for class_id, problem in problems.items():
        if not problem.predicate_stages:
            if (
                problem.kind not in ("start", "transition")
                or problem.duration != 0
            ):
                raise ValueError(
                    "only empty start/transition intervals may omit boundaries"
                )
            bounds[class_id] = 0.0
            row_multipliers[class_id] = np.zeros(
                problem.rows.lb.shape,
                dtype=np.float64,
            )
            continue
        key = (
            problem.base_fingerprint,
            problem.kind,
            problem.duration,
            problem.predicate_stages,
        )
        value = values.get(key)
        if value is None:
            value = _parametric_boundary_value(problem)
            values[key] = value
        lower, upper, lower_owners, upper_owners = _boundary_box(
            problem,
            value,
        )
        parametric, coordinate_multiplier = _box_dual_lower_bound(
            value,
            lower,
            upper,
        )
        box_dual_evaluations += 1
        row_multiplier = np.zeros(problem.rows.lb.shape, dtype=np.float64)
        for multiplier, lower_owner, upper_owner in zip(
            coordinate_multiplier,
            lower_owners,
            upper_owners,
        ):
            if multiplier == 0.0:
                continue
            owner = upper_owner if multiplier > 0.0 else lower_owner
            if owner is None:
                raise RuntimeError("a box multiplier has no original row")
            stage, row_index, coefficient = owner
            row_multiplier[stage, row_index] += multiplier / coefficient
        if math.isinf(parametric):
            bound = math.inf
        else:
            bound = max(
                (
                    0.0
                    if baseline_bounds is None
                    else float(baseline_bounds[class_id])
                ),
                parametric + problem.offset,
                0.0,
            )
        bounds[class_id] = float(bound)
        row_multipliers[class_id] = row_multiplier
    return ParametricBoundResult(
        bounds=bounds,
        row_multipliers=row_multipliers,
        value_function_count=len(values),
        box_dual_evaluations=box_dual_evaluations,
    )
