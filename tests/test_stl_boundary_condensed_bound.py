from __future__ import annotations

import jax
import numpy as np
import pytest

from primal_dual_ilqr.maps_rss import (
    build_metric_factor,
    conservative_stage_strong_convexity,
    evaluate_dual_lower_bound,
    zero_metric,
)
from primal_dual_ilqr.stl_boundary_condensed_bound import (
    aggregate_unary_bounds,
    assemble_event_rows,
    boundary_source_arrays,
    build_boundary_dual_batch_kernel,
    build_boundary_condensed_family,
    build_original_row_multiplier_batch_kernel,
    fixed_event_row_indices,
    original_row_multipliers,
    original_row_multiplier_batch,
    pack_active_boundary_rows,
    solve_boundary_dual,
)
from primal_dual_ilqr.stl_event_graph import compile_witness_probe_basis
from primal_dual_ilqr.stl_segment_bound import _condense_segment_dynamics
from tests.test_stl_event_graph import make_base, make_diamond_task


jax.config.update("jax_enable_x64", True)


def test_event_gram_submatrix_and_original_time_chain_certificate() -> None:
    task = make_diamond_task()
    base = make_base(task.horizon)
    basis = compile_witness_probe_basis(base, task)
    family = build_boundary_condensed_family(base, basis)

    assert family.gram.shape[0] == len(family.sources)
    assert family.gram.shape[0] > 0
    assert family.solve_residual_relative < 1e-11

    selection = (0, 0, -1, -1)
    active = fixed_event_row_indices(family, selection)
    dynamics = _condense_segment_dynamics(base)
    expected = family.coefficients[active] @ np.linalg.solve(
        dynamics.hessian,
        family.coefficients[active].T,
    )
    np.testing.assert_allclose(
        family.gram[np.ix_(active, active)],
        expected,
        rtol=1e-11,
        atol=1e-11,
    )

    result = solve_boundary_dual(family, active, iterations=64)
    rows = assemble_event_rows(basis, selection)
    row_multiplier = original_row_multipliers(family, result)
    verified = evaluate_dual_lower_bound(
        base,
        rows,
        row_multiplier,
        build_metric_factor(base, zero_metric(base), rho=1.0),
        conservative_stage_strong_convexity(base),
    )
    verified = jax.device_get(verified)

    assert bool(verified.valid)
    assert float(verified.value) <= result.value + 1e-9
    assert result.value >= family.unconstrained_value


def test_boundary_dual_zero_iteration_and_unary_aggregation() -> None:
    task = make_diamond_task()
    base = make_base(task.horizon)
    family = build_boundary_condensed_family(
        base,
        compile_witness_probe_basis(base, task),
    )
    active = fixed_event_row_indices(family, (0, -1, -1, -1))
    result = solve_boundary_dual(family, active, iterations=0)

    assert result.value == pytest.approx(family.unconstrained_value)
    assert np.all(result.multipliers == 0.0)
    assert aggregate_unary_bounds(
        ((2.0, 4.0), (1.0, 3.0)),
        (0b11, 0b10),
    ) == pytest.approx(3.0)
    assert aggregate_unary_bounds(
        ((2.0, 4.0), (1.0, 3.0)),
        (0b10, 0b10),
    ) == pytest.approx(4.0)


def test_batched_boundary_dual_matches_scalar_reference() -> None:
    task = make_diamond_task()
    base = make_base(task.horizon)
    family = build_boundary_condensed_family(
        base,
        compile_witness_probe_basis(base, task),
    )
    active = (
        fixed_event_row_indices(family, (0, -1, -1, -1)),
        fixed_event_row_indices(family, (0, 0, -1, -1)),
        fixed_event_row_indices(family, (0, 0, 0, -1)),
    )
    indices, mask = pack_active_boundary_rows(active, width=20)
    assert indices.shape == (3, 20)
    batched = build_boundary_dual_batch_kernel(32)(
        family.gram,
        family.violation,
        family.unconstrained_value,
        indices,
        mask,
    )
    batched = jax.device_get(batched)
    scalar = tuple(
        solve_boundary_dual(family, rows, iterations=32)
        for rows in active
    )

    np.testing.assert_allclose(
        batched.value,
        [result.value for result in scalar],
        rtol=1e-12,
        atol=1e-12,
    )
    mapped = original_row_multiplier_batch(
        family,
        indices,
        mask,
        batched.multipliers,
    )
    locations, signs = boundary_source_arrays(family)
    mapped_device = build_original_row_multiplier_batch_kernel(
        family.multiplier_shape
    )(
        indices,
        mask,
        batched.multipliers,
        locations,
        signs,
    )
    np.testing.assert_allclose(
        mapped_device,
        mapped,
        rtol=1e-12,
        atol=1e-12,
    )
    for lane, result in enumerate(scalar):
        np.testing.assert_allclose(
            mapped[lane],
            original_row_multipliers(family, result),
            rtol=1e-12,
            atol=1e-12,
        )
