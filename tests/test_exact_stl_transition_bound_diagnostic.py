from __future__ import annotations

import numpy as np
import pytest

from experiments.exact_stl_transition_bound_diagnostic import (
    _chain_dynamic_program,
    _factor_stage_weights,
)
from primal_dual_ilqr.stl_event_graph import EventAssignment
from primal_dual_ilqr.stl_theory import EventDomainModel, PartialAssignment


def _model() -> EventDomainModel:
    options = tuple(
        tuple(
            EventAssignment(f"e{group}", 2 * group + option, 0)
            for option in range(2)
        )
        for group in range(3)
    )
    return EventDomainModel(
        event_order=("e0", "e1", "e2"),
        event_group_count=3,
        group_names=("e0", "e1", "e2"),
        options=options,
        full_masks=(3, 3, 3),
        incoming_edges=((), (), ()),
        edges=(),
    )


def test_factor_stage_weights_partition_the_objective() -> None:
    weights = _factor_stage_weights(
        _model(),
        PartialAssignment((3, 3, 3)),
        (0, 1, 2),
        horizon=8,
        floor=0.01,
    )
    assert weights.shape == (4, 9)
    assert np.all(weights > 0.0)
    np.testing.assert_allclose(np.sum(weights, axis=0), 1.0, atol=1e-12)


def test_factor_stage_weights_reject_nonconvex_floor() -> None:
    with pytest.raises(ValueError, match="smaller than 1/F"):
        _factor_stage_weights(
            _model(),
            PartialAssignment((3, 3, 3)),
            (0, 1, 2),
            horizon=8,
            floor=0.25,
        )


def test_chain_dynamic_program_and_domain_monotonicity() -> None:
    domains = ((0, 1), (0, 1), (0, 1))
    start = {0: 1.0, 1: 2.0}
    transitions = (
        {(0, 0): 1.0, (0, 1): 5.0, (1, 0): 2.0, (1, 1): 1.0},
        {(0, 0): 4.0, (0, 1): 1.0, (1, 0): 1.0, (1, 1): 3.0},
    )
    terminal = {0: 2.0, 1: 0.5}

    bound, path = _chain_dynamic_program(
        domains, start, transitions, terminal
    )
    assert bound == pytest.approx(3.5)
    assert path == (0, 0, 1)

    restricted, _ = _chain_dynamic_program(
        ((1,), (0, 1), (0, 1)),
        start,
        transitions,
        terminal,
    )
    assert restricted >= bound
