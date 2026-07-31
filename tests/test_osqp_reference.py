from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("osqp")

from experiments import maps_rss_mvp as mvp
from primal_dual_ilqr.maps_rss import MapsStatus, validate_qp_result
from primal_dual_ilqr.osqp_reference import solve_osqp_node


def test_osqp_reference_solves_active_row_mpc_qp():
    scene = mvp.make_scene("simple", T=12, batch_size=1, seed=7)
    result, timing = solve_osqp_node(scene.base, scene.nodes[0])
    validation = validate_qp_result(
        scene.base, scene.nodes[0], result, tolerance=1e-5
    )

    assert MapsStatus(int(result.status)) == MapsStatus.QP_CONVERGED
    assert validation.valid, validation
    assert timing.setup_ms > 0.0
    assert timing.solve_ms > 0.0


def test_osqp_reference_distinguishes_primal_infeasibility():
    scene = mvp.make_scene("simple", T=12, batch_size=1, seed=7)
    node = scene.nodes[0]
    C = np.asarray(node.C).copy()
    lower = np.asarray(node.lb).copy()
    upper = np.asarray(node.ub).copy()
    active = np.asarray(node.active).copy()
    row = int(np.flatnonzero(~active[0])[0])
    C[0, row] = 0.0
    C[0, row, 0] = 1.0
    lower[0, row] = float(scene.base.c[0, 0]) + 1.0
    upper[0, row] = np.inf
    active[0, row] = True
    infeasible = replace(
        node,
        C=C,
        lb=lower,
        ub=upper,
        active=active,
    )

    result, timing = solve_osqp_node(scene.base, infeasible)

    assert MapsStatus(int(result.status)) == MapsStatus.QP_INFEASIBLE
    assert timing.status_val == 3
    assert "infeasible" in timing.status_text.lower()
