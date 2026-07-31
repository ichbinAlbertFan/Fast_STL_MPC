"""Work Order #1 / B3.2 — test the exact STL root bound diagnostic (P0b).

Tests weight-scheme invariants and warehouse_dag integration soundness.
"""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from pathlib import Path

import pytest

import numpy as np

from experiments.exact_stl_root_bound_diagnostic import (
    _build_weight_scheme,
    _compute_offset_share,
    run_diagnostic,
)


# ---------------------------------------------------------------------------
# synthetic weight-construction tests (B3.2 §1)
# ---------------------------------------------------------------------------

SYNTHETIC_G = 3
SYNTHETIC_T = 6
SYNTHETIC_RANGES = [(0, 1), (2, 3), (4, 5)]
SYNTHETIC_DWELL = [1, 1, 1]
SYNTHETIC_EPS = 0.02


def _schemes():
    return ["uniform", "window", "transition"]


class TestWeightSumsToOne:
    def test_uniform(self):
        w_x, w_u = _build_weight_scheme(
            "uniform", SYNTHETIC_G, SYNTHETIC_T,
            SYNTHETIC_RANGES, SYNTHETIC_DWELL, SYNTHETIC_EPS,
        )
        for t in range(SYNTHETIC_T + 1):
            assert abs(float(np.sum(w_x[:, t])) - 1.0) < 1e-12
        for t in range(SYNTHETIC_T):
            assert abs(float(np.sum(w_u[:, t])) - 1.0) < 1e-12

    def test_window(self):
        w_x, w_u = _build_weight_scheme(
            "window", SYNTHETIC_G, SYNTHETIC_T,
            SYNTHETIC_RANGES, SYNTHETIC_DWELL, SYNTHETIC_EPS,
        )
        for t in range(SYNTHETIC_T + 1):
            assert abs(float(np.sum(w_x[:, t])) - 1.0) < 1e-12
        for t in range(SYNTHETIC_T):
            assert abs(float(np.sum(w_u[:, t])) - 1.0) < 1e-12

    def test_transition(self):
        w_x, w_u = _build_weight_scheme(
            "transition", SYNTHETIC_G, SYNTHETIC_T,
            SYNTHETIC_RANGES, SYNTHETIC_DWELL, SYNTHETIC_EPS,
        )
        for t in range(SYNTHETIC_T + 1):
            assert abs(float(np.sum(w_x[:, t])) - 1.0) < 1e-12
        for t in range(SYNTHETIC_T):
            assert abs(float(np.sum(w_u[:, t])) - 1.0) < 1e-12


class TestWeightsStrictlyPositive:
    """Work Order v1.1 A2.3: the invariant is STRICT POSITIVITY.

    The score-floor formula w = (s + eps) / sum_h(s_h + eps) does not
    guarantee w >= eps; it guarantees
        w >= eps / (G + G*eps)
    (worst case: every other group owns the stage, this group does not).
    """

    def test_uniform(self):
        w_x, w_u = _build_weight_scheme(
            "uniform", SYNTHETIC_G, SYNTHETIC_T,
            SYNTHETIC_RANGES, SYNTHETIC_DWELL, SYNTHETIC_EPS,
        )
        assert np.all(w_x > 0.0)
        assert np.all(w_u > 0.0)
        assert np.all(w_x >= 1.0 / SYNTHETIC_G - 1e-15)
        assert np.all(w_u >= 1.0 / SYNTHETIC_G - 1e-15)

    def test_window(self):
        w_x, w_u = _build_weight_scheme(
            "window", SYNTHETIC_G, SYNTHETIC_T,
            SYNTHETIC_RANGES, SYNTHETIC_DWELL, SYNTHETIC_EPS,
        )
        lower = SYNTHETIC_EPS / (SYNTHETIC_G + SYNTHETIC_G * SYNTHETIC_EPS)
        assert np.all(w_x > 0.0)
        assert np.all(w_u > 0.0)
        assert np.all(w_x >= lower - 1e-15)
        assert np.all(w_u >= lower - 1e-15)

    def test_transition(self):
        w_x, w_u = _build_weight_scheme(
            "transition", SYNTHETIC_G, SYNTHETIC_T,
            SYNTHETIC_RANGES, SYNTHETIC_DWELL, SYNTHETIC_EPS,
        )
        lower = SYNTHETIC_EPS / (SYNTHETIC_G + SYNTHETIC_G * SYNTHETIC_EPS)
        assert np.all(w_x > 0.0)
        assert np.all(w_u > 0.0)
        assert np.all(w_x >= lower - 1e-15)
        assert np.all(w_u >= lower - 1e-15)


class TestOffsetShare:
    def test_partition_sums_to_total(self):
        """sum_g offset_g == total offset (test with synthetic Q matrices)."""
        T = 3
        nx = 2
        G = 2
        goal = np.array([1.0, 2.0], dtype=np.float64)
        Q = np.eye(nx, dtype=np.float64)[None, :, :].repeat(T + 1, axis=0)
        Q[1] *= 2.0
        Q[2] *= 3.0
        total_offset = np.sum(
            0.5 * np.einsum("i,tij,j->t", goal, Q, goal)
        )
        w_x = np.array(
            [
                [0.3, 0.4, 0.5, 0.6],
                [0.7, 0.6, 0.5, 0.4],
            ],
            dtype=np.float64,
        )
        offsets = [
            _compute_offset_share(w_x[g], Q, goal)
            for g in range(G)
        ]
        assert abs(sum(offsets) - total_offset) < 1e-9
        for w in w_x:
            assert np.all(w >= 0)

    def test_uniform_partition_sums_to_total(self):
        T = 3
        nx = 2
        G = 3
        goal = np.ones(nx, dtype=np.float64)
        Q = np.eye(nx, dtype=np.float64)[None, :, :].repeat(T + 1, axis=0)
        total_offset = np.sum(
            0.5 * np.einsum("i,tij,j->t", goal, Q, goal)
        )
        w_x = np.full((G, T + 1), 1.0 / G, dtype=np.float64)
        offsets = [
            _compute_offset_share(w_x[g], Q, goal)
            for g in range(G)
        ]
        assert abs(sum(offsets) - total_offset) < 1e-9


# ---------------------------------------------------------------------------
# warehouse_dag integration test (B3.2 §2)
# ---------------------------------------------------------------------------

WAREHOUSE_RESULT_CACHE: dict | None = None


def _get_warehouse_U() -> float | None:
    """Run the P0a-configured worker for warehouse_dag T=20 seed=0 once."""
    from experiments.exact_stl_benchmark_worker import parse_args, run_worker

    worker_argv = [
        "--output-json", "/dev/null",
        "--suite-id", "p0b-test",
        "--job-id", "p0b-test-warehouse-dag",
        "--requested-backend", "cpu",
        "--timing-mode", "warm",
        "--repetitions", "1",
        "--scene", "warehouse_dag",
        "--T", "20",
        "--seed", "0",
        "--page-size", "16",
        "--frontier-wave-size", "16",
        "--device-batch-size", "16",
        "--child-admission-budget", "4",
        "--prepared-node-rows",
        "--deterministic-bound-ordering",
        "--record-anytime-trace",
        "--anytime-trace-max-points", "256",
        "--record-proof-trace",
        "--proof-trace-max-points", "8192",
        "--mixed-precision-probes",
        "--no-mixed-precision-polish",
        "--max-nodes", "64",
        "--probe-iterations", "80",
        "--lookahead-groups", "1",
        "--objective-tolerance", "0.001",
        "--primal-heuristic-attempts", "4",
        "--primal-heuristic-candidates", "64",
        "--accept-validated-max-iter-primals",
        "--route-primal-rescue-lanes", "0",
        "--relaxation-completions", "64",
        "--completion-polishes", "8",
        "--completion-max-unresolved-events", "0",
        "--violation-branching",
        "--polish-iterations", "900",
        "--leaf-polish-iterations", "900",
    ]
    worker_args = parse_args(worker_argv)
    payload = run_worker(worker_args)
    record = payload["records"][0]
    full_upper = record.get("objective_upper_bound")
    if full_upper is not None and full_upper == full_upper:
        return float(full_upper)
    raw = record.get("raw_objective_upper_bound", 0)
    offset = record.get("objective_offset", 0)
    return float(raw) + float(offset)


def _run_warehouse_diagnostic(eps_w: float = 0.02) -> dict:
    return run_diagnostic(
        scene="warehouse_dag",
        T=20,
        seed=0,
        schemes=["uniform", "window", "transition"],
        probe_iterations=80,
        eps_w=eps_w,
        incumbent_U=None,
    )


class TestWarehouseDagIntegration:
    @pytest.fixture(scope="class")
    def warehouse_U(self):
        """Run worker once for warehouse_dag to obtain reference incumbent."""
        if not os.environ.get("JAX_PLATFORMS") == "cpu":
            pytest.skip("requires JAX_PLATFORMS=cpu in environment")
        return _get_warehouse_U()

    def _soundness_check(
        self,
        label: str,
        value: float,
        U: float,
    ) -> tuple[bool, float]:
        """A2.4: bound <= U + 1e-6 * max(1, |U|)."""
        if not math.isfinite(value):
            return False, float("nan")
        tolerance = 1e-6 * max(1.0, abs(U))
        okay = value <= U + tolerance
        return okay, value - U

    def test_diagnostic_returns_finite_bounds(self, warehouse_U):
        result = _run_warehouse_diagnostic()
        summary = result["summary"]
        for key in (
            "L_root_full", "L_max_full",
            "L_add_uniform", "L_add_window", "L_add_transition",
        ):
            val = summary[key]
            assert math.isfinite(val), f"{key} is not finite: {val}"

    def test_soundness_invariant(self, warehouse_U):
        result = _run_warehouse_diagnostic()
        summary = result["summary"]
        U = float(warehouse_U)
        assert U < float("inf")
        for key in (
            "L_root_full", "L_max_full",
            "L_add_uniform", "L_add_window", "L_add_transition",
        ):
            val = summary[key]
            passes, delta = self._soundness_check(key, val, U)
            assert passes, (
                f"{key}={val} violates A2.4 soundness: "
                f"exceeds U={U} by {delta}"
            )

    def test_bit_reproducible(self, warehouse_U):
        result1 = _run_warehouse_diagnostic()
        result2 = _run_warehouse_diagnostic()
        summary1 = result1["summary"]
        summary2 = result2["summary"]
        skip_keys = {"total_root_preprocessing_s"}  # wall-clock, not deterministic
        for key in summary1:
            if key in skip_keys:
                continue
            v1 = summary1[key]
            v2 = summary2[key]
            if isinstance(v1, float) and isinstance(v2, float):
                assert v1 == v2 or (v1 != v1 and v2 != v2), (
                    f"{key}: {v1} != {v2}"
                )
            else:
                assert v1 == v2, f"{key}: {v1} != {v2}"

    def test_weight_sums_to_one(self, warehouse_U):
        result = _run_warehouse_diagnostic()
        weight_data = result.get("weight_data", {})
        for scheme in ["uniform", "window", "transition"]:
            wd = weight_data[scheme]
            w_x = np.array(wd["w_x"])
            w_u = np.array(wd["w_u"])
            T = wd["T"]
            for t in range(T + 1):
                assert abs(float(np.sum(w_x[:, t])) - 1.0) < 1e-12, (
                    f"{scheme} x-stage {t}: sum={np.sum(w_x[:, t])}"
                )
            for t in range(T):
                assert abs(float(np.sum(w_u[:, t])) - 1.0) < 1e-12, (
                    f"{scheme} u-stage {t}: sum={np.sum(w_u[:, t])}"
                )

    def test_offset_partition(self, warehouse_U):
        result = _run_warehouse_diagnostic()
        weight_data = result.get("weight_data", {})
        objective_offset = result["objective_offset"]
        for scheme in ["uniform", "window", "transition"]:
            offset_g = np.array(weight_data[scheme]["offset_shares"])
            assert abs(float(np.sum(offset_g)) - objective_offset) < 1e-9, (
                f"{scheme}: sum offset_g={np.sum(offset_g)} != {objective_offset}"
            )

    def test_weights_positive(self, warehouse_U):
        result = _run_warehouse_diagnostic()
        weight_data = result.get("weight_data", {})
        for scheme in ["uniform", "window", "transition"]:
            w_x = np.array(weight_data[scheme]["w_x"])
            w_u = np.array(weight_data[scheme]["w_u"])
            assert np.all(w_x >= 0), f"{scheme} w_x has negative values"
            assert np.all(w_u >= 0), f"{scheme} w_u has negative values"