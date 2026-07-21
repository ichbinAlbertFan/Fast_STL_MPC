from __future__ import annotations

import csv
from dataclasses import replace
import json

import jax.numpy as jnp

from experiments import maps_rss_mvp as mvp
from experiments.maps_rss_warm_runtime import (
    WarmBenchmark,
    WarmRunMetrics,
)
from experiments.run_maps_rss_warm import (
    WARM_BENCHMARK_SCHEMA_VERSION,
    build_csv_rows,
    write_csv,
)
from primal_dual_ilqr.maps_rss import MapsConfig, MapsResult, MapsStatus


def _result() -> MapsResult:
    return MapsResult(
        x=jnp.zeros((1, 1, 1)),
        u=jnp.zeros((1, 1, 1)),
        w=jnp.zeros((1, 1, 1)),
        y=jnp.zeros((1, 1, 1)),
        iterations=jnp.zeros(1, dtype=jnp.int32),
        primal_residual=jnp.zeros(1),
        dual_residual=jnp.zeros(1),
        status=jnp.asarray([MapsStatus.VALIDATED_FEASIBLE], dtype=jnp.int32),
        objective=jnp.asarray([-2.0]),
    )


def test_warm_runner_writes_one_provenance_complete_row_per_repeat(tmp_path):
    scene = replace(
        mvp.make_scene("simple", T=8, batch_size=2, seed=7),
        objective_offset=20.0,
        candidate_pool_hash="a" * 64,
    )
    records = tuple(
        WarmRunMetrics(
            method="family+polish",
            wall_ms=10.0 + index,
            first_valid_ms=5.0 + index,
            success=True,
            candidate_count=2,
            validation_attempt_count=2,
            validated_count=1,
            incumbent_index=0,
            incumbent_objective=-2.0,
        )
        for index in range(2)
    )
    benchmark = WarmBenchmark("family+polish", 1, records, _result())
    cfg = MapsConfig(screen_iterations=2, polish_iterations=4)
    runtime_config = {
        "repeats": 2,
        "warmup_runs": 1,
        "top_k": 2,
        "max_families": 1,
        "min_valid": 1,
        "timing_scope": "prebuilt-scene-to-certified-device-result",
    }

    rows = build_csv_rows(
        scene,
        benchmark,
        seed=7,
        cfg=cfg,
        runtime_config=runtime_config,
        source_revision="1" * 40,
        source_tree_dirty=False,
        backend="cpu",
        device="test-cpu",
    )
    output = tmp_path / "warm.csv"
    write_csv(output, rows)
    loaded = list(csv.DictReader(output.open(encoding="utf-8")))

    assert len(loaded) == 2
    assert [int(row["repeat_index"]) for row in loaded] == [0, 1]
    assert all(
        row["benchmark_schema_version"] == WARM_BENCHMARK_SCHEMA_VERSION
        for row in loaded
    )
    assert all(row["candidate_pool_hash"] == "a" * 64 for row in loaded)
    assert all(float(row["tracking_objective"]) == 18.0 for row in loaded)
    assert all(
        json.loads(row["solver_config"])["polish_iterations"] == 4
        for row in loaded
    )
    assert all(json.loads(row["runtime_config"])["repeats"] == 2 for row in loaded)
