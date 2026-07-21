from __future__ import annotations

import numpy as np
import pytest

from experiments import maps_rss_mvp as mvp
from experiments.maps_rss_warm_runtime import (
    WarmFamilyPolishRuntime,
    WarmSerialRuntime,
)
from primal_dual_ilqr.maps_rss import MapsConfig, MapsStatus


def _small_cfg() -> MapsConfig:
    return MapsConfig(
        max_iterations=20,
        screen_iterations=2,
        family_iterations=2,
        polish_iterations=20,
        eps_abs=1e-4,
        eps_rel=1e-4,
    )


@pytest.mark.parametrize(
    "runtime",
    (
        pytest.param(WarmSerialRuntime(_small_cfg()), id="serial"),
        pytest.param(
            WarmFamilyPolishRuntime(
                _small_cfg(), top_k=2, max_families=1, min_valid=1
            ),
            id="family-polish",
        ),
    ),
)
def test_warm_runtime_keeps_raw_complete_method_repeats(runtime):
    scene = mvp.make_scene("simple", T=8, batch_size=2, seed=7)

    benchmark = runtime.benchmark(scene, repeats=2, warmup_runs=1)

    assert benchmark.warmup_runs == 1
    assert len(benchmark.repeats) == 2
    assert benchmark.median_wall_ms > 0.0
    assert benchmark.p95_wall_ms >= benchmark.median_wall_ms
    assert benchmark.p95_first_valid_ms >= benchmark.median_first_valid_ms
    assert 0.0 <= benchmark.success_rate <= 1.0
    for record in benchmark.repeats:
        assert record.method == runtime.method
        assert record.wall_ms > 0.0
        if record.success:
            assert record.first_valid_ms <= record.wall_ms
        else:
            assert np.isposinf(record.first_valid_ms)
        assert record.candidate_count == 2
        assert record.validation_attempt_count > 0
        assert record.validated_count <= record.validation_attempt_count

    statuses = np.asarray(benchmark.last_result.status, dtype=np.int32)
    assert np.all(
        np.isin(
            statuses,
            tuple(status.value for status in MapsStatus),
        )
    )


def test_warm_runtime_rejects_unimplemented_circle_scp_path():
    scene = mvp.make_scene("circle_scp", T=8, batch_size=1, seed=7)
    runtime = WarmSerialRuntime(_small_cfg())

    with pytest.raises(ValueError, match="circle-SCP"):
        runtime.benchmark(scene, repeats=1)


def test_warm_runtime_requires_an_unmeasured_warmup():
    scene = mvp.make_scene("simple", T=8, batch_size=1, seed=7)
    runtime = WarmSerialRuntime(_small_cfg())

    with pytest.raises(ValueError, match="warmup_runs"):
        runtime.benchmark(scene, repeats=1, warmup_runs=0)
