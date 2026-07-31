from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import maps_rss_mvp as mvp
from experiments import maps_rss_complex as complex_benchmark
from experiments import maps_rss_warm_runtime as warm_runtime
from experiments.maps_rss_warm_runtime import (
    WarmFamilyPolishRuntime,
    WarmPagedFamilyPolishRuntime,
    WarmSerialRuntime,
    make_fixed_pages,
)
from primal_dual_ilqr.maps_rss import MapsConfig, MapsResult, MapsStatus


def _small_cfg() -> MapsConfig:
    return MapsConfig(
        max_iterations=20,
        screen_iterations=2,
        family_iterations=2,
        polish_iterations=20,
        eps_abs=1e-4,
        eps_rel=1e-4,
    )


def _fake_result(
    scene: mvp.Scene,
    objective: float,
    status: MapsStatus = MapsStatus.SCREENED,
) -> MapsResult:
    horizon = scene.base.A.shape[0]
    state_dim = scene.base.Q.shape[-1]
    control_dim = scene.base.R.shape[-1]
    row_count = scene.nodes[0].C.shape[1]
    return MapsResult(
        x=jnp.zeros((horizon + 1, state_dim)),
        u=jnp.zeros((horizon + 1, control_dim)),
        w=jnp.zeros((horizon + 1, row_count)),
        y=jnp.zeros((horizon + 1, row_count)),
        iterations=jnp.asarray(1, dtype=jnp.int32),
        primal_residual=jnp.asarray(0.0),
        dual_residual=jnp.asarray(0.0),
        status=jnp.asarray(status, dtype=jnp.int32),
        objective=jnp.asarray(objective),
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
    assert benchmark.last_execution is not None
    assert benchmark.last_execution.results is benchmark.last_result
    assert len(benchmark.last_execution.global_indices) == len(statuses)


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


def test_fixed_pages_partition_and_pad_final_page():
    pages = make_fixed_pages(range(7), page_size=3)

    assert [page.global_indices for page in pages] == [
        (0, 1, 2),
        (3, 4, 5),
        (6,),
    ]
    assert [page.padded_indices for page in pages] == [
        (0, 1, 2),
        (3, 4, 5),
        (6, 6, 6),
    ]
    assert all(len(page.padded_indices) == 3 for page in pages)
    assert tuple(index for page in pages for index in page.global_indices) == tuple(
        range(7)
    )


@pytest.mark.parametrize("page_size", (0, -1))
def test_fixed_pages_reject_nonpositive_page_size(page_size):
    with pytest.raises(ValueError, match="page_size"):
        make_fixed_pages(range(3), page_size=page_size)


def test_paged_family_stops_before_later_pages(monkeypatch):
    scene = mvp.make_scene("simple", T=8, batch_size=8, seed=7)
    runtime = WarmPagedFamilyPolishRuntime(
        _small_cfg(), page_size=3, top_k=2, stop_after_valid=1
    )
    events: list[tuple[str, object]] = []

    def screen_page(_scene, page):
        events.append(("screen", page.padded_indices))
        return tuple(
            _fake_result(scene, float(index)) for index in page.global_indices
        )

    def polish(_scene, index, _screened):
        events.append(("polish", index))
        return _fake_result(scene, float(index), MapsStatus.QP_CONVERGED)

    def validate(_scene, index, _result, *, tolerance):
        del tolerance
        events.append(("validate", index))
        return index == 1, 0.0

    monkeypatch.setattr(runtime, "_screen_page", screen_page)
    monkeypatch.setattr(runtime, "_polish_candidate", polish)
    monkeypatch.setattr(
        warm_runtime,
        "original_candidate_scores",
        lambda _base, nodes, _results, **_kwargs: np.asarray(
            [1.0 if node is scene.nodes[1] else 2.0 for node in nodes]
        ),
    )
    monkeypatch.setattr(mvp, "validate_scene_result", validate)

    metrics, execution = runtime._execute_once(scene)

    assert events == [
        ("screen", (0, 1, 2)),
        ("polish", 1),
        ("validate", 1),
    ]
    assert execution.global_indices == (0, 1, 2)
    assert metrics.pages_processed == 1
    assert metrics.candidates_screened == 3
    assert metrics.polish_attempt_count == 1
    assert metrics.validated_count == 1
    assert metrics.incumbent_index == 1
    assert metrics.first_certified_page == 0
    assert not metrics.pool_exhausted


def test_paged_family_maps_second_page_lane_to_global_index(monkeypatch):
    scene = mvp.make_scene("simple", T=8, batch_size=7, seed=7)
    runtime = WarmPagedFamilyPolishRuntime(
        _small_cfg(), page_size=3, top_k=3, stop_after_valid=1
    )

    monkeypatch.setattr(
        runtime,
        "_screen_page",
        lambda _scene, page: tuple(
            _fake_result(scene, float(index)) for index in page.global_indices
        ),
    )
    monkeypatch.setattr(
        runtime,
        "_polish_candidate",
        lambda _scene, index, _screened: _fake_result(
            scene, float(index), MapsStatus.QP_CONVERGED
        ),
    )
    monkeypatch.setattr(
        warm_runtime,
        "original_candidate_scores",
        lambda _base, nodes, _results, **_kwargs: np.asarray(
            [-float(np.asarray(node.schedule_id)) for node in nodes]
        ),
    )
    monkeypatch.setattr(
        mvp,
        "validate_scene_result",
        lambda _scene, index, _result, **_kwargs: (index == 5, 0.0),
    )

    metrics, execution = runtime._execute_once(scene)

    assert execution.global_indices == (0, 1, 2, 3, 4, 5)
    assert metrics.pages_processed == 2
    assert metrics.incumbent_index == 5
    assert metrics.first_certified_page == 1


def test_paged_family_exhausts_without_padding_results(monkeypatch):
    scene = mvp.make_scene("simple", T=8, batch_size=5, seed=7)
    runtime = WarmPagedFamilyPolishRuntime(
        _small_cfg(), page_size=3, top_k=3, stop_after_valid=1
    )
    screen_calls: list[tuple[int, ...]] = []

    def screen_page(_scene, page):
        screen_calls.append(page.padded_indices)
        return tuple(
            _fake_result(scene, float(index)) for index in page.global_indices
        )

    monkeypatch.setattr(runtime, "_screen_page", screen_page)
    monkeypatch.setattr(
        runtime,
        "_polish_candidate",
        lambda _scene, index, _screened: _fake_result(
            scene, float(index), MapsStatus.QP_CONVERGED
        ),
    )
    monkeypatch.setattr(
        warm_runtime,
        "original_candidate_scores",
        lambda _base, nodes, _results, **_kwargs: np.arange(len(nodes)),
    )
    monkeypatch.setattr(
        mvp,
        "validate_scene_result",
        lambda _scene, _index, _result, **_kwargs: (False, -np.inf),
    )

    metrics, execution = runtime._execute_once(scene)

    assert screen_calls == [(0, 1, 2), (3, 4, 4)]
    assert execution.global_indices == (0, 1, 2, 3, 4)
    assert np.asarray(execution.results.status).shape == (5,)
    assert metrics.pages_processed == 2
    assert metrics.candidates_screened == 5
    assert metrics.padded_lane_count == 1
    assert metrics.polish_attempt_count == 5
    assert metrics.validation_attempt_count == 5
    assert metrics.pool_exhausted
    assert not metrics.success
    assert np.isposinf(metrics.first_valid_ms)
    assert metrics.incumbent_index == -1
    assert np.isposinf(metrics.incumbent_objective)


def test_serial_equal_stop_uses_first_validator_certificate(monkeypatch):
    scene = mvp.make_scene("simple", T=8, batch_size=5, seed=7)
    runtime = WarmSerialRuntime(_small_cfg(), stop_after_valid=1)
    solved: list[int] = []
    validated: list[int] = []

    def solve(_scene, index):
        solved.append(index)
        return _fake_result(scene, float(index), MapsStatus.QP_CONVERGED)

    def validate(_scene, index, _result, **_kwargs):
        validated.append(index)
        return index == 2, 0.0

    monkeypatch.setattr(runtime, "_solve_candidate", solve)
    monkeypatch.setattr(mvp, "validate_scene_result", validate)

    metrics, execution = runtime._execute_once(scene)

    assert solved == [0, 1, 2]
    assert validated == [0, 1, 2]
    assert execution.global_indices == (0, 1, 2)
    assert metrics.validation_attempt_count == 3
    assert metrics.polish_attempt_count == 3
    assert metrics.validated_count == 1
    assert metrics.incumbent_index == 2
    assert not metrics.pool_exhausted
    statuses = np.asarray(execution.results.status, dtype=np.int32)
    assert statuses.tolist() == [
        MapsStatus.QP_CONVERGED,
        MapsStatus.QP_CONVERGED,
        MapsStatus.VALIDATED_FEASIBLE,
    ]


@pytest.mark.parametrize(
    "scene",
    (
        pytest.param(
            mvp.make_scene("simple", T=8, batch_size=3, seed=7),
            id="legacy-node-rows",
        ),
        pytest.param(
            complex_benchmark.make_complex_scene(
                "warehouse_dag", T=20, batch_size=5, seed=7
            ),
            id="compiled-event-graph",
        ),
    ),
)
def test_paged_runtime_executes_real_fixed_shape_and_padding(scene, monkeypatch):
    runtime = WarmPagedFamilyPolishRuntime(
        _small_cfg(), page_size=2, top_k=2, stop_after_valid=1
    )
    monkeypatch.setattr(
        mvp,
        "validate_scene_result",
        lambda _scene, _index, _result, **_kwargs: (False, -np.inf),
    )

    metrics, execution = runtime._execute_once(scene)

    expected_pages = (len(scene.nodes) + 1) // 2
    assert metrics.pages_processed == expected_pages
    assert metrics.candidates_screened == len(scene.nodes)
    assert metrics.polish_attempt_count == len(scene.nodes)
    assert metrics.padded_lane_count == len(scene.nodes) % 2
    assert metrics.pool_exhausted
    assert execution.global_indices == tuple(range(len(scene.nodes)))
    assert np.asarray(execution.results.status).shape == (len(scene.nodes),)
