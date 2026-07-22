from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from experiments.exact_stl_benchmark_worker import (
    _result_record,
    _task_complexity_record,
)


def test_task_complexity_uses_exact_domain_group_sizes():
    task = SimpleNamespace(
        events=(object(), object()),
        precedence=(object(),),
        always=(object(), object()),
        strong_until=(object(),),
        obstacles=(object(),),
    )
    model = SimpleNamespace(
        event_group_count=2,
        options=((0, 1, 2), (0, 1), (0, 1, 2, 3), (0, 1, 2, 3)),
    )

    complexity = _task_complexity_record(task, model)

    assert complexity == {
        "event_count": 2,
        "precedence_count": 1,
        "always_predicate_count": 2,
        "strong_until_count": 1,
        "event_group_count": 2,
        "event_total_options": 5,
        "obstacle_count": 1,
        "obstacle_group_count": 2,
        "obstacle_total_options": 8,
        "logical_group_count": 4,
        "logical_total_options": 13,
    }


@dataclass(frozen=True)
class _FakeStats:
    setup_ms: float = 1.0
    search_host_ms: float = 2.0
    probe_device_ms: float = 3.0
    probe_metadata_transfer_ms: float = 4.0
    polish_refinement_ms: float = 11.0
    validation_host_ms: float = 7.0
    elapsed_ms: float = 28.0


@dataclass(frozen=True)
class _FakeSolverConfig:
    objective_tolerance: float = 1e-3


class _FakeJax:
    config = SimpleNamespace(jax_enable_x64=True)

    @staticmethod
    def devices():
        return ()

    @staticmethod
    def default_backend():
        return "cpu"


def test_result_record_exposes_synchronized_timing_breakdown():
    args = SimpleNamespace(
        suite_id="suite",
        job_id="job",
        scene="scene",
        T=12,
        seed=3,
        requested_backend="cpu",
        sampled_only=False,
    )
    result = SimpleNamespace(
        objective=2.0,
        lower_bound=1.5,
        relative_gap=0.25,
        validation=None,
        status=SimpleNamespace(name="NODE_LIMIT"),
        stats=_FakeStats(),
        assignments=(),
        obstacle_assignments=(),
        conflicts=(),
    )
    complexity = {"logical_group_count": 9}

    record = _result_record(
        args=args,
        runtime=SimpleNamespace(jax=_FakeJax()),
        result=result,
        solver_config=_FakeSolverConfig(),
        objective_offset=0.0,
        timing_mode="warm",
        repetition=0,
        wall_solver_seconds=0.03,
        warmup_solver_seconds=0.04,
        environment={},
        git={},
        task_complexity=complexity,
    )

    assert record["task_complexity"] == complexity
    assert record["timing"]["device_timings_synchronized"] is True
    assert record["timing"]["breakdown_seconds"] == {
        "setup": pytest.approx(0.001),
        "search_host": pytest.approx(0.002),
        "probe_device": pytest.approx(0.003),
        "probe_metadata_transfer": pytest.approx(0.004),
        "polish_refinement": pytest.approx(0.011),
        "validation_host": pytest.approx(0.007),
    }
    assert record["timing"]["breakdown_sum_seconds"] == pytest.approx(0.028)
