from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from experiments.exact_stl_benchmark_worker import (
    _anytime_trace_record,
    _number_record,
    _result_record,
    _task_complexity_record,
    parse_args,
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
    assert record["timing"]["prepared_problem_setup_seconds"] is None
    assert record["timing"]["reused_prepared_problem"] is False
    assert record["timing"]["breakdown_seconds"] == {
        "setup": pytest.approx(0.001),
        "search_host": pytest.approx(0.002),
        "probe_device": pytest.approx(0.003),
        "probe_metadata_transfer": pytest.approx(0.004),
        "polish_refinement": pytest.approx(0.011),
        "validation_host": pytest.approx(0.007),
    }
    assert record["timing"]["breakdown_sum_seconds"] == pytest.approx(0.028)


def test_anytime_trace_record_applies_offset_and_preserves_nonfinite_kind():
    point = SimpleNamespace(
        sequence=7,
        event="wave_end",
        incumbent_source=None,
        elapsed_ms=12.5,
        search_elapsed_ms=10.0,
        frontier_wave=3,
        nodes_processed=16,
        frontier_size=8,
        incumbent_updates=1,
        objective=2.0,
        lower_bound=float("-inf"),
        relative_gap=float("inf"),
        wave_page_nodes=8,
        active_nodes=7,
        deferred_children=5,
        admission_budget=4,
        next_admission_budget=2,
        numerical_parked_delta=1,
        numerical_parked_total=3,
        fp64_recovery_delta=2,
        fp64_recovery_total=9,
        unresolved_count=3,
        closed_count=6,
    )
    trace = SimpleNamespace(points=(point,), truncated=True, max_points=32)

    record = _anytime_trace_record(trace, 5.0)

    assert record is not None
    assert record["schema_version"] == "exact-stl-anytime-trace-v1"
    assert record["clock"] == "time.perf_counter"
    assert record["elapsed_origin"] == "solve_event_stl_miqp_entry"
    assert record["search_elapsed_origin"] == "post_setup_search_start"
    assert record["time_unit"] == "milliseconds"
    assert record["max_points"] == 32
    assert record["truncated"] is True
    serialized = record["points"][0]
    assert serialized["sequence"] == 7
    assert serialized["objective_upper_bound"] == {
        "value": 7.0,
        "kind": "finite",
    }
    assert serialized["raw_objective_lower_bound"] == {
        "value": None,
        "kind": "negative_infinity",
    }
    assert serialized["objective_lower_bound"]["kind"] == "negative_infinity"
    assert serialized["relative_gap"]["kind"] == "positive_infinity"
    assert serialized["numerical_parked_delta"] == 1
    assert serialized["fp64_recovery_total"] == 9
    assert _number_record(float("nan"))["kind"] == "nan"


def test_worker_parses_opt_in_anytime_trace(tmp_path):
    base_arguments = (
        "--output-json",
        str(tmp_path / "result.json"),
        "--suite-id",
        "suite",
        "--job-id",
        "job",
        "--requested-backend",
        "cpu",
        "--timing-mode",
        "warm",
        "--scene",
        "scene",
    )
    args = parse_args(
        base_arguments
        + (
            "--record-anytime-trace",
            "--anytime-trace-max-points",
            "64",
            "--record-proof-trace",
            "--proof-trace-max-points",
            "96",
            "--segment-warm-numeric-repetitions",
            "4",
            "--branch-partition-strategy",
            "guided",
        )
    )

    assert args.record_anytime_trace is True
    assert args.anytime_trace_max_points == 64
    assert args.record_proof_trace is True
    assert args.proof_trace_max_points == 96
    assert args.segment_warm_numeric_repetitions == 4
    assert args.branch_partition_strategy == "guided"
    assert args.reuse_prepared_problem is False
    with pytest.raises(SystemExit):
        parse_args(
            base_arguments
            + ("--anytime-trace-max-points", "3")
        )


def test_worker_parses_opt_in_prepared_problem_reuse(tmp_path):
    args = parse_args(
        (
            "--output-json",
            str(tmp_path / "result.json"),
            "--suite-id",
            "suite",
            "--job-id",
            "job",
            "--requested-backend",
            "cpu",
            "--timing-mode",
            "warm",
            "--scene",
            "scene",
            "--reuse-prepared-problem",
        )
    )

    assert args.reuse_prepared_problem is True
    assert args.branch_partition_strategy == "adaptive"
