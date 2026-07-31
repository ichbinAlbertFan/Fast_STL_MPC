from __future__ import annotations

import argparse
import copy
from pathlib import Path

import pytest

from experiments.run_exact_stl_segment_scaling import (
    RECORD_SCHEMA_VERSION,
    SCHEMA_VERSION,
    WORKER_SCHEMA_VERSION,
    ScalingCell,
    ScalingJob,
    build_job_command,
    parse_cell,
    preserve_interrupted_log,
    summarize_payloads,
)


def _args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        output_dir=tmp_path,
        python_executable=Path("/python"),
        suite_id="test-scaling",
        backend="cpu",
        repetitions=1,
        page_size=16,
        frontier_wave_size=16,
        device_batch_size=16,
        child_admission_budget=4,
        bound_order_quantum=1e-4,
        anytime_trace_max_points=256,
        root_option_bound_iterations=2000,
        conditional_refresh_iterations=160,
        max_nodes=64,
        probe_iterations=80,
        order_seed=0,
        gap_targets=(0.05, 0.10, 0.20),
        cells=[ScalingCell("warehouse_dag", 48, 0)],
    )


def _trace(points):
    return {
        "points": [
            {
                "elapsed_ms": elapsed_ms,
                "objective_upper_bound": {
                    "kind": "finite",
                    "value": upper,
                },
                "relative_gap": {
                    "kind": "finite",
                    "value": gap,
                },
            }
            for elapsed_ms, upper, gap in points
        ]
    }


def _payload(
    args: argparse.Namespace,
    *,
    variant: str,
) -> dict:
    parametric = variant == "parametric"
    config = {
        "max_nodes": 64,
        "root_segment_bounds": parametric,
        "root_segment_parametric_bounds": parametric,
        "root_segment_refine_rounds": 0 if parametric else 1,
        "segment_frontier_refresh": False,
    }
    stats = {
        "nodes_processed": 64,
        "probe_lanes": 80 if parametric else 100,
        "bound_prunes": 20 if parametric else 10,
        "root_bound_table_node_lifts": 30,
        "segment_bound_classes": 10 if parametric else 0,
        "segment_bound_raw_factors": 100 if parametric else 0,
        "segment_bound_transition_classes": 8 if parametric else 0,
        "segment_bound_valid_classes": 10 if parametric else 0,
        "segment_bound_dp_evaluations": 40 if parametric else 0,
        "segment_bound_dp_lifts": 12 if parametric else 0,
    }
    record = {
        "schema_version": RECORD_SCHEMA_VERSION,
        "scene": "warehouse_dag",
        "horizon": 48,
        "seed": 0,
        "status": "NODE_LIMIT",
        "validation_accepted": True,
        "solver_config": config,
        "stats": stats,
        "timing": {"solver_internal_seconds": 5.0 if parametric else 6.0},
        "objective_lower_bound": 18.0 if parametric else 16.0,
        "objective_upper_bound": 20.0,
        "relative_gap": 0.10 if parametric else 0.20,
        "objective_semantics": "full",
        "objective_offset": 12.0,
        "anytime_trace": _trace(
            (
                ((2000, 20.0, 0.19), (4000, 20.0, 0.10))
                if parametric
                else ((1000, 20.0, 0.30), (5000, 20.0, 0.20))
            )
        ),
    }
    return {
        "schema_version": WORKER_SCHEMA_VERSION,
        "suite_id": args.suite_id,
        "job_id": f"warehouse_dag-T48-seed0-{variant}",
        "timing_mode": "warm",
        "requested_backend": "cpu",
        "records": [record],
        "prepared_segment_warm_numeric": (
            {
                "total_numeric_seconds": 1.0,
                "full_lower_bound": 12.0,
            }
            if parametric
            else None
        ),
    }


def test_scaling_cell_and_variant_commands(tmp_path: Path) -> None:
    assert parse_cell("warehouse_dag:48:2") == ScalingCell(
        "warehouse_dag",
        48,
        2,
    )
    with pytest.raises(argparse.ArgumentTypeError):
        parse_cell("unknown:48:0")

    args = _args(tmp_path)
    cell = args.cells[0]
    baseline = build_job_command(
        args,
        cell,
        "baseline",
        job_id="baseline",
        output_json=tmp_path / "baseline.json",
    )
    parametric = build_job_command(
        args,
        cell,
        "parametric",
        job_id="parametric",
        output_json=tmp_path / "parametric.json",
    )
    assert "--no-root-segment-bounds" in baseline
    assert "--root-segment-bounds" in parametric
    assert "--root-segment-parametric-bounds" in parametric
    refine_index = parametric.index("--root-segment-refine-rounds")
    assert parametric[refine_index + 1] == "0"
    assert "--no-segment-frontier-refresh" in parametric
    repetitions_index = parametric.index("--repetitions")
    assert parametric[repetitions_index + 1] == "1"


def test_preserve_interrupted_log_uses_new_attempt_without_overwrite(
    tmp_path: Path,
) -> None:
    log = tmp_path / "worker.log"
    first = tmp_path / "worker.interrupted-1.log"
    log.write_text("second partial attempt\n", encoding="utf-8")
    first.write_text("first partial attempt\n", encoding="utf-8")

    preserved = preserve_interrupted_log(log)

    assert preserved == tmp_path / "worker.interrupted-2.log"
    assert preserved.read_text(encoding="utf-8") == "second partial attempt\n"
    assert first.read_text(encoding="utf-8") == "first partial attempt\n"
    assert not log.exists()
    assert preserve_interrupted_log(log) is None


def test_scaling_summary_uses_class_work_and_strict_pairs(
    tmp_path: Path,
) -> None:
    args = _args(tmp_path)
    cell = args.cells[0]
    jobs = {
        (cell, variant): ScalingJob(
            cell=cell,
            variant=variant,
            job_id=f"{cell.cell_id}-{variant}",
            output_json=tmp_path / f"{variant}.json",
            log_path=tmp_path / f"{variant}.log",
            command=(),
        )
        for variant in ("baseline", "parametric")
    }
    payloads = {
        (cell, variant): _payload(args, variant=variant)
        for variant in ("baseline", "parametric")
    }
    summary = summarize_payloads(payloads, jobs=jobs, args=args)
    assert summary["schema_version"] == SCHEMA_VERSION
    assert summary["pair_count"] == 1
    pair = summary["pairs"][0]
    assert pair["same_initial_upper_bound"]
    assert pair["total_speedup"] == pytest.approx(1.0)
    assert pair["probe_ratio"] == pytest.approx(0.8)
    assert pair["compression_ratio"] == pytest.approx(10.0)
    assert pair["baseline_time_to_own_final_gap_seconds"] == pytest.approx(5.0)
    assert pair["parametric_time_to_baseline_final_gap_seconds"] == (
        pytest.approx(3.0)
    )
    assert pair["parametric_time_to_gap_10_seconds"] == pytest.approx(5.0)


def test_repeated_summary_separates_prepared_and_fresh_numeric_time(
    tmp_path: Path,
) -> None:
    args = _args(tmp_path)
    args.repetitions = 3
    cell = args.cells[0]
    jobs = {
        (cell, variant): ScalingJob(
            cell=cell,
            variant=variant,
            job_id=f"{cell.cell_id}-{variant}",
            output_json=tmp_path / f"{variant}.json",
            log_path=tmp_path / f"{variant}.log",
            command=(),
        )
        for variant in ("baseline", "parametric")
    }
    payloads = {}
    for variant, solver_samples in (
        ("baseline", (6.0, 7.0, 5.0)),
        ("parametric", (5.0, 4.0, 6.0)),
    ):
        payload = _payload(args, variant=variant)
        records = []
        numeric_samples = []
        for repetition, solver_seconds in enumerate(solver_samples):
            record = copy.deepcopy(payload["records"][0])
            record["repetition"] = repetition
            record["timing"]["solver_internal_seconds"] = solver_seconds
            if variant == "parametric":
                class_seconds = (1.0, 1.5, 0.5)[repetition]
                numeric = {
                    "total_numeric_seconds": class_seconds,
                    "full_lower_bound": 12.0,
                }
                record["timing"]["prepared_segment_warm_numeric"] = numeric
                numeric_samples.append(numeric)
            records.append(record)
        payload["records"] = records
        payload["prepared_segment_warm_numeric_repetitions"] = (
            numeric_samples if numeric_samples else None
        )
        payloads[cell, variant] = payload

    summary = summarize_payloads(payloads, jobs=jobs, args=args)

    assert summary["pair_count"] == 3
    assert summary["aggregate_count"] == 1
    aggregate = summary["aggregates"][0]
    assert aggregate["baseline_solver_seconds"]["median"] == pytest.approx(6.0)
    assert aggregate["parametric_solver_seconds"]["median"] == pytest.approx(5.0)
    assert aggregate["parametric_class_seconds"]["median"] == pytest.approx(1.0)
    assert aggregate["prepared_solve_speedup"] == pytest.approx(1.2)
    assert aggregate["fresh_numeric_speedup"] == pytest.approx(1.0)
    assert len(aggregate["fresh_numeric_speedup_bootstrap_95"]) == 2
