from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import pytest

from experiments.run_exact_stl_bcfs_scaling import (
    SCHEMA_VERSION,
    ScalingCell,
    ScalingJob,
    build_job_command,
    summarize_payloads,
)
from experiments.run_exact_stl_segment_scaling import (
    RECORD_SCHEMA_VERSION,
    WORKER_SCHEMA_VERSION,
)


def _args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        output_dir=tmp_path,
        python_executable=Path("/python"),
        suite_id="test-bcfs-scaling",
        backend="cpu",
        repetitions=2,
        page_size=16,
        frontier_wave_size=16,
        device_batch_size=16,
        child_admission_budget=4,
        bound_order_quantum=1e-4,
        anytime_trace_max_points=256,
        root_option_bound_iterations=2000,
        conditional_refresh_iterations=160,
        boundary_condensed_iterations=64,
        fair_child_admission_slots=1,
        max_nodes=64,
        probe_iterations=80,
        order_seed=0,
        gap_targets=(0.10, 0.20),
        cells=[ScalingCell("warehouse_dag", 48, 0)],
    )


def _trace(gap: float) -> dict:
    return {
        "points": [
            {
                "elapsed_ms": 1000.0,
                "objective_upper_bound": {
                    "kind": "finite",
                    "value": 20.0,
                },
                "relative_gap": {"kind": "finite", "value": gap},
            }
        ]
    }


def _record(*, variant: str, repetition: int) -> dict:
    bcfs = variant == "bcfs"
    probe_lanes = 40 if bcfs else 100
    bcfs_lanes = 120 if bcfs else 0
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "scene": "warehouse_dag",
        "horizon": 48,
        "seed": 0,
        "repetition": repetition,
        "status": "NODE_LIMIT",
        "validation_accepted": True,
        "solver_config": {
            "max_nodes": 64,
            "root_segment_bounds": False,
            "boundary_condensed_bounds": bcfs,
            "conditional_bound_refresh": not bcfs,
            "fair_child_admission_slots": 1 if bcfs else 0,
        },
        "stats": {
            "nodes_processed": 64,
            "probe_lanes": probe_lanes,
            "bound_prunes": 10,
            "conditional_refresh_lanes": 0 if bcfs else 20,
            "conditional_refresh_lifts": 0,
            "boundary_condensed_batches": 8 if bcfs else 0,
            "boundary_condensed_lanes": bcfs_lanes,
            "boundary_condensed_valid_lanes": bcfs_lanes,
            "boundary_condensed_invalid_lanes": 0,
            "boundary_condensed_fallback_lanes": 16 if bcfs else 0,
            "boundary_condensed_saved_probe_lanes": 104 if bcfs else 0,
            "boundary_condensed_bound_only_nodes": 64 if bcfs else 0,
            "boundary_condensed_prunes": 2 if bcfs else 0,
            "boundary_condensed_lifts": 3 if bcfs else 0,
            "boundary_condensed_device_ms": 80.0 if bcfs else 0.0,
            "boundary_condensed_transfer_ms": 10.0 if bcfs else 0.0,
            "fair_child_admissions": 5 if bcfs else 0,
            "fair_child_admission_waves": 4 if bcfs else 0,
        },
        "timing": {
            "solver_internal_seconds": (
                (4.0, 6.0)[repetition]
                if bcfs
                else (8.0, 10.0)[repetition]
            ),
            "prepared_problem_setup_seconds": 30.0,
        },
        "objective_lower_bound": 18.0 if bcfs else 16.0,
        "objective_upper_bound": 20.0,
        "relative_gap": 0.10 if bcfs else 0.20,
        "objective_semantics": "full",
        "objective_offset": 12.0,
        "anytime_trace": _trace(0.10 if bcfs else 0.20),
    }


def _payload(args: argparse.Namespace, *, variant: str) -> dict:
    return {
        "schema_version": WORKER_SCHEMA_VERSION,
        "suite_id": args.suite_id,
        "job_id": f"warehouse_dag-T48-seed0-{variant}",
        "timing_mode": "warm",
        "requested_backend": "cpu",
        "records": [
            _record(variant=variant, repetition=repetition)
            for repetition in range(args.repetitions)
        ],
    }


def test_bcfs_commands_freeze_feature_pair(tmp_path: Path) -> None:
    args = _args(tmp_path)
    cell = args.cells[0]
    reference = build_job_command(
        args,
        cell,
        "reference",
        job_id="reference",
        output_json=tmp_path / "reference.json",
    )
    bcfs = build_job_command(
        args,
        cell,
        "bcfs",
        job_id="bcfs",
        output_json=tmp_path / "bcfs.json",
    )
    assert "--no-boundary-condensed-bounds" in reference
    assert "--conditional-bound-refresh" in reference
    assert "--boundary-condensed-bounds" in bcfs
    assert "--no-conditional-bound-refresh" in bcfs
    fair_slots = bcfs.index("--fair-child-admission-slots")
    assert bcfs[fair_slots + 1] == "1"
    reference_fair_slots = reference.index("--fair-child-admission-slots")
    assert reference[reference_fair_slots + 1] == "0"
    assert "--no-root-segment-bounds" in reference
    assert "--no-root-segment-bounds" in bcfs
    repetitions = bcfs.index("--repetitions")
    assert bcfs[repetitions + 1] == "2"


def test_runner_starts_as_a_direct_script(tmp_path: Path) -> None:
    completed = subprocess.run(
        (
            sys.executable,
            "experiments/run_exact_stl_bcfs_scaling.py",
            "--output-dir",
            str(tmp_path / "dry-run"),
            "--cell",
            "weaving_patrol:64:2",
            "--allow-dirty",
            "--dry-run",
        ),
        check=True,
        capture_output=True,
        text=True,
    )
    assert "exact_stl_benchmark_worker.py" in completed.stdout


def test_summary_uses_prepared_time_and_verified_lanes(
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
        for variant in ("reference", "bcfs")
    }
    payloads = {
        (cell, variant): _payload(args, variant=variant)
        for variant in ("reference", "bcfs")
    }

    summary = summarize_payloads(payloads, jobs=jobs, args=args)

    assert summary["schema_version"] == SCHEMA_VERSION
    assert summary["pair_count"] == 2
    aggregate = summary["aggregates"][0]
    assert aggregate["reference_solver_seconds"]["median"] == 9.0
    assert aggregate["bcfs_solver_seconds"]["median"] == 5.0
    assert aggregate["prepared_solve_speedup"] == pytest.approx(1.8)
    assert aggregate["bcfs_lanes"] == 120
    assert aggregate["bcfs_probe_lanes"] == 40
    assert aggregate["fair_child_admissions"] == 5
    assert summary["overall"]["aggregate_probe_ratio"] == pytest.approx(0.4)


def test_summary_rejects_unverified_bcfs_lane(tmp_path: Path) -> None:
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
        for variant in ("reference", "bcfs")
    }
    payloads = {
        (cell, variant): _payload(args, variant=variant)
        for variant in ("reference", "bcfs")
    }
    payloads[cell, "bcfs"]["records"][0]["stats"][
        "boundary_condensed_invalid_lanes"
    ] = 1

    with pytest.raises(ValueError, match="unverified BCFS lanes"):
        summarize_payloads(payloads, jobs=jobs, args=args)
