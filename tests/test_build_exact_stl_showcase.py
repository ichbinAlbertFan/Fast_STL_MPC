from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from experiments import build_exact_stl_showcase as showcase


def _sha(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _worker_record(backend: str, *, divergent: bool = False) -> dict:
    config = {"page_size": 16, "mixed_precision_probes": True}
    actual = "gpu" if backend == "cuda" else "cpu"
    stats = {
        "nodes_created": 10,
        "nodes_processed": 8 if not divergent else 9,
        "frontier_waves": 2,
        "probe_batches": 3,
        "probe_lanes": 32,
        "padded_lanes": 0,
        "certificate_prunes": 2,
        "bound_prunes": 1,
        "literal_cuts": 1,
        "learned_nogoods": 2,
        "exact_polish_batches": 1,
        "exact_polish_lanes": 2,
    }
    wall = 2.0 if backend == "cpu" else 1.0
    return {
        "schema_version": showcase.RECORD_SCHEMA,
        "suite_id": "suite-a",
        "job_id": f"{backend}-warm",
        "timing_mode": "warm",
        "repetition": 0,
        "scene": "multi_task_merge",
        "horizon": 32,
        "seed": 0,
        "task_complexity": {"logical_group_count": 10},
        "requested_backend": backend,
        "default_backend": actual,
        "devices": [{"platform": actual}],
        "fp64_enabled": True,
        "solver_config": config,
        "solver_config_sha256": _sha(config),
        "incumbent_obstacle_gate": "continuous",
        "status": "NODE_LIMIT",
        "objective_upper_bound": 11.0,
        "objective_lower_bound": 10.0,
        "relative_gap": 1.0 / 11.0,
        "stats": stats,
        "anytime_trace": None,
        "validation": {
            "valid": True,
            "minimum_stl_robustness": 0.1,
            "certified_obstacle_clearance_lower_bound": 0.02,
        },
        "validation_accepted": True,
        "event_assignments": [{"event_name": "target", "witness": 4}],
        "obstacle_assignment_count": 8,
        "certificate_fingerprints": ["certificate-a"],
        "timing": {
            "wall_solver_seconds": wall,
            "solver_internal_seconds": wall - 0.1,
            "breakdown_seconds": {"probe_device": 0.4},
            "device_timings_synchronized": True,
        },
        "git": {
            "revision": "a" * 40,
            "tracked_dirty": False,
        },
    }


def _write_worker(path: Path, backend: str, *, divergent: bool = False) -> None:
    record = _worker_record(backend, divergent=divergent)
    path.write_text(
        json.dumps(
            {
                "schema_version": showcase.WORKER_SCHEMA,
                "suite_id": "suite-a",
                "job_id": f"{backend}-warm",
                "requested_backend": backend,
                "timing_mode": "warm",
                "record_count": 1,
                "records": [record],
            }
        ),
        encoding="utf-8",
    )


def _write_replay(path: Path, *, matched: bool = True) -> None:
    fields = (
        "cohort", "scene", "horizon", "seed", "repetitions", "page_size",
        "lane_count", "need_full_lanes", "probe_iterations",
        "mixed_precision_probes", "cpu_wall_median_s", "cuda_wall_median_s",
        "cpu_probe_device_median_s", "cuda_probe_device_median_s",
        "counter_match", "discrete_output_match", "workload_sha256",
        "prepared_problem_sha256", "solver_config_sha256", "revision",
    )
    row = {
        "cohort": "fixed-masks",
        "scene": "multi_task_merge",
        "horizon": "32",
        "seed": "0",
        "repetitions": "5",
        "page_size": "16",
        "lane_count": "64",
        "need_full_lanes": "16",
        "probe_iterations": "80",
        "mixed_precision_probes": "true",
        "cpu_wall_median_s": "0.5",
        "cuda_wall_median_s": "0.25",
        "cpu_probe_device_median_s": "0.45",
        "cuda_probe_device_median_s": "0.15",
        "counter_match": "true",
        "discrete_output_match": "true" if matched else "false",
        "workload_sha256": "1" * 64,
        "prepared_problem_sha256": "2" * 64,
        "solver_config_sha256": "3" * 64,
        "revision": "b" * 40,
    }
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


def _write_trajectory(summary: Path, png: Path) -> None:
    summary.write_text(
        json.dumps(
            {
                "scene": "weaving_patrol",
                "horizon": 48,
                "seed": 1,
                "backend": "gpu",
                "git": {"revision": "c" * 40, "dirty": False},
                "incumbent_obstacle_gate": "continuous",
                "status": "NODE_LIMIT",
                "tracking_objective_upper_bound": 21.0,
                "tracking_lower_bound": 10.0,
                "full_objective_relative_gap": 11.0 / 21.0,
                "validation": {
                    "valid": True,
                    "continuous_obstacle_valid": True,
                    "minimum_stl_robustness": 0.03,
                    "certified_obstacle_clearance_lower_bound": 0.01,
                },
                "stats": {"nodes_processed": 64},
                "assignments": [{"event_name": "entry", "witness": 8}],
            }
        ),
        encoding="utf-8",
    )
    png.write_bytes(showcase.PNG_SIGNATURE + b"test-png")


def test_builds_file_scheme_js_and_work_matched_speedup(tmp_path: Path):
    cpu = tmp_path / "cpu.json"
    cuda = tmp_path / "cuda.json"
    replay = tmp_path / "replay.csv"
    _write_worker(cpu, "cpu")
    _write_worker(cuda, "cuda")
    _write_replay(replay)
    output = tmp_path / "docs" / "showcase-data.js"

    payload = showcase.build_payload(
        benchmark_jsons=[cpu, cuda],
        replay_csvs=[replay],
        trajectory_pairs=[],
        copy_assets=False,
        assets_dir=tmp_path / "assets",
        output_js=output,
    )
    showcase.write_showcase(output, payload)

    text = output.read_text(encoding="utf-8")
    assert text.startswith("window.EXACT_STL_SHOWCASE = {")
    assert text.endswith(";\n")
    assert payload["benchmark_pairs"][0]["work_matched"] is True
    assert payload["benchmark_pairs"][0]["cpu_over_cuda_speedup"] == 2.0
    assert payload["replay_evidence"][0]["cpu_over_cuda_wall_speedup"] == 2.0
    assert payload["provenance"]["payload_sha256"]


def test_search_divergence_never_receives_a_speedup_label(tmp_path: Path):
    cpu = tmp_path / "cpu.json"
    cuda = tmp_path / "cuda.json"
    replay = tmp_path / "replay.csv"
    _write_worker(cpu, "cpu")
    _write_worker(cuda, "cuda", divergent=True)
    _write_replay(replay, matched=False)

    payload = showcase.build_payload(
        benchmark_jsons=[cpu, cuda],
        replay_csvs=[replay],
        trajectory_pairs=[],
        copy_assets=False,
        assets_dir=tmp_path / "assets",
        output_js=tmp_path / "data.js",
    )

    pair = payload["benchmark_pairs"][0]
    assert pair["work_matched"] is False
    assert pair["cpu_over_cuda_speedup"] is None
    assert "stats.nodes_processed" in pair["divergence_reasons"]
    assert payload["replay_evidence"][0]["work_matched"] is False
    assert payload["replay_evidence"][0]["cpu_over_cuda_wall_speedup"] is None


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        (lambda record: record.update(schema_version="wrong"), "record schema"),
        (lambda record: record["git"].update(tracked_dirty=True), "dirty tracked tree"),
        (lambda record: record.update(default_backend="gpu"), "backend mismatch"),
        (lambda record: record["validation"].update(valid=False), "not valid"),
        (lambda record: record["git"].update(revision=None), "revision"),
    ),
)
def test_rejects_unpublishable_worker_records(tmp_path: Path, mutation, message):
    path = tmp_path / "worker.json"
    record = _worker_record("cpu")
    mutation(record)
    path.write_text(
        json.dumps(
            {
                "schema_version": showcase.WORKER_SCHEMA,
                "suite_id": "suite-a",
                "job_id": "cpu-warm",
                "requested_backend": "cpu",
                "timing_mode": "warm",
                "record_count": 1,
                "records": [record],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(showcase.ShowcaseDataError, match=message):
        showcase.load_worker_outputs([path])


def test_copies_validated_trajectory_atomically_and_records_hash(tmp_path: Path):
    summary = tmp_path / "summary.json"
    png = tmp_path / "trajectory.png"
    output = tmp_path / "docs" / "showcase-data.js"
    assets = output.parent / "assets"
    _write_trajectory(summary, png)

    trajectories = showcase.load_trajectories(
        [(summary, png)],
        copy_assets=True,
        assets_dir=assets,
        output_js=output,
    )

    record = trajectories[0]
    copied = output.parent / record["asset"]
    assert copied.is_file()
    assert copied.read_bytes() == png.read_bytes()
    assert record["asset_sha256"] == hashlib.sha256(png.read_bytes()).hexdigest()
    assert record["backend"] == "cuda"
    assert not list(assets.glob("*.tmp"))


def test_rejects_non_png_trajectory_asset(tmp_path: Path):
    summary = tmp_path / "summary.json"
    png = tmp_path / "trajectory.png"
    _write_trajectory(summary, png)
    png.write_text("not a png", encoding="utf-8")

    with pytest.raises(showcase.ShowcaseDataError, match="not a PNG"):
        showcase.load_trajectories(
            [(summary, png)],
            copy_assets=False,
            assets_dir=tmp_path / "assets",
            output_js=tmp_path / "data.js",
        )


def test_accepts_legacy_direct_summary_with_explicit_continuous_validation(
    tmp_path: Path,
):
    summary = tmp_path / "summary.json"
    png = tmp_path / "trajectory.png"
    _write_trajectory(summary, png)
    payload = json.loads(summary.read_text(encoding="utf-8"))
    del payload["incumbent_obstacle_gate"]
    summary.write_text(json.dumps(payload), encoding="utf-8")

    trajectories = showcase.load_trajectories(
        [(summary, png)],
        copy_assets=False,
        assets_dir=tmp_path / "assets",
        output_js=tmp_path / "data.js",
    )

    assert trajectories[0]["validation"]["continuous_obstacle_valid"] is True


def test_cli_without_bundled_replay_has_clear_trajectory_pair():
    args = showcase.parse_args(
        [
            "--trajectory",
            "summary.json",
            "plot.png",
            "--no-copy-assets",
        ]
    )

    assert args.trajectory == [[Path("summary.json"), Path("plot.png")]]
    assert args.copy_assets is False
    assert args.replay_csv == []
