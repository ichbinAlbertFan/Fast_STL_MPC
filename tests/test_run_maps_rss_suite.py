from __future__ import annotations

from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from experiments import run_maps_rss_suite as suite
from experiments.run_maps_rss_suite import SuiteJob, build_jobs, parse_args


def test_suite_builds_complete_randomized_isolated_job_matrix(tmp_path: Path):
    args = parse_args(
        (
            "--output-dir",
            str(tmp_path),
            "--scenes",
            "warehouse_dag",
            "moving_until",
            "--seeds",
            "7",
            "8",
            "--order-seed",
            "11",
            "--no-plot-representatives",
        )
    )

    jobs = build_jobs(args)

    assert len(jobs) == 28
    assert len({job.output_csv for job in jobs}) == len(jobs)
    assert sum(job.phase == "quality" for job in jobs) == 12
    assert sum(job.phase == "warm" for job in jobs) == 8
    assert sum(job.phase == "online" for job in jobs) == 8
    assert {
        job.method for job in jobs if job.phase == "quality"
    } == {"osqp-pool-reference", "serial-active-gram", "family+polish"}
    assert {
        job.method for job in jobs if job.phase == "online"
    } == {"serial-active-gram", "paged-family+polish"}
    assert all("--output-csv" in job.command for job in jobs)
    assert [job.command for job in jobs] == [
        job.command for job in build_jobs(args)
    ]
    assert all(
        "--page-size" not in job.command and "--protocol" not in job.command
        for job in jobs
        if job.phase == "quality"
    )


def test_suite_quality_commands_can_emit_representative_plots(tmp_path: Path):
    args = parse_args(
        (
            "--output-dir",
            str(tmp_path),
            "--mode",
            "quality",
            "--scenes",
            "warehouse_dag",
            "--seeds",
            "7",
        )
    )

    jobs = build_jobs(args)
    family = next(job for job in jobs if job.method == "family+polish")
    serial = next(job for job in jobs if job.method == "serial-active-gram")

    assert "--plot-dir" in family.command
    assert "--plot-dir" not in serial.command


def test_suite_online_commands_use_first_certificate_protocol(tmp_path: Path):
    args = parse_args(
        (
            "--output-dir",
            str(tmp_path),
            "--mode",
            "online",
            "--scenes",
            "warehouse_dag",
            "--seeds",
            "7",
            "--page-size",
            "8",
            "--top-k",
            "8",
        )
    )

    jobs = build_jobs(args)

    assert len(jobs) == 2
    assert {job.method for job in jobs} == {
        "paged-family+polish",
        "serial-active-gram",
    }
    for job in jobs:
        assert job.phase == "online"
        assert job.command[job.command.index("--protocol") + 1] == (
            "first-certified-v1"
        )
        assert job.command[job.command.index("--page-size") + 1] == "8"
        assert "--min-valid" not in job.command


def test_suite_online_randomizes_adjacent_seed_blocks(tmp_path: Path):
    args = parse_args(
        (
            "--output-dir",
            str(tmp_path),
            "--mode",
            "online",
            "--scenes",
            "warehouse_dag",
            "moving_until",
            "--seeds",
            "7",
            "8",
        )
    )

    jobs = build_jobs(args)

    assert len(jobs) == 8
    for offset in range(0, len(jobs), 2):
        block = jobs[offset : offset + 2]
        assert len({(job.scene, job.seed) for job in block}) == 1
        assert {job.method for job in block} == {
            "paged-family+polish",
            "serial-active-gram",
        }


def test_suite_job_result_records_log_and_output_hashes(tmp_path, monkeypatch):
    output = tmp_path / "isolated" / "result.csv"
    job = SuiteJob(
        phase="online",
        scene="warehouse_dag",
        seed=7,
        method="paged-family+polish",
        output_csv=output,
        command=("fake", "command"),
    )

    def fake_run(command, *, cwd, stdout, stderr, text, check):
        del command, cwd, stderr, text, check
        output.write_text("header\nvalue\n", encoding="utf-8")
        stdout.write("completed\n")
        stdout.flush()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        suite, "_require_clean_revision", lambda expected=None: "1" * 40
    )
    monkeypatch.setattr(suite.subprocess, "run", fake_run)

    result = suite._run_job(
        job,
        log_dir=tmp_path / "logs",
        resume=False,
        revision="1" * 40,
    )

    assert result["status"] == "completed"
    assert result["exit_code"] == 0
    assert result["duration_seconds"] >= 0.0
    assert len(str(result["output_sha256"])) == 64
    assert len(str(result["log_sha256"])) == 64


def test_suite_resume_rejects_untrusted_existing_output(tmp_path, monkeypatch):
    output = tmp_path / "result.csv"
    output.write_text("partial\n", encoding="utf-8")
    job = SuiteJob(
        phase="online",
        scene="warehouse_dag",
        seed=7,
        method="paged-family+polish",
        output_csv=output,
        command=("fake",),
    )
    monkeypatch.setattr(
        suite, "_require_clean_revision", lambda expected=None: "1" * 40
    )

    with pytest.raises(RuntimeError, match="previously completed"):
        suite._run_job(
            job,
            log_dir=tmp_path / "logs",
            resume=True,
            revision="1" * 40,
            resume_record=None,
        )


def test_suite_manifest_checkpoint_is_atomic_json(tmp_path):
    path = tmp_path / "manifest.json"

    suite._write_manifest(path, {"step": 1})
    suite._write_manifest(path, {"step": 2, "complete": True})

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "step": 2,
        "complete": True,
    }
    assert not path.with_suffix(".json.tmp").exists()
