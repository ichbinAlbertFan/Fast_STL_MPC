from __future__ import annotations

from pathlib import Path

from experiments.run_maps_rss_suite import build_jobs, parse_args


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

    assert len(jobs) == 20
    assert len({job.output_csv for job in jobs}) == len(jobs)
    assert sum(job.phase == "quality" for job in jobs) == 12
    assert sum(job.phase == "warm" for job in jobs) == 8
    assert {
        job.method for job in jobs if job.phase == "quality"
    } == {"osqp-pool-reference", "serial-active-gram", "family+polish"}
    assert all("--output-csv" in job.command for job in jobs)
    assert [job.command for job in jobs] == [
        job.command for job in build_jobs(args)
    ]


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
