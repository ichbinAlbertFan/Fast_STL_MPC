from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import maps_rss_complex as complex_benchmark


QUALITY_METHODS = (
    "osqp-pool-reference",
    "serial-active-gram",
    "family+polish",
)
WARM_METHODS = ("serial-active-gram", "family+polish")
ONLINE_METHODS = ("serial-active-gram", "paged-family+polish")
METHOD_TAGS = {
    "osqp-pool-reference": "osqp",
    "serial-active-gram": "serial",
    "family+polish": "family",
    "paged-family+polish": "paged_family",
}


@dataclass(frozen=True)
class SuiteJob:
    phase: str
    scene: str
    seed: int
    method: str
    output_csv: Path
    command: tuple[str, ...]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_manifest(path: Path, manifest: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _job_key(value: SuiteJob | dict[str, object]) -> tuple[str, str, int, str]:
    if isinstance(value, SuiteJob):
        return value.phase, value.scene, value.seed, value.method
    return (
        str(value["phase"]),
        str(value["scene"]),
        int(value["seed"]),
        str(value["method"]),
    )


def _job_specification(job: SuiteJob) -> dict[str, object]:
    return {
        **asdict(job),
        "output_csv": str(job.output_csv),
        "command": list(job.command),
    }


def _validate_resume_csv(job: SuiteJob, revision: str) -> None:
    with job.output_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"resume CSV contains no rows: {job.output_csv}")
    for row in rows:
        if (
            row.get("source_revision") != revision
            or row.get("scene") != job.scene
            or int(row.get("seed", -1)) != job.seed
            or row.get("method") != job.method
            or str(row.get("source_tree_dirty", "")).lower() not in {"false", "0"}
        ):
            raise RuntimeError(
                f"resume CSV provenance does not match its job: {job.output_csv}"
            )


def _require_safe_output_dir(path: Path) -> None:
    try:
        path.relative_to(ROOT)
    except ValueError:
        return
    ignored = subprocess.run(
        ("git", "check-ignore", "-q", "--", str(path)),
        cwd=ROOT,
        check=False,
    )
    if ignored.returncode != 0:
        raise RuntimeError(
            "repository-local --output-dir must be covered by .gitignore"
        )


def _common_solver_args(args: argparse.Namespace) -> tuple[str, ...]:
    return (
        "--T",
        str(args.T),
        "--batch-size",
        str(args.batch_size),
        "--screen-iterations",
        str(args.screen_iterations),
        "--top-k",
        str(args.top_k),
        "--max-families",
        str(args.max_families),
        "--polish-iterations",
        str(args.polish_iterations),
    )


def build_jobs(args: argparse.Namespace) -> list[SuiteJob]:
    jobs: list[SuiteJob] = []
    common = _common_solver_args(args)
    if args.mode in ("quality", "all"):
        isolated = args.output_dir / "quality" / "isolated"
        trajectories = args.output_dir / "quality" / "trajectories"
        for scene in args.scenes:
            for seed in args.seeds:
                for method in QUALITY_METHODS:
                    output = isolated / (
                        f"{METHOD_TAGS[method]}_{scene}_seed{seed}.csv"
                    )
                    command = (
                        sys.executable,
                        str(ROOT / "experiments" / "maps_rss_complex.py"),
                        "--scene",
                        scene,
                        "--seeds",
                        str(seed),
                        "--method",
                        method,
                        *common,
                        "--min-valid-polish",
                        str(args.min_valid),
                        "--scout-count",
                        "0",
                        "--output-csv",
                        str(output),
                    )
                    if (
                        args.plot_representatives
                        and method == "family+polish"
                        and seed == args.seeds[0]
                    ):
                        command = (*command, "--plot-dir", str(trajectories))
                    jobs.append(
                        SuiteJob("quality", scene, seed, method, output, command)
                    )
    if args.mode in ("warm", "all"):
        isolated = args.output_dir / "warm" / "isolated"
        for scene in args.scenes:
            for seed in args.seeds:
                for method in WARM_METHODS:
                    output = isolated / (
                        f"{METHOD_TAGS[method]}_{scene}_seed{seed}.csv"
                    )
                    command = (
                        sys.executable,
                        str(ROOT / "experiments" / "run_maps_rss_warm.py"),
                        "--scene",
                        scene,
                        "--seed",
                        str(seed),
                        "--method",
                        method,
                        *common,
                        "--min-valid",
                        str(args.min_valid),
                        "--warmups",
                        str(args.warmups),
                        "--repeats",
                        str(args.repeats),
                        "--output-csv",
                        str(output),
                    )
                    jobs.append(
                        SuiteJob("warm", scene, seed, method, output, command)
                    )
    if args.mode in ("online", "all"):
        isolated = args.output_dir / "online" / "isolated"
        for scene in args.scenes:
            for seed in args.seeds:
                for method in ONLINE_METHODS:
                    output = isolated / (
                        f"{METHOD_TAGS[method]}_{scene}_seed{seed}.csv"
                    )
                    command = (
                        sys.executable,
                        str(ROOT / "experiments" / "run_maps_rss_warm.py"),
                        "--scene",
                        scene,
                        "--seed",
                        str(seed),
                        "--method",
                        method,
                        *common,
                        "--protocol",
                        "first-certified-v1",
                        "--page-size",
                        str(args.page_size),
                        "--warmups",
                        str(args.warmups),
                        "--repeats",
                        str(args.repeats),
                        "--output-csv",
                        str(output),
                    )
                    jobs.append(
                        SuiteJob("online", scene, seed, method, output, command)
                    )
    randomizer = random.Random(args.order_seed)
    if args.mode == "online":
        blocks = [
            [job for job in jobs if (job.scene, job.seed) == scene_seed]
            for scene_seed in sorted({(job.scene, job.seed) for job in jobs})
        ]
        randomizer.shuffle(blocks)
        for block in blocks:
            randomizer.shuffle(block)
        jobs = [job for block in blocks for job in block]
    else:
        randomizer.shuffle(jobs)
    return jobs


def _require_clean_revision(expected: str | None = None) -> str:
    revision = complex_benchmark._source_revision()
    if revision == "unknown":
        raise RuntimeError("benchmark suite requires a Git source revision")
    if complex_benchmark._source_tree_dirty():
        raise RuntimeError("benchmark suite requires a clean source tree")
    if expected is not None and revision != expected:
        raise RuntimeError(
            f"source revision changed during the suite: {expected} -> {revision}"
        )
    return revision


def _run_job(
    job: SuiteJob,
    *,
    log_dir: Path,
    resume: bool,
    revision: str,
    resume_record: dict[str, object] | None = None,
) -> dict[str, object]:
    _require_clean_revision(revision)
    log_path = log_dir / (
        f"{job.phase}_{METHOD_TAGS[job.method]}_{job.scene}_seed{job.seed}.log"
    )
    if job.output_csv.exists():
        if resume:
            if resume_record is None or resume_record.get("status") not in {
                "completed",
                "skipped-existing",
            }:
                raise RuntimeError(
                    f"resume requires a previously completed job: {job.output_csv}"
                )
            expected_hash = str(resume_record.get("output_sha256", ""))
            actual_hash = _sha256(job.output_csv)
            if not expected_hash or actual_hash != expected_hash:
                raise RuntimeError(
                    "resume CSV hash does not match the prior manifest: "
                    f"{job.output_csv}"
                )
            _validate_resume_csv(job, revision)
            print(f"skip existing {job.output_csv}", flush=True)
            return {
                "phase": job.phase,
                "scene": job.scene,
                "seed": job.seed,
                "method": job.method,
                "status": "skipped-existing",
                "started_at_utc": None,
                "finished_at_utc": None,
                "duration_seconds": 0.0,
                "exit_code": None,
                "output_csv": str(job.output_csv),
                "output_sha256": actual_hash,
                "log_path": str(log_path),
                "log_sha256": _sha256(log_path) if log_path.is_file() else None,
            }
        raise FileExistsError(
            f"refusing to overwrite {job.output_csv}; use --resume or a new output dir"
        )
    job.output_csv.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"run {job.phase} scene={job.scene} seed={job.seed} method={job.method}",
        flush=True,
    )
    started_at = _utc_now()
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            job.command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    duration = time.perf_counter() - started
    finished_at = _utc_now()
    output_exists = job.output_csv.is_file()
    status = (
        "completed"
        if completed.returncode == 0 and output_exists
        else "failed"
    )
    result = {
        "phase": job.phase,
        "scene": job.scene,
        "seed": job.seed,
        "method": job.method,
        "status": status,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "duration_seconds": duration,
        "exit_code": completed.returncode,
        "output_csv": str(job.output_csv),
        "output_sha256": _sha256(job.output_csv) if output_exists else None,
        "log_path": str(log_path),
        "log_sha256": _sha256(log_path),
    }
    if status == "completed":
        _require_clean_revision(revision)
    return result


def _run_analyzers(args: argparse.Namespace) -> None:
    commands: list[tuple[str, ...]] = []
    if args.mode in ("quality", "all"):
        root = args.output_dir / "quality"
        commands.append(
            (
                sys.executable,
                str(ROOT / "experiments" / "analyze_maps_rss_complex.py"),
                str(root / "isolated"),
                "--combined-csv",
                str(root / "combined.csv"),
                "--aggregate-csv",
                str(root / "aggregate.csv"),
                "--plot",
                str(root / "comparison.png"),
            )
        )
    if args.mode in ("warm", "all"):
        root = args.output_dir / "warm"
        commands.append(
            (
                sys.executable,
                str(ROOT / "experiments" / "analyze_maps_rss_warm.py"),
                str(root / "isolated"),
                "--combined-csv",
                str(root / "combined.csv"),
                "--aggregate-csv",
                str(root / "aggregate.csv"),
                "--plot",
                str(root / "comparison.png"),
            )
        )
    if args.mode in ("online", "all"):
        root = args.output_dir / "online"
        commands.append(
            (
                sys.executable,
                str(ROOT / "experiments" / "analyze_maps_rss_online.py"),
                str(root / "isolated"),
                "--combined-csv",
                str(root / "combined.csv"),
                "--paired-csv",
                str(root / "pairs.csv"),
                "--aggregate-csv",
                str(root / "aggregate.csv"),
                "--plot",
                str(root / "comparison.png"),
                "--expected-scenes",
                *args.scenes,
                "--expected-seeds",
                *(str(seed) for seed in args.seeds),
                "--minimum-seed-cohorts",
                str(len(args.seeds)),
                "--expected-revision",
                complex_benchmark._source_revision(),
            )
        )
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)


def _analysis_artifact_paths(args: argparse.Namespace) -> tuple[Path, ...]:
    paths: list[Path] = []
    if args.mode in ("quality", "all"):
        root = args.output_dir / "quality"
        paths.extend(
            (root / "combined.csv", root / "aggregate.csv", root / "comparison.png")
        )
    if args.mode in ("warm", "all"):
        root = args.output_dir / "warm"
        paths.extend(
            (root / "combined.csv", root / "aggregate.csv", root / "comparison.png")
        )
    if args.mode in ("online", "all"):
        root = args.output_dir / "online"
        paths.extend(
            (
                root / "combined.csv",
                root / "pairs.csv",
                root / "aggregate.csv",
                root / "comparison.png",
            )
        )
    return tuple(paths)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run provenance-checked complex STL quality and warm cohorts in "
            "isolated, randomized processes"
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("quality", "warm", "online", "all"), default="all"
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        choices=tuple(complex_benchmark.SCENE_BUILDERS),
        default=tuple(complex_benchmark.SCENE_BUILDERS),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=(7, 8, 9))
    parser.add_argument("--T", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--screen-iterations", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-families", type=int, default=1)
    parser.add_argument("--min-valid", type=int, default=4)
    parser.add_argument("--page-size", type=int, default=4)
    parser.add_argument("--polish-iterations", type=int, default=800)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--order-seed", type=int, default=20260721)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--plot-representatives",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)
    counts = (
        args.T,
        args.batch_size,
        args.screen_iterations,
        args.top_k,
        args.max_families,
        args.min_valid,
        args.page_size,
        args.polish_iterations,
        args.warmups,
        args.repeats,
    )
    if any(value <= 0 for value in counts):
        parser.error("horizon, counts, and iteration budgets must be positive")
    if args.mode in ("quality", "warm", "all") and args.min_valid > args.top_k:
        parser.error("--min-valid cannot exceed --top-k")
    if args.mode in ("online", "all"):
        if args.top_k != args.page_size:
            parser.error("online mode requires --top-k equal to --page-size")
        if args.page_size > args.batch_size:
            parser.error("--page-size cannot exceed --batch-size")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir = args.output_dir.resolve()
    _require_safe_output_dir(args.output_dir)
    revision = _require_clean_revision()
    jobs = build_jobs(args)
    job_specifications = [_job_specification(job) for job in jobs]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    resume_records: dict[tuple[str, str, int, str], dict[str, object]] = {}
    if args.resume:
        if not manifest_path.is_file():
            raise RuntimeError("--resume requires an existing suite manifest")
        with manifest_path.open(encoding="utf-8") as handle:
            previous_manifest = json.load(handle)
        if (
            previous_manifest.get("manifest_schema_version")
            != "maps-rss-suite-v2"
            or previous_manifest.get("source_revision") != revision
            or previous_manifest.get("job_specifications") != job_specifications
        ):
            raise RuntimeError(
                "resume manifest does not match the current revision/job matrix"
            )
        for record in previous_manifest.get("job_results", []):
            key = _job_key(record)
            if key in resume_records:
                raise RuntimeError(f"duplicate result in resume manifest: {key}")
            resume_records[key] = record
    manifest = {
        "manifest_schema_version": "maps-rss-suite-v2",
        "source_revision": revision,
        "analyzer_revision": revision,
        "created_at_utc": _utc_now(),
        "job_count": len(jobs),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "job_specifications": job_specifications,
        "job_results": [],
    }
    _write_manifest(manifest_path, manifest)
    for job in jobs:
        result = _run_job(
            job,
            log_dir=args.output_dir / "logs",
            resume=args.resume,
            revision=revision,
            resume_record=resume_records.get(_job_key(job)),
        )
        manifest["job_results"].append(result)
        _write_manifest(manifest_path, manifest)
        if result["status"] == "failed":
            raise RuntimeError(
                "benchmark job failed: "
                f"exit_code={result['exit_code']} log={result['log_path']}"
            )
    _run_analyzers(args)
    _require_clean_revision(revision)
    artifact_paths = _analysis_artifact_paths(args)
    missing_artifacts = [path for path in artifact_paths if not path.is_file()]
    if missing_artifacts:
        raise RuntimeError(
            "analyzers did not create expected artifacts: "
            + ", ".join(str(path) for path in missing_artifacts)
        )
    manifest["analysis_artifacts"] = [
        {"path": str(path), "sha256": _sha256(path)} for path in artifact_paths
    ]
    manifest["completed_at_utc"] = _utc_now()
    _write_manifest(manifest_path, manifest)
    print(f"completed {len(jobs)} isolated jobs at {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
