from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import subprocess
import sys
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
METHOD_TAGS = {
    "osqp-pool-reference": "osqp",
    "serial-active-gram": "serial",
    "family+polish": "family",
}


@dataclass(frozen=True)
class SuiteJob:
    phase: str
    scene: str
    seed: int
    method: str
    output_csv: Path
    command: tuple[str, ...]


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
    random.Random(args.order_seed).shuffle(jobs)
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
) -> None:
    _require_clean_revision(revision)
    if job.output_csv.exists():
        if resume:
            print(f"skip existing {job.output_csv}", flush=True)
            return
        raise FileExistsError(
            f"refusing to overwrite {job.output_csv}; use --resume or a new output dir"
        )
    job.output_csv.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / (
        f"{job.phase}_{METHOD_TAGS[job.method]}_{job.scene}_seed{job.seed}.log"
    )
    print(
        f"run {job.phase} scene={job.scene} seed={job.seed} method={job.method}",
        flush=True,
    )
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            job.command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"benchmark job failed with exit code {completed.returncode}: {log_path}"
        )
    if not job.output_csv.is_file():
        raise RuntimeError(f"benchmark job did not create {job.output_csv}")
    _require_clean_revision(revision)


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
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run provenance-checked complex STL quality and warm cohorts in "
            "isolated, randomized processes"
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("quality", "warm", "all"), default="all")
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
        args.polish_iterations,
        args.warmups,
        args.repeats,
    )
    if any(value <= 0 for value in counts):
        parser.error("horizon, counts, and iteration budgets must be positive")
    if args.min_valid > args.top_k:
        parser.error("--min-valid cannot exceed --top-k")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    revision = _require_clean_revision()
    jobs = build_jobs(args)
    manifest = {
        "source_revision": revision,
        "job_count": len(jobs),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "jobs": [
            {**asdict(job), "output_csv": str(job.output_csv), "command": job.command}
            for job in jobs
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    for job in jobs:
        _run_job(
            job,
            log_dir=args.output_dir / "logs",
            resume=args.resume,
            revision=revision,
        )
    _run_analyzers(args)
    _require_clean_revision(revision)
    print(f"completed {len(jobs)} isolated jobs at {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
