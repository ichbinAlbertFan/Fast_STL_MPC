from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence
import uuid


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "experiments" / "exact_stl_benchmark_worker.py"
SCENES = (
    "warehouse_dag",
    "moving_until",
    "multi_task_merge",
    "weaving_patrol",
    "alternating_service_gate_high",
    "alternating_service_gate_mid",
    "alternating_service_gate_low",
)
BACKENDS = ("cpu", "cuda")
MANIFEST_SCHEMA_VERSION = "exact-stl-benchmark-suite-v1"
WORKER_OUTPUT_SCHEMA_VERSION = "exact-stl-benchmark-worker-v1"
RECORD_SCHEMA_VERSION = "exact-stl-benchmark-record-v1"
ANYTIME_TRACE_SCHEMA_VERSION = "exact-stl-anytime-trace-v1"
SOURCE_PATHS = (
    "experiments/exact_stl_benchmark_worker.py",
    "experiments/run_exact_stl_suite.py",
    "experiments/maps_rss_complex.py",
    "experiments/maps_rss_mvp.py",
    "primal_dual_ilqr/maps_rss.py",
    "primal_dual_ilqr/stl_event_graph.py",
    "primal_dual_ilqr/stl_theory.py",
    "primal_dual_ilqr/stl_theory_solver.py",
)


@dataclass(frozen=True)
class BenchmarkJob:
    job_id: str
    timing_mode: str
    backend: str
    scene: str
    seed: int
    repetition_offset: int
    repetitions: int
    mixed_precision_polish_iterations: int | None
    deterministic_bound_ordering: bool
    bound_order_quantum: float
    record_anytime_trace: bool
    anytime_trace_max_points: int
    accept_validated_max_iter_primals: bool
    route_primal_rescue_lanes: int
    route_primal_rescue_iterations: int
    route_primal_rescue_rho: float
    output_json: Path
    log_path: Path
    command: tuple[str, ...]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_fingerprint() -> str:
    digest = hashlib.sha256()
    for relative in SOURCE_PATHS:
        path = ROOT / relative
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        if not path.is_file():
            digest.update(b"<missing>")
        else:
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


def _git_bytes(*arguments: str) -> bytes | None:
    try:
        return subprocess.run(
            ("git", *arguments),
            cwd=ROOT,
            check=True,
            capture_output=True,
            timeout=5.0,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _git_provenance() -> dict[str, Any]:
    revision = _git_bytes("rev-parse", "HEAD")
    tracked_status = _git_bytes(
        "status", "--porcelain", "--untracked-files=no"
    )
    untracked = _git_bytes("ls-files", "--others", "--exclude-standard")
    diff = _git_bytes("diff", "--binary", "HEAD", "--")
    return {
        "revision": revision.decode("ascii").strip() if revision else None,
        "tracked_dirty": (
            bool(tracked_status.strip()) if tracked_status is not None else None
        ),
        "tracked_diff_sha256": (
            hashlib.sha256(diff).hexdigest() if diff is not None else None
        ),
        "untracked_file_count": (
            len(untracked.splitlines()) if untracked is not None else None
        ),
        "benchmark_source_sha256": _source_fingerprint(),
    }


def _require_source_state(
    provenance: Mapping[str, Any], *, allow_dirty: bool
) -> None:
    if provenance.get("revision") is None:
        raise RuntimeError("benchmark suite requires a Git revision")
    if provenance.get("tracked_dirty") and not allow_dirty:
        raise RuntimeError(
            "benchmark suite requires a clean tracked source tree; "
            "use --allow-dirty only for development measurements"
        )


def _same_source_state(
    expected: Mapping[str, Any], current: Mapping[str, Any]
) -> bool:
    keys = (
        "revision",
        "tracked_dirty",
        "tracked_diff_sha256",
        "benchmark_source_sha256",
    )
    return all(expected.get(key) == current.get(key) for key in keys)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    content = "".join(
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
        for record in records
    )
    _atomic_write_text(path, content)


def _configuration_arguments(args: argparse.Namespace) -> tuple[str, ...]:
    values: tuple[str, ...] = (
        "--T",
        str(args.T),
        "--page-size",
        str(args.page_size),
        "--max-nodes",
        str(args.max_nodes),
        "--probe-iterations",
        str(args.probe_iterations),
        "--lookahead-groups",
        str(args.lookahead_groups),
        "--objective-tolerance",
        repr(args.objective_tolerance),
        "--primal-heuristic-attempts",
        str(args.primal_heuristic_attempts),
        "--primal-heuristic-candidates",
        str(args.primal_heuristic_candidates),
        (
            "--accept-validated-max-iter-primals"
            if args.accept_validated_max_iter_primals
            else "--no-accept-validated-max-iter-primals"
        ),
        "--route-primal-rescue-lanes",
        str(args.route_primal_rescue_lanes),
        "--route-primal-rescue-iterations",
        str(args.route_primal_rescue_iterations),
        "--route-primal-rescue-rho",
        repr(args.route_primal_rescue_rho),
        "--relaxation-completions",
        str(args.relaxation_completions),
        "--completion-polishes",
        str(args.completion_polishes),
        "--completion-max-unresolved-events",
        str(args.completion_max_unresolved_events),
        "--polish-iterations",
        str(args.polish_iterations),
        "--leaf-polish-iterations",
        str(args.leaf_polish_iterations),
        (
            "--violation-branching"
            if args.violation_branching
            else "--no-violation-branching"
        ),
        (
            "--adaptive-child-admission"
            if args.adaptive_child_admission
            else "--no-adaptive-child-admission"
        ),
        (
            "--prepared-node-rows"
            if args.prepared_node_rows
            else "--no-prepared-node-rows"
        ),
        (
            "--deterministic-bound-ordering"
            if args.deterministic_bound_ordering
            else "--no-deterministic-bound-ordering"
        ),
        "--bound-order-quantum",
        repr(args.bound_order_quantum),
        (
            "--record-anytime-trace"
            if args.record_anytime_trace
            else "--no-record-anytime-trace"
        ),
        "--anytime-trace-max-points",
        str(args.anytime_trace_max_points),
        (
            "--mixed-precision-probes"
            if args.mixed_precision_probes
            else "--no-mixed-precision-probes"
        ),
        (
            "--mixed-precision-polish"
            if args.mixed_precision_polish
            else "--no-mixed-precision-polish"
        ),
    )
    optional_capacities = (
        ("--frontier-wave-size", args.frontier_wave_size),
        ("--device-batch-size", args.device_batch_size),
        ("--child-admission-budget", args.child_admission_budget),
        (
            "--mixed-precision-polish-iterations",
            args.mixed_precision_polish_iterations,
        ),
    )
    for option, value in optional_capacities:
        if value is not None:
            values = (*values, option, str(value))
    if args.sampled_only:
        return (*values, "--sampled-only")
    return values


def _job_command(
    args: argparse.Namespace,
    *,
    suite_id: str,
    job_id: str,
    timing_mode: str,
    backend: str,
    scene: str,
    seed: int,
    repetition_offset: int,
    repetitions: int,
    output_json: Path,
) -> tuple[str, ...]:
    return (
        str(args.python_executable),
        str(WORKER),
        "--output-json",
        str(output_json),
        "--suite-id",
        suite_id,
        "--job-id",
        job_id,
        "--requested-backend",
        backend,
        "--timing-mode",
        timing_mode,
        "--repetitions",
        str(repetitions),
        "--repetition-offset",
        str(repetition_offset),
        "--scene",
        scene,
        "--seed",
        str(seed),
        *_configuration_arguments(args),
    )


def build_jobs(
    args: argparse.Namespace, *, suite_id: str = "unassigned-suite"
) -> list[BenchmarkJob]:
    jobs: list[BenchmarkJob] = []
    output_root = args.output_dir
    for backend in args.backends:
        for scene in args.scenes:
            for seed in args.seeds:
                for repetition in range(args.cold_repetitions):
                    job_id = (
                        f"cold-{backend}-{scene}-seed{seed}-rep{repetition:03d}"
                    )
                    output = output_root / "jobs" / f"{job_id}.json"
                    log = output_root / "logs" / f"{job_id}.log"
                    jobs.append(
                        BenchmarkJob(
                            job_id=job_id,
                            timing_mode="cold",
                            backend=backend,
                            scene=scene,
                            seed=seed,
                            repetition_offset=repetition,
                            repetitions=1,
                            mixed_precision_polish_iterations=(
                                args.mixed_precision_polish_iterations
                            ),
                            deterministic_bound_ordering=(
                                args.deterministic_bound_ordering
                            ),
                            bound_order_quantum=args.bound_order_quantum,
                            record_anytime_trace=args.record_anytime_trace,
                            anytime_trace_max_points=(
                                args.anytime_trace_max_points
                            ),
                            accept_validated_max_iter_primals=(
                                args.accept_validated_max_iter_primals
                            ),
                            route_primal_rescue_lanes=(
                                args.route_primal_rescue_lanes
                            ),
                            route_primal_rescue_iterations=(
                                args.route_primal_rescue_iterations
                            ),
                            route_primal_rescue_rho=args.route_primal_rescue_rho,
                            output_json=output,
                            log_path=log,
                            command=_job_command(
                                args,
                                suite_id=suite_id,
                                job_id=job_id,
                                timing_mode="cold",
                                backend=backend,
                                scene=scene,
                                seed=seed,
                                repetition_offset=repetition,
                                repetitions=1,
                                output_json=output,
                            ),
                        )
                    )
                if args.warm_repetitions:
                    job_id = f"warm-{backend}-{scene}-seed{seed}"
                    output = output_root / "jobs" / f"{job_id}.json"
                    log = output_root / "logs" / f"{job_id}.log"
                    jobs.append(
                        BenchmarkJob(
                            job_id=job_id,
                            timing_mode="warm",
                            backend=backend,
                            scene=scene,
                            seed=seed,
                            repetition_offset=0,
                            repetitions=args.warm_repetitions,
                            mixed_precision_polish_iterations=(
                                args.mixed_precision_polish_iterations
                            ),
                            deterministic_bound_ordering=(
                                args.deterministic_bound_ordering
                            ),
                            bound_order_quantum=args.bound_order_quantum,
                            record_anytime_trace=args.record_anytime_trace,
                            anytime_trace_max_points=(
                                args.anytime_trace_max_points
                            ),
                            accept_validated_max_iter_primals=(
                                args.accept_validated_max_iter_primals
                            ),
                            route_primal_rescue_lanes=(
                                args.route_primal_rescue_lanes
                            ),
                            route_primal_rescue_iterations=(
                                args.route_primal_rescue_iterations
                            ),
                            route_primal_rescue_rho=args.route_primal_rescue_rho,
                            output_json=output,
                            log_path=log,
                            command=_job_command(
                                args,
                                suite_id=suite_id,
                                job_id=job_id,
                                timing_mode="warm",
                                backend=backend,
                                scene=scene,
                                seed=seed,
                                repetition_offset=0,
                                repetitions=args.warm_repetitions,
                                output_json=output,
                            ),
                        )
                    )
    random.Random(args.order_seed).shuffle(jobs)
    return jobs


def _worker_environment(
    backend: str,
    base_environment: Mapping[str, str] | None = None,
    *,
    compilation_cache_dir: Path | None = None,
) -> dict[str, str]:
    environment = dict(os.environ if base_environment is None else base_environment)
    environment["JAX_PLATFORMS"] = backend
    environment["JAX_ENABLE_X64"] = "true"
    if compilation_cache_dir is not None:
        environment["JAX_COMPILATION_CACHE_DIR"] = str(compilation_cache_dir)
    return environment


def _job_specification(job: BenchmarkJob) -> dict[str, Any]:
    return {
        **asdict(job),
        "output_json": str(job.output_json),
        "log_path": str(job.log_path),
        "command": list(job.command),
    }


def _validate_worker_payload(
    payload: Mapping[str, Any], job: BenchmarkJob, suite_id: str
) -> list[dict[str, Any]]:
    if payload.get("schema_version") != WORKER_OUTPUT_SCHEMA_VERSION:
        raise ValueError("worker output schema mismatch")
    if payload.get("suite_id") != suite_id or payload.get("job_id") != job.job_id:
        raise ValueError("worker output identity mismatch")
    if payload.get("timing_mode") != job.timing_mode:
        raise ValueError("worker timing mode mismatch")
    if payload.get("requested_backend") != job.backend:
        raise ValueError("worker backend mismatch")
    records = payload.get("records")
    if not isinstance(records, list) or len(records) != job.repetitions:
        raise ValueError("worker record count mismatch")
    validated: list[dict[str, Any]] = []
    expected_repetitions = set(
        range(job.repetition_offset, job.repetition_offset + job.repetitions)
    )
    actual_repetitions: set[int] = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("worker record is not an object")
        if record.get("schema_version") != RECORD_SCHEMA_VERSION:
            raise ValueError("benchmark record schema mismatch")
        if record.get("suite_id") != suite_id or record.get("job_id") != job.job_id:
            raise ValueError("benchmark record identity mismatch")
        if (
            record.get("timing_mode") != job.timing_mode
            or record.get("requested_backend") != job.backend
            or record.get("scene") != job.scene
            or int(record.get("seed", -1)) != job.seed
        ):
            raise ValueError("benchmark record configuration mismatch")
        solver_config = record.get("solver_config")
        if not isinstance(solver_config, Mapping):
            raise ValueError("benchmark record has no solver configuration")
        if solver_config.get("mixed_precision_polish_iterations") != (
            job.mixed_precision_polish_iterations
        ):
            raise ValueError(
                "benchmark record mixed precision polish iteration mismatch"
            )
        if (
            solver_config.get("deterministic_bound_ordering")
            != job.deterministic_bound_ordering
            or solver_config.get("bound_order_quantum")
            != job.bound_order_quantum
        ):
            raise ValueError(
                "benchmark record deterministic bound ordering mismatch"
            )
        if (
            solver_config.get("record_anytime_trace")
            != job.record_anytime_trace
            or solver_config.get("anytime_trace_max_points")
            != job.anytime_trace_max_points
        ):
            raise ValueError("benchmark record anytime trace configuration mismatch")
        if (
            solver_config.get("accept_validated_max_iter_primals")
            != job.accept_validated_max_iter_primals
        ):
            raise ValueError(
                "benchmark record validated max-iteration primal policy mismatch"
            )
        if (
            solver_config.get("route_primal_rescue_lanes")
            != job.route_primal_rescue_lanes
            or solver_config.get("route_primal_rescue_iterations")
            != job.route_primal_rescue_iterations
            or solver_config.get("route_primal_rescue_rho")
            != job.route_primal_rescue_rho
        ):
            raise ValueError("benchmark record route primal rescue mismatch")
        trace = record.get("anytime_trace")
        if not job.record_anytime_trace:
            if trace is not None:
                raise ValueError("benchmark record contains an unrequested trace")
        else:
            if not isinstance(trace, Mapping):
                raise ValueError("benchmark record is missing its requested trace")
            points = trace.get("points")
            if (
                trace.get("schema_version") != ANYTIME_TRACE_SCHEMA_VERSION
                or trace.get("max_points") != job.anytime_trace_max_points
                or not isinstance(points, list)
                or trace.get("point_count") != len(points)
                or len(points) > job.anytime_trace_max_points
            ):
                raise ValueError("benchmark record anytime trace identity mismatch")
        actual_repetitions.add(int(record.get("repetition", -1)))
        validated.append(record)
    if actual_repetitions != expected_repetitions:
        raise ValueError("benchmark repetition indices mismatch")
    return validated


def _run_job(
    job: BenchmarkJob,
    *,
    suite_id: str,
    source_provenance: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if job.output_json.exists():
        raise FileExistsError(f"refusing to overwrite {job.output_json}")
    job.output_json.parent.mkdir(parents=True, exist_ok=True)
    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    started = time.perf_counter()
    with job.log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            job.command,
            cwd=ROOT,
            env=_worker_environment(
                job.backend,
                compilation_cache_dir=(
                    job.output_json.parent / ".jax_cache" / job.job_id
                ),
            ),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    process_seconds = time.perf_counter() - started
    finished_at = _utc_now()
    records: list[dict[str, Any]] = []
    error: str | None = None
    if completed.returncode == 0 and job.output_json.is_file():
        try:
            payload = json.loads(job.output_json.read_text(encoding="utf-8"))
            records = _validate_worker_payload(payload, job, suite_id)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exception:
            error = f"invalid worker output: {exception}"
    elif completed.returncode == 0:
        error = "worker exited successfully without producing output"
    else:
        error = f"worker exited with code {completed.returncode}"
    current_provenance = _git_provenance()
    if not _same_source_state(source_provenance, current_provenance):
        error = "source state changed while benchmark job was running"
        records = []
    status = "completed" if error is None else "failed"
    job_result = {
        "job_id": job.job_id,
        "timing_mode": job.timing_mode,
        "backend": job.backend,
        "scene": job.scene,
        "seed": job.seed,
        "status": status,
        "error": error,
        "exit_code": completed.returncode,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "process_wall_seconds": process_seconds,
        "record_count": len(records),
        "output_json": str(job.output_json),
        "output_sha256": (
            _sha256(job.output_json) if job.output_json.is_file() else None
        ),
        "log_path": str(job.log_path),
        "log_sha256": _sha256(job.log_path),
    }
    return job_result, records


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run isolated cold and warm exact STL benchmark cohorts without "
            "importing JAX in the coordinator"
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument(
        "--backends", nargs="+", choices=BACKENDS, default=("cuda",)
    )
    parser.add_argument("--cold-repetitions", type=int, default=1)
    parser.add_argument("--warm-repetitions", type=int, default=5)
    parser.add_argument("--order-seed", type=int, default=20260722)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
    parser.add_argument("--T", type=int, default=20)
    parser.add_argument("--page-size", type=int, default=32)
    parser.add_argument("--frontier-wave-size", type=int)
    parser.add_argument("--device-batch-size", type=int)
    parser.add_argument("--child-admission-budget", type=int)
    parser.add_argument(
        "--adaptive-child-admission",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--prepared-node-rows",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--deterministic-bound-ordering",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--bound-order-quantum", type=float, default=1e-4)
    parser.add_argument(
        "--record-anytime-trace",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--anytime-trace-max-points", type=int, default=8192)
    parser.add_argument(
        "--mixed-precision-probes",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--mixed-precision-polish",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--mixed-precision-polish-iterations", type=int)
    parser.add_argument("--max-nodes", type=int, default=4096)
    parser.add_argument("--probe-iterations", type=int, default=120)
    parser.add_argument("--lookahead-groups", type=int, default=1)
    parser.add_argument("--objective-tolerance", type=float, default=1e-3)
    parser.add_argument("--primal-heuristic-attempts", type=int, default=4)
    parser.add_argument("--primal-heuristic-candidates", type=int, default=64)
    parser.add_argument(
        "--accept-validated-max-iter-primals",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--route-primal-rescue-lanes", type=int, default=0)
    parser.add_argument(
        "--route-primal-rescue-iterations", type=int, default=5000
    )
    parser.add_argument("--route-primal-rescue-rho", type=float, default=100.0)
    parser.add_argument("--relaxation-completions", type=int, default=64)
    parser.add_argument("--completion-polishes", type=int, default=8)
    parser.add_argument(
        "--completion-max-unresolved-events", type=int, default=0
    )
    parser.add_argument(
        "--violation-branching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--polish-iterations", type=int, default=900)
    parser.add_argument("--leaf-polish-iterations", type=int, default=900)
    parser.add_argument("--sampled-only", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)
    positive = (
        args.T,
        args.page_size,
        args.max_nodes,
        args.probe_iterations,
        args.polish_iterations,
        args.leaf_polish_iterations,
        args.anytime_trace_max_points,
        args.route_primal_rescue_iterations,
    )
    nonnegative = (
        args.cold_repetitions,
        args.warm_repetitions,
        args.lookahead_groups,
        args.primal_heuristic_attempts,
        args.primal_heuristic_candidates,
        args.route_primal_rescue_lanes,
        args.relaxation_completions,
        args.completion_polishes,
        args.completion_max_unresolved_events,
    )
    if any(value <= 0 for value in positive):
        parser.error("horizon, capacities, and iterations must be positive")
    if args.anytime_trace_max_points < 4:
        parser.error("--anytime-trace-max-points must be at least four")
    if not math.isfinite(args.bound_order_quantum) or args.bound_order_quantum <= 0:
        parser.error("--bound-order-quantum must be finite and positive")
    if (
        not math.isfinite(args.route_primal_rescue_rho)
        or args.route_primal_rescue_rho <= 0
    ):
        parser.error("--route-primal-rescue-rho must be finite and positive")
    optional_capacities = (
        args.frontier_wave_size,
        args.device_batch_size,
        args.child_admission_budget,
        args.mixed_precision_polish_iterations,
    )
    if any(value is not None and value <= 0 for value in optional_capacities):
        parser.error("optional capacities and iteration limits must be positive")
    if (
        args.mixed_precision_polish_iterations is not None
        and args.mixed_precision_polish_iterations
        > max(args.polish_iterations, args.leaf_polish_iterations)
    ):
        parser.error(
            "--mixed-precision-polish-iterations must not exceed the full "
            "polish iteration budget"
        )
    if any(value < 0 for value in nonnegative):
        parser.error("repetition and branching controls must be nonnegative")
    if args.route_primal_rescue_lanes > args.primal_heuristic_candidates:
        parser.error(
            "--route-primal-rescue-lanes must not exceed "
            "--primal-heuristic-candidates"
        )
    if args.cold_repetitions == 0 and args.warm_repetitions == 0:
        parser.error("at least one cold or warm repetition is required")
    if not math.isfinite(args.objective_tolerance) or args.objective_tolerance <= 0:
        parser.error("--objective-tolerance must be finite and positive")
    return args


def _argument_record(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"refusing to use nonempty output directory: {args.output_dir}"
        )
    source_provenance = _git_provenance()
    _require_source_state(source_provenance, allow_dirty=args.allow_dirty)
    suite_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:12]
    )
    jobs = build_jobs(args, suite_id=suite_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    results_path = args.output_dir / "records.jsonl"
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "suite_id": suite_id,
        "status": "running",
        "created_at_utc": _utc_now(),
        "coordinator_environment": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "source_provenance": source_provenance,
        "arguments": _argument_record(args),
        "job_count": len(jobs),
        "job_specifications": [_job_specification(job) for job in jobs],
        "job_results": [],
        "record_count": 0,
        "records_jsonl": str(results_path),
    }
    _write_manifest(manifest_path, manifest)
    records: list[dict[str, Any]] = []
    for job in jobs:
        print(
            f"run mode={job.timing_mode} backend={job.backend} "
            f"scene={job.scene} seed={job.seed}",
            flush=True,
        )
        job_result, job_records = _run_job(
            job,
            suite_id=suite_id,
            source_provenance=source_provenance,
        )
        manifest["job_results"].append(job_result)
        records.extend(job_records)
        manifest["record_count"] = len(records)
        _write_jsonl(results_path, records)
        _write_manifest(manifest_path, manifest)
        if job_result["status"] != "completed":
            manifest["status"] = "failed"
            manifest["failed_at_utc"] = _utc_now()
            _write_manifest(manifest_path, manifest)
            raise RuntimeError(
                f"benchmark job failed: {job.job_id}; log={job.log_path}; "
                f"reason={job_result['error']}"
            )
    manifest["status"] = "completed"
    manifest["completed_at_utc"] = _utc_now()
    manifest["records_sha256"] = _sha256(results_path)
    _write_manifest(manifest_path, manifest)
    print(
        f"completed jobs={len(jobs)} records={len(records)} "
        f"output={args.output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
