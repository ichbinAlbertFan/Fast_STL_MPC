from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


RECORD_SCHEMA_VERSION = "exact-stl-benchmark-record-v1"
WORKER_OUTPUT_SCHEMA_VERSION = "exact-stl-benchmark-worker-v1"
SUPPORTED_BACKENDS = ("cpu", "cuda")
ANYTIME_TRACE_SCHEMA_VERSION = "exact-stl-anytime-trace-v1"
PROOF_TRACE_SCHEMA_VERSION = "exact-stl-proof-trace-v1"


class BackendMismatch(RuntimeError):
    pass


@dataclass(frozen=True)
class RuntimeModules:
    jax: Any
    jnp: Any
    jaxlib: Any
    numpy: Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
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
            json.dump(
                _json_safe(payload),
                handle,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            handle.write("\n")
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
    revision_output = _git_bytes("rev-parse", "HEAD")
    tracked_status = _git_bytes(
        "status", "--porcelain", "--untracked-files=no"
    )
    untracked_status = _git_bytes(
        "ls-files", "--others", "--exclude-standard"
    )
    diff = _git_bytes("diff", "--binary", "HEAD", "--")
    return {
        "revision": (
            revision_output.decode("ascii").strip() if revision_output else None
        ),
        "tracked_dirty": bool(tracked_status.strip()) if tracked_status is not None else None,
        "tracked_diff_sha256": (
            hashlib.sha256(diff).hexdigest()
            if diff is not None
            else None
        ),
        "untracked_file_count": (
            len(untracked_status.splitlines())
            if untracked_status is not None
            else None
        ),
    }


def _assert_backend(
    requested_backend: str,
    *,
    configured_platforms: str | None,
    default_backend: str,
    device_platforms: Sequence[str],
    x64_enabled: bool,
    fp64_dtype: str,
) -> None:
    if requested_backend not in SUPPORTED_BACKENDS:
        raise BackendMismatch(f"unsupported requested backend: {requested_backend}")
    configured = tuple(
        item.strip().lower()
        for item in (configured_platforms or "").split(",")
        if item.strip()
    )
    if not configured or configured[0] != requested_backend:
        raise BackendMismatch(
            "JAX_PLATFORMS must be set before process start with the requested "
            f"backend first: requested={requested_backend!r}, configured={configured!r}"
        )
    expected_jax_platform = "gpu" if requested_backend == "cuda" else "cpu"
    if default_backend.lower() != expected_jax_platform:
        raise BackendMismatch(
            f"JAX default backend mismatch: requested={requested_backend}, "
            f"actual={default_backend}"
        )
    if not device_platforms or any(
        value.lower() != expected_jax_platform for value in device_platforms
    ):
        raise BackendMismatch(
            f"JAX device mismatch: requested={requested_backend}, "
            f"device_platforms={tuple(device_platforms)}"
        )
    if not x64_enabled or fp64_dtype != "float64":
        raise BackendMismatch(
            "exact STL benchmark requires JAX FP64; "
            f"jax_enable_x64={x64_enabled}, probe_dtype={fp64_dtype}"
        )


def _load_runtime(requested_backend: str) -> RuntimeModules:
    jax = importlib.import_module("jax")
    jnp = importlib.import_module("jax.numpy")
    jaxlib = importlib.import_module("jaxlib")
    numpy = importlib.import_module("numpy")
    jax.config.update("jax_enable_x64", True)
    devices = tuple(jax.devices())
    fp64_dtype = str(jnp.asarray([0.0], dtype=jnp.float64).dtype)
    _assert_backend(
        requested_backend,
        configured_platforms=os.environ.get("JAX_PLATFORMS"),
        default_backend=str(jax.default_backend()),
        device_platforms=tuple(str(device.platform) for device in devices),
        x64_enabled=bool(jax.config.jax_enable_x64),
        fp64_dtype=fp64_dtype,
    )
    return RuntimeModules(jax=jax, jnp=jnp, jaxlib=jaxlib, numpy=numpy)


def _device_record(device: Any) -> dict[str, Any]:
    return {
        "id": getattr(device, "id", None),
        "platform": getattr(device, "platform", None),
        "device_kind": getattr(device, "device_kind", None),
        "process_index": getattr(device, "process_index", None),
        "description": str(device),
    }


def _environment_record(runtime: RuntimeModules) -> dict[str, Any]:
    jax = runtime.jax
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "implementation": platform.python_implementation(),
        "jax": getattr(jax, "__version__", None),
        "jaxlib": getattr(runtime.jaxlib, "__version__", None),
        "numpy": getattr(runtime.numpy, "__version__", None),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "hostname": socket.gethostname(),
        "logical_cpu_count": os.cpu_count(),
        "jax_platforms": os.environ.get("JAX_PLATFORMS"),
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "jax_compilation_cache_dir": os.environ.get("JAX_COMPILATION_CACHE_DIR"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "xla_flags": os.environ.get("XLA_FLAGS"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def _configuration_fingerprint(configuration: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        _json_safe(configuration), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _task_complexity_record(task: Any, domain_model: Any) -> dict[str, int]:
    event_group_count = int(domain_model.event_group_count)
    event_options = tuple(domain_model.options[:event_group_count])
    obstacle_options = tuple(domain_model.options[event_group_count:])
    return {
        "event_count": len(task.events),
        "precedence_count": len(task.precedence),
        "always_predicate_count": len(task.always),
        "strong_until_count": len(task.strong_until),
        "event_group_count": event_group_count,
        "event_total_options": sum(len(options) for options in event_options),
        "obstacle_count": len(task.obstacles),
        "obstacle_group_count": len(obstacle_options),
        "obstacle_total_options": sum(
            len(options) for options in obstacle_options
        ),
        "logical_group_count": len(domain_model.options),
        "logical_total_options": sum(
            len(options) for options in domain_model.options
        ),
    }


def _build_problem(args: argparse.Namespace, runtime: RuntimeModules):
    complex_scenes = importlib.import_module("experiments.maps_rss_complex")
    mvp = importlib.import_module("experiments.maps_rss_mvp")
    maps_rss = importlib.import_module("primal_dual_ilqr.maps_rss")
    stl_theory = importlib.import_module("primal_dual_ilqr.stl_theory")
    theory_solver = importlib.import_module("primal_dual_ilqr.stl_theory_solver")

    if args.scene not in complex_scenes.SCENE_BUILDERS:
        raise ValueError(f"unknown scene: {args.scene}")
    task, initial, goal, _, _ = complex_scenes.SCENE_BUILDERS[args.scene](
        args.T, args.seed
    )
    base = mvp.make_double_integrator_base(
        args.T,
        task.dt,
        initial_state=initial,
        goal_state=goal,
    )
    goal_value = runtime.numpy.asarray(goal, dtype=runtime.numpy.float64)
    objective_offset = 0.5 * float(
        runtime.numpy.einsum(
            "i,tij,j->", goal_value, runtime.numpy.asarray(base.Q), goal_value
        )
    )
    maps_config = maps_rss.MapsConfig(
        rho_ladder=(1.0,),
        max_iterations=args.probe_iterations,
        polish_iterations=args.polish_iterations,
        eps_abs=1e-6,
        eps_rel=1e-6,
        original_tolerance=1e-5,
    )
    solver_config = theory_solver.TheorySolverConfig(
        maps=maps_config,
        page_size=args.page_size,
        frontier_wave_size=args.frontier_wave_size,
        device_batch_size=args.device_batch_size,
        child_admission_budget=args.child_admission_budget,
        adaptive_child_admission=args.adaptive_child_admission,
        fair_child_admission_slots=args.fair_child_admission_slots,
        prepared_node_rows=args.prepared_node_rows,
        deterministic_bound_ordering=args.deterministic_bound_ordering,
        bound_order_quantum=args.bound_order_quantum,
        record_anytime_trace=args.record_anytime_trace,
        anytime_trace_max_points=args.anytime_trace_max_points,
        record_proof_trace=args.record_proof_trace,
        proof_trace_max_points=args.proof_trace_max_points,
        mixed_precision_probes=args.mixed_precision_probes,
        mixed_precision_polish=args.mixed_precision_polish,
        mixed_precision_polish_iterations=(
            args.mixed_precision_polish_iterations
        ),
        root_option_bounds=args.root_option_bounds,
        root_option_bound_iterations=args.root_option_bound_iterations,
        root_additive_schemes=tuple(
            value.strip()
            for value in args.root_additive_schemes.split(",")
            if value.strip()
        ),
        root_additive_weight_floor=args.root_additive_weight_floor,
        root_transition_bounds=args.root_transition_bounds,
        root_transition_weight_floor=args.root_transition_weight_floor,
        root_segment_bounds=args.root_segment_bounds,
        root_segment_cheap_iterations=args.root_segment_cheap_iterations,
        root_segment_refine_iterations=args.root_segment_refine_iterations,
        root_segment_refine_rounds=args.root_segment_refine_rounds,
        root_segment_duration_bucket_size=(
            args.root_segment_duration_bucket_size
        ),
        root_segment_lazy_bounds=args.root_segment_lazy_bounds,
        root_segment_parametric_bounds=(
            args.root_segment_parametric_bounds
        ),
        root_segment_lazy_activation_rounds=(
            args.root_segment_lazy_activation_rounds
        ),
        root_segment_lazy_max_classes=(
            args.root_segment_lazy_max_classes
        ),
        segment_frontier_refresh=args.segment_frontier_refresh,
        segment_frontier_refresh_wave_size=(
            args.segment_frontier_refresh_wave_size
        ),
        segment_frontier_refresh_max_classes=(
            args.segment_frontier_refresh_max_classes
        ),
        event_reachability=args.event_reachability,
        bound_nogoods=args.bound_nogoods,
        conditional_bound_refresh=args.conditional_bound_refresh,
        conditional_refresh_iterations=args.conditional_refresh_iterations,
        conditional_refresh_wave_size=args.conditional_refresh_wave_size,
        conditional_refresh_max_nodes=args.conditional_refresh_max_nodes,
        conditional_refresh_options_per_group=(
            args.conditional_refresh_options_per_group
        ),
        boundary_condensed_bounds=args.boundary_condensed_bounds,
        boundary_condensed_iterations=args.boundary_condensed_iterations,
        max_nodes=args.max_nodes,
        probe_iterations=args.probe_iterations,
        objective_tolerance=args.objective_tolerance,
        objective_offset=objective_offset,
        literal_events_per_round=args.lookahead_groups,
        primal_heuristic_attempts=args.primal_heuristic_attempts,
        primal_heuristic_candidates=args.primal_heuristic_candidates,
        accept_validated_max_iter_primals=(
            args.accept_validated_max_iter_primals
        ),
        route_primal_rescue_lanes=args.route_primal_rescue_lanes,
        route_primal_rescue_iterations=args.route_primal_rescue_iterations,
        route_primal_rescue_rho=args.route_primal_rescue_rho,
        relaxation_completion_attempts=args.relaxation_completions,
        relaxation_completion_polish_attempts=args.completion_polishes,
        relaxation_completion_max_unresolved_events=(
            args.completion_max_unresolved_events
        ),
        use_violation_branching=args.violation_branching,
        branch_partition_strategy=args.branch_partition_strategy,
        leaf_polish_iterations=args.leaf_polish_iterations,
        require_continuous_obstacle_validation=not args.sampled_only,
    )
    domain_model = stl_theory.build_event_domain_model(
        task,
        base=base,
        event_reachability=args.event_reachability,
    )
    task_complexity = _task_complexity_record(task, domain_model)
    return (
        task,
        base,
        solver_config,
        theory_solver,
        objective_offset,
        task_complexity,
    )


def _block_result(runtime: RuntimeModules, result: Any) -> None:
    if result.trajectory is not None:
        runtime.jax.block_until_ready(result.trajectory.x)
    barrier = getattr(runtime.jax, "effects_barrier", None)
    if callable(barrier):
        barrier()


def _full_bound(value: float, offset: float) -> float:
    return value + offset if math.isfinite(value) else value


def _number_record(value: float) -> dict[str, float | str | None]:
    value = float(value)
    if math.isfinite(value):
        return {"value": value, "kind": "finite"}
    if math.isnan(value):
        kind = "nan"
    elif value > 0.0:
        kind = "positive_infinity"
    else:
        kind = "negative_infinity"
    return {"value": None, "kind": kind}


def _anytime_trace_record(trace: Any, objective_offset: float) -> dict[str, Any] | None:
    if trace is None:
        return None
    points = []
    for point in trace.points:
        raw_upper = float(point.objective)
        raw_lower = float(point.lower_bound)
        points.append(
            {
                "event": point.event,
                "sequence": int(point.sequence),
                "incumbent_source": point.incumbent_source,
                "elapsed_ms": float(point.elapsed_ms),
                "search_elapsed_ms": (
                    None
                    if point.search_elapsed_ms is None
                    else float(point.search_elapsed_ms)
                ),
                "frontier_wave": int(point.frontier_wave),
                "nodes_processed": int(point.nodes_processed),
                "frontier_size": int(point.frontier_size),
                "incumbent_updates": int(point.incumbent_updates),
                "raw_objective_upper_bound": _number_record(raw_upper),
                "raw_objective_lower_bound": _number_record(raw_lower),
                "objective_upper_bound": _number_record(
                    _full_bound(raw_upper, objective_offset)
                ),
                "objective_lower_bound": _number_record(
                    _full_bound(raw_lower, objective_offset)
                ),
                "relative_gap": _number_record(float(point.relative_gap)),
                "wave_page_nodes": int(point.wave_page_nodes),
                "active_nodes": int(point.active_nodes),
                "deferred_children": int(point.deferred_children),
                "admission_budget": int(point.admission_budget),
                "next_admission_budget": int(point.next_admission_budget),
                "numerical_parked_delta": int(point.numerical_parked_delta),
                "numerical_parked_total": int(point.numerical_parked_total),
                "fp64_recovery_delta": int(point.fp64_recovery_delta),
                "fp64_recovery_total": int(point.fp64_recovery_total),
                "unresolved_count": int(point.unresolved_count),
                "closed_count": int(point.closed_count),
            }
        )
    return {
        "schema_version": ANYTIME_TRACE_SCHEMA_VERSION,
        "clock": "time.perf_counter",
        "elapsed_origin": "solve_event_stl_miqp_entry",
        "search_elapsed_origin": "post_setup_search_start",
        "time_unit": "milliseconds",
        "objective_semantics": (
            "full_quadratic_tracking_objective_including_offset"
        ),
        "objective_offset": float(objective_offset),
        "truncated": bool(trace.truncated),
        "max_points": int(trace.max_points),
        "point_count": len(points),
        "points": points,
    }


def _proof_trace_record(trace: Any, objective_offset: float) -> dict[str, Any] | None:
    if trace is None:
        return None
    branches = []
    for point in trace.branches:
        record = asdict(point)
        record["qp_status"] = point.qp_status.name
        for name in (
            "inherited_lower_bound",
            "qp_lower_bound",
            "partition_lower_bound",
            "child_bound_min",
            "child_bound_median",
            "child_bound_max",
        ):
            value = record[name]
            record[f"full_{name}"] = (
                None if value is None else float(value) + objective_offset
            )
        branches.append(record)
    waves = []
    for point in trace.waves:
        record = asdict(point)
        record["full_lower_bound"] = (
            float(point.lower_bound) + objective_offset
        )
        waves.append(record)
    return {
        "schema_version": PROOF_TRACE_SCHEMA_VERSION,
        "objective_offset": float(objective_offset),
        "truncated": bool(trace.truncated),
        "max_points": int(trace.max_points),
        "branch_point_count": len(branches),
        "wave_point_count": len(waves),
        "branches": branches,
        "waves": waves,
    }


def _result_record(
    *,
    args: argparse.Namespace,
    runtime: RuntimeModules,
    result: Any,
    solver_config: Any,
    objective_offset: float,
    timing_mode: str,
    repetition: int,
    wall_solver_seconds: float,
    warmup_solver_seconds: float | None,
    environment: Mapping[str, Any],
    git: Mapping[str, Any],
    task_complexity: Mapping[str, int],
    prepared_problem_setup_seconds: float | None = None,
    prepared_segment_warm_numeric: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    raw_upper = float(result.objective)
    raw_lower = float(result.lower_bound)
    full_upper = _full_bound(raw_upper, objective_offset)
    full_lower = _full_bound(raw_lower, objective_offset)
    absolute_gap = (
        max(0.0, full_upper - full_lower)
        if math.isfinite(full_upper) and math.isfinite(full_lower)
        else math.inf
    )
    validation = asdict(result.validation) if result.validation is not None else None
    config_record = asdict(solver_config)
    devices = tuple(runtime.jax.devices())
    breakdown_seconds = {
        "setup": float(result.stats.setup_ms) / 1e3,
        "search_host": float(result.stats.search_host_ms) / 1e3,
        "probe_device": float(result.stats.probe_device_ms) / 1e3,
        "probe_metadata_transfer": (
            float(result.stats.probe_metadata_transfer_ms) / 1e3
        ),
        "polish_refinement": (
            float(result.stats.polish_refinement_ms) / 1e3
        ),
        "validation_host": float(result.stats.validation_host_ms) / 1e3,
    }
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "suite_id": args.suite_id,
        "job_id": args.job_id,
        "timing_mode": timing_mode,
        "repetition": repetition,
        "recorded_at_utc": _utc_now(),
        "scene": args.scene,
        "horizon": args.T,
        "seed": args.seed,
        "task_complexity": dict(task_complexity),
        "requested_backend": args.requested_backend,
        "default_backend": str(runtime.jax.default_backend()),
        "devices": [_device_record(device) for device in devices],
        "fp64_enabled": bool(runtime.jax.config.jax_enable_x64),
        "solver_config": config_record,
        "solver_config_sha256": _configuration_fingerprint(config_record),
        "incumbent_obstacle_gate": (
            "sampled" if args.sampled_only else "continuous"
        ),
        "status": result.status.name,
        "raw_objective_upper_bound": raw_upper,
        "raw_objective_lower_bound": raw_lower,
        "objective_offset": objective_offset,
        "objective_upper_bound": full_upper,
        "objective_lower_bound": full_lower,
        "absolute_gap": absolute_gap,
        "relative_gap": float(result.relative_gap),
        "objective_semantics": "full_quadratic_tracking_objective_including_offset",
        "stats": asdict(result.stats),
        "anytime_trace": _anytime_trace_record(
            getattr(result, "anytime_trace", None),
            objective_offset,
        ),
        "proof_trace": _proof_trace_record(
            getattr(result, "proof_trace", None),
            objective_offset,
        ),
        "validation": validation,
        "validation_accepted": bool(result.validation and result.validation.valid),
        "event_assignments": [asdict(item) for item in result.assignments],
        "obstacle_assignment_count": len(result.obstacle_assignments),
        "certificate_fingerprints": [
            conflict.problem_fingerprint for conflict in result.conflicts
        ],
        "timing": {
            "wall_solver_seconds": wall_solver_seconds,
            "solver_internal_seconds": float(result.stats.elapsed_ms) / 1e3,
            "warmup_solver_seconds": warmup_solver_seconds,
            "prepared_problem_setup_seconds": prepared_problem_setup_seconds,
            "prepared_segment_warm_numeric": (
                None
                if prepared_segment_warm_numeric is None
                else dict(prepared_segment_warm_numeric)
            ),
            "breakdown_seconds": breakdown_seconds,
            "breakdown_sum_seconds": sum(breakdown_seconds.values()),
            "device_timings_synchronized": True,
            "scope": (
                "fresh_process_first_solver_call_including_jax_compilation"
                if timing_mode == "cold"
                else "same_process_solver_call_after_one_untimed_warmup"
            ),
            "reused_prepared_problem": bool(
                getattr(args, "reuse_prepared_problem", False)
            ),
        },
        "environment": dict(environment),
        "git": dict(git),
    }


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    runtime = _load_runtime(args.requested_backend)
    setup_started = time.perf_counter()
    (
        task,
        base,
        solver_config,
        theory_solver,
        objective_offset,
        task_complexity,
    ) = _build_problem(args, runtime)
    runtime.jax.block_until_ready(base)
    setup_seconds = time.perf_counter() - setup_started
    prepared_problem = None
    prepared_problem_setup_seconds: float | None = None
    prepared_segment_warm_numeric: Mapping[str, Any] | None = None
    prepared_segment_warm_numeric_repetitions: list[
        Mapping[str, Any]
    ] = []
    segment_refinement_snapshot = None
    if getattr(args, "reuse_prepared_problem", False):
        prepared_started = time.perf_counter()
        prepared_problem = theory_solver.prepare_event_stl_miqp(
            base,
            task,
            solver_config,
        )
        prepared_problem_setup_seconds = time.perf_counter() - prepared_started
        if args.timing_mode == "warm" and getattr(
            args,
            "root_segment_bounds",
            False,
        ):
            prepared_segment_warm_numeric_repetitions = [
                prepared_problem.measure_segment_warm_numeric()
                for _ in range(
                    getattr(args, "segment_warm_numeric_repetitions", 1)
                )
            ]
            prepared_segment_warm_numeric = (
                prepared_segment_warm_numeric_repetitions[0]
            )
            if args.segment_frontier_refresh:
                segment_refinement_snapshot = (
                    prepared_problem.segment_refinement_snapshot()
                )
    environment = _environment_record(runtime)
    git = _git_provenance()
    warmup_seconds: float | None = None
    if args.timing_mode == "warm":
        warmup_started = time.perf_counter()
        warmup_result = (
            theory_solver.solve_event_stl_miqp(base, task, solver_config)
            if prepared_problem is None
            else prepared_problem.solve(base)
        )
        _block_result(runtime, warmup_result)
        warmup_seconds = time.perf_counter() - warmup_started
        if segment_refinement_snapshot is not None:
            prepared_problem.restore_segment_refinement(
                segment_refinement_snapshot
            )

    records: list[dict[str, Any]] = []
    for local_repetition in range(args.repetitions):
        if local_repetition > 0 and segment_refinement_snapshot is not None:
            prepared_problem.restore_segment_refinement(
                segment_refinement_snapshot
            )
        started = time.perf_counter()
        result = (
            theory_solver.solve_event_stl_miqp(base, task, solver_config)
            if prepared_problem is None
            else prepared_problem.solve(base)
        )
        _block_result(runtime, result)
        wall_seconds = time.perf_counter() - started
        records.append(
            _result_record(
                args=args,
                runtime=runtime,
                result=result,
                solver_config=solver_config,
                objective_offset=objective_offset,
                timing_mode=args.timing_mode,
                repetition=args.repetition_offset + local_repetition,
                wall_solver_seconds=wall_seconds,
                warmup_solver_seconds=warmup_seconds,
                environment=environment,
                git=git,
                task_complexity=task_complexity,
                prepared_problem_setup_seconds=prepared_problem_setup_seconds,
                prepared_segment_warm_numeric=(
                    prepared_segment_warm_numeric_repetitions[local_repetition]
                    if len(prepared_segment_warm_numeric_repetitions)
                    == args.repetitions
                    else prepared_segment_warm_numeric
                ),
            )
        )
    return {
        "schema_version": WORKER_OUTPUT_SCHEMA_VERSION,
        "suite_id": args.suite_id,
        "job_id": args.job_id,
        "timing_mode": args.timing_mode,
        "requested_backend": args.requested_backend,
        "setup_seconds": setup_seconds,
        "prepared_problem_setup_seconds": prepared_problem_setup_seconds,
        "prepared_segment_warm_numeric": (
            None
            if prepared_segment_warm_numeric is None
            else dict(prepared_segment_warm_numeric)
        ),
        "prepared_segment_warm_numeric_repetitions": (
            None
            if not prepared_segment_warm_numeric_repetitions
            else [
                dict(sample)
                for sample in prepared_segment_warm_numeric_repetitions
            ]
        ),
        "record_count": len(records),
        "records": records,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Isolated exact STL benchmark worker"
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--suite-id", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument(
        "--requested-backend", choices=SUPPORTED_BACKENDS, required=True
    )
    parser.add_argument("--timing-mode", choices=("cold", "warm"), required=True)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument(
        "--segment-warm-numeric-repetitions",
        type=int,
        default=1,
    )
    parser.add_argument("--repetition-offset", type=int, default=0)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--T", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--page-size", type=int, default=32)
    parser.add_argument("--frontier-wave-size", type=int)
    parser.add_argument("--device-batch-size", type=int)
    parser.add_argument("--child-admission-budget", type=int)
    parser.add_argument(
        "--adaptive-child-admission",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--fair-child-admission-slots", type=int, default=0)
    parser.add_argument(
        "--prepared-node-rows",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--reuse-prepared-problem",
        action=argparse.BooleanOptionalAction,
        default=False,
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
        "--record-proof-trace",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--proof-trace-max-points", type=int, default=8192)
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
    parser.add_argument(
        "--root-option-bounds",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--root-option-bound-iterations", type=int, default=2000)
    parser.add_argument(
        "--root-additive-schemes",
        default="window",
    )
    parser.add_argument(
        "--root-additive-weight-floor",
        type=float,
        default=0.02,
    )
    parser.add_argument(
        "--root-transition-bounds",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--root-transition-weight-floor",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--root-segment-bounds",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--root-segment-cheap-iterations",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--root-segment-refine-iterations",
        type=int,
        default=2000,
    )
    parser.add_argument(
        "--root-segment-refine-rounds",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--root-segment-duration-bucket-size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--root-segment-lazy-bounds",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--root-segment-parametric-bounds",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--root-segment-lazy-activation-rounds",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--root-segment-lazy-max-classes",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--segment-frontier-refresh",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--segment-frontier-refresh-wave-size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--segment-frontier-refresh-max-classes",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--event-reachability",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--bound-nogoods",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--conditional-bound-refresh",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--conditional-refresh-iterations",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--conditional-refresh-wave-size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--conditional-refresh-max-nodes",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--conditional-refresh-options-per-group",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--boundary-condensed-bounds",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--boundary-condensed-iterations",
        type=int,
        default=64,
    )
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
    parser.add_argument(
        "--branch-partition-strategy",
        choices=("categorical", "balanced", "guided", "hybrid", "adaptive"),
        default="adaptive",
    )
    parser.add_argument("--polish-iterations", type=int, default=900)
    parser.add_argument("--leaf-polish-iterations", type=int, default=900)
    parser.add_argument("--sampled-only", action="store_true")
    args = parser.parse_args(argv)
    positive = (
        args.repetitions,
        args.segment_warm_numeric_repetitions,
        args.T,
        args.page_size,
        args.max_nodes,
        args.probe_iterations,
        args.polish_iterations,
        args.leaf_polish_iterations,
        args.anytime_trace_max_points,
        args.proof_trace_max_points,
        args.route_primal_rescue_iterations,
        args.root_option_bound_iterations,
        args.root_segment_cheap_iterations,
        args.root_segment_refine_iterations,
        args.root_segment_duration_bucket_size,
        args.segment_frontier_refresh_wave_size,
        args.conditional_refresh_iterations,
        args.conditional_refresh_wave_size,
        args.conditional_refresh_max_nodes,
        args.conditional_refresh_options_per_group,
        args.boundary_condensed_iterations,
    )
    nonnegative = (
        args.repetition_offset,
        args.lookahead_groups,
        args.primal_heuristic_attempts,
        args.primal_heuristic_candidates,
        args.route_primal_rescue_lanes,
        args.relaxation_completions,
        args.completion_polishes,
        args.completion_max_unresolved_events,
        args.root_segment_refine_rounds,
        args.root_segment_lazy_activation_rounds,
        args.root_segment_lazy_max_classes,
        args.segment_frontier_refresh_max_classes,
        args.fair_child_admission_slots,
    )
    if any(value <= 0 for value in positive):
        parser.error("repetitions, horizon, capacities, and iterations must be positive")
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
        parser.error("repetition offsets and branching controls must be nonnegative")
    root_additive_schemes = tuple(
        value.strip()
        for value in args.root_additive_schemes.split(",")
        if value.strip()
    )
    if any(
        value not in ("uniform", "window")
        for value in root_additive_schemes
    ):
        parser.error(
            "--root-additive-schemes may contain only uniform and window"
        )
    if len(set(root_additive_schemes)) != len(root_additive_schemes):
        parser.error("--root-additive-schemes cannot contain duplicates")
    if (
        not math.isfinite(args.root_additive_weight_floor)
        or args.root_additive_weight_floor <= 0.0
    ):
        parser.error("--root-additive-weight-floor must be positive")
    if (
        not math.isfinite(args.root_transition_weight_floor)
        or args.root_transition_weight_floor <= 0.0
    ):
        parser.error("--root-transition-weight-floor must be positive")
    if args.root_transition_bounds and not args.root_option_bounds:
        parser.error("--root-transition-bounds requires --root-option-bounds")
    if args.root_segment_bounds and not args.root_option_bounds:
        parser.error("--root-segment-bounds requires --root-option-bounds")
    if args.root_segment_lazy_bounds and not args.root_segment_bounds:
        parser.error(
            "--root-segment-lazy-bounds requires --root-segment-bounds"
        )
    if args.root_segment_parametric_bounds and not args.root_segment_bounds:
        parser.error(
            "--root-segment-parametric-bounds requires "
            "--root-segment-bounds"
        )
    if args.root_segment_parametric_bounds and args.root_segment_lazy_bounds:
        parser.error(
            "--root-segment-parametric-bounds and "
            "--root-segment-lazy-bounds are exclusive"
        )
    if args.segment_frontier_refresh and not args.root_segment_bounds:
        parser.error(
            "--segment-frontier-refresh requires --root-segment-bounds"
        )
    if args.conditional_bound_refresh and not args.root_option_bounds:
        parser.error(
            "--conditional-bound-refresh requires --root-option-bounds"
        )
    if args.conditional_bound_refresh and not args.prepared_node_rows:
        parser.error(
            "--conditional-bound-refresh requires --prepared-node-rows"
        )
    if args.boundary_condensed_bounds and not args.prepared_node_rows:
        parser.error(
            "--boundary-condensed-bounds requires --prepared-node-rows"
        )
    if args.route_primal_rescue_lanes > args.primal_heuristic_candidates:
        parser.error(
            "--route-primal-rescue-lanes must not exceed "
            "--primal-heuristic-candidates"
        )
    if not math.isfinite(args.objective_tolerance) or args.objective_tolerance <= 0:
        parser.error("--objective-tolerance must be finite and positive")
    if args.timing_mode == "cold" and args.repetitions != 1:
        parser.error("cold workers must contain exactly one repetition")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        payload = run_worker(args)
    except BackendMismatch as error:
        print(f"backend verification failed: {error}", file=sys.stderr)
        return 2
    _atomic_write_json(args.output_json, payload)
    print(
        f"completed job={args.job_id} mode={args.timing_mode} "
        f"records={payload['record_count']} output={args.output_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
