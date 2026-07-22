from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from experiments.exact_stl_benchmark_worker import (  # noqa: E402
    SUPPORTED_BACKENDS,
    _atomic_write_json,
    _configuration_fingerprint,
    _environment_record,
    _git_provenance,
    _json_safe,
    _load_runtime,
)


WORKLOAD_SCHEMA_VERSION = "exact-stl-kernel-replay-workload-v1"
OUTPUT_SCHEMA_VERSION = "exact-stl-kernel-replay-worker-v1"


class ReplayWorkloadError(ValueError):
    pass


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        _json_safe(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _array_fingerprint(digest, name: str, value, runtime) -> None:
    array = runtime.numpy.ascontiguousarray(runtime.jax.device_get(value))
    digest.update(name.encode("ascii"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(runtime.numpy.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())


def _prepared_problem_fingerprint(
    base,
    prepared,
    *,
    task,
    scene: str,
    horizon: int,
    seed: int,
    runtime,
) -> str:
    digest = hashlib.sha256()
    digest.update(b"exact-stl-prepared-problem-v1")
    digest.update(f"{scene}\0{horizon}\0{seed}".encode("utf-8"))
    for name in ("Q", "q", "R", "r", "M", "A", "B", "c"):
        _array_fingerprint(digest, f"base.{name}", getattr(base, name), runtime)
    for name in ("C", "D", "lb", "ub", "active", "schedule_id"):
        _array_fingerprint(
            digest,
            f"mandatory.{name}",
            getattr(prepared.mandatory_rows, name),
            runtime,
        )
    for name in (
        "owner_group",
        "option_offset",
        "literal_values",
        "literal_active",
    ):
        _array_fingerprint(digest, f"prepared.{name}", getattr(prepared, name), runtime)
    structure = {
        "task": {
            "horizon": task.horizon,
            "state_dim": task.state_dim,
            "control_dim": task.control_dim,
            "dt": task.dt,
            "position_indices": task.position_indices,
            "velocity_indices": task.velocity_indices,
            "control_limit": task.control_limit,
        },
        "event_order": prepared.event_order,
        "event_group_count": prepared.event_group_count,
        "obstacle_group_keys": prepared.obstacle_group_keys,
        "group_names": prepared.group_names,
        "choice_keys": prepared.choice_keys,
        "group_sizes": prepared.group_sizes,
        "row_keys": prepared.row_keys,
    }
    digest.update(
        json.dumps(_json_safe(structure), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    return digest.hexdigest()


def _canonical_replay_states(model, root_state, lane_limit: int):
    from primal_dual_ilqr.stl_theory import DomainProbe, propagate_domains

    queue = deque((root_state,))
    seen = {root_state.allowed_masks}
    selected = []
    while queue and len(selected) < lane_limit:
        state = queue.popleft()
        selected.append(state)
        candidates = sorted(
            (
                0 if group_index < model.event_group_count else 1,
                -mask.bit_count(),
                group_index,
            )
            for group_index, mask in enumerate(state.allowed_masks)
            if mask.bit_count() > 1
        )
        if not candidates:
            continue
        group_index = candidates[0][2]
        mask = state.allowed_masks[group_index]
        while mask:
            bit = mask & -mask
            mask ^= bit
            propagation = propagate_domains(
                model,
                state,
                DomainProbe(group_index, bit),
            )
            child_masks = propagation.state.allowed_masks
            if propagation.conflict or child_masks in seen:
                continue
            seen.add(child_masks)
            queue.append(propagation.state)
    if not selected:
        raise ReplayWorkloadError("canonical replay workload has no valid states")
    return tuple(selected)


def _make_workload(
    *,
    scene: str,
    horizon: int,
    seed: int,
    page_size: int,
    lane_limit: int,
    need_full_frequency: int,
    model,
    root_state,
    task,
    prepared,
    prepared_problem_sha256: str,
    solver_config_sha256: str,
) -> dict[str, Any]:
    from primal_dual_ilqr.stl_event_graph import normalize_witness_state_selection

    states = _canonical_replay_states(model, root_state, lane_limit)
    pages = []
    for page_start in range(0, len(states), page_size):
        page_states = states[page_start:page_start + page_size]
        masks = []
        option_indices = []
        need_full = []
        for local_index, state in enumerate(page_states):
            lane = page_start + local_index
            selection = normalize_witness_state_selection(
                task,
                prepared,
                model,
                state,
                probe_id=lane,
            )
            masks.append([int(mask) for mask in state.allowed_masks])
            option_indices.append(
                [int(index) for index in selection.option_indices]
            )
            need_full.append(lane % need_full_frequency == 0)
        pages.append(
            {
                "actual": len(page_states),
                "allowed_masks": masks,
                "option_indices": option_indices,
                "need_full": need_full,
            }
        )
    core = {
        "schema_version": WORKLOAD_SCHEMA_VERSION,
        "scene": scene,
        "horizon": horizon,
        "seed": seed,
        "page_size": page_size,
        "lane_count": len(states),
        "need_full_frequency": need_full_frequency,
        "logical_group_count": len(model.options),
        "group_sizes": [len(options) for options in model.options],
        "prepared_problem_sha256": prepared_problem_sha256,
        "solver_config_sha256": solver_config_sha256,
        "pages": pages,
    }
    return {**core, "workload_sha256": _sha256_json(core)}


def _load_workload(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReplayWorkloadError(f"cannot read replay workload: {path}") from error
    if not isinstance(payload, dict):
        raise ReplayWorkloadError("replay workload must be a JSON object")
    claimed = payload.get("workload_sha256")
    core = {key: value for key, value in payload.items() if key != "workload_sha256"}
    if not isinstance(claimed, str) or claimed != _sha256_json(core):
        raise ReplayWorkloadError("replay workload SHA-256 mismatch")
    return payload


def _replay_inputs(
    workload: Mapping[str, Any],
    *,
    scene: str,
    horizon: int,
    seed: int,
    page_size: int,
    prepared_problem_sha256: str,
    solver_config_sha256: str,
    task,
    model,
    prepared,
):
    from primal_dual_ilqr.stl_event_graph import normalize_witness_state_selection
    from primal_dual_ilqr.stl_theory import PartialAssignment

    expected = {
        "schema_version": WORKLOAD_SCHEMA_VERSION,
        "scene": scene,
        "horizon": horizon,
        "seed": seed,
        "page_size": page_size,
        "logical_group_count": len(model.options),
        "group_sizes": [len(options) for options in model.options],
        "prepared_problem_sha256": prepared_problem_sha256,
        "solver_config_sha256": solver_config_sha256,
    }
    for field, value in expected.items():
        if workload.get(field) != value:
            raise ReplayWorkloadError(
                f"replay workload {field} mismatch: "
                f"expected={value!r}, actual={workload.get(field)!r}"
            )
    selections = []
    need_full = []
    recorded_lanes = 0
    pages = workload.get("pages")
    if not isinstance(pages, list) or not pages:
        raise ReplayWorkloadError("replay workload must contain pages")
    for page_index, page in enumerate(pages):
        if not isinstance(page, dict):
            raise ReplayWorkloadError(f"replay page {page_index} must be an object")
        actual = page.get("actual")
        masks = page.get("allowed_masks")
        indices = page.get("option_indices")
        full = page.get("need_full")
        if (
            not isinstance(actual, int)
            or isinstance(actual, bool)
            or not 0 < actual <= page_size
            or not isinstance(masks, list)
            or not isinstance(indices, list)
            or not isinstance(full, list)
            or len(masks) != actual
            or len(indices) != actual
            or len(full) != actual
        ):
            raise ReplayWorkloadError(f"replay page {page_index} has invalid lanes")
        if page_index < len(pages) - 1 and actual != page_size:
            raise ReplayWorkloadError(
                "only the final replay page may contain padding"
            )
        for lane_masks, expected_indices, lane_need_full in zip(masks, indices, full):
            if not isinstance(lane_need_full, bool):
                raise ReplayWorkloadError("need_full entries must be boolean")
            try:
                state = PartialAssignment(tuple(int(mask) for mask in lane_masks))
                selection = normalize_witness_state_selection(
                    task,
                    prepared,
                    model,
                    state,
                    probe_id=recorded_lanes,
                )
            except (TypeError, ValueError) as error:
                raise ReplayWorkloadError("invalid replay node mask") from error
            actual_indices = [int(index) for index in selection.option_indices]
            if actual_indices != expected_indices:
                raise ReplayWorkloadError(
                    "normalized replay selection does not match the manifest"
                )
            selections.append(selection)
            need_full.append(lane_need_full)
            recorded_lanes += 1
    if recorded_lanes != workload.get("lane_count"):
        raise ReplayWorkloadError("replay workload lane_count mismatch")
    return tuple(selections), tuple(need_full)


def _build_problem(args, runtime):
    from experiments.maps_rss_complex import SCENE_BUILDERS
    from experiments.maps_rss_mvp import make_double_integrator_base
    from primal_dual_ilqr.maps_rss import MapsConfig
    from primal_dual_ilqr.stl_event_graph import (
        compile_witness_probe_basis,
        prepare_witness_rows,
    )
    from primal_dual_ilqr.stl_theory import (
        build_event_domain_model,
        propagate_domains,
        restrict_initial_obstacle_domains,
        restrict_reachable_domains,
        root_assignment,
    )
    from primal_dual_ilqr.stl_theory_solver import TheorySolverConfig

    if args.scene not in SCENE_BUILDERS:
        raise ReplayWorkloadError(f"unknown scene: {args.scene}")
    task, initial, goal, _, _ = SCENE_BUILDERS[args.scene](args.T, args.seed)
    base = make_double_integrator_base(
        args.T,
        task.dt,
        initial_state=initial,
        goal_state=goal,
    )
    maps_config = MapsConfig(
        rho_ladder=(1.0,),
        max_iterations=args.probe_iterations,
        eps_abs=1e-6,
        eps_rel=1e-6,
        original_tolerance=1e-5,
    )
    config = TheorySolverConfig(
        maps=maps_config,
        page_size=args.page_size,
        frontier_wave_size=args.page_size,
        device_batch_size=args.page_size,
        prepared_node_rows=True,
        mixed_precision_probes=args.mixed_precision_probes,
        probe_iterations=args.probe_iterations,
    )
    model = build_event_domain_model(task, base=base)
    root_state = restrict_initial_obstacle_domains(
        model,
        task,
        root_assignment(model),
        runtime.numpy.asarray(runtime.jax.device_get(base.c[0]), dtype="float64"),
    )
    root_state = restrict_reachable_domains(model, task, root_state, base)
    root = propagate_domains(model, root_state)
    if root.conflict:
        raise ReplayWorkloadError("replay problem has a root domain conflict")
    basis = compile_witness_probe_basis(base, task)
    prepared = prepare_witness_rows(basis, model)
    return task, base, config, model, root.state, basis, prepared


def _timing_snapshot(timings) -> dict[str, float]:
    return {
        "probe_device_seconds": timings.probe_device_seconds,
        "probe_metadata_transfer_seconds": timings.probe_metadata_transfer_seconds,
    }


def _counter_delta(before: Mapping[str, int], after: Mapping[str, int]):
    return {
        key: int(after.get(key, 0) - before.get(key, 0))
        for key in sorted(set(before) | set(after))
    }


def _output_summary(evaluations, row_refs, *, task, base, eps_infeas, solver):
    statuses = [evaluation.status.name for evaluation in evaluations]
    certified = [bool(evaluation.certified) for evaluation in evaluations]
    numerical = [bool(evaluation.numerical_conflict) for evaluation in evaluations]
    valid_bounds = [
        evaluation.lower_bound
        for evaluation in evaluations
        if evaluation.lower_bound is not None
        and math.isfinite(evaluation.lower_bound)
    ]
    certificate_fingerprints = []
    for lane, (evaluation, row_ref) in enumerate(zip(evaluations, row_refs)):
        if not evaluation.certified:
            continue
        rows = solver._materialize_probe_rows(row_ref)
        certificate_fingerprints.append(
            {
                "lane": lane,
                "problem_sha256": solver._certificate_problem_fingerprint(
                    base,
                    rows,
                    task,
                    eps_infeas,
                ),
            }
        )
    discrete = {
        "statuses": statuses,
        "certified": certified,
        "numerical_conflict": numerical,
        "valid_lower_bound": [value is not None for value in (
            evaluation.lower_bound for evaluation in evaluations
        )],
        "certificate_fingerprints": certificate_fingerprints,
    }
    return {
        "status_counts": dict(sorted(Counter(statuses).items())),
        "certified_lanes": sum(certified),
        "numerical_conflict_lanes": sum(numerical),
        "valid_lower_bound_lanes": len(valid_bounds),
        "minimum_lower_bound": min(valid_bounds) if valid_bounds else None,
        "maximum_lower_bound": max(valid_bounds) if valid_bounds else None,
        "certificate_fingerprints": certificate_fingerprints,
        "discrete_output_sha256": _sha256_json(discrete),
    }


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    runtime_modules = _load_runtime(args.requested_backend)
    from primal_dual_ilqr import stl_theory_solver as solver

    setup_started = time.perf_counter()
    task, base, config, model, root_state, basis, prepared = _build_problem(
        args,
        runtime_modules,
    )
    prepared_problem_sha256 = _prepared_problem_fingerprint(
        base,
        prepared,
        task=task,
        scene=args.scene,
        horizon=args.T,
        seed=args.seed,
        runtime=runtime_modules,
    )
    config_record = asdict(config)
    solver_config_sha256 = _configuration_fingerprint(config_record)
    if args.create_workload:
        workload = _make_workload(
            scene=args.scene,
            horizon=args.T,
            seed=args.seed,
            page_size=args.page_size,
            lane_limit=args.lanes,
            need_full_frequency=args.need_full_frequency,
            model=model,
            root_state=root_state,
            task=task,
            prepared=prepared,
            prepared_problem_sha256=prepared_problem_sha256,
            solver_config_sha256=solver_config_sha256,
        )
        _atomic_write_json(args.workload_json, workload)
    workload = _load_workload(args.workload_json)
    selections, need_full = _replay_inputs(
        workload,
        scene=args.scene,
        horizon=args.T,
        seed=args.seed,
        page_size=args.page_size,
        prepared_problem_sha256=prepared_problem_sha256,
        solver_config_sha256=solver_config_sha256,
        task=task,
        model=model,
        prepared=prepared,
    )
    counters = defaultdict(int)
    timings = solver._TimingAccumulator()
    probe_runtime = solver._ProbeRuntime(
        base,
        task,
        basis,
        config,
        counters,
        timings,
        prepared_rows=prepared,
    )
    probe_runtime.synchronize_setup()
    setup_seconds = time.perf_counter() - setup_started

    warmup_seconds = None
    if args.timing_mode == "warm":
        warmup_started = time.perf_counter()
        probe_runtime.solve_prepared(selections, need_full)
        warmup_seconds = time.perf_counter() - warmup_started

    records = []
    for repetition in range(args.repetitions):
        counters_before = dict(counters)
        timing_before = _timing_snapshot(timings)
        started = time.perf_counter()
        evaluations, row_refs = probe_runtime.solve_prepared(selections, need_full)
        wall_seconds = time.perf_counter() - started
        timing_after = _timing_snapshot(timings)
        device_seconds = (
            timing_after["probe_device_seconds"]
            - timing_before["probe_device_seconds"]
        )
        metadata_seconds = (
            timing_after["probe_metadata_transfer_seconds"]
            - timing_before["probe_metadata_transfer_seconds"]
        )
        records.append(
            {
                "repetition": args.repetition_offset + repetition,
                "requested_backend": args.requested_backend,
                "default_backend": str(runtime_modules.jax.default_backend()),
                "workload_sha256": workload["workload_sha256"],
                "prepared_problem_sha256": prepared_problem_sha256,
                "lane_count": len(selections),
                "need_full_lanes": sum(need_full),
                "counter_delta": _counter_delta(counters_before, counters),
                "output": _output_summary(
                    evaluations,
                    row_refs,
                    task=task,
                    base=base,
                    eps_infeas=config.eps_infeas,
                    solver=solver,
                ),
                "timing": {
                    "wall_seconds": wall_seconds,
                    "probe_device_seconds": device_seconds,
                    "probe_metadata_transfer_seconds": metadata_seconds,
                    "host_orchestration_seconds": max(
                        0.0,
                        wall_seconds - device_seconds - metadata_seconds,
                    ),
                    "warmup_seconds": warmup_seconds,
                    "scope": (
                        "fresh_process_first_replay_including_jax_compilation"
                        if args.timing_mode == "cold"
                        else "same_runtime_replay_after_one_untimed_warmup"
                    ),
                },
            }
        )
    return {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "suite_id": args.suite_id,
        "job_id": args.job_id,
        "requested_backend": args.requested_backend,
        "timing_mode": args.timing_mode,
        "setup_seconds": setup_seconds,
        "warmup_seconds": warmup_seconds,
        "workload_json": str(args.workload_json),
        "workload_sha256": workload["workload_sha256"],
        "prepared_problem_sha256": prepared_problem_sha256,
        "solver_config": config_record,
        "solver_config_sha256": solver_config_sha256,
        "replay_worker_sha256": _file_sha256(Path(__file__)),
        "environment": _environment_record(runtime_modules),
        "git": _git_provenance(),
        "record_count": len(records),
        "records": records,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay identical prepared STL probe pages on one JAX backend"
    )
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--workload-json", type=Path, required=True)
    parser.add_argument("--create-workload", action="store_true")
    parser.add_argument("--suite-id", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument(
        "--requested-backend", choices=SUPPORTED_BACKENDS, required=True
    )
    parser.add_argument("--timing-mode", choices=("cold", "warm"), required=True)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--repetition-offset", type=int, default=0)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--T", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--lanes", type=int, default=64)
    parser.add_argument("--need-full-frequency", type=int, default=4)
    parser.add_argument("--probe-iterations", type=int, default=80)
    parser.add_argument(
        "--mixed-precision-probes",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)
    positive = (
        args.repetitions,
        args.T,
        args.page_size,
        args.lanes,
        args.need_full_frequency,
        args.probe_iterations,
    )
    if any(value <= 0 for value in positive):
        parser.error("repetitions, dimensions, lanes, and iterations must be positive")
    if args.repetition_offset < 0:
        parser.error("--repetition-offset must be nonnegative")
    if args.output_json == args.workload_json:
        parser.error("--output-json and --workload-json must be different")
    if args.output_json.exists():
        parser.error("--output-json already exists")
    if args.create_workload and args.requested_backend != "cpu":
        parser.error("--create-workload requires the cpu backend")
    if args.create_workload and args.workload_json.exists():
        parser.error("refusing to overwrite --workload-json")
    if not args.create_workload and not args.workload_json.is_file():
        parser.error("--workload-json must exist unless --create-workload is used")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = run_worker(args)
    _atomic_write_json(args.output_json, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
