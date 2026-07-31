from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "experiments" / "run_exact_stl_suite.py"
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
VARIANTS = (
    "lazy",
    "eager",
    "no-strong-branch",
    "no-violation",
    "no-route-screen",
)
STUDY_SCHEMA_VERSION = "exact-stl-publication-study-v1"
SUITE_SCHEMA_VERSION = "exact-stl-benchmark-suite-v1"
SOURCE_PATHS = (
    "experiments/exact_stl_benchmark_worker.py",
    "experiments/run_exact_stl_suite.py",
    "experiments/run_exact_stl_study.py",
    "experiments/maps_rss_complex.py",
    "experiments/maps_rss_mvp.py",
    "primal_dual_ilqr/maps_rss.py",
    "primal_dual_ilqr/stl_event_graph.py",
    "primal_dual_ilqr/stl_theory.py",
    "primal_dual_ilqr/stl_theory_solver.py",
)


@dataclass(frozen=True)
class StudyCell:
    cell_id: str
    configuration: Mapping[str, Any]
    suite_path: Path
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
    diff = _git_bytes("diff", "--binary", "HEAD", "--")
    return {
        "revision": revision.decode("ascii").strip() if revision else None,
        "tracked_dirty": (
            bool(tracked_status.strip()) if tracked_status is not None else None
        ),
        "tracked_diff_sha256": (
            hashlib.sha256(diff).hexdigest() if diff is not None else None
        ),
        "study_source_sha256": _source_fingerprint(),
    }


def _require_source_state(
    provenance: Mapping[str, Any], *, allow_dirty: bool
) -> None:
    if provenance.get("revision") is None:
        raise RuntimeError("publication study requires a Git revision")
    if provenance.get("tracked_dirty") and not allow_dirty:
        raise RuntimeError(
            "publication study requires a clean tracked source tree; "
            "use --allow-dirty only for development measurements"
        )


def _same_source_state(
    expected: Mapping[str, Any], current: Mapping[str, Any]
) -> bool:
    keys = (
        "revision",
        "tracked_dirty",
        "tracked_diff_sha256",
        "study_source_sha256",
    )
    return all(expected.get(key) == current.get(key) for key in keys)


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
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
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


def _stable_cell_id(configuration: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return "cell-" + hashlib.sha256(encoded).hexdigest()[:16]


def _ordered(values: Sequence[str], choices: Sequence[str]) -> tuple[str, ...]:
    selected = set(values)
    return tuple(value for value in choices if value in selected)


def _variant_controls(
    args: argparse.Namespace, variant: str
) -> dict[str, Any]:
    controls = {
        "lookahead_groups": args.lookahead_groups,
        "primal_heuristic_attempts": args.primal_heuristic_attempts,
        "primal_heuristic_candidates": args.primal_heuristic_candidates,
        "relaxation_completions": args.relaxation_completions,
        "completion_polishes": args.completion_polishes,
        "completion_max_unresolved_events": (
            args.completion_max_unresolved_events
        ),
        "violation_branching": args.violation_branching,
    }
    if variant == "eager":
        controls["relaxation_completions"] = 0
        controls["completion_polishes"] = 0
    elif variant == "no-strong-branch":
        controls["lookahead_groups"] = 0
    elif variant == "no-violation":
        controls["violation_branching"] = False
    elif variant == "no-route-screen":
        controls["primal_heuristic_candidates"] = 0
    elif variant != "lazy":
        raise ValueError(f"unknown publication-study variant: {variant}")
    return controls


def _cell_configuration(
    args: argparse.Namespace,
    *,
    variant: str,
    scene: str,
    horizon: int,
    seed: int,
    page_size: int,
    max_nodes: int,
    probe_iterations: int,
) -> dict[str, Any]:
    controls = _variant_controls(args, variant)
    return {
        "variant": variant,
        "scene": scene,
        "T": horizon,
        "seed": seed,
        "page_size": page_size,
        "frontier_wave_size": args.frontier_wave_size,
        "device_batch_size": args.device_batch_size,
        "child_admission_budget": args.child_admission_budget,
        "adaptive_child_admission": args.adaptive_child_admission,
        "prepared_node_rows": args.prepared_node_rows,
        "deterministic_bound_ordering": args.deterministic_bound_ordering,
        "bound_order_quantum": args.bound_order_quantum,
        "record_anytime_trace": args.record_anytime_trace,
        "anytime_trace_max_points": args.anytime_trace_max_points,
        "accept_validated_max_iter_primals": (
            args.accept_validated_max_iter_primals
        ),
        "route_primal_rescue_lanes": args.route_primal_rescue_lanes,
        "route_primal_rescue_iterations": args.route_primal_rescue_iterations,
        "route_primal_rescue_rho": args.route_primal_rescue_rho,
        "mixed_precision_probes": args.mixed_precision_probes,
        "mixed_precision_polish": args.mixed_precision_polish,
        "mixed_precision_polish_iterations": (
            args.mixed_precision_polish_iterations
        ),
        "max_nodes": max_nodes,
        "probe_iterations": probe_iterations,
        "backends": list(_ordered(args.backends, BACKENDS)),
        "cold_repetitions": args.cold_repetitions,
        "warm_repetitions": args.warm_repetitions,
        "order_seed": args.order_seed,
        "objective_tolerance": args.objective_tolerance,
        **controls,
        "polish_iterations": args.polish_iterations,
        "leaf_polish_iterations": args.leaf_polish_iterations,
        "sampled_only": args.sampled_only,
    }


def _suite_command(
    args: argparse.Namespace,
    configuration: Mapping[str, Any],
    suite_path: Path,
) -> tuple[str, ...]:
    command = (
        str(args.python_executable),
        str(SUITE),
        "--output-dir",
        str(suite_path),
        "--scenes",
        str(configuration["scene"]),
        "--seeds",
        str(configuration["seed"]),
        "--backends",
        *(str(value) for value in configuration["backends"]),
        "--cold-repetitions",
        str(configuration["cold_repetitions"]),
        "--warm-repetitions",
        str(configuration["warm_repetitions"]),
        "--order-seed",
        str(configuration["order_seed"]),
        "--python-executable",
        str(args.python_executable),
        "--T",
        str(configuration["T"]),
        "--page-size",
        str(configuration["page_size"]),
        "--max-nodes",
        str(configuration["max_nodes"]),
        "--probe-iterations",
        str(configuration["probe_iterations"]),
        "--lookahead-groups",
        str(configuration["lookahead_groups"]),
        "--objective-tolerance",
        repr(configuration["objective_tolerance"]),
        "--primal-heuristic-attempts",
        str(configuration["primal_heuristic_attempts"]),
        "--primal-heuristic-candidates",
        str(configuration["primal_heuristic_candidates"]),
        (
            "--accept-validated-max-iter-primals"
            if configuration["accept_validated_max_iter_primals"]
            else "--no-accept-validated-max-iter-primals"
        ),
        "--route-primal-rescue-lanes",
        str(configuration["route_primal_rescue_lanes"]),
        "--route-primal-rescue-iterations",
        str(configuration["route_primal_rescue_iterations"]),
        "--route-primal-rescue-rho",
        repr(configuration["route_primal_rescue_rho"]),
        "--relaxation-completions",
        str(configuration["relaxation_completions"]),
        "--completion-polishes",
        str(configuration["completion_polishes"]),
        "--completion-max-unresolved-events",
        str(configuration["completion_max_unresolved_events"]),
        "--polish-iterations",
        str(configuration["polish_iterations"]),
        "--leaf-polish-iterations",
        str(configuration["leaf_polish_iterations"]),
        (
            "--violation-branching"
            if configuration["violation_branching"]
            else "--no-violation-branching"
        ),
        (
            "--adaptive-child-admission"
            if configuration["adaptive_child_admission"]
            else "--no-adaptive-child-admission"
        ),
        (
            "--prepared-node-rows"
            if configuration["prepared_node_rows"]
            else "--no-prepared-node-rows"
        ),
        (
            "--deterministic-bound-ordering"
            if configuration["deterministic_bound_ordering"]
            else "--no-deterministic-bound-ordering"
        ),
        "--bound-order-quantum",
        repr(configuration["bound_order_quantum"]),
        (
            "--record-anytime-trace"
            if configuration["record_anytime_trace"]
            else "--no-record-anytime-trace"
        ),
        "--anytime-trace-max-points",
        str(configuration["anytime_trace_max_points"]),
        (
            "--mixed-precision-probes"
            if configuration["mixed_precision_probes"]
            else "--no-mixed-precision-probes"
        ),
        (
            "--mixed-precision-polish"
            if configuration["mixed_precision_polish"]
            else "--no-mixed-precision-polish"
        ),
    )
    optional_capacities = (
        ("--frontier-wave-size", configuration["frontier_wave_size"]),
        ("--device-batch-size", configuration["device_batch_size"]),
        (
            "--child-admission-budget",
            configuration["child_admission_budget"],
        ),
        (
            "--mixed-precision-polish-iterations",
            configuration["mixed_precision_polish_iterations"],
        ),
    )
    for option, value in optional_capacities:
        if value is not None:
            command = (*command, option, str(value))
    if configuration["sampled_only"]:
        command = (*command, "--sampled-only")
    if args.allow_dirty:
        command = (*command, "--allow-dirty")
    return command


def build_cells(args: argparse.Namespace) -> list[StudyCell]:
    output_root = args.output_dir
    cells: list[StudyCell] = []
    variants = _ordered(args.variants, VARIANTS)
    scenes = _ordered(args.scenes, SCENES)
    grid = itertools.product(
        variants,
        scenes,
        sorted(args.T),
        sorted(args.seeds),
        sorted(args.page_sizes),
        sorted(args.node_limits),
        sorted(args.probe_iterations),
    )
    identifiers: set[str] = set()
    for (
        variant,
        scene,
        horizon,
        seed,
        page_size,
        max_nodes,
        probe_iterations,
    ) in grid:
        configuration = _cell_configuration(
            args,
            variant=variant,
            scene=scene,
            horizon=horizon,
            seed=seed,
            page_size=page_size,
            max_nodes=max_nodes,
            probe_iterations=probe_iterations,
        )
        cell_id = _stable_cell_id(configuration)
        if cell_id in identifiers:
            raise RuntimeError(f"duplicate publication-study cell: {cell_id}")
        identifiers.add(cell_id)
        cell_root = output_root / "cells" / cell_id
        suite_path = cell_root / "suite"
        cells.append(
            StudyCell(
                cell_id=cell_id,
                configuration=configuration,
                suite_path=suite_path,
                log_path=cell_root / "suite.log",
                command=_suite_command(args, configuration, suite_path),
            )
        )
    return cells


def _suite_help_text(python_executable: Path) -> str:
    try:
        completed = subprocess.run(
            (str(python_executable), str(SUITE), "--help"),
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=15.0,
        )
    except (OSError, subprocess.SubprocessError) as exception:
        raise RuntimeError(
            f"unable to inspect exact STL suite CLI: {exception}"
        ) from exception
    if completed.returncode != 0:
        raise RuntimeError(
            "unable to inspect exact STL suite CLI: "
            f"exit code {completed.returncode}; stderr={completed.stderr.strip()!r}"
        )
    return completed.stdout


def _validate_suite_capabilities(
    help_text: str, variants: Sequence[str]
) -> None:
    common_options = (
        "--output-dir",
        "--scenes",
        "--seeds",
        "--backends",
        "--T",
        "--page-size",
        "--frontier-wave-size",
        "--device-batch-size",
        "--child-admission-budget",
        "--adaptive-child-admission",
        "--prepared-node-rows",
        "--deterministic-bound-ordering",
        "--no-deterministic-bound-ordering",
        "--bound-order-quantum",
        "--record-anytime-trace",
        "--no-record-anytime-trace",
        "--anytime-trace-max-points",
        "--accept-validated-max-iter-primals",
        "--no-accept-validated-max-iter-primals",
        "--route-primal-rescue-lanes",
        "--route-primal-rescue-iterations",
        "--route-primal-rescue-rho",
        "--mixed-precision-probes",
        "--mixed-precision-polish",
        "--no-mixed-precision-polish",
        "--mixed-precision-polish-iterations",
        "--max-nodes",
        "--probe-iterations",
    )
    missing_common = tuple(
        option for option in common_options if option not in help_text
    )
    if missing_common:
        raise RuntimeError(
            "exact STL suite CLI is incompatible with the publication grid; "
            f"missing options: {', '.join(missing_common)}"
        )
    requirements = {
        "eager": ("--relaxation-completions", "--completion-polishes"),
        "no-strong-branch": ("--lookahead-groups",),
        "no-violation": ("--no-violation-branching",),
        "no-route-screen": ("--primal-heuristic-candidates",),
    }
    for variant in variants:
        missing = tuple(
            option
            for option in requirements.get(variant, ())
            if option not in help_text
        )
        if missing:
            raise RuntimeError(
                f"exact STL suite CLI does not support variant {variant!r}; "
                f"missing options: {', '.join(missing)}"
            )


def _cell_record(cell: StudyCell) -> dict[str, Any]:
    return {
        "cell_id": cell.cell_id,
        "configuration": dict(cell.configuration),
        "suite_path": str(cell.suite_path),
        "suite_manifest": str(cell.suite_path / "manifest.json"),
        "suite_records": str(cell.suite_path / "records.jsonl"),
        "log_path": str(cell.log_path),
        "command": list(cell.command),
        "status": "planned",
        "error": None,
        "exit_code": None,
        "started_at_utc": None,
        "finished_at_utc": None,
        "process_wall_seconds": None,
        "record_count": None,
        "suite_id": None,
        "suite_manifest_sha256": None,
        "suite_records_sha256": None,
        "log_sha256": None,
    }


def _argument_record(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def _study_id(cells: Sequence[StudyCell]) -> str:
    encoded = json.dumps(
        [cell.cell_id for cell in cells],
        separators=(",", ":"),
    ).encode("utf-8")
    return "study-" + hashlib.sha256(encoded).hexdigest()[:16]


def _validate_suite_manifest(
    payload: Mapping[str, Any], cell: StudyCell
) -> tuple[str, int]:
    if payload.get("schema_version") != SUITE_SCHEMA_VERSION:
        raise ValueError("child suite manifest schema mismatch")
    if payload.get("status") != "completed":
        raise ValueError(
            f"child suite status is not completed: {payload.get('status')!r}"
        )
    suite_id = payload.get("suite_id")
    if not isinstance(suite_id, str) or not suite_id:
        raise ValueError("child suite has no suite_id")
    arguments = payload.get("arguments")
    if not isinstance(arguments, Mapping):
        raise ValueError("child suite has no argument record")
    configuration = cell.configuration
    expected = {
        "scenes": [configuration["scene"]],
        "seeds": [configuration["seed"]],
        "backends": configuration["backends"],
        "cold_repetitions": configuration["cold_repetitions"],
        "warm_repetitions": configuration["warm_repetitions"],
        "order_seed": configuration["order_seed"],
        "T": configuration["T"],
        "page_size": configuration["page_size"],
        "frontier_wave_size": configuration["frontier_wave_size"],
        "device_batch_size": configuration["device_batch_size"],
        "child_admission_budget": configuration["child_admission_budget"],
        "adaptive_child_admission": configuration[
            "adaptive_child_admission"
        ],
        "prepared_node_rows": configuration["prepared_node_rows"],
        "deterministic_bound_ordering": configuration[
            "deterministic_bound_ordering"
        ],
        "bound_order_quantum": configuration["bound_order_quantum"],
        "record_anytime_trace": configuration["record_anytime_trace"],
        "anytime_trace_max_points": configuration[
            "anytime_trace_max_points"
        ],
        "accept_validated_max_iter_primals": configuration[
            "accept_validated_max_iter_primals"
        ],
        "route_primal_rescue_lanes": configuration[
            "route_primal_rescue_lanes"
        ],
        "route_primal_rescue_iterations": configuration[
            "route_primal_rescue_iterations"
        ],
        "route_primal_rescue_rho": configuration["route_primal_rescue_rho"],
        "mixed_precision_probes": configuration["mixed_precision_probes"],
        "mixed_precision_polish": configuration["mixed_precision_polish"],
        "mixed_precision_polish_iterations": configuration[
            "mixed_precision_polish_iterations"
        ],
        "max_nodes": configuration["max_nodes"],
        "probe_iterations": configuration["probe_iterations"],
        "lookahead_groups": configuration["lookahead_groups"],
        "objective_tolerance": configuration["objective_tolerance"],
        "relaxation_completions": configuration["relaxation_completions"],
        "completion_polishes": configuration["completion_polishes"],
        "completion_max_unresolved_events": configuration[
            "completion_max_unresolved_events"
        ],
        "violation_branching": configuration["violation_branching"],
        "polish_iterations": configuration["polish_iterations"],
        "leaf_polish_iterations": configuration["leaf_polish_iterations"],
        "sampled_only": configuration["sampled_only"],
    }
    mismatched = tuple(
        key for key, value in expected.items() if arguments.get(key) != value
    )
    if mismatched:
        raise ValueError(
            "child suite configuration mismatch: " + ", ".join(mismatched)
        )
    record_count = payload.get("record_count")
    expected_records = len(configuration["backends"]) * (
        int(configuration["cold_repetitions"])
        + int(configuration["warm_repetitions"])
    )
    if not isinstance(record_count, int) or record_count != expected_records:
        raise ValueError(
            "child suite record count mismatch: "
            f"expected={expected_records}, actual={record_count!r}"
        )
    return suite_id, record_count


def _run_cell(
    cell: StudyCell,
    *,
    source_provenance: Mapping[str, Any],
) -> dict[str, Any]:
    if cell.suite_path.exists():
        raise FileExistsError(f"refusing to overwrite {cell.suite_path}")
    if cell.log_path.exists():
        raise FileExistsError(f"refusing to overwrite {cell.log_path}")
    cell.log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with cell.log_path.open("x", encoding="utf-8") as log:
        completed = subprocess.run(
            cell.command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    process_seconds = time.perf_counter() - started
    if not _same_source_state(source_provenance, _git_provenance()):
        raise RuntimeError("source state changed while study cell was running")
    if completed.returncode != 0:
        raise RuntimeError(
            f"child suite exited with code {completed.returncode}; "
            f"log={cell.log_path}"
        )
    manifest_path = cell.suite_path / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("child suite did not produce manifest.json")
    records_path = cell.suite_path / "records.jsonl"
    if not records_path.is_file():
        raise RuntimeError("child suite did not produce records.jsonl")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("child suite manifest is not an object")
        suite_id, record_count = _validate_suite_manifest(payload, cell)
        with records_path.open(encoding="utf-8") as handle:
            observed_records = [
                json.loads(line) for line in handle if line.strip()
            ]
        if len(observed_records) != record_count:
            raise ValueError(
                "child suite records.jsonl count mismatch: "
                f"expected={record_count}, actual={len(observed_records)}"
            )
        if any(not isinstance(record, Mapping) for record in observed_records):
            raise ValueError("child suite records.jsonl contains a non-object")
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exception:
        raise RuntimeError(f"invalid child suite output: {exception}") from exception
    return {
        "exit_code": completed.returncode,
        "process_wall_seconds": process_seconds,
        "record_count": record_count,
        "suite_id": suite_id,
        "suite_manifest_sha256": _sha256(manifest_path),
        "suite_records_sha256": _sha256(records_path),
        "log_sha256": _sha256(cell.log_path),
    }


def _reject_duplicates(
    parser: argparse.ArgumentParser, name: str, values: Sequence[Any]
) -> None:
    if len(values) != len(set(values)):
        parser.error(f"{name} must not contain duplicate values")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a reproducible grid of isolated exact STL benchmark suites "
            "without importing JAX in the study coordinator"
        )
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--T", nargs="+", type=int, default=(20,))
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument("--page-sizes", nargs="+", type=int, default=(32,))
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
    parser.add_argument("--node-limits", nargs="+", type=int, default=(4096,))
    parser.add_argument(
        "--probe-iterations", nargs="+", type=int, default=(120,)
    )
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=("lazy",)
    )
    parser.add_argument(
        "--backends", nargs="+", choices=BACKENDS, default=("cuda",)
    )
    parser.add_argument("--cold-repetitions", type=int, default=1)
    parser.add_argument("--warm-repetitions", type=int, default=5)
    parser.add_argument("--order-seed", type=int, default=20260722)
    parser.add_argument("--python-executable", type=Path, default=Path(sys.executable))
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
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    for name in (
        "scenes",
        "T",
        "seeds",
        "page_sizes",
        "node_limits",
        "probe_iterations",
        "variants",
        "backends",
    ):
        _reject_duplicates(parser, f"--{name.replace('_', '-')}", getattr(args, name))
    positive = (
        *args.T,
        *args.page_sizes,
        *args.node_limits,
        *args.probe_iterations,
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
        parser.error("horizons, capacities, and iterations must be positive")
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
    if "eager" in args.variants and args.relaxation_completions == 0:
        parser.error("eager ablation is identical to the requested lazy controls")
    if "no-strong-branch" in args.variants and args.lookahead_groups == 0:
        parser.error("no-strong-branch ablation requires positive base lookahead")
    if "no-violation" in args.variants and not args.violation_branching:
        parser.error("no-violation ablation requires base violation branching")
    if (
        "no-route-screen" in args.variants
        and (
            args.primal_heuristic_candidates == 0
            or args.primal_heuristic_attempts == 0
        )
    ):
        parser.error(
            "no-route-screen ablation requires positive base candidate and polish budgets"
        )
    if (
        "no-route-screen" in args.variants
        and args.route_primal_rescue_lanes > 0
    ):
        parser.error(
            "no-route-screen ablation requires --route-primal-rescue-lanes=0"
        )
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"refusing to use nonempty output directory: {args.output_dir}"
        )
    help_text = _suite_help_text(args.python_executable)
    _validate_suite_capabilities(help_text, args.variants)
    source_provenance = _git_provenance()
    _require_source_state(source_provenance, allow_dirty=args.allow_dirty)
    cells = build_cells(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite {manifest_path}")
    manifest: dict[str, Any] = {
        "schema_version": STUDY_SCHEMA_VERSION,
        "study_id": _study_id(cells),
        "status": "planned" if args.dry_run else "running",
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
        "cell_count": len(cells),
        "cells": [_cell_record(cell) for cell in cells],
    }
    _atomic_write_json(manifest_path, manifest)
    if args.dry_run:
        manifest["status"] = "dry_run"
        manifest["completed_at_utc"] = _utc_now()
        _atomic_write_json(manifest_path, manifest)
        for cell in cells:
            print(f"{cell.cell_id}: {shlex.join(cell.command)}")
        print(f"planned cells={len(cells)} manifest={manifest_path}")
        return 0

    for cell, record in zip(cells, manifest["cells"], strict=True):
        if not _same_source_state(source_provenance, _git_provenance()):
            record["status"] = "failed"
            record["error"] = "source state changed before study cell started"
            record["finished_at_utc"] = _utc_now()
            manifest["status"] = "failed"
            manifest["failed_at_utc"] = _utc_now()
            _atomic_write_json(manifest_path, manifest)
            raise RuntimeError(record["error"])
        record["status"] = "running"
        record["started_at_utc"] = _utc_now()
        _atomic_write_json(manifest_path, manifest)
        print(
            f"run cell={cell.cell_id} variant={cell.configuration['variant']} "
            f"scene={cell.configuration['scene']} T={cell.configuration['T']} "
            f"seed={cell.configuration['seed']}",
            flush=True,
        )
        try:
            result = _run_cell(cell, source_provenance=source_provenance)
        except (OSError, RuntimeError, ValueError) as exception:
            record["status"] = "failed"
            record["error"] = str(exception)
            record["finished_at_utc"] = _utc_now()
            if cell.log_path.is_file():
                record["log_sha256"] = _sha256(cell.log_path)
            manifest["status"] = "failed"
            manifest["failed_at_utc"] = _utc_now()
            _atomic_write_json(manifest_path, manifest)
            raise RuntimeError(
                f"publication-study cell failed: {cell.cell_id}: {exception}"
            ) from exception
        record.update(result)
        record["status"] = "completed"
        record["finished_at_utc"] = _utc_now()
        _atomic_write_json(manifest_path, manifest)

    if not _same_source_state(source_provenance, _git_provenance()):
        manifest["status"] = "failed"
        manifest["failure_reason"] = (
            "source state changed before publication study was finalized"
        )
        manifest["failed_at_utc"] = _utc_now()
        _atomic_write_json(manifest_path, manifest)
        raise RuntimeError(manifest["failure_reason"])
    manifest["status"] = "completed"
    manifest["completed_at_utc"] = _utc_now()
    _atomic_write_json(manifest_path, manifest)
    print(f"completed cells={len(cells)} manifest={manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
