from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
import hashlib
import importlib.metadata
from itertools import product
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import numpy as np

from experiments.maps_rss_mvp import make_double_integrator_base
from primal_dual_ilqr.maps_rss import BaseQP, MapsConfig, MapsStatus
from primal_dual_ilqr.osqp_reference import solve_osqp_node
from primal_dual_ilqr.stl_event_graph import (
    EventGraphTask,
    ObstacleFace,
    ObstacleFaceAssignment,
    Precedence,
    TemporalEvent,
    box_predicate,
    compile_witness_probe,
    compile_witness_probe_basis,
    count_event_assignments,
    iter_event_assignments,
    static_box_obstacle,
    validate_trajectory,
)
from primal_dual_ilqr.stl_theory_solver import (
    TheorySolveStatus,
    TheorySolverConfig,
    solve_event_stl_miqp,
)


jax.config.update("jax_enable_x64", True)

SCHEMA_VERSION = "exact-stl-exhaustive-reference-v1"
REFERENCE_OPTIMAL = "OPTIMAL_REFERENCE"
REFERENCE_INFEASIBLE = "INFEASIBLE_REFERENCE"
REFERENCE_FEASIBLE_UNKNOWN = "FEASIBLE_WITH_UNKNOWN_LEAVES"
REFERENCE_UNKNOWN = "UNKNOWN"


class EnumerationLimitExceeded(RuntimeError):
    """Raised before solving when the requested complete partition is too large."""


@dataclass(frozen=True)
class ReferenceProblem:
    task: EventGraphTask
    base: BaseQP
    initial_state: tuple[float, ...]
    goal_state: tuple[float, ...]
    description: str


@dataclass(frozen=True)
class ReferenceConfig:
    max_combinations: int = 2_000
    eps_abs: float = 1e-8
    eps_rel: float = 1e-8
    max_iterations: int = 100_000
    polishing: bool = True
    validation_tolerance: float = 1e-5
    objective_tolerance: float = 2e-5
    require_continuous_obstacles: bool = False
    solver_modes: tuple[str, ...] = ("lazy", "eager")
    theory_page_size: int = 8
    theory_max_nodes: int = 5_000
    theory_probe_iterations: int = 500
    theory_polish_iterations: int = 2_000

    def __post_init__(self) -> None:
        integer_fields = (
            self.max_combinations,
            self.max_iterations,
            self.theory_page_size,
            self.theory_max_nodes,
            self.theory_probe_iterations,
            self.theory_polish_iterations,
        )
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            for value in integer_fields
        ):
            raise TypeError("enumeration and iteration limits must be integers")
        if any(value <= 0 for value in integer_fields):
            raise ValueError("enumeration and iteration limits must be positive")
        tolerances = (
            self.eps_abs,
            self.eps_rel,
            self.validation_tolerance,
            self.objective_tolerance,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in tolerances):
            raise ValueError("reference tolerances must be finite and positive")
        invalid_modes = set(self.solver_modes) - {"lazy", "eager"}
        if invalid_modes:
            raise ValueError(f"unsupported solver modes: {sorted(invalid_modes)}")
        if len(set(self.solver_modes)) != len(self.solver_modes):
            raise ValueError("solver modes must be unique")


@dataclass(frozen=True)
class CombinationPlan:
    event_assignments: int
    obstacle_groups: int
    obstacle_assignments: int
    total_qps: int


def build_micro_problem() -> ReferenceProblem:
    """A 16-leaf sampled-obstacle problem used for fast correctness checks."""
    horizon = 1
    initial = (-1.0, 0.0, 0.0, 0.0)
    goal = (1.0, 0.0, 0.0, 0.0)
    task = EventGraphTask(
        name="exhaustive_micro",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "goal",
                (1, 1),
                1,
                (box_predicate("goal_box", (1.0, 0.0), (0.1, 0.1)),),
            ),
        ),
        obstacles=(
            static_box_obstacle(
                "center_box",
                (0.0, 0.0),
                (0.2, 0.2),
                horizon=horizon,
                margin=0.0,
            ),
        ),
        control_limit=(5.0, 5.0),
        velocity_limit=(5.0, 5.0),
    )
    return ReferenceProblem(
        task=task,
        base=make_double_integrator_base(
            horizon,
            task.dt,
            initial_state=initial,
            goal_state=goal,
        ),
        initial_state=initial,
        goal_state=goal,
        description="Minimal exact sampled-time face partition for unit tests.",
    )


def build_compact_precedence_problem() -> ReferenceProblem:
    """A bounded 1,024-QP task with alternatives, dwell, precedence, and an obstacle."""
    horizon = 3
    initial = (-2.0, 0.0, 0.0, 0.0)
    goal = (1.2, 0.0, 0.0, 0.0)
    pickup = TemporalEvent(
        "pickup",
        (1, 1),
        1,
        (
            box_predicate("pickup_upper", (-0.8, 0.7), (0.35, 0.3)),
            box_predicate("pickup_lower", (-0.8, -0.7), (0.35, 0.3)),
        ),
    )
    settle = TemporalEvent(
        "settle",
        (2, 2),
        2,
        (
            box_predicate("settle_upper", (1.0, 0.2), (0.45, 0.45)),
            box_predicate("settle_lower", (1.0, -0.2), (0.45, 0.45)),
        ),
    )
    task = EventGraphTask(
        name="compact_precedence_obstacle",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(pickup, settle),
        precedence=(Precedence("pickup", "settle"),),
        always=(box_predicate("workspace", (0.0, 0.0), (3.0, 2.0)),),
        obstacles=(
            static_box_obstacle(
                "packing_station",
                (0.0, 0.0),
                (0.25, 0.2),
                horizon=horizon,
                margin=0.05,
            ),
        ),
        control_limit=(5.0, 5.0),
        velocity_limit=(5.0, 5.0),
    )
    return ReferenceProblem(
        task=task,
        base=make_double_integrator_base(
            horizon,
            task.dt,
            initial_state=initial,
            goal_state=goal,
        ),
        initial_state=initial,
        goal_state=goal,
        description=(
            "Compact exhaustive benchmark with two binary event alternatives, "
            "a two-knot dwell, precedence, an always predicate, and one AABB."
        ),
    )


SCENARIO_BUILDERS = {
    "compact_precedence": build_compact_precedence_problem,
    "micro": build_micro_problem,
}


def plan_complete_enumeration(
    task: EventGraphTask,
    *,
    max_combinations: int,
) -> CombinationPlan:
    """Count the complete finite partition and reject it before any QP is solved."""
    if (
        isinstance(max_combinations, (bool, np.bool_))
        or not isinstance(max_combinations, (int, np.integer))
    ):
        raise TypeError("max_combinations must be an integer")
    if max_combinations <= 0:
        raise ValueError("max_combinations must be positive")
    event_count = count_event_assignments(task, limit=max_combinations)
    if event_count is None:
        raise EnumerationLimitExceeded(
            "precedence-valid event assignments exceed the combination limit"
        )
    obstacle_groups = len(task.obstacles) * (task.horizon + 1)
    obstacle_count = len(ObstacleFace) ** obstacle_groups
    total = event_count * obstacle_count
    if total > max_combinations:
        raise EnumerationLimitExceeded(
            f"complete partition has {total} QPs, exceeding the hard limit "
            f"{max_combinations}"
        )
    return CombinationPlan(event_count, obstacle_groups, obstacle_count, total)


def _objective_offset(problem: ReferenceProblem) -> float:
    goal = np.asarray(problem.goal_state, dtype=np.float64)
    return 0.5 * float(
        np.einsum("i,tij,j->", goal, np.asarray(problem.base.Q), goal)
    )


def _raw_objective(base: BaseQP, state: np.ndarray, control: np.ndarray) -> float:
    stage_control = control[:-1] if control.shape[0] == state.shape[0] else control
    value = 0.5 * np.einsum("ti,tij,tj->", state, np.asarray(base.Q), state)
    value += np.einsum("ti,ti->", np.asarray(base.q), state)
    value += 0.5 * np.einsum(
        "ti,tij,tj->", stage_control, np.asarray(base.R), stage_control
    )
    value += np.einsum("ti,ti->", np.asarray(base.r), stage_control)
    value += np.einsum(
        "ti,tij,tj->", state[:-1], np.asarray(base.M), stage_control
    )
    return float(value)


def _validate_qp_numpy(
    base: BaseQP,
    rows: Any,
    state: np.ndarray,
    control: np.ndarray,
) -> dict[str, float | bool]:
    state = np.asarray(state, dtype=np.float64)
    control = np.asarray(control, dtype=np.float64)
    stage_control = control[:-1] if control.shape[0] == state.shape[0] else control
    finite = bool(np.all(np.isfinite(state)) and np.all(np.isfinite(stage_control)))
    if not finite:
        return {
            "finite": False,
            "initial_violation": math.inf,
            "dynamics_violation": math.inf,
            "constraint_violation": math.inf,
        }
    initial = float(np.max(np.abs(state[0] - np.asarray(base.c[0]))))
    predicted = (
        np.einsum("tij,tj->ti", np.asarray(base.A), state[:-1])
        + np.einsum("tij,tj->ti", np.asarray(base.B), stage_control)
        + np.asarray(base.c[1:])
    )
    dynamics = float(np.max(np.abs(state[1:] - predicted)))
    padded_control = np.vstack(
        (stage_control, np.zeros((1, stage_control.shape[1]), dtype=np.float64))
    )
    values = np.einsum("tmi,ti->tm", np.asarray(rows.C), state) + np.einsum(
        "tmi,ti->tm", np.asarray(rows.D), padded_control
    )
    active = np.asarray(rows.active, dtype=bool)
    lower = np.maximum(np.asarray(rows.lb) - values, 0.0)
    upper = np.maximum(values - np.asarray(rows.ub), 0.0)
    constraints = float(
        np.max(np.where(active, np.maximum(lower, upper), 0.0))
    )
    return {
        "finite": True,
        "initial_violation": initial,
        "dynamics_violation": dynamics,
        "constraint_violation": constraints,
    }


def _obstacle_assignments(
    task: EventGraphTask,
    faces: Sequence[int],
) -> tuple[ObstacleFaceAssignment, ...]:
    result: list[ObstacleFaceAssignment] = []
    offset = 0
    for obstacle in task.obstacles:
        for knot in range(task.horizon + 1):
            result.append(
                ObstacleFaceAssignment(obstacle.name, knot, int(faces[offset]))
            )
            offset += 1
    if offset != len(faces):
        raise ValueError("obstacle face vector has the wrong length")
    return tuple(result)


def _array_fingerprint(array: Any) -> dict[str, Any]:
    value = np.ascontiguousarray(np.asarray(array))
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _fingerprint(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        _json_safe(payload), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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
    status = _git_bytes("status", "--porcelain", "--untracked-files=no")
    diff = _git_bytes("diff", "--binary", "HEAD", "--")
    return {
        "revision": revision.decode("ascii").strip() if revision else None,
        "tracked_dirty": bool(status.strip()) if status is not None else None,
        "tracked_diff_sha256": (
            hashlib.sha256(diff).hexdigest() if diff is not None else None
        ),
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _environment_record() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "jax": _package_version("jax"),
        "jaxlib": _package_version("jaxlib"),
        "numpy": _package_version("numpy"),
        "scipy": _package_version("scipy"),
        "osqp": _package_version("osqp"),
        "jax_backend": str(jax.default_backend()),
        "jax_devices": [str(device) for device in jax.devices()],
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
    }


def _problem_record(problem: ReferenceProblem) -> dict[str, Any]:
    arrays = {
        item.name: _array_fingerprint(getattr(problem.base, item.name))
        for item in fields(BaseQP)
    }
    return {
        "name": problem.task.name,
        "description": problem.description,
        "task": asdict(problem.task),
        "initial_state": problem.initial_state,
        "goal_state": problem.goal_state,
        "base_arrays": arrays,
    }


def run_exhaustive_reference(
    problem: ReferenceProblem,
    config: ReferenceConfig,
) -> dict[str, Any]:
    """Enumerate and independently solve every leaf in the finite STL partition."""
    plan = plan_complete_enumeration(
        problem.task, max_combinations=config.max_combinations
    )
    basis = compile_witness_probe_basis(problem.base, problem.task)
    status_values: Counter[str] = Counter()
    status_text: Counter[str] = Counter()
    unknown_reasons: Counter[str] = Counter()
    feasible_count = 0
    infeasible_count = 0
    unknown_count = 0
    setup_ms = 0.0
    solve_ms = 0.0
    validation_ms = 0.0
    best_objective = math.inf
    best_record: dict[str, Any] | None = None
    visited = 0
    started = time.perf_counter()
    face_product = tuple(int(face) for face in ObstacleFace)

    for event_assignments in iter_event_assignments(problem.task):
        face_iterable = product(face_product, repeat=plan.obstacle_groups)
        for face_values in face_iterable:
            obstacle_assignments = _obstacle_assignments(problem.task, face_values)
            probe = compile_witness_probe(
                problem.task,
                basis,
                event_assignments,
                obstacle_assignments,
                probe_id=visited,
            )
            solved, timing = solve_osqp_node(
                problem.base,
                probe.rows,
                eps_abs=config.eps_abs,
                eps_rel=config.eps_rel,
                max_iterations=config.max_iterations,
                polishing=config.polishing,
            )
            visited += 1
            setup_ms += timing.setup_ms
            solve_ms += timing.solve_ms
            status_values[str(timing.status_val)] += 1
            status_text[timing.status_text] += 1
            maps_status = MapsStatus(int(np.asarray(solved.status)))
            if maps_status == MapsStatus.QP_INFEASIBLE and timing.status_val == 3:
                infeasible_count += 1
                continue
            if maps_status != MapsStatus.QP_CONVERGED:
                unknown_count += 1
                unknown_reasons[f"osqp_status_{timing.status_val}"] += 1
                continue

            validation_started = time.perf_counter()
            state = np.asarray(solved.x, dtype=np.float64)
            control = np.asarray(solved.u, dtype=np.float64)
            qp_validation = _validate_qp_numpy(
                problem.base, probe.rows, state, control
            )
            maximum_violation = max(
                float(qp_validation["initial_violation"]),
                float(qp_validation["dynamics_violation"]),
                float(qp_validation["constraint_violation"]),
            )
            objective = float(np.asarray(solved.objective))
            recomputed = _raw_objective(problem.base, state, control)
            objective_error = abs(objective - recomputed)
            objective_allowance = config.objective_tolerance * max(
                1.0, abs(objective), abs(recomputed)
            )
            trajectory_validation = validate_trajectory(
                problem.task,
                state,
                control,
                problem.base,
                tolerance=config.validation_tolerance,
                require_continuous_obstacles=config.require_continuous_obstacles,
            )
            validation_ms += 1e3 * (time.perf_counter() - validation_started)
            if (
                not bool(qp_validation["finite"])
                or maximum_violation > config.validation_tolerance
            ):
                unknown_count += 1
                unknown_reasons["qp_validation_failed"] += 1
                continue
            if not np.isfinite(objective) or objective_error > objective_allowance:
                unknown_count += 1
                unknown_reasons["objective_validation_failed"] += 1
                continue
            if not trajectory_validation.valid:
                unknown_count += 1
                unknown_reasons["trajectory_validation_failed"] += 1
                continue

            feasible_count += 1
            if objective < best_objective:
                best_objective = objective
                best_record = {
                    "raw_objective": objective,
                    "full_objective": objective + _objective_offset(problem),
                    "recomputed_raw_objective": recomputed,
                    "event_assignments": [
                        asdict(item) for item in event_assignments
                    ],
                    "obstacle_assignments": [
                        asdict(item) for item in obstacle_assignments
                    ],
                    "qp_validation": qp_validation,
                    "trajectory_validation": asdict(trajectory_validation),
                }

    elapsed_ms = 1e3 * (time.perf_counter() - started)
    if visited != plan.total_qps:
        raise RuntimeError(
            f"enumeration count mismatch: planned {plan.total_qps}, visited {visited}"
        )
    if feasible_count + infeasible_count + unknown_count != visited:
        raise RuntimeError("reference leaf classifications do not cover the partition")
    if unknown_count:
        reference_status = (
            REFERENCE_FEASIBLE_UNKNOWN if feasible_count else REFERENCE_UNKNOWN
        )
    elif feasible_count:
        reference_status = REFERENCE_OPTIMAL
    else:
        reference_status = REFERENCE_INFEASIBLE

    offset = _objective_offset(problem)
    return {
        "status": reference_status,
        "semantic_scope": (
            "continuous_obstacle_validation_gate"
            if config.require_continuous_obstacles
            else "exact_sampled_time_stl_mip"
        ),
        "exhaustive_partition_visited": True,
        "all_leaves_classified": unknown_count == 0,
        "event_assignment_count": plan.event_assignments,
        "obstacle_group_count": plan.obstacle_groups,
        "obstacle_assignment_count": plan.obstacle_assignments,
        "total_qp_count": plan.total_qps,
        "visited_qp_count": visited,
        "feasible_qp_count": feasible_count,
        "infeasible_qp_count": infeasible_count,
        "unknown_qp_count": unknown_count,
        "unknown_reason_counts": dict(sorted(unknown_reasons.items())),
        "osqp_status_value_counts": dict(sorted(status_values.items())),
        "osqp_status_counts": dict(sorted(status_text.items())),
        "raw_objective": best_objective,
        "objective_offset": offset,
        "full_objective": (
            best_objective + offset if np.isfinite(best_objective) else best_objective
        ),
        "best_candidate": best_record,
        "timing_ms": {
            "setup_sum": setup_ms,
            "solve_sum": solve_ms,
            "validation_sum": validation_ms,
            "wall": elapsed_ms,
        },
    }


def _theory_config(
    problem: ReferenceProblem,
    config: ReferenceConfig,
    mode: str,
) -> TheorySolverConfig:
    maps = MapsConfig(
        rho_ladder=(1.0,),
        max_iterations=config.theory_probe_iterations,
        family_iterations=config.theory_probe_iterations,
        polish_iterations=config.theory_polish_iterations,
        eps_abs=1e-7,
        eps_rel=1e-7,
        original_tolerance=config.validation_tolerance,
    )
    lazy = mode == "lazy"
    return TheorySolverConfig(
        maps=maps,
        page_size=config.theory_page_size,
        max_nodes=config.theory_max_nodes,
        probe_iterations=config.theory_probe_iterations,
        objective_tolerance=config.objective_tolerance,
        objective_offset=_objective_offset(problem),
        relaxation_completion_attempts=64 if lazy else 0,
        relaxation_completion_polish_attempts=8 if lazy else 0,
        use_violation_branching=lazy,
        require_continuous_obstacle_validation=(
            config.require_continuous_obstacles
        ),
        leaf_polish_iterations=config.theory_polish_iterations,
    )


def _compare_solver_result(
    reference: Mapping[str, Any],
    solved: Any,
    *,
    mode: str,
    solver_config: TheorySolverConfig,
    wall_ms: float,
) -> dict[str, Any]:
    status = TheorySolveStatus(int(solved.status))
    solver_objective = float(solved.objective)
    reference_objective = float(reference["raw_objective"])
    conclusive_reference = reference["status"] in {
        REFERENCE_OPTIMAL,
        REFERENCE_INFEASIBLE,
    }
    objective_delta = (
        solver_objective - reference_objective
        if np.isfinite(solver_objective) and np.isfinite(reference_objective)
        else math.nan
    )
    allowance = solver_config.objective_tolerance * max(
        1.0,
        abs(solver_objective) if np.isfinite(solver_objective) else 1.0,
        abs(reference_objective) if np.isfinite(reference_objective) else 1.0,
    )
    objective_matches = bool(
        np.isfinite(objective_delta) and abs(objective_delta) <= allowance
    )
    solver_optimal = status in {
        TheorySolveStatus.OPTIMAL,
        TheorySolveStatus.OPTIMAL_TOLERANCE,
    }
    validation_accepted = bool(solved.validation and solved.validation.valid)

    if not conclusive_reference:
        verdict = "INCONCLUSIVE_REFERENCE"
        certificate_matches: bool | None = None
    elif reference["status"] == REFERENCE_INFEASIBLE:
        certificate_matches = status == TheorySolveStatus.INFEASIBLE
        verdict = "PASS" if certificate_matches else "FAIL"
    elif solver_optimal:
        certificate_matches = objective_matches and validation_accepted
        verdict = "PASS" if certificate_matches else "FAIL"
    elif objective_matches and validation_accepted:
        certificate_matches = False
        verdict = "MATCHING_INCUMBENT_WITHOUT_OPTIMALITY_CERTIFICATE"
    else:
        certificate_matches = False
        verdict = "INCOMPLETE_OR_MISMATCHED"

    config_record = asdict(solver_config)
    return {
        "mode": mode,
        "status": status.name,
        "raw_objective": solver_objective,
        "lower_bound": float(solved.lower_bound),
        "relative_gap": float(solved.relative_gap),
        "objective_delta_from_reference": objective_delta,
        "objective_matches_reference": objective_matches,
        "validation_accepted": validation_accepted,
        "comparison_conclusive": conclusive_reference,
        "certificate_matches_reference": certificate_matches,
        "verdict": verdict,
        "wall_ms": wall_ms,
        "solver_internal_ms": float(solved.stats.elapsed_ms),
        "stats": asdict(solved.stats),
        "config": config_record,
        "config_sha256": _fingerprint(config_record),
    }


def run_solver_comparisons(
    problem: ReferenceProblem,
    config: ReferenceConfig,
    reference: Mapping[str, Any],
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    for mode in config.solver_modes:
        solver_config = _theory_config(problem, config, mode)
        started = time.perf_counter()
        solved = solve_event_stl_miqp(problem.base, problem.task, solver_config)
        if solved.trajectory is not None:
            jax.block_until_ready(solved.trajectory.x)
        wall_ms = 1e3 * (time.perf_counter() - started)
        comparisons.append(
            _compare_solver_result(
                reference,
                solved,
                mode=mode,
                solver_config=solver_config,
                wall_ms=wall_ms,
            )
        )
    return comparisons


def build_experiment_record(
    problem: ReferenceProblem,
    config: ReferenceConfig,
) -> dict[str, Any]:
    configuration = asdict(config)
    problem_record = _problem_record(problem)
    reference = run_exhaustive_reference(problem, config)
    comparisons = run_solver_comparisons(problem, config, reference)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_provenance(),
        "environment": _environment_record(),
        "configuration": configuration,
        "configuration_sha256": _fingerprint(configuration),
        "problem": problem_record,
        "problem_sha256": _fingerprint(problem_record),
        "reference": reference,
        "solver_comparisons": comparisons,
    }


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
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
        os.replace(temporary_name, destination)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
    return destination


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Complete small-instance STL-MIP enumeration with OSQP."
    )
    parser.add_argument(
        "--scenario", choices=tuple(SCENARIO_BUILDERS), default="compact_precedence"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-combinations", type=int, default=2_000)
    parser.add_argument("--eps-abs", type=float, default=1e-8)
    parser.add_argument("--eps-rel", type=float, default=1e-8)
    parser.add_argument("--max-iterations", type=int, default=100_000)
    parser.add_argument("--validation-tolerance", type=float, default=1e-5)
    parser.add_argument("--objective-tolerance", type=float, default=2e-5)
    parser.add_argument(
        "--continuous-obstacles",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use the continuous validation gate; rejected QP optima remain unknown.",
    )
    parser.add_argument(
        "--solver-modes",
        nargs="*",
        choices=("lazy", "eager"),
        default=("lazy", "eager"),
        help="Optional exact-solver comparisons; pass the flag with no values to skip.",
    )
    parser.add_argument("--theory-page-size", type=int, default=8)
    parser.add_argument("--theory-max-nodes", type=int, default=5_000)
    parser.add_argument("--theory-probe-iterations", type=int, default=500)
    parser.add_argument("--theory-polish-iterations", type=int, default=2_000)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = ReferenceConfig(
        max_combinations=args.max_combinations,
        eps_abs=args.eps_abs,
        eps_rel=args.eps_rel,
        max_iterations=args.max_iterations,
        validation_tolerance=args.validation_tolerance,
        objective_tolerance=args.objective_tolerance,
        require_continuous_obstacles=args.continuous_obstacles,
        solver_modes=tuple(args.solver_modes),
        theory_page_size=args.theory_page_size,
        theory_max_nodes=args.theory_max_nodes,
        theory_probe_iterations=args.theory_probe_iterations,
        theory_polish_iterations=args.theory_polish_iterations,
    )
    problem = SCENARIO_BUILDERS[args.scenario]()
    try:
        record = build_experiment_record(problem, config)
    except EnumerationLimitExceeded as error:
        print(f"refusing partial enumeration: {error}", file=sys.stderr)
        return 2
    output = atomic_write_json(args.output, record)
    reference = record["reference"]
    print(
        f"wrote {output}: status={reference['status']} "
        f"qps={reference['visited_qp_count']} "
        f"unknown={reference['unknown_qp_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
