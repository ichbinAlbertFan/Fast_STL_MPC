"""Work Order #1 / B3.1 — exact STL root bound diagnostic (P0b).

Compares root relaxation bounds with additive (cost-partitioned) bounds under
three weight schemes for every event group. Uses FP64 verified bounds only
(A2.4). Does NOT modify any file under ``primal_dual_ilqr/`` (B0.2).
"""

from __future__ import annotations

import argparse
import collections
import csv
import itertools
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace as dataclass_replace
from datetime import date
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import numpy as np

from experiments.exact_stl_benchmark_worker import (
    _build_problem,
    _full_bound,
    _load_runtime,
    parse_args,
)

from primal_dual_ilqr.maps_rss import BaseQP, MapsStatus
from primal_dual_ilqr.stl_event_graph import (
    EventAssignment,
    EventGraphTask,
    PreparedWitnessRows,
    TemporalEvent,
    WitnessNodeSelection,
    WitnessProbeBasis,
    compile_witness_probe_basis,
    normalize_witness_state_selection,
    prepare_witness_rows,
)
from primal_dual_ilqr.stl_theory import (
    EventDomainModel,
    PartialAssignment,
    build_event_domain_model,
    propagate_domains,
    restrict_initial_obstacle_domains,
    restrict_reachable_domains,
    root_assignment,
)
from primal_dual_ilqr.stl_theory_solver import (
    TheorySolverConfig,
    _ProbeEvaluation,
    _ProbeRuntime,
    _TimingAccumulator,
    _valid_lower_bound,
)


EPS_W = 0.02

DETAIL_COLUMNS = [
    "scene", "horizon", "seed", "variant", "group_index", "option_count",
    "root_bound_raw", "lanes_valid", "lanes_invalid", "lanes_substituted",
    "lanes_converged", "lanes_max_iter", "lanes_other_status",
    "group_min_bound_raw", "group_offset_share",
    "variant_build_s", "variant_solve_s",
]

SUMMARY_COLUMNS = [
    "scene", "horizon", "seed",
    "L_root_full", "L_max_full",
    "L_add_uniform", "L_add_window", "L_add_transition",
    "U",
    "rho_A_uniform", "rho_A_window", "rho_A_transition",
    "total_root_preprocessing_s",
]


def _bits(mask: int) -> list[int]:
    result: list[int] = []
    bit = 0
    while mask:
        if mask & 1:
            result.append(bit)
        mask >>= 1
        bit += 1
    return result


def _event_group_count(model: EventDomainModel) -> int:
    return model.event_group_count


def _event_by_name(task: EventGraphTask) -> dict[str, TemporalEvent]:
    return {e.name: e for e in task.events}


def _root_allowed_witness_range(
    model: EventDomainModel,
    root_state: PartialAssignment,
) -> list[tuple[int, int]]:
    """[(wmin, wmax) for each event group]"""
    ranges: list[tuple[int, int]] = []
    G = _event_group_count(model)
    for g in range(G):
        mask = root_state.allowed_masks[g]
        witnesses = [
            model.options[g][b].witness
            for b in _bits(mask)
        ]
        if not witnesses:
            ranges.append((0, 0))
        else:
            ranges.append((min(witnesses), max(witnesses)))
    return ranges


def _build_weight_scheme(
    scheme: str,
    G: int,
    T: int,
    ranges: list[tuple[int, int]],
    dwell_by_group: list[int],
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (w_x: (G, T+1), w_u: (G, T)) with sum_g w[g,t] == 1."""
    w_x = np.empty((G, T + 1), dtype=np.float64)
    w_u = np.empty((G, T), dtype=np.float64)

    if scheme == "uniform":
        w_x[:, :] = 1.0 / G
        w_u[:, :] = 1.0 / G
        return w_x, w_u

    windows: list[tuple[int, int, int]] = []
    for g in range(G):
        wmin, wmax = ranges[g]
        dwell = dwell_by_group[g]
        windows.append((wmin, wmax + dwell, g))

    if scheme == "window":
        for stage in range(T + 1):
            s = np.array(
                [1.0 if windows[g][0] <= stage <= windows[g][1] else 0.0 for g in range(G)],
                dtype=np.float64,
            )
            denom = np.sum(s + eps)
            w_x[:, stage] = (s + eps) / denom
        for stage in range(T):
            s = np.array(
                [1.0 if windows[g][0] <= stage <= windows[g][1] else 0.0 for g in range(G)],
                dtype=np.float64,
            )
            denom = np.sum(s + eps)
            w_u[:, stage] = (s + eps) / denom
        return w_x, w_u

    if scheme == "transition":
        for stage in range(T + 1):
            s = np.array(
                [1.0 if windows[g][0] <= stage <= windows[g][1] else 0.0 for g in range(G)],
                dtype=np.float64,
            )
            denom = np.sum(s + eps)
            w_x[:, stage] = (s + eps) / denom

        sorted_indices = sorted(range(G), key=lambda g: ranges[g][0])
        sorted_ends = [windows[g][1] for g in sorted_indices]
        sorted_starts = [windows[g][0] for g in sorted_indices]

        for stage in range(T):
            s = np.zeros(G, dtype=np.float64)
            for i, g in enumerate(sorted_indices):
                if sorted_starts[i] <= stage <= sorted_ends[i]:
                    s[g] = 1.0
            for i in range(len(sorted_indices) - 1):
                a = sorted_indices[i]
                b = sorted_indices[i + 1]
                end_a = sorted_ends[i]
                start_b = sorted_starts[i + 1]
                if end_a < stage < start_b:
                    s[a] = 0.5
                    s[b] = 0.5
            denom = np.sum(s + eps)
            w_u[:, stage] = (s + eps) / denom
        return w_x, w_u

    raise ValueError(f"unknown scheme: {scheme}")


def _compute_offset_share(
    w_x_group: np.ndarray,
    base_Q: np.ndarray,
    goal: np.ndarray,
) -> float:
    per_stage = 0.5 * np.einsum("i,tij,j->t", goal, base_Q, goal)
    return float(np.dot(w_x_group, per_stage))


def _partition_base(
    base: BaseQP,
    w_x: np.ndarray,
    w_u: np.ndarray,
) -> BaseQP:
    """Scale Q, q, R, r by per-stage weights. A, B, c, M unchanged."""
    w_x_j = jax.numpy.asarray(w_x, dtype=base.Q.dtype)
    w_u_j = jax.numpy.asarray(w_u, dtype=base.R.dtype)
    M_scaled = base.M * w_u_j[:, None, None]
    return dataclass_replace(
        base,
        Q=base.Q * w_x_j[:, None, None],
        q=base.q * w_x_j[:, None],
        R=base.R * w_u_j[:, None, None],
        r=base.r * w_u_j[:, None],
        M=M_scaled,
    )


def _git_revision() -> str | None:
    try:
        result = subprocess.run(
            ("git", "rev-parse", "HEAD"),
            capture_output=True,
            timeout=5.0,
            text=True,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _build_root_selections(
    task: EventGraphTask,
    prepared_rows: PreparedWitnessRows,
    model: EventDomainModel,
    root_state: PartialAssignment,
    deviations: list[str] | None = None,
) -> tuple[WitnessNodeSelection, list[tuple[int, int, int, WitnessNodeSelection]]]:
    """Returns (root_selection, [(g, o, probe_id, selection), ...]).

    Precedence-infeasible options are excluded from the lane list. Every
    exclusion is recorded in ``deviations`` (if provided): dropping an option
    silently would make ``min`` over the remaining lanes an overestimate.
    Excluded options must be accounted for separately (see run_diagnostic).
    """
    root_sel = normalize_witness_state_selection(
        task, prepared_rows, model, root_state, probe_id=0,
    )
    G = _event_group_count(model)
    opt_entries: list[tuple[int, int, int, WitnessNodeSelection]] = []
    probe_id = 0
    for g in range(G):
        mask = root_state.allowed_masks[g]
        for o in _bits(mask):
            probe_id += 1
            new_masks = list(root_state.allowed_masks)
            new_masks[g] = 1 << o
            try:
                sel = normalize_witness_state_selection(
                    task,
                    prepared_rows,
                    model,
                    PartialAssignment(allowed_masks=tuple(new_masks)),
                    probe_id=probe_id,
                )
                opt_entries.append((g, o, probe_id, sel))
            except ValueError:
                message = (
                    f"option (g={g}, o={o}) is precedence-infeasible; "
                    f"excluded from lanes (must be priced into group min)"
                )
                if deviations is not None:
                    deviations.append(message)
                else:
                    print(f"warning: {message}")
                continue
    return root_sel, opt_entries


def run_diagnostic(
    scene: str,
    T: int,
    seed: int,
    schemes: list[str],
    probe_iterations: int,
    eps_w: float,
    incumbent_U: float | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    deviations: list[str] = []

    worker_argv = [
        "--output-json", "/dev/null",
        "--suite-id", "p0b",
        "--job-id", f"p0b-{scene}-t{T}-s{seed}",
        "--requested-backend", "cpu",
        "--timing-mode", "warm",
        "--repetitions", "1",
        "--scene", scene,
        "--T", str(T),
        "--seed", str(seed),
        "--page-size", "16",
        "--frontier-wave-size", "16",
        "--device-batch-size", "16",
        "--child-admission-budget", "4",
        "--prepared-node-rows",
        "--deterministic-bound-ordering",
        "--record-anytime-trace",
        "--anytime-trace-max-points", "256",
        "--record-proof-trace",
        "--proof-trace-max-points", "8192",
        "--mixed-precision-probes",
        "--no-mixed-precision-polish",
        "--max-nodes", "64",
        "--probe-iterations", str(probe_iterations),
        "--lookahead-groups", "1",
        "--objective-tolerance", "0.001",
        "--primal-heuristic-attempts", "4",
        "--primal-heuristic-candidates", "64",
        "--accept-validated-max-iter-primals",
        "--route-primal-rescue-lanes", "0",
        "--relaxation-completions", "64",
        "--completion-polishes", "8",
        "--completion-max-unresolved-events", "0",
        "--violation-branching",
        "--polish-iterations", "900",
        "--leaf-polish-iterations", "900",
    ]
    args = parse_args(worker_argv)
    runtime = _load_runtime("cpu")
    task, base, solver_config, _, objective_offset, _ = _build_problem(args, runtime)

    solver_config = dataclass_replace(solver_config, mixed_precision_probes=False)

    goal_value = runtime.numpy.asarray(
        np.asarray(task.position_indices), dtype=runtime.numpy.float64
    )
    scenes_mod = __import__(
        "experiments.maps_rss_complex", fromlist=["SCENE_BUILDERS"]
    )
    _, _, goal, _, _ = scenes_mod.SCENE_BUILDERS[scene](T, seed)
    goal_np = np.asarray(goal, dtype=np.float64)

    pipeline_started = time.perf_counter()
    model = build_event_domain_model(task, base=base)
    root_state = restrict_initial_obstacle_domains(
        model,
        task,
        root_assignment(model),
        np.asarray(jax.device_get(base.c[0]), dtype=np.float64),
    )
    root_state = restrict_reachable_domains(model, task, root_state, base)
    root = propagate_domains(model, root_state)
    if root.conflict:
        deviations.append("root domain conflict (infeasible)")
        return {"error": "root_conflict", "deviations": deviations}

    basis = compile_witness_probe_basis(base, task)
    prepared_rows = prepare_witness_rows(basis, model)

    root_sel, opt_entries = _build_root_selections(
        task, prepared_rows, model, root.state, deviations,
    )
    pipeline_seconds = time.perf_counter() - pipeline_started

    G = _event_group_count(model)
    events = _event_by_name(task)
    event_order_dict = {name: idx for idx, name in enumerate(model.event_order)}
    dwell_by_group = [
        events[model.event_order[g]].dwell
        for g in range(G)
    ]
    witness_ranges = _root_allowed_witness_range(model, root.state)

    root_selection = root_sel
    option_tags: list[tuple[int, int]] = [(g, o) for g, o, _, _ in opt_entries]

    full_selections = tuple([root_selection] + [sel for _, _, _, sel in opt_entries])

    def _solve_with_tags(
        runtime: _ProbeRuntime,
        selections: tuple[WitnessNodeSelection, ...],
        tags: list[tuple[int, int]],
    ) -> tuple[
        float | None,
        str,
        list[tuple[int, int, float | None, str]],
        float,
    ]:
        """Solve and return (root_lb_raw, root_status, [(g, o, lb, status), ...], solve_s).

        ``status`` is one of "converged", "max_iter", "other" and is recorded
        per lane so that loose-bound lanes (MAX_ITER) are visible in the CSV.
        """
        t0 = time.perf_counter()
        evals, _ = runtime.solve_prepared(selections)
        solve_s = time.perf_counter() - t0

        def _category(ev: _ProbeEvaluation) -> str:
            if ev.status == MapsStatus.QP_CONVERGED:
                return "converged"
            if ev.status == MapsStatus.MAX_ITER:
                return "max_iter"
            return "other"

        root_valid = _valid_lower_bound(evals[0])
        root_status = _category(evals[0])
        lane_results: list[tuple[int, int, float | None, str]] = []
        for i, (g, o) in enumerate(tags):
            try:
                ev = evals[1 + i]
            except IndexError:
                lane_results.append((g, o, None, "other"))
            else:
                lane_results.append(
                    (g, o, _valid_lower_bound(ev), _category(ev))
                )
        return root_valid, root_status, lane_results, solve_s

    def _status_counts(
        lane_results: list[tuple[int, int, float | None, str]],
    ) -> dict[str, int]:
        counts = {"converged": 0, "max_iter": 0, "other": 0}
        for _, _, _, status in lane_results:
            counts[status] += 1
        return counts

    t_full_build_start = time.perf_counter()
    full_counters: dict[str, int] = collections.defaultdict(int)
    full_timings = _TimingAccumulator()
    full_runtime = _ProbeRuntime(
        base, task, basis, solver_config,
        full_counters, full_timings,
        prepared_rows=prepared_rows,
    )
    full_build_s = time.perf_counter() - t_full_build_start
    full_root_lb, full_root_status, full_lanes, full_solve_s = _solve_with_tags(
        full_runtime, full_selections, option_tags,
    )

    if full_root_lb is None:
        deviations.append("full objective root lane has no valid lower bound")

    detail_rows: list[dict[str, Any]] = []

    def _root_row(
        variant_name: str,
        root_bound_raw: float | None,
        build_s: float,
        solve_s: float,
        root_status: str = "other",
        offset_share: float | None = None,
    ) -> dict[str, Any]:
        status_counts = {"converged": 0, "max_iter": 0, "other": 0}
        status_counts[root_status] = 1
        return {
            "scene": scene, "horizon": T, "seed": seed,
            "variant": variant_name, "group_index": -1,
            "option_count": 0,
            "root_bound_raw": root_bound_raw,
            "lanes_valid": 0, "lanes_invalid": 0, "lanes_substituted": 0,
            "lanes_converged": status_counts["converged"],
            "lanes_max_iter": status_counts["max_iter"],
            "lanes_other_status": status_counts["other"],
            "group_min_bound_raw": None,
            "group_offset_share": offset_share,
            "variant_build_s": build_s, "variant_solve_s": solve_s,
        }

    full_group_bounds: dict[int, list[tuple[int, float | None, str]]] = {
        g: [] for g in range(G)
    }
    for g, o, lb, lane_status in full_lanes:
        full_group_bounds.setdefault(g, []).append((o, lb, lane_status))

    full_root_bound_raw = full_root_lb
    detail_rows.append(
        _root_row("full", full_root_bound_raw, full_build_s, full_solve_s,
                  root_status=full_root_status)
    )

    group_min_full: dict[int, float] = {}
    for g in range(G):
        options = full_group_bounds.get(g, [])
        group_status = _status_counts(
            [(g, o, lb, s) for o, lb, s in options]
        )
        invalid_count = sum(1 for _, lb, _ in options if lb is None)
        valid_vals = [lb for _, lb, _ in options if lb is not None]
        substituted_count = 0
        # A2.4: substitute EVERY invalid lane with the variant root bound;
        # never drop a lane (min over a subset would overestimate).
        for _, lb, _ in options:
            if lb is None:
                if full_root_lb is not None:
                    valid_vals.append(full_root_lb)
                    substituted_count += 1
                else:
                    deviations.append(
                        f"full variant group {g}: option lane invalid and "
                        f"root bound also invalid"
                    )
        if not valid_vals:
            valid_vals = [-math.inf]
            deviations.append(
                f"full variant group {g}: no valid option bounds and root bound invalid"
            )
        group_min = float(min(valid_vals))
        group_min_full[g] = group_min
        valid_lane_count = len(options) - invalid_count
        detail_rows.append({
            "scene": scene, "horizon": T, "seed": seed,
            "variant": "full", "group_index": g,
            "option_count": len(options),
            "root_bound_raw": full_root_bound_raw,
            "lanes_valid": valid_lane_count,
            "lanes_invalid": invalid_count,
            "lanes_substituted": substituted_count,
            "lanes_converged": group_status["converged"],
            "lanes_max_iter": group_status["max_iter"],
            "lanes_other_status": group_status["other"],
            "group_min_bound_raw": group_min,
            "group_offset_share": 0.0,
            "variant_build_s": full_build_s,
            "variant_solve_s": full_solve_s,
        })

    L_root_full = (
        full_root_bound_raw + objective_offset
        if full_root_bound_raw is not None
        else float("nan")
    )
    L_max_full = (
        max(group_min_full.values()) + objective_offset
        if group_min_full
        else float("nan")
    )

    L_add_by_scheme: dict[str, float] = {}
    weight_data: dict[str, dict[str, Any]] = {}

    for scheme in schemes:
        w_x, w_u = _build_weight_scheme(
            scheme, G, T, witness_ranges, dwell_by_group, eps_w,
        )
        offset_shares = np.zeros(G, dtype=np.float64)
        for g in range(G):
            offset_shares[g] = _compute_offset_share(
                w_x[g], np.asarray(base.Q), goal_np,
            )
        weight_data[scheme] = {
            "w_x": w_x.tolist(),
            "w_u": w_u.tolist(),
            "offset_shares": offset_shares.tolist(),
            "floor": eps_w,
            "G": G,
            "T": T,
            "objective_offset": float(objective_offset),
        }
        scheme_L_add = 0.0
        for g in range(G):
            base_g = _partition_base(base, w_x[g], w_u[g])
            offset_g = _compute_offset_share(w_x[g], np.asarray(base.Q), goal_np)

            t_build = time.perf_counter()
            counters_g: dict[str, int] = collections.defaultdict(int)
            timings_g = _TimingAccumulator()
            runtime_g = _ProbeRuntime(
                base_g, task, basis, solver_config,
                counters_g, timings_g,
                prepared_rows=prepared_rows,
            )
            build_s = time.perf_counter() - t_build

            g_entries = [
                (go, gp, gs, sel) for go, gp, gs, sel in opt_entries if go == g
            ]
            g_tags = [(go, gp) for go, gp, _, _ in g_entries]
            selections_g = tuple([root_selection] + [sel for _, _, _, sel in g_entries])
            root_lb_g, root_status_g, g_lanes, solve_s = _solve_with_tags(
                runtime_g, selections_g, g_tags,
            )

            variant_name = f"{scheme}:g={g}"
            option_count = len(g_lanes)
            lane_status = _status_counts(g_lanes)
            invalid_count = sum(1 for lb in g_lanes if lb[2] is None)
            substituted_count = 0
            valid_lbs: list[float] = [lb[2] for lb in g_lanes if lb[2] is not None]
            # A2.4: substitute EVERY invalid lane with the variant's root bound
            for _, _, lb, _ in g_lanes:
                if lb is None:
                    if root_lb_g is not None:
                        valid_lbs.append(root_lb_g)
                        substituted_count += 1
                    else:
                        deviations.append(
                            f"variant {variant_name}: option invalid and "
                            f"root bound also invalid"
                        )

            if not valid_lbs:
                deviations.append(
                    f"variant {variant_name}: no valid option bounds"
                )
                group_min_g = float("nan")
            else:
                group_min_g = float(min(valid_lbs))

            detail_rows.append(_root_row(
                variant_name, root_lb_g, build_s, solve_s,
                root_status=root_status_g,
            ))
            detail_rows.append({
                "scene": scene, "horizon": T, "seed": seed,
                "variant": variant_name, "group_index": g,
                "option_count": option_count,
                "root_bound_raw": root_lb_g,
                "lanes_valid": option_count - invalid_count,
                "lanes_invalid": invalid_count,
                "lanes_substituted": substituted_count,
                "lanes_converged": lane_status["converged"],
                "lanes_max_iter": lane_status["max_iter"],
                "lanes_other_status": lane_status["other"],
                "group_min_bound_raw": group_min_g,
                "group_offset_share": offset_g,
                "variant_build_s": build_s,
                "variant_solve_s": solve_s,
            })

            if math.isfinite(group_min_g):
                scheme_L_add += group_min_g + offset_g

        L_add_by_scheme[scheme] = scheme_L_add

    incumbent = (
        incumbent_U
        if incumbent_U is not None
        else float("nan")
    )

    def _rho(l_add: float) -> float:
        if not math.isfinite(L_root_full) or not math.isfinite(incumbent):
            return float("nan")
        denom = incumbent - L_root_full
        if denom <= 0:
            return 0.0
        return (l_add - L_root_full) / denom

    summary = {
        "scene": scene, "horizon": T, "seed": seed,
        "L_root_full": L_root_full,
        "L_max_full": L_max_full,
        "L_add_uniform": L_add_by_scheme.get("uniform", float("nan")),
        "L_add_window": L_add_by_scheme.get("window", float("nan")),
        "L_add_transition": L_add_by_scheme.get("transition", float("nan")),
        "U": incumbent,
        "rho_A_uniform": _rho(L_add_by_scheme.get("uniform", float("nan"))),
        "rho_A_window": _rho(L_add_by_scheme.get("window", float("nan"))),
        "rho_A_transition": _rho(L_add_by_scheme.get("transition", float("nan"))),
        "total_root_preprocessing_s": pipeline_seconds,
    }

    return {
        "detail_rows": detail_rows,
        "summary": summary,
        "objective_offset": objective_offset,
        "solver_config": dataclass_replace(solver_config, mixed_precision_probes=False),
        "git_revision": _git_revision(),
        "deviations": deviations,
        "total_seconds": time.perf_counter() - started,
        "weight_data": weight_data,
    }


def _p0a_json_path(scene: str, T: int, seed: int) -> Path:
    return Path(
        f"example_outputs/exact_stl_diagnostics/{scene}_T{T}_seed{seed}.json"
    )


def _incumbent_from_p0a(path: Path) -> float | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records") if isinstance(payload, dict) else [payload]
    if records and isinstance(records, list):
        record = records[0]
    elif isinstance(records, dict):
        record = records
    else:
        return None
    full_upper = record.get("objective_upper_bound")
    if full_upper is not None and full_upper == full_upper:
        return float(full_upper)
    raw = record.get("raw_objective_upper_bound", 0)
    offset = record.get("objective_offset", 0)
    return float(raw) + float(offset)


def write_detail_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in DETAIL_COLUMNS})


def write_summary_csv(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerow({c: summary.get(c, "") for c in SUMMARY_COLUMNS})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Exact STL root bound diagnostic (P0b)"
    )
    parser.add_argument("--scene", required=True)
    parser.add_argument("--T", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--floor", type=float, default=EPS_W)
    parser.add_argument(
        "--schemes",
        default="uniform,window,transition",
        help="comma-separated scheme names",
    )
    parser.add_argument("--probe-iterations", type=int, default=80)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--output-summary-csv", type=Path, default=None)
    parser.add_argument(
        "--p0a-json",
        type=Path,
        default=None,
        help="path to matching P0a benchmark JSON for incumbent U",
    )
    args = parser.parse_args(argv)

    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    eps_w = float(args.floor)

    p0a_path = (
        args.p0a_json
        if args.p0a_json
        else _p0a_json_path(args.scene, args.T, args.seed)
    )
    incumbent_U = _incumbent_from_p0a(p0a_path)
    if incumbent_U is None:
        print(f"warning: could not read incumbent from {p0a_path}")

    result = run_diagnostic(
        scene=args.scene,
        T=args.T,
        seed=args.seed,
        schemes=schemes,
        probe_iterations=args.probe_iterations,
        eps_w=eps_w,
        incumbent_U=incumbent_U,
    )

    if "error" in result:
        print(f"FATAL: {result['error']}")
        for d in result.get("deviations", []):
            print(f"  deviation: {d}")
        return 1

    detail_csv = (
        args.output_csv
        or Path(
            "example_outputs/exact_stl_diagnostics/"
            f"p0b_root_bound_table_{date.today().isoformat()}.csv"
        )
    )
    write_detail_csv(result["detail_rows"], detail_csv)
    print(f"detail csv: {detail_csv} ({len(result['detail_rows'])} rows)")

    summary_csv = (
        args.output_summary_csv
        or Path(
            "example_outputs/exact_stl_diagnostics/"
            f"p0b_summary_{date.today().isoformat()}.csv"
        )
    )
    write_summary_csv(result["summary"], summary_csv)
    print(f"summary csv: {summary_csv}")

    payload = {
        "scene": args.scene,
        "horizon": args.T,
        "seed": args.seed,
        "schemes": schemes,
        "eps_w": eps_w,
        "objective_offset": result["objective_offset"],
        "summary": result["summary"],
        "detail_row_count": len(result["detail_rows"]),
        "git_revision": result["git_revision"],
        "deviations": result["deviations"],
        "total_seconds": result["total_seconds"],
    }
    p = args.output_json
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    print(f"json: {p}")

    for d in result["deviations"]:
        print(f"deviation: {d}")

    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
