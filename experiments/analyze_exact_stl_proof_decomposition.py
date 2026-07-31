"""Work Order #1 / B2.2 — gap decomposition from exact STL proof traces.

Reads one or more exact-stl-benchmark-worker JSON records (the ``--record-proof-trace``
artifacts from B2.1) and emits:

* a CSV with one row per proof-trace wave per scene, and
* a per-scene decomposition summary printed to stdout.

This script is additive only (Work Order #1, B0.2). It does not import or modify
anything under ``primal_dual_ilqr/`` beyond reading the worker's public JSON
artifact fields. Bound/objective conventions follow ``A2.1`` of the work order:
``full = raw + objective_offset``.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from datetime import date
from pathlib import Path
from typing import Any, Mapping


CSV_COLUMNS = [
    "scene",
    "horizon",
    "seed",
    "frontier_wave",
    "lower_bound_source",
    "full_lower_bound",
    "deferred_children",
    "bound_prunes_delta",
    "strong_bound_probes_delta",
    "strong_bound_prunes_delta",
    "zero_partition_lift_branches",
    "nodes_processed",
    "frontier_size",
]


def _get(record: Mapping[str, Any], key: str, default: Any = None) -> Any:
    value = record.get(key)
    return default if value is None else value


def _full_objective_upper(record: Mapping[str, Any]) -> float:
    """Incumbent ``U`` in the full convention (A2.1).

    The work order names the fallback ``result.objective + proof_trace.objective_offset``.
    In the serialized record ``result.objective`` is emitted as
    ``raw_objective_upper_bound`` and the full value as ``objective_upper_bound``
    (``_full_bound`` adds ``objective_offset``). Use the computed full value when
    finite, otherwise reconstruct from the raw upper bound and offset.
    """
    full_upper = record.get("objective_upper_bound")
    if isinstance(full_upper, (int, float)) and full_upper == full_upper:
        return float(full_upper)
    raw = record.get("raw_objective_upper_bound")
    offset = record.get("objective_offset")
    if raw is None or offset is None:
        return float("inf")
    return float(raw) + float(offset)


def _full_objective_lower(record: Mapping[str, Any]) -> float:
    full_lower = record.get("objective_lower_bound")
    if isinstance(full_lower, (int, float)) and full_lower == full_lower:
        return float(full_lower)
    raw = record.get("raw_objective_lower_bound")
    offset = record.get("objective_offset")
    if raw is None or offset is None:
        return float("-inf")
    return float(raw) + float(offset)


def _relative_gap(upper: float, lower: float) -> float:
    if not (upper == upper and lower == lower):
        return float("nan")
    if upper == 0.0:
        return 0.0 if lower == 0.0 else float("inf")
    return (upper - lower) / abs(upper)


def wave_rows(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    scene = str(record["scene"])
    horizon = int(record["horizon"])
    seed = int(record["seed"])
    proof_trace = record.get("proof_trace") or {}
    waves = proof_trace.get("waves") or []
    rows: list[dict[str, Any]] = []
    for point in waves:
        rows.append(
            {
                "scene": scene,
                "horizon": horizon,
                "seed": seed,
                "frontier_wave": int(point["frontier_wave"]),
                "lower_bound_source": str(point.get("lower_bound_source", "")),
                "full_lower_bound": float(point.get("full_lower_bound", float("nan"))),
                "deferred_children": int(point.get("deferred_children", 0)),
                "bound_prunes_delta": int(point.get("bound_prunes_delta", 0)),
                "strong_bound_probes_delta": int(
                    point.get("strong_bound_probes_delta", 0)
                ),
                "strong_bound_prunes_delta": int(
                    point.get("strong_bound_prunes_delta", 0)
                ),
                "zero_partition_lift_branches": int(
                    point.get("zero_partition_lift_branches", 0)
                ),
                "nodes_processed": int(point.get("nodes_processed", 0)),
                "frontier_size": int(point.get("frontier_size", 0)),
            }
        )
    return rows


def _pruning_branch_stats(record: Mapping[str, Any]) -> dict[str, Any]:
    proof_trace = record.get("proof_trace") or {}
    branches = proof_trace.get("branches") or []
    pruning = [b for b in branches if int(b.get("child_bound_prunes", 0)) > 0]
    if not pruning:
        return {
            "count": 0,
            "depth": {"min": None, "median": None, "max": None},
            "unresolved_event_groups": {"min": None, "median": None, "max": None},
            "remaining_options": {"min": None, "median": None, "max": None},
        }

    def triple(name: str) -> dict[str, Any]:
        values = [int(b.get(name, 0)) for b in pruning]
        return {
            "min": min(values),
            "median": statistics.median(values),
            "max": max(values),
        }

    return {
        "count": len(pruning),
        "depth": triple("depth"),
        "unresolved_event_groups": triple("unresolved_event_groups"),
        "remaining_options": triple("remaining_options"),
    }


def _lower_bound_source_transitions(
    record: Mapping[str, Any],
) -> list[dict[str, Any]]:
    proof_trace = record.get("proof_trace") or {}
    waves = proof_trace.get("waves") or []
    transitions: list[dict[str, Any]] = []
    previous: str | None = None
    for point in waves:
        source = str(point.get("lower_bound_source", ""))
        if previous is not None and source != previous:
            transitions.append(
                {
                    "frontier_wave": int(point.get("frontier_wave", 0)),
                    "from": previous,
                    "to": source,
                }
            )
        previous = source
    return transitions


def scene_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    rows = wave_rows(record)
    proof_trace = record.get("proof_trace") or {}
    if rows:
        final_wave_lower = rows[-1]["full_lower_bound"]
    else:
        final_wave_lower = float("nan")
    upper = _full_objective_upper(record)
    record_lower = _full_objective_lower(record)
    lower = (
        final_wave_lower
        if final_wave_lower == final_wave_lower
        else record_lower
    )
    total_bound_prunes = sum(row["bound_prunes_delta"] for row in rows)
    total_strong_prunes = sum(row["strong_bound_prunes_delta"] for row in rows)
    total_strong_probes = sum(row["strong_bound_probes_delta"] for row in rows)
    total_zero_partition_lifts = sum(
        row["zero_partition_lift_branches"] for row in rows
    )
    return {
        "scene": str(record["scene"]),
        "horizon": int(record["horizon"]),
        "seed": int(record["seed"]),
        "status": str(record.get("status", "")),
        "validation_accepted": bool(record.get("validation_accepted", False)),
        "solver_config_sha256": str(record.get("solver_config_sha256", "")),
        "wave_count": len(rows),
        "total_bound_prunes": total_bound_prunes,
        "total_strong_bound_prunes": total_strong_prunes,
        "non_strong_bound_prunes": total_bound_prunes - total_strong_prunes,
        "total_strong_bound_probes": total_strong_probes,
        "total_zero_partition_lift_branches": total_zero_partition_lifts,
        "lower_bound_source_transitions": _lower_bound_source_transitions(record),
        "final_full_lower_bound": final_wave_lower,
        "incumbent_U": upper,
        "gap_absolute": (upper - lower) if upper == upper and lower == lower else float("nan"),
        "gap_relative": _relative_gap(upper, lower),
        "objective_offset": float(record.get("objective_offset", 0.0)),
        "proof_trace_objective_offset": float(
            proof_trace.get("objective_offset", record.get("objective_offset", 0.0))
        ),
        "pruning_branch_stats": _pruning_branch_stats(record),
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in CSV_COLUMNS})


def format_summary(summary: Mapping[str, Any]) -> str:
    stats = summary["pruning_branch_stats"]

    def fmt_triple(triple: Mapping[str, Any]) -> str:
        return (
            f"min={triple['min']} median={triple['median']} max={triple['max']}"
        )

    transitions = summary["lower_bound_source_transitions"]
    transition_lines = "\n".join(
        f"      wave={t['frontier_wave']}: {t['from']} -> {t['to']}"
        for t in transitions
    ) or "      (no transitions)"
    return (
        f"scene={summary['scene']} T={summary['horizon']} seed={summary['seed']}\n"
        f"    status={summary['status']} validation_accepted={summary['validation_accepted']}\n"
        f"    solver_config_sha256={summary['solver_config_sha256']}\n"
        f"    waves={summary['wave_count']}\n"
        f"    total_bound_prunes={summary['total_bound_prunes']}\n"
        f"    total_strong_bound_prunes={summary['total_strong_bound_prunes']}\n"
        f"    non_strong_bound_prunes={summary['non_strong_bound_prunes']}\n"
        f"    total_strong_bound_probes={summary['total_strong_bound_probes']}\n"
        f"    total_zero_partition_lift_branches={summary['total_zero_partition_lift_branches']}\n"
        f"    final_full_lower_bound={summary['final_full_lower_bound']}\n"
        f"    incumbent_U={summary['incumbent_U']}\n"
        f"    gap_absolute={summary['gap_absolute']}\n"
        f"    gap_relative={summary['gap_relative']}\n"
        f"    lower_bound_source_transitions:\n{transition_lines}\n"
        f"    pruning_branch_stats (child_bound_prunes>0): count={stats['count']}\n"
        f"      depth {fmt_triple(stats['depth'])}\n"
        f"      unresolved_event_groups {fmt_triple(stats['unresolved_event_groups'])}\n"
        f"      remaining_options {fmt_triple(stats['remaining_options'])}\n"
    )


def default_output_path() -> Path:
    return Path(
        "example_outputs/exact_stl_diagnostics/"
        f"p0a_gap_decomposition_{date.today().isoformat()}.csv"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Decompose the exact STL optimality gap from proof traces"
    )
    parser.add_argument("json_paths", nargs="+", type=Path)
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args(argv)

    output_csv = args.output_csv or default_output_path()

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for path in args.json_paths:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        records = payload.get("records") if isinstance(payload, dict) else payload
        if records is None:
            records = [payload]
        for record in records:
            all_rows.extend(wave_rows(record))
            summaries.append(scene_summary(record))

    write_csv(all_rows, output_csv)
    print(f"csv: {output_csv}")
    print(f"rows: {len(all_rows)}")
    for summary in summaries:
        print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
