from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any, Mapping, Sequence

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "exact-stl-matplotlib-cache"),
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ANALYSIS_SCHEMA_VERSION = "exact-stl-publication-analysis-v1"
VARIANTS = (
    "lazy",
    "eager",
    "no-strong-branch",
    "no-violation",
    "no-route-screen",
)
ABLATIONS = VARIANTS[1:]
BACKENDS = ("cpu", "cuda")
TIMING_MODES = ("cold", "warm")


class PlotDataError(ValueError):
    """Raised when aggregate CSVs cannot support an honest diagnostic plot."""


@dataclass(frozen=True)
class StudyTables:
    runs: tuple[Mapping[str, Any], ...]
    scaling: tuple[Mapping[str, Any], ...]
    ablations: tuple[Mapping[str, Any], ...]
    backends: tuple[Mapping[str, Any], ...]


RUN_FIELDS = (
    "variant",
    "scene",
    "horizon",
    "seed",
    "backend",
    "timing_mode",
    "repetition",
    "page_size",
    "max_nodes",
    "probe_iterations",
    "solved",
    "validation_accepted",
    "wall_solver_seconds",
    "relative_gap",
)
SCALING_FIELDS = (
    "variant",
    "scene",
    "horizon",
    "backend",
    "timing_mode",
    "page_size",
    "max_nodes",
    "probe_iterations",
    "runs",
    "solved_rate",
    "incumbent_rate",
    "wall_median_seconds",
    "wall_p95_seconds",
)
ABLATION_FIELDS = (
    "ablation",
    "scene",
    "horizon",
    "seed",
    "backend",
    "timing_mode",
    "repetition",
    "page_size",
    "max_nodes",
    "probe_iterations",
    "lazy_wall_seconds",
    "ablation_wall_seconds",
    "speedup_vs_ablation",
    "lazy_gap",
    "ablation_gap",
    "gap_reduction",
)
BACKEND_FIELDS = (
    "variant",
    "scene",
    "horizon",
    "seed",
    "timing_mode",
    "repetition",
    "page_size",
    "max_nodes",
    "probe_iterations",
    "cpu_wall_seconds",
    "cuda_wall_seconds",
    "cpu_over_cuda_speedup",
    "cpu_gap",
    "cuda_gap",
)


def _load_summary(input_dir: Path) -> Mapping[str, Any]:
    path = input_dir / "summary.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PlotDataError(f"cannot read analysis summary {path}: {error}") from error
    if not isinstance(value, dict):
        raise PlotDataError("analysis summary must be a JSON object")
    if value.get("schema_version") != ANALYSIS_SCHEMA_VERSION:
        raise PlotDataError("unsupported exact STL analysis schema")
    return value


def _read_csv(
    path: Path,
    required_fields: Sequence[str],
    *,
    allow_empty: bool,
) -> list[dict[str, str]]:
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as error:
        raise PlotDataError(f"cannot read analysis table {path}: {error}") from error
    if not content.strip():
        if allow_empty:
            return []
        raise PlotDataError(f"analysis table is empty: {path}")
    reader = csv.DictReader(content.splitlines())
    headers = reader.fieldnames
    if headers is None:
        raise PlotDataError(f"analysis table has no header: {path}")
    if len(headers) != len(set(headers)):
        raise PlotDataError(f"analysis table has duplicate columns: {path}")
    missing = sorted(set(required_fields) - set(headers))
    if missing:
        raise PlotDataError(f"{path.name} is missing columns: {', '.join(missing)}")
    rows: list[dict[str, str]] = []
    for line_number, row in enumerate(reader, 2):
        if None in row:
            raise PlotDataError(f"{path.name}:{line_number} has extra columns")
        if any(value is None for value in row.values()):
            raise PlotDataError(f"{path.name}:{line_number} is truncated")
        rows.append(dict(row))
    if not rows and not allow_empty:
        raise PlotDataError(f"analysis table has no rows: {path}")
    return rows


def _text(row: Mapping[str, str], field: str, *, context: str) -> str:
    value = str(row.get(field, "")).strip()
    if not value:
        raise PlotDataError(f"{context}.{field} must be nonempty")
    return value


def _choice(
    row: Mapping[str, str],
    field: str,
    choices: Sequence[str],
    *,
    context: str,
) -> str:
    value = _text(row, field, context=context)
    if value not in choices:
        raise PlotDataError(
            f"{context}.{field} must be one of {tuple(choices)!r}, got {value!r}"
        )
    return value


def _finite_float(row: Mapping[str, str], field: str, *, context: str) -> float:
    value = row.get(field)
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise PlotDataError(
            f"{context}.{field} must be numeric, got {value!r}"
        ) from error
    if not math.isfinite(parsed):
        raise PlotDataError(f"{context}.{field} must be finite, got {value!r}")
    return parsed


def _optional_float(
    row: Mapping[str, str], field: str, *, context: str
) -> float | None:
    value = row.get(field)
    if value is None or not str(value).strip():
        return None
    return _finite_float(row, field, context=context)


def _positive_float(row: Mapping[str, str], field: str, *, context: str) -> float:
    value = _finite_float(row, field, context=context)
    if value <= 0.0:
        raise PlotDataError(f"{context}.{field} must be positive, got {value!r}")
    return value


def _integer(
    row: Mapping[str, str], field: str, *, context: str, minimum: int | None = None
) -> int:
    value = _finite_float(row, field, context=context)
    if not value.is_integer():
        raise PlotDataError(f"{context}.{field} must be an integer, got {value!r}")
    parsed = int(value)
    if minimum is not None and parsed < minimum:
        raise PlotDataError(
            f"{context}.{field} must be at least {minimum}, got {parsed}"
        )
    return parsed


def _boolean(row: Mapping[str, str], field: str, *, context: str) -> bool:
    value = str(row.get(field, "")).strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    raise PlotDataError(f"{context}.{field} must be True or False")


def _rate(row: Mapping[str, str], field: str, *, context: str) -> float:
    value = _finite_float(row, field, context=context)
    if not 0.0 <= value <= 1.0:
        raise PlotDataError(f"{context}.{field} must lie in [0, 1], got {value}")
    return value


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-12)


def _optional_close(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is right
    return _close(left, right)


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise PlotDataError("cannot compute a quantile of an empty cohort")
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _parse_run(row: Mapping[str, str], index: int) -> dict[str, Any]:
    context = f"runs[{index}]"
    return {
        "variant": _choice(row, "variant", VARIANTS, context=context),
        "scene": _text(row, "scene", context=context),
        "horizon": _integer(row, "horizon", context=context, minimum=1),
        "seed": _integer(row, "seed", context=context),
        "backend": _choice(row, "backend", BACKENDS, context=context),
        "timing_mode": _choice(row, "timing_mode", TIMING_MODES, context=context),
        "repetition": _integer(row, "repetition", context=context, minimum=0),
        "page_size": _integer(row, "page_size", context=context, minimum=1),
        "max_nodes": _integer(row, "max_nodes", context=context, minimum=1),
        "probe_iterations": _integer(
            row, "probe_iterations", context=context, minimum=1
        ),
        "solved": _boolean(row, "solved", context=context),
        "validation_accepted": _boolean(
            row, "validation_accepted", context=context
        ),
        "wall_solver_seconds": _positive_float(
            row, "wall_solver_seconds", context=context
        ),
        "relative_gap": _optional_float(row, "relative_gap", context=context),
    }


def _parse_scaling(row: Mapping[str, str], index: int) -> dict[str, Any]:
    context = f"scaling[{index}]"
    median = _positive_float(row, "wall_median_seconds", context=context)
    p95 = _positive_float(row, "wall_p95_seconds", context=context)
    if p95 + 1e-12 < median:
        raise PlotDataError(f"{context}.wall_p95_seconds is below the median")
    return {
        "variant": _choice(row, "variant", VARIANTS, context=context),
        "scene": _text(row, "scene", context=context),
        "horizon": _integer(row, "horizon", context=context, minimum=1),
        "backend": _choice(row, "backend", BACKENDS, context=context),
        "timing_mode": _choice(row, "timing_mode", TIMING_MODES, context=context),
        "page_size": _integer(row, "page_size", context=context, minimum=1),
        "max_nodes": _integer(row, "max_nodes", context=context, minimum=1),
        "probe_iterations": _integer(
            row, "probe_iterations", context=context, minimum=1
        ),
        "runs": _integer(row, "runs", context=context, minimum=1),
        "solved_rate": _rate(row, "solved_rate", context=context),
        "incumbent_rate": _rate(row, "incumbent_rate", context=context),
        "wall_median_seconds": median,
        "wall_p95_seconds": p95,
    }


def _common_pair(row: Mapping[str, str], context: str) -> dict[str, Any]:
    return {
        "scene": _text(row, "scene", context=context),
        "horizon": _integer(row, "horizon", context=context, minimum=1),
        "seed": _integer(row, "seed", context=context),
        "timing_mode": _choice(row, "timing_mode", TIMING_MODES, context=context),
        "repetition": _integer(row, "repetition", context=context, minimum=0),
        "page_size": _integer(row, "page_size", context=context, minimum=1),
        "max_nodes": _integer(row, "max_nodes", context=context, minimum=1),
        "probe_iterations": _integer(
            row, "probe_iterations", context=context, minimum=1
        ),
    }


def _parse_ablation(row: Mapping[str, str], index: int) -> dict[str, Any]:
    context = f"ablations[{index}]"
    output = _common_pair(row, context)
    output["ablation"] = _choice(row, "ablation", ABLATIONS, context=context)
    output["backend"] = _choice(row, "backend", BACKENDS, context=context)
    lazy_wall = _positive_float(row, "lazy_wall_seconds", context=context)
    other_wall = _positive_float(row, "ablation_wall_seconds", context=context)
    speedup = _positive_float(row, "speedup_vs_ablation", context=context)
    if not _close(speedup, other_wall / lazy_wall):
        raise PlotDataError(f"{context}.speedup_vs_ablation is inconsistent")
    lazy_gap = _optional_float(row, "lazy_gap", context=context)
    other_gap = _optional_float(row, "ablation_gap", context=context)
    gap_reduction = _optional_float(row, "gap_reduction", context=context)
    if lazy_gap is None or other_gap is None:
        if gap_reduction is not None:
            raise PlotDataError(f"{context}.gap_reduction requires both gaps")
    elif gap_reduction is None or not _close(gap_reduction, other_gap - lazy_gap):
        raise PlotDataError(f"{context}.gap_reduction is inconsistent")
    output.update(
        {
            "lazy_wall_seconds": lazy_wall,
            "ablation_wall_seconds": other_wall,
            "speedup_vs_ablation": speedup,
            "lazy_gap": lazy_gap,
            "ablation_gap": other_gap,
            "gap_reduction": gap_reduction,
        }
    )
    return output


def _parse_backend(row: Mapping[str, str], index: int) -> dict[str, Any]:
    context = f"backends[{index}]"
    output = _common_pair(row, context)
    output["variant"] = _choice(row, "variant", VARIANTS, context=context)
    cpu_wall = _positive_float(row, "cpu_wall_seconds", context=context)
    cuda_wall = _positive_float(row, "cuda_wall_seconds", context=context)
    speedup = _positive_float(row, "cpu_over_cuda_speedup", context=context)
    if not _close(speedup, cpu_wall / cuda_wall):
        raise PlotDataError(f"{context}.cpu_over_cuda_speedup is inconsistent")
    output.update(
        {
            "cpu_wall_seconds": cpu_wall,
            "cuda_wall_seconds": cuda_wall,
            "cpu_over_cuda_speedup": speedup,
            "cpu_gap": _optional_float(row, "cpu_gap", context=context),
            "cuda_gap": _optional_float(row, "cuda_gap", context=context),
        }
    )
    return output


def _run_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row["variant"],
        row["scene"],
        row["horizon"],
        row["seed"],
        row["backend"],
        row["timing_mode"],
        row["repetition"],
        row["page_size"],
        row["max_nodes"],
        row["probe_iterations"],
    )


def _scaling_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row["variant"],
        row["scene"],
        row["horizon"],
        row["backend"],
        row["timing_mode"],
        row["page_size"],
        row["max_nodes"],
        row["probe_iterations"],
    )


def _validate_cross_table(tables: StudyTables) -> None:
    run_index: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    run_groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in tables.runs:
        key = _run_key(row)
        if key in run_index:
            raise PlotDataError(f"duplicate run key: {key!r}")
        run_index[key] = row
        run_groups.setdefault(_scaling_key(row), []).append(row)

    scaling_index: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for row in tables.scaling:
        key = _scaling_key(row)
        if key in scaling_index:
            raise PlotDataError(f"duplicate scaling cohort: {key!r}")
        scaling_index[key] = row
        grouped = run_groups.get(key)
        if grouped is None:
            raise PlotDataError(
                f"scaling cohort has no identically timed runs: {key!r}"
            )
        if row["runs"] != len(grouped):
            raise PlotDataError(f"scaling cohort run count is inconsistent: {key!r}")
        solved_rate = sum(bool(item["solved"]) for item in grouped) / len(grouped)
        incumbent_rate = sum(
            bool(item["validation_accepted"]) for item in grouped
        ) / len(grouped)
        walls = [float(item["wall_solver_seconds"]) for item in grouped]
        wall_median = statistics.median(walls)
        wall_p95 = _quantile(walls, 0.95)
        if not _close(row["solved_rate"], solved_rate):
            raise PlotDataError(f"scaling solved rate is inconsistent: {key!r}")
        if not _close(row["incumbent_rate"], incumbent_rate):
            raise PlotDataError(f"scaling incumbent rate is inconsistent: {key!r}")
        if not _close(row["wall_median_seconds"], wall_median):
            raise PlotDataError(f"scaling median wall time is inconsistent: {key!r}")
        if not _close(row["wall_p95_seconds"], wall_p95):
            raise PlotDataError(f"scaling p95 wall time is inconsistent: {key!r}")
    if set(scaling_index) != set(run_groups):
        missing = set(run_groups) - set(scaling_index)
        raise PlotDataError(f"runs are missing scaling cohorts: {sorted(missing)!r}")

    for row in tables.ablations:
        shared = (
            row["scene"],
            row["horizon"],
            row["seed"],
            row["backend"],
            row["timing_mode"],
            row["repetition"],
            row["page_size"],
            row["max_nodes"],
            row["probe_iterations"],
        )
        lazy = run_index.get(("lazy", *shared))
        ablated = run_index.get((row["ablation"], *shared))
        if lazy is None or ablated is None:
            raise PlotDataError(
                "ablation row is not paired to runs with the same timing_mode"
            )
        if not _close(row["lazy_wall_seconds"], lazy["wall_solver_seconds"]):
            raise PlotDataError("ablation lazy wall time differs from runs.csv")
        if not _close(
            row["ablation_wall_seconds"], ablated["wall_solver_seconds"]
        ):
            raise PlotDataError("ablation wall time differs from runs.csv")
        if not _optional_close(row["lazy_gap"], lazy["relative_gap"]):
            raise PlotDataError("ablation lazy gap differs from runs.csv")
        if not _optional_close(row["ablation_gap"], ablated["relative_gap"]):
            raise PlotDataError("ablation gap differs from runs.csv")

    for row in tables.backends:
        shared = (
            row["variant"],
            row["scene"],
            row["horizon"],
            row["seed"],
        )
        tail = (
            row["timing_mode"],
            row["repetition"],
            row["page_size"],
            row["max_nodes"],
            row["probe_iterations"],
        )
        cpu = run_index.get((*shared, "cpu", *tail))
        cuda = run_index.get((*shared, "cuda", *tail))
        if cpu is None or cuda is None:
            raise PlotDataError(
                "backend row is not paired to runs with the same timing_mode"
            )
        if not _close(row["cpu_wall_seconds"], cpu["wall_solver_seconds"]):
            raise PlotDataError("backend CPU wall time differs from runs.csv")
        if not _close(row["cuda_wall_seconds"], cuda["wall_solver_seconds"]):
            raise PlotDataError("backend CUDA wall time differs from runs.csv")
        if not _optional_close(row["cpu_gap"], cpu["relative_gap"]):
            raise PlotDataError("backend CPU gap differs from runs.csv")
        if not _optional_close(row["cuda_gap"], cuda["relative_gap"]):
            raise PlotDataError("backend CUDA gap differs from runs.csv")


def load_tables(input_dir: Path) -> StudyTables:
    input_dir = input_dir.resolve()
    summary = _load_summary(input_dir)
    raw_runs = _read_csv(input_dir / "runs.csv", RUN_FIELDS, allow_empty=False)
    raw_scaling = _read_csv(
        input_dir / "scaling.csv", SCALING_FIELDS, allow_empty=False
    )
    raw_ablations = _read_csv(
        input_dir / "ablations.csv", ABLATION_FIELDS, allow_empty=True
    )
    raw_backends = _read_csv(
        input_dir / "backends.csv", BACKEND_FIELDS, allow_empty=True
    )
    tables = StudyTables(
        runs=tuple(_parse_run(row, i) for i, row in enumerate(raw_runs)),
        scaling=tuple(
            _parse_scaling(row, i) for i, row in enumerate(raw_scaling)
        ),
        ablations=tuple(
            _parse_ablation(row, i) for i, row in enumerate(raw_ablations)
        ),
        backends=tuple(
            _parse_backend(row, i) for i, row in enumerate(raw_backends)
        ),
    )
    expected_counts = {
        "record_count": len(tables.runs),
        "scaling_cohort_count": len(tables.scaling),
        "ablation_pair_count": len(tables.ablations),
        "backend_pair_count": len(tables.backends),
    }
    for field, actual in expected_counts.items():
        value = summary.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value != actual:
            raise PlotDataError(
                f"summary {field}={value!r} does not match table count {actual}"
            )
    _validate_cross_table(tables)
    return tables


def _no_data(axis, title: str, reason: str) -> None:
    axis.set_title(title, fontsize=11, fontweight="bold")
    axis.text(
        0.5,
        0.5,
        f"No data\n{reason}",
        ha="center",
        va="center",
        transform=axis.transAxes,
        color="#5c6570",
        fontsize=10,
    )
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color("#c7ccd1")


def _style_axis(axis) -> None:
    axis.grid(True, color="#dce1e5", linewidth=0.7, alpha=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _line_groups(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[Any, ...], list[Mapping[str, Any]]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (
            row["scene"],
            row["backend"],
            row["timing_mode"],
            row["variant"],
            row["page_size"],
            row["max_nodes"],
            row["probe_iterations"],
        )
        groups.setdefault(key, []).append(row)
    return groups


def _series_label(key: tuple[Any, ...]) -> str:
    scene, backend, timing, variant, page, nodes, probes = key
    return (
        f"{scene} | {backend}/{timing} | {variant} "
        f"(p={page}, n={nodes}, i={probes})"
    )


def _plot_scaling(axis, rows: Sequence[Mapping[str, Any]]) -> int:
    selected = [
        row
        for row in rows
        if row["variant"] == "lazy" and row["timing_mode"] == "warm"
    ]
    groups = _line_groups(selected)
    if not groups:
        _no_data(axis, "Warm solve scaling", "no lazy/warm scaling cohort")
        return 0
    colors = plt.get_cmap("tab10")
    for color_index, (key, values) in enumerate(
        sorted(groups.items(), key=lambda item: tuple(map(str, item[0])))
    ):
        ordered = sorted(values, key=lambda item: item["horizon"])
        x = [item["horizon"] for item in ordered]
        y = [item["wall_median_seconds"] for item in ordered]
        upper = [
            max(0.0, item["wall_p95_seconds"] - item["wall_median_seconds"])
            for item in ordered
        ]
        axis.errorbar(
            x,
            y,
            yerr=([0.0] * len(x), upper),
            marker="o",
            markersize=4.5,
            linewidth=1.5,
            capsize=2.5,
            color=colors(color_index % 10),
            label=_series_label(key),
        )
    axis.set_title("Warm solve scaling", fontsize=11, fontweight="bold")
    axis.set_xlabel("Horizon T")
    axis.set_ylabel("Wall solver time (s), median / p95")
    axis.set_yscale("log")
    _style_axis(axis)
    axis.legend(fontsize=6.2, loc="best", frameon=False)
    return len(groups)


def _plot_rate(
    axis,
    rows: Sequence[Mapping[str, Any]],
    *,
    field: str,
    title: str,
) -> int:
    groups = _line_groups([row for row in rows if row["variant"] == "lazy"])
    if not groups:
        _no_data(axis, title, "no lazy scaling cohort")
        return 0
    colors = plt.get_cmap("tab10")
    for color_index, (key, values) in enumerate(
        sorted(groups.items(), key=lambda item: tuple(map(str, item[0])))
    ):
        ordered = sorted(values, key=lambda item: item["horizon"])
        axis.plot(
            [item["horizon"] for item in ordered],
            [item[field] for item in ordered],
            marker="o",
            markersize=4.2,
            linewidth=1.35,
            color=colors(color_index % 10),
            label=_series_label(key),
        )
    axis.set_title(title, fontsize=11, fontweight="bold")
    axis.set_xlabel("Horizon T")
    axis.set_ylabel("Rate")
    axis.set_ylim(-0.04, 1.04)
    _style_axis(axis)
    axis.legend(fontsize=6.2, loc="best", frameon=False)
    return len(groups)


def _categorical_pair_plot(
    axis,
    rows: Sequence[Mapping[str, Any]],
    *,
    field: str,
    title: str,
    ylabel: str,
    reference: float,
) -> int:
    usable = [row for row in rows if row.get(field) is not None]
    if not usable:
        _no_data(axis, title, f"no finite paired {field.replace('_', ' ')}")
        return 0
    categories = [value for value in ABLATIONS if any(
        row["ablation"] == value for row in usable
    )]
    styles = sorted({(row["backend"], row["timing_mode"]) for row in usable})
    color_map = {style: plt.get_cmap("Dark2")(i % 8) for i, style in enumerate(styles)}
    offsets = {
        style: (i - (len(styles) - 1) / 2.0) * 0.10
        for i, style in enumerate(styles)
    }
    for style in styles:
        backend, timing = style
        selected = [
            row
            for row in usable
            if (row["backend"], row["timing_mode"]) == style
        ]
        axis.scatter(
            [categories.index(row["ablation"]) + offsets[style] for row in selected],
            [row[field] for row in selected],
            s=27,
            alpha=0.78,
            color=color_map[style],
            marker="o" if timing == "warm" else "^",
            edgecolors="white",
            linewidths=0.4,
            label=f"{backend}/{timing}",
        )
    axis.axhline(reference, color="#4b535b", linewidth=1.0, linestyle="--")
    axis.set_xticks(range(len(categories)), categories, rotation=12, ha="right")
    axis.set_title(title, fontsize=11, fontweight="bold")
    axis.set_ylabel(ylabel)
    _style_axis(axis)
    axis.legend(fontsize=7, loc="best", frameon=False)
    return len(usable)


def _plot_backend(axis, rows: Sequence[Mapping[str, Any]]) -> int:
    if not rows:
        _no_data(axis, "CPU / CUDA paired speedup", "no complete CPU/CUDA pairs")
        return 0
    styles = sorted({(row["variant"], row["timing_mode"]) for row in rows})
    colors = plt.get_cmap("tab10")
    color_map = {variant: colors(VARIANTS.index(variant) % 10) for variant in VARIANTS}
    offsets = {
        style: (i - (len(styles) - 1) / 2.0) * 0.10
        for i, style in enumerate(styles)
    }
    for style in styles:
        variant, timing = style
        selected = [
            row
            for row in rows
            if (row["variant"], row["timing_mode"]) == style
        ]
        axis.scatter(
            [row["horizon"] + offsets[style] for row in selected],
            [row["cpu_over_cuda_speedup"] for row in selected],
            s=29,
            alpha=0.78,
            color=color_map[variant],
            marker="o" if timing == "warm" else "^",
            edgecolors="white",
            linewidths=0.4,
            label=f"{variant}/{timing}",
        )
    axis.axhline(1.0, color="#4b535b", linewidth=1.0, linestyle="--")
    axis.set_title("CPU / CUDA paired speedup", fontsize=11, fontweight="bold")
    axis.set_xlabel("Horizon T")
    axis.set_ylabel("CPU time / CUDA time (>1 favors CUDA)")
    _style_axis(axis)
    axis.legend(fontsize=6.8, loc="best", frameon=False)
    return len(rows)


def plot_study(input_dir: Path, output: Path) -> Mapping[str, Any]:
    tables = load_tables(input_dir)
    output = output.resolve()
    if output.suffix.lower() != ".png":
        raise ValueError("--output must name a PNG file")
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(2, 3, figsize=(16.2, 9.4))
    scaling_series = _plot_scaling(axes[0, 0], tables.scaling)
    solved_series = _plot_rate(
        axes[0, 1],
        tables.scaling,
        field="solved_rate",
        title="Exact solve rate",
    )
    incumbent_series = _plot_rate(
        axes[0, 2],
        tables.scaling,
        field="incumbent_rate",
        title="Validated incumbent rate",
    )
    ablation_speedup_pairs = _categorical_pair_plot(
        axes[1, 0],
        tables.ablations,
        field="speedup_vs_ablation",
        title="Paired ablation speedup",
        ylabel="Ablation time / lazy time (>1 favors lazy)",
        reference=1.0,
    )
    ablation_gap_pairs = _categorical_pair_plot(
        axes[1, 1],
        tables.ablations,
        field="gap_reduction",
        title="Paired ablation gap change",
        ylabel="Ablation gap - lazy gap (>0 favors lazy)",
        reference=0.0,
    )
    backend_pairs = _plot_backend(axes[1, 2], tables.backends)
    figure.suptitle(
        "Exact STL Solver: Publication Diagnostics",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    figure.text(
        0.5,
        0.006,
        "Every curve and paired point preserves timing_mode; "
        "cold and warm results are never pooled.",
        ha="center",
        va="bottom",
        color="#4f5963",
        fontsize=8.5,
    )
    figure.tight_layout(rect=(0.015, 0.026, 0.995, 0.975))

    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent,
            prefix=f".{output.stem}.",
            suffix=".png",
            delete=False,
        ) as handle:
            temporary_name = handle.name
        figure.savefig(temporary_name, dpi=190, bbox_inches="tight", facecolor="white")
        os.replace(temporary_name, output)
        temporary_name = None
    finally:
        plt.close(figure)
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass

    return {
        "output": str(output),
        "scaling_series": scaling_series,
        "solved_series": solved_series,
        "incumbent_series": incumbent_series,
        "ablation_speedup_pairs": ablation_speedup_pairs,
        "ablation_gap_pairs": ablation_gap_pairs,
        "backend_pairs": backend_pairs,
        "timing_modes": sorted({row["timing_mode"] for row in tables.runs}),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot validated exact STL publication-study diagnostics"
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = plot_study(args.input_dir, args.output)
    print(
        f"wrote {report['output']} scaling_series={report['scaling_series']} "
        f"ablation_pairs={report['ablation_speedup_pairs']} "
        f"backend_pairs={report['backend_pairs']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
