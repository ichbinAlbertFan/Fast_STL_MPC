from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import string
import tempfile
from typing import Iterable, Mapping, Sequence


os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "maps-rss-matplotlib-cache")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCHEMA_VERSION = "maps-rss-warm-v2"
FAMILY_METHOD = "family+polish"
SERIAL_METHOD = "serial-active-gram"
METHODS = (FAMILY_METHOD, SERIAL_METHOD)
REQUIRED_FIELDS = (
    "benchmark_schema_version",
    "scene",
    "seed",
    "method",
    "repeat_index",
    "repeat_count",
    "warmup_runs",
    "timing_isolated",
    "timing_scope",
    "wall_ms",
    "first_valid_ms",
    "run_success",
    "candidate_count",
    "validation_attempt_count",
    "validated_count",
    "incumbent_index",
    "objective",
    "objective_offset",
    "tracking_objective",
    "T",
    "B",
    "candidate_pool_hash",
    "solver_config",
    "runtime_config",
    "source_revision",
    "source_tree_dirty",
    "backend",
    "device",
    "jax_version",
    "numpy_version",
    "scipy_version",
    "osqp_version",
    "python_version",
)


class AnalysisError(ValueError):
    """Raised when warm timing cohorts cannot support a fair comparison."""


def _parse_bool(value: object, *, field: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "1.0", "true", "yes"}:
        return True
    if normalized in {"0", "0.0", "false", "no"}:
        return False
    raise AnalysisError(f"{field} must be a boolean, got {value!r}")


def _parse_int(value: object, *, field: str) -> int:
    try:
        parsed = float(str(value).strip())
    except ValueError as error:
        raise AnalysisError(f"{field} must be an integer, got {value!r}") from error
    if not np.isfinite(parsed) or not parsed.is_integer():
        raise AnalysisError(f"{field} must be an integer, got {value!r}")
    return int(parsed)


def _parse_float(value: object, *, field: str) -> float:
    try:
        return float(str(value).strip())
    except ValueError as error:
        raise AnalysisError(f"{field} must be numeric, got {value!r}") from error


def _canonical_config(row: Mapping[str, object], field: str) -> str:
    try:
        value = json.loads(str(row[field]))
    except (TypeError, json.JSONDecodeError) as error:
        raise AnalysisError(f"{field} must contain valid JSON") from error
    if not isinstance(value, dict):
        raise AnalysisError(f"{field} must contain a JSON object")
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _require_fields(row: Mapping[str, object], source: str) -> None:
    missing = [
        field for field in REQUIRED_FIELDS if not str(row.get(field, "")).strip()
    ]
    if missing:
        raise AnalysisError(
            f"{source} is missing required fields: {', '.join(missing)}"
        )


def _cohort_key(row: Mapping[str, object]) -> tuple[str, int, str]:
    return (
        str(row["scene"]).strip(),
        _parse_int(row["seed"], field="seed"),
        str(row["method"]).strip(),
    )


def _pool_signature(row: Mapping[str, object]) -> tuple[object, ...]:
    return (
        _parse_int(row["T"], field="T"),
        _parse_int(row["B"], field="B"),
        _parse_int(row["candidate_count"], field="candidate_count"),
        str(row["candidate_pool_hash"]).strip(),
        _parse_float(row["objective_offset"], field="objective_offset"),
    )


def _provenance_signature(row: Mapping[str, object]) -> tuple[str, ...]:
    return (
        str(row["benchmark_schema_version"]).strip(),
        str(row["source_revision"]).strip(),
        _canonical_config(row, "solver_config"),
        _canonical_config(row, "runtime_config"),
        str(row["timing_scope"]).strip(),
        str(row["backend"]).strip(),
        str(row["device"]).strip(),
        str(row["jax_version"]).strip(),
        str(row["numpy_version"]).strip(),
        str(row["scipy_version"]).strip(),
        str(row["osqp_version"]).strip(),
        str(row["python_version"]).strip(),
    )


def _validate_hash(value: object, *, field: str, length: int) -> str:
    normalized = str(value).strip().lower()
    if len(normalized) != length or any(
        character not in string.hexdigits for character in normalized
    ):
        raise AnalysisError(f"{field} must be a {length}-character hexadecimal hash")
    return normalized


def _validate_row(row: Mapping[str, object], source: str) -> None:
    _require_fields(row, source)
    if str(row["benchmark_schema_version"]).strip() != SCHEMA_VERSION:
        raise AnalysisError(
            f"{source} has unsupported benchmark_schema_version "
            f"{row['benchmark_schema_version']!r}"
        )
    method = str(row["method"]).strip()
    if method not in METHODS:
        raise AnalysisError(f"{source} has unsupported method {method!r}")
    if not _parse_bool(row["timing_isolated"], field="timing_isolated"):
        raise AnalysisError(f"{source} is not an isolated warm timing cohort")
    if _parse_bool(row["source_tree_dirty"], field="source_tree_dirty"):
        raise AnalysisError(f"{source} was produced from a dirty source tree")
    revision = _validate_hash(
        row["source_revision"], field="source_revision", length=40
    )
    _validate_hash(
        row["candidate_pool_hash"], field="candidate_pool_hash", length=64
    )
    if revision == "0" * 40:
        raise AnalysisError(f"{source} has an invalid zero source_revision")

    repeat_index = _parse_int(row["repeat_index"], field="repeat_index")
    repeat_count = _parse_int(row["repeat_count"], field="repeat_count")
    warmups = _parse_int(row["warmup_runs"], field="warmup_runs")
    if repeat_count <= 0 or warmups <= 0 or not 0 <= repeat_index < repeat_count:
        raise AnalysisError(f"{source} has invalid repeat/warmup metadata")
    runtime_config = json.loads(_canonical_config(row, "runtime_config"))
    if runtime_config.get("repeats") != repeat_count:
        raise AnalysisError(f"{source} runtime_config repeat count mismatch")
    if runtime_config.get("warmup_runs") != warmups:
        raise AnalysisError(f"{source} runtime_config warmup count mismatch")
    _canonical_config(row, "solver_config")

    candidate_count = _parse_int(row["candidate_count"], field="candidate_count")
    batch_size = _parse_int(row["B"], field="B")
    attempts = _parse_int(
        row["validation_attempt_count"], field="validation_attempt_count"
    )
    validated = _parse_int(row["validated_count"], field="validated_count")
    incumbent_index = _parse_int(row["incumbent_index"], field="incumbent_index")
    if candidate_count <= 0 or candidate_count != batch_size:
        raise AnalysisError(f"{source} candidate_count does not match B")
    if not 0 < attempts <= candidate_count or not 0 <= validated <= attempts:
        raise AnalysisError(f"{source} has invalid validation counts")

    wall = _parse_float(row["wall_ms"], field="wall_ms")
    first = _parse_float(row["first_valid_ms"], field="first_valid_ms")
    success = _parse_bool(row["run_success"], field="run_success")
    if not np.isfinite(wall) or wall <= 0.0:
        raise AnalysisError(f"{source} requires finite positive wall_ms")
    objective = _parse_float(row["objective"], field="objective")
    offset = _parse_float(row["objective_offset"], field="objective_offset")
    tracking = _parse_float(row["tracking_objective"], field="tracking_objective")
    if not np.isfinite(offset):
        raise AnalysisError(f"{source} requires a finite objective_offset")
    if success:
        if validated <= 0 or not 0 <= incumbent_index < candidate_count:
            raise AnalysisError(f"{source} successful repeat lacks a valid incumbent")
        if not np.isfinite(first) or first <= 0.0 or first > wall:
            raise AnalysisError(f"{source} has invalid successful first_valid_ms")
        if not np.isfinite(objective) or not np.isfinite(tracking):
            raise AnalysisError(f"{source} successful repeat needs finite objectives")
        if not np.isclose(tracking, objective + offset, rtol=1e-12, atol=1e-9):
            raise AnalysisError(f"{source} has inconsistent tracking_objective")
    else:
        if validated != 0 or incumbent_index != -1:
            raise AnalysisError(f"{source} failed repeat claims a validated incumbent")
        if not np.isposinf(first):
            raise AnalysisError(
                f"{source} failed repeat must use infinite first_valid_ms"
            )
        if not np.isposinf(objective) or not np.isposinf(tracking):
            raise AnalysisError(f"{source} failed repeat must use infinite objectives")


def load_isolated_rows(
    input_dir: Path,
    *,
    pattern: str = "*.csv",
    recursive: bool = False,
    excluded_paths: Iterable[Path] = (),
) -> list[dict[str, object]]:
    input_dir = input_dir.resolve()
    if not input_dir.is_dir():
        raise AnalysisError(f"input directory does not exist: {input_dir}")
    excluded = {path.resolve() for path in excluded_paths}
    candidates = input_dir.rglob(pattern) if recursive else input_dir.glob(pattern)
    paths = sorted(
        path for path in candidates if path.is_file() and path.resolve() not in excluded
    )
    if not paths:
        raise AnalysisError(f"no CSV inputs matched {pattern!r} in {input_dir}")

    loaded: list[dict[str, object]] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            records = [dict(row) for row in csv.DictReader(handle)]
        if not records:
            raise AnalysisError(f"{path} contains no measured repeats")
        for row in records:
            _require_fields(row, str(path))
        keys = {_cohort_key(row) for row in records}
        if len(keys) != 1:
            raise AnalysisError(f"{path} must contain exactly one warm timing cohort")
        relative = str(path.relative_to(input_dir))
        for row in records:
            row["source_csv"] = relative
            loaded.append(row)
    return loaded


def analyze_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    if not rows:
        raise AnalysisError("at least one warm timing row is required")
    groups: dict[tuple[str, int, str], list[Mapping[str, object]]] = {}
    for offset, row in enumerate(rows):
        source = str(row.get("source_csv", f"input row {offset}"))
        _validate_row(row, source)
        groups.setdefault(_cohort_key(row), []).append(row)

    cohort_summaries: dict[tuple[str, int, str], dict[str, float]] = {}
    for key, group in groups.items():
        sources = {str(row.get("source_csv", "<memory>")) for row in group}
        if len(sources) != 1:
            raise AnalysisError(
                "duplicate warm timing cohort for "
                f"(scene={key[0]}, seed={key[1]}, method={key[2]})"
            )
        signatures = {_provenance_signature(row) for row in group}
        pools = {_pool_signature(row) for row in group}
        if len(signatures) != 1 or len(pools) != 1:
            raise AnalysisError(f"inconsistent metadata within warm cohort {key}")
        repeat_counts = {
            _parse_int(row["repeat_count"], field="repeat_count") for row in group
        }
        repeat_indices = sorted(
            _parse_int(row["repeat_index"], field="repeat_index") for row in group
        )
        if len(repeat_counts) != 1 or repeat_indices != list(range(len(group))):
            raise AnalysisError(f"incomplete or duplicate repeats in warm cohort {key}")
        if len(group) != next(iter(repeat_counts)):
            raise AnalysisError(f"warm cohort {key} does not match repeat_count")
        wall = np.asarray(
            [_parse_float(row["wall_ms"], field="wall_ms") for row in group]
        )
        first = np.asarray(
            [
                _parse_float(row["first_valid_ms"], field="first_valid_ms")
                for row in group
            ]
        )
        cohort_summaries[key] = {
            "median_wall_ms": _quantile(wall, 0.5),
            "p95_wall_ms": _quantile(wall, 0.95),
            "median_first_valid_ms": _quantile(first, 0.5),
            "p95_first_valid_ms": _quantile(first, 0.95),
            "success_rate": float(
                np.mean(
                    [
                        _parse_bool(row["run_success"], field="run_success")
                        for row in group
                    ]
                )
            ),
        }

    provenance = {_provenance_signature(row) for row in rows}
    if len(provenance) != 1:
        raise AnalysisError("provenance/configuration mismatch across warm cohorts")
    scene_seeds = {(key[0], key[1]) for key in groups}
    for scene_seed in sorted(scene_seeds):
        keys = {
            (scene, seed, method)
            for scene, seed, method in groups
            if (scene, seed) == scene_seed
        }
        expected = {(scene_seed[0], scene_seed[1], method) for method in METHODS}
        if keys != expected:
            raise AnalysisError(
                f"missing paired family/serial warm cohort for {scene_seed}"
            )
        pool_signatures = {
            _pool_signature(row)
            for key in keys
            for row in groups[key]
        }
        if len(pool_signatures) != 1:
            raise AnalysisError(f"candidate pool mismatch for {scene_seed}")

    analyzed: list[dict[str, object]] = []
    for key in sorted(groups):
        summary = cohort_summaries[key]
        serial = cohort_summaries[(key[0], key[1], SERIAL_METHOD)]
        wall_speedup = serial["median_wall_ms"] / summary["median_wall_ms"]
        first_speedup = _speedup(
            serial["median_first_valid_ms"], summary["median_first_valid_ms"]
        )
        for row in sorted(
            groups[key],
            key=lambda item: _parse_int(
                item["repeat_index"], field="repeat_index"
            ),
        ):
            output = dict(row)
            output.update(
                {
                    "cohort_median_wall_ms": summary["median_wall_ms"],
                    "cohort_p95_wall_ms": summary["p95_wall_ms"],
                    "cohort_median_first_valid_ms": summary[
                        "median_first_valid_ms"
                    ],
                    "cohort_p95_first_valid_ms": summary["p95_first_valid_ms"],
                    "cohort_success_rate": summary["success_rate"],
                    "cohort_speedup_wall_vs_serial": wall_speedup,
                    "cohort_speedup_first_valid_vs_serial": first_speedup,
                }
            )
            analyzed.append(output)
    return analyzed


def _quantile(values: np.ndarray, probability: float) -> float:
    if not values.size:
        return np.nan
    return float(np.quantile(values, probability, method="higher"))


def _speedup(reference: float, candidate: float) -> float:
    if (
        np.isfinite(reference)
        and np.isfinite(candidate)
        and reference > 0.0
        and candidate > 0.0
    ):
        return reference / candidate
    return np.nan


def aggregate_rows(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[Mapping[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["scene"]), str(row["method"])), []).append(row)
    aggregate: list[dict[str, object]] = []
    for (scene, method), group in sorted(groups.items()):
        wall = np.asarray(
            [_parse_float(row["wall_ms"], field="wall_ms") for row in group]
        )
        first = np.asarray(
            [
                _parse_float(row["first_valid_ms"], field="first_valid_ms")
                for row in group
            ]
        )
        successful = [
            row for row in group if _parse_bool(row["run_success"], field="run_success")
        ]
        objectives = np.asarray(
            [
                _parse_float(row["tracking_objective"], field="tracking_objective")
                for row in successful
            ],
            dtype=np.float64,
        )
        aggregate.append(
            {
                "scene": scene,
                "method": method,
                "seeds": ";".join(
                    str(seed)
                    for seed in sorted(
                        {_parse_int(row["seed"], field="seed") for row in group}
                    )
                ),
                "cohort_count": len(
                    {
                        (str(row["scene"]), _parse_int(row["seed"], field="seed"))
                        for row in group
                    }
                ),
                "repeat_count": len(group),
                "success_count": len(successful),
                "success_rate": len(successful) / len(group),
                "median_wall_ms": _quantile(wall, 0.5),
                "p95_wall_ms": _quantile(wall, 0.95),
                "median_first_valid_ms": _quantile(first, 0.5),
                "p95_first_valid_ms": _quantile(first, 0.95),
                "median_tracking_objective": _quantile(objectives, 0.5),
            }
        )

    by_key = {(str(row["scene"]), str(row["method"])): row for row in aggregate}
    for row in aggregate:
        serial = by_key[(str(row["scene"]), SERIAL_METHOD)]
        row["speedup_wall_vs_serial"] = _speedup(
            float(serial["median_wall_ms"]), float(row["median_wall_ms"])
        )
        row["speedup_first_valid_vs_serial"] = _speedup(
            float(serial["median_first_valid_ms"]),
            float(row["median_first_valid_ms"]),
        )
    return aggregate


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise AnalysisError(f"cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    if not rows:
        raise AnalysisError("cannot plot an empty warm aggregate")
    ordered = sorted(rows, key=lambda row: (str(row["scene"]), str(row["method"])))
    methods = sorted({str(row["method"]) for row in ordered})
    colors = {
        method: plt.get_cmap("tab10")(index % 10)
        for index, method in enumerate(methods)
    }
    y = np.arange(len(ordered))
    labels = [f"{row['scene']}\n{row['method']}" for row in ordered]
    figure, axes = plt.subplots(
        1,
        4,
        figsize=(18.5, max(5.5, 0.58 * len(ordered) + 2.0)),
        sharey=True,
    )
    panels = (
        ("median_wall_ms", "Median warm wall", "Milliseconds"),
        ("p95_wall_ms", "P95 warm wall", "Milliseconds"),
        ("median_first_valid_ms", "Median first certified", "Milliseconds"),
        ("speedup_wall_vs_serial", "Warm wall speedup", "Serial / method"),
    )
    for axis, (field, title, xlabel) in zip(axes, panels):
        values = np.asarray([_parse_float(row[field], field=field) for row in ordered])
        finite = values[np.isfinite(values) & (values >= 0.0)]
        extent = max(1.0, float(np.max(finite)) if finite.size else 1.0)
        if field.startswith("speedup"):
            axis.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0)
        for index, (row, value) in enumerate(zip(ordered, values)):
            if np.isfinite(value):
                axis.barh(
                    index,
                    value,
                    height=0.66,
                    color=colors[str(row["method"])],
                    alpha=0.85,
                )
                label = (
                    f"{value:.2f}x"
                    if field.startswith("speedup")
                    else f"{value:.1f}"
                )
                axis.text(value + 0.025 * extent, index, label, va="center", fontsize=8)
            else:
                axis.text(
                    0.025 * extent,
                    index,
                    "no certified median",
                    va="center",
                    fontsize=8,
                )
        axis.set_xlim(0.0, 1.3 * extent)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel(xlabel, fontsize=9)
        axis.grid(axis="x", color="#dddddd", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(y, labels=labels, fontsize=8)
    axes[0].invert_yaxis()
    figure.suptitle(
        "Isolated warm MAPS-RSS repeats\n"
        "Prebuilt Scene to independently certified device result",
        fontsize=13,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze isolated warm MAPS-RSS repeat cohorts"
    )
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--pattern", default="*.csv")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--combined-csv", type=Path)
    parser.add_argument("--aggregate-csv", type=Path)
    parser.add_argument("--plot", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    combined_path = args.combined_csv or args.input_dir / "combined.csv"
    aggregate_path = args.aggregate_csv or args.input_dir / "aggregate.csv"
    plot_path = args.plot or args.input_dir / "comparison.png"
    try:
        loaded = load_isolated_rows(
            args.input_dir,
            pattern=args.pattern,
            recursive=args.recursive,
            excluded_paths=(combined_path, aggregate_path),
        )
        analyzed = analyze_rows(loaded)
        aggregate = aggregate_rows(analyzed)
        write_csv(combined_path, analyzed)
        write_csv(aggregate_path, aggregate)
        plot_comparison(aggregate, plot_path)
    except AnalysisError as error:
        raise SystemExit(f"error: {error}") from error
    print(
        f"Analyzed {len(analyzed)} measured repeats in "
        f"{len(aggregate)} scene/method groups.\n"
        f"Combined CSV: {combined_path}\n"
        f"Aggregate CSV: {aggregate_path}\n"
        f"Comparison plot: {plot_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
