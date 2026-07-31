from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from experiments import plot_exact_stl_study as plotting


def _write_csv(
    path: Path, rows: list[dict[str, object]], fields: tuple[str, ...]
) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_analysis(
    root: Path,
    *,
    modes: tuple[str, ...] = ("warm", "cold"),
    include_pairs: bool = True,
) -> Path:
    root.mkdir()
    variants = plotting.VARIANTS if include_pairs else ("lazy",)
    backends = plotting.BACKENDS if include_pairs else ("cpu",)
    base_walls = {
        "lazy": 2.0,
        "eager": 3.0,
        "no-strong-branch": 4.0,
        "no-violation": 2.5,
        "no-route-screen": 3.5,
    }
    gaps = {
        "lazy": 0.01,
        "eager": 0.03,
        "no-strong-branch": 0.05,
        "no-violation": 0.02,
        "no-route-screen": 0.04,
    }
    runs: list[dict[str, object]] = []
    for mode in modes:
        for variant in variants:
            for backend in backends:
                wall = base_walls[variant]
                if backend == "cuda":
                    wall *= 0.5
                if mode == "cold":
                    wall *= 1.2
                runs.append(
                    {
                        "variant": variant,
                        "scene": "warehouse_dag",
                        "horizon": 20,
                        "seed": 0,
                        "backend": backend,
                        "timing_mode": mode,
                        "repetition": 0,
                        "page_size": 16,
                        "max_nodes": 64,
                        "probe_iterations": 80,
                        "solved": True,
                        "validation_accepted": True,
                        "wall_solver_seconds": wall,
                        "relative_gap": gaps[variant],
                    }
                )

    scaling = [
        {
            "variant": row["variant"],
            "scene": row["scene"],
            "horizon": row["horizon"],
            "backend": row["backend"],
            "timing_mode": row["timing_mode"],
            "page_size": row["page_size"],
            "max_nodes": row["max_nodes"],
            "probe_iterations": row["probe_iterations"],
            "runs": 1,
            "solved_rate": 1.0,
            "incumbent_rate": 1.0,
            "wall_median_seconds": row["wall_solver_seconds"],
            "wall_p95_seconds": row["wall_solver_seconds"],
        }
        for row in runs
    ]

    ablations: list[dict[str, object]] = []
    backend_rows: list[dict[str, object]] = []
    if include_pairs:
        index = {
            (
                row["variant"],
                row["backend"],
                row["timing_mode"],
            ): row
            for row in runs
        }
        for mode in modes:
            for backend in plotting.BACKENDS:
                lazy = index[("lazy", backend, mode)]
                for variant in plotting.ABLATIONS:
                    other = index[(variant, backend, mode)]
                    lazy_gap = float(lazy["relative_gap"])
                    other_gap = float(other["relative_gap"])
                    ablations.append(
                        {
                            "ablation": variant,
                            "scene": "warehouse_dag",
                            "horizon": 20,
                            "seed": 0,
                            "backend": backend,
                            "timing_mode": mode,
                            "repetition": 0,
                            "page_size": 16,
                            "max_nodes": 64,
                            "probe_iterations": 80,
                            "lazy_wall_seconds": lazy["wall_solver_seconds"],
                            "ablation_wall_seconds": other["wall_solver_seconds"],
                            "speedup_vs_ablation": float(
                                other["wall_solver_seconds"]
                            )
                            / float(lazy["wall_solver_seconds"]),
                            "lazy_gap": lazy_gap,
                            "ablation_gap": other_gap,
                            "gap_reduction": other_gap - lazy_gap,
                        }
                    )
            for variant in plotting.VARIANTS:
                cpu = index[(variant, "cpu", mode)]
                cuda = index[(variant, "cuda", mode)]
                backend_rows.append(
                    {
                        "variant": variant,
                        "scene": "warehouse_dag",
                        "horizon": 20,
                        "seed": 0,
                        "timing_mode": mode,
                        "repetition": 0,
                        "page_size": 16,
                        "max_nodes": 64,
                        "probe_iterations": 80,
                        "cpu_wall_seconds": cpu["wall_solver_seconds"],
                        "cuda_wall_seconds": cuda["wall_solver_seconds"],
                        "cpu_over_cuda_speedup": float(cpu["wall_solver_seconds"])
                        / float(cuda["wall_solver_seconds"]),
                        "cpu_gap": cpu["relative_gap"],
                        "cuda_gap": cuda["relative_gap"],
                    }
                )

    _write_csv(root / "runs.csv", runs, plotting.RUN_FIELDS)
    _write_csv(root / "scaling.csv", scaling, plotting.SCALING_FIELDS)
    _write_csv(root / "ablations.csv", ablations, plotting.ABLATION_FIELDS)
    _write_csv(root / "backends.csv", backend_rows, plotting.BACKEND_FIELDS)
    (root / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": plotting.ANALYSIS_SCHEMA_VERSION,
                "record_count": len(runs),
                "scaling_cohort_count": len(scaling),
                "ablation_pair_count": len(ablations),
                "backend_pair_count": len(backend_rows),
            }
        ),
        encoding="utf-8",
    )
    return root


def _rewrite_cell(path: Path, row_index: int, field: str, value: object) -> None:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fields = tuple(rows[0])
    rows[row_index][field] = str(value)
    _write_csv(path, rows, fields)


def test_plot_writes_complete_png_without_pooling_timing_modes(tmp_path: Path):
    input_dir = _write_analysis(tmp_path / "analysis")
    output = tmp_path / "figures" / "diagnostics.png"

    report = plotting.plot_study(input_dir, output)

    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output.stat().st_size > 10_000
    assert report["scaling_series"] == 2
    assert report["solved_series"] == 4
    assert report["incumbent_series"] == 4
    assert report["ablation_speedup_pairs"] == 16
    assert report["ablation_gap_pairs"] == 16
    assert report["backend_pairs"] == 10
    assert report["timing_modes"] == ["cold", "warm"]


def test_plot_marks_missing_paired_tables_instead_of_inventing_data(tmp_path: Path):
    input_dir = _write_analysis(
        tmp_path / "analysis", modes=("warm",), include_pairs=False
    )
    output = tmp_path / "diagnostics.png"

    report = plotting.plot_study(input_dir, output)

    assert output.exists()
    assert report["ablation_speedup_pairs"] == 0
    assert report["ablation_gap_pairs"] == 0
    assert report["backend_pairs"] == 0


def test_plot_rejects_nonfinite_scaling_value(tmp_path: Path):
    input_dir = _write_analysis(tmp_path / "analysis")
    _rewrite_cell(input_dir / "scaling.csv", 0, "wall_median_seconds", "nan")

    with pytest.raises(plotting.PlotDataError, match="finite"):
        plotting.plot_study(input_dir, tmp_path / "diagnostics.png")


def test_plot_rejects_tampered_paired_speedup(tmp_path: Path):
    input_dir = _write_analysis(tmp_path / "analysis")
    _rewrite_cell(input_dir / "backends.csv", 0, "cpu_over_cuda_speedup", 99)

    with pytest.raises(plotting.PlotDataError, match="inconsistent"):
        plotting.load_tables(input_dir)


def test_plot_rejects_cross_timing_mode_ablation_pair(tmp_path: Path):
    input_dir = _write_analysis(tmp_path / "analysis", modes=("warm",))
    _rewrite_cell(input_dir / "ablations.csv", 0, "timing_mode", "cold")

    with pytest.raises(plotting.PlotDataError, match="same timing_mode"):
        plotting.load_tables(input_dir)
