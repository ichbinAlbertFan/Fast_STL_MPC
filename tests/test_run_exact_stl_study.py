from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import run_exact_stl_study as study
from experiments import run_exact_stl_suite as suite


def test_study_registers_the_alternating_service_gate_family():
    assert {
        "alternating_service_gate_high",
        "alternating_service_gate_mid",
        "alternating_service_gate_low",
    } <= set(study.SCENES)


def _help_text() -> str:
    return " ".join(
        (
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
            "--no-mixed-precision-probes",
            "--mixed-precision-polish",
            "--no-mixed-precision-polish",
            "--mixed-precision-polish-iterations",
            "--max-nodes",
            "--probe-iterations",
            "--relaxation-completions",
            "--completion-polishes",
            "--lookahead-groups",
            "--primal-heuristic-candidates",
            "--no-violation-branching",
        )
    )


def _provenance(suffix: str = "a") -> dict[str, object]:
    return {
        "revision": suffix * 40,
        "tracked_dirty": False,
        "tracked_diff_sha256": suffix * 64,
        "study_source_sha256": suffix * 64,
    }


def _args(output: Path, *extra: str):
    return study.parse_args(
        (
            "--output-dir",
            str(output),
            "--scenes",
            "warehouse_dag",
            "--T",
            "20",
            "--seeds",
            "0",
            "--page-sizes",
            "16",
            "--node-limits",
            "64",
            "--probe-iterations",
            "80",
            "--backends",
            "cpu",
            "--cold-repetitions",
            "0",
            "--warm-repetitions",
            "2",
            *extra,
        )
    )


def test_study_coordinator_has_no_jax_or_project_imports():
    source = Path(study.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_roots.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])

    assert "jax" not in imported_roots
    assert "jaxlib" not in imported_roots
    assert "numpy" not in imported_roots
    assert "primal_dual_ilqr" not in imported_roots
    assert "experiments" not in imported_roots


def test_grid_ids_are_stable_and_variants_have_real_overrides(tmp_path: Path):
    common = (
        "--scenes",
        "moving_until",
        "warehouse_dag",
        "--T",
        "24",
        "20",
        "--seeds",
        "2",
        "1",
        "--page-sizes",
        "32",
        "16",
        "--node-limits",
        "128",
        "--probe-iterations",
        "90",
        "--variants",
        "no-violation",
        "no-route-screen",
        "no-strong-branch",
        "eager",
        "lazy",
        "--backends",
        "cuda",
        "cpu",
        "--cold-repetitions",
        "0",
        "--warm-repetitions",
        "1",
    )
    first = study.parse_args(("--output-dir", str(tmp_path / "a"), *common))
    second = study.parse_args(
        (
            "--output-dir",
            str(tmp_path / "b"),
            "--scenes",
            "warehouse_dag",
            "moving_until",
            "--T",
            "20",
            "24",
            "--seeds",
            "1",
            "2",
            "--page-sizes",
            "16",
            "32",
            "--node-limits",
            "128",
            "--probe-iterations",
            "90",
            "--variants",
            "lazy",
            "eager",
            "no-strong-branch",
            "no-violation",
            "no-route-screen",
            "--backends",
            "cpu",
            "cuda",
            "--cold-repetitions",
            "0",
            "--warm-repetitions",
            "1",
        )
    )

    first_cells = study.build_cells(first)
    second_cells = study.build_cells(second)
    assert len(first_cells) == 80
    assert [cell.cell_id for cell in first_cells] == [
        cell.cell_id for cell in second_cells
    ]
    assert [dict(cell.configuration) for cell in first_cells] == [
        dict(cell.configuration) for cell in second_cells
    ]

    controls = {
        cell.configuration["variant"]: cell.configuration
        for cell in first_cells
        if cell.configuration["scene"] == "warehouse_dag"
        and cell.configuration["T"] == 20
        and cell.configuration["seed"] == 1
        and cell.configuration["page_size"] == 16
    }
    assert controls["lazy"]["relaxation_completions"] == 64
    assert controls["lazy"]["completion_polishes"] == 8
    assert controls["eager"]["relaxation_completions"] == 0
    assert controls["eager"]["completion_polishes"] == 0
    assert controls["no-strong-branch"]["lookahead_groups"] == 0
    assert controls["no-violation"]["violation_branching"] is False
    assert controls["no-route-screen"]["primal_heuristic_candidates"] == 0


def test_wave_and_batch_controls_reach_suite_command_and_cell_record(
    tmp_path: Path,
):
    args = _args(
        tmp_path / "study",
        "--frontier-wave-size",
        "12",
        "--device-batch-size",
        "64",
        "--child-admission-budget",
        "5",
        "--adaptive-child-admission",
        "--no-prepared-node-rows",
        "--deterministic-bound-ordering",
        "--bound-order-quantum",
        "0.0005",
        "--record-anytime-trace",
        "--anytime-trace-max-points",
        "64",
        "--route-primal-rescue-lanes",
        "7",
        "--route-primal-rescue-iterations",
        "6000",
        "--route-primal-rescue-rho",
        "80",
        "--no-accept-validated-max-iter-primals",
        "--mixed-precision-probes",
        "--mixed-precision-polish",
        "--mixed-precision-polish-iterations",
        "240",
    )

    cell = study.build_cells(args)[0]

    assert cell.configuration["frontier_wave_size"] == 12
    assert cell.configuration["device_batch_size"] == 64
    assert cell.configuration["child_admission_budget"] == 5
    assert cell.configuration["adaptive_child_admission"] is True
    assert cell.configuration["prepared_node_rows"] is False
    assert cell.configuration["deterministic_bound_ordering"] is True
    assert cell.configuration["bound_order_quantum"] == 5e-4
    assert cell.configuration["record_anytime_trace"] is True
    assert cell.configuration["anytime_trace_max_points"] == 64
    assert cell.configuration["route_primal_rescue_lanes"] == 7
    assert cell.configuration["route_primal_rescue_iterations"] == 6000
    assert cell.configuration["route_primal_rescue_rho"] == 80.0
    assert cell.configuration["accept_validated_max_iter_primals"] is False
    assert cell.configuration["mixed_precision_probes"] is True
    assert cell.configuration["mixed_precision_polish"] is True
    assert cell.configuration["mixed_precision_polish_iterations"] == 240
    assert cell.command[cell.command.index("--frontier-wave-size") + 1] == "12"
    assert cell.command[cell.command.index("--device-batch-size") + 1] == "64"
    assert cell.command[cell.command.index("--child-admission-budget") + 1] == "5"
    assert "--adaptive-child-admission" in cell.command
    assert "--no-prepared-node-rows" in cell.command
    assert "--deterministic-bound-ordering" in cell.command
    assert cell.command[cell.command.index("--bound-order-quantum") + 1] == "0.0005"
    assert "--record-anytime-trace" in cell.command
    assert cell.command[cell.command.index("--anytime-trace-max-points") + 1] == "64"
    assert (
        cell.command[cell.command.index("--route-primal-rescue-lanes") + 1]
        == "7"
    )
    assert (
        cell.command[cell.command.index("--route-primal-rescue-iterations") + 1]
        == "6000"
    )
    assert (
        cell.command[cell.command.index("--route-primal-rescue-rho") + 1]
        == "80.0"
    )
    assert "--no-accept-validated-max-iter-primals" in cell.command
    assert "--mixed-precision-probes" in cell.command
    assert "--mixed-precision-polish" in cell.command
    assert (
        cell.command[
            cell.command.index("--mixed-precision-polish-iterations") + 1
        ]
        == "240"
    )

    disabled = study.build_cells(_args(tmp_path / "disabled"))[0]
    assert disabled.configuration["mixed_precision_polish"] is False
    assert disabled.configuration["adaptive_child_admission"] is False
    assert disabled.configuration["prepared_node_rows"] is True
    assert disabled.configuration["deterministic_bound_ordering"] is False
    assert disabled.configuration["bound_order_quantum"] == 1e-4
    assert disabled.configuration["record_anytime_trace"] is False
    assert disabled.configuration["anytime_trace_max_points"] == 8192
    assert disabled.configuration["route_primal_rescue_lanes"] == 0
    assert disabled.configuration["route_primal_rescue_iterations"] == 5000
    assert disabled.configuration["route_primal_rescue_rho"] == 100.0
    assert disabled.configuration["accept_validated_max_iter_primals"] is True
    assert "--no-adaptive-child-admission" in disabled.command
    assert "--prepared-node-rows" in disabled.command
    assert "--no-deterministic-bound-ordering" in disabled.command
    assert "--no-record-anytime-trace" in disabled.command
    assert "--accept-validated-max-iter-primals" in disabled.command
    assert disabled.configuration["mixed_precision_polish_iterations"] is None
    assert "--no-mixed-precision-polish" in disabled.command
    assert "--mixed-precision-polish-iterations" not in disabled.command


def test_study_rejects_polish_cap_above_full_budget(tmp_path: Path):
    with pytest.raises(SystemExit):
        _args(
            tmp_path / "invalid-cap",
            "--polish-iterations",
            "100",
            "--leaf-polish-iterations",
            "120",
            "--mixed-precision-polish-iterations",
            "121",
        )

    with pytest.raises(SystemExit):
        _args(
            tmp_path / "invalid-trace-cap",
            "--anytime-trace-max-points",
            "3",
        )

    for value in ("0", "-1", "nan", "inf", "not-a-float"):
        with pytest.raises(SystemExit):
            _args(
                tmp_path / f"invalid-quantum-{value}",
                "--bound-order-quantum",
                value,
            )

    for controls in (
        ("--route-primal-rescue-lanes", "-1"),
        (
            "--primal-heuristic-candidates",
            "2",
            "--route-primal-rescue-lanes",
            "3",
        ),
        ("--route-primal-rescue-iterations", "0"),
        ("--route-primal-rescue-rho", "0"),
        ("--route-primal-rescue-rho", "nan"),
        ("--route-primal-rescue-rho", "inf"),
    ):
        with pytest.raises(SystemExit):
            _args(tmp_path / "invalid-route-rescue", *controls)

    with pytest.raises(SystemExit):
        _args(
            tmp_path / "incompatible-route-ablation",
            "--variants",
            "no-route-screen",
            "--route-primal-rescue-lanes",
            "1",
        )


@pytest.mark.parametrize(
    "missing",
    (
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
    ),
)
def test_suite_capability_check_requires_anytime_controls(missing: str):
    with pytest.raises(RuntimeError, match=missing.removeprefix("--")):
        study._validate_suite_capabilities(
            _help_text().replace(missing, ""),
            ("lazy",),
        )


def test_child_manifest_validates_anytime_configuration_identity(tmp_path: Path):
    cell = study.build_cells(
        _args(
            tmp_path / "study",
            "--record-anytime-trace",
            "--anytime-trace-max-points",
            "64",
        )
    )[0]
    suite_args = suite.parse_args(cell.command[2:])
    arguments = suite._argument_record(suite_args)
    payload = {
        "schema_version": study.SUITE_SCHEMA_VERSION,
        "suite_id": "suite-test",
        "status": "completed",
        "arguments": arguments,
        "record_count": 2,
    }

    assert study._validate_suite_manifest(payload, cell) == ("suite-test", 2)
    arguments["anytime_trace_max_points"] = 63
    with pytest.raises(ValueError, match="anytime_trace_max_points"):
        study._validate_suite_manifest(payload, cell)
    arguments["anytime_trace_max_points"] = 64
    arguments["bound_order_quantum"] = 2e-4
    with pytest.raises(ValueError, match="bound_order_quantum"):
        study._validate_suite_manifest(payload, cell)
    arguments["bound_order_quantum"] = 1e-4
    arguments["route_primal_rescue_rho"] = 101.0
    with pytest.raises(ValueError, match="route_primal_rescue_rho"):
        study._validate_suite_manifest(payload, cell)
    arguments["route_primal_rescue_rho"] = 100.0
    arguments["accept_validated_max_iter_primals"] = False
    with pytest.raises(ValueError, match="accept_validated_max_iter_primals"):
        study._validate_suite_manifest(payload, cell)


@pytest.mark.parametrize(
    "missing",
    (
        "--no-mixed-precision-polish",
        "--mixed-precision-polish-iterations",
    ),
)
def test_suite_capability_check_requires_polish_controls(missing: str):
    help_text = _help_text().replace(missing, "")

    with pytest.raises(RuntimeError, match=missing.removeprefix("--")):
        study._validate_suite_capabilities(help_text, ("lazy",))


@pytest.mark.parametrize(
    ("variant", "missing"),
    (
        ("eager", "--completion-polishes"),
        ("no-strong-branch", "--lookahead-groups"),
        ("no-violation", "--no-violation-branching"),
        ("no-route-screen", "--primal-heuristic-candidates"),
    ),
)
def test_unsupported_ablation_fails_explicitly(variant: str, missing: str):
    help_text = _help_text().replace(missing, "")

    with pytest.raises(RuntimeError, match=variant):
        study._validate_suite_capabilities(help_text, (variant,))


def test_route_screen_ablation_requires_an_active_baseline(tmp_path: Path):
    with pytest.raises(SystemExit):
        _args(
            tmp_path / "study",
            "--variants",
            "lazy",
            "no-route-screen",
            "--primal-heuristic-attempts",
            "0",
        )


def test_dry_run_writes_atomic_plan_without_launching_suites(
    tmp_path: Path, monkeypatch, capsys
):
    output = tmp_path / "dry-study"
    monkeypatch.setattr(study, "_suite_help_text", lambda executable: _help_text())
    monkeypatch.setattr(study, "_git_provenance", _provenance)
    monkeypatch.setattr(
        study.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("dry-run launched a child suite"),
    )

    code = study.main(
        (
            "--output-dir",
            str(output),
            "--scenes",
            "warehouse_dag",
            "--T",
            "20",
            "32",
            "--seeds",
            "7",
            "--page-sizes",
            "16",
            "--node-limits",
            "64",
            "--probe-iterations",
            "80",
            "--variants",
            "lazy",
            "eager",
            "--backends",
            "cuda",
            "--dry-run",
        )
    )

    assert code == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == study.STUDY_SCHEMA_VERSION
    assert manifest["status"] == "dry_run"
    assert manifest["arguments"]["mixed_precision_polish"] is False
    assert manifest["arguments"]["mixed_precision_polish_iterations"] is None
    assert manifest["arguments"]["record_anytime_trace"] is False
    assert manifest["arguments"]["deterministic_bound_ordering"] is False
    assert manifest["arguments"]["bound_order_quantum"] == 1e-4
    assert manifest["arguments"]["anytime_trace_max_points"] == 8192
    assert manifest["arguments"]["route_primal_rescue_lanes"] == 0
    assert manifest["arguments"]["route_primal_rescue_iterations"] == 5000
    assert manifest["arguments"]["route_primal_rescue_rho"] == 100.0
    assert manifest["arguments"]["accept_validated_max_iter_primals"] is True
    assert manifest["cell_count"] == 4
    assert all(
        cell["configuration"]["mixed_precision_polish"] is False
        for cell in manifest["cells"]
    )
    assert all(
        cell["configuration"]["mixed_precision_polish_iterations"] is None
        for cell in manifest["cells"]
    )
    assert {cell["status"] for cell in manifest["cells"]} == {"planned"}
    assert all(
        Path(cell["suite_path"]).parent.name == cell["cell_id"]
        for cell in manifest["cells"]
    )
    assert not tuple(output.rglob("*.tmp"))
    assert "planned cells=4" in capsys.readouterr().out


def test_completed_cell_validates_child_manifest_and_records_status(
    tmp_path: Path, monkeypatch
):
    output = tmp_path / "study"
    provenance = _provenance()
    monkeypatch.setattr(study, "_suite_help_text", lambda executable: _help_text())
    monkeypatch.setattr(study, "_git_provenance", lambda: dict(provenance))

    def fake_run(command, *, cwd, stdout, stderr, text, check):
        del cwd, stderr, text, check
        output_index = command.index("--output-dir") + 1
        suite_path = Path(command[output_index])
        suite_path.mkdir(parents=True)
        arguments = {
            "scenes": ["warehouse_dag"],
            "seeds": [0],
            "backends": ["cpu"],
            "cold_repetitions": 0,
            "warm_repetitions": 2,
            "order_seed": 20260722,
            "T": 20,
            "page_size": 16,
            "frontier_wave_size": None,
            "device_batch_size": None,
            "child_admission_budget": None,
            "adaptive_child_admission": False,
            "prepared_node_rows": True,
            "deterministic_bound_ordering": False,
            "bound_order_quantum": 1e-4,
            "record_anytime_trace": False,
            "anytime_trace_max_points": 8192,
            "accept_validated_max_iter_primals": True,
            "route_primal_rescue_lanes": 0,
            "route_primal_rescue_iterations": 5000,
            "route_primal_rescue_rho": 100.0,
            "mixed_precision_probes": False,
            "mixed_precision_polish": False,
            "mixed_precision_polish_iterations": None,
            "max_nodes": 64,
            "probe_iterations": 80,
            "lookahead_groups": 1,
            "objective_tolerance": 1e-3,
            "relaxation_completions": 64,
            "completion_polishes": 8,
            "completion_max_unresolved_events": 0,
            "violation_branching": True,
            "polish_iterations": 900,
            "leaf_polish_iterations": 900,
            "sampled_only": False,
        }
        payload = {
            "schema_version": study.SUITE_SCHEMA_VERSION,
            "suite_id": "suite-test",
            "status": "completed",
            "arguments": arguments,
            "record_count": 2,
        }
        (suite_path / "manifest.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        (suite_path / "records.jsonl").write_text("{}\n{}\n", encoding="utf-8")
        stdout.write("completed\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(study.subprocess, "run", fake_run)

    assert study.main(tuple(str(value) for value in (
        "--output-dir", output,
        "--scenes", "warehouse_dag",
        "--T", 20,
        "--seeds", 0,
        "--page-sizes", 16,
        "--node-limits", 64,
        "--probe-iterations", 80,
        "--backends", "cpu",
        "--cold-repetitions", 0,
        "--warm-repetitions", 2,
    ))) == 0

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["cell_count"] == 1
    cell = manifest["cells"][0]
    assert cell["status"] == "completed"
    assert cell["suite_id"] == "suite-test"
    assert cell["record_count"] == 2
    assert cell["suite_manifest_sha256"]
    assert cell["suite_records_sha256"]
    assert cell["log_sha256"]


def test_nonempty_output_is_never_overwritten(tmp_path: Path, monkeypatch):
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError, match="nonempty"):
        study.main(("--output-dir", str(output), "--dry-run"))

    assert marker.read_text(encoding="utf-8") == "keep"


def test_source_change_invalidates_a_completed_child_process(
    tmp_path: Path, monkeypatch
):
    args = _args(tmp_path / "source-change")
    cell = study.build_cells(args)[0]
    monkeypatch.setattr(
        study.subprocess,
        "run",
        lambda *arguments, **keywords: SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(study, "_git_provenance", lambda: _provenance("b"))

    with pytest.raises(RuntimeError, match="source state changed"):
        study._run_cell(cell, source_provenance=_provenance("a"))
