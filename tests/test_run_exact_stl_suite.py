from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import exact_stl_benchmark_worker as worker
from experiments import run_exact_stl_suite as suite


def test_suite_registers_the_alternating_service_gate_family():
    assert {
        "alternating_service_gate_high",
        "alternating_service_gate_mid",
        "alternating_service_gate_low",
    } <= set(suite.SCENES)


def _suite_args(tmp_path: Path, *extra: str):
    return suite.parse_args(
        (
            "--output-dir",
            str(tmp_path),
            "--scenes",
            "warehouse_dag",
            "moving_until",
            "--seeds",
            "3",
            "4",
            "--backends",
            "cpu",
            "cuda",
            "--cold-repetitions",
            "2",
            "--warm-repetitions",
            "3",
            *extra,
        )
    )


def test_coordinator_has_no_jax_or_project_imports():
    source = Path(suite.__file__).read_text(encoding="utf-8")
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


def test_build_jobs_uses_fresh_cold_workers_and_one_warm_worker_per_cell(
    tmp_path: Path,
):
    args = _suite_args(tmp_path)
    jobs = suite.build_jobs(args, suite_id="suite-test")

    # 2 backends x 2 scenes x 2 seeds x (2 cold processes + 1 warm process).
    assert len(jobs) == 24
    cold = [job for job in jobs if job.timing_mode == "cold"]
    warm = [job for job in jobs if job.timing_mode == "warm"]
    assert len(cold) == 16
    assert len(warm) == 8
    assert all(job.repetitions == 1 for job in cold)
    assert all(job.repetitions == 3 for job in warm)
    assert len({job.output_json for job in jobs}) == len(jobs)
    for job in jobs:
        assert job.command[0] == str(args.python_executable)
        assert job.command[job.command.index("--requested-backend") + 1] == job.backend
        assert job.command[job.command.index("--timing-mode") + 1] == job.timing_mode


def test_wave_and_batch_controls_reach_worker_commands(tmp_path: Path):
    args = _suite_args(
        tmp_path,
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

    for job in suite.build_jobs(args, suite_id="suite-test"):
        assert job.command[job.command.index("--frontier-wave-size") + 1] == "12"
        assert job.command[job.command.index("--device-batch-size") + 1] == "64"
        assert job.command[job.command.index("--child-admission-budget") + 1] == "5"
        assert "--adaptive-child-admission" in job.command
        assert "--no-prepared-node-rows" in job.command
        assert "--deterministic-bound-ordering" in job.command
        assert job.command[job.command.index("--bound-order-quantum") + 1] == "0.0005"
        assert job.deterministic_bound_ordering is True
        assert job.bound_order_quantum == 5e-4
        assert "--record-anytime-trace" in job.command
        assert job.command[job.command.index("--anytime-trace-max-points") + 1] == "64"
        assert job.record_anytime_trace is True
        assert job.anytime_trace_max_points == 64
        assert job.route_primal_rescue_lanes == 7
        assert job.route_primal_rescue_iterations == 6000
        assert job.route_primal_rescue_rho == 80.0
        assert job.accept_validated_max_iter_primals is False
        assert "--no-accept-validated-max-iter-primals" in job.command
        assert (
            job.command[job.command.index("--route-primal-rescue-lanes") + 1]
            == "7"
        )
        assert (
            job.command[job.command.index("--route-primal-rescue-iterations") + 1]
            == "6000"
        )
        assert (
            job.command[job.command.index("--route-primal-rescue-rho") + 1]
            == "80.0"
        )
        assert "--mixed-precision-probes" in job.command
        assert "--mixed-precision-polish" in job.command
        assert (
            job.command[job.command.index("--mixed-precision-polish-iterations") + 1]
            == "240"
        )

    assert suite._argument_record(args)["mixed_precision_polish"] is True
    assert suite._argument_record(args)["adaptive_child_admission"] is True
    assert suite._argument_record(args)["prepared_node_rows"] is False
    assert suite._argument_record(args)["deterministic_bound_ordering"] is True
    assert suite._argument_record(args)["bound_order_quantum"] == 5e-4
    assert suite._argument_record(args)["record_anytime_trace"] is True
    assert suite._argument_record(args)["anytime_trace_max_points"] == 64
    assert suite._argument_record(args)["route_primal_rescue_lanes"] == 7
    assert (
        suite._argument_record(args)["route_primal_rescue_iterations"]
        == 6000
    )
    assert suite._argument_record(args)["route_primal_rescue_rho"] == 80.0
    assert (
        suite._argument_record(args)["accept_validated_max_iter_primals"]
        is False
    )
    assert (
        suite._argument_record(args)["mixed_precision_polish_iterations"]
        == 240
    )


def test_wave_and_batch_controls_default_to_legacy_page_size(tmp_path: Path):
    args = _suite_args(tmp_path)
    command = suite.build_jobs(args, suite_id="suite-test")[0].command

    assert args.frontier_wave_size is None
    assert args.device_batch_size is None
    assert args.child_admission_budget is None
    assert "--frontier-wave-size" not in command
    assert "--device-batch-size" not in command
    assert "--child-admission-budget" not in command
    assert "--no-adaptive-child-admission" in command
    assert "--prepared-node-rows" in command
    assert "--no-deterministic-bound-ordering" in command
    assert command[command.index("--bound-order-quantum") + 1] == "0.0001"
    assert "--no-record-anytime-trace" in command
    assert command[command.index("--anytime-trace-max-points") + 1] == "8192"
    assert command[command.index("--route-primal-rescue-lanes") + 1] == "0"
    assert (
        command[command.index("--route-primal-rescue-iterations") + 1]
        == "5000"
    )
    assert command[command.index("--route-primal-rescue-rho") + 1] == "100.0"
    assert args.accept_validated_max_iter_primals is True
    assert "--accept-validated-max-iter-primals" in command
    assert "--no-mixed-precision-probes" in command
    assert args.mixed_precision_polish is False
    assert "--no-mixed-precision-polish" in command
    assert args.mixed_precision_polish_iterations is None
    assert "--mixed-precision-polish-iterations" not in command


def test_worker_parses_independent_wave_and_batch_controls(tmp_path: Path):
    args = worker.parse_args(
        (
            "--output-json",
            str(tmp_path / "out.json"),
            "--suite-id",
            "suite",
            "--job-id",
            "job",
            "--requested-backend",
            "cpu",
            "--timing-mode",
            "cold",
            "--scene",
            "warehouse_dag",
            "--frontier-wave-size",
            "8",
            "--device-batch-size",
            "32",
            "--child-admission-budget",
            "3",
            "--adaptive-child-admission",
            "--no-prepared-node-rows",
            "--deterministic-bound-ordering",
            "--bound-order-quantum",
            "0.0005",
            "--route-primal-rescue-lanes",
            "6",
            "--route-primal-rescue-iterations",
            "4000",
            "--route-primal-rescue-rho",
            "75",
            "--no-accept-validated-max-iter-primals",
            "--mixed-precision-probes",
            "--mixed-precision-polish",
            "--mixed-precision-polish-iterations",
            "240",
        )
    )

    assert args.frontier_wave_size == 8
    assert args.device_batch_size == 32
    assert args.child_admission_budget == 3
    assert args.adaptive_child_admission is True
    assert args.prepared_node_rows is False
    assert args.deterministic_bound_ordering is True
    assert args.bound_order_quantum == 5e-4
    assert args.route_primal_rescue_lanes == 6
    assert args.route_primal_rescue_iterations == 4000
    assert args.route_primal_rescue_rho == 75.0
    assert args.accept_validated_max_iter_primals is False
    assert args.mixed_precision_probes is True
    assert args.mixed_precision_polish is True
    assert args.mixed_precision_polish_iterations == 240

    disabled = worker.parse_args(
        (
            "--output-json",
            str(tmp_path / "disabled.json"),
            "--suite-id",
            "suite",
            "--job-id",
            "disabled",
            "--requested-backend",
            "cpu",
            "--timing-mode",
            "cold",
            "--scene",
            "warehouse_dag",
            "--no-mixed-precision-polish",
        )
    )
    assert disabled.mixed_precision_polish is False
    assert disabled.mixed_precision_polish_iterations is None
    assert disabled.adaptive_child_admission is False
    assert disabled.prepared_node_rows is True
    assert disabled.deterministic_bound_ordering is False
    assert disabled.bound_order_quantum == 1e-4
    assert disabled.route_primal_rescue_lanes == 0
    assert disabled.route_primal_rescue_iterations == 5000
    assert disabled.route_primal_rescue_rho == 100.0
    assert disabled.accept_validated_max_iter_primals is True


def test_benchmark_clis_reject_polish_cap_above_full_budget(tmp_path: Path):
    with pytest.raises(SystemExit):
        _suite_args(
            tmp_path,
            "--polish-iterations",
            "100",
            "--leaf-polish-iterations",
            "120",
            "--mixed-precision-polish-iterations",
            "121",
        )


@pytest.mark.parametrize("value", ("0", "-1", "nan", "inf", "not-a-float"))
def test_benchmark_clis_reject_invalid_bound_order_quantum(
    tmp_path: Path,
    value: str,
):
    with pytest.raises(SystemExit):
        _suite_args(tmp_path / "suite", "--bound-order-quantum", value)
    with pytest.raises(SystemExit):
        worker.parse_args(
            (
                "--output-json",
                str(tmp_path / "worker.json"),
                "--suite-id",
                "suite",
                "--job-id",
                "job",
                "--requested-backend",
                "cpu",
                "--timing-mode",
                "cold",
                "--scene",
                "warehouse_dag",
                "--bound-order-quantum",
                value,
            )
        )

    with pytest.raises(SystemExit):
        worker.parse_args(
            (
                "--output-json",
                str(tmp_path / "out.json"),
                "--suite-id",
                "suite",
                "--job-id",
                "job",
                "--requested-backend",
                "cpu",
                "--timing-mode",
                "cold",
                "--scene",
                "warehouse_dag",
                "--polish-iterations",
                "100",
                "--leaf-polish-iterations",
                "120",
                "--mixed-precision-polish-iterations",
                "121",
            )
        )


@pytest.mark.parametrize(
    "arguments",
    (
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
    ),
)
def test_benchmark_clis_reject_invalid_route_primal_rescue_controls(
    tmp_path: Path,
    arguments: tuple[str, ...],
):
    with pytest.raises(SystemExit):
        _suite_args(tmp_path / "suite", *arguments)
    with pytest.raises(SystemExit):
        worker.parse_args(
            (
                "--output-json",
                str(tmp_path / "worker.json"),
                "--suite-id",
                "suite",
                "--job-id",
                "job",
                "--requested-backend",
                "cpu",
                "--timing-mode",
                "cold",
                "--scene",
                "warehouse_dag",
                *arguments,
            )
        )

def test_worker_environment_overrides_backend_before_process_start():
    environment = suite._worker_environment(
        "cuda",
        {"JAX_PLATFORMS": "cpu", "UNCHANGED": "yes"},
        compilation_cache_dir=Path("isolated-cache"),
    )

    assert environment["JAX_PLATFORMS"] == "cuda"
    assert environment["JAX_ENABLE_X64"] == "true"
    assert environment["JAX_COMPILATION_CACHE_DIR"] == "isolated-cache"
    assert environment["UNCHANGED"] == "yes"


def test_backend_verification_accepts_jax_gpu_name_for_cuda():
    worker._assert_backend(
        "cuda",
        configured_platforms="cuda",
        default_backend="gpu",
        device_platforms=("gpu",),
        x64_enabled=True,
        fp64_dtype="float64",
    )


@pytest.mark.parametrize(
    ("updates", "message"),
    (
        ({"configured_platforms": "cpu"}, "JAX_PLATFORMS"),
        ({"default_backend": "cpu"}, "default backend mismatch"),
        ({"device_platforms": ("cpu",)}, "device mismatch"),
        ({"x64_enabled": False}, "requires JAX FP64"),
        ({"fp64_dtype": "float32"}, "requires JAX FP64"),
    ),
)
def test_backend_verification_fails_closed(updates, message):
    values = {
        "configured_platforms": "cuda",
        "default_backend": "gpu",
        "device_platforms": ("gpu",),
        "x64_enabled": True,
        "fp64_dtype": "float64",
    }
    values.update(updates)

    with pytest.raises(worker.BackendMismatch, match=message):
        worker._assert_backend("cuda", **values)


def test_worker_rejects_multiple_cold_repetitions(tmp_path: Path):
    with pytest.raises(SystemExit):
        worker.parse_args(
            (
                "--output-json",
                str(tmp_path / "out.json"),
                "--suite-id",
                "suite",
                "--job-id",
                "job",
                "--requested-backend",
                "cpu",
                "--timing-mode",
                "cold",
                "--repetitions",
                "2",
                "--scene",
                "warehouse_dag",
            )
        )


def test_warm_worker_runs_one_untimed_warmup_then_all_repetitions(monkeypatch):
    calls: list[int] = []
    captured: list[dict] = []

    class FakeSolver:
        @staticmethod
        def solve_event_stl_miqp(base, task, config):
            del base, task, config
            calls.append(len(calls))
            return object()

    args = SimpleNamespace(
        requested_backend="cpu",
        timing_mode="warm",
        repetitions=3,
        repetition_offset=5,
        suite_id="suite",
        job_id="job",
    )
    runtime = SimpleNamespace(
        jax=SimpleNamespace(block_until_ready=lambda value: value)
    )
    monkeypatch.setattr(worker, "_load_runtime", lambda backend: runtime)
    monkeypatch.setattr(
        worker,
        "_build_problem",
        lambda parsed, loaded: (
            "task",
            "base",
            "config",
            FakeSolver,
            1.0,
            {"logical_group_count": 3},
        ),
    )
    monkeypatch.setattr(worker, "_block_result", lambda loaded, result: None)
    monkeypatch.setattr(worker, "_environment_record", lambda loaded: {"env": 1})
    monkeypatch.setattr(worker, "_git_provenance", lambda: {"revision": "a" * 40})

    def fake_record(**keywords):
        captured.append(keywords)
        return {"repetition": keywords["repetition"]}

    monkeypatch.setattr(worker, "_result_record", fake_record)

    payload = worker.run_worker(args)

    assert len(calls) == 4
    assert [record["repetition"] for record in payload["records"]] == [5, 6, 7]
    assert all(item["timing_mode"] == "warm" for item in captured)
    assert all(item["warmup_solver_seconds"] is not None for item in captured)
    assert all(
        item["task_complexity"] == {"logical_group_count": 3}
        for item in captured
    )


def test_warm_worker_reuses_one_prepared_problem(monkeypatch):
    prepare_calls: list[tuple[object, object, object]] = []
    solve_sessions: list[int] = []
    captured: list[dict] = []

    class FakePrepared:
        def solve(self, base):
            assert base == "base"
            solve_sessions.append(id(self))
            return object()

    class FakeSolver:
        @staticmethod
        def prepare_event_stl_miqp(base, task, config):
            prepare_calls.append((base, task, config))
            return FakePrepared()

        @staticmethod
        def solve_event_stl_miqp(base, task, config):
            raise AssertionError("prepared worker must not call the fresh solver")

    args = SimpleNamespace(
        requested_backend="cpu",
        timing_mode="warm",
        repetitions=2,
        repetition_offset=0,
        suite_id="suite",
        job_id="job",
        reuse_prepared_problem=True,
    )
    runtime = SimpleNamespace(
        jax=SimpleNamespace(block_until_ready=lambda value: value)
    )
    monkeypatch.setattr(worker, "_load_runtime", lambda backend: runtime)
    monkeypatch.setattr(
        worker,
        "_build_problem",
        lambda parsed, loaded: (
            "task",
            "base",
            "config",
            FakeSolver,
            1.0,
            {"logical_group_count": 3},
        ),
    )
    monkeypatch.setattr(worker, "_block_result", lambda loaded, result: None)
    monkeypatch.setattr(worker, "_environment_record", lambda loaded: {"env": 1})
    monkeypatch.setattr(worker, "_git_provenance", lambda: {"revision": "a" * 40})

    def fake_record(**keywords):
        captured.append(keywords)
        return {"repetition": keywords["repetition"]}

    monkeypatch.setattr(worker, "_result_record", fake_record)

    payload = worker.run_worker(args)

    assert prepare_calls == [("base", "task", "config")]
    assert len(solve_sessions) == 3
    assert len(set(solve_sessions)) == 1
    assert payload["prepared_problem_setup_seconds"] is not None
    assert all(
        item["prepared_problem_setup_seconds"] is not None for item in captured
    )


def test_atomic_json_and_jsonl_replace_complete_files(tmp_path: Path):
    json_path = tmp_path / "worker.json"
    jsonl_path = tmp_path / "records.jsonl"

    worker._atomic_write_json(json_path, {"step": 1, "value": float("inf")})
    worker._atomic_write_json(json_path, {"step": 2})
    suite._write_jsonl(jsonl_path, ({"record": 1}, {"record": 2}))

    assert json.loads(json_path.read_text(encoding="utf-8")) == {"step": 2}
    assert [json.loads(line) for line in jsonl_path.read_text().splitlines()] == [
        {"record": 1},
        {"record": 2},
    ]
    assert not tuple(tmp_path.glob("*.tmp"))


def test_run_job_sets_backend_and_validates_worker_records(tmp_path, monkeypatch):
    args = suite.parse_args(
        (
            "--output-dir",
            str(tmp_path),
            "--scenes",
            "warehouse_dag",
            "--seeds",
            "7",
            "--backends",
            "cuda",
            "--cold-repetitions",
            "1",
            "--warm-repetitions",
            "0",
        )
    )
    job = next(
        job
        for job in suite.build_jobs(args, suite_id="suite-test")
        if job.timing_mode == "cold"
    )
    observed_environment = {}

    def fake_run(command, *, cwd, env, stdout, stderr, text, check):
        del command, cwd, stderr, text, check
        observed_environment.update(env)
        payload = {
            "schema_version": suite.WORKER_OUTPUT_SCHEMA_VERSION,
            "suite_id": "suite-test",
            "job_id": job.job_id,
            "timing_mode": "cold",
            "requested_backend": "cuda",
            "records": [
                {
                    "schema_version": suite.RECORD_SCHEMA_VERSION,
                    "suite_id": "suite-test",
                    "job_id": job.job_id,
                    "timing_mode": "cold",
                    "requested_backend": "cuda",
                    "scene": "warehouse_dag",
                    "seed": 7,
                    "repetition": 0,
                    "solver_config": {
                        "mixed_precision_polish_iterations": None,
                        "deterministic_bound_ordering": False,
                        "bound_order_quantum": 1e-4,
                        "record_anytime_trace": False,
                        "anytime_trace_max_points": 8192,
                        "accept_validated_max_iter_primals": True,
                        "route_primal_rescue_lanes": 0,
                        "route_primal_rescue_iterations": 5000,
                        "route_primal_rescue_rho": 100.0,
                    },
                    "anytime_trace": None,
                }
            ],
        }
        job.output_json.parent.mkdir(parents=True, exist_ok=True)
        job.output_json.write_text(json.dumps(payload), encoding="utf-8")
        stdout.write("completed\n")
        return SimpleNamespace(returncode=0)

    provenance = {
        "revision": "a" * 40,
        "tracked_dirty": False,
        "tracked_diff_sha256": "b" * 64,
        "benchmark_source_sha256": "c" * 64,
    }
    monkeypatch.setattr(suite.subprocess, "run", fake_run)
    monkeypatch.setattr(suite, "_git_provenance", lambda: dict(provenance))

    result, records = suite._run_job(
        job,
        suite_id="suite-test",
        source_provenance=provenance,
    )

    assert result["status"] == "completed"
    assert result["record_count"] == 1
    assert records[0]["requested_backend"] == "cuda"
    assert observed_environment["JAX_PLATFORMS"] == "cuda"
    assert observed_environment["JAX_ENABLE_X64"] == "true"
    assert observed_environment["JAX_COMPILATION_CACHE_DIR"].endswith(job.job_id)


def test_suite_rejects_worker_record_with_wrong_polish_cap(tmp_path: Path):
    args = suite.parse_args(
        (
            "--output-dir",
            str(tmp_path),
            "--scenes",
            "warehouse_dag",
            "--seeds",
            "7",
            "--backends",
            "cpu",
            "--cold-repetitions",
            "1",
            "--warm-repetitions",
            "0",
            "--mixed-precision-polish-iterations",
            "240",
        )
    )
    job = suite.build_jobs(args, suite_id="suite-test")[0]
    record = {
        "schema_version": suite.RECORD_SCHEMA_VERSION,
        "suite_id": "suite-test",
        "job_id": job.job_id,
        "timing_mode": "cold",
        "requested_backend": "cpu",
        "scene": "warehouse_dag",
        "seed": 7,
        "repetition": 0,
        "solver_config": {"mixed_precision_polish_iterations": 241},
    }
    payload = {
        "schema_version": suite.WORKER_OUTPUT_SCHEMA_VERSION,
        "suite_id": "suite-test",
        "job_id": job.job_id,
        "timing_mode": "cold",
        "requested_backend": "cpu",
        "records": [record],
    }

    with pytest.raises(ValueError, match="polish iteration mismatch"):
        suite._validate_worker_payload(payload, job, "suite-test")


def test_suite_validates_requested_anytime_trace_identity(tmp_path: Path):
    args = _suite_args(
        tmp_path,
        "--record-anytime-trace",
        "--anytime-trace-max-points",
        "64",
    )
    job = next(
        job
        for job in suite.build_jobs(args, suite_id="suite-test")
        if job.timing_mode == "cold"
    )
    record = {
        "schema_version": suite.RECORD_SCHEMA_VERSION,
        "suite_id": "suite-test",
        "job_id": job.job_id,
        "timing_mode": job.timing_mode,
        "requested_backend": job.backend,
        "scene": job.scene,
        "seed": job.seed,
        "repetition": job.repetition_offset,
        "solver_config": {
            "mixed_precision_polish_iterations": None,
            "deterministic_bound_ordering": False,
            "bound_order_quantum": 1e-4,
            "record_anytime_trace": True,
            "anytime_trace_max_points": 64,
            "accept_validated_max_iter_primals": True,
            "route_primal_rescue_lanes": 0,
            "route_primal_rescue_iterations": 5000,
            "route_primal_rescue_rho": 100.0,
        },
        "anytime_trace": None,
    }
    payload = {
        "schema_version": suite.WORKER_OUTPUT_SCHEMA_VERSION,
        "suite_id": "suite-test",
        "job_id": job.job_id,
        "timing_mode": job.timing_mode,
        "requested_backend": job.backend,
        "records": [record],
    }

    with pytest.raises(ValueError, match="missing its requested trace"):
        suite._validate_worker_payload(payload, job, "suite-test")
    record["anytime_trace"] = {
        "schema_version": suite.ANYTIME_TRACE_SCHEMA_VERSION,
        "max_points": 63,
        "point_count": 0,
        "points": [],
    }
    with pytest.raises(ValueError, match="trace identity mismatch"):
        suite._validate_worker_payload(payload, job, "suite-test")
    record["solver_config"]["deterministic_bound_ordering"] = True
    with pytest.raises(ValueError, match="deterministic bound ordering"):
        suite._validate_worker_payload(payload, job, "suite-test")

    record["solver_config"]["deterministic_bound_ordering"] = False
    record["solver_config"]["route_primal_rescue_rho"] = 101.0
    with pytest.raises(ValueError, match="route primal rescue"):
        suite._validate_worker_payload(payload, job, "suite-test")

    record["solver_config"]["route_primal_rescue_rho"] = 100.0
    record["solver_config"]["accept_validated_max_iter_primals"] = False
    with pytest.raises(ValueError, match="max-iteration primal policy"):
        suite._validate_worker_payload(payload, job, "suite-test")


def test_worker_main_returns_nonzero_on_backend_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(
        worker,
        "run_worker",
        lambda args: (_ for _ in ()).throw(worker.BackendMismatch("wrong device")),
    )

    code = worker.main(
        (
            "--output-json",
            str(tmp_path / "out.json"),
            "--suite-id",
            "suite",
            "--job-id",
            "job",
            "--requested-backend",
            "cuda",
            "--timing-mode",
            "cold",
            "--scene",
            "warehouse_dag",
        )
    )

    assert code == 2
    assert not (tmp_path / "out.json").exists()


@dataclass(frozen=True)
class _NestedConfig:
    rho: tuple[float, ...]


def test_configuration_fingerprint_is_stable_for_dataclass_payload():
    first = {"page_size": 32, "maps": {"rho": (1.0,)}}
    second = {"maps": asdict(_NestedConfig((1.0,))), "page_size": 32}

    assert worker._configuration_fingerprint(first) == worker._configuration_fingerprint(
        second
    )
