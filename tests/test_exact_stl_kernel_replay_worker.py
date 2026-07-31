from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.exact_stl_kernel_replay_worker import (
    ReplayWorkloadError,
    _counter_delta,
    _load_workload,
    _make_workload,
    _output_summary,
    _prepared_problem_fingerprint,
    _replay_inputs,
    _sha256_json,
    parse_args,
)
from primal_dual_ilqr.maps_rss import BaseQP, MapsStatus
from primal_dual_ilqr.stl_event_graph import (
    EventGraphTask,
    TemporalEvent,
    box_predicate,
    compile_witness_probe_basis,
    prepare_witness_rows,
)
from primal_dual_ilqr.stl_theory import (
    build_event_domain_model,
    propagate_domains,
    root_assignment,
)


jax.config.update("jax_enable_x64", True)


def _problem():
    horizon = 2
    task = EventGraphTask(
        name="kernel-replay-test",
        horizon=horizon,
        state_dim=4,
        control_dim=2,
        dt=1.0,
        events=(
            TemporalEvent(
                "target",
                (1, 2),
                1,
                (
                    box_predicate("left", (-0.5, 0.0), (0.2, 0.2)),
                    box_predicate("right", (0.5, 0.0), (0.2, 0.2)),
                ),
            ),
        ),
    )
    base = BaseQP(
        Q=jnp.tile(jnp.eye(4, dtype=jnp.float64)[None], (horizon + 1, 1, 1)),
        q=jnp.zeros((horizon + 1, 4), dtype=jnp.float64),
        R=jnp.tile(jnp.eye(2, dtype=jnp.float64)[None], (horizon, 1, 1)),
        r=jnp.zeros((horizon, 2), dtype=jnp.float64),
        M=jnp.zeros((horizon, 4, 2), dtype=jnp.float64),
        A=jnp.tile(jnp.eye(4, dtype=jnp.float64)[None], (horizon, 1, 1)),
        B=jnp.zeros((horizon, 4, 2), dtype=jnp.float64),
        c=jnp.zeros((horizon + 1, 4), dtype=jnp.float64),
    )
    model = build_event_domain_model(task, base=base)
    root = propagate_domains(model, root_assignment(model))
    assert not root.conflict
    basis = compile_witness_probe_basis(base, task)
    prepared = prepare_witness_rows(basis, model)
    runtime = SimpleNamespace(
        jax=SimpleNamespace(device_get=lambda value: np.asarray(value)),
        numpy=np,
    )
    fingerprint = _prepared_problem_fingerprint(
        base,
        prepared,
        task=task,
        scene="unit",
        horizon=horizon,
        seed=3,
        runtime=runtime,
    )
    return task, base, model, root.state, prepared, fingerprint


def _workload():
    task, _, model, root, prepared, fingerprint = _problem()
    payload = _make_workload(
        scene="unit",
        horizon=2,
        seed=3,
        page_size=2,
        lane_limit=3,
        need_full_frequency=2,
        model=model,
        root_state=root,
        task=task,
        prepared=prepared,
        prepared_problem_sha256=fingerprint,
        solver_config_sha256="config-sha",
    )
    return payload, task, model, prepared, fingerprint


def test_workload_fixes_pages_masks_normalized_selections_and_need_full(tmp_path):
    workload, task, model, prepared, fingerprint = _workload()

    assert workload["schema_version"].endswith("-v1")
    assert workload["lane_count"] == 3
    assert [page["actual"] for page in workload["pages"]] == [2, 1]
    assert [
        flag for page in workload["pages"] for flag in page["need_full"]
    ] == [True, False, True]
    assert workload["workload_sha256"] == _sha256_json(
        {
            key: value
            for key, value in workload.items()
            if key != "workload_sha256"
        }
    )

    path = tmp_path / "workload.json"
    path.write_text(json.dumps(workload), encoding="utf-8")
    loaded = _load_workload(path)
    selections, need_full = _replay_inputs(
        loaded,
        scene="unit",
        horizon=2,
        seed=3,
        page_size=2,
        prepared_problem_sha256=fingerprint,
        solver_config_sha256="config-sha",
        task=task,
        model=model,
        prepared=prepared,
    )

    recorded_indices = tuple(
        tuple(page_indices)
        for page in workload["pages"]
        for page_indices in page["option_indices"]
    )
    assert tuple(tuple(map(int, item.option_indices)) for item in selections) == (
        recorded_indices
    )
    assert need_full == (True, False, True)


def test_workload_rejects_sha_problem_and_normalization_mismatches(tmp_path):
    workload, task, model, prepared, fingerprint = _workload()
    path = tmp_path / "workload.json"
    corrupted = deepcopy(workload)
    corrupted["pages"][0]["need_full"][0] = False
    path.write_text(json.dumps(corrupted), encoding="utf-8")

    with pytest.raises(ReplayWorkloadError, match="SHA-256"):
        _load_workload(path)
    with pytest.raises(ReplayWorkloadError, match="prepared_problem_sha256"):
        _replay_inputs(
            workload,
            scene="unit",
            horizon=2,
            seed=3,
            page_size=2,
            prepared_problem_sha256="different",
            solver_config_sha256="config-sha",
            task=task,
            model=model,
            prepared=prepared,
        )
    with pytest.raises(ReplayWorkloadError, match="solver_config_sha256"):
        _replay_inputs(
            workload,
            scene="unit",
            horizon=2,
            seed=3,
            page_size=2,
            prepared_problem_sha256=fingerprint,
            solver_config_sha256="different",
            task=task,
            model=model,
            prepared=prepared,
        )

    wrong_selection = deepcopy(workload)
    wrong_selection["pages"][0]["option_indices"][0][0] = 0
    core = {
        key: value
        for key, value in wrong_selection.items()
        if key != "workload_sha256"
    }
    wrong_selection["workload_sha256"] = _sha256_json(core)
    with pytest.raises(ReplayWorkloadError, match="normalized"):
        _replay_inputs(
            wrong_selection,
            scene="unit",
            horizon=2,
            seed=3,
            page_size=2,
            prepared_problem_sha256=fingerprint,
            solver_config_sha256="config-sha",
            task=task,
            model=model,
            prepared=prepared,
        )


def test_output_summary_records_discrete_status_and_certificate_work():
    evaluations = (
        SimpleNamespace(
            status=MapsStatus.QP_INFEASIBLE,
            certified=True,
            numerical_conflict=False,
            lower_bound=None,
        ),
        SimpleNamespace(
            status=MapsStatus.MAX_ITER,
            certified=False,
            numerical_conflict=False,
            lower_bound=1.25,
        ),
    )
    solver = SimpleNamespace(
        _materialize_probe_rows=lambda row: row,
        _certificate_problem_fingerprint=(
            lambda base, rows, task, eps: f"certificate-{rows}"
        ),
    )

    summary = _output_summary(
        evaluations,
        ("row-a", "row-b"),
        task=object(),
        base=object(),
        eps_infeas=1e-7,
        solver=solver,
    )

    assert summary["status_counts"] == {"MAX_ITER": 1, "QP_INFEASIBLE": 1}
    assert summary["certified_lanes"] == 1
    assert summary["valid_lower_bound_lanes"] == 1
    assert summary["certificate_fingerprints"] == [
        {"lane": 0, "problem_sha256": "certificate-row-a"}
    ]
    assert len(summary["discrete_output_sha256"]) == 64
    assert _counter_delta(
        {"probe_lanes": 7, "probe_batches": 2},
        {"probe_lanes": 10, "probe_batches": 3, "padded_lanes": 1},
    ) == {"padded_lanes": 1, "probe_batches": 1, "probe_lanes": 3}


def test_parser_requires_existing_manifest_unless_creation_is_requested(tmp_path):
    common = [
        "--output-json",
        str(tmp_path / "output.json"),
        "--workload-json",
        str(tmp_path / "workload.json"),
        "--suite-id",
        "unit",
        "--job-id",
        "cpu-unit",
        "--requested-backend",
        "cpu",
        "--timing-mode",
        "warm",
        "--scene",
        "multi_task_merge",
    ]

    with pytest.raises(SystemExit):
        parse_args(common)
    parsed = parse_args([*common, "--create-workload"])
    assert parsed.create_workload is True
    assert parsed.mixed_precision_probes is True

    with pytest.raises(SystemExit):
        parse_args(
            [
                *common,
                "--create-workload",
                "--requested-backend",
                "cuda",
            ]
        )

    parsed.workload_json.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        parse_args([*common, "--create-workload"])

    parsed.output_json.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        parse_args(common)
