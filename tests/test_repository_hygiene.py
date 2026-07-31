from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _tracked_source_files():
    ignored_dirs = {".git", "__pycache__", ".pytest_cache", "docs", "archive"}
    for path in ROOT.rglob("*.py"):
        if any(part in ignored_dirs for part in path.relative_to(ROOT).parts):
            continue
        if path.name == "test_repository_hygiene.py":
            continue
        yield path


def test_repository_has_no_checked_in_root_debug_traces():
    root_jsonl = sorted(path.name for path in ROOT.glob("*.jsonl"))

    assert root_jsonl == []


def test_source_does_not_reference_stale_external_solver_namespaces():
    offenders = []
    forbidden = (
        "mpx.primal_dual_ilqr",
        "gpu_sls.external",
    )
    for path in _tracked_source_files():
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                offenders.append(f"{path.relative_to(ROOT)}: {token}")

    assert offenders == []


def test_source_does_not_contain_patch_log_markers():
    offenders = []
    forbidden = ("[PATCH]", "[MODIFIED]", "[CHANGE]", "[FIX", "[NEW]")
    for path in _tracked_source_files():
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                offenders.append(f"{path.relative_to(ROOT)}: {token}")

    assert offenders == []
