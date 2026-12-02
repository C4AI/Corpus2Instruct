"""tools/checkout_paths.py: read-only diagnosis, explicit decisions and verification."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from corpus2instruct import paths

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "checkout_paths.py"


def _tool():
    spec = importlib.util.spec_from_file_location("checkout_paths", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def renamed_checkout(tmp_path: Path) -> tuple[Path, Path]:
    """A checkout renamed from ``sft-dataset-creator`` whose records keep the old root."""

    old = tmp_path / "sft-dataset-creator"
    checkout = tmp_path / "Corpus2Instruct"
    run = checkout / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "corpus-selected").mkdir()
    (run / "run.db").write_bytes(b"")
    (checkout / ".venv-muse-glimmer" / "bin").mkdir(parents=True)
    (checkout / ".venv-muse-glimmer" / "bin" / "python").write_text("", encoding="utf-8")
    (run / "plan.json").write_text(json.dumps({
        "corpus_snapshot": f"{old}/runs/r1/corpus-selected",
        "database_path": f"{old}/runs/r1/run.db",
        "notes": f"Traceback: File \"{old}/sft_dataset_creator/engine.py\", line 1",
        "docs": "https://developers.openai.com/api/docs/models/x",
    }), encoding="utf-8")
    (checkout / "runs" / "labeler.json").write_text(json.dumps({
        "primary": {"python": f"{old}/.venv-muse-glimmer/bin/python"},
        "model_cache_dir": ".cache/sft-dataset-creator/models",
        "elsewhere": "/scratch/other-machine/cache",
    }), encoding="utf-8")
    return checkout, old


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True, timeout=120)


def _report(*args: str) -> dict:
    return json.loads(_run(*args, "--json").stdout)


def test_diagnosis_is_read_only_reports_pending_work_and_exits_zero(renamed_checkout):
    checkout, old = renamed_checkout
    result = _run("--checkout", str(checkout), "--json")
    assert result.returncode == 0, result.stderr  # pending items are expected before a migration
    report = json.loads(result.stdout)
    [proposal] = report["proposals"]
    assert (proposal["from"], proposal["to"]) == (str(old), str(checkout))
    assert proposal["evidence"]["artefatos"] == 3
    assert proposal["origin"].startswith("só registros")  # nothing local proves it is this checkout
    assert proposal["examples"] == ["runs/labeler.json", "runs/r1/plan.json"]
    assert report["resolved_through_map"] == 0 and report["resolved_if_proposals_accepted"] == 3
    assert report["text_mentions_under_old_roots"] == 1
    assert [entry["path"] for entry in report["external_records"]] == ["/scratch/other-machine/cache"]
    assert any("sem decisão" in problem for problem in report["problems"])
    assert not (checkout / ".corpus2instruct").exists()


def test_a_link_to_the_checkout_marks_the_root_as_local(renamed_checkout):
    checkout, old = renamed_checkout
    old.symlink_to(checkout)
    [proposal] = _report("--checkout", str(checkout))["proposals"]
    assert proposal["origin"] == "este checkout"
    assert proposal["evidence"]["link para o checkout"] == 1


def test_apply_requires_explicit_decisions(renamed_checkout):
    checkout, _old = renamed_checkout
    refused = _run("apply", "--checkout", str(checkout))
    assert refused.returncode == 1 and "--old-root" in refused.stderr
    assert not (checkout / ".corpus2instruct").exists()


def test_apply_writes_a_map_both_packages_read_and_verify_accepts_it(renamed_checkout, monkeypatch):
    checkout, old = renamed_checkout
    applied = _run("apply", "--checkout", str(checkout), "--old-root", str(old))
    assert applied.returncode == 0, applied.stdout + applied.stderr
    map_file = checkout / ".corpus2instruct" / "path-map.json"
    payload = json.loads(map_file.read_text(encoding="utf-8"))
    assert payload["format"] == paths.MAP_FORMAT
    assert payload["mappings"] == [{"from": str(old), "to": str(checkout)}] and payload["ignored"] == []

    mapping = paths.PathMap.load(map_file)
    assert mapping.resolve(f"{old}/runs/r1/run.db") == f"{checkout}/runs/r1/run.db"
    sys.path.insert(0, str(ROOT / "tools" / "dataset_task_labeler"))
    try:
        from dataset_task_labeler import paths as labeler_paths
    finally:
        sys.path.pop(0)
    monkeypatch.setenv(labeler_paths.MAP_ENVIRONMENT_VARIABLE, str(map_file))
    labeler_paths.reset_active_map()
    try:
        assert labeler_paths.resolve_path(f"{old}/.venv-muse-glimmer/bin/python") == f"{checkout}/.venv-muse-glimmer/bin/python"
    finally:
        labeler_paths.reset_active_map()

    assert _run("verify", "--checkout", str(checkout)).returncode == 0
    old.symlink_to(checkout)
    present = _run("verify", "--checkout", str(checkout), "--require-old-roots-absent")
    assert present.returncode == 1 and "raízes antigas ainda existem" in present.stdout
    old.unlink()
    assert _run("verify", "--checkout", str(checkout), "--require-old-roots-absent").returncode == 0


def test_roots_of_other_hosts_are_proposed_and_can_be_declined(renamed_checkout):
    checkout, old = renamed_checkout
    other = "/srv/host-b/sft-dataset-creator"
    copied = checkout / "runs" / "copied-from-b"
    copied.mkdir()
    (copied / "run.db").write_bytes(b"")
    (copied / "plan.json").write_text(json.dumps({"database_path": f"{other}/runs/copied-from-b/run.db"}), encoding="utf-8")
    proposals = {item["from"]: item for item in _report("--checkout", str(checkout))["proposals"]}
    assert set(proposals) == {str(old), other}
    assert proposals[other]["origin"].startswith("só registros")
    assert _run("apply", "--checkout", str(checkout), "--old-root", str(old), "--ignore-root", other).returncode == 0
    report = _report("verify", "--checkout", str(checkout))
    assert report["ok"] and report["ignored"] == [other] and report["proposals"] == []
    assert f"{other}/runs/copied-from-b/run.db" in [entry["path"] for entry in report["external_records"]]
    conflict = _run("apply", "--checkout", str(checkout), "--old-root", other)
    assert conflict.returncode == 2 and "ignorada" in conflict.stderr


@pytest.mark.parametrize("root", ["/", "PARENT", "CHILD"])
def test_roots_that_contain_or_are_inside_the_checkout_are_refused(renamed_checkout, root):
    checkout, _old = renamed_checkout
    value = {"/": "/", "PARENT": str(checkout.parent), "CHILD": str(checkout / "runs")}[root]
    result = _run("apply", "--checkout", str(checkout), "--old-root", value)
    assert result.returncode == 2
    assert not (checkout / ".corpus2instruct").exists()


def test_verify_flags_environments_and_legacy_metadata_still_bound_to_the_old_root(renamed_checkout):
    checkout, old = renamed_checkout
    assert _run("apply", "--checkout", str(checkout), "--old-root", str(old)).returncode == 0
    (checkout / ".python" / "bin").mkdir(parents=True)
    venv = checkout / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"home = {old}/.python/bin\n", encoding="utf-8")
    (venv / "bin" / "sft-dataset").write_text(f"#!{old}/.venv/bin/python\n", encoding="utf-8")
    result = _run("verify", "--checkout", str(checkout), "--json")
    report = json.loads(result.stdout)
    assert result.returncode == 1 and not report["ok"]
    assert any(".venv/pyvenv.cfg" in detail for detail in report["environment"])
    assert any("sft-dataset ainda existe" in problem for problem in report["problems"])


def test_tool_runs_without_third_party_packages():
    module = _tool()
    assert module.MAP_FORMAT == paths.MAP_FORMAT
    assert module.MAP_RELATIVE_PATH == paths.MAP_RELATIVE_PATH
    isolated = subprocess.run([sys.executable, "-I", "-S", str(TOOL), "--help"], capture_output=True, text=True, timeout=60)
    assert isolated.returncode == 0 and "apply" in isolated.stdout
