"""tools/migration_checks.py: artifact manifest, byte-level environment comparison,
identities before/after and resuming a copy of an interrupted run."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from corpus2instruct import engine as engine_module
from corpus2instruct.config import MatrixProjectConfig, MatrixTargetConfig, save_config
from corpus2instruct.engine import execute_plan
from corpus2instruct.planner import build_plan

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "migration_checks.py"


def _tool():
    spec = importlib.util.spec_from_file_location("migration_checks", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checks = _tool()


def _git(checkout: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(checkout), *args], check=True, capture_output=True, timeout=60)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    if shutil.which("git") is None:
        pytest.skip("git is required")
    root = tmp_path / "checkout"
    (root / "corpus2instruct").mkdir(parents=True)
    (root / "corpus2instruct" / "code.py").write_text("print(1)\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "-c", "user.email=t@example.invalid", "-c", "user.name=t", "add", "corpus2instruct/code.py")
    _git(root, "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-q", "-m", "init")
    for relative, content in {
        "runs/r1/plan.json": "{}", "runs/r1/run.db": "db", "outputs/export.jsonl": "{}\n",
        ".cache/models/weights.bin": "w", ".env": "SECRET=1\n",
        ".venv/lib/python3.12/site-packages/x.py": "ignored", "corpus2instruct/__pycache__/code.cpython-312.pyc": "c",
        "corpus2instruct.egg-info/PKG-INFO": "generated",
    }.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def test_manifest_holds_untracked_artifacts_only_and_never_hashes_env_files(checkout):
    manifest = checks.data_manifest(checkout, size_only=[".cache"])
    assert set(manifest["files"]) == {"runs/r1/plan.json", "runs/r1/run.db", "outputs/export.jsonl", ".cache/models/weights.bin", ".env"}
    assert manifest["tracked"] == ["corpus2instruct/code.py"]
    assert manifest["files"][".env"][2] is None and manifest["files"][".cache/models/weights.bin"][2] is None
    assert manifest["files"]["runs/r1/plan.json"][2] == hashlib.sha256(b"{}").hexdigest()


def test_compare_ignores_code_changes_and_flags_every_artifact_change(checkout):
    before = checks.data_manifest(checkout)
    (checkout / "corpus2instruct" / "code.py").write_text("print(2)\n", encoding="utf-8")  # the commit changes code
    (checkout / ".cache" / "new-download").write_text("x", encoding="utf-8")
    assert checks.data_compare(before, checks.data_manifest(checkout))["ok"]

    (checkout / "runs" / "r1" / "plan.json").write_text('{"changed": true}', encoding="utf-8")
    (checkout / "outputs" / "export.jsonl").unlink()
    (checkout / "runs" / "r1" / "run.db-wal").write_bytes(b"")
    (checkout / "runs" / "r1" / "new.json").write_text("{}", encoding="utf-8")
    report = checks.data_compare(before, checks.data_manifest(checkout))
    assert not report["ok"]
    assert report["changed"] == ["runs/r1/plan.json"] and report["removed"] == ["outputs/export.jsonl"]
    assert report["added_sqlite_sidecars"] == ["runs/r1/run.db-wal"]
    assert report["added_in_runs_or_outputs"] == ["runs/r1/new.json"]
    assert report["added_elsewhere"] == [".cache/new-download"]


def _record_hash(content: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()


def _venv(root: Path, packages: dict, *, unowned: dict | None = None, launcher: str = "import sys\nsys.exit(0)\n") -> Path:
    """``packages``: name -> (version, {relative file: bytes}, editable, recorded bytes override)."""

    site = root / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    (root / "bin").mkdir()
    for name, (version, files, editable, recorded) in packages.items():
        info = site / f"{name}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n", encoding="utf-8")
        if editable:
            (info / "direct_url.json").write_text('{"dir_info": {"editable": true}}', encoding="utf-8")
        rows = []
        for relative, content in files.items():
            (site / relative).parent.mkdir(parents=True, exist_ok=True)
            (site / relative).write_bytes(content)
            rows.append(f"{relative},{_record_hash(recorded.get(relative, content))},{len(content)}")
        script = root / "bin" / name
        script.write_text(f"#!{root}/bin/python\n{launcher}", encoding="utf-8")
        rows.append(f"../../../bin/{name},{_record_hash(script.read_bytes())},1")
        rows.append(f"{name}-{version}.dist-info/RECORD,,")
        (info / "RECORD").write_text("\n".join(rows) + "\n", encoding="utf-8")
    for relative, content in (unowned or {}).items():
        (site / relative).write_bytes(content)
    return root


def test_environments_are_compared_by_installed_bytes(tmp_path):
    shared = {"pkg/__init__.py": b"VALUE = 1\n", "pkg/native.so": b"\x7fELF-original"}
    old = _venv(tmp_path / "old", {
        "pkg": ("1.0", shared, False, {"pkg/native.so": b"what RECORD says"}),  # RECORD disagrees with disk
        "local-tool": ("0.1", {"local_tool/__init__.py": b""}, True, {}),
    }, unowned={"manual_patch.py": b"added by hand\n"}, launcher="# pip template\n")
    same = _venv(tmp_path / "same", {
        "pkg": ("1.0", shared, False, {"pkg/native.so": b"what RECORD says"}),
        "local-tool": ("0.2", {"local_tool/__init__.py": b""}, True, {}),
    }, unowned={"manual_patch.py": b"added by hand\n", "_virtualenv.pth": b"x"}, launcher="# uv template\n")
    report = checks.env_compare(old, same)
    assert report["ok"], report
    assert report["old_files_differing_from_record"] == {"pkg": ["pkg/native.so"]}  # preserved, so accepted
    assert report["launchers_regenerated"] == ["../../../bin/pkg"]
    assert report["unowned_new_files"] == ["_virtualenv.pth"]
    assert report["files_compared"] == 3

    changed = _venv(tmp_path / "changed", {
        "pkg": ("1.0", {**shared, "pkg/native.so": b"\x7fELF-rebuilt"}, False, {}),
    })
    report = checks.env_compare(old, changed)
    assert not report["ok"]
    assert report["byte_differences"] == {"pkg": ["pkg/native.so"]}
    assert report["unowned_old_files_lost"] == ["manual_patch.py"]
    assert report["editable_old"] == ["local-tool==0.1"] and report["distributions_only_in_old"] == []

    upgraded = _venv(tmp_path / "upgraded", {"pkg": ("1.1", shared, False, {})}, unowned={"manual_patch.py": b"added by hand\n"})
    report = checks.env_compare(old, upgraded)
    assert report["version_changes"] == {"pkg": ["1.0", "1.1"]} and not report["ok"]


def _matrix_config(project_config, tmp_path):
    return MatrixProjectConfig(
        name="migration-checks", source=project_config.source, selection=project_config.selection,
        target=MatrixTargetConfig(max_attempts_per_slot=2), task_names=["closed_qa", "summarization"],
        generation=project_config.generation, runtime=project_config.runtime,
    )


def _interrupted_run(project_config, tmp_path, monkeypatch) -> Path:
    config = _matrix_config(project_config, tmp_path)
    run_dir = tmp_path / "checkout" / "runs" / "r1"
    plan = build_plan(config, run_dir=run_dir)
    original = engine_module._record_backend_result
    recorded = {"count": 0}

    def stop_after_five(**kwargs):
        if recorded["count"] == 5:
            raise KeyboardInterrupt("simulated stop")
        recorded["count"] += 1
        return original(**kwargs)

    monkeypatch.setattr(engine_module, "_record_backend_result", stop_after_five)
    with pytest.raises(KeyboardInterrupt):
        execute_plan(plan, config, run_dir=run_dir)
    monkeypatch.setattr(engine_module, "_record_backend_result", original)
    return run_dir


def test_identities_are_recorded_without_leaving_sqlite_sidecars(project_config, tmp_path, monkeypatch):
    run_dir = _interrupted_run(project_config, tmp_path, monkeypatch)
    for suffix in ("-wal", "-shm"):
        Path(f"{run_dir / 'run.db'}{suffix}").unlink(missing_ok=True)
    checkout = run_dir.parents[1]
    before = checks.identities(checkout)
    assert before["package"] == "corpus2instruct"
    assert before["files"]["runs/r1/plan.json"]["config_hash"] == before["files"]["runs/r1/config.resolved.json"]["config_hash"]
    assert before["databases"]["runs/r1/run.db"]["config_hash"] == before["files"]["runs/r1/plan.json"]["config_hash"]
    assert not list(run_dir.glob("run.db-*"))
    assert checks.identities_compare(before, checks.identities(checkout))["ok"]
    resolved = run_dir / "config.resolved.json"
    resolved.write_text(resolved.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    report = checks.identities_compare(before, checks.identities(checkout))
    assert not report["ok"] and report["file_differences"] == ["runs/r1/config.resolved.json"]


def test_identities_compare_skips_the_labeler_when_one_side_could_not_import_it():
    files = {"runs/r1/plan.json": {"sha256": "a", "config_hash": "h"}}
    databases = {"runs/w/run.db": {"labeler_fingerprints": {"primary": "p", "review": "r"}}}
    before = {"files": files, "databases": databases, "labeler": {"unavailable": "not installed"}}
    after = {"files": files, "databases": databases, "labeler": {"runs/w": {"fingerprints": {"primary": "p", "review": "r"}}}}
    report = checks.identities_compare(before, after)
    assert report["ok"] and not report["labeler_checked"] and report["labeler_unavailable"] == ["before"]
    assert report["labeler_meta_matches_current"] == {"runs/w/run.db": True}
    changed = {**after, "labeler": {"runs/w": {"fingerprints": {"primary": "other", "review": "r"}}}}
    assert not checks.identities_compare({**before, "labeler": after["labeler"]}, changed)["ok"]
    assert checks.identities_compare(before, changed)["labeler_meta_matches_current"] == {"runs/w/run.db": False}


def test_identities_import_the_project_from_the_environment_not_from_the_checkout(project_config, tmp_path):
    checkout = tmp_path / "checkout"
    save_config(project_config, checkout / "configs" / "c.json")
    poisoned = checkout / "corpus2instruct"
    poisoned.mkdir()
    (poisoned / "__init__.py").write_text("raise ImportError('checkout code must not be imported')\n", encoding="utf-8")
    out = tmp_path / "ids.json"
    code = (
        "import runpy, sys; sys.path.insert(0, ''); "  # as with python -c
        f"sys.argv = ['m', 'identities', '--checkout', {str(checkout)!r}, '--out', {str(out)!r}]; "
        f"runpy.run_path({str(TOOL)!r}, run_name='__main__')"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["package"] == "corpus2instruct"
    assert payload["files"]["configs/c.json"]["config_hash"] == project_config.config_hash


def test_resume_copy_finishes_a_copy_without_redoing_work(project_config, tmp_path, monkeypatch):
    run_dir = _interrupted_run(project_config, tmp_path, monkeypatch)
    report = checks.resume_copy(run_dir, tmp_path / "copy")
    assert report["ok"], json.dumps(report, indent=1)
    assert report["status"] == "completed"
    assert report["slots_after"] == {"accepted": 16}
    assert report["stored_outputs_evaluated"] == 5 and report["stored_outputs_regenerated"] == []
    assert report["original_run_unchanged"] and report["checkpoint_rows"]["canonical"] == 16
    assert engine_module.BackendProcess.__name__ == "BackendProcess"
    with pytest.raises(SystemExit):
        checks.resume_copy(run_dir, tmp_path / "copy")


def test_command_line_reports_failures_with_exit_code_one(checkout, tmp_path):
    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    assert subprocess.run([sys.executable, str(TOOL), "data-manifest", "--checkout", str(checkout), "--out", str(before)],
                          capture_output=True, timeout=120).returncode == 0
    (checkout / "runs" / "r1" / "plan.json").write_text("[]", encoding="utf-8")
    subprocess.run([sys.executable, str(TOOL), "data-manifest", "--checkout", str(checkout), "--out", str(after)],
                   capture_output=True, timeout=120, check=True)
    compared = subprocess.run([sys.executable, str(TOOL), "data-compare", str(before), str(after)], capture_output=True, text=True, timeout=120)
    assert compared.returncode == 1 and json.loads(compared.stdout)["changed"] == ["runs/r1/plan.json"]
    isolated = subprocess.run([sys.executable, "-I", "-S", str(TOOL), "--help"], capture_output=True, text=True, timeout=60)
    assert isolated.returncode == 0 and "env-compare" in isolated.stdout


@pytest.mark.parametrize("api_mode", ["batch", "online"])
def test_resume_copy_refuses_openai_runs_before_touching_anything(project_config, tmp_path, monkeypatch, api_mode):
    import openai

    from test_assigned import _openai_generation

    run_dir = _interrupted_run(project_config, tmp_path, monkeypatch)
    resolved = run_dir / "config.resolved.json"
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    payload["generation"] = _openai_generation(api_mode).model_dump(mode="json")
    resolved.write_text(json.dumps(payload), encoding="utf-8")

    def no_client(*_args, **_kwargs):
        raise AssertionError("an OpenAI client must never be built")

    monkeypatch.setattr(openai, "OpenAI", no_client)
    before = {path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()}
    with pytest.raises(SystemExit, match="openai_api"):
        checks.resume_copy(run_dir, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()
    assert {path: path.read_bytes() for path in run_dir.rglob("*") if path.is_file()} == before


def test_resume_copy_blocks_remote_clients_during_the_run_and_restores_them(project_config, tmp_path, monkeypatch):
    import openai

    import corpus2instruct.openai_api as openai_module

    originals = (openai.OpenAI, openai.AsyncOpenAI, openai_module.OpenAIBatchCoordinator, engine_module.BackendProcess)
    seen = {}
    real_execute = engine_module.execute_plan

    def spy(*args, **kwargs):
        for label, factory in (("OpenAI", openai.OpenAI), ("coordinator", openai_module.OpenAIBatchCoordinator)):
            with pytest.raises(RuntimeError, match="APIs remotas"):
                factory(api_key="x")
            seen[label] = True
        return real_execute(*args, **kwargs)

    run_dir = _interrupted_run(project_config, tmp_path, monkeypatch)
    monkeypatch.setattr(engine_module, "execute_plan", spy)
    assert checks.resume_copy(run_dir, tmp_path / "copy")["ok"]
    assert seen == {"OpenAI": True, "coordinator": True}
    assert (openai.OpenAI, openai.AsyncOpenAI, openai_module.OpenAIBatchCoordinator, engine_module.BackendProcess) == originals


def test_identities_compare_fails_when_stored_label_fingerprints_differ_from_the_configuration():
    files = {"runs/w/labeler.json": {"sha256": "a"}}
    current = {"runs/w": {"fingerprints": {"primary": "p", "review": "r"}}}
    stale = {"runs/w/run.db": {"labeler_fingerprints": {"primary": "old", "review": "r"}}}
    record = {"files": files, "databases": stale, "labeler": current}
    report = checks.identities_compare(record, record)  # nothing changed, but resuming would relabel
    assert report["labeler_meta_matches_current"] == {"runs/w/run.db": False} and not report["ok"]
    orphan = {"files": files, "databases": {"runs/w/run.db": {"labeler_fingerprints": {"primary": "p", "review": "r"}}}, "labeler": {}}
    report = checks.identities_compare(orphan, orphan)
    assert report["labeler_runs_unverifiable"] == ["runs/w/run.db"] and not report["ok"]


def test_manifest_follows_and_records_symlinks_so_linked_artifacts_are_checked(checkout, tmp_path):
    external = tmp_path / "external"
    (external / "data").mkdir(parents=True)
    (external / "data" / "shard.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    (external / "single.jsonl").write_text("x\n", encoding="utf-8")
    (checkout / "runs" / "linked").symlink_to(external / "data", target_is_directory=True)
    (checkout / "outputs" / "link.jsonl").symlink_to(external / "single.jsonl")
    (checkout / "runs" / "loop").symlink_to(checkout / "runs", target_is_directory=True)
    before = checks.data_manifest(checkout)
    assert {"runs/linked", "outputs/link.jsonl", "runs/loop"} <= set(before["symlinks"])
    assert before["files"]["runs/linked/shard.jsonl"][2] == hashlib.sha256(b'{"a": 1}\n').hexdigest()
    assert before["files"]["outputs/link.jsonl"][2] == hashlib.sha256(b"x\n").hexdigest()
    assert checks.data_compare(before, checks.data_manifest(checkout))["ok"]

    (external / "data" / "shard.jsonl").write_text('{"a": 2}\n', encoding="utf-8")  # behind the link
    report = checks.data_compare(before, checks.data_manifest(checkout))
    assert report["changed"] == ["runs/linked/shard.jsonl"] and not report["ok"]
    (external / "data" / "shard.jsonl").write_text('{"a": 1}\n', encoding="utf-8")

    other = tmp_path / "other"
    shutil.copytree(external / "data", other)
    (checkout / "runs" / "linked").unlink()
    (checkout / "runs" / "linked").symlink_to(other, target_is_directory=True)  # same bytes, other place
    report = checks.data_compare(before, checks.data_manifest(checkout))
    assert report["symlinks_changed"] == ["runs/linked"] and not report["ok"]

    (checkout / "runs" / "linked").unlink()
    report = checks.data_compare(before, checks.data_manifest(checkout))
    assert report["symlinks_removed"] == ["runs/linked"] and "runs/linked/shard.jsonl" in report["removed"] and not report["ok"]
    (checkout / "runs" / "linked").symlink_to(external / "data", target_is_directory=True)

    (checkout / ".cache" / "snapshot").symlink_to(checkout / ".cache" / "models")
    report = checks.data_compare(before, checks.data_manifest(checkout))
    assert report["symlinks_added_elsewhere"] == [".cache/snapshot"] and report["ok"]
    (checkout / "runs" / "new-link").symlink_to(external / "single.jsonl")
    report = checks.data_compare(before, checks.data_manifest(checkout))
    assert report["symlinks_added_in_runs_or_outputs"] == ["runs/new-link"] and not report["ok"]


def test_a_link_into_runs_does_not_hide_new_artifacts_under_runs(checkout):
    (checkout / ".cache" / "a").symlink_to("../runs", target_is_directory=True)  # sorts before runs/
    before = checks.data_manifest(checkout)
    assert "runs/r1/plan.json" in before["files"] and ".cache/a/r1/plan.json" in before["files"]
    (checkout / "runs" / "r1" / "new.json").write_text("{}", encoding="utf-8")
    report = checks.data_compare(before, checks.data_manifest(checkout))
    assert report["added_in_runs_or_outputs"] == ["runs/r1/new.json"] and not report["ok"]
    assert report["added_elsewhere"] == [".cache/a/r1/new.json"]


def test_an_alias_to_an_existing_directory_adds_paths_without_removing_any(checkout):
    before = checks.data_manifest(checkout)
    (checkout / ".cache" / "alias").symlink_to("models", target_is_directory=True)  # sorts before models/
    after = checks.data_manifest(checkout)
    assert after["files"][".cache/models/weights.bin"] == before["files"][".cache/models/weights.bin"]
    assert after["files"][".cache/alias/weights.bin"][2] == after["files"][".cache/models/weights.bin"][2]
    report = checks.data_compare(before, after)
    assert report["removed"] == [] and report["changed"] == [] and report["ok"]
    assert report["symlinks_added_elsewhere"] == [".cache/alias"] and report["added_elsewhere"] == [".cache/alias/weights.bin"]


def test_cycles_are_cut_by_ancestry_and_every_logical_path_is_kept(checkout):
    (checkout / "runs" / "to-outputs").symlink_to("../outputs", target_is_directory=True)
    (checkout / "outputs" / "to-runs").symlink_to("../runs", target_is_directory=True)
    (checkout / "runs" / "r1" / "self").symlink_to("..", target_is_directory=True)
    manifest = checks.data_manifest(checkout)
    files = set(manifest["files"])
    # Both directories are inventoried under their own paths and through each other ...
    assert {"runs/r1/plan.json", "outputs/export.jsonl", "runs/to-outputs/export.jsonl", "outputs/to-runs/r1/plan.json"} <= files
    # ... and a walk stops where a link leads back into its own ancestry.
    assert not any(name.startswith(("runs/to-outputs/to-runs/", "outputs/to-runs/to-outputs/", "runs/r1/self/")) for name in files)
    assert {"runs/to-outputs", "outputs/to-runs", "runs/r1/self", "runs/to-outputs/to-runs", "outputs/to-runs/to-outputs"} <= set(manifest["symlinks"])
    assert checks.data_compare(manifest, checks.data_manifest(checkout))["ok"]
