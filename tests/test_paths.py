"""Local path map: recorded paths of a renamed checkout resolve without rewriting artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path, PurePosixPath

import pytest
from typer.testing import CliRunner

from corpus2instruct import engine as engine_module
from corpus2instruct import paths
from corpus2instruct.cli import app
from corpus2instruct.config import GenerationConfig, MatrixProjectConfig, MatrixTargetConfig, RuntimeConfig, SourceConfig
from corpus2instruct.engine import execute_plan
from corpus2instruct.models import DatasetPlan
from corpus2instruct.paths import MAP_ENVIRONMENT_VARIABLE, MAP_FORMAT, PathMap, run_artifact
from corpus2instruct.planner import build_plan
from corpus2instruct.state import RunState


@pytest.fixture(autouse=True)
def _fresh_map(monkeypatch):
    monkeypatch.delenv(MAP_ENVIRONMENT_VARIABLE, raising=False)
    paths.reset_active_map()
    yield
    paths.reset_active_map()


def _write_map(path: Path, *pairs: tuple[Path, Path]) -> Path:
    path.write_text(
        json.dumps({"format": MAP_FORMAT, "mappings": [{"from": str(old), "to": str(new)} for old, new in pairs]}),
        encoding="utf-8",
    )
    return path


def test_map_rewrites_only_absolute_paths_under_a_mapped_root():
    mapping = PathMap.from_payload(
        {
            "format": MAP_FORMAT,
            "mappings": [
                {"from": "/home/u/sft-dataset-creator", "to": "/home/u/Corpus2Instruct"},
                {"from": "/home/u/sft-dataset-creator/runs/moved", "to": "/data/moved"},
            ],
        }
    )
    assert mapping.resolve("/home/u/sft-dataset-creator/.cache/models") == "/home/u/Corpus2Instruct/.cache/models"
    assert mapping.resolve("/home/u/sft-dataset-creator") == "/home/u/Corpus2Instruct"
    # Longest root wins; sibling names sharing a prefix are not touched.
    assert mapping.resolve("/home/u/sft-dataset-creator/runs/moved/run.db") == "/data/moved/run.db"
    assert mapping.resolve("/home/u/sft-dataset-creator-old/x") == "/home/u/sft-dataset-creator-old/x"
    # Relative paths, model identifiers and foreign roots pass through unchanged.
    for value in (".cache/sft-dataset-creator", "google/gemma-4-31B-it-qat-w4a16-ct", "/scratch/user/x/cache", ""):
        assert mapping.resolve(value) == value
    assert mapping.resolve(None) is None
    resolved = mapping.resolve(Path("/home/u/sft-dataset-creator/runs/a"))
    assert isinstance(resolved, Path) and resolved == Path("/home/u/Corpus2Instruct/runs/a")
    assert mapping.legacy_root("/home/u/sft-dataset-creator/x") == "/home/u/sft-dataset-creator"


@pytest.mark.parametrize(
    "payload",
    [
        {"format": "other", "mappings": []},
        {"format": MAP_FORMAT},
        {"format": MAP_FORMAT, "mappings": [{"from": "relative", "to": "/x"}]},
        {"format": MAP_FORMAT, "mappings": [{"from": "/", "to": "/x"}]},
        {"format": MAP_FORMAT, "mappings": [{"from": "/a", "to": "/a"}]},
        {"format": MAP_FORMAT, "mappings": [{"from": "/a", "to": "/b"}, {"from": "/a/", "to": "/c"}]},
    ],
)
def test_invalid_maps_are_rejected(payload):
    with pytest.raises(ValueError):
        PathMap.from_payload(payload)


def test_map_discovery_prefers_the_environment_then_the_working_tree(tmp_path, monkeypatch):
    nested = tmp_path / "checkout" / "runs" / "x"
    nested.mkdir(parents=True)
    local = tmp_path / "checkout" / paths.MAP_RELATIVE_PATH
    local.parent.mkdir()
    _write_map(local, (Path("/old/a"), Path("/new/a")))
    monkeypatch.setattr(paths, "_package_checkout", lambda: tmp_path / "no-checkout")
    assert paths.find_map_file(nested) == local
    explicit = _write_map(tmp_path / "explicit.json", (Path("/old/b"), Path("/new/b")))
    monkeypatch.setenv(MAP_ENVIRONMENT_VARIABLE, str(explicit))
    assert paths.find_map_file(nested) == explicit
    monkeypatch.setenv(MAP_ENVIRONMENT_VARIABLE, str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):
        paths.find_map_file(nested)


def test_plan_artifacts_are_rebased_onto_the_run_being_resumed(tmp_path):
    plan = DatasetPlan.model_construct(
        corpus_snapshot="/old/checkout/runs/r1/corpus-selected.jsonl",
        database_path="/old/checkout/runs/r1/run.db",
    )
    copy = tmp_path / "copy-of-r1"
    assert run_artifact(plan, plan.corpus_snapshot, copy) == copy / "corpus-selected.jsonl"
    assert run_artifact(plan, "/elsewhere/file.jsonl", copy) == Path("/elsewhere/file.jsonl")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_snapshot(run_dir: Path) -> tuple[dict[str, str], dict[str, str], dict[str, int]]:
    """Accepted candidates, generated-but-unevaluated candidates and attempts, per slot."""

    with RunState(run_dir / "run.db") as state:
        connection = state.connection
        accepted = {
            slot_id: json.loads(candidate)["id"]
            for slot_id, candidate in connection.execute(
                "SELECT id, accepted_candidate FROM slots WHERE status = 'accepted'"
            ).fetchall()
        }
        generated = dict(
            connection.execute("SELECT slot_id, candidate_id FROM attempts WHERE status = 'generated'").fetchall()
        )
        attempts = dict(connection.execute("SELECT slot_id, COUNT(*) FROM attempts GROUP BY slot_id").fetchall())
    return accepted, generated, attempts


def test_interrupted_run_resumes_from_a_renamed_checkout_without_the_old_root(
    project_config, corpus_path, tmp_path, monkeypatch,
):
    old_root = tmp_path / "old" / "sft-dataset-creator"
    new_root = tmp_path / "new" / "Corpus2Instruct"
    (old_root / "data").mkdir(parents=True)
    shutil.copy(corpus_path, old_root / "data" / "corpus.jsonl")
    config = MatrixProjectConfig(
        name="renamed-checkout",
        source=SourceConfig(
            plugin="local",
            params={"path": str(old_root / "data" / "corpus.jsonl"), "format": "jsonl"},
            field_map={"id": "id", "text": "text", "title": "title"},
        ),
        selection=project_config.selection,
        target=MatrixTargetConfig(max_attempts_per_slot=2),
        task_names=["closed_qa", "summarization"],
        generation=GenerationConfig(
            plugin="fake", model="fake-generator", params={"download_dir": str(old_root / ".cache" / "models")},
        ),
        runtime=RuntimeConfig(run_root=old_root / "runs", cache_dir=old_root / ".cache" / "c2i"),
    )
    run_dir = old_root / "runs" / "r1"
    plan = build_plan(config, run_dir=run_dir)
    assert plan.corpus_snapshot.startswith(str(old_root))

    original = engine_module._record_backend_result
    recorded = {"count": 0}

    def crash_after_five(**kwargs):
        # Matrix rounds retry ordinary exceptions; an abrupt stop escapes them.
        if recorded["count"] == 5:
            raise KeyboardInterrupt("simulated abrupt stop in the middle of a round")
        recorded["count"] += 1
        return original(**kwargs)

    monkeypatch.setattr(engine_module, "_record_backend_result", crash_after_five)
    with pytest.raises(KeyboardInterrupt):
        execute_plan(plan, config, run_dir=run_dir)
    monkeypatch.setattr(engine_module, "_record_backend_result", original)

    _accepted, generated_before, attempts_before = _run_snapshot(run_dir)
    assert len(generated_before) == 5  # model output stored, not yet evaluated
    frozen = {name: _sha256(run_dir / name) for name in ("plan.json", "config.resolved.json")}

    # The checkout is renamed: the old root disappears entirely.
    new_root.parent.mkdir(parents=True)
    os.rename(old_root, new_root)
    shutil.rmtree(tmp_path / "old")
    monkeypatch.setenv(MAP_ENVIRONMENT_VARIABLE, str(_write_map(tmp_path / "map.json", (old_root, new_root))))
    paths.reset_active_map()

    resumed_dir = new_root / "runs" / "r1"
    result = CliRunner().invoke(app, ["run", "--resume", str(resumed_dir)])
    assert result.exit_code == 0, result.output

    after_accepted, _generated, after_attempts = _run_snapshot(resumed_dir)
    with RunState(resumed_dir / "run.db") as state:
        statuses = dict(state.connection.execute("SELECT status, COUNT(*) FROM slots GROUP BY status").fetchall())
        items = state.connection.execute(
            "SELECT candidate_id, format, COUNT(*) FROM checkpoint_items GROUP BY candidate_id, format"
        ).fetchall()
    assert statuses.get("pending", 0) == 0
    # Outputs stored before the stop were evaluated, not generated again.
    for slot_id, candidate_id in generated_before.items():
        assert after_accepted[slot_id] == candidate_id
        assert after_attempts[slot_id] == attempts_before[slot_id]
    assert all(count == 1 for _candidate, _format, count in items)
    canonical = [
        json.loads(line)
        for part in sorted((resumed_dir / "checkpoints" / "canonical").rglob("*.jsonl"))
        for line in part.read_text(encoding="utf-8").splitlines()
    ]
    identifiers = [row.get("id") or row.get("candidate_id") for row in canonical]
    assert len(identifiers) == len(set(identifiers)) == len(after_accepted)
    # Recorded artifacts keep their historical paths; nothing recreated the old root.
    assert {name: _sha256(resumed_dir / name) for name in frozen} == frozen
    assert json.loads((resumed_dir / "plan.json").read_text())["corpus_snapshot"].startswith(str(old_root))
    assert not (tmp_path / "old").exists()
    assert (new_root / ".cache" / "c2i" / "huggingface").is_dir()
    manifest = json.loads((resumed_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["environment"]["path_map"]["mappings"] == [{"from": str(old_root), "to": str(new_root)}]
    assert PurePosixPath(manifest["plan_path"]).is_relative_to(old_root)


@pytest.mark.parametrize("kind", ["legacy", "matrix", "assigned"])
def test_planners_place_runs_under_the_mapped_run_root_without_recreating_the_old_root(
    project_config, tmp_path, monkeypatch, kind,
):
    from test_assigned import FIXTURES, _config as assigned_config

    old_root = tmp_path / "gone" / "sft-dataset-creator"
    new_root = tmp_path / "Corpus2Instruct"
    new_root.mkdir()
    monkeypatch.setenv(MAP_ENVIRONMENT_VARIABLE, str(_write_map(tmp_path / "map.json", (old_root, new_root))))
    paths.reset_active_map()
    runtime = RuntimeConfig(run_root=old_root / "runs", cache_dir=tmp_path / "cache")
    if kind == "legacy":
        config = project_config.model_copy(update={"runtime": runtime})
    elif kind == "matrix":
        config = MatrixProjectConfig(
            name="mapped-run-root", source=project_config.source, selection=project_config.selection,
            task_names=["closed_qa"], generation=project_config.generation, runtime=runtime,
        )
    else:
        base = assigned_config(tmp_path, FIXTURES / "acceptance_base.jsonl")
        config = base.model_copy(update={"runtime": base.runtime.model_copy(update={"run_root": old_root / "runs"})})
    hash_before = config.config_hash
    plan = build_plan(config)
    run_dir = new_root / "runs" / plan.run_id
    assert Path(plan.database_path) == run_dir / "run.db"
    assert (run_dir / "plan.json").is_file() and (run_dir / "config.resolved.json").is_file()
    # The configuration keeps its recorded run_root (and hash); only its use is mapped.
    assert config.config_hash == hash_before
    assert not (tmp_path / "gone").exists()
