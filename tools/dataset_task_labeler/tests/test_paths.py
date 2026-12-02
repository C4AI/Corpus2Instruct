"""Recorded paths of a renamed checkout: gate evidence and replica interpreters."""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
from pathlib import Path

import pytest
from test_auto_evaluation import automatic_pilot  # noqa: F401 - fixture

from dataset_task_labeler import paths
from dataset_task_labeler.auto_evaluation import AUTOMATIC_DECISION_FILE, evaluate_auto_reference, validate_auto_decision
from dataset_task_labeler.config import CONFIG_FILE, LabelerConfig
from dataset_task_labeler.pilot import apply_decision, quality_gate


@pytest.fixture(autouse=True)
def _fresh_map(monkeypatch):
    monkeypatch.delenv(paths.MAP_ENVIRONMENT_VARIABLE, raising=False)
    paths.reset_active_map()
    yield
    paths.reset_active_map()


def _use_map(tmp_path: Path, monkeypatch, old: Path, new: Path) -> None:
    target = tmp_path / "path-map.json"
    target.write_text(json.dumps({"format": paths.MAP_FORMAT, "mappings": [{"from": str(old), "to": str(new)}]}), encoding="utf-8")
    monkeypatch.setenv(paths.MAP_ENVIRONMENT_VARIABLE, str(target))
    paths.reset_active_map()


def test_mapping_is_prefix_safe_and_leaves_identifiers_alone():
    mappings = paths.parse_mappings({"format": paths.MAP_FORMAT, "mappings": [{"from": "/a/old", "to": "/b/new"}]})
    assert paths.map_text("/a/old/x/y.json", mappings) == "/b/new/x/y.json"
    assert paths.map_text("/a/old", mappings) == "/b/new"
    assert paths.map_text("/a/older/x", mappings) == "/a/older/x"
    assert paths.map_text("RedHatAI/Muse-Glimmer-30B-FP8-block", mappings) == "RedHatAI/Muse-Glimmer-30B-FP8-block"
    assert paths.map_text(".cache/sft-dataset-creator/models", mappings) == ".cache/sft-dataset-creator/models"
    with pytest.raises(ValueError):
        paths.parse_mappings({"format": paths.MAP_FORMAT, "mappings": [{"from": "/", "to": "/b"}]})


def test_automatic_gate_survives_a_renamed_checkout_and_still_checks_every_sha(automatic_pilot, tmp_path, monkeypatch):  # noqa: F811
    work, config, reference = automatic_pilot
    decision = evaluate_auto_reference(work, config, reference)
    updated = apply_decision(work, config, decision)
    assert quality_gate(work, updated)[0]
    recorded = json.loads((work / "pilot" / AUTOMATIC_DECISION_FILE).read_text(encoding="utf-8"))
    assert recorded["reference"]["path"].startswith(str(work))

    renamed = tmp_path / "renamed" / "work"
    renamed.parent.mkdir()
    os.rename(work, renamed)
    assert not work.exists()
    # Without the map, the moved evidence cannot be found: the gate stays closed.
    assert not quality_gate(renamed, updated)[0]

    _use_map(tmp_path, monkeypatch, work, renamed)
    approved, message = quality_gate(renamed, updated)
    assert approved and "automática" in message
    # The decision keeps its historical locations; nothing recreated them.
    assert json.loads((renamed / "pilot" / AUTOMATIC_DECISION_FILE).read_text(encoding="utf-8")) == recorded
    assert not work.exists()

    # Checksums are still enforced on the mapped files.
    artifact = Path(paths.resolve_path(recorded["evaluation_artifacts"][-1]["path"]))
    original = artifact.read_bytes()
    artifact.write_bytes(original + b"\n")
    ok, reason = validate_auto_decision(renamed, updated, recorded)
    assert not ok and "mudaram" in reason
    artifact.write_bytes(original)
    assert validate_auto_decision(renamed, updated, recorded)[0]
    # A moved reference is not accepted as a different one.
    tampered = dict(recorded, reference=dict(recorded["reference"], reference_sha256="0" * 64))
    assert not validate_auto_decision(renamed, updated, tampered)[0]


def test_replicas_start_with_a_recorded_interpreter_of_the_old_checkout(tmp_path, monkeypatch):
    from dataset_task_labeler.engine import foreign_interpreter

    executable = Path(os.path.normpath(sys.executable))
    venv_root = executable.parents[2]
    old_root = tmp_path / "sft-dataset-creator"
    recorded = str(old_root / executable.relative_to(venv_root))
    assert not Path(recorded).exists()
    _use_map(tmp_path, monkeypatch, old_root, venv_root)
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    process = context.Process(target=exec, args=("import sys; results.put(sys.executable)", {"results": results}))
    with foreign_interpreter(recorded):
        process.start()
    reported = results.get(timeout=60)
    process.join(timeout=30)
    assert os.path.normpath(reported) == str(executable)
    assert not old_root.exists()


def test_label_fingerprints_ignore_the_interpreter_location():
    config = LabelerConfig.model_validate_json(
        (Path(__file__).resolve().parents[3] / "runs" / "cutia-sft-base-pool-v1-labels-v2" / CONFIG_FILE).read_text(encoding="utf-8")
    ) if (Path(__file__).resolve().parents[3] / "runs" / "cutia-sft-base-pool-v1-labels-v2" / CONFIG_FILE).exists() else None
    if config is None:
        pytest.skip("local CutIA labeling run not present in this checkout")
    moved = config.model_copy(update={"primary": config.primary.model_copy(update={"python": "/elsewhere/bin/python"})})
    assert moved.fingerprints() == config.fingerprints()


def test_pilot_predictions_recorded_under_the_old_root_are_read_and_hashed_through_the_map(automatic_pilot, tmp_path, monkeypatch):  # noqa: F811
    import hashlib

    from dataset_task_labeler.pilot import load_predictions

    work, config, reference = automatic_pilot
    candidates = json.loads((work / "pilot" / "phases" / "candidates.json").read_text(encoding="utf-8"))
    recorded = next(iter(candidates.values()))["predictions"]
    assert recorded.startswith(str(work))
    renamed = tmp_path / "renamed" / "work"
    renamed.parent.mkdir()
    os.rename(work, renamed)
    moved_reference = renamed / reference.relative_to(work)
    with pytest.raises(FileNotFoundError):
        load_predictions(recorded)
    with pytest.raises(FileNotFoundError):
        evaluate_auto_reference(renamed, config, moved_reference)

    _use_map(tmp_path, monkeypatch, work, renamed)
    assert len(load_predictions(recorded)) == 8
    decision = evaluate_auto_reference(renamed, config, moved_reference)
    artifacts = decision["evaluation_artifacts"]
    predictions = [entry for entry in artifacts if "/predictions/" in entry["path"]]
    assert len(predictions) == len(config.pilot.candidates) + 1  # every candidate and the reviewer
    for entry in artifacts:
        assert entry["path"].startswith(str(renamed))
        assert hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    updated = apply_decision(renamed, config, decision)
    assert quality_gate(renamed, updated)[0]
    assert not work.exists()
