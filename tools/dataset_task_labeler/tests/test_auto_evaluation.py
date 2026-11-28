from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
from conftest import fake_config

from dataset_task_labeler.auto_evaluation import (
    AUTOMATIC_DECISION_FILE,
    evaluate_auto_reference,
    reference_metrics,
    validate_auto_decision,
)
from dataset_task_labeler.config import LabelerConfig
from dataset_task_labeler.pilot import apply_decision, quality_gate
from dataset_task_labeler.taxonomy import TASK_NAMES, taxonomy_fingerprint


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _jsonl(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value) + "\n" for value in values), encoding="utf-8")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def automatic_pilot(tmp_path: Path) -> tuple[Path, LabelerConfig, Path]:
    work = tmp_path / "work"
    config = fake_config(tmp_path / "dataset", tmp_path, train_rows=8)
    samples = [
        {"sample_id": f"a{number:04d}", "input_id": number,
         "document": f"O documento {number} apresenta fatos explícitos.",
         "family": f"f{number:04d}", "split": "calibration" if number <= 4 else "test", "band": 0}
        for number in range(1, 9)
    ]
    sample_path = work / "pilot" / "annotation" / "sample.jsonl"
    _jsonl(sample_path, samples)
    masks = {entry["input_id"]: str(entry["input_id"] % 2) * 25 for entry in samples}
    candidates, report = {}, {"candidates": {}}
    for index, name in enumerate(config.pilot.candidates):
        predictions = work / "pilot" / "predictions" / f"candidate-{index}.jsonl"
        # The first passage abstains on all true positives. Only the independent
        # local review makes the complete pipeline match the GPT reference.
        _jsonl(predictions, [{"input_id": entry["input_id"], "status": "ok", "mask": masks[entry["input_id"]].replace("1", "2")} for entry in samples])
        engine = config.candidate_models[name]
        candidates[name] = {"run": f"candidate/{name}", "engine": engine.model_dump(mode="json"), "label_fingerprint": engine.label_fingerprint(config.dataset.revision), "predictions": str(predictions)}
        report["candidates"][name] = {"estimate": {"complete": True, "total_seconds": 10.0 + index, "total_days": 1.0, "review_layout": config.pilot.review_candidates[0]}}
    review_path = work / "pilot" / "predictions" / "review.jsonl"
    _jsonl(review_path, [{"input_id": entry["input_id"], "status": "ok", "mask": masks[entry["input_id"]]} for entry in samples])
    phases = work / "pilot" / "phases"
    _json(phases / "candidates.json", candidates)
    review_engine = config.candidate_models[config.pilot.review_candidates[0]]
    _json(phases / "review.json", {config.pilot.review_candidates[0]: {"run": f"review/{config.pilot.review_candidates[0]}", "engine": review_engine.model_dump(mode="json"), "label_fingerprint": review_engine.label_fingerprint(config.dataset.revision), "predictions": str(review_path)}, "rare_tasks": [TASK_NAMES[-1]]})
    _json(phases / "annotation.json", {"entries": [{key: value for key, value in entry.items() if key != "document"} for entry in samples]})
    _json(phases / "report.json", report)
    reference_path = work / "pilot" / "auto_annotation" / "reference.jsonl"
    rows = []
    for entry in samples:
        mask = masks[entry["input_id"]]
        rows.append({
            "sample_id": entry["sample_id"], "input_id": entry["input_id"],
            "document_sha256": hashlib.sha256(entry["document"].encode()).hexdigest(),
            "mask": mask, "model": "gpt-6.2-astra",
            "tasks": {task: {"label": int(mask[index]), "reason": "O critério foi avaliado.", "evidence": ["fatos explícitos"] if mask[index] == "1" else []} for index, task in enumerate(TASK_NAMES)},
        })
    _jsonl(reference_path, rows)
    _json(reference_path.parent / "manifest.json", {
        "format": "dataset-task-labeler/auto-reference-v1", "validation_kind": "automatic", "human_validated": False,
        "model": "gpt-6.2-astra", "prompt_fingerprint": "a" * 64,
        "taxonomy_fingerprint": taxonomy_fingerprint(), "sample_sha256": _hash(sample_path),
        "reference_sha256": _hash(reference_path), "complete": True,
        "total_documents": len(rows), "completed_documents": len(rows), "cost_usd": 0.5, "budget_usd": 100,
    })
    return work, config, reference_path


def _update_reference(reference_path: Path, mutate) -> None:
    rows = [json.loads(line) for line in reference_path.read_text().splitlines()]
    mutate(rows)
    _jsonl(reference_path, rows)
    manifest_path = reference_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["reference_sha256"] = _hash(reference_path)
    _json(manifest_path, manifest)


def test_independent_reference_scores_complete_pipeline_and_opens_explicit_automatic_gate(automatic_pilot) -> None:
    work, config, reference = automatic_pilot
    assert not quality_gate(work, config)[0]
    decision = evaluate_auto_reference(work, config, reference)
    chosen = config.pilot.candidates[0]
    assert decision["chosen"] == chosen
    assert decision["human_validated"] is False and decision["validation_kind"] == "automatic"
    assert decision["evaluations"][chosen]["test"]["conservative_macro_recall"] == 1.0
    assert decision["evaluations"][chosen + " (sem revisão)"]["test"]["macro_recall"] == 0.0
    assert decision["evaluations"][chosen]["decision_sources"]["reviewed_uncertain_documents"] == 4
    assert not (work / "pilot" / "decision.json").exists()
    assert (work / "pilot" / AUTOMATIC_DECISION_FILE).exists()
    updated = apply_decision(work, config, decision)
    approved, message = quality_gate(work, updated)
    assert approved and "automática" in message and "sem validação humana" in message


def test_reference_abstentions_are_not_negative_and_conservative_bounds_control_gate() -> None:
    reference = {"known": "1" * 25, "unknown": "2" * 25}
    positives = reference_metrics(reference, {"known": "1" * 25, "unknown": "1" * 25}, list(reference))
    assert positives["macro_precision"] == 1.0
    assert positives["conservative_macro_precision"] == 0.5
    assert positives["macro_recall"] == 1.0
    assert positives["coverage"] == 0.5 and positives["abstentions"] == 25
    negatives = reference_metrics(reference, {"known": "1" * 25, "unknown": "0" * 25}, list(reference))
    assert negatives["macro_recall"] == 1.0
    assert negatives["conservative_macro_recall"] == 0.5


def test_low_coverage_keeps_automatic_gate_closed(automatic_pilot) -> None:
    work, config, reference = automatic_pilot
    def abstain(rows):
        row = rows[-1]
        row["mask"] = "2" * 25
        for task in row["tasks"].values():
            task["label"] = 2
    _update_reference(reference, abstain)
    decision = evaluate_auto_reference(work, config, reference)
    assert not decision["passed"] and decision["chosen"] is None
    evaluation = decision["evaluations"][config.pilot.candidates[0]]
    assert not evaluation["checks"]["coverage"]
    assert evaluation["test"]["coverage"] == 0.75
    assert not quality_gate(work, config)[0]


@pytest.mark.parametrize("kind", ["incomplete", "sample", "taxonomy", "checksum", "local-model", "dataset-revision", "dataset-repo"])
def test_incompatible_or_incomplete_reference_is_rejected(automatic_pilot, kind) -> None:
    work, config, reference = automatic_pilot
    manifest_path = reference.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if kind == "incomplete":
        manifest["complete"] = False
    elif kind == "sample":
        manifest["sample_sha256"] = "b" * 64
    elif kind == "taxonomy":
        manifest["taxonomy_fingerprint"] = "b" * 64
    elif kind == "checksum":
        manifest["reference_sha256"] = "b" * 64
    elif kind == "local-model":
        manifest["model"] = config.review.model
    else:
        manifest["dataset"] = {"repo_id": config.dataset.repo_id, "revision": config.dataset.revision}
        manifest["dataset"]["revision" if kind == "dataset-revision" else "repo_id"] = "b" * 40
    _json(manifest_path, manifest)
    with pytest.raises(ValueError):
        evaluate_auto_reference(work, config, reference)
    assert not (work / "pilot" / AUTOMATIC_DECISION_FILE).exists()


@pytest.mark.parametrize("kind", ["missing", "duplicate", "document", "quote", "task-mask"])
def test_corrupt_reference_rows_are_rejected(automatic_pilot, kind) -> None:
    work, config, reference = automatic_pilot
    def corrupt(rows):
        if kind == "missing":
            rows.pop()
        elif kind == "duplicate":
            rows.append(rows[0])
        elif kind == "document":
            rows[0]["document_sha256"] = "b" * 64
        elif kind == "quote":
            rows[0]["tasks"][TASK_NAMES[0]]["evidence"] = ["conteúdo inventado"]
        else:
            rows[0]["tasks"][TASK_NAMES[0]]["label"] = 0
    _update_reference(reference, corrupt)
    with pytest.raises(ValueError):
        evaluate_auto_reference(work, config, reference)


def test_decision_is_invalidated_by_stale_predictions_and_sample(automatic_pilot) -> None:
    work, config, reference = automatic_pilot
    decision = evaluate_auto_reference(work, config, reference)
    updated = apply_decision(work, config, decision)
    assert validate_auto_decision(work, updated, decision)[0]
    prediction = work / "pilot" / "predictions" / "candidate-0.jsonl"
    original = prediction.read_text()
    prediction.write_text(original + "\n")
    assert not quality_gate(work, updated)[0]
    prediction.write_text(original)
    assert quality_gate(work, updated)[0]
    sample = work / "pilot" / "annotation" / "sample.jsonl"
    sample.write_text(sample.read_text() + "\n")
    assert not quality_gate(work, updated)[0]


def test_missing_review_outputs_block_approval_instead_of_becoming_negative(automatic_pilot) -> None:
    work, config, reference = automatic_pilot
    review_path = work / "pilot" / "predictions" / "review.jsonl"
    rows = [json.loads(line) for line in review_path.read_text().splitlines()]
    _jsonl(review_path, [row for row in rows if row["input_id"] != 5])
    decision = evaluate_auto_reference(work, config, reference)
    evaluation = decision["evaluations"][config.pilot.candidates[0]]
    assert evaluation["unavailable_predictions"] == 1
    assert not evaluation["checks"]["complete_predictions"]
    assert not decision["passed"]


def test_automatic_decision_cannot_masquerade_as_human(automatic_pilot) -> None:
    work, config, reference = automatic_pilot
    decision = evaluate_auto_reference(work, config, reference)
    updated = apply_decision(work, config, decision)
    (work / "pilot" / AUTOMATIC_DECISION_FILE).unlink()
    _json(work / "pilot" / "decision.json", decision)
    assert not quality_gate(work, updated)[0]


def test_gate_rechecks_coverage_instead_of_trusting_saved_checks(automatic_pilot) -> None:
    work, config, reference = automatic_pilot
    decision = evaluate_auto_reference(work, config, reference)
    updated = apply_decision(work, config, decision)
    test = decision["evaluations"][decision["chosen"]]["test"]
    test["coverage"] = 0.5
    assert not validate_auto_decision(work, updated, decision)[0]
    test["coverage"] = 1.0
    test["tasks"][0]["coverage"] = 0.5
    assert not validate_auto_decision(work, updated, decision)[0]


def test_coverage_requirement_cannot_be_silently_lowered(automatic_pilot) -> None:
    work, config, reference = automatic_pilot
    with pytest.raises(ValueError, match="min_coverage"):
        evaluate_auto_reference(work, config, reference, min_coverage=0.5)


def test_old_prediction_prompt_cannot_be_approved_as_current(automatic_pilot) -> None:
    work, config, reference = automatic_pilot
    path = work / "pilot" / "phases" / "candidates.json"
    candidates = json.loads(path.read_text())
    candidates[config.pilot.candidates[0]]["label_fingerprint"] = "old-prompt"
    _json(path, candidates)
    with pytest.raises(ValueError, match="old prompt"):
        evaluate_auto_reference(work, config, reference)


@pytest.mark.parametrize("current", [True, False])
def test_legacy_prediction_identity_is_checked_in_readonly_checkpoint(automatic_pilot, current) -> None:
    work, config, reference = automatic_pilot
    path = work / "pilot" / "phases" / "candidates.json"
    candidates = json.loads(path.read_text())
    run = candidates[config.pilot.candidates[0]]
    fingerprint = run.pop("label_fingerprint")
    _json(path, candidates)
    database = work / "pilot" / "runs" / f"{run['run'].replace('/', '_')}.db"
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE fingerprints(stage TEXT, fingerprint TEXT)")
        connection.execute("INSERT INTO fingerprints VALUES (?, ?)", ("pilot", f"{run['run']}:{fingerprint if current else 'old-prompt'}"))
    if current:
        assert evaluate_auto_reference(work, config, reference)["passed"]
    else:
        with pytest.raises(ValueError, match="old prompt"):
            evaluate_auto_reference(work, config, reference)
