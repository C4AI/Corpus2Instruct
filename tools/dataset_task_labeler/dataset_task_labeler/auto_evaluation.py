"""Evaluate local labeling pipelines against an explicitly automatic reference.

The automatic annotator is independent of the primary model and its reviewer.
An abstention is an unknown label, never an implicit negative. Conventional
metrics use known cells; separate worst-case bounds control approval.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from dataset_task_labeler.config import EngineConfig, LabelerConfig
from dataset_task_labeler.paths import resolve_path, same_location
from dataset_task_labeler.taxonomy import TASK_NAMES, taxonomy_fingerprint


AUTOMATIC_DECISION_FILE = "automatic_decision.json"
REFERENCE_FORMAT = "dataset-task-labeler/auto-reference-v1"
LOCATION_KEYS = frozenset({"path", "manifest_path"})
"""Provenance fields that only record where a file was; mapped, never checksummed."""
MIN_REFERENCE_COVERAGE = 0.95


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mask(value: Any, *, binary: bool = False) -> bool:
    return isinstance(value, str) and len(value) == len(TASK_NAMES) and set(value) <= set("01" if binary else "012")


def _load_reference(work_dir: Path, config: LabelerConfig, reference_path: Path) -> tuple[dict[str, str], dict[str, Any], list[dict[str, Any]]]:
    sample_path = work_dir / "pilot" / "annotation" / "sample.jsonl"
    samples = _read_jsonl(sample_path)
    if not samples:
        raise ValueError("automatic reference cannot evaluate an empty sample")
    entries: dict[str, dict[str, Any]] = {}
    families: dict[str, str] = {}
    for entry in samples:
        key = entry.get("sample_id")
        if not isinstance(key, str) or not key or key in entries or not isinstance(entry.get("document"), str):
            raise ValueError("annotation sample contains an invalid or duplicate document")
        if entry.get("split") not in {"calibration", "test"}:
            raise ValueError("annotation sample must identify calibration/test splits")
        family = entry.get("family")
        if not isinstance(family, str) or not family:
            raise ValueError("annotation sample must identify document families")
        if family in families and families[family] != entry["split"]:
            raise ValueError("a document family appears in both calibration and test")
        families[family] = entry["split"]
        entries[key] = entry
    if {entry["split"] for entry in samples} != {"calibration", "test"}:
        raise ValueError("automatic evaluation needs nonempty calibration and test splits")

    manifest_path = reference_path.parent / "manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("format") != REFERENCE_FORMAT or manifest.get("validation_kind") != "automatic" or manifest.get("human_validated") is not False:
        raise ValueError("reference manifest must explicitly identify automatic, non-human annotation")
    if manifest.get("complete") is not True:
        raise ValueError("automatic reference is incomplete")
    if manifest.get("sample_sha256") != _sha256(sample_path):
        raise ValueError("automatic reference was annotated from a different sample")
    if manifest.get("taxonomy_fingerprint") != taxonomy_fingerprint():
        raise ValueError("automatic reference uses a different taxonomy")
    if manifest.get("dataset_revision", config.dataset.revision) != config.dataset.revision:
        raise ValueError("automatic reference uses a different dataset revision")
    dataset = manifest.get("dataset")
    if dataset is not None and (
        not isinstance(dataset, dict)
        or dataset.get("revision") != config.dataset.revision
        or dataset.get("repo_id") != config.dataset.repo_id
    ):
        raise ValueError("automatic reference uses a different dataset repository or revision")
    if manifest.get("total_documents") != len(entries) or manifest.get("completed_documents") != len(entries):
        raise ValueError("automatic reference manifest has incomplete document counts")
    if not isinstance(manifest.get("prompt_fingerprint"), str) or not manifest["prompt_fingerprint"]:
        raise ValueError("automatic reference must identify the annotation prompt")
    model = manifest.get("model")
    local_models = {config.primary.model, config.review.model, *(engine.model for engine in config.candidate_models.values())}
    if not isinstance(model, str) or not model.startswith("gpt-") or model in local_models:
        raise ValueError("automatic reference must come from an independent GPT annotator, not a pipeline model")
    reference_sha = _sha256(reference_path)
    if manifest.get("reference_sha256") != reference_sha:
        raise ValueError("automatic reference checksum differs from its manifest")

    masks: dict[str, str] = {}
    for row in _read_jsonl(reference_path):
        key = row.get("sample_id")
        if key not in entries or key in masks:
            raise ValueError(f"automatic reference has an extra or duplicate sample_id: {key!r}")
        entry = entries[key]
        if row.get("input_id") != entry["input_id"]:
            raise ValueError(f"automatic reference input_id differs for {key}")
        if row.get("document_sha256") != hashlib.sha256(entry["document"].encode("utf-8")).hexdigest():
            raise ValueError(f"automatic reference document differs for {key}")
        mask = row.get("mask")
        if not _mask(mask):
            raise ValueError(f"automatic reference has an invalid mask for {key}")
        if row.get("model", model) != model:
            raise ValueError(f"automatic reference mixes annotator models for {key}")
        tasks = row.get("tasks")
        if not isinstance(tasks, dict) or set(tasks) != set(TASK_NAMES):
            raise ValueError(f"automatic reference must retain all task decisions for {key}")
        for index, task in enumerate(TASK_NAMES):
            detail = tasks[task]
            if not isinstance(detail, dict) or type(detail.get("label")) is not int or str(detail["label"]) != mask[index]:
                raise ValueError(f"automatic reference task label disagrees with its mask for {key}/{task}")
            if not isinstance(detail.get("reason"), str) or not detail["reason"].strip():
                raise ValueError(f"automatic reference lacks a reason for {key}/{task}")
            evidence = detail.get("evidence")
            if not isinstance(evidence, list) or any(not isinstance(quote, str) for quote in evidence):
                raise ValueError(f"automatic reference has invalid evidence for {key}/{task}")
            if mask[index] == "1" and (not evidence or any(not quote or quote not in entry["document"] for quote in evidence)):
                raise ValueError(f"automatic positive lacks literal document evidence for {key}/{task}")
        masks[key] = mask
    if set(masks) != set(entries):
        raise ValueError("automatic reference does not cover the entire annotation sample")
    provenance = {
        "path": str(reference_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "reference_sha256": reference_sha,
        "manifest_sha256": _sha256(manifest_path),
        **{key: manifest.get(key) for key in ("model", "prompt_fingerprint", "taxonomy_fingerprint", "sample_sha256", "cost_usd", "budget_usd")},
    }
    return masks, provenance, samples


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _mean(rows: Sequence[dict[str, Any]], field: str) -> float | None:
    values = [row[field] for row in rows if row[field] is not None]
    return sum(values) / len(values) if values else None


def reference_metrics(reference: Mapping[str, str], predicted: Mapping[str, str], keys: Sequence[str]) -> dict[str, Any]:
    """Known-cell scores and conservative bounds without turning 2 into 0."""

    tasks: list[dict[str, Any]] = []
    for index, task in enumerate(TASK_NAMES):
        tp = fp = fn = tn = unknown_positive = unknown_negative = 0
        for key in keys:
            truth, guess = reference[key][index], predicted[key][index]
            if truth == "2":
                if guess == "1":
                    unknown_positive += 1
                else:
                    unknown_negative += 1
            elif truth == "1" and guess == "1":
                tp += 1
            elif guess == "1":
                fp += 1
            elif truth == "1":
                fn += 1
            else:
                tn += 1
        known = tp + fp + fn + tn
        support = tp + fn
        conservative_precision = _ratio(tp, tp + fp + unknown_positive)
        # Missing a supported task entirely must not disappear from the gate's
        # precision average just because mathematical precision is undefined.
        if conservative_precision is None and support:
            conservative_precision = 0.0
        tasks.append({
            "task": task, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "support": support, "known_cells": known,
            "abstentions": unknown_positive + unknown_negative,
            "coverage": known / len(keys) if keys else 0.0,
            "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "npv": _ratio(tn, tn + fn),
            "conservative_precision": conservative_precision,
            "conservative_recall": _ratio(tp, tp + fn + unknown_negative),
        })
    cells = len(keys) * len(TASK_NAMES)
    abstentions = sum(row["abstentions"] for row in tasks)
    empty = [key for key in keys if "1" not in predicted[key]]
    return {
        "documents": len(keys), "cells": cells, "abstentions": abstentions,
        "coverage": (cells - abstentions) / cells if cells else 0.0,
        "macro_precision": _mean(tasks, "precision"),
        "macro_recall": _mean(tasks, "recall"), "macro_npv": _mean(tasks, "npv"),
        "conservative_macro_precision": _mean(tasks, "conservative_precision"),
        "conservative_macro_recall": _mean(tasks, "conservative_recall"),
        "unsupported_tasks": [row["task"] for row in tasks if not row["support"]],
        "tasks": tasks,
        "empty_lists": {
            "predicted_empty": len(empty),
            "predicted_empty_with_reference_tasks": sum("1" in reference[key] for key in empty),
            "predicted_empty_with_abstentions": sum("2" in reference[key] for key in empty),
            "reference_empty_known": sum(reference[key] == "0" * len(TASK_NAMES) for key in keys),
        },
    }


def _prediction(primary: dict[str, Any] | None, reviewer: dict[str, Any] | None, *, with_review: bool) -> str | None:
    from dataset_task_labeler.pilot import pipeline_mask

    if primary is None or primary.get("status") not in {"ok", "long"}:
        return None
    if primary["status"] == "ok" and not _mask(primary.get("mask")):
        return None
    needs_review = primary["status"] == "long" or (with_review and "2" in primary["mask"])
    if needs_review and (reviewer is None or reviewer.get("status") != "ok" or not _mask(reviewer.get("mask"))):
        return None
    mask = pipeline_mask(primary, reviewer, review=with_review)
    return mask if _mask(mask, binary=True) else None


def _validate_run_identity(work_dir: Path, config: LabelerConfig, run: dict[str, Any], expected_engine: EngineConfig) -> None:
    """Require proof that measured predictions used the current label prompt.

    New phase reports pin their identity explicitly. Older pilot reports have
    the same identity in their run-local SQLite database instead.
    """

    expected = expected_engine.label_fingerprint(config.dataset.revision)
    measured_engine = EngineConfig.model_validate(run.get("engine"))
    if measured_engine.label_fingerprint(config.dataset.revision) != expected:
        raise ValueError("pilot predictions use a different model or decoding configuration; redo the pilot")
    declared = run.get("label_fingerprint")
    if declared is not None and declared != expected:
        raise ValueError("pilot predictions use an old prompt or taxonomy; redo the pilot")
    run_name = run.get("run")
    if not isinstance(run_name, str) or not run_name:
        raise ValueError("pilot predictions do not identify their measured run")
    database = work_dir / "pilot" / "runs" / f"{run_name.replace('/', '_')}.db"
    if database.exists():
        try:
            connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
            try:
                row = connection.execute("SELECT 1 FROM fingerprints WHERE stage = 'pilot' AND fingerprint = ?", (f"{run_name}:{expected}",)).fetchone()
            finally:
                connection.close()
        except sqlite3.Error as exc:
            raise ValueError("pilot prediction identity cannot be verified from its checkpoint") from exc
        if row is None:
            raise ValueError("pilot checkpoint was measured with an old prompt or taxonomy; redo the pilot")
    elif declared is None:
        raise ValueError("legacy pilot predictions lack their fingerprint checkpoint; redo the pilot")


def evaluate_auto_reference(work_dir: Path, config: LabelerConfig, reference_path: Path, *, min_coverage: float = 0.95) -> dict[str, Any]:
    """Score the frozen pilot against GPT labels and record automatic approval."""

    from dataset_task_labeler.pilot import _reference_run, _tuned, _write_json, load_predictions

    if not math.isfinite(min_coverage) or not MIN_REFERENCE_COVERAGE <= min_coverage <= 1:
        raise ValueError(f"min_coverage must be in [{MIN_REFERENCE_COVERAGE}, 1]")
    work_dir, reference_path = Path(work_dir), Path(reference_path)
    phase_dir = work_dir / "pilot" / "phases"
    phases = {}
    for name in ("candidates", "review", "annotation", "report"):
        path = phase_dir / f"{name}.json"
        if not path.exists():
            raise RuntimeError(f"pilot phase {name} is not finished; run `pilot` first")
        phases[name] = _read_json(path)
    reference, provenance, samples = _load_reference(work_dir, config, reference_path)
    entries = {entry["sample_id"]: entry for entry in samples}
    phase_entries = phases["annotation"]["entries"]
    if len(phase_entries) != len(entries) or {entry["sample_id"] for entry in phase_entries} != set(entries):
        raise ValueError("annotation phase differs from the annotated sample")
    for entry in phase_entries:
        if any(entry.get(key) != entries[entry["sample_id"]].get(key) for key in ("input_id", "split", "family", "band")):
            raise ValueError("annotation phase metadata differs from the annotated sample")
    reviewer_run = _reference_run(config, phases["review"])
    reviewer_engine = config.candidate_models.get(config.pilot.review_candidates[0], config.review)
    _validate_run_identity(work_dir, config, reviewer_run, reviewer_engine)
    reviewer = load_predictions(reviewer_run["predictions"])
    split_keys = {name: [entry["sample_id"] for entry in samples if entry["split"] == name] for name in ("calibration", "test")}
    rare = phases["review"].get("rare_tasks", [])
    evaluations: dict[str, Any] = {}
    artifact_paths = {work_dir / "pilot" / "annotation" / "sample.jsonl", reference_path, reference_path.parent / "manifest.json"}
    artifact_paths.update(phase_dir / f"{name}.json" for name in phases)
    # Phase reports record prediction files with absolute paths; hash the
    # mapped file, so a renamed checkout records and checks its real location.
    artifact_paths.add(Path(resolve_path(reviewer_run["predictions"])))

    def score(name: str, predictions: dict[int, dict[str, Any]], *, with_review: bool, cost: dict[str, Any] | None) -> None:
        predicted = {}
        missing = []
        routes = {"primary_documents": 0, "reviewed_uncertain_documents": 0, "review_only_documents": 0, "review_changed_positions": 0}
        for key, entry in entries.items():
            primary = predictions.get(entry["input_id"])
            final = _prediction(primary, reviewer.get(entry["input_id"]), with_review=with_review)
            if final is None:
                missing.append(key)
                final = "0" * len(TASK_NAMES)
            elif primary["status"] == "long":
                routes["review_only_documents"] += 1
            elif with_review and "2" in primary["mask"]:
                routes["reviewed_uncertain_documents"] += 1
                routes["review_changed_positions"] += sum(a != b for a, b in zip(primary["mask"].replace("2", "0"), final, strict=True))
            else:
                routes["primary_documents"] += 1
            predicted[key] = final
        evaluation: dict[str, Any] = {"estimate": cost, "unavailable_predictions": len(missing), "decision_sources": routes}
        for split, keys in split_keys.items():
            result = reference_metrics(reference, predicted, keys)
            result["unavailable_predictions"] = sum(key in missing for key in keys)
            result["rare_tasks"] = [row for row in result["tasks"] if row["task"] in rare]
            long_keys = [key for key in keys if entries[key].get("band") == len(config.pilot.length_bands)]
            if long_keys:
                result["long_texts"] = reference_metrics(reference, predicted, long_keys)
            evaluation[split] = result
        test = evaluation["test"]
        checks = {
            "macro_precision": (test["conservative_macro_precision"] or 0) >= config.pilot.precision_target,
            "macro_recall": (test["conservative_macro_recall"] or 0) >= config.pilot.recall_target,
            "coverage": test["coverage"] >= min_coverage,
            "task_coverage": all(row["coverage"] >= min_coverage for row in test["tasks"]),
            "complete_predictions": not missing,
            "positive_support": any(row["support"] for row in test["tasks"]),
        }
        warnings = [f"{task}: sem exemplos positivos na referência de teste" for task in test["unsupported_tasks"]]
        for row in test["rare_tasks"]:
            if row["conservative_precision"] is not None and row["conservative_precision"] < config.pilot.rare_task_floor_precision:
                warnings.append(f"{row['task']}: precisão conservadora abaixo da meta de tarefa rara")
            if row["conservative_recall"] is not None and row["conservative_recall"] < config.pilot.rare_task_floor_recall:
                warnings.append(f"{row['task']}: recall conservador abaixo da meta de tarefa rara")
        evaluation.update(checks=checks, warnings=warnings, passes=all(checks.values()))
        evaluations[name] = evaluation

    for name in config.pilot.candidates:
        if name not in phases["candidates"]:
            continue
        path = Path(resolve_path(phases["candidates"][name]["predictions"]))
        _validate_run_identity(work_dir, config, phases["candidates"][name], config.candidate_models[name])
        artifact_paths.add(path)
        predictions = load_predictions(path)
        cost = phases["report"]["candidates"].get(name, {}).get("estimate")
        score(name, predictions, with_review=True, cost=cost)
        score(f"{name} (sem revisão)", predictions, with_review=False, cost=None)
    score(f"{config.pilot.review_candidates[0]} (referência local)", reviewer, with_review=False, cost=None)
    eligible = [
        (evaluations[name]["estimate"]["total_seconds"], name)
        for name in config.pilot.candidates
        if name in evaluations and evaluations[name]["passes"]
        and (evaluations[name]["estimate"] or {}).get("complete")
        and math.isfinite(evaluations[name]["estimate"].get("total_seconds", math.inf))
        and evaluations[name]["estimate"]["total_seconds"] > 0
    ]
    chosen = min(eligible)[1] if eligible else None
    decision: dict[str, Any] = {
        "validation_kind": "automatic", "human_validated": False,
        "metric_description": "Concordância com referência automática GPT; não comprova precisão ou recall humanos.",
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_revision": config.dataset.revision, "reference": provenance,
        "targets": {"macro_precision": config.pilot.precision_target, "macro_recall": config.pilot.recall_target, "min_coverage": min_coverage, "gate_metric": "conservative_bounds"},
        "passed": chosen is not None, "chosen": chosen,
        "warnings": evaluations[chosen]["warnings"] if chosen else [], "evaluations": evaluations,
    }
    if chosen:
        sweep_path = phase_dir / "sweep.json"
        sweep = _read_json(sweep_path) if sweep_path.exists() else None
        if sweep_path.exists():
            artifact_paths.add(sweep_path)
        primary = _tuned(config, chosen, sweep)
        layout = evaluations[chosen]["estimate"].get("review_layout") or config.pilot.review_candidates[0]
        review_engine = config.candidate_models.get(layout, config.review)
        decision.update(primary=primary.model_dump(mode="json"), review=review_engine.model_dump(mode="json"), primary_fingerprint=primary.label_fingerprint(config.dataset.revision), review_fingerprint=review_engine.label_fingerprint(config.dataset.revision))
    decision["evaluation_artifacts"] = [{"path": str(path.resolve()), "sha256": _sha256(path)} for path in sorted(artifact_paths, key=str)]
    _write_json(work_dir / "pilot" / AUTOMATIC_DECISION_FILE, decision)
    return decision


def validate_auto_decision(work_dir: Path, config: LabelerConfig, decision: dict[str, Any]) -> tuple[bool, str]:
    """Validate an automatic decision and every artifact it was derived from."""

    try:
        if decision.get("validation_kind") != "automatic" or decision.get("human_validated") is not False:
            return False, "a decisão não identifica validação automática"
        if not decision.get("passed") or decision.get("chosen") not in config.pilot.candidates:
            return False, "nenhuma configuração atingiu as metas da avaliação automática"
        if decision.get("dataset_revision") != config.dataset.revision:
            return False, "a avaliação automática usa outra revisão do dataset"
        fingerprints = config.fingerprints()
        if decision.get("primary_fingerprint") != fingerprints["primary"] or decision.get("review_fingerprint") != fingerprints["review"]:
            return False, "a configuração atual difere da escolhida na avaliação automática"
        provenance = decision.get("reference") or {}
        # Recorded locations may name an old checkout root: they are compared
        # and opened through the checkout's path map; every checksum, model and
        # fingerprint is still compared exactly.
        reference_path = Path(resolve_path(provenance["path"]))
        _reference, current, _samples = _load_reference(Path(work_dir), config, reference_path)
        for key in current:
            if key in LOCATION_KEYS:
                if not same_location(provenance.get(key), current.get(key)):
                    return False, "a referência automática mudou após a avaliação"
            elif current.get(key) != provenance.get(key):
                return False, "a referência automática mudou após a avaliação"
        artifacts = decision.get("evaluation_artifacts")
        if not artifacts:
            return False, "a decisão automática não registra os artefatos avaliados"
        for artifact in artifacts:
            if _sha256(Path(resolve_path(artifact["path"]))) != artifact["sha256"]:
                return False, "os artefatos do piloto mudaram após a avaliação automática"
        evaluation = decision["evaluations"][decision["chosen"]]
        required_checks = {"macro_precision", "macro_recall", "coverage", "task_coverage", "complete_predictions", "positive_support"}
        if not evaluation.get("passes") or set(evaluation["checks"]) != required_checks or not all(value is True for value in evaluation["checks"].values()):
            return False, "a configuração não passou nos critérios da avaliação automática"
        targets = decision["targets"]
        test = evaluation["test"]
        if targets.get("gate_metric") != "conservative_bounds" or targets["macro_precision"] < config.pilot.precision_target or targets["macro_recall"] < config.pilot.recall_target:
            return False, "as metas atuais diferem da aprovação automática"
        if (test["conservative_macro_precision"] or 0) < config.pilot.precision_target or (test["conservative_macro_recall"] or 0) < config.pilot.recall_target:
            return False, "a configuração não atingiu as metas conservadoras"
        min_coverage = targets["min_coverage"]
        if not math.isfinite(min_coverage) or not MIN_REFERENCE_COVERAGE <= min_coverage <= 1:
            return False, "a meta de cobertura da avaliação automática é inválida"
        if not math.isfinite(test["coverage"]) or test["coverage"] < min_coverage or len(test["tasks"]) != len(TASK_NAMES) or any(not math.isfinite(row["coverage"]) or row["coverage"] < min_coverage for row in test["tasks"]):
            return False, "a referência automática não atingiu a cobertura mínima"
        if evaluation["unavailable_predictions"] or not any(row["support"] for row in test["tasks"]):
            return False, "a avaliação automática não tem predições completas ou suporte positivo"
    except (OSError, ValueError, KeyError, TypeError):
        return False, "a proveniência da avaliação automática está ausente, inválida ou desatualizada"
    return True, f"configuração aprovada por avaliação automática (sem validação humana): {decision['chosen']}"
