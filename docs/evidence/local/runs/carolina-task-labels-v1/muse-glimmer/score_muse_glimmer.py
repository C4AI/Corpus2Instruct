"""Score Muse Glimmer against the automatic GPT reference with the pilot's gate.

Uses the same functions as ``auto_evaluation.evaluate_auto_reference``: the
gate is conservative macro precision >= 0.90 and recall >= 0.85 on the test
split, coverage >= 0.95 overall and per task, and a prediction for every
document. Uncertain marks (2) count as not applicable, as for any primary
labeler scored without a reviewer.

Usage: .venv/bin/python runs/carolina-task-labels-v1/muse-glimmer/score_muse_glimmer.py
"""

from __future__ import annotations

import json
from pathlib import Path

from dataset_task_labeler.auto_evaluation import _load_reference, _prediction, reference_metrics
from dataset_task_labeler.config import load_config
from dataset_task_labeler.pilot import load_predictions
from dataset_task_labeler.taxonomy import TASK_NAMES

WORK = Path("/home/matheuscm/sft-dataset-creator/runs/carolina-task-labels-v1")
OUT = WORK / "muse-glimmer"
MIN_COVERAGE = 0.95


def main() -> None:
    config = load_config(WORK)
    reference, _provenance, samples = _load_reference(WORK, config, WORK / "pilot" / "auto_annotation" / "reference.jsonl")
    split_keys = {name: [entry["sample_id"] for entry in samples if entry["split"] == name] for name in ("calibration", "test")}
    rows = [json.loads(line) for line in (OUT / "predictions.jsonl").open()]
    muse = {row["sample_id"]: row for row in rows if row["group"] == "annotation"}

    phases = WORK / "pilot" / "phases"
    candidates = json.loads((phases / "candidates.json").read_text())
    review = json.loads((phases / "review.json").read_text())
    gemma = load_predictions(review["gemma4-31b-qat/tp4"]["predictions"])
    qwen = load_predictions(candidates["qwen3-8b-fp8/named"]["predictions"])
    by_input = {entry["sample_id"]: entry["input_id"] for entry in samples}

    systems: dict[str, dict[str, str]] = {"muse-glimmer-30b-fp8/named": {}, "qwen3-8b-fp8/named (+gemma)": {}, "gemma4-31b-qat/tp4": {}}
    missing = {name: 0 for name in systems}
    for key in reference:
        row = muse.get(key)
        mask = row["mask"].replace("2", "0") if row and row["status"] == "ok" else None
        systems["muse-glimmer-30b-fp8/named"][key] = mask or "0" * 25
        missing["muse-glimmer-30b-fp8/named"] += mask is None
        input_id = by_input[key]
        pipeline = _prediction(qwen.get(input_id), gemma.get(input_id), with_review=True)
        systems["qwen3-8b-fp8/named (+gemma)"][key] = pipeline or "0" * 25
        missing["qwen3-8b-fp8/named (+gemma)"] += pipeline is None
        alone = _prediction(gemma.get(input_id), None, with_review=False)
        systems["gemma4-31b-qat/tp4"][key] = alone or "0" * 25
        missing["gemma4-31b-qat/tp4"] += alone is None

    test_keys = split_keys["test"]
    positive_rate = {task: sum(reference[key][i] == "1" for key in test_keys) / len(test_keys) for i, task in enumerate(TASK_NAMES)}
    discriminative = [i for i, task in enumerate(TASK_NAMES) if positive_rate[task] < 0.95]

    def discriminative_macro(predicted: dict[str, str]) -> tuple[float, float]:
        precisions, recalls = [], []
        for i in discriminative:
            tp = sum(predicted[k][i] == "1" and reference[k][i] == "1" for k in test_keys)
            fp = sum(predicted[k][i] == "1" and reference[k][i] == "0" for k in test_keys)
            fn = sum(predicted[k][i] != "1" and reference[k][i] == "1" for k in test_keys)
            if tp + fp:
                precisions.append(tp / (tp + fp))
            if tp + fn:
                recalls.append(tp / (tp + fn))
        return sum(precisions) / len(precisions), sum(recalls) / len(recalls)

    report = {}
    for name, predicted in systems.items():
        test = reference_metrics(reference, predicted, test_keys)
        calibration = reference_metrics(reference, predicted, split_keys["calibration"])
        checks = {
            "macro_precision": (test["conservative_macro_precision"] or 0) >= config.pilot.precision_target,
            "macro_recall": (test["conservative_macro_recall"] or 0) >= config.pilot.recall_target,
            "coverage": test["coverage"] >= MIN_COVERAGE,
            "task_coverage": all(row["coverage"] >= MIN_COVERAGE for row in test["tasks"]),
            "complete_predictions": missing[name] == 0,
        }
        disc_p, disc_r = discriminative_macro(predicted)
        tasks_per_doc = sum(mask.count("1") for mask in predicted.values()) / len(predicted)
        report[name] = {
            "test": {key: test[key] for key in ("conservative_macro_precision", "conservative_macro_recall", "macro_precision", "macro_recall", "coverage")},
            "calibration": {key: calibration[key] for key in ("conservative_macro_precision", "conservative_macro_recall")},
            "discriminative_test": {"tasks": [TASK_NAMES[i] for i in discriminative], "macro_precision": disc_p, "macro_recall": disc_r},
            "tasks_per_document": tasks_per_doc, "missing_predictions": missing[name],
            "checks": checks, "passes": all(checks.values()),
            "per_task_test": {row["task"]: {"precision": row["precision"], "recall": row["recall"], "support": row["support"]} for row in test["tasks"]},
        }
    (OUT / "score.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    reference_rate = sum(reference[k].count("1") for k in reference) / len(reference)
    print(f"referência GPT: {reference_rate:.1f} tarefas/doc; discriminativas no teste: {len(discriminative)}")
    print(f"{'sistema':32s} {'P cons':>7s} {'R cons':>7s} {'P disc':>7s} {'R disc':>7s} {'tar/doc':>8s}  passa")
    for name, row in report.items():
        print(f"{name:32s} {row['test']['conservative_macro_precision']:7.3f} {row['test']['conservative_macro_recall']:7.3f} "
              f"{row['discriminative_test']['macro_precision']:7.3f} {row['discriminative_test']['macro_recall']:7.3f} {row['tasks_per_document']:8.1f}  "
              f"{'sim' if row['passes'] else 'não'} {[k for k, v in row['checks'].items() if not v]}")


if __name__ == "__main__":
    main()
