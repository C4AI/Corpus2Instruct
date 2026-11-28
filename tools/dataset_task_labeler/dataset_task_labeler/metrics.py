"""Precision/recall per task, macro averages and inter-annotator agreement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

from dataset_task_labeler.taxonomy import TASK_NAMES


@dataclass(frozen=True)
class TaskMetrics:
    task: str
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float | None
    recall: float | None
    f1: float | None
    npv: float | None

    @property
    def support(self) -> int:
        return self.tp + self.fn

    def as_dict(self) -> dict[str, object]:
        return {**asdict(self), "support": self.support}


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def task_metrics(gold: Mapping[str, str], predicted: Mapping[str, str], keys: Sequence[str]) -> list[TaskMetrics]:
    """Binary metrics per task. Masks hold ``0``/``1``; any other value counts as negative."""

    results: list[TaskMetrics] = []
    for index, name in enumerate(TASK_NAMES):
        tp = fp = fn = tn = 0
        for key in keys:
            truth = gold[key][index] == "1"
            guess = predicted[key][index] == "1"
            if truth and guess:
                tp += 1
            elif guess:
                fp += 1
            elif truth:
                fn += 1
            else:
                tn += 1
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, tp + fn)
        if precision is None or recall is None:
            f1 = None
        elif precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        results.append(TaskMetrics(name, tp, fp, fn, tn, precision, recall, f1, _ratio(tn, tn + fn)))
    return results


def macro(metrics: Sequence[TaskMetrics], field: str, *, tasks: Sequence[str] | None = None) -> float | None:
    """Mean over tasks where the metric is defined.

    Precision is undefined for a task the model never predicts; recall is
    undefined for a task with no gold positives. Such tasks are left out of
    the average and reported with their support instead.
    """

    selected = [item for item in metrics if tasks is None or item.task in tasks]
    values = [getattr(item, field) for item in selected if getattr(item, field) is not None]
    return sum(values) / len(values) if values else None


def empty_list_audit(gold: Mapping[str, str], predicted: Mapping[str, str], keys: Sequence[str]) -> dict[str, object]:
    empty = [key for key in keys if "1" not in predicted[key]]
    wrong = [key for key in empty if "1" in gold[key]]
    gold_empty = [key for key in keys if "1" not in gold[key]]
    return {
        "predicted_empty": len(empty),
        "predicted_empty_with_gold_tasks": len(wrong),
        "gold_empty": len(gold_empty),
        "examples": wrong[:20],
    }


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float | None:
    if len(first) != len(second) or not first:
        return None
    total = len(first)
    observed = sum(1 for a, b in zip(first, second, strict=True) if a == b) / total
    labels = set(first) | set(second)
    expected = sum((first.count(label) / total) * (second.count(label) / total) for label in labels)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else None
    return (observed - expected) / (1 - expected)


def agreement(first: Mapping[str, str], second: Mapping[str, str]) -> dict[str, dict[str, float | int | None]]:
    keys = sorted(set(first) & set(second))
    report: dict[str, dict[str, float | int | None]] = {}
    for index, name in enumerate(TASK_NAMES):
        a = [first[key][index] for key in keys]
        b = [second[key][index] for key in keys]
        agree = sum(1 for x, y in zip(a, b, strict=True) if x == y)
        report[name] = {
            "agreement": agree / len(keys) if keys else None,
            "kappa": cohen_kappa(a, b),
            "disagreements": len(keys) - agree,
            "positives_a": a.count("1"),
            "positives_b": b.count("1"),
        }
    return report
