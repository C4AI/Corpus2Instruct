from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from sft_dataset_creator.config import CANONICAL_TASKS, SourceConfig
from sft_dataset_creator.profiles import document_is_eligible
from sft_dataset_creator.registry import create


@dataclass(frozen=True)
class PreflightResult:
    total_rows: int
    eligible_documents: int
    selected_documents: int
    task_names: tuple[str, ...]
    max_attempts: int

    @property
    def task_count(self) -> int:
        return len(self.task_names)

    @property
    def tasks_per_document(self) -> int:
        return self.task_count

    @property
    def planned_pairs(self) -> int:
        return self.selected_documents * self.tasks_per_document

    @property
    def initial_requests(self) -> int:
        return self.planned_pairs

    @property
    def max_requests(self) -> int:
        return self.planned_pairs * self.max_attempts


def count_preflight(
    source_config: SourceConfig,
    *,
    profile: str | None,
    document_count: int | None,
    selection_fraction: float | None,
    task_names: tuple[str, ...] | list[str] = CANONICAL_TASKS,
    max_attempts: int = 3,
    progress_every: int = 100_000,
    progress_callback: Callable[[int, int], None] | None = None,
) -> PreflightResult:
    if (document_count is None) == (selection_fraction is None):
        raise ValueError("define exactly one of document_count or selection_fraction")
    if selection_fraction is not None and selection_fraction <= 0.0:
        raise ValueError("selection_fraction must be greater than zero")
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least one")
    requested_tasks = tuple(task_names)
    if not requested_tasks:
        raise ValueError("at least one task is required")
    if len(set(requested_tasks)) != len(requested_tasks):
        raise ValueError("task names must be unique")
    unknown = sorted(set(requested_tasks) - set(CANONICAL_TASKS))
    if unknown:
        raise ValueError(f"unknown task name(s): {', '.join(unknown)}")
    requested = set(requested_tasks)
    normalized_tasks = tuple(name for name in CANONICAL_TASKS if name in requested)

    source = create("sources", source_config.plugin, source_config)
    total = 0
    eligible = 0
    for document in source.iter_documents():
        total += 1
        if document_is_eligible(document, profile):
            eligible += 1
        if progress_callback is not None and progress_every > 0 and total % progress_every == 0:
            progress_callback(total, eligible)

    if document_count is not None:
        selected = min(document_count, eligible)
    else:
        fraction = selection_fraction if selection_fraction is not None else 1.0
        selected = max(1, math.ceil(eligible * fraction)) if eligible else 0

    return PreflightResult(
        total_rows=total,
        eligible_documents=eligible,
        selected_documents=selected,
        task_names=normalized_tasks,
        max_attempts=max_attempts,
    )
