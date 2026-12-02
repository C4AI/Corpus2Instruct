"""Reader of the prepared base and planner for assigned document-task pairs.

The base is already selected for diversity, labeled and materialized by an
external process. This module only reads it: one slot per (document, task)
pair received, no selection, classifier, labeling or expansion to every task.
"""

from __future__ import annotations

import json
import math
import shutil
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from corpus2instruct.assigned.catalog import (
    ACTIVE_TASKS,
    ASSIGNED_PAIRS,
    ASSIGNED_RECIPE,
    CATALOG_VERSION,
    DIFFICULTIES,
    TASK_ALIASES,
    ResolvedTask,
    VariantScheduler,
    active_tasks_for_contract,
    resolve_assigned_tasks,
    variant_params,
)
from corpus2instruct.config import AssignedProjectConfig, save_config
from corpus2instruct.models import DatasetPlan, Document, PlannedSlot, RunManifest
from corpus2instruct.paths import resolve_path
from corpus2instruct.registry import create
from corpus2instruct.sources import get_nested
from corpus2instruct.state import RunState


_MISSING = object()

INPUT_ERROR_CODES = (
    "missing_document_id",
    "duplicate_document_id",
    "missing_task_list",
    "invalid_task_list",
    "unknown_task",
    "missing_text",
    "unreadable_text_ref",
    "invalid_variant",
    "invalid_difficulty",
)


@dataclass(frozen=True)
class InputIssue:
    row: int
    document_id: str | None
    code: str
    detail: str

    def describe(self) -> str:
        identity = f"document {self.document_id!r}" if self.document_id else "no document id"
        return f"row {self.row} ({identity}): {self.code}: {self.detail}"


class InputContractError(ValueError):
    """The base violates its contract; no call was made and no run was created."""

    def __init__(self, issues: list[InputIssue], total: int) -> None:
        self.issues = issues
        self.total = total
        shown = "\n".join(f"  - {issue.describe()}" for issue in issues)
        more = f"\n  ... and {total - len(issues)} more" if total > len(issues) else ""
        super().__init__(f"input contract violated in {total} row(s):\n{shown}{more}")

    @property
    def codes(self) -> list[str]:
        return [issue.code for issue in self.issues]


@dataclass
class AssignedRow:
    index: int
    document: Document
    tasks: list[ResolvedTask]
    variants: dict[str, str] = field(default_factory=dict)
    difficulty: str | None = None


@dataclass
class InputSummary:
    rows: int = 0
    documents_with_pairs: int = 0
    documents_without_tasks: int = 0
    planned_pairs: int = 0
    alias_resolutions: int = 0
    merged_duplicates: int = 0
    pairs_by_task: Counter = field(default_factory=Counter)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "documents_with_pairs": self.documents_with_pairs,
            "documents_without_tasks": self.documents_without_tasks,
            "planned_pairs": self.planned_pairs,
            "alias_resolutions": self.alias_resolutions,
            "merged_duplicate_assignments": self.merged_duplicates,
            "pairs_by_task": {task: self.pairs_by_task[task] for task in ACTIVE_TASKS if self.pairs_by_task[task]},
        }


def _read_text_reference(config: AssignedProjectConfig, reference: Any) -> str:
    root = config.input_contract.text_ref_root
    if root is None:
        source_path = config.source.params.get("path")
        root = Path(source_path).expanduser().parent if source_path else Path.cwd()
    path = Path(str(reference)).expanduser()
    if not path.is_absolute():
        path = resolve_path(root) / path
    return resolve_path(path).read_text(encoding="utf-8").strip()


def _row_variants(
    value: Any,
    tasks: list[ResolvedTask],
) -> dict[str, str]:
    if value in (None, _MISSING):
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("variants must be an object mapping task id to variant key")
    by_id = {source: item.task for item in tasks for source in (item.task, *item.source_ids)}
    variants: dict[str, str] = {}
    for task_id, key in value.items():
        task = by_id.get(str(task_id))
        if task is None:
            raise ValueError(f"variant given for unassigned task {task_id!r}")
        variant_params(task, str(key))
        variants[task] = str(key)
    return variants


def iter_assigned_rows(
    config: AssignedProjectConfig,
) -> Iterator[AssignedRow | InputIssue]:
    """Yield validated rows or the input issue found in each invalid row."""

    source = create("sources", config.source.plugin, config.source)
    iter_records = getattr(source, "iter_records", None)
    if iter_records is None:
        raise TypeError(
            f"source plugin {config.source.plugin!r} does not expose raw records (iter_records)"
        )
    contract = config.input_contract
    id_path = getattr(source, "field_map", {}).get("id", "id")
    allowed = list(contract.task_ids)
    seen_ids: set[str] = set()
    for index, record in enumerate(iter_records()):
        raw_id = get_nested(record, id_path, None)
        document_id = str(raw_id).strip() if raw_id is not None else ""
        if not document_id:
            yield InputIssue(index, None, "missing_document_id", f"field {id_path!r} is absent or empty")
            continue
        if document_id in seen_ids:
            yield InputIssue(index, document_id, "duplicate_document_id", "id already used by an earlier row")
            continue
        seen_ids.add(document_id)
        values = get_nested(record, contract.task_field, _MISSING)
        if values is _MISSING or values is None:
            yield InputIssue(
                index,
                document_id,
                "missing_task_list",
                f"field {contract.task_field!r} is absent or null",
            )
            continue
        if not isinstance(values, (list, tuple)) or not all(isinstance(item, str) for item in values):
            yield InputIssue(
                index,
                document_id,
                "invalid_task_list",
                f"field {contract.task_field!r} must be a list of task ids, got {type(values).__name__}",
            )
            continue
        try:
            tasks = resolve_assigned_tasks(list(values), allowed)
        except KeyError as exc:
            yield InputIssue(
                index,
                document_id,
                "unknown_task",
                f"{exc.args[0]!r} is not in the base contract {contract.taxonomy_version}",
            )
            continue
        try:
            variants = _row_variants(
                get_nested(record, contract.variant_field, _MISSING) if contract.variant_field else None,
                tasks,
            )
        except (ValueError, json.JSONDecodeError) as exc:
            yield InputIssue(index, document_id, "invalid_variant", str(exc))
            continue
        difficulty = None
        if contract.difficulty_field:
            raw_difficulty = get_nested(record, contract.difficulty_field, None)
            if raw_difficulty not in (None, ""):
                if raw_difficulty not in DIFFICULTIES:
                    yield InputIssue(
                        index,
                        document_id,
                        "invalid_difficulty",
                        f"{raw_difficulty!r} is not one of {sorted(DIFFICULTIES)}",
                    )
                    continue
                difficulty = str(raw_difficulty)
        document = source.normalize(record, index)
        if tasks and not document.text and contract.text_ref_field:
            reference = get_nested(record, contract.text_ref_field, None)
            if reference not in (None, ""):
                try:
                    text = _read_text_reference(config, reference)
                except OSError as exc:
                    yield InputIssue(index, document_id, "unreadable_text_ref", str(exc))
                    continue
                document = document.model_copy(update={"text": text})
        if tasks and not document.text.strip() and not document.sections:
            yield InputIssue(index, document_id, "missing_text", "document has assigned tasks but no text")
            continue
        yield AssignedRow(
            index=index,
            document=document,
            tasks=tasks,
            variants=variants,
            difficulty=difficulty,
        )


def check_assigned_input(
    config: AssignedProjectConfig,
    *,
    max_issues: int = 20,
) -> tuple[InputSummary, list[InputIssue], int]:
    """Validate the whole base without creating a run or calling any model."""

    summary = InputSummary()
    issues: list[InputIssue] = []
    total_issues = 0
    for item in iter_assigned_rows(config):
        summary.rows += 1
        if isinstance(item, InputIssue):
            total_issues += 1
            if len(issues) < max_issues:
                issues.append(item)
            continue
        _count_row(summary, item)
    return summary, issues, total_issues


def _count_row(summary: InputSummary, row: AssignedRow) -> None:
    if not row.tasks:
        summary.documents_without_tasks += 1
        return
    summary.documents_with_pairs += 1
    summary.planned_pairs += len(row.tasks)
    for item in row.tasks:
        summary.pairs_by_task[item.task] += 1
        summary.alias_resolutions += sum(1 for source in item.source_ids if source in TASK_ALIASES)
        summary.merged_duplicates += max(0, len(item.source_ids) - 1)


class _SnapshotWriter:
    def __init__(self, target_dir: Path, state: RunState, shard_size: int = 10_000) -> None:
        self.target_dir = target_dir
        self.state = state
        self.shard_size = shard_size
        self.directory = target_dir / "corpus-selected"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.handle: Any = None
        self.path: Path | None = None
        self.shard_index = 0
        self.shard_count = 0
        self.shard_bytes = 0
        self.ordinal = 0
        self.rows: list[dict[str, Any]] = []

    def _close_shard(self) -> None:
        if self.handle is not None and self.path is not None:
            self.handle.close()
            self.state.record_document_shard(
                str(self.path.relative_to(self.target_dir)), self.shard_count, self.shard_bytes
            )
            self.handle = None

    def write(self, document: Document) -> None:
        if self.handle is None or self.shard_count >= self.shard_size:
            self._close_shard()
            self.path = self.directory / f"documents-{self.shard_index:06d}.jsonl"
            self.handle = self.path.open("wb")
            self.shard_index += 1
            self.shard_count = 0
            self.shard_bytes = 0
        payload = (document.model_dump_json() + "\n").encode("utf-8")
        offset = self.handle.tell()
        self.handle.write(payload)
        assert self.path is not None
        self.rows.append(
            {
                "document_id": document.id,
                "source": document.source,
                "title": document.title,
                "estimated_tokens": max(1, math.ceil(len(document.text) / 4)),
                "stratum": [],
                "metadata": {},
                "role": "primary",
                "shard_path": str(self.path.relative_to(self.target_dir)),
                "byte_offset": offset,
                "byte_length": len(payload),
                "ordinal": self.ordinal,
            }
        )
        self.ordinal += 1
        self.shard_count += 1
        self.shard_bytes += len(payload)
        if len(self.rows) >= 1_000:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            self.state.record_documents(self.rows)
            self.rows = []

    def close(self) -> None:
        self.flush()
        self._close_shard()


def _run_id(name: str, config_hash: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_name = "".join(char.lower() if char.isalnum() else "-" for char in name).strip("-")
    return f"{timestamp}-{safe_name}-{config_hash[:8]}"


def run_manifest_contract(config: AssignedProjectConfig) -> dict[str, Any]:
    contract = config.input_contract
    return {
        "recipe": ASSIGNED_RECIPE,
        "catalog_version": CATALOG_VERSION,
        "review": "format",
        "input": {
            "task_field": contract.task_field,
            "taxonomy_version": contract.taxonomy_version,
            "task_ids": list(contract.task_ids),
            "variant_field": contract.variant_field,
            "difficulty_field": contract.difficulty_field,
            "text_ref_field": contract.text_ref_field,
        },
        "active_tasks": active_tasks_for_contract(contract.task_ids),
        "aliases": {
            alias: target for alias, target in TASK_ALIASES.items() if alias in contract.task_ids
        },
        "student": config.student.model_dump(mode="json"),
        "generator": {
            "plugin": config.generation.plugin,
            "model": config.generation.model,
            "model_revision": config.generation.model_revision,
        },
    }


def build_assigned_plan(
    config: AssignedProjectConfig,
    run_dir: str | Path | None = None,
    *,
    max_issues: int = 20,
) -> DatasetPlan:
    run_id = _run_id(config.name, config.config_hash)
    target_dir = Path(run_dir) if run_dir else resolve_path(config.runtime.run_root) / run_id
    target_dir.mkdir(parents=True, exist_ok=False)
    database_path = target_dir / "run.db"
    summary = InputSummary()
    issues: list[InputIssue] = []
    total_issues = 0
    scheduler = VariantScheduler(config.seed)
    ordinal = 0
    task_names: set[str] = set()
    try:
        with RunState(database_path) as state:
            writer = _SnapshotWriter(target_dir, state)
            slot_batch: list[PlannedSlot] = []
            try:
                for item in iter_assigned_rows(config):
                    summary.rows += 1
                    if isinstance(item, InputIssue):
                        total_issues += 1
                        if len(issues) < max_issues:
                            issues.append(item)
                        continue
                    _count_row(summary, item)
                    if total_issues or not item.tasks:
                        continue
                    writer.write(item.document)
                    for resolved in item.tasks:
                        variant, difficulty = scheduler.next(resolved.task)
                        ordinal += 1
                        task_names.add(resolved.task)
                        slot_batch.append(
                            PlannedSlot(
                                id=f"slot-{ordinal:08d}",
                                document_id=item.document.id,
                                task=resolved.task,
                                difficulty=item.difficulty or difficulty,
                                ordinal=ordinal,
                                chunk_id=None,
                                variant=item.variants.get(resolved.task, variant),
                                metadata={"source_task_ids": list(resolved.source_ids)},
                            )
                        )
                        if len(slot_batch) >= 10_000:
                            state.insert_slots(slot_batch)
                            slot_batch = []
            finally:
                writer.close()
            if total_issues:
                raise InputContractError(issues, total_issues)
            if slot_batch:
                state.insert_slots(slot_batch)
            if state.slot_count() != summary.planned_pairs:
                raise ValueError("assigned planner did not emit exactly one slot per received pair")
            planned_pairs = summary.planned_pairs
            max_requests = planned_pairs * config.target.max_attempts_per_slot
            contract = run_manifest_contract(config)
            state.set_metadata(
                "plan",
                {
                    "run_id": run_id,
                    "project_name": config.name,
                    "config_hash": config.config_hash,
                    "seed": config.seed,
                    "planning_mode": ASSIGNED_PAIRS,
                    "recipe": ASSIGNED_RECIPE,
                    "require_evidence": False,
                    "planned_pairs": planned_pairs,
                    "max_requests": max_requests,
                    "input": summary.as_dict(),
                },
            )
    except BaseException:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise
    ordered_tasks = [task for task in ACTIVE_TASKS if task in task_names]
    plan = DatasetPlan(
        version="4",
        planning_mode=ASSIGNED_PAIRS,
        require_evidence=False,
        recipe=ASSIGNED_RECIPE,
        project_name=config.name,
        run_id=run_id,
        config_hash=config.config_hash,
        seed=config.seed,
        corpus_snapshot=str((target_dir / "corpus-selected").resolve()),
        database_path=str(database_path.resolve()),
        task_names=ordered_tasks,
        planned_pairs=planned_pairs,
        initial_requests=planned_pairs,
        max_requests=max_requests,
        estimates={
            "planning_mode": ASSIGNED_PAIRS,
            "selected_documents": summary.documents_with_pairs,
            "primary_documents": summary.documents_with_pairs,
            "reserve_documents": 0,
            "planned_pairs": planned_pairs,
            "initial_requests": planned_pairs,
            "max_requests": max_requests,
            "input": summary.as_dict(),
        },
        contract=contract,
    )
    config_path = save_config(config, target_dir / "config.resolved.json")
    plan_path = target_dir / "plan.json"
    plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    manifest = RunManifest(
        run_id=run_id,
        project_name=config.name,
        status="planned",
        config_path=str(config_path.resolve()),
        plan_path=str(plan_path.resolve()),
        database_path=str(database_path.resolve()),
    )
    (target_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return plan
