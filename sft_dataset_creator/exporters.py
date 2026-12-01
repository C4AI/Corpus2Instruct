from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from sft_dataset_creator.config import AnyProjectConfig, OutputConfig, config_seed, load_config
from sft_dataset_creator.models import SFTCandidate
from sft_dataset_creator.quality import candidate_source_reference
from sft_dataset_creator.registry import create, register
from sft_dataset_creator.state import RunState
from sft_dataset_creator.task_contracts import candidate_contract_reference_values


class MessagesExporter:
    name = "messages"

    def render(self, candidate: SFTCandidate) -> dict[str, Any]:
        messages = [message.model_dump() for message in candidate.messages]
        return {
            "id": candidate.id,
            "messages": messages,
            **_metadata(candidate),
        }


class PromptCompletionExporter:
    name = "prompt_completion"

    def render(self, candidate: SFTCandidate) -> dict[str, Any]:
        prompt = candidate.instruction
        if candidate.input:
            prompt = f"{prompt}\n\nEntrada:\n{candidate.input}"
        return {"id": candidate.id, "prompt": prompt, "completion": candidate.output, **_metadata(candidate)}


class AlpacaExporter:
    name = "alpaca"

    def render(self, candidate: SFTCandidate) -> dict[str, Any]:
        return {
            "id": candidate.id,
            "instruction": candidate.instruction,
            "input": candidate.input,
            "output": candidate.output,
            **_metadata(candidate),
        }


def _metadata(candidate: SFTCandidate) -> dict[str, Any]:
    if candidate.recipe == "assigned-v1":
        # The assigned recipe has no evidence: the key is omitted, not emptied.
        return {
            "source": candidate.source,
            "document_id": candidate.document_id,
            "source_title": candidate.source_title,
            "task": candidate.task,
            "variant": candidate.metadata.get("variant"),
            "source_task_ids": candidate.metadata.get("source_task_ids"),
            "difficulty": candidate.difficulty,
            "recipe": candidate.recipe,
            "generator": candidate.generator,
            "model": candidate.model,
        }
    return {
        "source": candidate.source,
        "document_id": candidate.document_id,
        "source_title": candidate.source_title,
        "task": candidate.task,
        "difficulty": candidate.difficulty,
        "evidence": [item.model_dump() for item in candidate.evidence],
        "generator": candidate.generator,
        "model": candidate.model,
    }


_CHOICE_TASKS = {"multiple_choice_exact", "causal_multiple_choice", "brazilian_cultural_choice"}


def assigned_diagnostics(candidates: Iterable[SFTCandidate]) -> dict[str, Any]:
    """Distribution checks for accepted ``assigned-v1`` conversations.

    These are diagnostics, never per-item filters: class support per task,
    the correct letter per arity, how often the correct option is the longest
    one (compare with the Canarinho 2.0 internal check, 641 of 1,750), and how
    many similarity, entailment and verification pairs are identical.
    """

    classes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    variants: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    letters: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    longest = {"items": 0, "correct_is_longest": 0}
    identical: dict[str, int] = defaultdict(int)
    for candidate in candidates:
        if candidate.recipe != "assigned-v1":
            continue
        contract = candidate.metadata.get("task_contract") or {}
        variants[candidate.task][str(candidate.metadata.get("variant"))] += 1
        if contract.get("allowed_outputs") and candidate.task not in _CHOICE_TASKS:
            classes[candidate.task][candidate.output] += 1
        if candidate.task in _CHOICE_TASKS:
            letters[f"{candidate.task}:{contract.get('arity')}"][str(contract.get("correct_letter"))] += 1
            longest["items"] += 1
            longest["correct_is_longest"] += int(bool(contract.get("correct_is_longest")))
        if contract.get("identical_pair"):
            identical[candidate.task] += 1
    return {
        "classes_by_task": {task: dict(values) for task, values in sorted(classes.items())},
        "variants_by_task": {task: dict(values) for task, values in sorted(variants.items())},
        "correct_letter_by_task_arity": {key: dict(values) for key, values in sorted(letters.items())},
        "correct_option_is_longest": {
            **longest,
            "rate": round(longest["correct_is_longest"] / longest["items"], 6) if longest["items"] else 0.0,
        },
        "identical_pairs_by_task": dict(sorted(identical.items())),
    }


def _split_assignments(candidates: Iterable[SFTCandidate], output: OutputConfig, seed: int) -> dict[str, str]:
    enabled = [name for name in ("train", "validation", "test") if getattr(output.splits, name) > 0]
    if len(enabled) == 1:
        return {candidate.document_id: enabled[0] for candidate in candidates}
    # Retain only small counters per document, never the conversation text.
    by_document: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
    for candidate in candidates:
        task_counts, difficulty_counts = by_document.setdefault(
            candidate.document_id, (defaultdict(int), defaultdict(int))
        )
        task_counts[candidate.task] += 1
        difficulty_counts[candidate.difficulty] += 1
    strata: dict[tuple[tuple[str, ...], tuple[str, ...]], list[str]] = defaultdict(list)
    for document_id, (task_counts, difficulty_counts) in by_document.items():
        primary_task = min(task_counts, key=lambda item: (-task_counts[item], item))
        primary_difficulty = min(difficulty_counts, key=lambda item: (-difficulty_counts[item], item))
        key = ((primary_task,), (primary_difficulty,))
        strata[key].append(document_id)
    assignments: dict[str, str] = {}
    ratios = {"train": output.splits.train, "validation": output.splits.validation, "test": output.splits.test}
    for key, document_ids in sorted(strata.items()):
        document_ids.sort(key=lambda item: hashlib.sha256(f"{seed}:{item}".encode()).digest())
        raw = {name: len(document_ids) * ratio for name, ratio in ratios.items()}
        counts = {name: math.floor(value) for name, value in raw.items()}
        for name in sorted(raw, key=lambda item: (raw[item] - counts[item], item), reverse=True)[: len(document_ids) - sum(counts.values())]:
            counts[name] += 1
        position = 0
        for split in ("train", "validation", "test"):
            for document_id in document_ids[position : position + counts[split]]:
                assignments[document_id] = split
            position += counts[split]
    return assignments


EXPORT_BATCH_SIZE = 1_000


def _parquet_schema(row: dict[str, Any]) -> Any:
    import pyarrow as pa

    # Specify nullable and nested fields explicitly: the first batch may have
    # only null titles or empty evidence, followed by populated values.
    nested = {
        "messages": pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())])),
        "source_task_ids": pa.list_(pa.string()),
        "evidence": pa.list_(pa.struct([
            ("document_id", pa.string()),
            ("section_id", pa.string()),
            ("start", pa.int64()),
            ("end", pa.int64()),
            ("quote", pa.string()),
        ])),
    }
    return pa.schema([(name, nested.get(name, pa.string())) for name in row])


def _export_format(
    directory: Path,
    format_name: str,
    candidates: Iterable[SFTCandidate],
    assignments: dict[str, str],
    output: OutputConfig,
    enabled_splits: set[str],
) -> None:
    """Write each format in bounded batches, preserving accepted-slot order."""
    exporter = create("exporters", format_name, None)
    directory.mkdir(parents=True, exist_ok=True)
    parquet = "parquet" in output.containers
    if parquet:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError("Parquet exports require the 'hf' extra") from exc
    for split in ("train", "validation", "test"):
        if split not in enabled_splits:
            for container in output.containers:
                (directory / f"{split}.{container}").unlink(missing_ok=True)
    with ExitStack() as stack:
        handles = {
            split: stack.enter_context((directory / f"{split}.jsonl").open("w", encoding="utf-8"))
            for split in enabled_splits
            if "jsonl" in output.containers
        }
        buffers: dict[str, list[dict[str, Any]]] = {split: [] for split in enabled_splits}
        writers: dict[str, Any] = {}
        schemas: dict[str, Any] = {}

        def flush(split: str) -> None:
            rows = buffers[split]
            if not rows:
                return
            if split not in writers:
                schemas[split] = _parquet_schema(rows[0])
                writers[split] = pq.ParquetWriter(directory / f"{split}.parquet", schemas[split])
                stack.callback(writers[split].close)
            writers[split].write_table(pa.Table.from_pylist(rows, schema=schemas[split]))
            rows.clear()

        for candidate in candidates:
            split = assignments[candidate.document_id]
            row = exporter.render(candidate)
            if split in handles:
                handles[split].write(json.dumps(row, ensure_ascii=False) + "\n")
            if parquet:
                buffers[split].append(row)
                if len(buffers[split]) >= EXPORT_BATCH_SIZE:
                    flush(split)
        if parquet:
            for split in enabled_splits:
                flush(split)
                if split not in writers:
                    pq.write_table(pa.Table.from_pylist([]), directory / f"{split}.parquet")


def _dataset_card(config: AnyProjectConfig, examples: int, enabled_splits: set[str]) -> str:
    container = "parquet" if "parquet" in config.output.containers else "jsonl"
    lines = ["---", "configs:"]
    for format_name in config.output.formats:
        lines.append(f"- config_name: {format_name}")
        lines.append("  data_files:")
        for split in ("train", "validation", "test"):
            if split in enabled_splits:
                lines.extend(
                    [
                        f"  - split: {split}",
                        f"    path: {format_name}/{split}.{container}",
                    ]
                )
    lines.extend(
        [
            "---",
            "",
            f"# {config.name}",
            "",
            "Synthetic SFT dataset generated by `sft-dataset-creator`.",
            "",
            f"- Examples: {examples}",
            f"- Generator: `{config.generation.model}`",
            "- Evaluator: `deterministic only`",
            f"- Configuration hash: `{config.config_hash}`",
            "",
            "Review provenance, licenses, `report.json`, and the resolved configuration before public release.",
            "",
        ]
    )
    return "\n".join(lines)


def export_run(run_dir: str | Path, *, config: AnyProjectConfig | None = None) -> Path:
    root = Path(run_dir)
    if config is None:
        config = load_config(root / "config.resolved.json")
    with RunState(root / "run.db") as state:
        # All streaming passes must observe the same accepted conversations
        # and metrics while the generator can continue writing through WAL.
        with state.connection:
            state.connection.execute("BEGIN")
            return _export_run(root, config, state)


def _export_run(root: Path, config: AnyProjectConfig, state: RunState) -> Path:
    counts = state.counts()
    tokens = state.token_totals()
    costs = state.cost_totals()
    costs_by_task = state.costs_by_task()
    remote_batches = state.remote_batches()
    api_operations = state.api_operational_metrics()
    attempt_outcomes = state.attempt_outcomes()
    failure_codes = state.failure_codes()
    plan_payload: dict[str, Any] = {}
    plan_path = root / "plan.json"
    if plan_path.exists():
        plan_payload = json.loads(plan_path.read_text(encoding="utf-8"))
    source_dependent: list[str] = []
    source_dependent_count = 0
    task_names: set[str] = set()

    def checked_candidates() -> Iterable[SFTCandidate]:
        nonlocal source_dependent_count
        for candidate in state.accepted_candidates():
            task_names.add(candidate.task)
            if candidate_source_reference(*candidate_contract_reference_values(candidate)):
                source_dependent_count += 1
                if len(source_dependent) < 10:
                    source_dependent.append(candidate.id)
            yield candidate

    assignments = _split_assignments(checked_candidates(), config.output, config_seed(config))
    if source_dependent_count:
        preview = ", ".join(source_dependent[:10])
        remainder = source_dependent_count - len(source_dependent)
        suffix = f" and {remainder} more" if remainder else ""
        raise ValueError(
            "refusing to export source-dependent SFT content; "
            f"re-evaluate or regenerate candidates: {preview}{suffix}"
        )
    export_root = root / "exports"
    export_root.mkdir(parents=True, exist_ok=True)
    split_ratios = {
        "train": config.output.splits.train,
        "validation": config.output.splits.validation,
        "test": config.output.splits.test,
    }
    enabled_splits = {name for name, ratio in split_ratios.items() if ratio > 0.0}
    for format_name in config.output.formats:
        _export_format(
            export_root / format_name,
            format_name,
            state.accepted_candidates(),
            assignments,
            config.output,
            enabled_splits,
        )
    info = {
        "project": config.name,
        "planning_mode": plan_payload.get("planning_mode")
        or getattr(config, "planning_mode", None),
        "examples": counts["accepted"],
        "task_names": list(
            plan_payload.get("task_names")
            or getattr(config, "task_names", [])
            or sorted(task_names)
        ),
        "planned_pairs": counts["target"],
        "initial_requests": plan_payload.get("initial_requests"),
        "max_requests": plan_payload.get("max_requests"),
        "accepted_examples": counts["accepted"],
        "skipped_pairs": counts["skipped"],
        "formats": config.output.formats,
        "containers": config.output.containers,
        "generator": config.generation.model,
        "generator_backend": config.generation.plugin,
        "billing_mode": config.generation.params.get("api_mode"),
        "tokens": tokens,
        "cost": {**costs, "by_task": costs_by_task},
        "api_operations": api_operations,
        "remote_batches": remote_batches,
        "price_snapshot": config.generation.params.get("price_snapshot"),
        "evaluator": "deterministic only",
        "config_hash": config.config_hash,
    }
    if plan_payload.get("recipe") == "assigned-v1":
        info.update(
            {
                "recipe": "assigned-v1",
                "evaluator": "format review only (deterministic; no judge, no source lookup)",
                "contract": plan_payload.get("contract") or {},
                "input": (plan_payload.get("estimates") or {}).get("input"),
                # Sum of attempt_outcomes equals all attempts; duplicates are
                # counted apart from format rejections.
                "attempt_outcomes": attempt_outcomes,
                "failure_codes": failure_codes,
                "diagnostics": assigned_diagnostics(state.accepted_candidates()),
            }
        )
    (export_root / "dataset_info.json").unlink(missing_ok=True)
    (export_root / "generation_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (export_root / "README.md").write_text(
        _dataset_card(config, counts["accepted"], enabled_splits),
        encoding="utf-8",
    )
    return export_root


register("exporters", "messages", lambda _config: MessagesExporter())
register("exporters", "prompt_completion", lambda _config: PromptCompletionExporter())
register("exporters", "alpaca", lambda _config: AlpacaExporter())
