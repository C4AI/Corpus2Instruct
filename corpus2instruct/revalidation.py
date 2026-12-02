from __future__ import annotations

from pathlib import Path
from typing import Sequence

from corpus2instruct.config import load_config
from corpus2instruct.engine import LegacyDocumentStore, SQLiteDocumentStore, task_recipe
from corpus2instruct.models import BackendResponse, GenerationRequest
from corpus2instruct.paths import run_artifact
from corpus2instruct.planner import load_plan
from corpus2instruct.state import RunState, slot_from_row
from corpus2instruct.task_contracts import InapplicableTaskResult


def revalidate_stored_responses(
    run_dir: str | Path,
    *,
    tasks: Sequence[str] = (),
) -> int:
    """Reparse stored provider responses after an explicit validator upgrade."""

    root = Path(run_dir)
    config = load_config(root / "config.resolved.json")
    plan = load_plan(root / "plan.json")
    selected_tasks = set(tasks)
    converted = 0
    with RunState(root / "run.db") as state:
        if state.document_count():
            documents = SQLiteDocumentStore(
                root,
                state,
                cache_size=config.runtime.checkpoint.document_cache_size,
            )
        else:
            documents = LegacyDocumentStore(run_artifact(plan, plan.corpus_snapshot, root))
        rows = state.connection.execute(
            "SELECT a.*, s.task, s.difficulty, s.ordinal, s.chunk_id, s.variant, "
            "s.metadata_json, s.id AS slot_row_id FROM attempts a "
            "JOIN slots s ON s.id = a.slot_id "
            "WHERE s.status = 'pending' AND a.status IN ('error', 'reject') "
            "AND a.response_json IS NOT NULL ORDER BY s.ordinal, a.attempt_no"
        ).fetchall()
        for row in rows:
            task = str(row["task"])
            if selected_tasks and task not in selected_tasks:
                continue
            response = BackendResponse.model_validate_json(row["response_json"])
            document = documents.get(str(row["document_id"]))
            recipe = task_recipe(task, plan=plan, config=config)
            extra = {}
            if getattr(recipe, "accepts_slot", False):
                extra["slot"] = slot_from_row(
                    {
                        "id": row["slot_row_id"],
                        "document_id": row["document_id"],
                        "task": task,
                        "difficulty": row["difficulty"],
                        "ordinal": row["ordinal"],
                        "chunk_id": row["chunk_id"],
                        "variant": row["variant"],
                        "metadata_json": row["metadata_json"],
                    }
                )
            try:
                parsed = recipe.candidate_from_response(
                    response,
                    document=document,
                    slot_id=str(row["slot_id"]),
                    attempt=int(row["attempt_no"]),
                    generator=str(row["backend"] or config.generation.plugin),
                    model=str(row["model"] or config.generation.model),
                    **extra,
                )
            except Exception:
                continue
            state.event(
                "stored_response_revalidated",
                {
                    "request_id": row["request_id"],
                    "slot_id": row["slot_id"],
                    "attempt_no": row["attempt_no"],
                    "previous_status": row["status"],
                    "previous_error": row["error"],
                },
            )
            usage = {
                "input_tokens": row["input_tokens"],
                "cached_input_tokens": row["cached_input_tokens"],
                "cache_write_tokens": row["cache_write_tokens"],
                "output_tokens": row["output_tokens"],
                "reasoning_tokens": row["reasoning_tokens"],
                "estimated_cost_microusd": row["estimated_cost_microusd"],
                "actual_cost_microusd": row["actual_cost_microusd"],
                "provider_request_id": row["provider_request_id"],
                "billing_mode": row["billing_mode"],
                "remote_batch_id": row["remote_batch_id"],
            }
            if isinstance(parsed, InapplicableTaskResult):
                state.record_skip(
                    slot_id=str(row["slot_id"]),
                    attempt=int(row["attempt_no"]),
                    document_id=str(row["document_id"]),
                    reason=parsed.reason,
                    request_json=row["request_json"],
                    response_json=row["response_json"],
                    request_id=row["request_id"],
                    latency_seconds=row["latency_seconds"],
                    backend=response.backend,
                    model=response.model,
                    **usage,
                )
            else:
                request_metadata = {}
                if row["request_json"]:
                    request_metadata = GenerationRequest.model_validate_json(
                        row["request_json"]
                    ).metadata
                candidate = parsed.model_copy(
                    update={
                        "difficulty": str(row["difficulty"]),
                        "metadata": {**parsed.metadata, **request_metadata},
                    }
                )
                state.record_attempt(
                    candidate,
                    slot_id=str(row["slot_id"]),
                    attempt=int(row["attempt_no"]),
                    document_id=str(row["document_id"]),
                    request_json=row["request_json"],
                    response_json=row["response_json"],
                    request_id=row["request_id"],
                    latency_seconds=row["latency_seconds"],
                    backend=response.backend,
                    model=response.model,
                    dispatched=True,
                    backend_result_received=True,
                    **usage,
                )
            converted += 1
    return converted
