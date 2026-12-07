from __future__ import annotations

import hashlib
import math
import os
import platform
import signal
import sqlite3
import threading
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from corpus2instruct.assigned.catalog import ASSIGNED_PAIRS, ASSIGNED_RECIPE
from corpus2instruct.assigned.contracts import FormatError
from corpus2instruct.assigned.recipe import SlotRequest
from corpus2instruct.assigned.review import format_review
from corpus2instruct.backends import BackendProcess, create_token_counter
from corpus2instruct.checkpoints import CheckpointWriter
from corpus2instruct.chunking import select_chunk
from corpus2instruct.config import AnyProjectConfig, GenerationConfig
from corpus2instruct.document_store import DocumentStore, LegacyDocumentStore, SQLiteDocumentStore
from corpus2instruct.evaluators import deterministic_evaluation
from corpus2instruct.exporters import export_run
from corpus2instruct.runtime_engine import derive_runtime_generation
from corpus2instruct.locks import RunLock
from corpus2instruct.metrics import GPUMonitor, stage_metrics
from corpus2instruct.models import (
    BatchGenerationResult,
    DatasetPlan,
    GenerationRequest,
    PlannedSlot,
    RunManifest,
    RunReport,
    SFTCandidate,
    utc_now,
)
from corpus2instruct.paths import recorded_run_dir, run_artifact
from corpus2instruct.progress import ProgressReporter
from corpus2instruct.quality import candidate_fingerprint
from corpus2instruct.registry import create
from corpus2instruct.state import RunState
from corpus2instruct.task_contracts import InapplicableTaskResult


EventCallback = Callable[[str, dict], None]


@dataclass(frozen=True)
class Shard:
    """Which slice of the run's documents this worker owns.

    Defaults to the whole run. Under a Slurm array the environment already
    describes the split, so one command line works with and without a
    scheduler. Shards are cut on the document so a document's tasks stay
    together and keep sharing their prompt prefix in the engine cache.
    """

    index: int = 0
    count: int = 1

    def __post_init__(self) -> None:
        if self.count < 1 or not 0 <= self.index < self.count:
            raise ValueError(f"invalid shard {self.index}/{self.count}")

    @property
    def is_whole_run(self) -> bool:
        return self.count == 1

    @classmethod
    def from_environment(cls) -> "Shard":
        index = os.environ.get("SFT_SHARD_INDEX") or os.environ.get("SLURM_ARRAY_TASK_ID")
        count = os.environ.get("SFT_SHARD_COUNT") or os.environ.get("SLURM_ARRAY_TASK_COUNT")
        if index is None or count is None:
            return cls()
        try:
            return cls(index=int(index), count=int(count))
        except ValueError as exc:
            raise ValueError(f"invalid shard from environment: {index!r}/{count!r}") from exc


@dataclass(frozen=True)
class GenerationJob:
    slot: PlannedSlot
    attempt: int
    document_id: str
    # Short indication of the field that failed in this pair's previous attempt.
    retry_feedback: str | None = None

    @property
    def request_id(self) -> str:
        return f"{self.slot.id}-a{self.attempt}"


@dataclass(frozen=True)
class PreparationFailure:
    job: GenerationJob
    error: str


# A torn manifest read is a losing race with a sibling replica, not a fault.
_MANIFEST_READ_ATTEMPTS = 5
_MANIFEST_READ_BACKOFF = 0.05

# Simultaneous requests for an assigned-pairs run. Its documents carry a
# handful of tasks each, not the matrix's 25, so the task count cannot set the
# concurrency. 75 is the best value measured for the dense 31B on the DGX
# (validation, 29/11/2026: 1,134 accepted/GPU-h against 803 at 25); the MoE
# kept gaining up to 150. SFT_MAX_NUM_SEQS overrides it per run.
ASSIGNED_CONCURRENCY_TARGET = 75


def _runtime_scheduler_batch_size() -> int | None:
    """Round size for this host, from SFT_SCHEDULER_BATCH_SIZE, or None.

    Each round ends with a tail where the GPUs wait on the longest answers
    (p95 latency of 87 s with Qwen3-235B in the CutIA test), so larger rounds
    waste less of a long local run. The value lives in the config and enters
    the config hash, so a running plan cannot change it there; like the engine
    sizing, it is a host decision applied at run time and does not change
    which pairs are generated or how they are judged.
    """

    value = os.environ.get("SFT_SCHEDULER_BATCH_SIZE", "").strip()
    if not value:
        return None
    size = int(value)
    if size < 1:
        raise ValueError(f"SFT_SCHEDULER_BATCH_SIZE must be positive, got {value!r}")
    return size


def _concurrency_target(plan: DatasetPlan, config: AnyProjectConfig) -> int:
    """Requests the engine is sized to hold at once for this plan."""
    if _is_assigned_plan(plan):
        return ASSIGNED_CONCURRENCY_TARGET
    return len(getattr(config, "task_names", None) or [None])


def _is_matrix_plan(plan: DatasetPlan) -> bool:
    return plan.version in {"3", "4"} or plan.planning_mode in {
        "document_task_matrix",
        ASSIGNED_PAIRS,
    }


def _is_assigned_plan(plan: DatasetPlan) -> bool:
    return plan.recipe == ASSIGNED_RECIPE


def task_recipe(task: str, *, plan: DatasetPlan, config: AnyProjectConfig) -> Any:
    """Create the task recipe matching the plan's generation contract."""

    options: dict[str, Any] = {
        "name": task,
        "language": config.language,
        "require_evidence": plan.require_evidence,
    }
    if _is_assigned_plan(plan):
        student = getattr(config, "student", None)
        contract = getattr(config, "input_contract", None)
        options.update(
            {
                "recipe": ASSIGNED_RECIPE,
                "seed": plan.seed,
                "student_system_prompt": student.system_prompt if student is not None else None,
                "reasoning_style": student.reasoning_style if student is not None else "think",
                "metadata_fields": list(contract.generator_metadata_fields) if contract else [],
            }
        )
    return create("tasks", task, options)


def _max_attempts(config: AnyProjectConfig) -> int:
    return int(config.target.max_attempts_per_slot)


def _emit(callback: EventCallback | None, kind: str, payload: dict) -> None:
    if callback:
        callback(kind, payload)


def _update_manifest(run_dir: Path, status: str) -> None:
    """Rewrite the run manifest atomically.

    Replicas share the run directory, so a plain read-modify-write lets one
    worker read the file while another has it open and truncated. The rename is
    atomic, and a torn read is retried rather than raised: the manifest is a
    status marker, not a source of truth.
    """
    path = run_dir / "manifest.json"
    manifest = None
    for _attempt in range(_MANIFEST_READ_ATTEMPTS):
        try:
            manifest = RunManifest.model_validate_json(path.read_text(encoding="utf-8"))
            break
        except (OSError, ValidationError):
            time.sleep(_MANIFEST_READ_BACKOFF)
    if manifest is None:
        return
    manifest = manifest.model_copy(update={"status": status, "updated_at": utc_now()})
    tmp = path.with_suffix(f".json.{os.getpid()}.tmp")
    try:
        tmp.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        tmp.unlink(missing_ok=True)


def _request_seed(seed: int, request_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{request_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _document_for_attempt(
    plan: DatasetPlan,
    reserve_document_ids: Sequence[str],
    slot_id: str,
    original_id: str,
    attempt: int,
    same_attempts: int,
    document_loads: dict[str, int],
    maximum: int,
) -> str:
    if attempt <= same_attempts or not reserve_document_ids:
        return original_id
    digest = hashlib.sha256(f"{plan.seed}:{slot_id}:{attempt}".encode("utf-8")).digest()
    start = int.from_bytes(digest[:8], "big") % len(reserve_document_ids)
    for offset in range(len(reserve_document_ids)):
        candidate = reserve_document_ids[(start + offset) % len(reserve_document_ids)]
        if document_loads.get(candidate, 0) < maximum:
            return candidate
    return original_id


def _generation_jobs(
    state: RunState,
    plan: DatasetPlan,
    config: AnyProjectConfig,
    reserve_document_ids: Sequence[str],
    shard: "Shard" = None,  # type: ignore[assignment]
    *,
    counts: dict[str, int] | None = None,
) -> list[GenerationJob]:
    shard = shard or Shard()
    # Budget this worker against its own slots: a shared ceiling lets a busy
    # replica starve its siblings out of attempts they still need. Callers may
    # pass the slice's counts they already hold to skip a recount.
    counts = state.counts(shard.index, shard.count) if counts is None else counts
    if _is_matrix_plan(plan):
        maximum_attempts = counts["target"] * _max_attempts(config)
        used_attempts = counts["attempted_calls"]
    else:
        maximum_attempts = math.ceil(config.target.examples * config.target.max_total_attempt_multiplier)
        # A legacy target counts examples across the whole run, not per slice.
        used_attempts = (counts if shard.is_whole_run else state.counts())["attempted"]
    remaining = maximum_attempts - used_attempts
    if remaining <= 0:
        return []
    scheduler_limit = config.runtime.checkpoint.scheduler_batch_size
    if config.generation.plugin == "openai_api":
        from corpus2instruct.openai_api import openai_params

        api = openai_params(config.generation)
        if api.api_mode == "batch":
            scheduler_limit = min(
                scheduler_limit,
                api.batch_max_requests * api.max_active_batches,
            )
        else:
            scheduler_limit = min(
                scheduler_limit,
                config.generation.batching.max_inflight_requests,
            )
    document_loads = state.accepted_document_counts() if reserve_document_ids else {}
    jobs: list[GenerationJob] = []
    pending = state.pending_slots(
        _max_attempts(config),
        limit=min(scheduler_limit, remaining),
        shard_index=shard.index,
        shard_count=shard.count,
    )
    hints = (
        state.last_failure_hints({slot.id for slot, attempt in pending if attempt > 1})
        if _is_assigned_plan(plan)
        else {}
    )
    for slot, attempt in pending:
        if _is_matrix_plan(plan):
            document_id = slot.document_id
        else:
            document_id = _document_for_attempt(
                plan,
                reserve_document_ids,
                slot.id,
                slot.document_id,
                attempt,
                config.target.same_document_attempts,
                document_loads,
                config.target.per_document.maximum,
            )
        jobs.append(
            GenerationJob(
                slot=slot,
                attempt=attempt,
                document_id=document_id,
                retry_feedback=hints.get(slot.id),
            )
        )
        if not _is_matrix_plan(plan) and attempt > config.target.same_document_attempts:
            document_loads[document_id] = document_loads.get(document_id, 0) + 1
        if len(jobs) >= remaining:
            break
    return jobs


def _prepare_request_chunk(
    jobs: Sequence[GenerationJob],
    documents: DocumentStore,
    config: GenerationConfig,
    language: str,
    plan_seed: int,
    counter: Any,
    matrix: bool = False,
) -> list[GenerationRequest]:
    prepared: list[GenerationRequest | None] = [None] * len(jobs)
    groups: dict[str, list[tuple[int, GenerationJob]]] = defaultdict(list)
    for index, job in enumerate(jobs):
        groups[job.slot.task].append((index, job))
    for task_name, entries in groups.items():
        recipe = create(
            "tasks", task_name, {"name": task_name, "language": language, "require_evidence": True}
        )
        generation_entries = [
            (
                index,
                job,
                (
                    documents.get(job.document_id)
                    if matrix
                    else select_chunk(
                        documents.get(job.document_id),
                        job.slot.chunk_id,
                        fallback_index=job.slot.ordinal + job.attempt - 2,
                    )
                ),
            )
            for index, job in entries
        ]
        batch_builder = getattr(recipe, "build_requests", None)
        if batch_builder is not None:
            requests = batch_builder(
                [
                    (document, job.slot.id, job.slot.difficulty)
                    for _index, job, document in generation_entries
                ],
                max_input_tokens=config.max_input_tokens,
                token_counter_many=counter.count_tokens_many,
            )
        else:
            requests = [
                recipe.build_request(
                    document,
                    slot_id=job.slot.id,
                    difficulty=job.slot.difficulty,
                    max_input_tokens=config.max_input_tokens,
                    token_counter=counter.count_tokens,
                )
                for _index, job, document in generation_entries
            ]
        for (index, job, document), request in zip(generation_entries, requests, strict=True):
            selected_chunk_id = document.metadata.get("selected_chunk_id")
            prepared[index] = request.model_copy(
                update={
                    "request_id": job.request_id,
                    "seed": _request_seed(plan_seed, job.request_id),
                    "max_output_tokens": config.max_output_tokens,
                    "metadata": {
                        **request.metadata,
                        "chunk_id": selected_chunk_id,
                        "document_title": document.title,
                    },
                }
            )
    return [request for request in prepared if request is not None]


def _preparation_error(exc: BaseException) -> str:
    return f"request preparation failed: {type(exc).__name__}: {exc}"


def _prepare_matrix_request_chunk(
    jobs: Sequence[GenerationJob],
    documents: DocumentStore,
    config: GenerationConfig,
    plan_seed: int,
    counter: Any,
    *,
    make_recipe: Callable[[str], Any],
) -> tuple[list[GenerationRequest], list[PreparationFailure]]:
    """Prepare matrix cells independently while retaining batched tokenization."""

    prepared: list[GenerationRequest | None] = [None] * len(jobs)
    failures: list[PreparationFailure] = []
    groups: dict[str, list[tuple[int, GenerationJob]]] = defaultdict(list)
    for index, job in enumerate(jobs):
        groups[job.slot.task].append((index, job))

    for task_name, entries in groups.items():
        try:
            recipe = make_recipe(task_name)
        except Exception as exc:
            failures.extend(
                PreparationFailure(job=job, error=_preparation_error(exc))
                for _index, job in entries
            )
            continue

        generation_entries: list[tuple[int, GenerationJob, Any]] = []
        for index, job in entries:
            try:
                document = documents.get(job.document_id)
            except Exception as exc:
                failures.append(PreparationFailure(job=job, error=_preparation_error(exc)))
                continue
            generation_entries.append((index, job, document))
        if not generation_entries:
            continue

        requests: list[GenerationRequest] | None = None
        batch_error: Exception | None = None
        if getattr(recipe, "accepts_slot", False):
            requests = []
            successful: list[tuple[int, GenerationJob, Any]] = []
            items = [
                SlotRequest(document=document, slot=job.slot, retry_feedback=job.retry_feedback)
                for _index, job, document in generation_entries
            ]
            try:
                built = recipe.build_slot_requests(
                    items,
                    max_input_tokens=config.max_input_tokens,
                    token_counter_many=counter.count_tokens_many,
                )
                if len(built) != len(items):
                    raise ValueError("slot request builder returned a different number of requests")
                requests = list(built)
                successful = list(generation_entries)
            except Exception:
                # Isolate the failing cell; the others in the chunk still run.
                for entry, item in zip(generation_entries, items, strict=True):
                    try:
                        requests.extend(
                            recipe.build_slot_requests(
                                [item],
                                max_input_tokens=config.max_input_tokens,
                                token_counter_many=counter.count_tokens_many,
                            )
                        )
                    except Exception as exc:
                        failures.append(PreparationFailure(job=entry[1], error=_preparation_error(exc)))
                        continue
                    successful.append(entry)
            generation_entries = successful
        batch_builder = getattr(recipe, "build_requests", None)
        if requests is None and batch_builder is not None:
            try:
                requests = batch_builder(
                    [
                        (document, job.slot.id, job.slot.difficulty)
                        for _index, job, document in generation_entries
                    ],
                    max_input_tokens=config.max_input_tokens,
                    token_counter_many=counter.count_tokens_many,
                )
                if len(requests) != len(generation_entries):
                    raise ValueError(
                        "batch request builder returned "
                        f"{len(requests)} requests for {len(generation_entries)} slots"
                    )
            except Exception as exc:
                batch_error = exc
                requests = None

        if requests is None:
            single_builder = getattr(recipe, "build_request", None)
            if single_builder is None:
                error = _preparation_error(
                    batch_error or RuntimeError("task recipe has no request builder")
                )
                failures.extend(
                    PreparationFailure(job=job, error=error)
                    for _index, job, _document in generation_entries
                )
                continue
            requests = []
            successful_entries: list[tuple[int, GenerationJob, Any]] = []
            for index, job, document in generation_entries:
                try:
                    request = single_builder(
                        document,
                        slot_id=job.slot.id,
                        difficulty=job.slot.difficulty,
                        max_input_tokens=config.max_input_tokens,
                        token_counter=counter.count_tokens,
                    )
                except Exception as exc:
                    failures.append(PreparationFailure(job=job, error=_preparation_error(exc)))
                    continue
                requests.append(request)
                successful_entries.append((index, job, document))
            generation_entries = successful_entries

        for (index, job, document), request in zip(generation_entries, requests, strict=True):
            try:
                selected_chunk_id = document.metadata.get("selected_chunk_id")
                prepared[index] = request.model_copy(
                    update={
                        "request_id": job.request_id,
                        "seed": _request_seed(plan_seed, job.request_id),
                        "max_output_tokens": config.max_output_tokens,
                        "metadata": {
                            **request.metadata,
                            "chunk_id": selected_chunk_id,
                            "document_title": document.title,
                        },
                    }
                )
            except Exception as exc:
                failures.append(PreparationFailure(job=job, error=_preparation_error(exc)))

    return [request for request in prepared if request is not None], failures


def _request_stream(
    state: RunState,
    jobs: Sequence[GenerationJob],
    documents: DocumentStore,
    config: GenerationConfig,
    language: str,
    plan_seed: int,
    counter: Any,
    prepared: dict[str, GenerationRequest],
    prepared_lock: threading.Lock,
    progress: ProgressReporter | None,
    stop_requested: threading.Event,
    store_model_io: bool,
    matrix: bool = False,
    *,
    make_recipe: Callable[[str], Any] | None = None,
) -> Iterator[GenerationRequest]:
    size = config.batching.preparation_batch_size
    for start in range(0, len(jobs), size):
        if stop_requested.is_set():
            break
        chunk_jobs = list(jobs[start : start + size])
        if matrix:
            reserved_jobs = [
                job
                for job in chunk_jobs
                if state.reserve_attempt(
                    slot_id=job.slot.id,
                    attempt=job.attempt,
                    document_id=job.document_id,
                    request_id=job.request_id,
                    backend=config.plugin,
                    model=config.model,
                )
            ]
            requests, failures = _prepare_matrix_request_chunk(
                reserved_jobs,
                documents,
                config,
                plan_seed,
                counter,
                make_recipe=make_recipe or (lambda task: create("tasks", task, {"name": task, "language": language})),
            )
            for failure in failures:
                state.record_attempt(
                    None,
                    slot_id=failure.job.slot.id,
                    attempt=failure.job.attempt,
                    document_id=failure.job.document_id,
                    error=failure.error,
                    request_id=failure.job.request_id,
                    backend=config.plugin,
                    model=config.model,
                    failure_kind="preparation",
                )
                if progress is not None:
                    progress.write()
        else:
            requests = _prepare_request_chunk(
                chunk_jobs,
                documents,
                config,
                language,
                plan_seed,
                counter,
                matrix=False,
            )
        for request_index, request in enumerate(requests):
            if stop_requested.is_set():
                if matrix:
                    for remaining_request in requests[request_index:]:
                        state.release_prepared_attempt(str(remaining_request.request_id))
                return
            if matrix and not state.mark_attempt_prepared(
                str(request.request_id),
                request_json=request.model_dump_json() if store_model_io else None,
            ):
                continue
            if config.plugin == "openai_api":
                from corpus2instruct.openai_api import (
                    estimate_request_cost_microusd,
                    openai_params,
                )

                api = openai_params(config)
                prompt_text = "\n".join(message.content for message in request.messages)
                estimated_cost = estimate_request_cost_microusd(
                    config=config,
                    input_tokens=counter.count_tokens(prompt_text),
                    billing_mode=api.api_mode,
                )
                if not state.reserve_attempt_cost(
                    str(request.request_id),
                    estimated_cost_microusd=estimated_cost,
                    stop_microusd=int(round(api.budget_stop_usd * 1_000_000)),
                ):
                    state.release_prepared_attempt(str(request.request_id))
                    state.event(
                        "budget_stop_reached",
                        {
                            "budget_stop_usd": api.budget_stop_usd,
                            "next_estimated_cost_microusd": estimated_cost,
                        },
                    )
                    for remaining_request in requests[request_index + 1 :]:
                        state.release_prepared_attempt(str(remaining_request.request_id))
                    return
            with prepared_lock:
                prepared[str(request.request_id)] = request
            if progress is not None:
                progress.set_current_request(request)
            yield request


def _empty_stage_metrics() -> dict[str, Any]:
    return stage_metrics(
        requests=0,
        duration_seconds=0.0,
        startup_seconds=0.0,
        input_tokens=0,
        output_tokens=0,
        latencies=[],
        max_queue_depth=0,
        gpu={"sample_count": 0, "gpu_count": 0, "average_utilization_percent": None, "peak_memory_used_mb": None},
    )


def _aggregate_stage_metrics(rounds: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rounds:
        return {**_empty_stage_metrics(), "rounds": []}
    requests = sum(int(item["requests"]) for item in rounds)
    duration = sum(float(item["duration_seconds"]) for item in rounds)
    startup = sum(float(item["model_startup_seconds"]) for item in rounds)
    input_tokens = sum(int(item["input_tokens"]) for item in rounds)
    output_tokens = sum(int(item["output_tokens"]) for item in rounds)
    weighted_p50 = (
        sum(float(item["latency_p50_seconds"]) * int(item["requests"]) for item in rounds) / requests
        if requests
        else 0.0
    )
    gpu_samples = sum(int(item["gpu"].get("sample_count") or 0) for item in rounds)
    utilization_weight = sum(
        float(item["gpu"].get("average_utilization_percent") or 0.0)
        * int(item["gpu"].get("sample_count") or 0)
        for item in rounds
    )
    peak_values = [
        float(item["gpu"]["peak_memory_used_mb"])
        for item in rounds
        if item["gpu"].get("peak_memory_used_mb") is not None
    ]
    return {
        "requests": requests,
        "duration_seconds": round(duration, 3),
        "model_startup_seconds": round(startup, 3),
        "requests_per_minute": round(requests * 60 / duration, 3) if duration else 0.0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "tokens_per_second": round((input_tokens + output_tokens) / duration, 3) if duration else 0.0,
        "latency_p50_seconds": round(weighted_p50, 3),
        "latency_p95_seconds": max(float(item["latency_p95_seconds"]) for item in rounds),
        "max_worker_queue_depth": max(int(item["max_worker_queue_depth"]) for item in rounds),
        "gpu": {
            "sample_count": gpu_samples,
            "gpu_count": max(int(item["gpu"].get("gpu_count") or 0) for item in rounds),
            "average_utilization_percent": (
                round(utilization_weight / gpu_samples, 2) if gpu_samples else None
            ),
            "peak_memory_used_mb": max(peak_values) if peak_values else None,
        },
        "rounds": list(rounds),
    }


def _record_backend_result(
    *,
    state: RunState,
    result: BatchGenerationResult,
    job: GenerationJob,
    request: GenerationRequest | None,
    documents: DocumentStore,
    config: AnyProjectConfig,
    store_model_io: bool,
    matrix: bool,
    make_recipe: Callable[[str], Any],
    progress: ProgressReporter | None,
) -> tuple[int, int, int, int]:
    """Persist one physical result and return generated, skipped, input, output."""

    if result.error is not None or result.response is None:
        state.record_attempt(
            None,
            slot_id=job.slot.id,
            attempt=job.attempt,
            document_id=job.document_id,
            request_json=request.model_dump_json() if request and store_model_io else None,
            error=result.error or "backend returned no response",
            request_id=result.request_id,
            latency_seconds=result.latency_seconds,
            backend=config.generation.plugin,
            model=config.generation.model,
            dispatched=matrix,
            backend_result_received=True,
            failure_kind="transport",
            **result.usage,
        )
        if progress is not None:
            progress.write()
        return 0, 0, 0, 0
    response = result.response
    usage = {
        "input_tokens": response.input_tokens,
        "cached_input_tokens": response.cached_input_tokens,
        "cache_write_tokens": response.cache_write_tokens,
        "output_tokens": response.output_tokens,
        "reasoning_tokens": response.reasoning_tokens,
        "estimated_cost_microusd": response.estimated_cost_microusd,
        "actual_cost_microusd": response.actual_cost_microusd,
        "provider_request_id": response.provider_request_id,
        "billing_mode": response.billing_mode,
        "remote_batch_id": response.remote_batch_id,
    }
    try:
        document = documents.get(job.document_id)
        recipe = make_recipe(job.slot.task)
        extra = {"slot": job.slot} if getattr(recipe, "accepts_slot", False) else {}
        parsed = recipe.candidate_from_response(
            response,
            document=document,
            slot_id=job.slot.id,
            attempt=job.attempt,
            generator=config.generation.plugin,
            model=config.generation.model,
            **extra,
        )
        if isinstance(parsed, InapplicableTaskResult):
            state.record_skip(
                slot_id=job.slot.id,
                attempt=job.attempt,
                document_id=job.document_id,
                reason=parsed.reason,
                request_json=request.model_dump_json() if request and store_model_io else None,
                response_json=response.model_dump_json() if store_model_io else None,
                request_id=result.request_id,
                latency_seconds=result.latency_seconds,
                backend=response.backend,
                model=response.model,
                **usage,
            )
            if progress is not None:
                progress.write()
            return 0, 1, response.input_tokens or 0, response.output_tokens or 0
        candidate = parsed.model_copy(
            update={
                "difficulty": job.slot.difficulty,
                "metadata": {**parsed.metadata, **(request.metadata if request else {})},
            }
        )
        state.record_attempt(
            candidate,
            slot_id=job.slot.id,
            attempt=job.attempt,
            document_id=job.document_id,
            request_json=request.model_dump_json() if request and store_model_io else None,
            response_json=response.model_dump_json() if store_model_io else None,
            request_id=result.request_id,
            latency_seconds=result.latency_seconds,
            backend=response.backend,
            model=response.model,
            dispatched=matrix,
            backend_result_received=True,
            **usage,
        )
        generated = 1
    except Exception as exc:
        # The response arrived: a failure here is a format or contract problem,
        # kept apart from transport errors. It consumes one attempt of the
        # same pair and the next attempt carries the short field hint.
        format_error = exc if isinstance(exc, FormatError) else None
        state.record_attempt(
            None,
            slot_id=job.slot.id,
            attempt=job.attempt,
            document_id=job.document_id,
            request_json=request.model_dump_json() if request and store_model_io else None,
            response_json=response.model_dump_json() if store_model_io else None,
            error=str(exc),
            request_id=result.request_id,
            latency_seconds=result.latency_seconds,
            backend=response.backend,
            model=response.model,
            dispatched=matrix,
            backend_result_received=True,
            failure_kind="format" if format_error is not None else "contract",
            failure_code=format_error.code if format_error is not None else type(exc).__name__,
            failure_field=format_error.field if format_error is not None else None,
            **usage,
        )
        generated = 0
    if progress is not None:
        progress.write()
    return generated, 0, response.input_tokens or 0, response.output_tokens or 0


def _lazy_preparation_enabled() -> bool:
    """Requests are prepared as the engine takes them unless SFT_LAZY_PREPARATION=0."""
    return os.environ.get("SFT_LAZY_PREPARATION", "1").strip().lower() not in {"0", "false", "no"}


# Results consumed between two inline evaluations. Each evaluation is one short
# transaction over the candidates generated since the last one.
INLINE_EVALUATION_BATCH = 512


def _generate(
    state: RunState,
    jobs: Sequence[GenerationJob],
    documents: DocumentStore,
    plan: DatasetPlan,
    config: AnyProjectConfig,
    callback: EventCallback | None,
    round_number: int,
    counter: Any,
    generator_process: BackendProcess | None = None,
    record_startup: bool = True,
    progress: ProgressReporter | None = None,
    stop_requested: threading.Event | None = None,
    run_dir: Path | None = None,
    evaluate_inline: Callable[[], None] | None = None,
) -> dict[str, Any]:
    if not jobs:
        return _empty_stage_metrics()
    stop_requested = stop_requested or threading.Event()
    since_evaluation = 0
    _emit(callback, "generation_started", {"round": round_number, "slots": len(jobs)})
    if progress is not None:
        progress.set_phase("generating", current={"round": round_number, "batch_slots": len(jobs)})
    job_by_id = {job.request_id: job for job in jobs}
    prepared: dict[str, GenerationRequest] = {}
    prepared_lock = threading.Lock()
    latencies: list[float] = []
    input_tokens = 0
    output_tokens = 0
    max_queue_depth = 0
    generated = 0
    skipped = 0
    monitor = GPUMonitor()
    started = 0.0
    startup_seconds = 0.0
    duration = 0.0
    gpu: dict[str, Any] = {}
    api_batch = (
        config.generation.plugin == "openai_api"
        and config.generation.params.get("api_mode") == "batch"
    )
    remote_batch_ids: list[str] = []
    if api_batch:
        from corpus2instruct.openai_api import OpenAIBatchCoordinator

        backend_context = nullcontext(
            OpenAIBatchCoordinator(
                config.generation,
                run_dir if run_dir is not None else recorded_run_dir(plan),
                state,
                plan.run_id,
            )
        )
    else:
        backend_context = (
            nullcontext(generator_process)
            if generator_process is not None
            else BackendProcess(config.generation)
        )
    matrix = _is_matrix_plan(plan)

    def make_recipe(task: str) -> Any:
        return task_recipe(task, plan=plan, config=config)

    store_model_io = (
        api_batch
        or config.runtime.checkpoint.attempt_storage == "full"
        or config.runtime.store_model_io is True
    )
    requests: list[GenerationRequest] = []
    with backend_context as generator:
        startup_seconds = (
            float(getattr(generator, "startup_seconds", 0.0))
            if record_startup
            else 0.0
        )
        monitor.start()
        started = time.perf_counter()
        lazy = matrix and not api_batch and _lazy_preparation_enabled()
        dispatched_lazily = 0

        def lazy_requests() -> Iterator[GenerationRequest]:
            """Prepare and dispatch one request at a time, as the engine takes them.

            Runs in the backend feeder thread. Prepared up front, a round left
            the GPUs idle while the main thread built every request (about a
            minute per 16,384 requests in the CutIA run). sqlite3 connections
            belong to the thread that opened them, so this one opens its own
            state and document store; SQLite serialises its writes with the
            main thread's as it does between replicas.
            """
            nonlocal dispatched_lazily
            feeder_state = RunState(state.path)
            try:
                feeder_documents: DocumentStore = (
                    SQLiteDocumentStore(documents.run_dir, feeder_state, cache_size=documents.cache_size)
                    if isinstance(documents, SQLiteDocumentStore)
                    else documents
                )
                for request in _request_stream(
                    feeder_state,
                    jobs,
                    feeder_documents,
                    config.generation,
                    config.language,
                    plan.seed,
                    counter,
                    prepared,
                    prepared_lock,
                    None,
                    stop_requested,
                    store_model_io,
                    matrix=True,
                    make_recipe=make_recipe,
                ):
                    request_id = str(request.request_id)
                    if request_id not in feeder_state.mark_attempts_dispatched([request_id]):
                        with prepared_lock:
                            prepared.pop(request_id, None)
                        continue
                    dispatched_lazily += 1
                    yield request
            finally:
                # An interrupted stream is closed by whichever thread drops it
                # last, and sqlite3 refuses to close a connection from another
                # thread; the process reclaims it then.
                try:
                    feeder_state.close()
                except sqlite3.ProgrammingError:
                    pass

        try:
            if lazy:
                result_stream = generator.generate_many(lazy_requests()) if jobs else ()
            else:
                requests = list(
                    _request_stream(
                        state,
                        jobs,
                        documents,
                        config.generation,
                        config.language,
                        plan.seed,
                        counter,
                        prepared,
                        prepared_lock,
                        progress,
                        stop_requested,
                        store_model_io,
                        matrix=matrix,
                        make_recipe=make_recipe,
                    )
                )
                result_stream = None
            if not lazy and (
                config.generation.plugin == "openai_api"
                and jobs
                and not requests
            ):
                stop_requested.set()
            if matrix and not lazy:
                dispatched = state.mark_attempts_dispatched(
                    [str(request.request_id) for request in requests]
                )
                requests = [
                    request
                    for request in requests
                    if str(request.request_id) in dispatched
                ]
            if lazy:
                pass
            elif api_batch and requests:
                remote_batch_ids, batch_results = generator.submit_and_wait(
                    requests,
                    stop_requested,
                    progress_callback=(
                        (lambda: progress.write(force=True))
                        if progress is not None
                        else None
                    ),
                )
                result_stream = batch_results
            else:
                result_stream = generator.generate_many(requests) if requests else ()
            for result in result_stream:
                latencies.append(result.latency_seconds)
                max_queue_depth = max(max_queue_depth, result.queue_depth)
                job = job_by_id[result.request_id]
                with prepared_lock:
                    request = prepared.pop(result.request_id, None)
                delta = _record_backend_result(
                    state=state,
                    result=result,
                    job=job,
                    request=request,
                    documents=documents,
                    config=config,
                    store_model_io=store_model_io,
                    matrix=matrix,
                    make_recipe=make_recipe,
                    progress=progress,
                )
                generated += delta[0]
                skipped += delta[1]
                input_tokens += delta[2]
                output_tokens += delta[3]
                if evaluate_inline is not None:
                    since_evaluation += 1
                    if since_evaluation >= INLINE_EVALUATION_BATCH:
                        since_evaluation = 0
                        evaluate_inline()
            if api_batch and remote_batch_ids and not prepared:
                for remote_batch_id in remote_batch_ids:
                    generator.mark_processed(remote_batch_id)
        except Exception as exc:
            if not matrix:
                raise
            if api_batch:
                state.event(
                    "api_batch_interrupted",
                    {"error": f"{type(exc).__name__}: {exc}"},
                )
                stop_requested.set()
            else:
                state.recover_inflight_attempts(
                    error=f"backend batch failed: {type(exc).__name__}: {exc}",
                    request_ids=set(prepared),
                    failure_kind="transport",
                )
                prepared.clear()
        finally:
            if matrix and prepared and not api_batch:
                state.recover_inflight_attempts(
                    error="backend returned no result; request was not replayed",
                    request_ids=set(prepared),
                    failure_kind="transport",
                )
                prepared.clear()
            close = getattr(generator, "close", None)
            if api_batch and close is not None:
                close()
            duration = time.perf_counter() - started
            gpu = monitor.stop()
            if progress is not None:
                progress.set_gpu_stats(gpu)
    _emit(
        callback,
        "generation_finished",
        {"round": round_number, "generated": generated, "skipped": skipped},
    )
    return {
        **stage_metrics(
            requests=dispatched_lazily if lazy else len(requests),
            duration_seconds=duration,
            startup_seconds=startup_seconds,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latencies=latencies,
            max_queue_depth=max_queue_depth,
            gpu=gpu,
        ),
        "round": round_number,
    }


def _evaluate_generated(
    state: RunState,
    documents: DocumentStore,
    plan: DatasetPlan,
    config: AnyProjectConfig,
    callback: EventCallback | None,
    round_number: int,
    checkpoint_writer: CheckpointWriter | None = None,
    progress: ProgressReporter | None = None,
    shard: "Shard | None" = None,
    inline: bool = False,
) -> dict[str, Any]:
    shard = shard or Shard()
    candidates = list(
        state.generated_candidates_batch(
            config.runtime.checkpoint.scheduler_batch_size, shard.index, shard.count
        )
    )
    if not candidates:
        return _empty_stage_metrics()
    if not inline:
        _emit(callback, "evaluation_started", {"round": round_number, "candidates": len(candidates)})
        if progress is not None:
            progress.set_phase("evaluating", current={"round": round_number, "candidates": len(candidates)})
    terminal_slots = state.terminal_slot_ids_for({candidate.slot_id for candidate in candidates})
    accepted_this_batch: set[str] = set()
    fingerprints_this_batch: set[str] = set()
    with state.transaction():
        for candidate in candidates:
            if candidate.slot_id in terminal_slots or candidate.slot_id in accepted_this_batch:
                state.mark_superseded(candidate)
                continue
            fingerprint = candidate_fingerprint(candidate.instruction, candidate.input, candidate.output)
            duplicate = fingerprint in fingerprints_this_batch or state.accepted_fingerprint_exists(fingerprint)
            if candidate.recipe == ASSIGNED_RECIPE:
                # Format review needs only the payload and its contract.
                evaluation = format_review(candidate, duplicate=duplicate)
            else:
                document = documents.get(candidate.document_id)
                evaluation = deterministic_evaluation(
                    candidate,
                    document,
                    [],
                    config.evaluation,
                    accepted_fingerprints={fingerprint} if duplicate else set(),
                    require_evidence=plan.require_evidence,
                )
            state.record_evaluation(candidate, evaluation)
            if evaluation.verdict == "accept":
                fingerprints_this_batch.add(fingerprint)
                accepted_this_batch.add(candidate.slot_id)
                if checkpoint_writer is not None:
                    checkpoint_writer.write(candidate)
            if progress is not None:
                progress.write()
    return {**_empty_stage_metrics(), "round": round_number, "candidates": len(candidates)}


def execute_plan(
    plan: DatasetPlan,
    config: AnyProjectConfig,
    *,
    run_dir: str | Path | None = None,
    callback: EventCallback | None = None,
    auto_export: bool = True,
    shard: Shard | None = None,
) -> RunReport:
    config.generation.require_ready()
    if plan.config_hash != config.config_hash:
        raise ValueError("plan and resolved configuration hashes do not match")
    target_dir = Path(run_dir) if run_dir else recorded_run_dir(plan)
    database = target_dir / "run.db"
    stop_requested = threading.Event()
    old_handlers: dict[int, Any] = {}

    def request_stop(signum: int, _frame: Any) -> None:
        stop_requested.set()
        _emit(callback, "stop_requested", {"signal": signum})

    for signum in (signal.SIGINT, signal.SIGTERM):
        old_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, request_stop)

    shard = shard or Shard.from_environment()
    try:
        with RunLock(target_dir, shard_index=shard.index, shard_count=shard.count):
            if shard.is_whole_run or shard.index == 0:
                _update_manifest(target_dir, "running")
            return _execute_locked(
                plan,
                config,
                target_dir=target_dir,
                database=database,
                callback=callback,
                auto_export=auto_export,
                stop_requested=stop_requested,
                shard=shard,
            )
    finally:
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


def _execute_locked(
    plan: DatasetPlan,
    config: AnyProjectConfig,
    *,
    target_dir: Path,
    database: Path,
    callback: EventCallback | None,
    auto_export: bool,
    stop_requested: threading.Event,
    shard: Shard | None = None,
) -> RunReport:
    shard = shard or Shard()
    with RunState(database) as state:
        state.initialize(plan)
        matrix = _is_matrix_plan(plan)
        api_batch = (
            config.generation.plugin == "openai_api"
            and config.generation.params.get("api_mode") == "batch"
        )
        if matrix and not api_batch:
            recovered_inflight = state.recover_inflight_attempts()
            if recovered_inflight:
                payload = {"attempts": recovered_inflight}
                state.event("inflight_recovered", payload)
                _emit(callback, "inflight_recovered", payload)
        if state.document_count():
            documents: DocumentStore = SQLiteDocumentStore(
                target_dir,
                state,
                cache_size=config.runtime.checkpoint.document_cache_size,
            )
            reserve_document_ids = [] if matrix else state.reserve_document_ids()
        else:
            documents = LegacyDocumentStore(run_artifact(plan, plan.corpus_snapshot, target_dir))
            reserve_document_ids = [] if matrix else plan.reserve_document_ids
        progress = ProgressReporter(target_dir, config, state, shard.index, shard.count)
        checkpoint_writer = (
            CheckpointWriter(target_dir, state, config, shard.index, shard.count)
            if config.runtime.checkpoint.enabled
            else None
        )
        if checkpoint_writer is not None:
            checkpoint_writer.catch_up()
        if api_batch:
            from corpus2instruct.openai_api import OpenAIBatchCoordinator

            progress.set_phase("reconciling_batches")
            coordinator = OpenAIBatchCoordinator(
                config.generation,
                target_dir,
                state,
                plan.run_id,
            )
            # Compact plans can contain millions of pairs. Resolve only the
            # slots whose remote results are being reconciled.
            slots_by_id = {slot.id: slot for slot in plan.slots}
            try:
                for remote_batch_id, results in coordinator.reconcile(
                    stop_requested,
                    progress_callback=lambda: progress.write(force=True),
                ):
                    for result in results:
                        row = state.connection.execute(
                            "SELECT slot_id, attempt_no, document_id, request_json "
                            "FROM attempts WHERE request_id = ?",
                            (result.request_id,),
                        ).fetchone()
                        if row is None:
                            continue
                        slot = slots_by_id.get(str(row["slot_id"]))
                        if slot is None:
                            slot = state.slot(str(row["slot_id"]))
                        if slot is None:
                            continue
                        request = (
                            GenerationRequest.model_validate_json(row["request_json"])
                            if row["request_json"]
                            else None
                        )
                        _record_backend_result(
                            state=state,
                            result=result,
                            job=GenerationJob(
                                slot=slot,
                                attempt=int(row["attempt_no"]),
                                document_id=str(row["document_id"]),
                            ),
                            request=request,
                            documents=documents,
                            config=config,
                            store_model_io=True,
                            matrix=True,
                            make_recipe=lambda task: task_recipe(task, plan=plan, config=config),
                            progress=progress,
                        )
                    coordinator.mark_processed(remote_batch_id)
                if not stop_requested.is_set():
                    unlinked = state.unlinked_inflight_request_ids()
                    if unlinked:
                        state.recover_inflight_attempts(
                            error="OpenAI Batch submission was not found remotely during resume",
                            request_ids=unlinked,
                            failure_kind="transport",
                        )
            finally:
                coordinator.close()
        generation_rounds: list[dict[str, Any]] = []
        evaluation_rounds: list[dict[str, Any]] = []
        # An interrupted round can leave more generated candidates than one
        # evaluation batch (rounds may be SFT_SCHEDULER_BATCH_SIZE pairs, the
        # batch here is the config's): drain them all before generating, or
        # their slots would be generated again while they wait.
        recovery_batch = config.runtime.checkpoint.scheduler_batch_size
        while True:
            recovered_metrics = _evaluate_generated(
                state,
                documents,
                plan,
                config,
                callback,
                0,
                checkpoint_writer=checkpoint_writer,
                progress=progress,
                shard=shard,
            )
            evaluated = int(recovered_metrics.get("candidates", 0))
            if evaluated:
                evaluation_rounds.append(recovered_metrics)
            if evaluated < recovery_batch:
                break
        round_number = 0
        max_attempts = _max_attempts(config)
        counts = state.progress_counts(max_attempts, shard.index, shard.count)

        # Size the engine for this host now, not when the plan was written: the
        # plan may have been built on a machine with no GPU at all. `host_config`
        # drives generation only; `config` stays the plan's, so its hash, the
        # report and the export are identical on every host.
        runtime_generation, engine_record = derive_runtime_generation(
            config.generation,
            tasks_per_document=_concurrency_target(plan, config),
            cache_dir=config.runtime.cache_dir,
        )
        host_config = config.model_copy(update={"generation": runtime_generation})
        scheduler_batch_size = _runtime_scheduler_batch_size()
        if scheduler_batch_size is not None:
            checkpoint = host_config.runtime.checkpoint.model_copy(
                update={"scheduler_batch_size": scheduler_batch_size}
            )
            host_config = host_config.model_copy(
                update={"runtime": host_config.runtime.model_copy(update={"checkpoint": checkpoint})}
            )
            engine_record = {**engine_record, "scheduler_batch_size": scheduler_batch_size}
        engine_key = "engine" if shard.is_whole_run else f"engine.shard-{shard.index:03d}"
        state.set_metadata(engine_key, engine_record)
        state.event("engine_plan", {"shard": f"{shard.index}/{shard.count}", **engine_record})
        _emit(callback, "engine_plan", engine_record)

        jobs = _generation_jobs(state, plan, host_config, reserve_document_ids, shard, counts=counts)
        counter = create_token_counter(host_config.generation) if jobs else None

        def execute_round(generator_process: BackendProcess | None = None) -> None:
            nonlocal counts, jobs, round_number
            round_number += 1
            evaluated_inline = 0

            # Evaluating while the round is still generating keeps the GPUs
            # busy: evaluated after the round, 16,384 candidates left them idle
            # for about a minute per round in the CutIA run (02/12/2026). Same
            # verdicts either way: each candidate is reviewed once, against the
            # fingerprints already accepted, in slot order within a batch.
            def evaluate_inline() -> None:
                nonlocal evaluated_inline
                metrics = _evaluate_generated(
                    state,
                    documents,
                    plan,
                    host_config,
                    callback,
                    round_number,
                    checkpoint_writer=checkpoint_writer,
                    progress=progress,
                    shard=shard,
                    inline=True,
                )
                evaluated_inline += int(metrics.get("candidates", 0))

            generation_rounds.append(
                _generate(
                    state,
                    jobs,
                    documents,
                    plan,
                    host_config,
                    callback,
                    round_number,
                    counter,
                    generator_process=generator_process,
                    record_startup=generator_process is None or round_number == 1,
                    progress=progress,
                    stop_requested=stop_requested,
                    run_dir=target_dir,
                    evaluate_inline=evaluate_inline if matrix and not api_batch else None,
                )
            )
            final_evaluation = _evaluate_generated(
                state,
                documents,
                plan,
                # Same evaluation settings as `config`; only the batch
                # size may differ (SFT_SCHEDULER_BATCH_SIZE), and it must
                # match the round just generated.
                host_config,
                callback,
                round_number,
                checkpoint_writer=checkpoint_writer,
                progress=progress,
                shard=shard,
            )
            if evaluated_inline:
                final_evaluation = {
                    **final_evaluation,
                    "round": round_number,
                    "candidates": int(final_evaluation.get("candidates", 0)) + evaluated_inline,
                }
            evaluation_rounds.append(final_evaluation)
            counts = state.progress_counts(max_attempts, shard.index, shard.count)
            _emit(callback, "round_finished", {"round": round_number, **counts})
            progress.write(force=True)
            jobs = [] if stop_requested.is_set() else _generation_jobs(
                state, plan, host_config, reserve_document_ids, shard, counts=counts,
            )

        if jobs:
            if api_batch:
                while (
                    jobs
                    and (matrix or counts["accepted"] < config.target.examples)
                    and not stop_requested.is_set()
                ):
                    execute_round(None)
            else:
                with BackendProcess(host_config.generation) as generator_process:
                    while (
                        jobs
                        and (matrix or counts["accepted"] < config.target.examples)
                        and not stop_requested.is_set()
                    ):
                        execute_round(generator_process)
        if checkpoint_writer is not None:
            checkpoint_writer.close()

        generation_metrics = _aggregate_stage_metrics(generation_rounds)
        evaluation_metrics = _aggregate_stage_metrics(evaluation_rounds)
        counts = state.progress_counts(max_attempts, shard.index, shard.count)
        terminal_pairs = counts["accepted"] + counts["skipped"]
        if stop_requested.is_set():
            status = "interrupted"
        elif not shard.is_whole_run:
            # Judge this worker by its own documents, not by the run total.
            slice_counts = state.shard_progress(max_attempts, shard.index, shard.count)
            status = "completed" if slice_counts["exhausted"] == 0 else "partial"
        elif matrix:
            status = "completed" if terminal_pairs == counts["target"] else "partial"
        else:
            status = "completed" if counts["accepted"] >= config.target.examples else "partial"
        tokens = state.token_totals(shard.index, shard.count)
        costs = state.cost_totals(shard.index, shard.count)
        costs_by_task = state.costs_by_task(shard.index, shard.count)
        skips_by_task, skips_by_reason = state.skip_counts(shard.index, shard.count)
        attempted_calls = counts["attempted_calls"] if matrix else counts["attempted"]
        state.event("run_finished", {"status": status, **counts})
        progress.set_phase("finished", status=status)
        report = RunReport(
            run_id=plan.run_id,
            status=status,
            target_examples=counts["target"],
            accepted_examples=counts["accepted"],
            attempted_examples=counts["attempted"],
            rejected_examples=counts["rejected"],
            reviewed_examples=counts["reviewed"],
            speculative_examples=counts["speculative"],
            llm_judged_examples=0,
            planned_pairs=counts["target"] if matrix else None,
            skipped_pairs=counts["skipped"],
            exhausted_pairs=counts["exhausted"],
            attempted_calls=attempted_calls,
            skips_by_task=skips_by_task,
            skips_by_reason=skips_by_reason,
            deficits=state.deficits(),
            metrics={
                "acceptance_rate": (
                    counts["accepted"] / attempted_calls
                    if attempted_calls
                    else 0.0
                ),
                "llm_judge_coverage": 0.0,
                "semantic_judge_configured": False,
                "recipe": plan.recipe,
                "review": "format" if _is_assigned_plan(plan) else "deterministic",
                "attempt_outcomes": state.attempt_outcomes(),
                "failure_codes": state.failure_codes(),
                "python": platform.python_version(),
                "backend_calls": {
                    "dispatched": attempted_calls,
                    "results_received": counts["completed_calls"],
                },
                "generation": generation_metrics,
                "evaluation": evaluation_metrics,
                "tokens": tokens,
                "cost": {
                    **costs,
                    "by_task": costs_by_task,
                },
                "api_operations": state.api_operational_metrics(),
                "remote_batches": state.remote_batches(),
            },
        )
    report_name = "report.json" if shard.is_whole_run else f"report.shard-{shard.index:03d}.json"
    (target_dir / report_name).write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if shard.is_whole_run:
        _update_manifest(target_dir, status)
    if auto_export and status == "completed" and shard.is_whole_run:
        export_run(target_dir, config=config)
    _emit(callback, "run_finished", report.model_dump(mode="json"))
    return report
