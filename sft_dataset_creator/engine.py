from __future__ import annotations

import hashlib
import math
import platform
import signal
import threading
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from sft_dataset_creator.backends import BackendProcess, create_token_counter
from sft_dataset_creator.checkpoints import CheckpointWriter
from sft_dataset_creator.chunking import select_chunk
from sft_dataset_creator.config import AnyProjectConfig, GenerationConfig
from sft_dataset_creator.document_store import DocumentStore, LegacyDocumentStore, SQLiteDocumentStore
from sft_dataset_creator.evaluators import deterministic_evaluation
from sft_dataset_creator.exporters import export_run
from sft_dataset_creator.locks import RunLock
from sft_dataset_creator.metrics import GPUMonitor, stage_metrics
from sft_dataset_creator.models import (
    DatasetPlan,
    GenerationRequest,
    PlannedSlot,
    RunManifest,
    RunReport,
    SFTCandidate,
    utc_now,
)
from sft_dataset_creator.progress import ProgressReporter
from sft_dataset_creator.quality import candidate_fingerprint
from sft_dataset_creator.registry import create
from sft_dataset_creator.state import RunState
from sft_dataset_creator.task_contracts import InapplicableTaskResult


EventCallback = Callable[[str, dict], None]


@dataclass(frozen=True)
class GenerationJob:
    slot: PlannedSlot
    attempt: int
    document_id: str

    @property
    def request_id(self) -> str:
        return f"{self.slot.id}-a{self.attempt}"


@dataclass(frozen=True)
class PreparationFailure:
    job: GenerationJob
    error: str


def _is_matrix_plan(plan: DatasetPlan) -> bool:
    return plan.version == "3" or plan.planning_mode == "document_task_matrix"


def _max_attempts(config: AnyProjectConfig) -> int:
    return int(config.target.max_attempts_per_slot)


def _emit(callback: EventCallback | None, kind: str, payload: dict) -> None:
    if callback:
        callback(kind, payload)


def _update_manifest(run_dir: Path, status: str) -> None:
    path = run_dir / "manifest.json"
    manifest = RunManifest.model_validate_json(path.read_text(encoding="utf-8"))
    manifest = manifest.model_copy(update={"status": status, "updated_at": utc_now()})
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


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
) -> list[GenerationJob]:
    if _is_matrix_plan(plan):
        maximum_attempts = state.slot_count() * _max_attempts(config)
        used_attempts = state.counts()["attempted_calls"]
    else:
        maximum_attempts = math.ceil(config.target.examples * config.target.max_total_attempt_multiplier)
        used_attempts = state.counts()["attempted"]
    remaining = maximum_attempts - used_attempts
    if remaining <= 0:
        return []
    document_loads = state.accepted_document_counts() if reserve_document_ids else {}
    jobs: list[GenerationJob] = []
    for slot, attempt in state.pending_slots(
        _max_attempts(config),
        limit=min(config.runtime.checkpoint.scheduler_batch_size, remaining),
    ):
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
        jobs.append(GenerationJob(slot=slot, attempt=attempt, document_id=document_id))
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
        recipe = create("tasks", task_name, {"name": task_name, "language": language})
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
    language: str,
    plan_seed: int,
    counter: Any,
) -> tuple[list[GenerationRequest], list[PreparationFailure]]:
    """Prepare matrix cells independently while retaining batched tokenization."""

    prepared: list[GenerationRequest | None] = [None] * len(jobs)
    failures: list[PreparationFailure] = []
    groups: dict[str, list[tuple[int, GenerationJob]]] = defaultdict(list)
    for index, job in enumerate(jobs):
        groups[job.slot.task].append((index, job))

    for task_name, entries in groups.items():
        try:
            recipe = create("tasks", task_name, {"name": task_name, "language": language})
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
        batch_builder = getattr(recipe, "build_requests", None)
        if batch_builder is not None:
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
                language,
                plan_seed,
                counter,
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
        for request in requests:
            if stop_requested.is_set():
                break
            if matrix and not state.mark_attempt_prepared(
                str(request.request_id),
                request_json=request.model_dump_json() if store_model_io else None,
            ):
                continue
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
) -> dict[str, Any]:
    if not jobs:
        return _empty_stage_metrics()
    stop_requested = stop_requested or threading.Event()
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
    backend_context = (
        nullcontext(generator_process)
        if generator_process is not None
        else BackendProcess(config.generation)
    )
    matrix = _is_matrix_plan(plan)
    store_model_io = config.runtime.checkpoint.attempt_storage == "full" or config.runtime.store_model_io is True
    requests: list[GenerationRequest] = []
    with backend_context as generator:
        startup_seconds = generator.startup_seconds if record_startup else 0.0
        monitor.start()
        started = time.perf_counter()
        try:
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
                )
            )
            if matrix:
                dispatched = state.mark_attempts_dispatched(
                    [str(request.request_id) for request in requests]
                )
                requests = [
                    request
                    for request in requests
                    if str(request.request_id) in dispatched
                ]
            for result in generator.generate_many(requests) if requests else ():
                latencies.append(result.latency_seconds)
                max_queue_depth = max(max_queue_depth, result.queue_depth)
                job = job_by_id[result.request_id]
                with prepared_lock:
                    request = prepared.pop(result.request_id, None)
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
                    )
                    if progress is not None:
                        progress.write()
                    continue
                response = result.response
                try:
                    document = documents.get(job.document_id)
                    recipe = create("tasks", job.slot.task, {"name": job.slot.task})
                    parsed = recipe.candidate_from_response(
                        response,
                        document=document,
                        slot_id=job.slot.id,
                        attempt=job.attempt,
                        generator=config.generation.plugin,
                        model=config.generation.model,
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
                            input_tokens=response.input_tokens,
                            output_tokens=response.output_tokens,
                            latency_seconds=result.latency_seconds,
                            backend=response.backend,
                            model=response.model,
                        )
                        skipped += 1
                        input_tokens += response.input_tokens or 0
                        output_tokens += response.output_tokens or 0
                        if progress is not None:
                            progress.write()
                        continue
                    candidate = parsed
                    candidate = candidate.model_copy(
                        update={
                            "difficulty": job.slot.difficulty,
                            "metadata": {**candidate.metadata, **(request.metadata if request else {})},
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
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        latency_seconds=result.latency_seconds,
                        backend=response.backend,
                        model=response.model,
                        dispatched=matrix,
                        backend_result_received=True,
                    )
                    generated += 1
                except Exception as exc:
                    state.record_attempt(
                        None,
                        slot_id=job.slot.id,
                        attempt=job.attempt,
                        document_id=job.document_id,
                        request_json=request.model_dump_json() if request and store_model_io else None,
                        response_json=response.model_dump_json() if store_model_io else None,
                        error=str(exc),
                        request_id=result.request_id,
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        latency_seconds=result.latency_seconds,
                        backend=response.backend,
                        model=response.model,
                        dispatched=matrix,
                        backend_result_received=True,
                    )
                input_tokens += response.input_tokens or 0
                output_tokens += response.output_tokens or 0
                if progress is not None:
                    progress.write()
        except Exception as exc:
            if not matrix:
                raise
            state.recover_inflight_attempts(
                error=f"backend batch failed: {type(exc).__name__}: {exc}",
                request_ids=set(prepared),
            )
            prepared.clear()
        finally:
            if matrix and prepared:
                state.recover_inflight_attempts(
                    error="backend returned no result; request was not replayed",
                    request_ids=set(prepared),
                )
                prepared.clear()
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
            requests=len(requests),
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
) -> dict[str, Any]:
    candidates = list(state.generated_candidates_batch(config.runtime.checkpoint.scheduler_batch_size))
    if not candidates:
        return _empty_stage_metrics()
    _emit(callback, "evaluation_started", {"round": round_number, "candidates": len(candidates)})
    if progress is not None:
        progress.set_phase("evaluating", current={"round": round_number, "candidates": len(candidates)})
    accepted_slots = state.accepted_slot_ids_for({candidate.slot_id for candidate in candidates})
    accepted_this_batch: set[str] = set()
    fingerprints_this_batch: set[str] = set()
    for candidate in candidates:
        if candidate.slot_id in accepted_slots or candidate.slot_id in accepted_this_batch:
            state.mark_superseded(candidate)
            continue
        document = documents.get(candidate.document_id)
        fingerprint = candidate_fingerprint(candidate.instruction, candidate.input, candidate.output)
        duplicate = fingerprint in fingerprints_this_batch or state.accepted_fingerprint_exists(fingerprint)
        evaluation = deterministic_evaluation(
            candidate,
            document,
            [],
            config.evaluation,
            accepted_fingerprints={fingerprint} if duplicate else set(),
        )
        state.record_evaluation(candidate, evaluation)
        if evaluation.verdict == "accept":
            fingerprints_this_batch.add(fingerprint)
            accepted_this_batch.add(candidate.slot_id)
            if checkpoint_writer is not None:
                checkpoint_writer.write(candidate)
        if progress is not None:
            progress.write()
    return {**_empty_stage_metrics(), "round": round_number}


def execute_plan(
    plan: DatasetPlan,
    config: AnyProjectConfig,
    *,
    run_dir: str | Path | None = None,
    callback: EventCallback | None = None,
    auto_export: bool = True,
) -> RunReport:
    if plan.config_hash != config.config_hash:
        raise ValueError("plan and resolved configuration hashes do not match")
    target_dir = Path(run_dir) if run_dir else Path(plan.corpus_snapshot).parent
    database = target_dir / "run.db"
    stop_requested = threading.Event()
    old_handlers: dict[int, Any] = {}

    def request_stop(signum: int, _frame: Any) -> None:
        stop_requested.set()
        _emit(callback, "stop_requested", {"signal": signum})

    for signum in (signal.SIGINT, signal.SIGTERM):
        old_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, request_stop)

    try:
        with RunLock(target_dir):
            _update_manifest(target_dir, "running")
            return _execute_locked(
                plan,
                config,
                target_dir=target_dir,
                database=database,
                callback=callback,
                auto_export=auto_export,
                stop_requested=stop_requested,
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
) -> RunReport:
    with RunState(database) as state:
        state.initialize(plan)
        matrix = _is_matrix_plan(plan)
        if matrix:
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
            documents = LegacyDocumentStore(plan.corpus_snapshot)
            reserve_document_ids = [] if matrix else plan.reserve_document_ids
        progress = ProgressReporter(target_dir, config, state)
        checkpoint_writer = CheckpointWriter(target_dir, state, config) if config.runtime.checkpoint.enabled else None
        if checkpoint_writer is not None:
            checkpoint_writer.catch_up()
        generation_rounds: list[dict[str, Any]] = []
        evaluation_rounds: list[dict[str, Any]] = []
        recovered_metrics = _evaluate_generated(
            state,
            documents,
            plan,
            config,
            callback,
            0,
            checkpoint_writer=checkpoint_writer,
            progress=progress,
        )
        if recovered_metrics["requests"]:
            evaluation_rounds.append(recovered_metrics)
        round_number = 0
        max_attempts = _max_attempts(config)
        counts = state.progress_counts(max_attempts)
        jobs = _generation_jobs(state, plan, config, reserve_document_ids)
        counter = create_token_counter(config.generation) if jobs else None

        def execute_round(generator_process: BackendProcess | None = None) -> None:
            nonlocal counts, jobs, round_number
            round_number += 1
            generation_rounds.append(
                _generate(
                    state,
                    jobs,
                    documents,
                    plan,
                    config,
                    callback,
                    round_number,
                    counter,
                    generator_process=generator_process,
                    record_startup=generator_process is None or round_number == 1,
                    progress=progress,
                    stop_requested=stop_requested,
                )
            )
            evaluation_rounds.append(
                _evaluate_generated(
                    state,
                    documents,
                    plan,
                    config,
                    callback,
                    round_number,
                    checkpoint_writer=checkpoint_writer,
                    progress=progress,
                )
            )
            counts = state.progress_counts(max_attempts)
            _emit(callback, "round_finished", {"round": round_number, **counts})
            progress.write(force=True)
            jobs = [] if stop_requested.is_set() else _generation_jobs(state, plan, config, reserve_document_ids)

        if jobs:
            with BackendProcess(config.generation) as generator_process:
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
        counts = state.progress_counts(max_attempts)
        terminal_pairs = counts["accepted"] + counts["skipped"]
        status = (
            "interrupted"
            if stop_requested.is_set()
            else "completed"
            if (
                terminal_pairs == counts["target"]
                if matrix
                else counts["accepted"] >= config.target.examples
            )
            else "partial"
        )
        tokens = state.token_totals()
        skips_by_task, skips_by_reason = state.skip_counts()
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
                "python": platform.python_version(),
                "backend_calls": {
                    "dispatched": attempted_calls,
                    "results_received": counts["completed_calls"],
                },
                "generation": generation_metrics,
                "evaluation": evaluation_metrics,
                "tokens": tokens,
            },
        )
    (target_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    _update_manifest(target_dir, status)
    if auto_export and status == "completed":
        export_run(target_dir, config=config)
    _emit(callback, "run_finished", report.model_dump(mode="json"))
    return report
