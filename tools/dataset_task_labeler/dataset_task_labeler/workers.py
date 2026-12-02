"""Replica worker processes and their inference backends.

Each replica is a separate process pinned to its GPUs through
``CUDA_VISIBLE_DEVICES``. The coordinator sends blocks of documents; the worker
renders token-exact prompts, keeps the vLLM engine fed (continuous batching
across block boundaries) and streams results back in small batches.
"""

from __future__ import annotations

import hashlib
import os
import queue
import signal
import sys
import time
import traceback
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dataset_task_labeler.config import EngineConfig
from dataset_task_labeler.paths import resolve_path
from dataset_task_labeler.prompts import CharTokenizer, PromptRenderer, RenderedPrompt
from dataset_task_labeler.taxonomy import (
    TASK_COUNT,
    InvalidLabelOutput,
    mask_to_ids_json,
    mask_to_named,
    output_regex,
    parse_output,
)


@dataclass(frozen=True)
class WorkerSpec:
    worker_id: str
    stage: str
    engine_json: str
    gpus: tuple[int, ...]
    model_cache_dir: str
    log_path: str
    flush_rows: int = 256
    flush_seconds: float = 5.0
    offline: bool = True
    heartbeat_seconds: float = 10.0
    truncate_overflow: bool = False
    """Judge documents beyond the context on their leading tokens instead of returning ``long``."""

    @property
    def engine(self) -> EngineConfig:
        return EngineConfig.model_validate_json(self.engine_json)


@dataclass
class Completion:
    request_id: str
    text: str
    prompt_tokens: int
    output_tokens: int


@dataclass
class _Pending:
    block_id: int
    input_id: int
    prompt_tokens: int


@dataclass
class _Outbox:
    items: dict[int, list[dict[str, Any]]] = field(default_factory=dict)

    def add(self, block_id: int, item: dict[str, Any]) -> None:
        self.items.setdefault(block_id, []).append(item)

    def __len__(self) -> int:
        return sum(len(values) for values in self.items.values())


class Backend:
    renderer: PromptRenderer
    prompt_budget: int

    def describe(self) -> dict[str, Any]:
        raise NotImplementedError

    def add(self, requests: Sequence[tuple[str, RenderedPrompt]]) -> list[str]:
        raise NotImplementedError

    def step(self) -> list[Completion]:
        raise NotImplementedError

    def unfinished(self) -> int:
        raise NotImplementedError

    def abort_all(self) -> None:
        raise NotImplementedError

    def metrics(self) -> dict[str, float]:
        return {}

    def close(self) -> None:
        return None


class FakeBackend(Backend):
    """Deterministic backend for tests and dry runs.

    Control markers inside a document:
    ``⟦uncertain⟧`` makes tasks 1 and 7 uncertain; ``⟦still-uncertain⟧`` makes
    the reviewer keep task 1 uncertain; ``⟦invalid⟧`` returns unparsable text;
    ``⟦crash⟧`` kills the worker; ``⟦crash-once⟧`` kills it only the first
    time (tracked by a marker file in ``fake.crash_dir``).
    """

    def __init__(self, spec: WorkerSpec) -> None:
        engine = spec.engine
        self.engine = engine
        self.options = dict(engine.fake)
        if self.options.get("fail_load"):
            raise RuntimeError("simulated load failure")
        self.renderer = PromptRenderer(CharTokenizer(), engine.output_format)
        self.prompt_budget = engine.prompt_budget
        self.delay = float(self.options.get("delay_seconds", 0.0))
        self.batch = int(self.options.get("batch", 64))
        self.salt = str(self.options.get("salt", engine.name))
        self.crash_dir = Path(self.options["crash_dir"]) if self.options.get("crash_dir") else None
        self.queue: deque[tuple[str, str, RenderedPrompt]] = deque()
        self.counter = 0
        self.completed = 0

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "fake",
            "model": self.engine.model,
            "prefix_tokens": len(self.renderer.prefix_ids),
            "overhead_tokens": self.renderer.overhead_tokens,
            "prompt_budget": self.prompt_budget,
        }

    def add(self, requests: Sequence[tuple[str, RenderedPrompt]]) -> list[str]:
        ids: list[str] = []
        for document, prompt in requests:
            self.counter += 1
            request_id = str(self.counter)
            self.queue.append((request_id, document, prompt))
            ids.append(request_id)
        return ids

    def _mask(self, document: str) -> str:
        digest = hashlib.sha256(f"{self.salt}\0{document}".encode("utf-8")).digest()
        mask = ["1" if digest[index] % 10 < 4 else "0" for index in range(TASK_COUNT)]
        if "⟦uncertain⟧" in document and self.options.get("role", "primary") == "primary":
            mask[0] = "2"
            mask[6] = "2"
        if "⟦still-uncertain⟧" in document:
            mask[0] = "2"
        return "".join(mask)

    def _maybe_crash(self, document: str) -> None:
        if "⟦crash⟧" in document:
            os._exit(17)
        if "⟦crash-once⟧" in document and self.crash_dir is not None:
            marker = self.crash_dir / hashlib.sha256(document.encode("utf-8")).hexdigest()
            if not marker.exists():
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text("crashed", encoding="utf-8")
                os._exit(17)

    def step(self) -> list[Completion]:
        outputs: list[Completion] = []
        for _ in range(min(self.batch, len(self.queue))):
            request_id, document, prompt = self.queue.popleft()
            self._maybe_crash(document)
            if "⟦invalid⟧" in document:
                text = "not-a-mask"
            else:
                mask = self._mask(document)
                text = {"mask": mask, "ids": mask_to_ids_json(mask), "named": mask_to_named(mask)}[self.engine.output_format]
            outputs.append(Completion(request_id, text, prompt.total_tokens, len(text)))
        if outputs and self.delay:
            time.sleep(self.delay * len(outputs))
        self.completed += len(outputs)
        return outputs

    def unfinished(self) -> int:
        return len(self.queue)

    def abort_all(self) -> None:
        self.queue.clear()

    def metrics(self) -> dict[str, float]:
        return {"requests_completed": float(self.completed)}


class VllmBackend(Backend):
    def __init__(self, spec: WorkerSpec) -> None:
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        engine = spec.engine
        self.engine = engine
        kwargs: dict[str, Any] = {
            "model": resolve_path(engine.model),
            "tokenizer": resolve_path(engine.tokenizer or engine.model),
            "tensor_parallel_size": engine.tensor_parallel_size,
            "max_model_len": engine.max_model_len,
            "max_num_seqs": engine.max_num_seqs,
            "max_num_batched_tokens": engine.max_num_batched_tokens,
            "gpu_memory_utilization": engine.gpu_memory_utilization,
            "kv_cache_dtype": engine.kv_cache_dtype,
            "enable_prefix_caching": engine.enable_prefix_caching,
            "enable_chunked_prefill": engine.enable_chunked_prefill,
            "enforce_eager": engine.enforce_eager,
            "download_dir": spec.model_cache_dir,
            "disable_log_stats": False,
            "seed": 0,
        }
        if engine.revision:
            kwargs["revision"] = engine.revision
            if not engine.tokenizer:
                kwargs["tokenizer_revision"] = engine.revision
        if engine.language_model_only:
            kwargs["language_model_only"] = True
        kwargs.update(engine.engine_args)
        started = time.monotonic()
        self.llm = LLM(**kwargs)
        self.load_seconds = time.monotonic() - started
        self.renderer = PromptRenderer(
            self.llm.get_tokenizer(),
            engine.output_format,
            chat_template_kwargs={"enable_thinking": engine.enable_thinking, **engine.chat_template_kwargs},
            answer_prefix=engine.answer_prefix,
        )
        self.prompt_budget = engine.prompt_budget
        self.params = SamplingParams(
            temperature=0.0,
            max_tokens=engine.max_tokens,
            structured_outputs=StructuredOutputsParams(regex=output_regex(engine.output_format)),
            skip_special_tokens=True,
        )
        # External request id (what RequestOutput carries) -> internal id.
        self._unfinished: dict[str, str] = {}
        # Warm the prefix cache with the shared instructions.
        self.llm.generate([{"prompt_token_ids": self.renderer.warmup_prompt()}], self.params, use_tqdm=False)

    def describe(self) -> dict[str, Any]:
        return {
            "backend": "vllm",
            "model": self.engine.model,
            "revision": self.engine.revision,
            "tensor_parallel_size": self.engine.tensor_parallel_size,
            "prefix_tokens": len(self.renderer.prefix_ids),
            "overhead_tokens": self.renderer.overhead_tokens,
            "prompt_budget": self.prompt_budget,
            "load_seconds": round(self.load_seconds, 1),
        }

    def add(self, requests: Sequence[tuple[str, RenderedPrompt]]) -> list[str]:
        if not requests:
            return []
        internal = self.llm.enqueue(
            [{"prompt_token_ids": prompt.token_ids} for _document, prompt in requests],
            self.params,
            use_tqdm=False,
        )
        # vLLM returns internal ids, "<external>-<8 random chars>", while
        # step() outputs carry the external id.
        external: list[str] = []
        for request_id in internal:
            head, separator, tail = request_id.rpartition("-")
            key = head if separator and len(tail) == 8 else request_id
            external.append(key)
            self._unfinished[key] = request_id
        return external

    def step(self) -> list[Completion]:
        completions: list[Completion] = []
        for output in self.llm.llm_engine.step():
            if not output.finished:
                continue
            self._unfinished.pop(output.request_id, None)
            first = output.outputs[0] if output.outputs else None
            completions.append(
                Completion(
                    request_id=output.request_id,
                    text=first.text if first is not None else "",
                    prompt_tokens=len(output.prompt_token_ids or []),
                    output_tokens=len(first.token_ids) if first is not None else 0,
                )
            )
        return completions

    def unfinished(self) -> int:
        return len(self._unfinished)

    def abort_all(self) -> None:
        if self._unfinished:
            self.llm.llm_engine.abort_request(list(self._unfinished.values()), internal=True)
            self._unfinished.clear()

    def metrics(self) -> dict[str, float]:
        values: dict[str, float] = {}
        try:
            snapshot = self.llm.get_metrics()
        except Exception:
            return values
        wanted = {
            "vllm:prefix_cache_queries": "prefix_cache_queries",
            "vllm:prefix_cache_hits": "prefix_cache_hits",
            "vllm:num_preemptions": "preemptions",
            "vllm:prompt_tokens": "prompt_tokens",
            "vllm:generation_tokens": "generation_tokens",
            "vllm:kv_cache_usage_perc": "kv_cache_usage",
            "vllm:num_requests_running": "running",
            "vllm:num_requests_waiting": "waiting",
        }
        for metric in snapshot:
            key = wanted.get(getattr(metric, "name", ""))
            if key is None:
                continue
            value = getattr(metric, "value", None)
            if isinstance(value, (int, float)):
                values[key] = values.get(key, 0.0) + float(value)
        return values


def create_backend(spec: WorkerSpec) -> Backend:
    backend = spec.engine.backend
    if backend == "fake":
        return FakeBackend(spec)
    if backend == "vllm":
        return VllmBackend(spec)
    raise ValueError(f"unknown backend: {backend}")


def _redirect_output(log_path: str) -> None:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(handle, 1)
    os.dup2(handle, 2)
    os.close(handle)
    sys.stdout = os.fdopen(1, "w", buffering=1, closefd=False)
    sys.stderr = os.fdopen(2, "w", buffering=1, closefd=False)


def worker_main(spec: WorkerSpec, task_queue: Any, result_queue: Any) -> None:
    """Entry point of a replica process (started with the ``spawn`` method)."""

    # A process group of its own keeps terminal signals (Ctrl-C, SSH hangup)
    # away from the engine; the coordinator decides when replicas stop.
    os.setpgrp()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _redirect_output(spec.log_path)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in spec.gpus)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    os.environ["HF_HUB_CACHE"] = spec.model_cache_dir
    if spec.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.update(spec.engine.env)
    parent = os.getppid()
    print(f"[{time.strftime('%F %T')}] worker {spec.worker_id} stage={spec.stage} gpus={spec.gpus}", flush=True)
    try:
        backend = create_backend(spec)
    except BaseException as exc:  # noqa: BLE001 - reported to the coordinator
        result_queue.put(("error", spec.worker_id, f"{type(exc).__name__}: {exc}", traceback.format_exc()))
        return
    result_queue.put(("ready", spec.worker_id, backend.describe()))
    try:
        _serve(spec, backend, task_queue, result_queue, parent)
    except BaseException as exc:  # noqa: BLE001
        result_queue.put(("error", spec.worker_id, f"{type(exc).__name__}: {exc}", traceback.format_exc()))
    finally:
        backend.close()


def _serve(spec: WorkerSpec, backend: Backend, task_queue: Any, result_queue: Any, parent: int) -> None:
    engine = spec.engine
    intake_threshold = max(4 * engine.max_num_seqs, 256)
    pending: dict[str, _Pending] = {}
    remaining: dict[int, int] = {}
    truncated: dict[tuple[int, int], bool] = {}
    outbox = _Outbox()
    last_flush = time.monotonic()
    last_heartbeat = 0.0
    stats = {"completed": 0, "long": 0, "invalid": 0, "prompt_tokens": 0, "output_tokens": 0}

    def flush(force: bool = False) -> None:
        nonlocal last_flush
        if not outbox.items:
            return
        if not force and len(outbox) < spec.flush_rows and time.monotonic() - last_flush < spec.flush_seconds:
            return
        for block_id, items in list(outbox.items.items()):
            result_queue.put(("results", spec.worker_id, block_id, items))
            remaining[block_id] -= len(items)
            if remaining[block_id] == 0:
                del remaining[block_id]
                result_queue.put(("block_done", spec.worker_id, block_id))
        outbox.items.clear()
        last_flush = time.monotonic()

    while True:
        if os.getppid() != parent:
            backend.abort_all()
            return
        stop = False
        while backend.unfinished() < intake_threshold:
            try:
                message = task_queue.get(timeout=0 if backend.unfinished() else 0.5)
            except queue.Empty:
                break
            if message[0] == "stop":
                stop = True
                break
            if message[0] != "block":
                continue
            _kind, block_id, items = message
            remaining[block_id] = len(items)
            rendered = backend.renderer.render_many([document for _input_id, document in items])
            to_add: list[tuple[int, str, RenderedPrompt]] = []
            for (input_id, document), prompt in zip(items, rendered, strict=True):
                if prompt.total_tokens > backend.prompt_budget and spec.truncate_overflow:
                    stats["truncated"] = stats.get("truncated", 0) + 1
                    prompt = backend.renderer.truncate(prompt, backend.prompt_budget)
                    truncated[(block_id, input_id)] = True
                if prompt.total_tokens > backend.prompt_budget:
                    stats["long"] += 1
                    outbox.add(
                        block_id,
                        {
                            "input_id": input_id,
                            "status": "long",
                            "prompt_tokens": prompt.total_tokens,
                            "budget": backend.prompt_budget,
                        },
                    )
                else:
                    to_add.append((input_id, document, prompt))
            request_ids = backend.add([(document, prompt) for _input_id, document, prompt in to_add])
            for request_id, (input_id, _document, prompt) in zip(request_ids, to_add, strict=True):
                pending[request_id] = _Pending(block_id, input_id, prompt.total_tokens)
        if stop:
            backend.abort_all()
            flush(force=True)
            result_queue.put(("stopped", spec.worker_id, stats))
            return
        if backend.unfinished():
            for completion in backend.step():
                entry = pending.pop(completion.request_id)
                stats["completed"] += 1
                stats["prompt_tokens"] += completion.prompt_tokens
                stats["output_tokens"] += completion.output_tokens
                try:
                    mask = parse_output(completion.text, engine.output_format)
                except InvalidLabelOutput as exc:
                    stats["invalid"] += 1
                    item = {
                        "input_id": entry.input_id,
                        "status": "error",
                        "raw": completion.text[:500],
                        "prompt_tokens": entry.prompt_tokens,
                        "error": f"invalid_output: {exc}",
                    }
                else:
                    item = {
                        "input_id": entry.input_id,
                        "status": "ok",
                        "mask": mask,
                        "raw": None if completion.text.strip() == mask else completion.text.strip(),
                        "prompt_tokens": entry.prompt_tokens,
                        "budget": backend.prompt_budget,
                        "truncated": truncated.pop((entry.block_id, entry.input_id), False),
                    }
                outbox.add(entry.block_id, item)
        # With nothing left in the engine, every buffered item is final for
        # now; send it at once instead of waiting for the flush interval.
        flush(force=backend.unfinished() == 0)
        now = time.monotonic()
        if now - last_heartbeat >= spec.heartbeat_seconds:
            last_heartbeat = now
            result_queue.put(("metrics", spec.worker_id, {**stats, **backend.metrics(), "unfinished": backend.unfinished()}))
