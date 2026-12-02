"""Coordinator: prepares the corpus, dispatches blocks to replicas and records results.

The coordinator is the only process that writes to SQLite. Replicas receive
blocks of about ``block_rows`` documents; the next block goes to the ready
replica with the smallest outstanding token load. Results arrive in small
batches and are committed every few seconds, so an interruption loses at most
the work still inside the engines.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import multiprocessing
import os
import queue
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from dataset_task_labeler.config import EngineConfig, LabelerConfig
from dataset_task_labeler.paths import resolve_path
from dataset_task_labeler.source import ShardInfo, ensure_source, read_documents, scan_shards, source_root
from dataset_task_labeler.state import PendingItem, ResultRecord, RunLock, RunState, audit_decisions
from dataset_task_labeler.workers import WorkerSpec, worker_main


LOG_DIR = "logs"
STAGE_LABELS = {"primary": "primária", "review": "revisão", "pilot": "piloto"}


class RunUI(Protocol):
    def log(self, message: str) -> None: ...

    def update(self, snapshot: dict[str, Any]) -> None: ...


class NullUI:
    def log(self, message: str) -> None:
        return None

    def update(self, snapshot: dict[str, Any]) -> None:
        return None


_INTERPRETER_PATHS: dict[str, list[str]] = {}


@contextlib.contextmanager
def foreign_interpreter(python: str | None) -> Iterator[None]:
    """Spawn processes with another Python interpreter and that interpreter's own ``sys.path``.

    A replica may need a newer vLLM than the coordinator's environment (Muse
    Glimmer needs vLLM 0.28; the pipeline is pinned to 0.20). ``spawn``
    normally hands the child the parent's ``sys.path``, which would import the
    parent's packages; while a process starts, the executable and the path
    sent to the child are those of ``python``. Starts happen on one thread.
    """

    if not python:
        yield
        return
    # labeler.json keeps the interpreter recorded at setup; a renamed checkout
    # maps it through the local path map (the label fingerprint ignores it).
    python = resolve_path(python)
    import multiprocessing.spawn as spawn

    if python not in _INTERPRETER_PATHS:
        result = subprocess.run([python, "-c", "import json, sys; print(json.dumps(sys.path))"], capture_output=True, text=True, check=True)
        _INTERPRETER_PATHS[python] = json.loads(result.stdout)
    child_path = _INTERPRETER_PATHS[python]
    original_executable = spawn.get_executable()
    original_preparation = spawn.get_preparation_data

    def preparation(name: str) -> dict[str, Any]:
        data = original_preparation(name)
        data["sys_path"] = list(child_path)
        return data

    spawn.set_executable(python)
    spawn.get_preparation_data = preparation
    try:
        yield
    finally:
        spawn.set_executable(original_executable)
        spawn.get_preparation_data = original_preparation


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def terminate_group(process: Any, *, grace: float = 20.0) -> None:
    """Stop a replica and everything it started.

    A replica leads its own process group (``worker_main`` calls ``setpgrp``),
    and vLLM's engine core and tensor-parallel workers join it. Those workers
    can sit in a CUDA wait that never returns to Python (a hung NCCL setup,
    say), so they ignore SIGTERM even after the replica itself has exited.
    The group is therefore killed whenever any member is left, not only when
    the leader is.
    """

    pgid = process.pid
    if pgid is None:
        return
    if not process.is_alive() and not _group_alive(pgid):
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except PermissionError:
        process.terminate()
    process.join(timeout=grace)
    deadline = time.monotonic() + grace
    while _group_alive(pgid) and time.monotonic() < deadline:
        time.sleep(0.2)
    if process.is_alive() or _group_alive(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            process.kill()
        process.join(timeout=10)


def _discard_queue(channel: Any) -> None:
    """Release a dead replica's channel without waiting for unsent work.

    A task feeder can be blocked on a full pipe after the replica stops
    reading. Joining it at interpreter exit would keep the coordinator alive
    forever. Unsent tasks are recovered from SQLite on the next run.
    """

    if channel is not None:
        channel.cancel_join_thread()
        channel.close()


class StopFlag:
    """Set by signal handlers; a second signal asks for an immediate stop."""

    def __init__(self) -> None:
        self.requested = False
        self.forced = False
        self.reason = ""

    def request(self, reason: str) -> None:
        if self.requested:
            self.forced = True
        self.requested = True
        self.reason = reason


class SignalGuard:
    """Turn SIGINT/SIGTERM/SIGHUP into a graceful stop while active."""

    SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def __init__(self, flag: StopFlag) -> None:
        self.flag = flag
        self.previous: dict[int, Any] = {}

    def __enter__(self) -> SignalGuard:
        if threading.current_thread() is not threading.main_thread():
            return self
        for number in self.SIGNALS:
            self.previous[number] = signal.signal(number, self._handle)
        return self

    def _handle(self, number: int, _frame: Any) -> None:
        self.flag.request(signal.Signals(number).name)

    def __exit__(self, *_args: object) -> None:
        for number, handler in self.previous.items():
            signal.signal(number, handler)


@dataclass
class Item:
    input_id: int
    shard_id: int
    row: int
    chars: int
    n_rows: int
    attempts: int
    document: str
    primary_status: str | None = None
    primary_mask: str | None = None


@dataclass
class Block:
    block_id: int
    items: list[Item]
    depth: int = 0

    @property
    def est_tokens(self) -> int:
        return sum(item.chars for item in self.items) // 4 + 1


@dataclass
class _InFlight:
    block: Block
    slot: int
    remaining: set[int]


@dataclass
class _Slot:
    index: int
    gpus: tuple[int, ...]
    worker_id: str = ""
    process: Any = None
    task_queue: Any = None
    result_queue: Any = None
    """Each replica writes to a queue of its own: one that dies mid-write cannot block the others."""
    ready: bool = False
    stopped: bool = False
    retired: bool = False
    restarts: int = 0
    load_failures: int = 0
    started_at: float = 0.0
    last_seen: float = 0.0
    outstanding: list[int] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    done: int = 0
    rate: "_Rate" = field(default_factory=lambda: _Rate())

    @property
    def alive(self) -> bool:
        return self.process is not None and self.process.is_alive()


class _Rate:
    """Sliding-window throughput over the last ``window`` seconds."""

    def __init__(self, window: float = 120.0) -> None:
        self.window = window
        self.samples: deque[tuple[float, int]] = deque()
        self.total = 0

    def add(self, count: int, now: float | None = None) -> None:
        self.total += count
        moment = time.monotonic() if now is None else now
        self.samples.append((moment, self.total))
        while self.samples and moment - self.samples[0][0] > self.window:
            self.samples.popleft()

    def per_second(self, now: float | None = None) -> float:
        moment = time.monotonic() if now is None else now
        while self.samples and moment - self.samples[0][0] > self.window:
            self.samples.popleft()
        if len(self.samples) < 2:
            return 0.0
        start, first = self.samples[0]
        elapsed = max(moment - start, 1e-6)
        return (self.total - first) / elapsed


@dataclass
class StageSummary:
    stage: str
    items: int
    completed: int
    errors: int
    long: int
    interrupted: bool
    elapsed_seconds: float
    docs_per_second: float
    workers: list[dict[str, Any]]


def _split(items: list[Item], parts: int) -> list[list[Item]]:
    size = max(1, math.ceil(len(items) / parts))
    return [items[start : start + size] for start in range(0, len(items), size)]


class Coordinator:
    def __init__(
        self,
        *,
        work_dir: Path,
        config: LabelerConfig,
        state: RunState,
        stage: str,
        engine: EngineConfig,
        fp_id: int,
        items: Sequence[PendingItem],
        shards: dict[int, ShardInfo],
        ui: RunUI,
        stop: StopFlag,
        primary_fp_id: int | None = None,
        progress_base: Callable[[], dict[str, int]] | None = None,
        stall_seconds: float = 900.0,
        ready_timeout: float = 3600.0,
        on_result: Callable[[Item, ResultRecord], None] | None = None,
        persist: bool = True,
        truncate_overflow: bool | None = None,
        log_name: str | None = None,
    ) -> None:
        self.work_dir = work_dir
        self.config = config
        self.state = state
        self.stage = stage
        self.engine = engine
        self.fp_id = fp_id
        self.items = list(items)
        self.shards = shards
        self.ui = ui
        self.stop = stop
        self.primary_fp_id = primary_fp_id
        self.progress_base = progress_base
        self.stall_seconds = stall_seconds
        self.ready_timeout = ready_timeout
        self.on_result = on_result
        self.persist = persist
        self.truncate_overflow = (stage == "review") if truncate_overflow is None else truncate_overflow
        self.log_name = (log_name or stage).replace("/", "_")
        self.context = multiprocessing.get_context("spawn")
        self.slots: list[_Slot] = []
        self.inflight: dict[int, _InFlight] = {}
        self.retry_blocks: deque[Block] = deque()
        self.block_queue: queue.Queue[Block | None] = queue.Queue(maxsize=max(4, 2 * len(engine.replicas) + 2))
        self.block_ids = itertools.count(1)
        self.producer: threading.Thread | None = None
        self.producer_done = threading.Event()
        self.producer_error: BaseException | None = None
        self.producer_stop = threading.Event()
        self._staged: Block | None = None
        self.pending_records: list[ResultRecord] = []
        self.pending_audit: list[tuple[int, str, str, str, str]] = []
        self.last_write = time.monotonic()
        self.last_ui = 0.0
        self.rate = _Rate()
        self.counters = {
            "completed": 0,
            "completed_rows": 0,
            "errors": 0,
            "error_rows": 0,
            "long": 0,
            "long_rows": 0,
            "review_rows": 0,
        }
        self.counters_at_base = dict(self.counters)
        self.started = time.monotonic()
        self.started_wall = time.time()
        self.base_counts: dict[str, int] = {}
        self.last_base = 0.0

    # -- lifecycle -------------------------------------------------------

    def run(self) -> StageSummary:
        if not self.items:
            return self._summary(interrupted=False)
        self.slots = [_Slot(index=index, gpus=tuple(gpus)) for index, gpus in enumerate(self.engine.replicas)]
        self._refresh_base(force=True)
        self.producer = threading.Thread(target=self._produce, name="block-producer", daemon=True)
        self.producer.start()
        for slot in self.slots:
            self._spawn(slot)
        interrupted = False
        try:
            while True:
                if self.stop.requested:
                    interrupted = True
                    reason = self.stop.reason or "unknown"
                    self.ui.log(f"parada solicitada: motivo={reason}; parada forçada={self.stop.forced}")
                    if self.persist:
                        self.state.add_event("stop_requested", {
                            "stage": self.stage, "pid": os.getpid(),
                            "stop_reason": reason, "stop_forced": self.stop.forced,
                        })
                    self._shutdown(graceful=not self.stop.forced)
                    break
                self._check_workers()
                if all(slot.retired for slot in self.slots):
                    raise RuntimeError("all replicas failed; see the logs directory")
                if self.producer_error is not None:
                    raise RuntimeError(f"reading documents failed: {self.producer_error}") from self.producer_error
                self._dispatch()
                self._drain(timeout=0.2)
                self._write(force=False)
                self._report(force=False)
                if self._finished():
                    self._shutdown(graceful=True)
                    break
        finally:
            self.producer_stop.set()
            self._write(force=True)
            try:
                self._kill_all()
            finally:
                # Killing/draining a replica may recover one last batch.
                self._write(force=True)
                self._report(force=True, final=True)
        return self._summary(interrupted=interrupted)

    def _spawn(self, slot: _Slot) -> None:
        slot.worker_id = f"{self.stage}-r{slot.index}" + (f"-{slot.restarts}" if slot.restarts else "")
        slot.task_queue = self.context.Queue()
        slot.result_queue = self.context.Queue()
        slot.ready = False
        slot.stopped = False
        slot.outstanding = []
        slot.started_at = time.monotonic()
        slot.last_seen = slot.started_at
        spec = WorkerSpec(
            worker_id=slot.worker_id,
            stage=self.stage,
            engine_json=self.engine.model_dump_json(),
            gpus=slot.gpus,
            model_cache_dir=str(resolve_path(Path(self.config.model_cache_dir).expanduser()).resolve()),
            log_path=str((self.work_dir / LOG_DIR / f"{self.log_name}-r{slot.index}.log").resolve()),
            flush_rows=self.config.flush_rows,
            flush_seconds=self.config.flush_seconds,
            truncate_overflow=self.truncate_overflow,
        )
        slot.process = self.context.Process(
            target=worker_main,
            args=(spec, slot.task_queue, slot.result_queue),
            name=slot.worker_id,
            daemon=False,
        )
        with foreign_interpreter(self.engine.python):
            slot.process.start()
        self.ui.log(f"réplica {slot.worker_id} iniciada nas GPUs {','.join(map(str, slot.gpus))}")

    # -- producing blocks ------------------------------------------------

    def _emit(self, items: list[Item]) -> bool:
        block = Block(block_id=next(self.block_ids), items=items)
        while not self.producer_stop.is_set():
            try:
                self.block_queue.put(block, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _produce(self) -> None:
        """Read documents shard by shard and emit full blocks, even across shards."""

        try:
            root = source_root(self.config.dataset, self.work_dir)
            buffer: list[Item] = []
            for shard_id, group in itertools.groupby(self.items, key=lambda item: item.shard_id):
                if self.producer_stop.is_set():
                    return
                pending = list(group)
                shard = self.shards[shard_id]
                documents = read_documents(shard.local_path(root), self.config.dataset, [item.row for item in pending])
                buffer.extend(
                    Item(
                        input_id=item.input_id,
                        shard_id=item.shard_id,
                        row=item.row,
                        chars=item.chars,
                        n_rows=item.n_rows,
                        attempts=item.attempts,
                        document=document,
                        primary_status=item.primary_status,
                        primary_mask=item.primary_mask,
                    )
                    for item, document in zip(pending, documents, strict=True)
                )
                while len(buffer) >= self.config.block_rows:
                    chunk, buffer = buffer[: self.config.block_rows], buffer[self.config.block_rows :]
                    if not self._emit(chunk):
                        return
            if buffer:
                self._emit(buffer)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the main loop
            self.producer_error = exc
        finally:
            self.producer_done.set()

    def _peek_block(self) -> Block | None:
        """Next block to dispatch without removing it (retries first)."""

        if self.retry_blocks:
            return self.retry_blocks[0]
        if self._staged is None:
            try:
                self._staged = self.block_queue.get_nowait()
            except queue.Empty:
                return None
        return self._staged

    def _take_block(self) -> Block:
        if self.retry_blocks:
            return self.retry_blocks.popleft()
        block, self._staged = self._staged, None
        assert block is not None
        return block

    def _finished(self) -> bool:
        return (
            self.producer_done.is_set()
            and self.block_queue.empty()
            and self._staged is None
            and not self.retry_blocks
            and not self.inflight
        )

    # -- dispatch and results -------------------------------------------

    def _outstanding_tokens(self, slot: _Slot) -> int:
        return sum(self.inflight[block_id].block.est_tokens for block_id in slot.outstanding if block_id in self.inflight)

    def _holds_suspect(self, slot: _Slot) -> bool:
        return any(self.inflight[block_id].block.depth > 0 for block_id in slot.outstanding if block_id in self.inflight)

    def _dispatch(self) -> None:
        while True:
            block = self._peek_block()
            if block is None:
                return
            usable = [slot for slot in self.slots if slot.ready and not slot.retired and slot.alive and not self._holds_suspect(slot)]
            if block.depth > 0:
                # A block that was on a crashed replica runs alone, so a new
                # crash can be attributed to it and not to its neighbours.
                candidates = [slot for slot in usable if not slot.outstanding]
            else:
                candidates = [slot for slot in usable if len(slot.outstanding) < self.config.max_outstanding_blocks]
            if not candidates:
                return
            block = self._take_block()
            slot = min(candidates, key=lambda candidate: (self._outstanding_tokens(candidate), candidate.index))
            slot.task_queue.put(("block", block.block_id, [(item.input_id, item.document) for item in block.items]))
            slot.outstanding.append(block.block_id)
            self.inflight[block.block_id] = _InFlight(block=block, slot=slot.index, remaining={item.input_id for item in block.items})

    def _drain(self, timeout: float) -> None:
        """Handle messages from every replica's queue, waiting up to ``timeout`` for the first one."""

        deadline = time.monotonic() + timeout
        while True:
            handled = sum(self._drain_slot(slot) for slot in self.slots)
            if handled or time.monotonic() >= deadline:
                return
            time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))

    def _drain_slot(self, slot: _Slot, limit: int = 1000) -> int:
        if slot.result_queue is None:
            return 0
        if not slot.alive and slot.process is not None:
            return self._drain_dead(slot)
        handled = 0
        for _ in range(limit):
            try:
                message = slot.result_queue.get_nowait()
            except queue.Empty:
                break
            self._handle(message)
            handled += 1
        return handled

    def _drain_dead(self, slot: _Slot) -> int:
        """Read what a dead replica left in its queue, then drop the queue.

        A message the crash cut short would block a read forever (the pipe
        never reaches end of file), so the read runs on a helper thread with a
        time limit; whatever arrived complete is still recorded.
        """

        source = slot.result_queue
        slot.result_queue = None
        messages: queue.SimpleQueue[Any] = queue.SimpleQueue()

        def read() -> None:
            while True:
                try:
                    messages.put(source.get(timeout=0.2))
                except Exception:  # noqa: BLE001 - empty, closed or truncated: nothing more to read
                    return

        reader = threading.Thread(target=read, name=f"drain-{slot.worker_id}", daemon=True)
        reader.start()
        reader.join(timeout=5.0)
        _discard_queue(source)
        handled = 0
        while True:
            try:
                message = messages.get_nowait()
            except queue.Empty:
                return handled
            self._handle(message)
            handled += 1

    def _slot_by_worker(self, worker_id: str) -> _Slot | None:
        for slot in self.slots:
            if slot.worker_id == worker_id:
                return slot
        return None

    def _handle(self, message: tuple[Any, ...]) -> None:
        kind, worker_id = message[0], message[1]
        slot = self._slot_by_worker(worker_id)
        if slot is None:
            return
        slot.last_seen = time.monotonic()
        if kind == "ready":
            slot.ready = True
            slot.load_failures = 0
            slot.info = dict(message[2])
            self.ui.log(f"réplica {worker_id} pronta ({slot.info.get('load_seconds', 0)} s de carga)")
            if self.persist:
                self.state.add_event("worker_ready", {"stage": self.stage, "worker": worker_id, **slot.info})
        elif kind == "results":
            self._record(slot, int(message[2]), message[3])
        elif kind == "block_done":
            block_id = int(message[2])
            entry = self.inflight.get(block_id)
            if entry is not None and not entry.remaining:
                del self.inflight[block_id]
            if block_id in slot.outstanding:
                slot.outstanding.remove(block_id)
        elif kind == "metrics":
            slot.metrics = dict(message[2])
        elif kind == "error":
            self.ui.log(f"réplica {worker_id} falhou: {message[2]}")
            if self.persist:
                self.state.add_event("worker_error", {"stage": self.stage, "worker": worker_id, "error": message[2], "traceback": message[3][-4000:]})
        elif kind == "stopped":
            slot.stopped = True

    def _record(self, slot: _Slot, block_id: int, items: list[dict[str, Any]]) -> None:
        entry = self.inflight.get(block_id)
        if entry is None:
            return
        by_id = {item.input_id: item for item in entry.block.items}
        for payload in items:
            input_id = int(payload["input_id"])
            if input_id not in entry.remaining:
                continue
            entry.remaining.discard(input_id)
            item = by_id[input_id]
            status = str(payload["status"])
            error = payload.get("error")
            if self.stage == "review" and status == "long":
                status = "error"
                error = f"exceeds_review_context: {payload.get('prompt_tokens')} > {payload.get('budget')}"
            record = ResultRecord(
                input_id=input_id,
                status=status,
                mask=payload.get("mask"),
                raw=payload.get("raw"),
                prompt_tokens=payload.get("prompt_tokens"),
                budget=payload.get("budget"),
                error=error,
                worker=slot.worker_id,
                truncated=bool(payload.get("truncated")),
            )
            self._account(item, record)
            self.pending_records.append(record)
            if record.status == "error" and item.attempts + 1 < self.config.max_attempts:
                # Technical errors are retried within the run, up to max_attempts.
                item.attempts += 1
                self.retry_blocks.append(Block(next(self.block_ids), [item]))
            if self.stage == "review" and record.status == "ok" and record.mask is not None:
                self.pending_audit.extend(audit_decisions(input_id, item.primary_mask if item.primary_status == "ok" else None, record.mask))
            if self.on_result is not None:
                self.on_result(item, record)
        slot.done += len(items)
        slot.rate.add(len(items))
        if not entry.remaining:
            self.inflight.pop(block_id, None)
            if block_id in slot.outstanding:
                slot.outstanding.remove(block_id)

    def _account(self, item: Item, record: ResultRecord) -> None:
        self.rate.add(1)
        if record.status == "error":
            if item.attempts + 1 >= self.config.max_attempts:
                self.counters["errors"] += 1
                self.counters["error_rows"] += item.n_rows
            return
        self.counters["completed"] += 1
        self.counters["completed_rows"] += item.n_rows
        if record.status == "long":
            self.counters["long"] += 1
            self.counters["long_rows"] += item.n_rows
            self.counters["review_rows"] += item.n_rows
        elif self.stage == "primary" and record.mask is not None and "2" in record.mask:
            self.counters["review_rows"] += item.n_rows
        elif self.stage == "review" and item.primary_status == "long":
            self.counters["long_rows"] += item.n_rows

    def _write(self, force: bool) -> None:
        if not self.persist:
            self.pending_records.clear()
            self.pending_audit.clear()
            return
        due = time.monotonic() - self.last_write >= self.config.flush_seconds
        if not force and not due and len(self.pending_records) < 1024:
            return
        if self.pending_records:
            self.state.write_results(self.fp_id, self.pending_records)
            self.pending_records = []
        if self.pending_audit:
            self.state.write_audit(self.fp_id, self.primary_fp_id, self.pending_audit)
            self.pending_audit = []
        self.last_write = time.monotonic()

    # -- failures ----------------------------------------------------------

    def _check_workers(self) -> None:
        now = time.monotonic()
        for slot in self.slots:
            if slot.retired or slot.process is None:
                continue
            if not slot.alive:
                if slot.stopped:
                    continue
                # Record whatever the replica sent before dying, so finished
                # items are not dispatched (and written) a second time.
                for _ in range(20):
                    before = len(self.pending_records)
                    self._drain(timeout=0.1)
                    if len(self.pending_records) == before:
                        break
                # Engine processes left behind would hold the GPUs the
                # replacement is about to load on.
                self._terminate(slot)
                self._on_crash(slot, f"processo terminou com código {slot.process.exitcode}")
                continue
            waited = now - slot.last_seen
            if not slot.ready and now - slot.started_at > self.ready_timeout:
                self._terminate(slot)
                self._on_crash(slot, "tempo esgotado ao carregar o modelo")
            elif slot.ready and slot.outstanding and waited > self.stall_seconds:
                self._terminate(slot)
                self._on_crash(slot, f"sem resposta há {int(waited)} s")

    def _on_crash(self, slot: _Slot, reason: str) -> None:
        self.ui.log(f"réplica {slot.worker_id} caiu: {reason}")
        if self.persist:
            self.state.add_event("worker_crash", {"stage": self.stage, "worker": slot.worker_id, "reason": reason, "outstanding": len(slot.outstanding)})
        entries = [self.inflight.pop(block_id) for block_id in list(slot.outstanding) if block_id in self.inflight]
        unfinished = [(entry, [item for item in entry.block.items if item.input_id in entry.remaining]) for entry in entries]
        unfinished = [(entry, items) for entry, items in unfinished if items]
        alone = len(unfinished) == 1 and sum(len(items) for _entry, items in unfinished) == 1
        for entry, remaining in unfinished:
            if alone and entry.block.depth > 0:
                # The item ran alone on the replica and brought it down: charge it.
                item = remaining[0]
                record = ResultRecord(input_id=item.input_id, status="error", error=f"worker_crash: {reason}", worker=slot.worker_id)
                self._account(item, record)
                self.pending_records.append(record)
                if item.attempts + 1 < self.config.max_attempts:
                    item.attempts += 1
                    self.retry_blocks.appendleft(Block(next(self.block_ids), [item], depth=entry.block.depth + 1))
                continue
            # Unfinished items go back in smaller blocks that run alone, so a
            # document that brings the replica down is isolated without
            # charging an attempt to the others.
            for part in reversed(_split(remaining, 4)):
                self.retry_blocks.appendleft(Block(next(self.block_ids), part, depth=entry.block.depth + 1))
        slot.outstanding = []
        if not slot.ready:
            slot.load_failures += 1
        slot.ready = False
        if slot.load_failures >= 2:
            # Failing twice before becoming ready (e.g. out of memory while
            # building the KV cache) will not fix itself by reloading.
            slot.retired = True
            self.ui.log(f"réplica {slot.worker_id} desativada: o modelo não carregou duas vezes seguidas")
            return
        if slot.restarts >= self.config.max_worker_restarts:
            slot.retired = True
            self.ui.log(f"réplica {slot.worker_id} desativada após {slot.restarts} reinícios")
            return
        slot.restarts += 1
        self._spawn(slot)

    def _terminate(self, slot: _Slot) -> None:
        if slot.process is not None:
            terminate_group(slot.process)
            if slot.result_queue is not None:
                self._drain_dead(slot)
        _discard_queue(slot.task_queue)
        slot.task_queue = None

    def _shutdown(self, graceful: bool) -> None:
        for slot in self.slots:
            if slot.alive and slot.task_queue is not None:
                slot.task_queue.put(("stop",))
        if not graceful:
            return
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if all(slot.stopped or not slot.alive for slot in self.slots):
                break
            if self.stop.forced:
                break
            self._drain(timeout=0.2)
            self._write(force=False)
            self._report(force=False)
        self._drain(timeout=0.1)

    def _kill_all(self) -> None:
        for slot in self.slots:
            if slot.process is None:
                continue
            slot.process.join(timeout=30 if slot.stopped else 1)
            # Also when the replica exited: engine processes it started may linger.
            self._terminate(slot)

    # -- progress ----------------------------------------------------------

    def _refresh_base(self, force: bool) -> None:
        if self.progress_base is None:
            return
        now = time.monotonic()
        if not force and now - self.last_base < 300:
            return
        self._write(force=True)
        self.base_counts = self.progress_base()
        self.last_base = now
        self.counters_at_base = dict(self.counters)

    def snapshot(self, *, final: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        rate = self.rate.per_second(now)
        total = len(self.items)
        done = self.counters["completed"] + self.counters["errors"]
        remaining = max(total - done, 0)
        base = self.base_counts
        delta = {key: self.counters[key] - self.counters_at_base.get(key, 0) for key in self.counters}
        if self.stage == "primary":
            finalized = base.get("finalized_rows", 0) + delta["completed_rows"] - delta["review_rows"]
            review_rows = base.get("review_rows", 0) + delta["review_rows"]
            long_rows = base.get("long_rows", 0) + delta["long_rows"]
        else:
            finalized = base.get("finalized_rows", 0) + delta["completed_rows"]
            review_rows = max(base.get("review_rows", 0) - delta["completed_rows"], 0)
            long_rows = max(base.get("long_rows", 0) - delta["long_rows"], 0)
        return {
            "stage": self.stage,
            "stage_label": STAGE_LABELS.get(self.stage, self.stage),
            "status": "finished" if final else ("stopping" if self.stop.requested else "running"),
            "model": self.engine.model,
            "engine": self.engine.name,
            "stage_total": total,
            "stage_done": done,
            "target_rows": base.get("target_rows", 0),
            "finalized_rows": finalized,
            "review_rows": review_rows,
            "long_rows": long_rows,
            "error_rows": base.get("error_rows", 0) + delta["error_rows"],
            "stage_errors": self.counters["errors"],
            "stage_long": self.counters["long"],
            "docs_per_second": rate,
            "eta_seconds": (remaining / rate) if rate > 0 else None,
            "elapsed_seconds": now - self.started,
            "started_at": self.started_wall,
            "updated_at": time.time(),
            "pid": os.getpid(),
            **({"stop_reason": self.stop.reason, "stop_forced": self.stop.forced} if self.stop.requested else {}),
            "workers": [
                {
                    "worker": slot.worker_id,
                    "gpus": list(slot.gpus),
                    "ready": slot.ready,
                    "alive": slot.alive,
                    "retired": slot.retired,
                    "restarts": slot.restarts,
                    "done": slot.done,
                    "docs_per_second": slot.rate.per_second(now),
                    "outstanding_blocks": len(slot.outstanding),
                    "metrics": slot.metrics,
                }
                for slot in self.slots
            ],
        }

    def _report(self, force: bool, final: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last_ui < 0.5:
            return
        self.last_ui = now
        self._refresh_base(force=False)
        snapshot = self.snapshot(final=final)
        self.ui.update(snapshot)
        if self.persist and (force or int(now) % 2 == 0):
            self.state.write_progress(snapshot)

    def _summary(self, *, interrupted: bool) -> StageSummary:
        elapsed = time.monotonic() - self.started
        return StageSummary(
            stage=self.stage,
            items=len(self.items),
            completed=self.counters["completed"],
            errors=self.counters["errors"],
            long=self.counters["long"],
            interrupted=interrupted,
            elapsed_seconds=elapsed,
            docs_per_second=(self.counters["completed"] / elapsed) if elapsed > 0 else 0.0,
            workers=self.snapshot()["workers"] if self.slots else [],
        )


# -- stages ----------------------------------------------------------------


def prepare(
    work_dir: Path,
    config: LabelerConfig,
    state: RunState,
    *,
    ui: RunUI,
    token: str | None = None,
) -> list[ShardInfo]:
    """Download and verify shards, then map every labeled row to its input.

    On a resumed run the registered shards are reused without contacting the
    Hub; files whose size or modification time changed are hashed again and
    must still match the recorded sha256.
    """

    root = source_root(config.dataset, work_dir)
    stored = state.shards()
    verified: dict[str, list[int]] = state.get_meta("verified_files", {}) or {}

    def stamp(shard: ShardInfo) -> list[int] | None:
        path = shard.local_path(root)
        if not path.exists():
            return None
        info = path.stat()
        return [info.st_size, info.st_mtime_ns]

    if stored and all(stamp(shard) is not None for shard in stored):
        changed = [shard for shard in stored if verified.get(shard.path) != stamp(shard)]
        if changed:
            ui.log(f"conferindo sha256 de {len(changed)} arquivos alterados")
            from dataset_task_labeler.source import sha256_file

            for shard in changed:
                actual = sha256_file(shard.local_path(root))
                if actual != shard.sha256:
                    raise RuntimeError(f"{shard.path} changed since it was verified ({actual} != {shard.sha256})")
        shards = stored
    else:
        shards = ensure_source(config.dataset, work_dir, token=token, workers=config.scan_workers, log=ui.log)
        state.register_shards(shards)
    state.set_meta("verified_files", {shard.path: stamp(shard) for shard in shards})
    label_split = config.dataset.label_splits[0]
    pending = state.unscanned(label_split)
    if pending:
        ui.log(f"indexando {len(pending)} arquivos de {label_split} (hash da entrada de cada linha)")
        stats = state.store_scans(
            {shard.shard_id: shard for shard in shards},
            scan_shards(pending, source_root(config.dataset, work_dir), config.dataset, workers=config.scan_workers),
        )
        state.add_event("scan", stats)
    summary = state.scan_summary(label_split)
    state.set_meta("scan_summary", summary)
    state.set_meta("prepared_at", time.time())
    return shards


def ensure_models(config: LabelerConfig, engines: Sequence[EngineConfig], *, ui: RunUI) -> None:
    """Make pinned model snapshots available offline before replicas start."""

    from huggingface_hub import snapshot_download

    cache = str(resolve_path(Path(config.model_cache_dir).expanduser()).resolve())
    seen: set[tuple[str, str | None]] = set()
    for engine in engines:
        if engine.backend != "vllm" or (engine.model, engine.revision) in seen:
            continue
        seen.add((engine.model, engine.revision))
        try:
            snapshot_download(engine.model, revision=engine.revision, cache_dir=cache, local_files_only=True)
        except Exception:  # noqa: BLE001 - not cached yet
            ui.log(f"baixando {engine.model}@{(engine.revision or 'main')[:12]}")
            snapshot_download(engine.model, revision=engine.revision, cache_dir=cache)


def train_limit(state: RunState, config: LabelerConfig, max_rows: int | None) -> int:
    total = sum(shard.num_rows for shard in state.shards(config.dataset.label_splits[0]))
    return total if max_rows is None else min(max_rows, total)


def apply_pool_scope(state: RunState, pool_path: Path, size: int | None) -> dict[str, Any]:
    """Restrict labeling to the first ``size`` inputs of a selection pool (all of them by default).

    The scope is stored in the run and applies to later runs and the export.
    It may grow along the same pool (a longer prefix) but not change pools.
    """

    import pyarrow.parquet as pq

    from dataset_task_labeler.source import sha256_file

    table = pq.read_table(pool_path, columns=["rank", "input_id"]).sort_by("rank")
    if size is not None:
        table = table.slice(0, size)
    ranks, input_ids = table["rank"].to_pylist(), table["input_id"].to_pylist()
    if len(set(input_ids)) != len(input_ids):
        raise ValueError(f"{pool_path} repeats inputs")
    known = sum(
        int(state.connection.execute(f"SELECT COUNT(*) FROM inputs WHERE input_id IN ({','.join('?' * len(chunk))})", chunk).fetchone()[0])
        for chunk in (input_ids[start : start + 900] for start in range(0, len(input_ids), 900))
    )
    if known != len(input_ids):
        raise ValueError(f"{pool_path} names {len(input_ids) - known} inputs this run does not have")
    digest = sha256_file(Path(pool_path))
    current = state.get_meta("scope")
    if current:
        if current.get("sha256") != digest:
            raise ValueError("this run is already scoped to another pool; use a new --work-dir")
        if current.get("size", 0) > len(input_ids):
            raise ValueError(f"the pool scope can grow but not shrink (now {current['size']} inputs)")
    info = {"kind": "pool", "path": str(Path(pool_path).resolve()), "sha256": digest, "size": len(input_ids), "set_at": time.time()}
    state.set_scope(list(zip(input_ids, ranks, strict=True)), info)
    state.add_event("scope_set", info)
    return info


@dataclass
class RunOutcome:
    status: str
    limit_rows: int
    stages: list[StageSummary]
    counts: dict[str, int]


def run_labeling(
    work_dir: Path,
    config: LabelerConfig,
    *,
    max_rows: int | None = None,
    retry_errors: bool = False,
    ui: RunUI | None = None,
    stop: StopFlag | None = None,
    token: str | None = None,
    stages: Sequence[str] = ("primary", "review"),
    stall_seconds: float = 900.0,
    pool_path: Path | None = None,
    pool_size: int | None = None,
) -> RunOutcome:
    ui = ui or NullUI()
    stop = stop or StopFlag()
    summaries: list[StageSummary] = []
    with RunLock(work_dir), RunState.open(work_dir) as state, SignalGuard(stop):
        shards = prepare(work_dir, config, state, ui=ui, token=token)
        shard_map = {shard.shard_id: shard for shard in shards}
        if pool_path is not None:
            if max_rows is not None:
                raise ValueError("--max-rows and --pool are mutually exclusive")
            apply_pool_scope(state, pool_path, pool_size)
        scoped = state.scope_size() > 0
        if scoped and max_rows is not None:
            raise ValueError("this run is scoped to a selection pool; --max-rows does not apply")
        if scoped:
            scope = state.get_meta("scope") or {}
            ui.log(f"alcance: pool de seleção com {state.scope_size()} entradas ({scope.get('path')})")
        limit = train_limit(state, config, max_rows)
        fingerprints = config.fingerprints()
        primary_fp = state.fingerprint_id("primary", fingerprints["primary"], config.primary.model_dump(mode="json"))
        review_fp = state.fingerprint_id("review", fingerprints["review"], config.review.model_dump(mode="json"))
        if retry_errors:
            reset = state.reset_errors([primary_fp, review_fp])
            ui.log(f"{reset} entradas com erro liberadas para nova tentativa")
        state.set_meta("fingerprints", fingerprints)
        state.add_event("run_started", {"max_rows": max_rows, "limit_rows": limit, "scope_inputs": state.scope_size(), "pid": os.getpid()})

        def base() -> dict[str, int]:
            return state.scope_counts(primary_fp, review_fp, limit_global=limit, max_attempts=config.max_attempts, scoped=scoped)

        if "primary" in stages and not stop.requested:
            items = state.pending_primary(
                primary_fp, limit_global=limit, max_attempts=config.max_attempts, budget=config.primary.prompt_budget, scoped=scoped
            )
            ui.log(f"etapa primária: {len(items)} entradas pendentes ({config.primary.name})")
            if items:
                ensure_models(config, [config.primary], ui=ui)
            summaries.append(
                Coordinator(
                    work_dir=work_dir,
                    config=config,
                    state=state,
                    stage="primary",
                    engine=config.primary,
                    fp_id=primary_fp,
                    items=items,
                    shards=shard_map,
                    ui=ui,
                    stop=stop,
                    progress_base=base,
                    stall_seconds=stall_seconds,
                ).run()
            )
        primary_open = state.pending_primary(
            primary_fp, limit_global=limit, max_attempts=config.max_attempts, budget=config.primary.prompt_budget, scoped=scoped
        )
        if "review" in stages and not stop.requested:
            items = state.pending_review(primary_fp, review_fp, limit_global=limit, max_attempts=config.max_attempts, scoped=scoped)
            ui.log(f"etapa de revisão: {len(items)} entradas (incertas ou longas) com {config.review.name}")
            if items:
                ensure_models(config, [config.review], ui=ui)
            summaries.append(
                Coordinator(
                    work_dir=work_dir,
                    config=config,
                    state=state,
                    stage="review",
                    engine=config.review,
                    fp_id=review_fp,
                    items=items,
                    shards=shard_map,
                    ui=ui,
                    stop=stop,
                    primary_fp_id=primary_fp,
                    progress_base=base,
                    stall_seconds=stall_seconds,
                ).run()
            )
        counts = base()
        review_open = state.pending_review(primary_fp, review_fp, limit_global=limit, max_attempts=config.max_attempts, scoped=scoped)
        if stop.requested:
            status = "interrupted"
            ui.log(f"execução interrompida: motivo={stop.reason or 'unknown'}; parada forçada={stop.forced}")
        elif counts["error_rows"]:
            status = "completed_with_errors"
        elif primary_open or review_open or counts["finalized_rows"] < counts["target_rows"]:
            status = "partial"
        else:
            status = "completed"
        final = {
            "stage": "done",
            "stage_label": "concluída" if status == "completed" else status,
            "status": status,
            "limit_rows": limit,
            "target_rows": counts["target_rows"],
            "finalized_rows": counts["finalized_rows"],
            "review_rows": counts["review_rows"],
            "long_rows": counts["long_rows"],
            "error_rows": counts["error_rows"],
            "updated_at": time.time(),
            "pid": os.getpid(),
            **({"stop_reason": stop.reason, "stop_forced": stop.forced} if stop.requested else {}),
        }
        state.write_progress(final)
        ui.update(final)
        state.add_event(
            "run_finished",
            {"status": status, **counts, **({"stop_reason": stop.reason, "stop_forced": stop.forced} if stop.requested else {})},
        )
        return RunOutcome(status=status, limit_rows=limit, stages=summaries, counts=counts)
