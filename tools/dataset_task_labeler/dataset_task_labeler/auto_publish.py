"""Wait for a complete labeling run, then export and publish its one split."""

from __future__ import annotations

import contextlib
import fcntl
import json
import signal
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from dataset_task_labeler.config import LabelerConfig, load_config
from dataset_task_labeler.export import export_dataset
from dataset_task_labeler.publish import read_token
from dataset_task_labeler.state import DATABASE_NAME, RunLock, RunState


STATUS_FILE = "auto-publish.json"
LOCK_FILE = "auto-publish.lock"
PUBLICATION_RETRY_SECONDS = 60.0


class AutoPublishError(RuntimeError):
    pass


@contextlib.contextmanager
def watcher_lock(work_dir: Path) -> Iterator[None]:
    """Only one watcher may publish a run; the coordinator keeps its own lock."""

    with (work_dir / LOCK_FILE).open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AutoPublishError("another publication watcher already owns this work directory") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _identity(config: LabelerConfig) -> dict[str, Any]:
    # Throughput settings may change without changing the produced labels.
    return {
        "dataset": config.dataset.model_dump(mode="json"),
        "column": config.output_column,
        "fingerprints": config.fingerprints(),
    }


def _current_config(work_dir: Path, identity: dict[str, Any]) -> LabelerConfig:
    config = load_config(work_dir)
    if _identity(config) != identity:
        raise AutoPublishError("dataset, split, models, prompt or taxonomy changed after the watcher started")
    return config


def publication_readiness(work_dir: Path, config: LabelerConfig, split: str) -> dict[str, Any]:
    """Inspect the full split, rather than trusting a completed limited smoke."""

    expected = config.dataset.expected_rows.get(split)
    if config.dataset.label_splits != (split,):
        raise AutoPublishError("automatic publication requires exactly the requested label split")
    if expected is None or expected <= 0:
        raise AutoPublishError("automatic publication requires a positive expected_rows for the split")
    waiting: dict[str, Any] = {"ready": False, "expected_rows": expected}
    if not (work_dir / DATABASE_NAME).exists():
        return {**waiting, "reason": "labeling has not created its database yet"}

    with RunState.open(work_dir, read_only=True) as state:
        fingerprints = config.fingerprints()
        stored = state.get_meta("fingerprints")
        if stored is not None and stored != fingerprints:
            raise AutoPublishError("database fingerprints do not match the configured labels")
        if state.scope_size():
            raise AutoPublishError("automatic split publication does not accept a restricted selection pool")
        shards = state.shards(split)
        if not shards:
            return {**waiting, "reason": "split has not been prepared yet"}
        if sum(shard.num_rows for shard in shards) != expected:
            raise AutoPublishError("prepared split row count differs from expected_rows")
        progress = state.read_progress() or {}
        waiting["labeling_status"] = progress.get("status")
        if progress.get("status") != "completed":
            return {**waiting, "reason": "waiting for labeling to complete"}
        if progress.get("target_rows") != expected or progress.get("finalized_rows") != expected:
            return {**waiting, "reason": "completed run covers only part of the split"}
        if any(progress.get(key, 0) for key in ("error_rows", "review_rows", "long_rows")):
            return {**waiting, "reason": "labeling still has errors or pending review"}
        if stored != fingerprints:
            raise AutoPublishError("completed run has no matching database fingerprints")
        primary = state.find_fingerprint(fingerprints["primary"])
        review = state.find_fingerprint(fingerprints["review"])
        if primary is None or review is None:
            raise AutoPublishError("completed run is missing its model fingerprints")
        counts = state.scope_counts(primary, review, limit_global=expected, max_attempts=config.max_attempts)
        if (
            counts["target_rows"] != expected
            or counts["finalized_rows"] != expected
            or any(counts[key] for key in ("error_rows", "review_rows", "long_rows"))
        ):
            return {**waiting, "reason": "database results do not cover the full completed split", "counts": counts}
        if state.pending_primary(
            primary, limit_global=expected, max_attempts=config.max_attempts, budget=config.primary.prompt_budget
        ) or state.pending_review(primary, review, limit_global=expected, max_attempts=config.max_attempts):
            return {**waiting, "reason": "database still contains pending inputs", "counts": counts}
        return {"ready": True, "expected_rows": expected, "counts": counts}


@contextlib.contextmanager
def _stop_signals(stop: threading.Event) -> Iterator[None]:
    previous: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[signum] = signal.signal(signum, lambda _signum, _frame: stop.set())
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _write_status(work_dir: Path, status: dict[str, Any]) -> None:
    target = work_dir / STATUS_FILE
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps({**status, "updated_at": time.time()}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(target)


def publish_split(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Resolve the publisher only when the full run is ready."""

    from dataset_task_labeler.split_publish import publish_split as publish

    return publish(*args, **kwargs)


def _retryable_publication_error(exc: Exception) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return status in (408, 429) or 500 <= status < 600
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    with contextlib.suppress(ImportError):
        import httpx

        if isinstance(exc, httpx.TransportError):
            return True
    with contextlib.suppress(ImportError):
        import requests

        if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
            return True
    return False


def watch_and_publish(
    work_dir: Path,
    *,
    split: str,
    branch: str | None = None,
    repo_ids: tuple[str, ...] | None = None,
    interval: float = 60,
    workers: int = 6,
    once: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any] | None:
    """Publish once, only after every expected row is final and the run is unlocked.

    ``once`` performs one readiness check. It publishes if ready, otherwise
    returns ``None`` without exporting or touching the labeling state.
    """

    work_dir = Path(work_dir)
    if interval <= 0:
        raise AutoPublishError("polling interval must be positive")
    config = load_config(work_dir)
    identity = _identity(config)
    branch = branch or config.publish.staging_branch
    destinations = tuple(dict.fromkeys(repo_ids or (config.dataset.repo_id,)))
    from dataset_task_labeler.split_publish import publication_receipt_path

    for repo in destinations:
        publication_receipt_path(work_dir, split, repo)
    context = {"repo_id": config.dataset.repo_id, "repo_ids": list(destinations), "split": split, "branch": branch, "identity": identity}
    stop = threading.Event()
    publications: list[dict[str, Any]] = []
    current_target: str | None = None
    with watcher_lock(work_dir), _stop_signals(stop):
        try:
            if not read_token(config.publish.token_env):
                raise AutoPublishError(f"publication token is absent from {config.publish.token_env}")
            last_reason = None
            while not stop.is_set():
                config = _current_config(work_dir, identity)
                readiness = publication_readiness(work_dir, config, split)
                if readiness["ready"]:
                    run_lock = RunLock(work_dir)
                    try:
                        run_lock.__enter__()
                    except RuntimeError:
                        readiness = {"ready": False, "reason": "coordinator still owns the run lock"}
                    else:
                        try:
                            config = _current_config(work_dir, identity)
                            readiness = publication_readiness(work_dir, config, split)
                            if readiness["ready"]:
                                token = read_token(config.publish.token_env)
                                if not token:
                                    raise AutoPublishError("publication token is no longer available")
                                _write_status(work_dir, {**context, "status": "exporting", **readiness})
                                log(f"split {split} completo; exportando antes da publicação")
                                export_dataset(work_dir, config, workers=workers, log=log)
                                if stop.is_set():
                                    break
                                for repo in destinations:
                                    if stop.is_set():
                                        break
                                    current_target = repo
                                    _write_status(work_dir, {**context, "status": "publishing", "current_target": repo, "publications": publications, **readiness})
                                    attempts = 0
                                    while not stop.is_set():
                                        try:
                                            config = _current_config(work_dir, identity)
                                            token = read_token(config.publish.token_env)
                                            if not token:
                                                raise AutoPublishError("publication token is no longer available")
                                            report = publish_split(work_dir, config, split=split, token=token, branch=branch, repo_id=repo, log=log)
                                            break
                                        except Exception as exc:
                                            if not _retryable_publication_error(exc):
                                                raise
                                            attempts += 1
                                            _write_status(work_dir, {
                                                **context, "status": "retrying", "current_target": repo,
                                                "publications": publications, "attempts": attempts,
                                                "error_type": type(exc).__name__,
                                            })
                                            log(f"falha transitória ao publicar em {repo}; nova tentativa em {PUBLICATION_RETRY_SECONDS:g}s")
                                            stop.wait(PUBLICATION_RETRY_SECONDS)
                                    if stop.is_set():
                                        break
                                    publications.append(report)
                                    _write_status(work_dir, {**context, "status": "publishing", "current_target": repo, "publications": publications, **readiness})
                                    log(f"split {split} publicado em {repo}: {report.get('sha', '(ver recibo)')}")
                                if len(publications) != len(destinations):
                                    break
                                result = {**publications[0], "publications": publications}
                                _write_status(work_dir, {**context, "status": "published", "publication": result, "publications": publications})
                                return result
                        finally:
                            run_lock.__exit__(None, None, None)
                _write_status(work_dir, {**context, "status": "waiting", **readiness})
                if readiness.get("reason") != last_reason:
                    last_reason = readiness.get("reason")
                    log(f"aguardando publicação de {split}: {last_reason}")
                if once:
                    return None
                stop.wait(interval)
            _write_status(work_dir, {**context, "status": "stopped", "publications": publications})
            return None
        except Exception as exc:
            failure = {**context, "status": "error", "error_type": type(exc).__name__, "current_target": current_target, "publications": publications}
            if isinstance(exc, AutoPublishError):
                failure["reason"] = str(exc)
            _write_status(work_dir, failure)
            raise
