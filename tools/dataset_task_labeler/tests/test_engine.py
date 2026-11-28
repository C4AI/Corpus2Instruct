from __future__ import annotations

import multiprocessing
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from conftest import build_dataset, fake_config

from dataset_task_labeler.config import LabelerConfig
from dataset_task_labeler.engine import StopFlag, run_labeling, terminate_group
from dataset_task_labeler.prompts import CharTokenizer, PromptRenderer
from dataset_task_labeler.state import RunState


# Prompt overhead with the fake tokenizer, plus room for ordinary test documents
# (up to ~150 tokens) but not for the 1,800-token long document.
SHORT_CONTEXT = PromptRenderer(CharTokenizer(), "mask").overhead_tokens + 400 + 32


class StopAfter:
    """UI that requests a graceful stop once enough rows are finalized."""

    def __init__(self, stop: StopFlag, rows: int) -> None:
        self.stop = stop
        self.rows = rows
        self.messages: list[str] = []

    def log(self, message: str) -> None:
        self.messages.append(message)

    def update(self, snapshot: dict[str, Any]) -> None:
        if snapshot.get("stage") == "primary" and (snapshot.get("stage_done") or 0) >= self.rows:
            self.stop.request("test")


def _results(work_dir: Path, config: LabelerConfig) -> dict[str, list[Any]]:
    with RunState.open(work_dir, read_only=True) as state:
        fingerprints = config.fingerprints()
        output = {}
        for stage in ("primary", "review"):
            fp_id = state.find_fingerprint(fingerprints[stage])
            rows = state.connection.execute("SELECT * FROM results WHERE fp_id = ?", (fp_id,)).fetchall() if fp_id else []
            output[stage] = [dict(row) for row in rows]
        return output


def test_full_run_reviews_uncertain_rows_and_deduplicates(tmp_path: Path, config: LabelerConfig) -> None:
    work_dir = tmp_path / "work"
    outcome = run_labeling(work_dir, config)
    assert outcome.status == "completed"
    assert outcome.counts["finalized_rows"] == outcome.counts["target_rows"] == 48
    results = _results(work_dir, config)
    # Row 5 duplicates row 2: 48 rows, 47 distinct classifier inputs.
    assert len(results["primary"]) == 47
    assert all(row["attempts"] == 1 and row["status"] == "ok" for row in results["primary"])
    reviewed = {row["input_id"] for row in results["review"]}
    needing = {row["input_id"] for row in results["primary"] if row["needs_review"]}
    assert reviewed == needing and len(needing) == 2
    with RunState.open(work_dir, read_only=True) as state:
        audit = state.connection.execute("SELECT task, decision FROM audit").fetchall()
    decisions = {(row["task"], row["decision"]) for row in audit}
    assert ("definition", "excluded_uncertain") in decisions
    assert any(decision.startswith("resolved") for _task, decision in decisions)


def test_wave_then_full_run_reuses_results(tmp_path: Path, config: LabelerConfig) -> None:
    work_dir = tmp_path / "work"
    first = run_labeling(work_dir, config, max_rows=20)
    assert first.status == "completed"
    assert first.counts["target_rows"] == 20
    assert len(_results(work_dir, config)["primary"]) == 19  # row 5 duplicates row 2
    second = run_labeling(work_dir, config)
    assert second.status == "completed"
    primary = _results(work_dir, config)["primary"]
    assert len(primary) == 47
    assert all(row["attempts"] == 1 for row in primary)


def test_interrupt_and_resume_without_relabeling(tmp_path: Path, dataset_root: Path) -> None:
    config = fake_config(dataset_root, tmp_path, train_rows=48, delay=0.05, block_rows=6)
    work_dir = tmp_path / "work"
    stop = StopFlag()
    ui = StopAfter(stop, rows=10)
    interrupted = run_labeling(work_dir, config, ui=ui, stop=stop)
    assert interrupted.status == "interrupted"
    done_before = {row["input_id"] for row in _results(work_dir, config)["primary"]}
    assert 0 < len(done_before) < 47
    resumed = run_labeling(work_dir, config)
    assert resumed.status == "completed"
    primary = _results(work_dir, config)["primary"]
    assert len(primary) == 47
    assert all(row["attempts"] == 1 for row in primary)


def test_worker_crash_is_retried_on_a_new_replica(tmp_path: Path) -> None:
    root = build_dataset(tmp_path / "dataset", markers={4: "⟦crash-once⟧"})
    config = fake_config(root, tmp_path, train_rows=48)
    work_dir = tmp_path / "work"
    outcome = run_labeling(work_dir, config)
    assert outcome.status == "completed"
    primary = _results(work_dir, config)["primary"]
    assert len(primary) == 47 and all(row["status"] == "ok" for row in primary)
    with RunState.open(work_dir, read_only=True) as state:
        crashes = state.events("worker_crash")
    assert len(crashes) == 1


def test_poison_document_is_isolated_and_reported(tmp_path: Path) -> None:
    root = build_dataset(tmp_path / "dataset", markers={9: "⟦crash⟧"})
    config = fake_config(root, tmp_path, train_rows=48, max_attempts=2)
    work_dir = tmp_path / "work"
    outcome = run_labeling(work_dir, config)
    assert outcome.status == "completed_with_errors"
    assert outcome.counts["error_rows"] == 1
    primary = _results(work_dir, config)["primary"]
    errors = [row for row in primary if row["status"] == "error"]
    assert len(errors) == 1 and errors[0]["error"].startswith("worker_crash")
    assert sum(1 for row in primary if row["status"] == "ok") == 46


def test_invalid_output_has_its_own_state_and_can_be_retried(tmp_path: Path) -> None:
    root = build_dataset(tmp_path / "dataset", markers={7: "⟦invalid⟧"})
    config = fake_config(root, tmp_path, train_rows=48, max_attempts=2)
    work_dir = tmp_path / "work"
    outcome = run_labeling(work_dir, config)
    assert outcome.status == "completed_with_errors"
    errors = [row for row in _results(work_dir, config)["primary"] if row["status"] == "error"]
    assert len(errors) == 1 and errors[0]["attempts"] == 2 and errors[0]["error"].startswith("invalid_output")
    again = run_labeling(work_dir, config, retry_errors=True)
    assert again.status == "completed_with_errors"
    errors = [row for row in _results(work_dir, config)["primary"] if row["status"] == "error"]
    assert errors[0]["attempts"] == 2


def test_long_documents_go_to_the_review_model(tmp_path: Path) -> None:
    long_text = "Palavra longa repetida. " * 300
    root = build_dataset(tmp_path / "dataset", markers={6: long_text})
    config = fake_config(root, tmp_path, train_rows=48, primary_len=SHORT_CONTEXT, review_len=8192)
    work_dir = tmp_path / "work"
    outcome = run_labeling(work_dir, config)
    assert outcome.status == "completed"
    results = _results(work_dir, config)
    long_rows = [row for row in results["primary"] if row["status"] == "long"]
    assert len(long_rows) == 1
    assert long_rows[0]["input_id"] in {row["input_id"] for row in results["review"] if row["status"] == "ok"}


def test_changed_budget_reevaluates_long_documents(tmp_path: Path) -> None:
    long_text = "Palavra longa repetida. " * 300
    root = build_dataset(tmp_path / "dataset", markers={6: long_text})
    small = fake_config(root, tmp_path, train_rows=48, primary_len=SHORT_CONTEXT, review_len=8192)
    work_dir = tmp_path / "work"
    run_labeling(work_dir, small, stages=("primary",))
    assert sum(1 for row in _results(work_dir, small)["primary"] if row["status"] == "long") == 1
    larger = small.model_copy(update={"primary": small.primary.model_copy(update={"max_model_len": 8192})})
    run_labeling(work_dir, larger, stages=("primary",))
    statuses = {row["status"] for row in _results(work_dir, larger)["primary"]}
    assert statuses == {"ok"}


def test_documents_beyond_the_review_context_are_judged_truncated(tmp_path: Path) -> None:
    huge = "Texto enorme e repetido. " * 2000
    root = build_dataset(tmp_path / "dataset", markers={6: huge})
    config = fake_config(root, tmp_path, train_rows=48, primary_len=SHORT_CONTEXT, review_len=SHORT_CONTEXT + 2000)
    work_dir = tmp_path / "work"
    outcome = run_labeling(work_dir, config)
    assert outcome.status == "completed"
    review = _results(work_dir, config)["review"]
    truncated = [row for row in review if row["truncated"]]
    assert len(truncated) == 1 and truncated[0]["status"] == "ok"
    assert truncated[0]["prompt_tokens"] <= config.review.prompt_budget


def test_replica_that_never_loads_is_retired_quickly(tmp_path: Path, config: LabelerConfig) -> None:
    import pytest

    broken = config.model_copy(update={"primary": config.primary.model_copy(update={"fake": {**config.primary.fake, "fail_load": True}})})
    with pytest.raises(RuntimeError, match="all replicas failed"):
        run_labeling(tmp_path / "work", broken)
    with RunState.open(tmp_path / "work", read_only=True) as state:
        crashes = state.events("worker_crash")
    # Two replicas, each retired after two load failures.
    assert len(crashes) == 4


def _leader_with_stubborn_child(ready: Any) -> None:
    """Stand-in for a replica whose vLLM workers ignore SIGTERM (stuck in CUDA)."""
    os.setpgrp()
    child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"])
    ready.put(child.pid)
    time.sleep(600)


def _gone(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        status = Path(f"/proc/{pid}/stat")
        if status.exists() and status.read_text().split(") ")[-1].startswith("Z"):
            return True
        time.sleep(0.1)
    return False


def test_terminating_a_replica_kills_the_processes_it_leaves_behind() -> None:
    context = multiprocessing.get_context("spawn")
    ready = context.Queue()
    process = context.Process(target=_leader_with_stubborn_child, args=(ready,))
    process.start()
    child = ready.get(timeout=60)
    terminate_group(process, grace=1.0)
    assert not process.is_alive()
    assert _gone(child, timeout=10)
