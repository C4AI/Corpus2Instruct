"""Main-thread costs that grow with the run (CutIA run, 02/12/2026).

The generation main thread consumes every backend result. In a 5.86M-pair run
it spent 634 ms per result scanning attempts for a request_id and about 9 s
every 15 s recomputing progress figures, and the GPUs waited on it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from corpus2instruct import engine
from corpus2instruct.progress import DATABASE_REFRESH_COST_FACTOR, ProgressReporter
from corpus2instruct.state import RunState


def test_attempt_lookup_by_request_id_uses_an_index(tmp_path):
    state = RunState(tmp_path / "run.db")
    plan = state.connection.execute(
        "EXPLAIN QUERY PLAN SELECT estimated_cost_microusd FROM attempts WHERE request_id = ?",
        ("request-1",),
    ).fetchall()
    details = " ".join(str(row[-1]) for row in plan)
    assert "idx_attempts_request_id" in details
    assert "SCAN" not in details


def test_scheduler_batch_size_override(monkeypatch):
    monkeypatch.delenv("SFT_SCHEDULER_BATCH_SIZE", raising=False)
    assert engine._runtime_scheduler_batch_size() is None
    monkeypatch.setenv("SFT_SCHEDULER_BATCH_SIZE", "16384")
    assert engine._runtime_scheduler_batch_size() == 16384
    monkeypatch.setenv("SFT_SCHEDULER_BATCH_SIZE", "0")
    with pytest.raises(ValueError):
        engine._runtime_scheduler_batch_size()


class _CountingState:
    def __init__(self) -> None:
        self.refreshes = 0

    def progress_counts(self, *_args):
        self.refreshes += 1
        return {
            "target": 10, "accepted": self.refreshes, "skipped": 0, "pending": 9, "exhausted": 0,
            "attempted": self.refreshes, "attempted_calls": self.refreshes, "rejected": 0,
            "reviewed": 0, "errors": 0, "generated": 0,
        }

    def cost_totals(self, *_args):
        return {"actual_cost_microusd": 0, "projected_cost_microusd": 0}

    def checkpoint_shards(self):
        return []

    def recent_errors(self, _limit):
        return []

    def recent_skips(self, _limit):
        return []

    def token_totals(self, *_args):
        return {}


def _reporter(tmp_path, state):
    config = SimpleNamespace(
        runtime=SimpleNamespace(checkpoint=SimpleNamespace(progress_interval_seconds=15.0)),
        target=SimpleNamespace(max_attempts_per_slot=3, max_total_attempt_multiplier=3.0),
        generation=SimpleNamespace(plugin="vllm_local"),
        planning_mode="assigned_pairs",
    )
    return ProgressReporter(tmp_path, config, state)


def test_progress_reuses_expensive_figures_until_they_are_old_enough(tmp_path, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr("corpus2instruct.progress.time.time", lambda: clock["now"])
    state = _CountingState()
    reporter = _reporter(tmp_path, state)

    reporter.write(force=True)
    assert state.refreshes == 1
    # Pretend the last refresh took 2 s: the next one waits 20 x 2 = 40 s,
    # forced writes included, while the file itself is still rewritten.
    reporter._figures_cost = 2.0
    clock["now"] += 20
    reporter.set_phase("evaluating")
    assert state.refreshes == 1
    assert reporter.path.exists()
    clock["now"] += 2.0 * DATABASE_REFRESH_COST_FACTOR
    reporter.write(force=True)
    assert state.refreshes == 2


def test_progress_refreshes_when_the_run_ends(tmp_path):
    state = _CountingState()
    reporter = _reporter(tmp_path, state)
    reporter.write(force=True)
    reporter._figures_cost = 1000.0
    reporter.set_phase("finished", status="completed")
    assert state.refreshes == 2
