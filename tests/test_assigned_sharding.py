"""Assigned-pairs runs split across Slurm array replicas (DGX port)."""

from __future__ import annotations

from pathlib import Path

from corpus2instruct import engine as engine_module
from corpus2instruct.engine import Shard, execute_plan
from corpus2instruct.planner import build_plan
from corpus2instruct.state import RunState
from tests.test_assigned import _config, _row, _write_base


def _base(tmp_path: Path) -> Path:
    rows = [
        _row(f"d{index}", ["definition", "timeline"], text=f"Documento {index}: texto de teste suficiente para gerar.")
        for index in range(6)
    ]
    return _write_base(tmp_path / "base.jsonl", rows)


def test_two_replicas_split_documents_and_finish_every_pair(tmp_path: Path) -> None:
    config = _config(tmp_path, _base(tmp_path))
    run_dir = tmp_path / "run"
    plan = build_plan(config, run_dir)
    reports = [
        execute_plan(plan, config, run_dir=run_dir, shard=Shard(index, 2), auto_export=False)
        for index in range(2)
    ]
    assert [report.status for report in reports] == ["completed", "completed"]
    assert (run_dir / "report.shard-000.json").exists()
    assert (run_dir / "report.shard-001.json").exists()
    with RunState(run_dir / "run.db") as state:
        statuses = [row[0] for row in state.connection.execute("SELECT status FROM slots")]
        attempts = state.connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
    assert statuses and "pending" not in statuses
    # Each replica worked only its own documents: together they made every
    # attempt once, and neither was left idle.
    assert all(report.attempted_calls > 0 for report in reports)
    assert sum(report.attempted_calls for report in reports) == attempts


def test_assigned_plan_sizes_the_engine_for_many_requests(tmp_path: Path) -> None:
    config = _config(tmp_path, _base(tmp_path))
    plan = build_plan(config, tmp_path / "run")
    target = engine_module._concurrency_target(plan, config)
    assert target == engine_module.ASSIGNED_CONCURRENCY_TARGET
    assert target > 1
