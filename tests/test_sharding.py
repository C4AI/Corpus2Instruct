"""Isolation guarantees when replicas share one run directory.

Every case here is a bug that a concurrent run actually hit: two workers
claiming the same slots, evaluating each other's candidates, or racing for the
same checkpoint file index.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from corpus2instruct.engine import Shard
from corpus2instruct.locks import RunLock
from corpus2instruct.models import PlannedSlot
from corpus2instruct.state import RunState


TASKS = ("closed_qa", "summarization", "extractive_qa")
DOCUMENTS = 9


@pytest.fixture
def populated(tmp_path: Path) -> RunState:
    """Nine documents, three tasks each, mirroring a matrix plan."""
    state = RunState(tmp_path / "run.db")
    state.record_documents(
        [
            {
                "document_id": f"doc-{index:03d}",
                "source": "local",
                "title": f"Document {index}",
                "estimated_tokens": 100,
                "stratum": [],
                "metadata": {},
                "role": "primary",
                "shard_path": "corpus-selected/documents-000000.jsonl",
                "byte_offset": 0,
                "byte_length": 10,
                "ordinal": index,
            }
            for index in range(DOCUMENTS)
        ]
    )
    ordinal = 0
    slots = []
    for index in range(DOCUMENTS):
        for task in TASKS:
            ordinal += 1
            slots.append(
                PlannedSlot(
                    id=f"slot-{ordinal:08d}",
                    document_id=f"doc-{index:03d}",
                    task=task,
                    difficulty="medium",
                    ordinal=ordinal,
                    chunk_id=None,
                )
            )
    state.insert_slots(slots)
    yield state
    state.close()


@pytest.mark.parametrize("shard_count", [1, 2, 3, 4])
def test_shards_partition_the_slots_exactly_once(populated: RunState, shard_count: int) -> None:
    seen: list[str] = []
    for index in range(shard_count):
        seen.extend(slot.id for slot, _attempt in populated.pending_slots(3, shard_index=index, shard_count=shard_count))
    assert len(seen) == len(set(seen)) == DOCUMENTS * len(TASKS)


def test_a_document_never_splits_across_shards(populated: RunState) -> None:
    """Tasks of one document must stay together or the shared prefix is lost."""
    owner: dict[str, int] = {}
    for index in range(3):
        for slot, _attempt in populated.pending_slots(3, shard_index=index, shard_count=3):
            owner.setdefault(slot.document_id, index)
            assert owner[slot.document_id] == index


def test_shard_progress_counts_only_its_own_slice(populated: RunState) -> None:
    totals = [populated.shard_progress(3, index, 3)["total"] for index in range(3)]
    assert sum(totals) == DOCUMENTS * len(TASKS)
    assert all(total == DOCUMENTS * len(TASKS) // 3 for total in totals)


def test_evaluation_batches_do_not_overlap_between_shards(populated: RunState) -> None:
    """A worker must not evaluate a candidate another worker generated."""
    for index in range(3):
        batch = list(populated.generated_candidates_batch(100, shard_index=index, shard_count=3))
        assert batch == []  # nothing generated yet, but the query must accept the shard
    with pytest.raises(ValueError):
        list(populated.generated_candidates_batch(100, shard_index=3, shard_count=3))


def test_checkpoint_indices_are_unique_under_concurrency(tmp_path: Path) -> None:
    """Reserving MAX+1 without claiming it hands two writers the same file."""
    database = tmp_path / "run.db"
    RunState(database).close()
    claimed: list[int] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def claim() -> None:
        try:
            with RunState(database) as state:
                barrier.wait(timeout=10)
                for _ in range(5):
                    claimed.append(state.reserve_checkpoint_index("canonical", "train"))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=claim) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors
    assert len(claimed) == 20
    assert len(set(claimed)) == 20


def test_released_index_leaves_no_open_shard(tmp_path: Path) -> None:
    with RunState(tmp_path / "run.db") as state:
        index = state.reserve_checkpoint_index("canonical", "train")
        state.release_checkpoint_index("canonical", "train", index)
        open_rows = state.connection.execute(
            "SELECT COUNT(*) FROM checkpoint_shards WHERE status = 'open'"
        ).fetchone()[0]
    assert open_rows == 0


def test_two_workers_on_one_shard_are_refused(tmp_path: Path) -> None:
    with RunLock(tmp_path, shard_index=0, shard_count=4):
        with pytest.raises(RuntimeError, match="already locked"):
            with RunLock(tmp_path, shard_index=0, shard_count=4):
                pass


def test_different_shards_lock_independently(tmp_path: Path) -> None:
    with RunLock(tmp_path, shard_index=0, shard_count=4):
        with RunLock(tmp_path, shard_index=1, shard_count=4):
            with RunLock(tmp_path, shard_index=2, shard_count=4):
                pass


def test_lock_is_released_for_the_next_worker(tmp_path: Path) -> None:
    with RunLock(tmp_path, shard_index=1, shard_count=2):
        pass
    with RunLock(tmp_path, shard_index=1, shard_count=2):
        pass


def test_lock_records_who_holds_it(tmp_path: Path) -> None:
    import json

    with RunLock(tmp_path, shard_index=1, shard_count=2) as lock:
        payload = json.loads(lock.path.read_text(encoding="utf-8"))
    assert payload["shard"] == "1/2"
    assert payload["host"] and payload["pid"]


@pytest.mark.parametrize(
    ("index", "count"),
    [(-1, 2), (2, 2), (0, 0), (3, 1)],
)
def test_invalid_shards_are_rejected_everywhere(tmp_path: Path, index: int, count: int) -> None:
    with pytest.raises(ValueError):
        Shard(index=index, count=count)
    with pytest.raises(ValueError):
        RunLock(tmp_path, shard_index=index, shard_count=count)


def test_shard_reads_the_scheduler_environment(monkeypatch) -> None:
    monkeypatch.delenv("SFT_SHARD_INDEX", raising=False)
    monkeypatch.delenv("SFT_SHARD_COUNT", raising=False)
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "4")
    assert Shard.from_environment() == Shard(index=2, count=4)
    # An explicit SFT_* value wins over the scheduler's.
    monkeypatch.setenv("SFT_SHARD_INDEX", "1")
    monkeypatch.setenv("SFT_SHARD_COUNT", "2")
    assert Shard.from_environment() == Shard(index=1, count=2)


def test_shard_defaults_to_the_whole_run(monkeypatch) -> None:
    for variable in ("SFT_SHARD_INDEX", "SFT_SHARD_COUNT", "SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_COUNT"):
        monkeypatch.delenv(variable, raising=False)
    shard = Shard.from_environment()
    assert shard.is_whole_run and shard.index == 0
