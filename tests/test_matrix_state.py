from __future__ import annotations

from sft_dataset_creator.models import PlannedSlot
from sft_dataset_creator.state import RunState


def _slot(slot_id: str, task: str, ordinal: int) -> PlannedSlot:
    return PlannedSlot(
        id=slot_id,
        document_id="doc-1",
        task=task,
        difficulty="medium",
        ordinal=ordinal,
    )


def test_skipped_slot_is_terminal_and_records_backend(tmp_path) -> None:
    with RunState(tmp_path / "run.db") as state:
        state.insert_slots([_slot("slot-1", "closed_qa", 1)])

        state.record_skip(
            slot_id="slot-1",
            attempt=1,
            document_id="doc-1",
            reason="insufficient_source_support",
            request_id="slot-1-a1",
            backend="vllm_local",
            model="google/gemma-4",
        )

        assert state.pending_slots(max_attempts=3) == []
        assert state.progress_counts(3) == {
            "target": 1,
            "accepted": 0,
            "skipped": 1,
            "pending": 0,
            "attempted": 1,
            "rejected": 0,
            "reviewed": 0,
            "errors": 0,
            "generated": 0,
            "attempted_calls": 1,
            "completed_calls": 1,
            "speculative": 0,
            "llm_judged": 0,
            "exhausted": 0,
            "finalized": 1,
        }
        assert state.skip_counts() == (
            {"closed_qa": 1},
            {"insufficient_source_support": 1},
        )
        attempt = state.connection.execute(
            "SELECT status, backend, model, skip_reason FROM attempts"
        ).fetchone()
        assert dict(attempt) == {
            "status": "skipped",
            "backend": "vllm_local",
            "model": "google/gemma-4",
            "skip_reason": "insufficient_source_support",
        }


def test_skipped_and_exhausted_are_not_pending_on_resume(tmp_path) -> None:
    with RunState(tmp_path / "run.db") as state:
        state.insert_slots(
            [
                _slot("slot-1", "closed_qa", 1),
                _slot("slot-2", "summarization", 2),
                _slot("slot-3", "classification", 3),
            ]
        )
        state.record_skip(
            slot_id="slot-1",
            attempt=1,
            document_id="doc-1",
            reason="insufficient_source_support",
            backend="fake",
            model="fake",
        )
        state.record_attempt(
            None,
            slot_id="slot-2",
            attempt=2,
            document_id="doc-1",
            error="forced error",
            backend="fake",
            model="fake",
        )

        pending = state.pending_slots(max_attempts=2)
        assert [(slot.id, attempt) for slot, attempt in pending] == [("slot-3", 1)]
        counts = state.progress_counts(2)
        assert counts["skipped"] == 1
        assert counts["exhausted"] == 1
        assert counts["pending"] == 1
        assert state.deficits() == {
            "summarization:medium": 1,
            "classification:medium": 1,
        }


def test_record_skip_is_idempotent_for_same_attempt(tmp_path) -> None:
    with RunState(tmp_path / "run.db") as state:
        state.insert_slots([_slot("slot-1", "closed_qa", 1)])
        for _ in range(2):
            state.record_skip(
                slot_id="slot-1",
                attempt=1,
                document_id="doc-1",
                reason="insufficient_source_support",
                backend="fake",
                model="fake",
            )

        assert state.connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 1
        assert state.counts()["skipped"] == 1
        assert state.pending_slots(3) == []


def test_attempt_reservation_is_durable_and_recovery_never_replays_request_id(
    tmp_path,
) -> None:
    with RunState(tmp_path / "run.db") as state:
        state.insert_slots([_slot("slot-1", "closed_qa", 1)])

        assert state.reserve_attempt(
            slot_id="slot-1",
            attempt=1,
            document_id="doc-1",
            request_id="slot-1-a1",
            backend="vllm_local",
            model="google/gemma-4",
        )
        assert not state.reserve_attempt(
            slot_id="slot-1",
            attempt=1,
            document_id="doc-1",
            request_id="slot-1-a1",
            backend="vllm_local",
            model="google/gemma-4",
        )
        assert state.mark_attempt_inflight(
            "slot-1-a1",
            request_json='{"request_id":"slot-1-a1"}',
        )
        assert not state.mark_attempt_inflight("slot-1-a1")
        assert state.mark_attempts_dispatched(["slot-1-a1"]) == set()

        row = state.connection.execute(
            "SELECT status, request_id, request_json, backend, model, dispatched, "
            "backend_result_received FROM attempts"
        ).fetchone()
        assert dict(row) == {
            "status": "inflight",
            "request_id": "slot-1-a1",
            "request_json": '{"request_id":"slot-1-a1"}',
            "backend": "vllm_local",
            "model": "google/gemma-4",
            "dispatched": 1,
            "backend_result_received": 0,
        }
        assert state.connection.execute(
            "SELECT attempt_count FROM slots WHERE id = 'slot-1'"
        ).fetchone()[0] == 1

        assert state.recover_inflight_attempts() == 1
        assert state.recover_inflight_attempts() == 0
        recovered = state.connection.execute(
            "SELECT status, error FROM attempts WHERE request_id = 'slot-1-a1'"
        ).fetchone()
        assert recovered["status"] == "error"
        assert "not replayed" in recovered["error"]
        assert [(slot.id, attempt) for slot, attempt in state.pending_slots(2)] == [
            ("slot-1", 2)
        ]

        assert state.reserve_attempt(
            slot_id="slot-1",
            attempt=2,
            document_id="doc-1",
            request_id="slot-1-a2",
            backend="vllm_local",
            model="google/gemma-4",
        )
        assert state.recover_inflight_attempts() == 1
        assert state.pending_slots(2) == []
        assert state.counts()["attempted"] == 2
        assert state.counts()["attempted_calls"] == 1


def test_assigned_counts_skip_legacy_judge_scan_after_resume(tmp_path) -> None:
    database = tmp_path / "run.db"
    with RunState(database) as state:
        state.insert_slots([_slot("slot-1", "closed_qa", 1)])
        state.record_attempt(
            None, slot_id="slot-1", attempt=1, document_id="doc-1",
            backend="fake", model="fake", error="test",
        )
        state.set_metadata("plan", {"recipe": "assigned-v1"})
    with RunState(database, read_only=True) as resumed:
        statements = []
        resumed.connection.set_trace_callback(statements.append)
        counts = resumed.progress_counts(3)
        assert counts["target"] == counts["attempted"] == counts["errors"] == 1
        assert counts["llm_judged"] == 0
        assert not any("selected_for_llm" in statement for statement in statements)


def test_legacy_counts_preserve_recorded_judge_coverage(tmp_path) -> None:
    with RunState(tmp_path / "legacy.db") as state:
        state.insert_slots([_slot("slot-1", "closed_qa", 1)])
        state.record_attempt(
            None, slot_id="slot-1", attempt=1, document_id="doc-1",
            backend="fake", model="fake", error="test",
        )
        with state.connection:
            state.connection.execute(
                "UPDATE attempts SET evaluation_json = ?",
                ('{"selected_for_llm":true}',),
            )
        for legacy_plan in ({}, {"recipe": "legacy-v3"}):
            state.set_metadata("plan", legacy_plan)
            assert state.counts()["llm_judged"] == 1
