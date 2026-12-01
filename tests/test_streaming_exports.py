from __future__ import annotations

import json
import weakref

import pytest

from sft_dataset_creator import exporters
from sft_dataset_creator.config import OutputConfig, SplitConfig
from sft_dataset_creator.models import ChatMessage, EvaluationResult, EvidenceSpan, PlannedSlot, SFTCandidate
from sft_dataset_creator.state import RunState


@pytest.mark.parametrize("assigned", [False, True])
def test_streaming_exports_preserve_splits_order_and_nested_parquet(
    project_config, tmp_path, monkeypatch, assigned,
):
    pq = pytest.importorskip("pyarrow.parquet")
    config = project_config.model_copy(update={
        "output": OutputConfig(
            containers=["jsonl", "parquet"],
            splits=SplitConfig(train=0.5, validation=0.25, test=0.25),
        ),
    })
    root = tmp_path / "streaming"
    root.mkdir()
    with RunState(root / "run.db") as state:
        for index in range(16):
            slot = PlannedSlot(
                id=f"slot-{index}", document_id=f"doc-{index // 2}", task="closed_qa",
                difficulty="easy", ordinal=index,
            )
            state.insert_slots([slot])
            candidate = SFTCandidate(
                id=f"{slot.id}-a1", slot_id=slot.id, attempt=1, source="test",
                document_id=slot.document_id, source_title=None if index < 8 else "Título",
                task=slot.task, difficulty=slot.difficulty,
                instruction=f"Qual é o número {index}?", output=str(index),
                messages=[
                    ChatMessage(role="system", content="Responda em português."),
                    ChatMessage(role="user", content=f"Qual é o número {index}?"),
                    ChatMessage(role="assistant", content=str(index)),
                ],
                evidence=[] if assigned or index < 8 else [EvidenceSpan(
                    document_id=slot.document_id, start=0, end=1, quote="x",
                )],
                metadata={
                    "recipe": "assigned-v1", "variant": "default", "source_task_ids": [slot.task],
                } if assigned else {},
                generator="fake", model="fake",
            )
            state.record_evaluation(candidate, EvaluationResult(
                candidate_id=candidate.id, verdict="accept", evaluator="test",
            ))

    original = RunState.accepted_candidates

    def bounded_candidates(state):
        # Retaining full candidate models anywhere in the export would fail
        # before the small fixture ends, regardless of output container.
        references = []
        for candidate in original(state):
            references = [reference for reference in references if reference() is not None]
            references.append(weakref.ref(candidate))
            assert len(references) <= 3, "export retained prior conversations"
            yield candidate

    monkeypatch.setattr(RunState, "accepted_candidates", bounded_candidates)
    monkeypatch.setattr(exporters, "EXPORT_BATCH_SIZE", 2)
    exported = exporters.export_run(root, config=config)
    document_splits = {}
    for format_name in config.output.formats:
        all_ids = []
        for split, expected_documents in (("train", 4), ("validation", 2), ("test", 2)):
            path = exported / format_name / f"{split}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            assert len(rows) == expected_documents * 2
            assert [int(row["id"].split("-")[1]) for row in rows] == sorted(
                int(row["id"].split("-")[1]) for row in rows
            )
            table = pq.read_table(path.with_suffix(".parquet"))
            assert table.to_pylist() == rows
            assert pq.ParquetFile(path.with_suffix(".parquet")).num_row_groups > 1
            for row in rows:
                if assigned:
                    assert "evidence" not in row
                    assert row["source_task_ids"] == ["closed_qa"]
                assert document_splits.setdefault(row["document_id"], split) == split
                all_ids.append(row["id"])
        assert len(all_ids) == len(set(all_ids)) == 16
    info = json.loads((exported / "generation_info.json").read_text())
    assert info["examples"] == info["accepted_examples"] == 16


@pytest.mark.parametrize("late_document", ["new-document", "initial-document"])
def test_streaming_export_uses_one_snapshot_while_another_connection_accepts(
    project_config, tmp_path, monkeypatch, late_document,
):
    root = tmp_path / "concurrent-export"
    root.mkdir()
    (root / "plan.json").write_text(json.dumps({"recipe": "assigned-v1"}))
    initial = SFTCandidate(
        id="initial-a1", slot_id="initial", attempt=1, source="test",
        document_id="initial-document", task="closed_qa", difficulty="easy",
        instruction="Qual é o primeiro número natural?", output="Zero.",
        messages=[
            ChatMessage(role="system", content="Responda em português."),
            ChatMessage(role="user", content="Qual é o primeiro número natural?"),
            ChatMessage(role="assistant", content="Zero."),
        ],
        metadata={"recipe": "assigned-v1", "variant": "default", "source_task_ids": ["closed_qa"]},
        generator="fake", model="fake",
    )
    late = initial.model_copy(update={
        "id": "late-a1", "slot_id": "late", "document_id": late_document,
    })
    with RunState(root / "run.db") as writer:
        writer.insert_slots([
            PlannedSlot(
                id=candidate.slot_id, document_id=candidate.document_id,
                task=candidate.task, difficulty=candidate.difficulty, ordinal=index,
            )
            for index, candidate in enumerate((initial, late))
        ])
        writer.record_evaluation(initial, EvaluationResult(
            candidate_id=initial.id, verdict="accept", evaluator="test",
        ))
        original = exporters._split_assignments
        concurrent_accepts = []

        def accept_between_passes(*args, **kwargs):
            assignments = original(*args, **kwargs)
            # This second SQLite connection commits while the exporter holds
            # its read transaction; WAL readers must not block the writer.
            writer.record_evaluation(late, EvaluationResult(
                candidate_id=late.id, verdict="accept", evaluator="test",
            ))
            concurrent_accepts.append(writer.counts()["accepted"])
            return assignments

        monkeypatch.setattr(exporters, "_split_assignments", accept_between_passes)
        exported = exporters.export_run(root, config=project_config)
        assert concurrent_accepts == [2]
        assert writer.counts()["accepted"] == 2

    for format_name in project_config.output.formats:
        rows = [json.loads(line) for line in (
            exported / format_name / "train.jsonl"
        ).read_text().splitlines()]
        assert [row["id"] for row in rows] == [initial.id]
    info = json.loads((exported / "generation_info.json").read_text())
    assert info["examples"] == info["accepted_examples"] == 1
    assert info["diagnostics"]["variants_by_task"] == {"closed_qa": {"default": 1}}
