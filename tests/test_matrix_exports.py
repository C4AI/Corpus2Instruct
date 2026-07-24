from __future__ import annotations

import json

from sft_dataset_creator.config import MatrixProjectConfig, MatrixTargetConfig
from sft_dataset_creator.exporters import MessagesExporter, export_run
from sft_dataset_creator.models import (
    ChatMessage,
    EvaluationResult,
    EvidenceSpan,
    PlannedSlot,
    SFTCandidate,
)
from sft_dataset_creator.state import RunState


def _candidate() -> SFTCandidate:
    return SFTCandidate(
        id="slot-1-a1",
        slot_id="slot-1",
        attempt=1,
        source="test",
        document_id="doc-1",
        source_title="Documento",
        task="closed_qa",
        difficulty="easy",
        instruction="Qual informação factual descreve o Brasil?",
        input="",
        output="Uma informação factual verificável.",
        messages=[
            ChatMessage(role="system", content="Você responde de forma objetiva."),
            ChatMessage(role="user", content="Qual informação factual descreve o Brasil?"),
            ChatMessage(role="assistant", content="Uma informação factual verificável."),
        ],
        evidence=[
            EvidenceSpan(
                document_id="doc-1",
                section_id="0",
                start=0,
                end=24,
            )
        ],
        generator="fake",
        model="fake",
    )


def test_matrix_exports_only_accepted_and_records_plan_totals(project_config, tmp_path) -> None:
    config = MatrixProjectConfig(
        name=project_config.name,
        language="pt-BR",
        source=project_config.source,
        selection=project_config.selection,
        target=MatrixTargetConfig(max_attempts_per_slot=3),
        task_names=["closed_qa", "timeline"],
        generation=project_config.generation,
        evaluation=project_config.evaluation,
        output=project_config.output,
        runtime=project_config.runtime,
        publish=project_config.publish,
    )
    run_dir = tmp_path / "matrix-export"
    run_dir.mkdir()
    (run_dir / "plan.json").write_text(
        json.dumps(
            {
                "version": "3",
                "planning_mode": "document_task_matrix",
                "task_names": ["closed_qa", "timeline"],
                "planned_pairs": 2,
            }
        ),
        encoding="utf-8",
    )
    with RunState(run_dir / "run.db") as state:
        state.insert_slots(
            [
                PlannedSlot(
                    id="slot-1",
                    document_id="doc-1",
                    task="closed_qa",
                    difficulty="easy",
                    ordinal=1,
                ),
                PlannedSlot(
                    id="slot-2",
                    document_id="doc-1",
                    task="timeline",
                    difficulty="medium",
                    ordinal=2,
                ),
            ]
        )
        candidate = _candidate()
        state.record_attempt(
            candidate,
            slot_id="slot-1",
            attempt=1,
            document_id="doc-1",
            backend="fake",
            model="fake",
        )
        state.record_evaluation(
            candidate,
            EvaluationResult(
                candidate_id=candidate.id,
                verdict="accept",
                evaluator="deterministic",
            ),
        )
        state.record_skip(
            slot_id="slot-2",
            attempt=1,
            document_id="doc-1",
            reason="insufficient_source_support",
            backend="fake",
            model="fake",
        )

    export_root = export_run(run_dir, config=config)

    for format_name in ("messages", "prompt_completion", "alpaca"):
        rows = (export_root / format_name / "train.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(rows) == 1
    messages = json.loads(
        (export_root / "messages" / "train.jsonl").read_text(encoding="utf-8")
    )["messages"]
    assert [message["role"] for message in messages] == ["system", "user", "assistant"]
    info = json.loads((export_root / "generation_info.json").read_text(encoding="utf-8"))
    assert info["task_names"] == ["closed_qa", "timeline"]
    assert info["planned_pairs"] == 2
    assert info["accepted_examples"] == 1
    assert info["skipped_pairs"] == 1
    assert info["generator_backend"] == "fake"


def test_messages_exporter_does_not_synthesize_missing_roles() -> None:
    candidate = _candidate().model_copy(
        update={"messages": _candidate().messages[1:]}
    )

    rendered = MessagesExporter().render(candidate)

    assert [message["role"] for message in rendered["messages"]] == ["user", "assistant"]
