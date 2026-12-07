from __future__ import annotations

import json

import pytest

from corpus2instruct.backends import BackendProcess
from corpus2instruct.config import (
    DistributionConfig,
    EvaluationConfig,
    GenerationConfig,
    MatrixProjectConfig,
    MatrixTargetConfig,
    PerDocumentConfig,
    SourceConfig,
    save_config,
)
from corpus2instruct.engine import execute_plan
from corpus2instruct.exporters import export_run
from corpus2instruct.models import (
    ChatMessage,
    DatasetPlan,
    Document,
    EvaluationResult,
    EvidenceSpan,
    PlannedSlot,
    RunManifest,
    SFTCandidate,
)
from corpus2instruct.planner import build_plan, load_plan
from corpus2instruct.state import RunState
from corpus2instruct.task_contracts import InapplicableTaskResult
from corpus2instruct.tasks import GenericTaskRecipe


def test_fake_backend_executes_and_resumes(project_config, tmp_path) -> None:
    run_dir = tmp_path / "run"
    plan = build_plan(project_config, run_dir)
    report = execute_plan(plan, project_config, run_dir=run_dir)
    assert report.status == "completed"
    assert report.accepted_examples == 4
    messages_path = run_dir / "exports" / "messages" / "train.jsonl"
    assert messages_path.exists()
    first_row = json.loads(messages_path.read_text(encoding="utf-8").splitlines()[0])
    assert [message["role"] for message in first_row["messages"]] == [
        "system",
        "user",
        "assistant",
    ]
    assert first_row["messages"][0]["content"].startswith("Você é um assistente")

    second = execute_plan(plan, project_config, run_dir=run_dir)
    assert second.attempted_examples == report.attempted_examples
    with RunState(run_dir / "run.db") as state:
        assert len(list(state.accepted_candidates())) == 4


def test_matrix_skip_is_terminal_and_resume_does_not_call_again(
    project_config,
    tmp_path,
    monkeypatch,
) -> None:
    config = MatrixProjectConfig(
        name=project_config.name,
        language="pt-BR",
        source=project_config.source,
        selection=project_config.selection.model_copy(
            update={"count": 1, "fraction": None, "strata": []}
        ),
        target=MatrixTargetConfig(max_attempts_per_slot=3),
        task_names=["timeline"],
        generation=project_config.generation,
        evaluation=project_config.evaluation,
        output=project_config.output,
        runtime=project_config.runtime,
        publish=project_config.publish,
    )
    monkeypatch.setattr(
        GenericTaskRecipe,
        "candidate_from_response",
        lambda self, response, **kwargs: InapplicableTaskResult(
            reason="insufficient_source_support"
        ),
    )
    run_dir = tmp_path / "matrix-skip"
    plan = build_plan(config, run_dir)

    first = execute_plan(plan, config, run_dir=run_dir)
    second = execute_plan(plan, config, run_dir=run_dir)

    assert first.status == "completed"
    assert first.planned_pairs == 1
    assert first.accepted_examples == 0
    assert first.skipped_pairs == 1
    assert first.exhausted_pairs == 0
    assert first.attempted_calls == 1
    assert first.skips_by_task == {"timeline": 1}
    assert first.skips_by_reason == {"insufficient_source_support": 1}
    assert second.attempted_calls == 1
    with RunState(run_dir / "run.db") as state:
        slot = state.connection.execute(
            "SELECT status, attempt_count, skip_reason FROM slots"
        ).fetchone()
        attempt = state.connection.execute(
            "SELECT status, backend, model, skip_reason FROM attempts"
        ).fetchone()
        assert dict(slot) == {
            "status": "skipped",
            "attempt_count": 1,
            "skip_reason": "insufficient_source_support",
        }
        assert dict(attempt) == {
            "status": "skipped",
            "backend": "fake",
            "model": "fake-generator",
            "skip_reason": "insufficient_source_support",
        }


def test_matrix_exhaustion_is_partial_and_retries_same_pair(
    project_config,
    tmp_path,
    monkeypatch,
) -> None:
    config = MatrixProjectConfig(
        name=project_config.name,
        language="pt-BR",
        source=project_config.source,
        selection=project_config.selection.model_copy(
            update={"count": 1, "fraction": None, "strata": []}
        ),
        target=MatrixTargetConfig(max_attempts_per_slot=2),
        task_names=["closed_qa"],
        generation=project_config.generation,
        evaluation=project_config.evaluation,
        output=project_config.output,
        runtime=project_config.runtime,
        publish=project_config.publish,
    )

    def reject_response(self, response, **kwargs):
        raise ValueError("forced invalid response")

    monkeypatch.setattr(GenericTaskRecipe, "candidate_from_response", reject_response)
    run_dir = tmp_path / "matrix-exhausted"
    plan = build_plan(config, run_dir)

    first = execute_plan(plan, config, run_dir=run_dir)
    second = execute_plan(plan, config, run_dir=run_dir)

    assert first.status == "partial"
    assert first.planned_pairs == 1
    assert first.accepted_examples == 0
    assert first.skipped_pairs == 0
    assert first.exhausted_pairs == 1
    assert first.attempted_calls == 2
    assert second.attempted_calls == 2
    with RunState(run_dir / "run.db") as state:
        attempts = state.connection.execute(
            "SELECT slot_id, attempt_no, document_id, backend, status "
            "FROM attempts ORDER BY attempt_no"
        ).fetchall()
        assert [
            (row["slot_id"], row["attempt_no"], row["backend"], row["status"])
            for row in attempts
        ] == [
            ("slot-00000001", 1, "fake", "error"),
            ("slot-00000001", 2, "fake", "error"),
        ]
        assert len({row["document_id"] for row in attempts}) == 1
        assert state.pending_slots(2) == []


def test_matrix_mixed_accepted_and_skipped_completes(
    project_config,
    tmp_path,
    monkeypatch,
) -> None:
    config = MatrixProjectConfig(
        name=project_config.name,
        language="pt-BR",
        source=project_config.source,
        selection=project_config.selection.model_copy(
            update={"count": 1, "fraction": None, "strata": []}
        ),
        target=MatrixTargetConfig(max_attempts_per_slot=2),
        task_names=["closed_qa", "timeline"],
        generation=project_config.generation,
        evaluation=project_config.evaluation,
        output=project_config.output,
        runtime=project_config.runtime,
        publish=project_config.publish,
    )

    def accepted_or_skipped(self, response, **kwargs):
        if self.name == "timeline":
            return InapplicableTaskResult(reason="insufficient_source_support")
        document = kwargs["document"]
        section = document.evidence_sections()[0]
        end = min(40, len(section.text))
        output = section.text[:end]
        instruction = "Qual é o fato inicial apresentado sobre o assunto?"
        return SFTCandidate(
            id=f"{kwargs['slot_id']}-a{kwargs['attempt']}",
            slot_id=kwargs["slot_id"],
            attempt=kwargs["attempt"],
            source=document.source,
            document_id=document.id,
            source_title=document.title,
            task=self.name,
            difficulty="easy",
            instruction=instruction,
            output=output,
            messages=[
                ChatMessage(role="system", content="Você responde objetivamente."),
                ChatMessage(role="user", content=instruction),
                ChatMessage(role="assistant", content=output),
            ],
            evidence=[
                EvidenceSpan(
                    document_id=document.id,
                    section_id=section.id,
                    start=0,
                    end=end,
                    quote=output,
                )
            ],
            generator=kwargs["generator"],
            model=kwargs["model"],
        )

    monkeypatch.setattr(
        GenericTaskRecipe,
        "candidate_from_response",
        accepted_or_skipped,
    )
    run_dir = tmp_path / "matrix-mixed"
    plan = build_plan(config, run_dir)

    report = execute_plan(plan, config, run_dir=run_dir)

    assert report.status == "completed"
    assert report.planned_pairs == 2
    assert report.accepted_examples == 1
    assert report.skipped_pairs == 1
    assert report.exhausted_pairs == 0
    assert report.attempted_calls == 2
    exported = (
        run_dir / "exports" / "messages" / "train.jsonl"
    ).read_text(encoding="utf-8").splitlines()
    assert len(exported) == 1
    assert [message["role"] for message in json.loads(exported[0])["messages"]] == [
        "system",
        "user",
        "assistant",
    ]


def test_matrix_continues_other_pairs_when_one_pair_exhausts(
    project_config,
    tmp_path,
    monkeypatch,
) -> None:
    config = MatrixProjectConfig(
        name=project_config.name,
        language="pt-BR",
        source=project_config.source,
        selection=project_config.selection.model_copy(
            update={"count": 1, "fraction": None, "strata": []}
        ),
        target=MatrixTargetConfig(max_attempts_per_slot=2),
        task_names=["closed_qa", "summarization"],
        generation=project_config.generation,
        evaluation=project_config.evaluation,
        output=project_config.output,
        runtime=project_config.runtime,
        publish=project_config.publish,
    )

    def one_invalid_pair(self, response, **kwargs):
        if self.name == "closed_qa":
            raise ValueError("forced invalid response")
        document = kwargs["document"]
        section = document.evidence_sections()[0]
        end = min(40, len(section.text))
        output = section.text[:end]
        instruction = "Resuma de modo objetivo o fato inicial sobre o assunto."
        return SFTCandidate(
            id=f"{kwargs['slot_id']}-a{kwargs['attempt']}",
            slot_id=kwargs["slot_id"],
            attempt=kwargs["attempt"],
            source=document.source,
            document_id=document.id,
            source_title=document.title,
            task=self.name,
            difficulty="medium",
            instruction=instruction,
            output=output,
            messages=[
                ChatMessage(role="system", content="Você produz resumos objetivos."),
                ChatMessage(role="user", content=instruction),
                ChatMessage(role="assistant", content=output),
            ],
            evidence=[
                EvidenceSpan(
                    document_id=document.id,
                    section_id=section.id,
                    start=0,
                    end=end,
                    quote=output,
                )
            ],
            generator=kwargs["generator"],
            model=kwargs["model"],
        )

    monkeypatch.setattr(
        GenericTaskRecipe,
        "candidate_from_response",
        one_invalid_pair,
    )
    run_dir = tmp_path / "matrix-continue"
    plan = build_plan(config, run_dir)

    report = execute_plan(plan, config, run_dir=run_dir)

    assert report.status == "partial"
    assert report.planned_pairs == 2
    assert report.accepted_examples == 1
    assert report.exhausted_pairs == 1
    assert report.attempted_calls == 3
    with RunState(run_dir / "run.db") as state:
        rows = state.connection.execute(
            "SELECT s.task, s.status, s.attempt_count, COUNT(a.candidate_id) calls "
            "FROM slots s LEFT JOIN attempts a ON a.slot_id = s.id "
            "GROUP BY s.id ORDER BY s.ordinal"
        ).fetchall()
        assert [tuple(row) for row in rows] == [
            ("closed_qa", "pending", 2, 2),
            ("summarization", "accepted", 1, 1),
        ]


def test_matrix_preparation_error_is_isolated_and_consumes_only_its_slot_attempts(
    project_config,
    tmp_path,
    monkeypatch,
) -> None:
    config = MatrixProjectConfig(
        name=project_config.name,
        language="pt-BR",
        source=project_config.source,
        selection=project_config.selection.model_copy(
            update={"count": 1, "fraction": None, "strata": []}
        ),
        target=MatrixTargetConfig(max_attempts_per_slot=2),
        task_names=["closed_qa", "summarization"],
        generation=project_config.generation,
        evaluation=project_config.evaluation,
        output=project_config.output,
        runtime=project_config.runtime,
        publish=project_config.publish,
    )
    original_batch = GenericTaskRecipe.build_requests
    original_single = GenericTaskRecipe.build_request

    def fail_one_task_batch(self, *args, **kwargs):
        if self.name == "closed_qa":
            raise RuntimeError("forced preparation failure")
        return original_batch(self, *args, **kwargs)

    def fail_one_task_single(self, *args, **kwargs):
        if self.name == "closed_qa":
            raise RuntimeError("forced preparation failure")
        return original_single(self, *args, **kwargs)

    monkeypatch.setattr(GenericTaskRecipe, "build_requests", fail_one_task_batch)
    monkeypatch.setattr(GenericTaskRecipe, "build_request", fail_one_task_single)
    run_dir = tmp_path / "matrix-preparation-error"
    plan = build_plan(config, run_dir)

    report = execute_plan(plan, config, run_dir=run_dir)

    assert report.status == "partial"
    assert report.planned_pairs == 2
    assert report.accepted_examples == 1
    assert report.exhausted_pairs == 1
    assert report.attempted_examples == 3
    assert report.attempted_calls == 1
    assert report.metrics["generation"]["requests"] == 1
    assert report.metrics["backend_calls"] == {
        "dispatched": 1,
        "results_received": 1,
    }
    with RunState(run_dir / "run.db") as state:
        rows = state.connection.execute(
            "SELECT s.task, a.attempt_no, a.status, a.request_id, a.error "
            "FROM attempts a JOIN slots s ON s.id = a.slot_id "
            "ORDER BY s.ordinal, a.attempt_no"
        ).fetchall()
        assert [
            (row["task"], row["attempt_no"], row["status"])
            for row in rows
        ] == [
            ("closed_qa", 1, "error"),
            ("closed_qa", 2, "error"),
            ("summarization", 1, "accept"),
        ]
        assert all(row["request_id"] for row in rows)
        assert all(
            "request preparation failed" in row["error"]
            for row in rows
            if row["task"] == "closed_qa"
        )
        dispatches = state.connection.execute(
            "SELECT s.task, SUM(a.dispatched) dispatched, "
            "SUM(a.backend_result_received) results_received "
            "FROM attempts a JOIN slots s ON s.id = a.slot_id GROUP BY s.task "
            "ORDER BY s.task"
        ).fetchall()
        assert [tuple(row) for row in dispatches] == [
            ("closed_qa", 0, 0),
            ("summarization", 1, 1),
        ]


def test_matrix_resume_consumes_inflight_attempt_without_replaying_request_id(
    project_config,
    tmp_path,
) -> None:
    config = MatrixProjectConfig(
        name=project_config.name,
        language="pt-BR",
        source=project_config.source,
        selection=project_config.selection.model_copy(
            update={"count": 1, "fraction": None, "strata": []}
        ),
        target=MatrixTargetConfig(max_attempts_per_slot=2),
        task_names=["closed_qa"],
        generation=project_config.generation,
        evaluation=project_config.evaluation,
        output=project_config.output,
        runtime=project_config.runtime,
        publish=project_config.publish,
    )
    run_dir = tmp_path / "matrix-inflight-resume"
    plan = build_plan(config, run_dir)
    with RunState(run_dir / "run.db") as state:
        slot = state.slots()[0]
        assert state.reserve_attempt(
            slot_id=slot.id,
            attempt=1,
            document_id=slot.document_id,
            request_id=f"{slot.id}-a1",
            backend=config.generation.plugin,
            model=config.generation.model,
        )
        assert state.mark_attempt_inflight(f"{slot.id}-a1")

    first = execute_plan(plan, config, run_dir=run_dir)
    second = execute_plan(plan, config, run_dir=run_dir)

    assert first.status == "completed"
    assert first.accepted_examples == 1
    assert first.attempted_calls == 2
    assert first.metrics["generation"]["requests"] == 1
    assert second.attempted_calls == 2
    with RunState(run_dir / "run.db") as state:
        attempts = state.connection.execute(
            "SELECT attempt_no, status, request_id, error FROM attempts ORDER BY attempt_no"
        ).fetchall()
        assert [(row["attempt_no"], row["status"], row["request_id"]) for row in attempts] == [
            (1, "error", "slot-00000001-a1"),
            (2, "accept", "slot-00000001-a2"),
        ]
        assert "not replayed" in attempts[0]["error"]
        recovered_events = state.connection.execute(
            "SELECT COUNT(*) FROM events WHERE kind = 'inflight_recovered'"
        ).fetchone()[0]
        assert recovered_events == 1


def test_matrix_backend_batch_failure_finalizes_inflight_and_retries_next_attempt(
    project_config,
    tmp_path,
    monkeypatch,
) -> None:
    config = MatrixProjectConfig(
        name=project_config.name,
        language="pt-BR",
        source=project_config.source,
        selection=project_config.selection.model_copy(
            update={"count": 1, "fraction": None, "strata": []}
        ),
        target=MatrixTargetConfig(max_attempts_per_slot=2),
        task_names=["closed_qa"],
        generation=project_config.generation,
        evaluation=project_config.evaluation,
        output=project_config.output,
        runtime=project_config.runtime,
        publish=project_config.publish,
    )
    original_generate_many = BackendProcess.generate_many
    calls = 0

    def fail_first_batch(self, requests):
        nonlocal calls
        calls += 1
        if calls == 1:
            # The first request reaches the backend before the transport fails.
            # With lazy preparation nothing is reserved until it is taken.
            next(iter(requests))
            raise RuntimeError("forced batch transport failure")
        yield from original_generate_many(self, requests)

    monkeypatch.setattr(BackendProcess, "generate_many", fail_first_batch)
    run_dir = tmp_path / "matrix-backend-batch-failure"
    plan = build_plan(config, run_dir)

    report = execute_plan(plan, config, run_dir=run_dir)

    assert report.status == "completed"
    assert report.accepted_examples == 1
    assert report.attempted_calls == 2
    assert report.metrics["generation"]["requests"] == 2
    with RunState(run_dir / "run.db") as state:
        attempts = state.connection.execute(
            "SELECT attempt_no, status, error FROM attempts ORDER BY attempt_no"
        ).fetchall()
        assert [(row["attempt_no"], row["status"]) for row in attempts] == [
            (1, "error"),
            (2, "accept"),
        ]
        assert "forced batch transport failure" in attempts[0]["error"]


def test_legacy_v1_plan_still_executes(project_config, tmp_path) -> None:
    config = project_config.model_copy(
        update={
            "target": project_config.target.model_copy(
                update={
                    "examples": 1,
                    "reserve_fraction": 0.0,
                    "max_attempts_per_slot": 1,
                    "max_total_attempt_multiplier": 1.0,
                }
            ),
            "composition": project_config.composition.model_copy(
                update={
                    "tasks": DistributionConfig(counts={"closed_qa": 1}),
                    "difficulties": DistributionConfig(counts={"easy": 1}),
                }
            ),
        }
    )
    run_dir = tmp_path / "legacy-v1"
    run_dir.mkdir()
    config_path = save_config(config, run_dir / "config.resolved.json")
    snapshot_path = run_dir / "corpus-selected.jsonl"
    snapshot_path.write_text(
        Document(
            id="legacy-doc",
            source="test",
            title="Legacy Doc",
            text="Legacy document contains enough grounded factual passage for a supervised test example.",
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    plan = DatasetPlan(
        version="1",
        project_name=config.name,
        run_id="legacy-v1",
        config_hash=config.config_hash,
        seed=config.selection.seed,
        corpus_snapshot=str(snapshot_path),
        reserve_document_ids=[],
        slots=[
            PlannedSlot(
                id="slot-00000001",
                document_id="legacy-doc",
                task="closed_qa",
                difficulty="easy",
                ordinal=1,
                chunk_id="0",
            )
        ],
    )
    plan_path = run_dir / "plan.json"
    plan_path.write_text(plan.model_dump_json(exclude={"require_evidence"}, indent=2), encoding="utf-8")
    (run_dir / "manifest.json").write_text(
        RunManifest(
            run_id=plan.run_id,
            project_name=config.name,
            status="planned",
            config_path=str(config_path),
            plan_path=str(plan_path),
            database_path=str(run_dir / "run.db"),
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )

    loaded_plan = load_plan(plan_path)
    assert loaded_plan.require_evidence is True
    report = execute_plan(loaded_plan, config, run_dir=run_dir)

    assert report.status == "completed"
    assert report.accepted_examples == 1
    with RunState(run_dir / "run.db") as state:
        assert next(state.accepted_candidates()).evidence


def test_final_exports_do_not_leak_documents_between_splits(project_config, tmp_path) -> None:
    project_config.output.splits.train = 0.5
    project_config.output.splits.validation = 0.25
    project_config.output.splits.test = 0.25
    run_dir = tmp_path / "run"
    plan = build_plan(project_config, run_dir)
    execute_plan(plan, project_config, run_dir=run_dir)
    seen = {}
    for split in ("train", "validation", "test"):
        path = run_dir / "exports" / "messages" / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert row["document_id"] not in seen or seen[row["document_id"]] == split
            seen[row["document_id"]] = split


def test_default_export_is_train_only(project_config, tmp_path) -> None:
    run_dir = tmp_path / "train-only"
    plan = build_plan(project_config, run_dir)
    execute_plan(plan, project_config, run_dir=run_dir)

    format_dir = run_dir / "exports" / "messages"
    assert (format_dir / "train.jsonl").is_file()
    assert not (format_dir / "validation.jsonl").exists()
    assert not (format_dir / "test.jsonl").exists()
    card = (run_dir / "exports" / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\nconfigs:")
    assert "- config_name: messages" in card
    assert "path: messages/train.jsonl" in card
    assert "path: messages/validation.jsonl" not in card
    assert (run_dir / "exports" / "generation_info.json").is_file()
    assert not (run_dir / "exports" / "dataset_info.json").exists()


def test_export_refuses_source_dependent_accepted_candidate(project_config, tmp_path) -> None:
    run_dir = tmp_path / "source-dependent"
    plan = build_plan(project_config, run_dir)
    execute_plan(plan, project_config, run_dir=run_dir)
    with RunState(run_dir / "run.db") as state:
        candidate = next(state.accepted_candidates()).model_copy(
            update={"instruction": "De acordo com o texto, qual é a resposta?"}
        )
        state.record_evaluation(
            candidate,
            EvaluationResult(
                candidate_id=candidate.id,
                verdict="accept",
                evaluator="legacy",
            ),
        )

    with pytest.raises(ValueError, match="source-dependent SFT content"):
        export_run(run_dir, config=project_config)


def test_multiple_examples_from_document_iterate_over_chunks(project_config, tmp_path) -> None:
    corpus = tmp_path / "long.jsonl"
    corpus.write_text(json.dumps({"id": "long", "text": "A" * 1_300}) + "\n", encoding="utf-8")
    config = project_config.model_copy(
        update={
            "source": SourceConfig(
                plugin="local",
                params={"path": str(corpus), "format": "jsonl"},
                field_map={"id": "id", "text": "text"},
            ),
            "selection": project_config.selection.model_copy(update={"count": 1, "strata": []}),
            "target": project_config.target.model_copy(
                update={
                    "examples": 3,
                    "per_document": PerDocumentConfig(minimum=3, maximum=3),
                    "reserve_fraction": 0.0,
                    "max_attempts_per_slot": 1,
                    "max_total_attempt_multiplier": 1.0,
                    "chunk_size_characters": 500,
                    "chunk_overlap_characters": 0,
                }
            ),
        }
    )
    run_dir = tmp_path / "iterative-chunks"
    plan = build_plan(config, run_dir)

    report = execute_plan(plan, config, run_dir=run_dir)

    assert report.accepted_examples == 3
    with RunState(run_dir / "run.db") as state:
        assert [slot.chunk_id for slot in state.slots()] == ["0", "1", "2"]
        assert [candidate.evidence[0].section_id for candidate in state.accepted_candidates()] == ["0", "1", "2"]


def test_legacy_llm_evaluation_config_is_ignored(project_config, tmp_path) -> None:
    config = project_config.model_copy(
        update={
            "composition": project_config.composition.model_copy(
                update={"difficulties": DistributionConfig(counts={"hard": 4})}
            ),
            "evaluation": EvaluationConfig(
                llm=GenerationConfig(plugin="fake", model="fake-judge")
            ),
        }
    )
    run_dir = tmp_path / "hybrid"
    plan = build_plan(config, run_dir)
    report = execute_plan(plan, config, run_dir=run_dir)
    assert report.status == "completed"
    assert report.llm_judged_examples == 0
    assert report.metrics["llm_judge_coverage"] == 0.0
    assert report.metrics["semantic_judge_configured"] is False
    assert report.metrics["evaluation"]["requests"] == 0
    with RunState(run_dir / "run.db") as state:
        assert state.counts()["llm_judged"] == 0


def test_attempt_limits_produce_explicit_partial_report(project_config, tmp_path) -> None:
    corpus = tmp_path / "short.jsonl"
    corpus.write_text(json.dumps({"id": "short", "text": "tiny"}) + "\n", encoding="utf-8")
    config = project_config.model_copy(
        update={
            "source": project_config.source.model_copy(update={"params": {"path": str(corpus), "format": "jsonl"}}),
            "selection": project_config.selection.model_copy(update={"count": 1, "strata": []}),
            "target": project_config.target.model_copy(
                update={
                    "examples": 1,
                    "reserve_fraction": 0.25,
                    "max_attempts_per_slot": 2,
                    "max_total_attempt_multiplier": 2.0,
                }
            ),
            "composition": project_config.composition.model_copy(
                update={
                    "tasks": DistributionConfig(counts={"closed_qa": 1}),
                    "difficulties": DistributionConfig(counts={"easy": 1}),
                }
            ),
        }
    )
    run_dir = tmp_path / "partial"
    plan = build_plan(config, run_dir)
    report = execute_plan(plan, config, run_dir=run_dir)
    assert report.status == "partial"
    assert report.accepted_examples == 0
    assert report.attempted_examples == 2
    assert report.deficits == {"closed_qa:easy": 1}
    assert len(report.metrics["generation"]["rounds"]) == 2


def test_parquet_export(project_config, tmp_path) -> None:
    config = project_config.model_copy(
        update={
            "output": project_config.output.model_copy(update={"containers": ["jsonl", "parquet"]})
        }
    )
    run_dir = tmp_path / "parquet"
    plan = build_plan(config, run_dir)
    execute_plan(plan, config, run_dir=run_dir)
    assert (run_dir / "exports" / "messages" / "train.parquet").exists()
