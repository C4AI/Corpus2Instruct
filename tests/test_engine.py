from __future__ import annotations

import json

import pytest

from sft_dataset_creator.config import (
    DistributionConfig,
    EvaluationConfig,
    GenerationConfig,
    PerDocumentConfig,
    SourceConfig,
    save_config,
)
from sft_dataset_creator.engine import execute_plan
from sft_dataset_creator.exporters import export_run
from sft_dataset_creator.models import DatasetPlan, Document, EvaluationResult, PlannedSlot, RunManifest
from sft_dataset_creator.planner import build_plan
from sft_dataset_creator.state import RunState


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
    plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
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

    report = execute_plan(plan, config, run_dir=run_dir)

    assert report.status == "completed"
    assert report.accepted_examples == 1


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
