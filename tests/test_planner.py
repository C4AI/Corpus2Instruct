from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from sft_dataset_creator.config import (
    MatrixProjectConfig,
    MatrixTargetConfig,
    PerDocumentConfig,
    SourceConfig,
)
from sft_dataset_creator.planner import build_plan, load_document_snapshot, load_plan
from sft_dataset_creator.state import RunState


def _slots(run_dir: Path):
    with RunState(run_dir / "run.db") as state:
        return state.slots()


def _matrix_config(project_config, *, task_names: list[str]) -> MatrixProjectConfig:
    return MatrixProjectConfig(
        name="matrix-test",
        source=project_config.source,
        selection=project_config.selection,
        target=MatrixTargetConfig(max_attempts_per_slot=4),
        task_names=task_names,
        generation=project_config.generation,
        evaluation=project_config.evaluation,
        output=project_config.output,
        runtime=project_config.runtime,
        publish=project_config.publish,
    )


def test_planner_builds_exact_deterministic_quotas(project_config, tmp_path) -> None:
    run_dir = tmp_path / "run-a"
    plan = build_plan(project_config, run_dir)
    slots = _slots(run_dir)
    assert plan.version == "2"
    assert plan.slots == []
    assert plan.reserve_document_ids == []
    assert len(slots) == 4
    with RunState(run_dir / "run.db") as state:
        assert state.document_count() == 8
        assert len(state.reserve_document_ids()) == 2
    assert Counter(slot.task for slot in slots) == {"closed_qa": 2, "summarization": 2}
    assert Counter(slot.difficulty for slot in slots) == {"easy": 2, "medium": 2}
    assert Path(plan.corpus_snapshot).exists()
    assert len(load_document_snapshot(plan.corpus_snapshot)) == 8
    assert load_plan(run_dir / "plan.json") == plan


def test_planner_rejects_insufficient_primary_capacity(project_config, tmp_path) -> None:
    config = project_config.model_copy(
        update={
            "selection": project_config.selection.model_copy(update={"count": 4}),
            "target": project_config.target.model_copy(
                update={"examples": 10, "per_document": PerDocumentConfig(minimum=1, maximum=2)}
            ),
        }
    )
    import pytest

    with pytest.raises(ValueError, match="cannot satisfy target"):
        build_plan(config, tmp_path / "insufficient")


def test_planner_respects_per_document_minimum(project_config, tmp_path) -> None:
    config = project_config.model_copy(
        update={
            "target": project_config.target.model_copy(
                update={"examples": 4, "per_document": PerDocumentConfig(minimum=2, maximum=3)}
            )
        }
    )
    run_dir = tmp_path / "minimum"
    build_plan(config, run_dir)
    assert sorted(Counter(slot.document_id for slot in _slots(run_dir)).values()) == [2, 2]


def test_matrix_planner_emits_cartesian_product_in_deterministic_order(
    project_config,
    tmp_path,
) -> None:
    config = _matrix_config(
        project_config,
        task_names=["reasoning", "closed_qa", "definition"],
    )
    run_dir = tmp_path / "matrix"

    plan = build_plan(config, run_dir)
    slots = _slots(run_dir)

    assert plan.version == "3"
    assert plan.planning_mode == "document_task_matrix"
    assert plan.task_names == ["definition", "closed_qa", "reasoning"]
    assert plan.tasks_per_document == 3
    assert plan.planned_pairs == 24
    assert plan.initial_requests == 24
    assert plan.max_requests == 96
    assert plan.slots == []
    assert len(slots) == 24
    assert len({(slot.document_id, slot.task) for slot in slots}) == 24
    assert all(slot.chunk_id is None for slot in slots)
    for start in range(0, len(slots), 3):
        document_slots = slots[start : start + 3]
        assert len({slot.document_id for slot in document_slots}) == 1
        assert [slot.task for slot in document_slots] == plan.task_names
    with RunState(run_dir / "run.db") as state:
        assert state.document_count() == 8
        assert state.reserve_document_ids() == []


def test_matrix_difficulties_and_order_are_reproducible(
    project_config,
    tmp_path,
) -> None:
    config = _matrix_config(
        project_config,
        task_names=["definition", "closed_qa", "reasoning"],
    )
    first_dir = tmp_path / "matrix-first"
    second_dir = tmp_path / "matrix-second"

    build_plan(config, first_dir)
    build_plan(config, second_dir)
    first = [
        (slot.document_id, slot.task, slot.difficulty, slot.ordinal)
        for slot in _slots(first_dir)
    ]
    second = [
        (slot.document_id, slot.task, slot.difficulty, slot.ordinal)
        for slot in _slots(second_dir)
    ]

    assert first == second
    assert Counter(item[2] for item in first) == {
        "easy": 6,
        "medium": 12,
        "hard": 6,
    }


def test_matrix_snapshot_preserves_full_sections_and_ids(
    project_config,
    tmp_path,
) -> None:
    corpus = tmp_path / "sectioned.jsonl"
    corpus.write_text(
        json.dumps(
            {
                "id": "sectioned",
                "title": "Documento seccionado",
                "text": "A" * 12_000,
                "sections": [
                    {"id": "intro", "text": "A" * 6_000},
                    {"id": "history", "text": "B" * 6_000},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    config = MatrixProjectConfig(
        name="matrix-sections",
        source=SourceConfig(
            plugin="local",
            params={"path": str(corpus), "format": "jsonl"},
            field_map={
                "id": "id",
                "text": "text",
                "title": "title",
                "sections": "sections",
            },
        ),
        selection=project_config.selection.model_copy(
            update={"count": 1, "strata": []}
        ),
        target=MatrixTargetConfig(max_attempts_per_slot=2),
        task_names=["definition"],
        generation=project_config.generation,
        runtime=project_config.runtime,
    )
    run_dir = tmp_path / "matrix-sections"

    plan = build_plan(config, run_dir)
    document = load_document_snapshot(plan.corpus_snapshot)["sectioned"]

    assert document.text == "A" * 12_000
    assert [(section.id, len(section.text)) for section in document.sections] == [
        ("intro", 6_000),
        ("history", 6_000),
    ]
    assert _slots(run_dir)[0].chunk_id is None
