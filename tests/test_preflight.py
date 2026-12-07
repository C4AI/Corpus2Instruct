from __future__ import annotations

import pytest

from corpus2instruct.config import SourceConfig
from corpus2instruct.preflight import count_preflight


def _source(corpus_path) -> SourceConfig:
    return SourceConfig(
        plugin="local",
        params={"path": str(corpus_path), "format": "jsonl"},
        field_map={"id": "id", "text": "text", "title": "title"},
    )


def test_preflight_derives_matrix_totals_and_canonical_task_order(
    corpus_path,
) -> None:
    result = count_preflight(
        _source(corpus_path),
        profile=None,
        document_count=3,
        selection_fraction=None,
        task_names=["reasoning", "definition"],
        max_attempts=5,
        progress_every=0,
    )

    assert result.total_rows == 8
    assert result.eligible_documents == 8
    assert result.selected_documents == 3
    assert result.task_names == ("definition", "reasoning")
    assert result.task_count == 2
    assert result.tasks_per_document == 2
    assert result.planned_pairs == 6
    assert result.initial_requests == 6
    assert result.max_requests == 30


@pytest.mark.parametrize(
    ("document_count", "selection_fraction"),
    [(None, None), (1, 0.5)],
)
def test_preflight_requires_exactly_one_volume_mechanism(
    corpus_path,
    document_count,
    selection_fraction,
) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        count_preflight(
            _source(corpus_path),
            profile=None,
            document_count=document_count,
            selection_fraction=selection_fraction,
            task_names=["definition"],
        )


def test_running_a_frozen_plan_does_not_require_the_source_libraries(monkeypatch) -> None:
    """The GPU image lacks `datasets` (its pins clash with vLLM's). A frozen plan
    reads its own snapshot, so running one must not demand the source reader."""
    import importlib.util

    from corpus2instruct import doctor
    from corpus2instruct.config import (
        CorpusSelection,
        GenerationConfig,
        MatrixProjectConfig,
        SourceConfig,
    )

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        doctor.importlib.util,
        "find_spec",
        lambda name, *args: None if name == "datasets" else real_find_spec(name, *args),
    )
    config = MatrixProjectConfig(
        name="hf-plan",
        source=SourceConfig(plugin="huggingface", params={"dataset": "org/corpus", "revision": "abc"}),
        selection=CorpusSelection(count=1),
        generation=GenerationConfig(plugin="fake", model="fake-generator"),
    )
    reading = doctor.collect_doctor_report(config, reads_source=True)
    frozen = doctor.collect_doctor_report(config, reads_source=False)
    assert any("datasets is not installed" in error for error in reading["errors"])
    assert not any("datasets" in error for error in frozen["errors"])
