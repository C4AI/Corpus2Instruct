from __future__ import annotations

import pytest

from sft_dataset_creator.config import SourceConfig
from sft_dataset_creator.preflight import count_preflight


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
