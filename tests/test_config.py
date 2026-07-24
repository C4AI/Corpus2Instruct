from __future__ import annotations

import pytest
from pydantic import ValidationError

from sft_dataset_creator.config import (
    CompositionConfig,
    CorpusSelection,
    EvaluationConfig,
    GenerationConfig,
    ProjectConfig,
    RuntimeConfig,
    load_config,
    save_config,
)


def test_selection_requires_exactly_one_size() -> None:
    with pytest.raises(ValidationError):
        CorpusSelection()
    with pytest.raises(ValidationError):
        CorpusSelection(count=10, fraction=0.5)


def test_config_round_trip_and_hash(project_config, tmp_path) -> None:
    path = save_config(project_config, tmp_path / "project.json")
    loaded = load_config(path)
    assert loaded == project_config
    assert loaded.config_hash == project_config.config_hash


def test_config_rejects_unknown_keys(project_config) -> None:
    payload = project_config.model_dump(mode="json")
    payload["unexpected"] = True
    with pytest.raises(ValidationError):
        ProjectConfig.model_validate(payload)


def test_quality_gates_cannot_be_disabled() -> None:
    with pytest.raises(ValidationError):
        CompositionConfig(grounding_required=False)
    with pytest.raises(ValidationError):
        EvaluationConfig(deterministic=False)


def test_generation_token_budgets_must_fit_context_window() -> None:
    with pytest.raises(ValidationError, match="input and output token budgets"):
        GenerationConfig(
            plugin="fake",
            model="fake",
            context_window=262_144,
            max_input_tokens=258_049,
            max_output_tokens=4_096,
        )


def test_legacy_store_model_io_maps_to_attempt_storage() -> None:
    assert RuntimeConfig(store_model_io=True).checkpoint.attempt_storage == "full"
    assert RuntimeConfig(store_model_io=False).checkpoint.attempt_storage == "compact"
