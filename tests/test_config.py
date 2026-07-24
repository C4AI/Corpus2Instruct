from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError

from sft_dataset_creator.config import (
    CANONICAL_TASKS,
    CompositionConfig,
    CorpusSelection,
    EvaluationConfig,
    GenerationConfig,
    MatrixProjectConfig,
    MatrixTargetConfig,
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


def test_legacy_v1_payload_keeps_its_original_canonical_hash(
    project_config,
    tmp_path,
) -> None:
    payload = project_config.model_dump(mode="json")
    payload["runtime"].pop("checkpoint")
    canonical = json.loads(json.dumps(payload))
    canonical["target"].pop("chunk_size_characters")
    canonical["target"].pop("chunk_overlap_characters")
    expected = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    path = tmp_path / "legacy-v1.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_config(path)

    assert isinstance(loaded, ProjectConfig)
    assert loaded.config_hash == expected


def test_legacy_v2_payload_keeps_its_original_canonical_hash(
    project_config,
    tmp_path,
) -> None:
    payload = project_config.model_dump(mode="json")
    canonical = json.loads(json.dumps(payload))
    canonical["target"].pop("chunk_size_characters")
    canonical["target"].pop("chunk_overlap_characters")
    expected = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    path = tmp_path / "legacy-v2.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_config(path)

    assert isinstance(loaded, ProjectConfig)
    assert loaded.config_hash == expected


def test_matrix_config_is_explicit_and_normalizes_tasks(project_config) -> None:
    config = MatrixProjectConfig(
        name="matrix",
        source=project_config.source,
        selection=project_config.selection,
        target=MatrixTargetConfig(max_attempts_per_slot=4),
        task_names=["reasoning", "definition"],
        generation=project_config.generation,
    )

    assert config.planning_mode == "document_task_matrix"
    assert config.task_names == ["definition", "reasoning"]
    assert config.target.max_attempts_per_slot == 4
    assert not hasattr(config.target, "examples")


def test_matrix_config_defaults_to_all_canonical_tasks(project_config) -> None:
    config = MatrixProjectConfig(
        name="matrix",
        source=project_config.source,
        selection=project_config.selection,
        generation=project_config.generation,
    )
    assert config.task_names == list(CANONICAL_TASKS)
    assert len(config.task_names) == 25


def test_matrix_config_requires_brazilian_portuguese(project_config) -> None:
    with pytest.raises(ValidationError):
        MatrixProjectConfig(
            name="matrix",
            language="en",
            source=project_config.source,
            selection=project_config.selection,
            generation=project_config.generation,
        )


@pytest.mark.parametrize(
    "task_names",
    [["closed_qa", "closed_qa"], ["not-a-task"]],
)
def test_matrix_config_rejects_invalid_task_filters(
    project_config,
    task_names,
) -> None:
    with pytest.raises(ValidationError):
        MatrixProjectConfig(
            name="matrix",
            source=project_config.source,
            selection=project_config.selection,
            task_names=task_names,
            generation=project_config.generation,
        )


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
