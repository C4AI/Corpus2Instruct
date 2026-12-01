from __future__ import annotations

import builtins
import json

import pytest

from sft_dataset_creator import doctor, engine
from sft_dataset_creator.assigned import planner as assigned_planner
from sft_dataset_creator.assigned.planner import check_assigned_input
from sft_dataset_creator.backends import (
    BackendProcess,
    HuggingFaceTokenCounter,
    VLLMLocalBackend,
    create_token_counter,
)
from sft_dataset_creator.config import (
    LOCAL_MODEL_PLACEHOLDER,
    AssignedProjectConfig,
    GenerationConfig,
    SourceConfig,
    load_config,
    save_config,
)
from sft_dataset_creator.models import DatasetPlan
from sft_dataset_creator.planner import build_plan


@pytest.fixture
def pending_local_config(tmp_path):
    base = tmp_path / "base.jsonl"
    base.write_text(json.dumps({
        "id": "one", "text": "Texto para preparação do dataset.",
        "sft_applicable_tasks": ["definition"],
    }) + "\n")
    return AssignedProjectConfig(
        name="cutia-local-pending",
        source=SourceConfig(plugin="local", params={"path": str(base), "format": "jsonl"}),
        generation=GenerationConfig(plugin="vllm_local", model=LOCAL_MODEL_PLACEHOLDER),
    )


def _forbidden(*_args, **_kwargs):
    raise AssertionError("pending local generation must not access source, models, or runtime state")


def test_pending_local_template_loads_and_checks_input_without_a_selected_model(
    pending_local_config, tmp_path,
):
    loaded = load_config(save_config(pending_local_config, tmp_path / "config.json"))
    assert loaded.config_hash == pending_local_config.config_hash
    summary, issues, total = check_assigned_input(loaded)
    assert summary.planned_pairs == 1
    assert issues == [] and total == 0


def test_pending_local_plan_fails_before_reading_source_or_creating_a_run(
    pending_local_config, tmp_path, monkeypatch,
):
    monkeypatch.setattr(assigned_planner, "iter_assigned_rows", _forbidden)
    run_dir = tmp_path / "uncreated-run"
    with pytest.raises(ValueError, match="generation.model ainda está pendente"):
        build_plan(pending_local_config, run_dir)
    assert not run_dir.exists()


def test_pending_local_execution_fails_before_lock_or_manifest_mutation(
    pending_local_config, tmp_path, monkeypatch,
):
    run_dir = tmp_path / "uncreated-run"
    plan = DatasetPlan(
        project_name=pending_local_config.name, run_id="pending",
        config_hash=pending_local_config.config_hash, seed=42,
        corpus_snapshot=str(run_dir / "corpus-selected"),
    )
    monkeypatch.setattr(engine, "RunLock", _forbidden)
    with pytest.raises(ValueError, match="generation.model ainda está pendente"):
        engine.execute_plan(plan, pending_local_config, run_dir=run_dir)
    assert not run_dir.exists()


@pytest.mark.parametrize("factory", [
    create_token_counter, HuggingFaceTokenCounter, VLLMLocalBackend,
    lambda config: BackendProcess(config).__enter__(),
])
def test_pending_local_model_never_imports_inference_libraries_or_downloads(
    pending_local_config, monkeypatch, factory,
):
    original = builtins.__import__

    def forbid_inference_import(name, *args, **kwargs):
        if name.split(".")[0] in {"transformers", "vllm"}:
            raise AssertionError("pending model attempted inference import")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_inference_import)
    with pytest.raises(ValueError, match="generation.model ainda está pendente"):
        factory(pending_local_config.generation)


def test_doctor_reports_pending_model_and_skips_smoke(pending_local_config, monkeypatch):
    monkeypatch.setattr(doctor, "_gpu_report", lambda: [{"index": 0}])
    monkeypatch.setattr(doctor.importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(doctor, "_smoke_backend", _forbidden)
    report = doctor.collect_doctor_report(pending_local_config, smoke_models=True)
    assert report["ready"] is False
    assert any("generation.model ainda está pendente" in error for error in report["errors"])
    assert report["models"] == []


@pytest.mark.parametrize("model", ["organization/model", "/models/chosen-model", "org/MODELO"])
def test_local_readiness_accepts_real_identifiers_without_requiring_local_files(model):
    GenerationConfig(plugin="vllm_local", model=model).require_ready()


def test_placeholder_guard_does_not_change_other_backend_contracts():
    GenerationConfig(plugin="fake", model=LOCAL_MODEL_PLACEHOLDER).require_ready()
