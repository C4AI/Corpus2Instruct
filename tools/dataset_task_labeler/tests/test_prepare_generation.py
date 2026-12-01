from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("sft_dataset_creator")

from dataset_task_labeler.config import save_config
from dataset_task_labeler.profiles import resolve_profile
from dataset_task_labeler.split_publish import _sidecar, publication_receipt_path
from dataset_task_labeler.taxonomy import TASK_NAMES, TAXONOMY_VERSION, taxonomy_fingerprint
from sft_dataset_creator.config import load_config


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("prepare_cutia_generation", ROOT / "tools/prepare_cutia_generation.py")
assert SPEC is not None and SPEC.loader is not None
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


@pytest.fixture
def publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    work_dir = tmp_path / "labels"
    config = resolve_profile("cutia-sft-base-pool-v1")
    save_config(config, work_dir)
    files = [
        {"path": f"data/{split}-{index:05d}-of-00006.parquet", "split": split, "rows": 50_000}
        for split in ("train", "reserve") for index in range(6)
    ]
    manifest = {
        "format": "dataset-task-labeler/manifest-v1",
        "dataset": {"repo_id": config.dataset.repo_id, "base_revision": config.dataset.revision},
        "column": config.output_column,
        "taxonomy": {"version": TAXONOMY_VERSION, "fingerprint": taxonomy_fingerprint(), "tasks": [{"name": name} for name in TASK_NAMES]},
        "fingerprints": config.fingerprints(),
        "coverage": {"labeled_splits": ["train"], "labeled_rows": 300_000, "out_of_scope_rows": 0},
        "splits": {"train": {"rows": 300_000, "labeled": True}, "reserve": {"rows": 300_000, "labeled": False}},
        "files": files,
    }
    sha = "a" * 40
    report = {
        "repo_id": config.dataset.repo_id,
        "base_revision": config.dataset.revision,
        "sha": sha,
        "validation": {"sha": sha, "files_checked": 12, "footers_checked": 12, "streamed_rows": {"train": 3, "reserve": 3}},
    }
    manifest_path = work_dir / "export/task_labels_manifest.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text(json.dumps(manifest))
    (work_dir / "publish.json").write_text(json.dumps(report))
    remote_bytes = manifest_path.read_bytes()
    monkeypatch.setattr(prepare, "_published_manifest", lambda *_args: remote_bytes)
    return work_dir, manifest_path, manifest, report


def test_preparation_pins_the_published_train_and_preserves_generator_and_checkpoints(publication, tmp_path: Path) -> None:
    work_dir, _path, _manifest, report = publication
    output = tmp_path / "generation.json"
    summary = prepare.prepare_generation_config(work_dir, prepare.DEFAULT_TEMPLATE, output)
    actual = load_config(output)
    original = load_config(prepare.DEFAULT_TEMPLATE)
    assert actual.source.plugin == "huggingface"
    assert actual.source.params["revision"] == report["sha"]
    assert actual.source.params["dataset"] == report["repo_id"]
    assert actual.source.params["split"] == "train"
    assert actual.source.params["token_env"] == "HF_ORG_TOKEN"
    assert actual.source.field_map["source"] == "__source__"
    for field in ("generation", "student", "target", "runtime", "input_contract", "output"):
        assert getattr(actual, field) == getattr(original, field)
    assert actual.generation.plugin == "vllm_local"
    assert actual.generation.model == prepare.LOCAL_MODEL_PLACEHOLDER
    assert summary["model_selection_pending"] is True
    assert summary["local_model_overridden"] is False
    assert summary["template_settings_preserved"] is True
    assert "budget_usd" not in summary
    assert "budget_stop_usd" not in summary
    with pytest.raises(FileExistsError):
        prepare.prepare_generation_config(work_dir, prepare.DEFAULT_TEMPLATE, output)
    assert not (tmp_path / "runs").exists()


def test_local_checkpoint_override_preserves_template_settings_and_published_source(publication, tmp_path: Path) -> None:
    work_dir, _manifest_path, _manifest, report = publication
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    output = tmp_path / "generation.json"
    summary = prepare.prepare_generation_config(work_dir, prepare.DEFAULT_TEMPLATE, output, local_model=checkpoint)
    config = load_config(output)
    original = load_config(prepare.DEFAULT_TEMPLATE)
    assert config.generation == original.generation.model_copy(update={"model": str(checkpoint.resolve())})
    for field in ("student", "target", "runtime", "input_contract", "output", "publish"):
        assert getattr(config, field) == getattr(original, field)
    assert config.source.params["revision"] == report["sha"]
    assert summary["model_selection_pending"] is False
    assert summary["local_model_overridden"] is True
    assert summary["template_settings_preserved"] is False
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("invalid", ["missing_directory", "missing_config", "file"])
def test_local_checkpoint_override_rejects_non_checkpoints(publication, tmp_path: Path, invalid: str) -> None:
    work_dir, _manifest_path, _manifest, _report = publication
    checkpoint = tmp_path / "checkpoint"
    if invalid == "missing_config":
        checkpoint.mkdir()
    elif invalid == "file":
        checkpoint.write_text("not a checkpoint directory")
    output = tmp_path / "generation.json"
    with pytest.raises(ValueError, match="checkpoint local existente"):
        prepare.prepare_generation_config(work_dir, prepare.DEFAULT_TEMPLATE, output, local_model=checkpoint)
    assert not output.exists()


def test_explicit_openai_smoke_template_keeps_its_budget(publication, tmp_path: Path) -> None:
    work_dir, _manifest_path, _manifest, _report = publication
    template = ROOT / "smoke/cutia-assigned-v1.example.json"
    output = tmp_path / "generation.json"
    summary = prepare.prepare_generation_config(work_dir, template, output)
    config = load_config(output)
    assert config.generation == load_config(template).generation
    assert config.generation.plugin == "openai_api"
    assert summary["model_selection_pending"] is False
    assert summary["budget_usd"] == 100.0
    assert summary["budget_stop_usd"] == 95.0


def test_local_checkpoint_override_rejects_an_api_template(publication, tmp_path: Path) -> None:
    work_dir, _manifest_path, _manifest, _report = publication
    template = ROOT / "smoke/cutia-assigned-v1.example.json"
    output = tmp_path / "generation.json"
    with pytest.raises(ValueError, match="generation.plugin=vllm_local"):
        prepare.prepare_generation_config(work_dir, template, output, local_model=tmp_path)
    assert not output.exists()


def test_cli_defaults_to_local_preparation_with_model_selection_pending(publication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    work_dir, _manifest_path, _manifest, _report = publication
    output = tmp_path / "generation.json"
    monkeypatch.setattr(sys, "argv", ["prepare_cutia_generation.py", "--labeler-work-dir", str(work_dir), "--output", str(output)])
    prepare.main()
    printed = capsys.readouterr().out
    assert load_config(output).generation.plugin == "vllm_local"
    assert "Seleção do modelo local pendente" in printed
    assert "US$" not in printed
    assert "OpenAI" not in printed


def test_cli_forwards_local_checkpoint_override(publication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    work_dir, _manifest_path, _manifest, _report = publication
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    output = tmp_path / "generation.json"
    monkeypatch.setattr(sys, "argv", ["prepare_cutia_generation.py", "--labeler-work-dir", str(work_dir), "--output", str(output), "--local-model", str(checkpoint)])
    prepare.main()
    assert load_config(output).generation.model == str(checkpoint.resolve())
    assert "Seleção do modelo local pendente" not in capsys.readouterr().out


@pytest.mark.parametrize("problem", ["partial", "taxonomy", "fingerprint", "unverified_sha", "stale_export"])
def test_preparation_rejects_incomplete_or_stale_publication(publication, tmp_path: Path, problem: str) -> None:
    work_dir, path, manifest, report = publication
    if problem == "partial":
        manifest["coverage"]["labeled_rows"] = 299_999
    elif problem == "taxonomy":
        manifest["taxonomy"]["version"] = "task-labels-v1"
    elif problem == "fingerprint":
        manifest["fingerprints"]["primary"] = "outdated"
    elif problem == "unverified_sha":
        report["validation"]["sha"] = "b" * 40
        (work_dir / "publish.json").write_text(json.dumps(report))
    else:
        manifest["new_export"] = True
    path.write_text(json.dumps(manifest))
    output = tmp_path / "generation.json"
    with pytest.raises(ValueError):
        prepare.prepare_generation_config(work_dir, prepare.DEFAULT_TEMPLATE, output)
    assert not output.exists()


def test_preparation_explains_that_the_active_run_is_not_ready(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ainda não está concluída"):
        prepare.prepare_generation_config(tmp_path / "active-labels", prepare.DEFAULT_TEMPLATE, tmp_path / "output.json")
    assert not (tmp_path / "output.json").exists()


@pytest.fixture
def split_publication(publication, monkeypatch: pytest.MonkeyPatch):
    work_dir, manifest_path, manifest, report = publication
    files = [item for item in manifest["files"] if item["split"] == "train"]
    sidecar = _sidecar(manifest, "train", files)
    report.update(
        source_repo_id=report["repo_id"], split="train", branch="main",
        manifest_path="task_labels_manifests/train.json",
        manifest_sha256=hashlib.sha256(sidecar).hexdigest(),
        validation={"sha": report["sha"], "files_checked": 6, "footers_checked": 6, "streamed_rows": {"train": 64}},
    )
    receipt = publication_receipt_path(work_dir, "train", report["repo_id"])
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(report))
    (work_dir / "publish.json").unlink()
    calls = []

    def published_manifest(*args):
        calls.append(args)
        return sidecar

    monkeypatch.setattr(prepare, "_published_manifest", published_manifest)
    return work_dir, manifest_path, manifest, receipt, report, calls


def test_preparation_accepts_complete_train_from_split_publication_without_integral_receipt(split_publication, tmp_path: Path) -> None:
    work_dir, _manifest_path, _manifest, _receipt, report, calls = split_publication
    output = tmp_path / "generation.json"
    prepare.prepare_generation_config(work_dir, prepare.DEFAULT_TEMPLATE, output)
    config = load_config(output)
    assert config.source.params == {"dataset": report["repo_id"], "revision": report["sha"], "split": "train", "streaming": True, "token_env": "HF_ORG_TOKEN"}
    assert calls == [(report["repo_id"], report["sha"], "HF_ORG_TOKEN", "task_labels_manifests/train.json")]
    assert config.generation == load_config(prepare.DEFAULT_TEMPLATE).generation


def test_preparation_prefers_the_split_receipt_to_a_previous_integral_publication(split_publication, tmp_path: Path) -> None:
    work_dir, _manifest_path, _manifest, _receipt, report, _calls = split_publication
    (work_dir / "publish.json").write_text(json.dumps({**report, "sha": "b" * 40}))
    output = tmp_path / "generation.json"
    prepare.prepare_generation_config(work_dir, prepare.DEFAULT_TEMPLATE, output)
    assert load_config(output).source.params["revision"] == report["sha"]


def test_preparation_accepts_the_legacy_source_split_receipt(split_publication, tmp_path: Path) -> None:
    work_dir, _manifest_path, _manifest, receipt, report, _calls = split_publication
    receipt.rename(work_dir / "publish-split-train.json")
    output = tmp_path / "generation.json"
    prepare.prepare_generation_config(work_dir, prepare.DEFAULT_TEMPLATE, output)
    assert load_config(output).source.params["revision"] == report["sha"]


@pytest.mark.parametrize("problem", ["wrong_split", "wrong_source", "wrong_destination", "wrong_path", "wrong_hash", "unverified_sha", "missing_stream", "unchecked_shard", "incomplete_train", "missing_shard", "stale_export", "remote_differs"])
def test_preparation_rejects_invalid_split_publication(split_publication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str) -> None:
    work_dir, manifest_path, manifest, receipt, report, _calls = split_publication
    if problem == "wrong_split":
        report["split"] = "reserve"
    elif problem == "wrong_source":
        report["source_repo_id"] = "another/source"
    elif problem == "wrong_destination":
        report["repo_id"] = "personal/mirror"
    elif problem == "wrong_path":
        report["manifest_path"] = "task_labels_manifest.json"
    elif problem == "wrong_hash":
        report["manifest_sha256"] = "0" * 64
    elif problem == "unverified_sha":
        report["validation"]["sha"] = "b" * 40
    elif problem == "missing_stream":
        report["validation"]["streamed_rows"] = {"reserve": 64}
    elif problem == "unchecked_shard":
        report["validation"]["files_checked"] = 5
    elif problem == "incomplete_train":
        manifest["coverage"]["labeled_rows"] = 299_999
        manifest_path.write_text(json.dumps(manifest))
    elif problem == "missing_shard":
        manifest["files"].pop(0)
        manifest_path.write_text(json.dumps(manifest))
    elif problem == "stale_export":
        manifest["distribution"] = {"task_counts": {"closed_qa": 1}}
        manifest_path.write_text(json.dumps(manifest))
    else:
        monkeypatch.setattr(prepare, "_published_manifest", lambda *_args: b"different remote sidecar")
    receipt.write_text(json.dumps(report))
    output = tmp_path / "generation.json"
    with pytest.raises(ValueError):
        prepare.prepare_generation_config(work_dir, prepare.DEFAULT_TEMPLATE, output)
    assert not output.exists()


def test_split_preparation_ignores_only_transient_export_metadata(split_publication, tmp_path: Path) -> None:
    work_dir, manifest_path, manifest, _receipt, _report, _calls = split_publication
    manifest.update(created_at="2026-11-30T00:00:00Z", replicas=[{"pid": 123}], results_version={"results": 300_000, "last_update": 1.0})
    manifest_path.write_text(json.dumps(manifest))
    output = tmp_path / "generation.json"
    prepare.prepare_generation_config(work_dir, prepare.DEFAULT_TEMPLATE, output)
    assert output.is_file()
