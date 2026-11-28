from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("sft_dataset_creator")

from dataset_task_labeler.config import save_config
from dataset_task_labeler.profiles import resolve_profile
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
    assert actual.source.field_map["source"] == "__source__"
    for field in ("generation", "student", "target", "runtime", "input_contract", "output"):
        assert getattr(actual, field) == getattr(original, field)
    assert summary["budget_usd"] == 100.0
    assert summary["budget_stop_usd"] == 95.0
    with pytest.raises(FileExistsError):
        prepare.prepare_generation_config(work_dir, prepare.DEFAULT_TEMPLATE, output)
    assert not (tmp_path / "runs").exists()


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
