from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from dataset_task_labeler.config import LabelerConfig
from dataset_task_labeler.engine import run_labeling
from dataset_task_labeler.export import MANIFEST_NAME, ExportError, export_dataset, validation_provenance
from dataset_task_labeler.state import RunState
from dataset_task_labeler.taxonomy import TASK_NAMES, validate_task_list


def _rows(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist()


def test_export_preserves_rows_and_adds_canonical_lists(tmp_path: Path, config: LabelerConfig, dataset_root: Path) -> None:
    work_dir = tmp_path / "work"
    run_labeling(work_dir, config)
    manifest = export_dataset(work_dir, config, workers=2, log=lambda _message: None)
    export = work_dir / "export"
    for source in sorted((dataset_root / "data").glob("*.parquet")):
        target = export / "data" / source.name
        before, after = _rows(source), _rows(target)
        assert len(before) == len(after)
        assert pq.ParquetFile(target).num_row_groups == pq.ParquetFile(source).num_row_groups
        for original, labeled in zip(before, after, strict=True):
            column = labeled.pop(config.output_column)
            assert set(labeled) == set(original)
            for key, value in original.items():
                if isinstance(value, float) and math.isnan(value):
                    assert math.isnan(labeled[key])
                else:
                    assert labeled[key] == value
            if source.name.startswith("validation"):
                assert column is None
            else:
                assert isinstance(column, list)
                validate_task_list(column)
    # The duplicate row (5 copies row 2) carries the same labels as its original.
    first = _rows(export / "data" / "train-00000-of-00002.parquet")
    assert first[5][config.output_column] == first[2][config.output_column]
    assert manifest["coverage"]["labeled_rows"] == 48
    assert manifest["coverage"]["duplicate_rows"] == 1
    assert manifest["splits"]["validation"]["labeled"] is False
    assert sum(manifest["distribution"]["list_lengths"].values()) == 48
    assert manifest["uncertain_after_review"].get("definition", 0) >= 1
    assert json.loads((export / MANIFEST_NAME).read_text())["fingerprints"] == config.fingerprints()
    assert manifest["validation"] == {
        "status": "unvalidated", "validation_kind": "unvalidated", "human_validated": False,
    }


def test_card_declares_the_new_feature(tmp_path: Path, config: LabelerConfig) -> None:
    work_dir = tmp_path / "work"
    run_labeling(work_dir, config)
    export_dataset(work_dir, config, workers=1, log=lambda _message: None)
    text = (work_dir / "export" / "README.md").read_text(encoding="utf-8")
    header = yaml.safe_load(text.split("---", 2)[1])
    features = header["dataset_info"]["features"]
    assert features[-1] == {"name": config.output_column, "sequence": "string"}
    assert header["configs"][0]["data_files"][0]["path"] == "data/train-*"
    for name in TASK_NAMES:
        assert f"`{name}`" in text
    schema = pq.ParquetFile(work_dir / "export" / "data" / "train-00000-of-00002.parquet").schema_arrow
    metadata = json.loads(schema.metadata[b"huggingface"])
    assert metadata["info"]["features"][config.output_column]["_type"] == "Sequence"


def test_pool_card_preserves_source_documentation_and_reports_reserve_and_tp_layouts(
    tmp_path: Path, config: LabelerConfig, dataset_root: Path,
) -> None:
    original = dataset_root / "data" / "validation-00000-of-00001.parquet"
    original.rename(original.with_name("reserve-00000-of-00001.parquet"))
    readme_path = dataset_root / "README.md"
    readme = readme_path.read_text(encoding="utf-8").replace("validation", "reserve")
    body = (
        "# Pool de documentos\n\n"
        "## Seleção\nUma versão por artigo, com temas e formatos equilibrados.\n\n"
        "## Colunas\n`pool_rank` registra a prioridade do documento.\n\n"
        "## Licenças\nWikipedia: CC BY-SA. Carolina: licença no TEI de `meta`.\n\n"
        "## Próximos passos\nO pool ainda será rotulado.\n"
    )
    readme_path.write_text(readme + body, encoding="utf-8")
    config = config.model_copy(update={
        "dataset": config.dataset.model_copy(update={
            "repo_id": "test-org/pool",
            "splits": ("train", "reserve"),
            "expected_rows": {"train": 48, "reserve": 9},
        }),
        "primary": config.primary.model_copy(update={"replicas": ((0, 1, 2, 3),)}),
        "review": config.review.model_copy(update={"replicas": ((0, 1), (2, 3))}),
    })
    work_dir = tmp_path / "pool-labels"
    assert run_labeling(work_dir, config).status == "completed"
    manifest = export_dataset(work_dir, config, workers=1, log=lambda _message: None)
    assert manifest["coverage"]["labeled_rows"] == 48
    assert set(manifest["splits"]) == {"train", "reserve"}
    reserve = _rows(work_dir / "export" / "data" / "reserve-00000-of-00001.parquet")
    assert all(row[config.output_column] is None for row in reserve)

    card = (work_dir / "export" / "README.md").read_text(encoding="utf-8")
    assert "- `reserve`: a coluna é `null` em todas as linhas." in card
    assert "`validation`" not in card
    assert "1 réplica (TP=4; 4 GPUs no total)" in card
    assert "2 réplicas (TP=2; 4 GPUs no total)" in card
    assert "uma réplica por GPU" not in card
    assert "## Documentação da revisão de origem" in card
    assert f"test-org/pool@{config.dataset.revision}" in card
    assert "estado anterior à rotulação desta revisão" in card
    assert body.strip() in card
    header = yaml.safe_load(card.split("---", 2)[1])
    assert {split["name"] for split in header["dataset_info"]["splits"]} == {"train", "reserve"}


def test_export_refuses_incomplete_labels(tmp_path: Path, config: LabelerConfig) -> None:
    work_dir = tmp_path / "work"
    run_labeling(work_dir, config, max_rows=10)
    with pytest.raises(ExportError, match="incomplete"):
        export_dataset(work_dir, config, workers=1, log=lambda _message: None)
    assert not (work_dir / "export").exists()


def test_export_refuses_pending_review(tmp_path: Path, config: LabelerConfig) -> None:
    work_dir = tmp_path / "work"
    run_labeling(work_dir, config, stages=("primary",))
    with pytest.raises(ExportError, match="missing_review"):
        export_dataset(work_dir, config, workers=1, log=lambda _message: None)


def test_reexport_after_resume_is_identical(tmp_path: Path, config: LabelerConfig) -> None:
    work_dir = tmp_path / "work"
    run_labeling(work_dir, config, max_rows=30)
    run_labeling(work_dir, config)
    first = export_dataset(work_dir, config, workers=2, log=lambda _message: None)
    second = export_dataset(work_dir, config, workers=2, log=lambda _message: None)
    assert [entry["label_sha256"] for entry in first["files"]] == [entry["label_sha256"] for entry in second["files"]]
    with RunState.open(work_dir, read_only=True) as state:
        assert state.scan_summary()["rows"] == 48


def test_export_carries_automatic_validation_without_local_paths(
    tmp_path: Path, config: LabelerConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataset_task_labeler import auto_evaluation

    work_dir = tmp_path / "work"
    run_labeling(work_dir, config)
    fingerprints = config.fingerprints()
    decision = {
        "validation_kind": "automatic",
        "human_validated": False,
        "passed": True,
        "chosen": "fake-primary",
        "primary_fingerprint": fingerprints["primary"],
        "review_fingerprint": fingerprints["review"],
        "targets": {"macro_precision": 0.9, "macro_recall": 0.85},
        "reference": {
            "path": "/private/annotation/reference.jsonl",
            "manifest_path": "/private/annotation/manifest.json",
            "model": "gpt-6.2-astra",
            "reference_sha256": "a" * 64,
            "sample_sha256": "b" * 64,
        },
        "evaluations": {"fake-primary": {"test": {
            "documents": 205, "coverage": 0.99, "abstentions": 51,
            "macro_precision": 0.94, "macro_recall": 0.91,
            "conservative_macro_precision": 0.92, "conservative_macro_recall": 0.89,
        }}},
    }
    (work_dir / "pilot").mkdir(exist_ok=True)
    (work_dir / "pilot" / "automatic_decision.json").write_text(json.dumps(decision))
    # The evaluator tests reference integrity; here we test export's provenance boundary.
    monkeypatch.setattr(auto_evaluation, "validate_auto_decision", lambda *_args: (True, "valid"))
    manifest = export_dataset(work_dir, config, workers=1, log=lambda _message: None)
    validation = manifest["validation"]
    assert validation["validation_kind"] == "automatic"
    assert validation["human_validated"] is False
    assert validation["reference"]["model"] == "gpt-6.2-astra"
    assert validation["test"]["coverage"] == 0.99
    assert "/private/" not in json.dumps(manifest)
    card = (work_dir / "export" / "README.md").read_text(encoding="utf-8")
    assert "`gpt-6.2-astra`" in card
    assert "human_validated=false" in card
    assert "human_validated=true" not in card
    assert "concordância com a referência automática" in card

    # An edited artifact must immediately remove an automatic quality claim.
    monkeypatch.setattr(auto_evaluation, "validate_auto_decision", lambda *_args: (False, "changed"))
    assert validation_provenance(work_dir, config)["status"] == "unvalidated"


@pytest.mark.parametrize("kind,filename", [("human", "decision.json"), ("automatic", "automatic_decision.json")])
def test_provenance_rejects_approval_for_other_fingerprints(
    tmp_path: Path, config: LabelerConfig, kind: str, filename: str,
) -> None:
    directory = tmp_path / "pilot"
    directory.mkdir()
    decision = {
        "passed": True, "validation_kind": kind,
        "primary_fingerprint": "stale", "review_fingerprint": config.fingerprints()["review"],
    }
    (directory / filename).write_text(json.dumps(decision))
    assert validation_provenance(tmp_path, config)["status"] == "unvalidated"
