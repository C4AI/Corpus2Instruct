from __future__ import annotations

import pytest

from sft_dataset_creator.registry import create
from sft_dataset_creator.config import SourceConfig


def test_local_source_maps_fields(project_config) -> None:
    source = create("sources", project_config.source.plugin, project_config.source)
    documents = list(source.iter_documents())
    assert len(documents) == 8
    assert documents[0].id == "doc-0"
    assert documents[0].metadata["domain"] == "science"


def test_local_source_preserves_explicit_record_source(tmp_path) -> None:
    path = tmp_path / "snapshot.jsonl"
    path.write_text(
        '{"id":"0","title":"Brasil","text":"Conteúdo enciclopédico suficiente.",'
        '"source":"huggingface"}\n',
        encoding="utf-8",
    )
    config = SourceConfig(
        plugin="local",
        params={"path": str(path), "format": "jsonl"},
    )

    document = next(create("sources", "local", config).iter_documents())

    assert document.source == "huggingface"


def test_registry_lists_builtin_plugins() -> None:
    from sft_dataset_creator.registry import available_plugins

    plugins = available_plugins()
    assert "local" in plugins["sources"]
    assert "vllm_local" in plugins["backends"]
    assert "messages" in plugins["exporters"]


def test_local_parquet_source(tmp_path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "corpus.parquet"
    pq.write_table(pa.Table.from_pylist([{"id": "p1", "text": "Parquet document text."}]), path)
    config = SourceConfig(plugin="local", params={"path": str(path)}, field_map={"id": "id", "text": "text"})
    documents = list(create("sources", "local", config).iter_documents())
    assert documents[0].id == "p1"


def test_huggingface_source_uses_field_mapping(monkeypatch) -> None:
    import datasets

    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return [{"page_id": 7, "body": "Mapped Hugging Face text", "heading": "Title"}]

    monkeypatch.setattr(
        datasets,
        "load_dataset",
        load_dataset,
    )
    config = SourceConfig(
        plugin="huggingface",
        params={"dataset": "owner/example", "split": "train", "revision": "abc123"},
        field_map={"id": "page_id", "text": "body", "title": "heading"},
    )
    document = next(create("sources", "huggingface", config).iter_documents())
    assert document.id == "7"
    assert document.title == "Title"
    assert calls[0][1]["revision"] == "abc123"
    assert "token" not in calls[0][1]


def test_huggingface_source_reads_configured_token_from_environment(monkeypatch) -> None:
    import datasets

    calls = []

    def load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return [{"id": "doc", "text": "Authenticated document."}]

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    monkeypatch.setenv("TEST_HF_SOURCE_TOKEN", "test-secret-from-environment")
    config = SourceConfig(
        plugin="huggingface",
        params={"dataset": "owner/private", "token_env": "TEST_HF_SOURCE_TOKEN"},
    )
    source = create("sources", "huggingface", config)

    assert next(source.iter_documents()).id == "doc"
    assert calls[0][1]["token"] == "test-secret-from-environment"
    assert "test-secret-from-environment" not in config.model_dump_json()
    assert "test-secret-from-environment" not in repr(source.__dict__)


@pytest.mark.parametrize("token", [None, "", "   "])
def test_huggingface_source_rejects_missing_configured_token(monkeypatch, token) -> None:
    import datasets

    def load_dataset(*args, **kwargs):
        pytest.fail("must reject the missing token before reading the dataset")

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    if token is None:
        monkeypatch.delenv("TEST_HF_SOURCE_TOKEN", raising=False)
    else:
        monkeypatch.setenv("TEST_HF_SOURCE_TOKEN", token)
    config = SourceConfig(
        plugin="huggingface",
        params={"dataset": "owner/private", "token_env": "TEST_HF_SOURCE_TOKEN"},
    )

    with pytest.raises(ValueError, match="non-empty environment variable 'TEST_HF_SOURCE_TOKEN'"):
        next(create("sources", "huggingface", config).iter_documents())
