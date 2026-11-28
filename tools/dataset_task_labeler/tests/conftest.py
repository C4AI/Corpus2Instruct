from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dataset_task_labeler.config import DatasetConfig, EngineConfig, LabelerConfig, PilotConfig, PublishConfig


SOURCES = ("wikipedia_rephrase_pt", "carolina", "wikipedia")
TOPICS = (
    "a Proclamação da República em 1889 e a Constituição de 1988",
    "o samba, o frevo e o carimbó como tradições musicais do Brasil",
    "a transferência da capital para Brasília, que levou à interiorização",
    "a fotossíntese, processo pelo qual plantas convertem luz em energia",
    "o Arduino, plataforma de desenvolvimento de código aberto",
    "a culinária mineira, com pão de queijo e feijão tropeiro",
)

README = """---
dataset_info:
  features:
  - name: meta
    dtype: string
  - name: text
    dtype: string
  - name: __source__
    dtype: string
  - name: __perplexity__
    dtype: float64
  - name: id
    dtype: string
  - name: title
    dtype: string
  splits:
  - name: train
    num_bytes: 1000
    num_examples: {train}
  - name: validation
    num_bytes: 100
    num_examples: {validation}
  download_size: 500
  dataset_size: 1100
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: validation
    path: data/validation-*
---
"""


def _text(index: int, marker: str = "") -> str:
    topic = TOPICS[index % len(TOPICS)]
    sentences = [f"O documento {index} trata de {topic}."]
    sentences += [f"Em {1800 + index % 200}, ocorreu um evento relacionado ao tema número {index}."] * (1 + index % 4)
    return " ".join(sentences) + (f" {marker}" if marker else "")


def _rows(start: int, count: int, markers: dict[int, str], duplicates: dict[int, int]) -> list[dict[str, Any]]:
    rows = []
    for index in range(start, start + count):
        source = SOURCES[index % len(SOURCES)]
        title = f"Artigo {index}" if source == "wikipedia" else ""
        text = _text(index, markers.get(index, ""))
        if index in duplicates:
            original = duplicates[index]
            text = _text(original, markers.get(original, ""))
            title = f"Artigo {original}" if SOURCES[original % len(SOURCES)] == "wikipedia" else ""
            source = SOURCES[original % len(SOURCES)]
        rows.append(
            {
                "meta": "<teiHeader/>" if source == "carolina" else "",
                "text": text,
                "__source__": source,
                "__perplexity__": float("nan"),
                "id": hashlib.sha256(f"row-{index}".encode()).hexdigest(),
                "title": title,
            }
        )
    return rows


SCHEMA = pa.schema(
    [
        ("meta", pa.string()),
        ("text", pa.string()),
        ("__source__", pa.string()),
        ("__perplexity__", pa.float64()),
        ("id", pa.string()),
        ("title", pa.string()),
    ],
    metadata={
        b"huggingface": json.dumps(
            {"info": {"features": {name: {"dtype": "string", "_type": "Value"} for name in ("meta", "text", "__source__", "id", "title")}}}
        ).encode()
    },
)


def build_dataset(
    root: Path,
    *,
    train_shards: int = 2,
    rows_per_shard: int = 24,
    validation_rows: int = 9,
    markers: dict[int, str] | None = None,
    duplicates: dict[int, int] | None = None,
) -> Path:
    markers = markers or {}
    duplicates = {5: 2} if duplicates is None else duplicates
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    for shard in range(train_shards):
        rows = _rows(shard * rows_per_shard, rows_per_shard, markers, duplicates)
        table = pa.Table.from_pylist(rows, schema=SCHEMA)
        pq.write_table(table, data / f"train-{shard:05d}-of-{train_shards:05d}.parquet", row_group_size=7)
    rows = _rows(10_000, validation_rows, {}, {})
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), data / "validation-00000-of-00001.parquet", row_group_size=4)
    (root / "README.md").write_text(
        README.format(train=train_shards * rows_per_shard, validation=validation_rows), encoding="utf-8"
    )
    return root


def fake_config(
    dataset_root: Path,
    tmp_path: Path,
    *,
    train_rows: int,
    validation_rows: int = 9,
    primary_len: int = 4096,
    review_len: int = 16384,
    primary_replicas: tuple[tuple[int, ...], ...] = ((0,), (1,)),
    delay: float = 0.0,
    block_rows: int = 8,
    max_attempts: int = 3,
) -> LabelerConfig:
    crash_dir = str(tmp_path / "crash-markers")
    primary = EngineConfig(
        name="fake-primary/mask",
        backend="fake",
        model="fake/primary",
        replicas=primary_replicas,
        max_model_len=primary_len,
        max_num_seqs=8,
        fake={"salt": "primary", "role": "primary", "crash_dir": crash_dir, "delay_seconds": delay, "batch": 4},
    )
    review = EngineConfig(
        name="fake-review/tp1",
        backend="fake",
        model="fake/review",
        replicas=((0,),),
        max_model_len=review_len,
        max_num_seqs=8,
        fake={"salt": "review", "role": "review", "crash_dir": crash_dir},
    )
    candidates = {
        "fake-primary/mask": primary,
        "fake-primary/ids": primary.model_copy(update={"name": "fake-primary/ids", "output_format": "ids", "max_tokens": 96}),
        "fake-primary/named": primary.model_copy(update={"name": "fake-primary/named", "output_format": "named", "max_tokens": 192}),
        "fake-review/tp1": review,
    }
    return LabelerConfig(
        profile="test",
        dataset=DatasetConfig(
            repo_id="test-org/fake-dataset",
            revision="0123456789abcdef0123456789abcdef01234567",
            local_path=dataset_root,
            expected_rows={"train": train_rows, "validation": validation_rows},
        ),
        primary=primary,
        review=review,
        model_cache_dir=tmp_path / "models",
        block_rows=block_rows,
        flush_rows=4,
        flush_seconds=0.2,
        max_attempts=max_attempts,
        max_worker_restarts=8,
        scan_workers=2,
        candidate_models=candidates,
        pilot=PilotConfig(
            seed=7,
            benchmark_rows=20,
            benchmark_chunk_rows=5,
            warmup_rows=4,
            annotation_docs=12,
            length_bands=(60, 90),
            rare_task_rate=0.45,
            rare_task_extra_docs=2,
            rare_task_max_tasks=2,
            sweep_rows=70,
            sweep_max_num_seqs=(4, 8),
            sweep_max_num_batched_tokens=(1024,),
            review_benchmark_rows=6,
            candidates=("fake-primary/named", "fake-primary/mask", "fake-primary/ids"),
            sweep_format="mask",
            review_candidates=("fake-review/tp1",),
        ),
        publish=PublishConfig(staging_branch="labels-staging", tag="labels-v1", token_env="TEST_HF_TOKEN"),
    )


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    return build_dataset(
        tmp_path / "dataset",
        markers={3: "⟦uncertain⟧", 11: "⟦uncertain⟧ ⟦still-uncertain⟧"},
    )


@pytest.fixture
def config(dataset_root: Path, tmp_path: Path) -> LabelerConfig:
    return fake_config(dataset_root, tmp_path, train_rows=48)
