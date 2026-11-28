"""Resolved labeler configuration, profiles and stage fingerprints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dataset_task_labeler.prompts import PROMPT_VERSION, prompt_fingerprint
from dataset_task_labeler.taxonomy import OUTPUT_FORMATS, TAXONOMY_VERSION, taxonomy_fingerprint


CONFIG_FILE = "labeler.json"
CONFIG_VERSION = 1


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetConfig(StrictModel):
    repo_id: str
    revision: str = Field(min_length=40, max_length=40)
    splits: tuple[str, ...] = ("train", "validation")
    label_splits: tuple[str, ...] = ("train",)
    text_column: str = "text"
    title_column: str | None = "title"
    stratum_column: str | None = "__source__"
    file_glob: str = "data/{split}-*.parquet"
    expected_rows: dict[str, int] = Field(default_factory=dict)
    local_path: Path | None = None
    """Read shards from this directory instead of downloading (tests, offline copies)."""

    @field_validator("revision")
    @classmethod
    def full_sha(cls, value: str) -> str:
        if any(character not in "0123456789abcdef" for character in value):
            raise ValueError("dataset revision must be a full lowercase commit SHA")
        return value

    @model_validator(mode="after")
    def label_splits_are_known(self) -> "DatasetConfig":
        unknown = set(self.label_splits) - set(self.splits)
        if unknown:
            raise ValueError(f"label_splits not in splits: {sorted(unknown)}")
        return self


class EngineConfig(StrictModel):
    """One model stage. ``replicas`` lists the GPU ids each replica owns."""

    name: str
    backend: Literal["vllm", "fake"] = "vllm"
    model: str
    revision: str | None = None
    tokenizer: str | None = None
    replicas: tuple[tuple[int, ...], ...] = ((0,), (1,), (2,), (3,))
    max_model_len: int = 16_384
    max_num_seqs: int = 32
    max_num_batched_tokens: int = 16_384
    gpu_memory_utilization: float = 0.90
    kv_cache_dtype: str = "auto"
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    enforce_eager: bool = False
    output_format: Literal["mask", "ids", "named"] = "mask"
    max_tokens: int = 32
    enable_thinking: bool = False
    language_model_only: bool = False
    engine_args: dict[str, Any] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    """Environment of the replica processes (e.g. NCCL transport settings); not part of the label identity."""
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    """Extra chat template variables (e.g. ``reasoning_strength``); part of the prompt, so of the label identity."""
    answer_prefix: str = ""
    """Text appended after the generation prompt, such as the header of a model's final-answer channel."""
    python: str | None = None
    """Interpreter for the replicas (a virtualenv with another vLLM); ``None`` uses the running one."""
    fake: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_layout(self) -> "EngineConfig":
        if not self.replicas:
            raise ValueError("at least one replica is required")
        sizes = {len(group) for group in self.replicas}
        if len(sizes) != 1 or 0 in sizes:
            raise ValueError("every replica must own the same, non-zero number of GPUs")
        used = [gpu for group in self.replicas for gpu in group]
        if len(used) != len(set(used)):
            raise ValueError("a GPU cannot belong to two replicas")
        if self.output_format not in OUTPUT_FORMATS:
            raise ValueError(f"unknown output format: {self.output_format}")
        minimum = {"mask": 26, "ids": 16, "named": 160}[self.output_format]
        if self.max_tokens < minimum:
            raise ValueError("max_tokens is too small for the output format")
        return self

    @property
    def tensor_parallel_size(self) -> int:
        return len(self.replicas[0])

    @property
    def prompt_budget(self) -> int:
        """Largest prompt, in tokens, that still leaves room for the completion."""

        return self.max_model_len - self.max_tokens

    def label_fingerprint(self, dataset_revision: str) -> str:
        """Identity of the labels this stage produces.

        Throughput settings (replicas, batch sizes, memory) are left out on
        purpose: they do not change the decision for a given prompt, so a
        resumed run may retune them and still reuse stored results.
        """

        payload = {
            "dataset_revision": dataset_revision,
            "backend": self.backend,
            "model": self.model,
            "revision": self.revision,
            "tokenizer": self.tokenizer,
            "output_format": self.output_format,
            "max_tokens": self.max_tokens,
            "enable_thinking": self.enable_thinking,
            "decoding": "greedy",
            "prompt": prompt_fingerprint(self.output_format),
            "prompt_version": PROMPT_VERSION,
            "taxonomy": taxonomy_fingerprint(),
            "taxonomy_version": TAXONOMY_VERSION,
            "fake": self.fake if self.backend == "fake" else None,
        }
        # Added only when set, so engines that do not use them keep their identity.
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        if self.answer_prefix:
            payload["answer_prefix"] = self.answer_prefix
        return _digest(payload)


class PilotConfig(StrictModel):
    seed: int = 20261127
    benchmark_rows: int = 10_000
    warmup_rows: int = 256
    benchmark_chunk_rows: int = 1_000
    """The benchmark reads consecutive rows from random positions, as production does."""
    annotation_docs: int = 400
    length_bands: tuple[int, ...] = (512, 1024, 2048)
    """Upper bounds, in document tokens, of the first bands; the last band is open."""
    rare_task_rate: float = 0.10
    rare_task_extra_docs: int = 10
    rare_task_max_tasks: int = 8
    calibration_fraction: float = 0.5
    precision_target: float = 0.90
    recall_target: float = 0.85
    rare_task_floor_precision: float = 0.80
    rare_task_floor_recall: float = 0.70
    long_text_tolerance: float = 0.05
    sweep_rows: int = 600
    sweep_max_num_seqs: tuple[int, ...] = (16, 32, 64)
    sweep_max_num_batched_tokens: tuple[int, ...] = (8_192, 16_384, 32_768)
    review_benchmark_rows: int = 1_000
    candidates: tuple[str, ...] = (
        "qwen3-8b-fp8/named",
        "qwen3-8b-fp8/ids",
        "qwen3-8b-fp8/mask",
        "qwen3-4b-fp8/named",
        "qwen3-4b-fp8/ids",
        "qwen3-4b-fp8/mask",
    )
    """The first candidate also selects rare tasks and the long-document list."""
    sweep_format: str = "named"
    review_candidates: tuple[str, ...] = ("gemma4-31b-qat/tp4", "gemma4-31b-qat/tp2x2")
    """Reviewer layouts to benchmark; the first one also labels the annotation sample (reference)."""


class PublishConfig(StrictModel):
    staging_branch: str = "task-labels-v1-staging"
    tag: str = "task-labels-v1"
    token_env: str = "HF_TOKEN"
    row_group_policy: Literal["preserve"] = "preserve"


class LabelerConfig(StrictModel):
    version: int = CONFIG_VERSION
    profile: str | None = None
    dataset: DatasetConfig
    output_column: str = "sft_applicable_tasks"
    primary: EngineConfig
    review: EngineConfig
    model_cache_dir: Path = Path(".cache/sft-dataset-creator/models")
    block_rows: int = 4_000
    max_outstanding_blocks: int = 2
    flush_rows: int = 256
    flush_seconds: float = 5.0
    max_attempts: int = 3
    max_worker_restarts: int = 10
    scan_workers: int = 8
    candidate_models: dict[str, EngineConfig] = Field(default_factory=dict)
    pilot: PilotConfig = Field(default_factory=PilotConfig)
    publish: PublishConfig = Field(default_factory=PublishConfig)

    @model_validator(mode="after")
    def review_fits_long_documents(self) -> "LabelerConfig":
        if self.review.max_model_len < self.primary.max_model_len:
            raise ValueError("the review/long-context stage needs a context at least as long as the primary stage")
        return self

    def fingerprints(self) -> dict[str, str]:
        return {
            "primary": self.primary.label_fingerprint(self.dataset.revision),
            "review": self.review.label_fingerprint(self.dataset.revision),
        }


def _digest(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_config(work_dir: Path) -> LabelerConfig:
    path = work_dir / CONFIG_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; start with `pilot --profile ...` or `run --profile ...`")
    return LabelerConfig.model_validate_json(path.read_text(encoding="utf-8"))


def save_config(config: LabelerConfig, work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / CONFIG_FILE
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    temporary.replace(path)
    return path


def compare_identity(stored: LabelerConfig, requested: LabelerConfig) -> list[str]:
    """Differences that would make stored results incompatible or ambiguous."""

    problems: list[str] = []
    if stored.dataset.repo_id != requested.dataset.repo_id:
        problems.append(f"dataset repo {stored.dataset.repo_id} != {requested.dataset.repo_id}")
    if stored.dataset.revision != requested.dataset.revision:
        problems.append(f"dataset revision {stored.dataset.revision} != {requested.dataset.revision}")
    if stored.output_column != requested.output_column:
        problems.append(f"output column {stored.output_column} != {requested.output_column}")
    for stage in ("primary", "review"):
        before = getattr(stored, stage).label_fingerprint(stored.dataset.revision)
        after = getattr(requested, stage).label_fingerprint(requested.dataset.revision)
        if before != after:
            problems.append(f"{stage} model, prompt or taxonomy changed")
    return problems
