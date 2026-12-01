from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    TypeAdapter,
    field_validator,
    model_validator,
)
from sft_dataset_creator.assigned.catalog import (
    ASSIGNED_PAIRS,
    ASSIGNED_RECIPE,
    KNOWN_BASE_CONTRACTS,
    TASK_LABELS_V2_VERSION,
    validate_base_task_ids,
)
from sft_dataset_creator.assigned.prompts import DEFAULT_STUDENT_SYSTEM_PROMPT
from sft_dataset_creator.prompts import CANONICAL_TASKS as _PROMPT_CANONICAL_TASKS


CANONICAL_TASKS = tuple(_PROMPT_CANONICAL_TASKS)
DOCUMENT_TASK_MATRIX = "document_task_matrix"
LOCAL_MODEL_PLACEHOLDER = "/CAMINHO/LOCAL/DO/MODELO"


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ComponentConfig(ConfigModel):
    plugin: str
    params: dict[str, Any] = Field(default_factory=dict)


class SourceConfig(ComponentConfig):
    field_map: dict[str, str] = Field(default_factory=dict)


class CorpusSelection(ConfigModel):
    count: int | None = Field(default=None, gt=0)
    fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int = 42
    strata: list[str] = Field(default_factory=list)
    filters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def exactly_one_size(self) -> "CorpusSelection":
        if (self.count is None) == (self.fraction is None):
            raise ValueError("selection must define exactly one of count or fraction")
        return self


class DistributionConfig(ConfigModel):
    counts: dict[str, int] | None = None
    weights: dict[str, float] | None = None

    @model_validator(mode="after")
    def exactly_one_distribution(self) -> "DistributionConfig":
        if (self.counts is None) == (self.weights is None):
            raise ValueError("distribution must define exactly one of counts or weights")
        values = self.counts if self.counts is not None else self.weights
        if not values or any(value <= 0 for value in values.values()):
            raise ValueError("distribution values must be positive")
        return self


class PerDocumentConfig(ConfigModel):
    minimum: int = Field(default=1, ge=0)
    maximum: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def validate_range(self) -> "PerDocumentConfig":
        if self.minimum > self.maximum:
            raise ValueError("per-document minimum cannot exceed maximum")
        return self


class TargetConfig(ConfigModel):
    examples: int = Field(gt=0)
    per_document: PerDocumentConfig = Field(default_factory=PerDocumentConfig)
    reserve_fraction: float = Field(default=0.25, ge=0.0, lt=1.0)
    same_document_attempts: int = Field(default=2, ge=1)
    max_attempts_per_slot: int = Field(default=3, ge=1)
    max_total_attempt_multiplier: float = Field(default=2.0, ge=1.0)
    chunk_size_characters: int = Field(default=8_000, ge=500)
    chunk_overlap_characters: int = Field(default=400, ge=0)

    @model_validator(mode="after")
    def validate_chunking(self) -> "TargetConfig":
        if self.chunk_overlap_characters >= self.chunk_size_characters:
            raise ValueError("chunk overlap must be smaller than chunk size")
        return self


class MatrixTargetConfig(ConfigModel):
    max_attempts_per_slot: int = Field(default=3, ge=1)


class CompositionConfig(ConfigModel):
    tasks: DistributionConfig = Field(
        default_factory=lambda: DistributionConfig(
            weights={
                "closed_qa": 0.25,
                "summarization": 0.20,
                "information_extraction": 0.20,
                "concept_explanation": 0.20,
                "classification": 0.15,
            }
        )
    )
    difficulties: DistributionConfig = Field(
        default_factory=lambda: DistributionConfig(weights={"easy": 0.25, "medium": 0.50, "hard": 0.25})
    )
    grounding_required: Literal[True] = True


class BatchingConfig(ConfigModel):
    mode: Literal["auto", "async", "sequential"] = "auto"
    max_inflight_requests: int = Field(default=32, ge=1)
    queue_capacity: int = Field(default=64, ge=1)
    preparation_batch_size: int = Field(default=128, ge=1)
    request_timeout_seconds: float = Field(default=900.0, gt=0.0)

    @model_validator(mode="after")
    def validate_queue_capacity(self) -> "BatchingConfig":
        if self.queue_capacity < self.max_inflight_requests:
            raise ValueError("batching queue_capacity cannot be smaller than max_inflight_requests")
        return self


class GenerationConfig(ComponentConfig):
    model: str
    model_revision: str | None = None
    context_window: int = Field(default=65_536, gt=0)
    max_input_tokens: int = Field(default=53_248, gt=0)
    max_output_tokens: int = Field(default=4_096, gt=0)
    temperature: float = Field(default=0.1, ge=0.0)
    batching: BatchingConfig = Field(default_factory=BatchingConfig)

    def require_ready(self) -> None:
        """Keep local templates preparable without making them executable."""
        if self.plugin == "vllm_local" and self.model == LOCAL_MODEL_PLACEHOLDER:
            raise ValueError(
                "generation.model ainda está pendente: substitua "
                f"{LOCAL_MODEL_PLACEHOLDER} pelo caminho do modelo escolhido "
                "antes de planejar ou executar a geração local."
            )

    @model_validator(mode="after")
    def validate_context_budget(self) -> "GenerationConfig":
        if self.max_input_tokens + self.max_output_tokens > self.context_window:
            raise ValueError("input and output token budgets exceed context window")
        return self


class RoutingConfig(ConfigModel):
    audit_fraction: float = Field(default=0.10, ge=0.0, le=1.0)
    judge_hard_tasks: bool = True
    judge_truncated_context: bool = True
    judge_high_risk: bool = True
    judge_weak_grounding: bool = True


class AcceptanceConfig(ConfigModel):
    overall_score: float = Field(default=4.0, ge=0.0, le=5.0)
    grounding_score: float = Field(default=4.0, ge=0.0, le=5.0)


class EvaluationConfig(ConfigModel):
    plugin: str = "composite"
    deterministic: Literal[True] = True
    # Legacy field accepted for older resolved configs; the engine ignores it.
    llm: GenerationConfig | None = None
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    acceptance: AcceptanceConfig = Field(default_factory=AcceptanceConfig)
    # Retained only so resolved configurations from pre-0.4 runs keep their hashes.
    near_duplicate_threshold: float = Field(default=0.92, gt=0.0, le=1.0)


class SplitConfig(ConfigModel):
    train: float = Field(default=1.0, ge=0.0, le=1.0)
    validation: float = Field(default=0.0, ge=0.0, le=1.0)
    test: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def sum_to_one(self) -> "SplitConfig":
        if abs(self.train + self.validation + self.test - 1.0) > 1e-6:
            raise ValueError("split ratios must sum to 1")
        return self


class OutputConfig(ConfigModel):
    formats: list[Literal["messages", "prompt_completion", "alpaca"]] = Field(
        default_factory=lambda: ["messages", "prompt_completion", "alpaca"]
    )
    containers: list[Literal["jsonl", "parquet"]] = Field(default_factory=lambda: ["jsonl"])
    splits: SplitConfig = Field(default_factory=SplitConfig)


class CheckpointConfig(ConfigModel):
    enabled: bool = True
    formats: list[Literal["canonical", "messages", "prompt_completion", "alpaca"]] = Field(
        default_factory=lambda: ["canonical", "messages", "prompt_completion", "alpaca"]
    )
    shard_size: int = Field(default=10_000, ge=1)
    progress_interval_seconds: float = Field(default=15.0, gt=0.0)
    scheduler_batch_size: int = Field(default=4_096, ge=1)
    document_cache_size: int = Field(default=2_048, ge=1)
    attempt_storage: Literal["compact", "full"] = "compact"


class RuntimeConfig(ConfigModel):
    run_root: Path = Path("runs")
    cache_dir: Path = Path(".cache/sft-dataset-creator")
    store_model_io: bool | None = None
    fail_on_partial: bool = True
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)

    @field_validator("run_root", "cache_dir", mode="before")
    @classmethod
    def expand_path(cls, value: Any) -> Path:
        return Path(value).expanduser()

    @model_validator(mode="after")
    def apply_legacy_model_io(self) -> "RuntimeConfig":
        if self.store_model_io is True:
            self.checkpoint.attempt_storage = "full"
        elif self.store_model_io is False and self.checkpoint.attempt_storage == "full":
            self.checkpoint.attempt_storage = "compact"
        return self


class PublishConfig(ConfigModel):
    repo_id: str | None = None
    private: bool = True
    token_env: str = "HF_TOKEN"


class ProjectConfig(ConfigModel):
    name: str
    language: str = "en"
    profile: str | None = None
    source: SourceConfig
    selection: CorpusSelection
    target: TargetConfig
    composition: CompositionConfig = Field(default_factory=CompositionConfig)
    generation: GenerationConfig
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    publish: PublishConfig = Field(default_factory=PublishConfig)
    _canonical_source_payload: dict[str, Any] | None = PrivateAttr(default=None)

    def canonical_json(self) -> str:
        payload = (
            deepcopy(self._canonical_source_payload)
            if self._canonical_source_payload is not None
            else self.model_dump(mode="json")
        )
        target = payload["target"]
        if target.get("chunk_size_characters") == 8_000:
            target.pop("chunk_size_characters", None)
        if target.get("chunk_overlap_characters") == 400:
            target.pop("chunk_overlap_characters", None)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def model_copy(
        self,
        *,
        update: dict[str, Any] | None = None,
        deep: bool = False,
    ) -> "ProjectConfig":
        copied = super().model_copy(update=update, deep=deep)
        if update:
            copied._canonical_source_payload = None
        return copied


class MatrixProjectConfig(ConfigModel):
    planning_mode: Literal["document_task_matrix"] = DOCUMENT_TASK_MATRIX
    name: str
    language: Literal["pt-BR"] = "pt-BR"
    profile: str | None = None
    source: SourceConfig
    selection: CorpusSelection
    target: MatrixTargetConfig = Field(default_factory=MatrixTargetConfig)
    task_names: list[str] = Field(default_factory=lambda: list(CANONICAL_TASKS))
    generation: GenerationConfig
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    publish: PublishConfig = Field(default_factory=PublishConfig)

    @field_validator("task_names")
    @classmethod
    def validate_task_names(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("matrix planning requires at least one task")
        normalized = [str(name).strip() for name in value]
        if any(not name for name in normalized):
            raise ValueError("matrix task names cannot be empty")
        if len(set(normalized)) != len(normalized):
            raise ValueError("matrix task names must be unique")
        unknown = sorted(set(normalized) - set(CANONICAL_TASKS))
        if unknown:
            raise ValueError(f"unknown matrix task name(s): {', '.join(unknown)}")
        selected = set(normalized)
        return [name for name in CANONICAL_TASKS if name in selected]

    def canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class InputContractConfig(ConfigModel):
    """Contract agreed with the external process that prepares the base.

    The base is already selected, labeled and materialized. Each row carries
    its document ID, its text (or a reference to it) and the list of task IDs
    assigned to it. ``task_ids`` lists every ID the base may contain; a task
    outside this list is an input error, never a reason to add a task.
    """

    task_field: str = "sft_applicable_tasks"
    # The labeler's current taxonomy; use task-labels-v1 for bases labeled before it.
    taxonomy_version: str = TASK_LABELS_V2_VERSION
    # Omit to use the IDs of a known taxonomy (task-labels-v1 or task-labels-v2).
    task_ids: list[str] | None = None
    variant_field: str | None = None
    difficulty_field: str | None = None
    text_ref_field: str | None = None
    text_ref_root: Path | None = None
    generator_metadata_fields: list[str] = Field(default_factory=list)

    @field_validator("task_ids")
    @classmethod
    def validate_task_ids(cls, value: list[str] | None) -> list[str] | None:
        return None if value is None else validate_base_task_ids(value)

    @model_validator(mode="after")
    def resolve_task_ids(self) -> "InputContractConfig":
        if self.task_ids is None:
            known = KNOWN_BASE_CONTRACTS.get(self.taxonomy_version)
            if known is None:
                raise ValueError(
                    f"declare input_contract.task_ids for taxonomy {self.taxonomy_version!r}; "
                    f"known taxonomies: {', '.join(sorted(KNOWN_BASE_CONTRACTS))}"
                )
            self.task_ids = list(known)
        return self

    @field_validator("text_ref_root", mode="before")
    @classmethod
    def expand_root(cls, value: Any) -> Path | None:
        return None if value in (None, "") else Path(value).expanduser()


class StudentConfig(ConfigModel):
    """Target checkpoint whose chat template the exported conversations follow."""

    checkpoint: str = "Qwen/Qwen3-4B-Instruct-2507"
    checkpoint_revision: str | None = None
    chat_template_sha256: str | None = None
    chat_template_source: str | None = None
    # Only reasoning/numerical_reasoning use think blocks. Explicit direct
    # preserves the presentation of previously resolved assigned-v1 runs.
    reasoning_style: Literal["direct", "think"] = "think"
    system_prompt: str = DEFAULT_STUDENT_SYSTEM_PROMPT

    @field_validator("system_prompt")
    @classmethod
    def clean_system_prompt(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("student system_prompt must be non-blank without outer whitespace")
        return value


class AssignedProjectConfig(ConfigModel):
    """Generation from externally assigned document-task pairs (recipe ``assigned-v1``).

    There is no selection block: the run consumes the base's assignments
    directly, one candidate per pair, without diversity selection, classifier
    or expansion to every task.
    """

    planning_mode: Literal["assigned_pairs"] = ASSIGNED_PAIRS
    recipe: Literal["assigned-v1"] = ASSIGNED_RECIPE
    name: str
    language: Literal["pt-BR"] = "pt-BR"
    seed: int = 42
    source: SourceConfig
    input_contract: InputContractConfig = Field(default_factory=InputContractConfig)
    student: StudentConfig = Field(default_factory=StudentConfig)
    target: MatrixTargetConfig = Field(default_factory=MatrixTargetConfig)
    generation: GenerationConfig
    # Retained for resolved-config compatibility. assigned-v1 ignores these
    # legacy judge/routing/score settings and validates format + duplicates only.
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    publish: PublishConfig = Field(default_factory=PublishConfig)

    def canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


AnyProjectConfig = ProjectConfig | MatrixProjectConfig | AssignedProjectConfig


def config_seed(config: AnyProjectConfig) -> int:
    selection = getattr(config, "selection", None)
    return int(selection.seed) if selection is not None else int(getattr(config, "seed", 42))


def load_config(path: str | Path) -> AnyProjectConfig:
    config_path = Path(path)
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON configuration at {config_path}: {exc}") from exc
    if payload.get("planning_mode") == DOCUMENT_TASK_MATRIX:
        config: AnyProjectConfig = MatrixProjectConfig.model_validate(payload)
    elif payload.get("planning_mode") == ASSIGNED_PAIRS:
        config = AssignedProjectConfig.model_validate(payload)
    else:
        config = ProjectConfig.model_validate(payload)
        config._canonical_source_payload = deepcopy(payload)
    if config.generation.plugin == "openai_api":
        from sft_dataset_creator.openai_api import openai_params

        openai_params(config.generation)
    return config


def save_config(config: AnyProjectConfig, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(config, ProjectConfig) and config._canonical_source_payload is not None:
        payload = config._canonical_source_payload
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    else:
        serialized = config.model_dump_json(indent=2)
        if isinstance(config, ProjectConfig):
            config._canonical_source_payload = config.model_dump(mode="json")
    target.write_text(serialized, encoding="utf-8")
    return target


def write_config_schema(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(TypeAdapter(AnyProjectConfig).json_schema(), indent=2),
        encoding="utf-8",
    )
    return target


def gemma_cluster_preset(
    *,
    name: str,
    source: SourceConfig,
    selection: CorpusSelection,
    examples: int,
    language: str = "en",
    profile: str | None = None,
) -> ProjectConfig:
    return ProjectConfig(
        name=name,
        language=language,
        profile=profile,
        source=source,
        selection=selection,
        target=TargetConfig(examples=examples),
        generation=GenerationConfig(
            plugin="vllm_local",
            model="google/gemma-4-31B-it-qat-w4a16-ct",
            context_window=262_144,
            max_input_tokens=258_048,
            max_output_tokens=4_096,
            batching=BatchingConfig(mode="async", max_inflight_requests=1),
            params={
                "tensor_parallel_size": 4,
                "gpu_memory_utilization": 0.92,
                "quantization": "compressed-tensors",
                "kv_cache_dtype": "fp8",
                "enable_thinking": True,
                "max_num_seqs": 1,
                "max_num_batched_tokens": 16_384,
                "enable_chunked_prefill": True,
                "enable_prefix_caching": True,
            },
        ),
        evaluation=EvaluationConfig(),
    )
