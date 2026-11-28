"""Built-in profiles. A profile resolves to a complete ``LabelerConfig``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from dataset_task_labeler.config import DatasetConfig, EngineConfig, LabelerConfig, PilotConfig, PublishConfig


QWEN3_8B_FP8 = "Qwen/Qwen3-8B-FP8"
QWEN3_8B_FP8_REVISION = "220b46e3b2180893580a4454f21f22d3ebb187d3"
QWEN3_4B_FP8 = "Qwen/Qwen3-4B-Instruct-2507-FP8"
QWEN3_4B_FP8_REVISION = "8591804019c8b22094c3b5b4454e0edc05dffc98"
GEMMA4_31B_QAT = "google/gemma-4-31B-it-qat-w4a16-ct"
GEMMA4_31B_QAT_REVISION = "52f3f65bc7a02d555763bc923bd1d9094898219d"
MUSE_GLIMMER_30B_FP8 = "RedHatAI/Muse-Glimmer-30B-FP8-block"
MUSE_GLIMMER_30B_FP8_REVISION = "024ba7df2e23285cdb72616eb624c5b514ebceb1"
# Muse Glimmer needs vLLM >= 0.28 (the pipeline is pinned to 0.20); its replicas
# run with this interpreter: `uv venv .venv-muse-glimmer --python 3.12` and
# `uv pip install vllm==0.28.0 -e tools/dataset_task_labeler` in it.
MUSE_GLIMMER_PYTHON = Path(".venv-muse-glimmer/bin/python")
CUTIA_SFT_BASE_POOL_V1 = "br-llm-data/cutia-sft-base-pool-v1"
CUTIA_SFT_BASE_POOL_V1_REVISION = "c493037939378c2f232b344e1c6b510f44b84aa1"

FOUR_SINGLE_GPU_REPLICAS = ((0,), (1,), (2,), (3,))
# Measured with Qwen3-8B: mask 26 tokens, ids ~50 (up to ~75), named 141.
MAX_TOKENS = {"mask": 32, "ids": 96, "named": 192}


def qwen3_8b_fp8(output_format: str = "mask") -> EngineConfig:
    return EngineConfig(
        name=f"qwen3-8b-fp8/{output_format}",
        model=QWEN3_8B_FP8,
        revision=QWEN3_8B_FP8_REVISION,
        replicas=FOUR_SINGLE_GPU_REPLICAS,
        max_model_len=16_384,
        max_num_seqs=32,
        max_num_batched_tokens=16_384,
        gpu_memory_utilization=0.90,
        output_format=output_format,  # type: ignore[arg-type]
        max_tokens=MAX_TOKENS[output_format],
        enable_thinking=False,
    )


def qwen3_4b_fp8(output_format: str = "mask") -> EngineConfig:
    return EngineConfig(
        name=f"qwen3-4b-fp8/{output_format}",
        model=QWEN3_4B_FP8,
        revision=QWEN3_4B_FP8_REVISION,
        replicas=FOUR_SINGLE_GPU_REPLICAS,
        max_model_len=16_384,
        max_num_seqs=32,
        max_num_batched_tokens=16_384,
        gpu_memory_utilization=0.90,
        output_format=output_format,  # type: ignore[arg-type]
        max_tokens=MAX_TOKENS[output_format],
        enable_thinking=False,
    )


def gemma4_31b_review(layout: str = "tp4") -> EngineConfig:
    """Gemma 4 31B QAT as reviewer and long-context stage.

    TP=4 is the layout already used by the project. ``tp2x2`` runs two TP=2
    replicas; GPU2 and GPU3 share a PCIe host bridge, so they form one pair.

    On this host (IOMMU on, PCIe-only RTX 4000 Ada) CUDA reports peer access
    between GPUs but P2P transfers never complete: NCCL over P2P/CUMEM hangs
    in its first all-reduce, and vLLM's custom all-reduce relies on the same
    peer mappings. NCCL is kept on shared memory and the custom all-reduce
    off; TP=4 already chose that path by itself, TP=2 did not.
    """

    replicas = {"tp4": ((0, 1, 2, 3),), "tp2x2": ((0, 1), (2, 3))}[layout]
    # Two 20 GB GPUs leave 6.5 GiB of KV cache after the weights: vLLM caps a
    # TP=2 replica at ~169K tokens, so it judges documents beyond 131,072
    # tokens by their leading part (54 inputs in the corpus, against 30 at TP=4).
    max_model_len = {"tp4": 262_144, "tp2x2": 131_072}[layout]
    return EngineConfig(
        name=f"gemma4-31b-qat/{layout}",
        model=GEMMA4_31B_QAT,
        revision=GEMMA4_31B_QAT_REVISION,
        replicas=replicas,
        max_model_len=max_model_len,
        max_num_seqs=32,
        max_num_batched_tokens=16_384,
        gpu_memory_utilization=0.92,
        kv_cache_dtype="fp8",
        output_format="named",
        max_tokens=MAX_TOKENS["named"],
        enable_thinking=False,
        language_model_only=True,
        engine_args={"disable_custom_all_reduce": True},
        env={"NCCL_P2P_DISABLE": "1"},
    )


def muse_glimmer_30b_fp8(output_format: str = "named") -> EngineConfig:
    """Muse Glimmer 30B (dense, FP8 weights) as one TP=4 replica, answering without reasoning.

    The prompt ends on the model's final channel (``to=user``), so the answer
    grammar starts right away instead of after a reasoning block; the chat
    template still asks for low reasoning strength. Same NCCL settings as Gemma.
    """

    # absolute(), not resolve(): the venv's python is a symlink, and only its own path selects the venv.
    python = MUSE_GLIMMER_PYTHON.absolute()
    return EngineConfig(
        name=f"muse-glimmer-30b-fp8/{output_format}",
        model=MUSE_GLIMMER_30B_FP8,
        revision=MUSE_GLIMMER_30B_FP8_REVISION,
        replicas=((0, 1, 2, 3),),
        max_model_len=32_768,
        max_num_seqs=32,
        max_num_batched_tokens=16_384,
        gpu_memory_utilization=0.90,
        output_format=output_format,  # type: ignore[arg-type]
        max_tokens=MAX_TOKENS[output_format],
        enable_thinking=False,
        language_model_only=True,
        engine_args={"disable_custom_all_reduce": True},
        env={"NCCL_P2P_DISABLE": "1"},
        chat_template_kwargs={"reasoning_strength": "low"},
        answer_prefix=" to=user<|message|>",
        python=str(python),
    )


CANDIDATE_BUILDERS: dict[str, Callable[[], EngineConfig]] = {
    "qwen3-8b-fp8/mask": lambda: qwen3_8b_fp8("mask"),
    "qwen3-8b-fp8/ids": lambda: qwen3_8b_fp8("ids"),
    "qwen3-8b-fp8/named": lambda: qwen3_8b_fp8("named"),
    "qwen3-4b-fp8/mask": lambda: qwen3_4b_fp8("mask"),
    "qwen3-4b-fp8/ids": lambda: qwen3_4b_fp8("ids"),
    "qwen3-4b-fp8/named": lambda: qwen3_4b_fp8("named"),
    "gemma4-31b-qat/tp4": lambda: gemma4_31b_review("tp4"),
    "gemma4-31b-qat/tp2x2": lambda: gemma4_31b_review("tp2x2"),
    "muse-glimmer-30b-fp8/named": lambda: muse_glimmer_30b_fp8("named"),
}


def carolina_wikipedia26tf_high() -> LabelerConfig:
    candidates = {name: builder() for name, builder in CANDIDATE_BUILDERS.items()}
    return LabelerConfig(
        profile="carolina-wikipedia26tf-high",
        dataset=DatasetConfig(
            repo_id="br-llm-data/Carolina_Wikipedia26TF_HIGH",
            revision="795a07d1dbe6c80ce91000aef59577b878aff2aa",
            splits=("train", "validation"),
            label_splits=("train",),
            text_column="text",
            title_column="title",
            stratum_column="__source__",
            expected_rows={"train": 5_908_040, "validation": 310_784},
        ),
        output_column="sft_applicable_tasks",
        # Placeholder until `pilot --gold` records the chosen configuration.
        primary=candidates["qwen3-8b-fp8/named"],
        review=candidates["gemma4-31b-qat/tp4"],
        model_cache_dir=Path(".cache/sft-dataset-creator/models"),
        candidate_models=candidates,
        pilot=PilotConfig(candidates=(*PilotConfig().candidates, "muse-glimmer-30b-fp8/named")),
        # HF_ORG_TOKEN is the classic write token with access to br-llm-data;
        # the cached fine-grained token only writes to the user's namespace.
        publish=PublishConfig(token_env="HF_ORG_TOKEN"),
    )


def cutia_sft_base_pool_v1() -> LabelerConfig:
    """Label the published pool itself, so export and publication keep its rows.

    The selection pool's input ids refer to the Carolina run's SQLite index;
    they must not be used as a scope for this independent dataset. Its train
    split is already the ordered 300,000-document scope.
    """

    base = carolina_wikipedia26tf_high()
    return base.model_copy(
        update={
            "profile": "cutia-sft-base-pool-v1",
            "dataset": DatasetConfig(
                repo_id=CUTIA_SFT_BASE_POOL_V1,
                revision=CUTIA_SFT_BASE_POOL_V1_REVISION,
                splits=("train", "reserve"),
                label_splits=("train",),
                expected_rows={"train": 300_000, "reserve": 300_000},
            ),
            "primary": muse_glimmer_30b_fp8("named"),
            "review": gemma4_31b_review("tp2x2"),
            "publish": PublishConfig(
                staging_branch="task-labels-v2-staging",
                tag="task-labels-v2",
                token_env="HF_ORG_TOKEN",
            ),
        }
    )


PROFILES: dict[str, Callable[[], LabelerConfig]] = {
    "carolina-wikipedia26tf-high": carolina_wikipedia26tf_high,
    "cutia-sft-base-pool-v1": cutia_sft_base_pool_v1,
}


def resolve_profile(name: str) -> LabelerConfig:
    try:
        return PROFILES[name]()
    except KeyError as exc:
        known = ", ".join(sorted(PROFILES))
        raise ValueError(f"unknown profile {name!r}; known profiles: {known}") from exc
