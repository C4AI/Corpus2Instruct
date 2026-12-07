"""Engine sizing happens on the host that runs the plan, not the one that wrote it.

Plans are routinely written on a login node with no GPU and executed on a DGX or
a workstation. These tests pin the split: the plan owns the window (content),
the host owns concurrency and parallelism (speed).
"""

from __future__ import annotations

import pytest

from corpus2instruct.config import BatchingConfig, GenerationConfig
from corpus2instruct.hardware import GpuInfo, ModelShape, Topology
from corpus2instruct.runtime_engine import EngineSizingError, derive_runtime_generation


GIB = 1024**3
TASKS = 25


def _host(count: int, gib: float, capability=(9, 0), link: str = "nvlink") -> Topology:
    return Topology(
        tuple(
            GpuInfo(index, f"GPU-{index}", "test-gpu", int(gib * GIB), int(gib * GIB), capability, "580")
            for index in range(count)
        ),
        link if count > 1 else "none",
    )


@pytest.fixture
def gemma4() -> ModelShape:
    return ModelShape(
        name="google/gemma-4-31B-it-qat-w4a16-ct",
        num_hidden_layers=60,
        num_attention_heads=32,
        num_key_value_heads=16,
        head_dim=256,
        max_position_embeddings=262_144,
        weight_bytes=int(21.7 * GIB),
        quantization="compressed-tensors",
        layer_types=tuple("full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(60)),
        sliding_window=1024,
        num_global_key_value_heads=4,
        global_head_dim=512,
        k_eq_v=True,
    )


def _generation(window: int = 131_072, **params) -> GenerationConfig:
    return GenerationConfig(
        plugin="vllm_local",
        model="google/gemma-4-31B-it-qat-w4a16-ct",
        context_window=window,
        max_input_tokens=window - 4_096 - 512,
        max_output_tokens=4_096,
        params={"download_dir": "/cache/models", **params},
    )


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch) -> None:
    for name in ("SFT_TP_SIZE", "SFT_MAX_NUM_SEQS", "SFT_MAX_MODEL_LEN", "SFT_GPU_MEMORY_UTILIZATION",
                 "SFT_KV_CACHE_DTYPE", "SFT_MODEL_WEIGHT_GIB", "SFT_DP_SIZE", "SFT_EXPERT_PARALLEL",
                 "SFT_MAX_NUM_BATCHED_TOKENS", "SFT_ASYNC_SCHEDULING", "SFT_ALL2ALL_BACKEND",
                 "SFT_MAX_CUDAGRAPH_CAPTURE_SIZE", "SFT_SCHEDULING_POLICY"):
        monkeypatch.delenv(name, raising=False)


def test_a_fresh_plan_is_sized_for_the_host(gemma4) -> None:
    runtime, record = derive_runtime_generation(
        _generation(), tasks_per_document=TASKS, topology=_host(1, 79.6), shape=gemma4
    )
    assert record["derived"] is True
    assert runtime.params["max_num_seqs"] == TASKS
    assert runtime.params["tensor_parallel_size"] == 1
    # The client keeps as many requests in flight as the engine can batch.
    assert runtime.batching.max_inflight_requests == TASKS
    # Chunks hold whole document groups.
    assert runtime.batching.preparation_batch_size % TASKS == 0


def test_the_plan_window_is_never_changed_by_the_host(gemma4) -> None:
    generation = _generation(window=65_536)
    runtime, record = derive_runtime_generation(
        generation, tasks_per_document=TASKS, topology=_host(1, 79.6), shape=gemma4
    )
    assert runtime.context_window == 65_536
    assert runtime.max_input_tokens == generation.max_input_tokens
    assert record["engine"]["max_model_len"] == 65_536


def test_a_small_host_gives_up_concurrency_not_window(gemma4) -> None:
    runtime, _record = derive_runtime_generation(
        _generation(window=80_000), tasks_per_document=TASKS, topology=_host(1, 31.4, (12, 0)), shape=gemma4
    )
    assert runtime.context_window == 80_000
    assert 1 <= runtime.params["max_num_seqs"] < TASKS


def test_a_host_that_cannot_hold_the_window_refuses_with_a_remedy(gemma4) -> None:
    with pytest.raises(EngineSizingError, match="context-profile"):
        derive_runtime_generation(
            _generation(window=258_048), tasks_per_document=TASKS, topology=_host(1, 31.4, (12, 0)), shape=gemma4
        )


def test_values_written_in_the_plan_win(gemma4) -> None:
    """Plans made with the old preset resume exactly as they were planned."""
    old_preset = _generation(max_num_seqs=1, tensor_parallel_size=4)
    old_preset = old_preset.model_copy(update={"batching": BatchingConfig(max_inflight_requests=1)})
    runtime, record = derive_runtime_generation(
        old_preset, tasks_per_document=TASKS, topology=_host(4, 79.6), shape=gemma4
    )
    assert runtime.params["max_num_seqs"] == 1
    assert runtime.params["tensor_parallel_size"] == 4
    assert runtime.batching.max_inflight_requests == 1
    assert record["pinned_by_plan"] == ["max_num_seqs", "tensor_parallel_size"]


def test_environment_overrides_sit_between_plan_and_derivation(gemma4, monkeypatch) -> None:
    monkeypatch.setenv("SFT_MAX_NUM_SEQS", "8")
    runtime, record = derive_runtime_generation(
        _generation(), tasks_per_document=TASKS, topology=_host(1, 79.6), shape=gemma4
    )
    assert runtime.params["max_num_seqs"] == 8
    assert "max_num_seqs" in record["pinned_by_environment"]


def test_idle_gpus_under_one_engine_are_called_out(gemma4) -> None:
    _runtime, record = derive_runtime_generation(
        _generation(), tasks_per_document=TASKS, topology=_host(4, 79.6), shape=gemma4
    )
    assert any("sit idle" in warning for warning in record["warnings"])


def test_without_a_gpu_the_plan_passes_through(gemma4) -> None:
    generation = _generation()
    runtime, record = derive_runtime_generation(
        generation, tasks_per_document=TASKS, topology=Topology((), "none"), shape=gemma4
    )
    assert runtime == generation
    assert record["derived"] is False


def test_remote_backends_are_not_touched() -> None:
    generation = GenerationConfig(plugin="openai_compatible", model="any", params={"base_url": "http://x/v1"})
    runtime, record = derive_runtime_generation(generation, tasks_per_document=TASKS)
    assert runtime == generation
    assert record["derived"] is False


def test_sequential_mode_is_respected(gemma4) -> None:
    generation = _generation().model_copy(
        update={"batching": BatchingConfig(mode="sequential", max_inflight_requests=1)}
    )
    runtime, _record = derive_runtime_generation(
        generation, tasks_per_document=TASKS, topology=_host(1, 79.6), shape=gemma4
    )
    assert runtime.batching.mode == "sequential"


@pytest.fixture
def qwen3_235b() -> ModelShape:
    return ModelShape(
        name="Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
        num_hidden_layers=94,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=262_144,
        weight_bytes=int(221 * GIB),
        quantization="fp8",
    )


def _qwen_generation(**params) -> GenerationConfig:
    return GenerationConfig(
        plugin="vllm_local",
        model="Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
        context_window=32_768,
        max_input_tokens=16_384,
        max_output_tokens=16_384,
        params=params,
    )


def test_data_and_expert_parallel_come_from_the_environment(qwen3_235b, monkeypatch) -> None:
    """DP2 x TP4 with the experts over all 8 GPUs: 29 GiB of weights per GPU
    instead of 55 GiB under TP4 alone, so 2.8x the KV cache (DGX, 02/12/2026)."""
    monkeypatch.setenv("SFT_TP_SIZE", "4")
    monkeypatch.setenv("SFT_DP_SIZE", "2")
    monkeypatch.setenv("SFT_EXPERT_PARALLEL", "1")
    monkeypatch.setenv("SFT_MAX_NUM_SEQS", "512")

    runtime, record = derive_runtime_generation(
        _qwen_generation(), tasks_per_document=20, topology=_host(8, 79.6), shape=qwen3_235b
    )

    assert runtime.params["tensor_parallel_size"] == 4
    assert runtime.params["data_parallel_size"] == 2
    assert runtime.params["enable_expert_parallel"] is True
    # Pinned in the environment, not shrunk to the worst case of 16,384 output
    # tokens for every sequence at once.
    assert runtime.params["max_num_seqs"] == 512
    # One engine core per data parallel rank, each batching max_num_seqs.
    assert runtime.batching.max_inflight_requests == 1_024
    assert not any("idle" in warning for warning in record["warnings"])
    assert not any("does not evenly divide" in warning for warning in record["warnings"])


def test_data_parallel_without_a_pinned_tensor_parallel_size_is_refused(qwen3_235b, monkeypatch) -> None:
    monkeypatch.setenv("SFT_DP_SIZE", "2")
    with pytest.raises(EngineSizingError, match="SFT_TP_SIZE"):
        derive_runtime_generation(
            _qwen_generation(), tasks_per_document=20, topology=_host(8, 79.6), shape=qwen3_235b
        )


def test_without_data_parallel_no_layout_key_reaches_vllm(qwen3_235b, monkeypatch) -> None:
    monkeypatch.setenv("SFT_TP_SIZE", "4")
    monkeypatch.setenv("SFT_MAX_NUM_SEQS", "256")

    runtime, _record = derive_runtime_generation(
        _qwen_generation(), tasks_per_document=20, topology=_host(4, 79.6), shape=qwen3_235b
    )

    assert runtime.params["tensor_parallel_size"] == 4
    assert "data_parallel_size" not in runtime.params
    assert "enable_expert_parallel" not in runtime.params
    assert "max_cudagraph_capture_size" not in runtime.params
    assert runtime.params["max_num_seqs"] == 256
    assert runtime.batching.max_inflight_requests == 256


def _dp8(monkeypatch) -> None:
    monkeypatch.setenv("SFT_TP_SIZE", "1")
    monkeypatch.setenv("SFT_DP_SIZE", "8")
    monkeypatch.setenv("SFT_EXPERT_PARALLEL", "1")
    monkeypatch.setenv("SFT_MAX_NUM_SEQS", "192")


def test_under_data_parallel_every_step_fits_a_cuda_graph(qwen3_235b, monkeypatch) -> None:
    """One rank's step past the largest graph sends every rank eager: the
    DP8 run with 4,096-token steps spent ~150 ms per step (CutIA, 02/12/2026)."""
    _dp8(monkeypatch)

    runtime, record = derive_runtime_generation(
        _qwen_generation(), tasks_per_document=20, topology=_host(8, 79.6), shape=qwen3_235b
    )

    # Two tokens per running sequence, as vLLM sizes its graphs by default.
    assert runtime.params["max_num_batched_tokens"] == 384
    assert runtime.params["max_cudagraph_capture_size"] == 384
    assert record["engine"]["max_cudagraph_capture_size"] == 384
    assert not any("CUDA graph" in warning for warning in record["warnings"])


def test_the_default_step_budget_is_capped_but_holds_every_running_sequence(qwen3_235b, monkeypatch) -> None:
    _dp8(monkeypatch)
    monkeypatch.setenv("SFT_MAX_NUM_SEQS", "320")
    runtime, _record = derive_runtime_generation(
        _qwen_generation(), tasks_per_document=20, topology=_host(8, 79.6), shape=qwen3_235b
    )
    assert runtime.params["max_num_batched_tokens"] == 512

    monkeypatch.setenv("SFT_MAX_NUM_SEQS", "768")
    runtime, _record = derive_runtime_generation(
        _qwen_generation(), tasks_per_document=20, topology=_host(8, 79.6), shape=qwen3_235b
    )
    assert runtime.params["max_num_batched_tokens"] == 768
    assert runtime.params["max_cudagraph_capture_size"] == 768


def test_a_larger_capture_size_raises_the_step_budget_with_it(qwen3_235b, monkeypatch) -> None:
    _dp8(monkeypatch)
    monkeypatch.setenv("SFT_MAX_CUDAGRAPH_CAPTURE_SIZE", "1024")

    runtime, _record = derive_runtime_generation(
        _qwen_generation(), tasks_per_document=20, topology=_host(8, 79.6), shape=qwen3_235b
    )

    assert runtime.params["max_num_batched_tokens"] == 1_024
    assert runtime.params["max_cudagraph_capture_size"] == 1_024


def test_a_pinned_step_budget_past_the_graphs_is_kept_and_called_out(qwen3_235b, monkeypatch) -> None:
    _dp8(monkeypatch)
    monkeypatch.setenv("SFT_MAX_NUM_BATCHED_TOKENS", "4096")

    runtime, record = derive_runtime_generation(
        _qwen_generation(), tasks_per_document=20, topology=_host(8, 79.6), shape=qwen3_235b
    )

    assert runtime.params["max_num_batched_tokens"] == 4_096
    assert any("exceeds the largest CUDA graph" in warning for warning in record["warnings"])


def test_a_step_budget_below_the_running_sequences_is_refused(qwen3_235b, monkeypatch) -> None:
    _dp8(monkeypatch)
    monkeypatch.setenv("SFT_MAX_NUM_BATCHED_TOKENS", "128")

    with pytest.raises(EngineSizingError, match="max_num_seqs=192"):
        derive_runtime_generation(
            _qwen_generation(), tasks_per_document=20, topology=_host(8, 79.6), shape=qwen3_235b
        )


def test_the_engine_serves_older_documents_first_unless_told_otherwise(qwen3_235b, monkeypatch) -> None:
    _dp8(monkeypatch)
    runtime, _record = derive_runtime_generation(
        _qwen_generation(), tasks_per_document=20, topology=_host(8, 79.6), shape=qwen3_235b
    )
    assert runtime.params["scheduling_policy"] == "priority"

    monkeypatch.setenv("SFT_SCHEDULING_POLICY", "fcfs")
    runtime, _record = derive_runtime_generation(
        _qwen_generation(), tasks_per_document=20, topology=_host(8, 79.6), shape=qwen3_235b
    )
    assert runtime.params["scheduling_policy"] == "fcfs"
