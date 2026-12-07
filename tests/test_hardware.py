"""Engine planning against synthetic hosts.

These run anywhere: the topology is injected, so CI covers a DGX, a
workstation and a card too small for the checkpoint without owning any of them.
"""

from __future__ import annotations

import pytest

from corpus2instruct.hardware import (
    DEFAULT_MIN_CONCURRENCY,
    GpuInfo,
    HardwareError,
    ModelShape,
    Topology,
    describe,
    plan_deployment,
    plan_engine,
)


GIB = 1024**3


def gpu(index: int, name: str, gib: float, capability: tuple[int, int]) -> GpuInfo:
    total = int(gib * GIB)
    return GpuInfo(
        index=index,
        uuid=f"GPU-{index:08d}",
        name=name,
        total_bytes=total,
        free_bytes=int(total * 0.98),
        compute_capability=capability,
        driver="580.00",
    )


def host(count: int, name: str, gib: float, capability: tuple[int, int], link: str) -> Topology:
    return Topology(tuple(gpu(index, name, gib, capability) for index in range(count)), link)


H100 = ("NVIDIA H100 80GB HBM3", 79.6, (9, 0))
RTX_6000_PRO = ("NVIDIA RTX PRO 6000 Blackwell", 95.0, (12, 0))
RTX_5090 = ("NVIDIA GeForce RTX 5090", 31.4, (12, 0))
RTX_5000 = ("NVIDIA RTX 5000 Ada", 31.4, (8, 9))
RTX_4000 = ("NVIDIA RTX 4000 Ada", 19.5, (8, 9))
A100_AMPERE = ("NVIDIA A100-SXM4-40GB", 39.5, (8, 0))


@pytest.fixture
def gemma4_31b() -> ModelShape:
    """The real shape of google/gemma-4-31B-it-qat-w4a16-ct.

    Ten full-attention layers among sixty, a 1024-token sliding window on the
    rest, four global KV heads and one tensor for K and V. Those four facts are
    what make its KV cache cheap, and the planner has to use them.
    """
    return ModelShape(
        name="google/gemma-4-31B-it-qat-w4a16-ct",
        num_hidden_layers=60,
        num_attention_heads=32,
        num_key_value_heads=16,
        head_dim=256,
        max_position_embeddings=262_144,
        weight_bytes=int(21.7 * GIB),
        quantization="compressed-tensors",
        layer_types=tuple(
            "full_attention" if (index + 1) % 6 == 0 else "sliding_attention" for index in range(60)
        ),
        sliding_window=1024,
        num_global_key_value_heads=4,
        global_head_dim=512,
        k_eq_v=True,
    )


def test_shape_separates_sliding_from_full_attention(gemma4_31b: ModelShape) -> None:
    assert gemma4_31b.full_layers == 10
    assert gemma4_31b.sliding_layers == 50
    # 10 layers x 4 heads x 512 dim x 1 tensor x 1 byte = 20 KiB per token.
    assert gemma4_31b.kv_bytes_per_context_token(1.0) == pytest.approx(20 * 1024)
    # Sliding layers are capped by the window, not by the context length.
    assert gemma4_31b.kv_bytes_fixed_per_sequence(1.0) == pytest.approx(200 * 1024**2)


def test_dense_model_without_layer_types_charges_every_layer() -> None:
    dense = ModelShape(
        name="example/dense-8b",
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32_768,
        weight_bytes=16 * GIB,
    )
    assert dense.full_layers == 32
    assert dense.kv_bytes_fixed_per_sequence(2.0) == 0.0
    assert dense.kv_bytes_per_context_token(2.0) == 32 * 8 * 128 * 2 * 2.0


def test_single_h100_runs_full_context_and_the_whole_task_group(gemma4_31b: ModelShape) -> None:
    """The preset pinned max_num_seqs=1 on four GPUs; one GPU holds the group."""
    plan = plan_engine(
        host(1, *H100, "none"),
        gemma4_31b,
        concurrency_target=25,
        context_tokens=258_048,
    )
    assert plan.tensor_parallel_size == 1
    assert plan.max_model_len == 258_048
    assert plan.max_num_seqs == 25
    assert plan.kv_cache_dtype == "fp8"
    assert not plan.warnings


@pytest.mark.parametrize(
    ("count", "card", "link", "replicas", "parallel"),
    [
        (4, H100, "nvlink", 4, 1),
        (8, H100, "nvlink", 8, 1),
        (4, RTX_6000_PRO, "pcie", 4, 1),
        (2, RTX_5000, "pcie", 2, 1),
        (1, RTX_5090, "none", 1, 1),
        # 21.7 GiB of weights do not fit in 20 GiB, but they fit across two.
        (4, RTX_4000, "pcie", 2, 2),
        (2, RTX_4000, "pcie", 1, 2),
    ],
)
def test_fleet_resolves_to_replicas_times_shards(
    gemma4_31b: ModelShape, count, card, link, replicas, parallel
) -> None:
    plan = plan_deployment(
        host(count, *card, link),
        gemma4_31b,
        concurrency_target=25,
        context_tokens=131_072,
    )
    assert (plan.replicas, plan.gpus_per_replica) == (replicas, parallel)
    assert len(plan.assignments) == replicas
    assert all(len(item) == parallel for item in plan.assignments)
    # Every replica gets its own GPUs.
    flattened = [index for item in plan.assignments for index in item]
    assert len(flattened) == len(set(flattened))


def test_odd_gpu_count_reports_the_idle_card(gemma4_31b: ModelShape) -> None:
    plan = plan_deployment(host(3, *RTX_4000, "pcie"), gemma4_31b, concurrency_target=25)
    assert plan.replicas == 1
    assert plan.idle_gpus == (2,)
    assert any("idle" in warning for warning in plan.warnings)


def test_card_too_small_is_refused_with_a_usable_message(gemma4_31b: ModelShape) -> None:
    with pytest.raises(HardwareError, match="smaller checkpoint"):
        plan_deployment(host(1, *RTX_4000, "none"), gemma4_31b, concurrency_target=25)


def test_ampere_falls_back_from_fp8_kv_cache(gemma4_31b: ModelShape) -> None:
    plan = plan_engine(host(1, *A100_AMPERE, "none"), gemma4_31b, concurrency_target=25)
    assert plan.kv_cache_dtype == "auto"


def test_batch_shrinks_before_the_context_window(gemma4_31b: ModelShape) -> None:
    """A short window truncates documents; a short batch only costs throughput."""
    plan = plan_engine(
        host(1, *RTX_5090, "none"),
        gemma4_31b,
        concurrency_target=25,
        context_tokens=258_048,
    )
    assert plan.max_num_seqs >= DEFAULT_MIN_CONCURRENCY
    assert plan.max_model_len > 100_000
    assert any("max_model_len fell" in warning for warning in plan.warnings)


def test_sizing_for_the_corpus_buys_batch_on_small_cards(gemma4_31b: ModelShape) -> None:
    workstation = host(1, *RTX_5090, "none")
    theoretical = plan_engine(workstation, gemma4_31b, concurrency_target=25, context_tokens=258_048)
    realistic = plan_engine(workstation, gemma4_31b, concurrency_target=25, context_tokens=80_000)
    assert realistic.max_num_seqs > theoretical.max_num_seqs


def test_pinned_values_win_over_detection(gemma4_31b: ModelShape) -> None:
    plan = plan_engine(
        host(4, *H100, "nvlink"),
        gemma4_31b,
        concurrency_target=25,
        tensor_parallel_size=2,
        max_model_len=65_536,
        max_num_seqs=8,
    )
    assert (plan.tensor_parallel_size, plan.max_model_len, plan.max_num_seqs) == (2, 65_536, 8)


def test_requesting_more_gpus_than_exist_is_refused(gemma4_31b: ModelShape) -> None:
    with pytest.raises(HardwareError, match="only 1 GPU"):
        plan_engine(host(1, *H100, "none"), gemma4_31b, concurrency_target=25, tensor_parallel_size=4)


def test_requesting_more_replicas_than_fit_is_refused(gemma4_31b: ModelShape) -> None:
    with pytest.raises(HardwareError, match="are visible"):
        plan_deployment(host(2, *H100, "nvlink"), gemma4_31b, concurrency_target=25, replicas=4)


def test_no_gpu_is_an_error_not_a_silent_cpu_plan(gemma4_31b: ModelShape) -> None:
    with pytest.raises(HardwareError, match="no usable GPU"):
        plan_deployment(Topology((), "none"), gemma4_31b, concurrency_target=25)


def test_visible_devices_string_matches_the_assignment(gemma4_31b: ModelShape) -> None:
    plan = plan_deployment(host(4, *RTX_4000, "pcie"), gemma4_31b, concurrency_target=25)
    assert plan.visible_devices(0) == "0,1"
    assert plan.visible_devices(1) == "2,3"
    with pytest.raises(IndexError):
        plan.visible_devices(2)


def test_describe_is_json_serialisable(gemma4_31b: ModelShape) -> None:
    import json

    topology = host(4, *H100, "nvlink")
    plan = plan_deployment(topology, gemma4_31b, concurrency_target=25)
    report = describe(topology, gemma4_31b, deployment=plan)
    json.dumps(report)
    assert report["deployment"]["replicas"] == 4
    assert report["deployment"]["total_concurrency"] == 4 * plan.engine.max_num_seqs
    assert report["model"]["full_attention_layers"] == 10
