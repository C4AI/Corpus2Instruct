# Size the local engine for the host that is actually running the plan.
#
# A plan is often built on one machine (a login node, a laptop) and executed on
# another. Engine sizing therefore cannot live in the plan: it is derived here,
# at run time, from the GPUs this process can see.
#
# The split of responsibilities:
#   - the plan owns the context window, because the window decides how much of
#     each document goes into the prompt, which is content;
#   - the host owns concurrency and parallelism, which only change speed.
# So resuming a plan on a different host produces the same examples, just at a
# different rate, and the configuration hash never depends on the hardware.
from __future__ import annotations

from pathlib import Path
from typing import Any

from corpus2instruct import hardware
from corpus2instruct.config import BatchingConfig, GenerationConfig


# Engine keys the host may derive. Anything else in params is passed through.
ENGINE_KEYS = (
    "tensor_parallel_size",
    "max_num_seqs",
    "max_num_batched_tokens",
    "gpu_memory_utilization",
    "kv_cache_dtype",
    "enable_prefix_caching",
    "enable_chunked_prefill",
    "quantization",
    "data_parallel_size",
    "enable_expert_parallel",
    "async_scheduling",
    "all2all_backend",
    "max_cudagraph_capture_size",
    "scheduling_policy",
)


# Data parallel ranks step in lockstep, and vLLM runs a step without CUDA graphs
# on every rank as soon as one rank's step is larger than the largest captured
# graph (vllm/v1/worker/dp_utils.py takes the minimum cudagraph mode across
# ranks). With 4,096 tokens per step, some rank had a prefill chunk past the
# 384-token graphs on most steps of the CutIA run (Qwen3-235B, DP8 + EP, 192
# sequences per rank), so all eight ranks ran eager: ~150 ms per step and
# 10.1k generated tokens/s. With the step held to the 384-token graphs the same
# run made 13.8k tokens/s, and the smaller activations left 20% more KV cache.
# Under data parallelism the step budget therefore equals the capture size,
# which follows vLLM's own rule: two tokens per running sequence (its decode
# token plus as much prefill), capped at this many tokens. Every rank is also
# padded to the largest step among them, so a budget well past what the
# workload needs only adds padding.
DATA_PARALLEL_STEP_TOKENS = 512


# Preparation chunks hold this many document groups, so a chunk never splits the
# tasks of one document across two dispatch windows.
PREPARATION_GROUPS_PER_CHUNK = 4


def _usable_directory(path: Path) -> bool:
    """Writable if it exists, or creatable under a writable existing parent."""
    import os

    probe = path
    while not probe.exists():
        if probe.parent == probe:
            return False
        probe = probe.parent
    return probe.is_dir() and os.access(probe, os.W_OK)


class EngineSizingError(RuntimeError):
    """The plan cannot run on this host; the message says what to change."""


def derive_runtime_generation(
    generation: GenerationConfig,
    *,
    tasks_per_document: int,
    cache_dir: Path | None = None,
    topology: hardware.Topology | None = None,
    shape: hardware.ModelShape | None = None,
) -> tuple[GenerationConfig, dict[str, Any]]:
    """Return the generation config to run with here, and a record of why.

    Precedence, highest first: values written explicitly in the plan's
    generation params, SFT_* environment overrides, then what the planner
    derives. Plans made before engine sizing was derived carry the old pinned
    preset and keep it, so a resume behaves exactly as it was planned.
    """
    if generation.plugin != "vllm_local":
        return generation, {"derived": False, "reason": f"{generation.plugin} is not a local engine"}

    overrides = hardware.env_overrides()
    weight_override = overrides.pop("weight_bytes", None)
    explicit = {key: generation.params[key] for key in ENGINE_KEYS if key in generation.params}

    def pinned(key: str) -> Any:
        return explicit.get(key, overrides.get(key))

    topology = topology or hardware.detect_topology()
    if not topology.gpus:
        return generation, {"derived": False, "reason": "no GPU is visible to this process"}

    data_parallel = max(1, int(pinned("data_parallel_size") or 1))
    expert_parallel = bool(pinned("enable_expert_parallel"))
    tensor_parallel = pinned("tensor_parallel_size")
    if data_parallel > 1 and tensor_parallel is None:
        raise EngineSizingError("data_parallel_size needs tensor_parallel_size pinned too (SFT_TP_SIZE)")
    # With expert parallelism the experts, which are nearly all of a MoE
    # checkpoint, spread over every GPU of the engine, so the weight share per
    # GPU is what tensor parallelism over all of them would leave. The sizing
    # below only checks that the weights fit; vLLM measures the real KV room.
    sizing_parallel = tensor_parallel * data_parallel if (tensor_parallel and expert_parallel) else tensor_parallel
    try:
        shape = shape or hardware.load_model_shape(
            generation.model, cache_dir=cache_dir, weight_bytes_override=weight_override
        )
        engine = hardware.plan_engine(
            topology,
            shape,
            concurrency_target=max(1, tasks_per_document),
            # The window belongs to the plan: it is pinned, and the host may
            # only give up concurrency to honour it.
            max_model_len=generation.context_window,
            max_output_tokens=generation.max_output_tokens,
            tensor_parallel_size=sizing_parallel,
            max_num_seqs=pinned("max_num_seqs"),
            gpu_memory_utilization=pinned("gpu_memory_utilization"),
            kv_cache_dtype=pinned("kv_cache_dtype"),
        )
    except hardware.HardwareError as exc:
        raise EngineSizingError(
            f"{exc}. The plan fixes a {generation.context_window:,}-token window; plan again with a "
            "smaller --context-window (see `corpus2instruct context-profile`) or run on a larger host."
        ) from exc

    warnings = list(engine.warnings)
    if sizing_parallel != tensor_parallel:
        # The head-group check applies to the real tensor parallel size, not to
        # the GPU count used above to estimate the expert share.
        warnings = [
            warning
            for warning in warnings
            if not warning.startswith(f"tensor_parallel_size={sizing_parallel} does not evenly divide")
        ]
    engine_gpus = (tensor_parallel or engine.tensor_parallel_size) * data_parallel
    idle = topology.count - engine_gpus
    if idle > 0:
        warnings.append(
            f"{idle} visible GPU(s) will sit idle under a single engine; run one replica per GPU "
            "with scripts/run_replicas.sh or a Slurm array instead"
        )

    # Environment pins are applied again over the derived values: plan_engine
    # may shrink a pinned max_num_seqs to fit its worst case (every sequence at
    # max_output_tokens at once), which vLLM handles by preemption instead.
    environment_pins = {key: value for key, value in overrides.items() if key in ENGINE_KEYS}
    params = {**engine.as_vllm_params(), **environment_pins, **generation.params}
    if tensor_parallel is not None:
        params["tensor_parallel_size"] = int(explicit.get("tensor_parallel_size", tensor_parallel))
    # Older documents first (see VLLMLocalBackend): siblings whose prefix is
    # cached are not held behind a new long document. Order only, not output.
    params.setdefault("scheduling_policy", "priority")
    if data_parallel > 1:
        params["data_parallel_size"] = data_parallel
        max_num_seqs = int(params.get("max_num_seqs", engine.max_num_seqs))
        capture = int(
            pinned("max_cudagraph_capture_size")
            or max(max_num_seqs, min(2 * max_num_seqs, DATA_PARALLEL_STEP_TOKENS))
        )
        step_tokens = int(pinned("max_num_batched_tokens") or capture)
        if step_tokens > capture:
            warnings.append(
                f"max_num_batched_tokens={step_tokens} exceeds the largest CUDA graph ({capture} tokens): "
                "under data parallelism one rank's large step makes every rank run without graphs. "
                "Raise SFT_MAX_CUDAGRAPH_CAPTURE_SIZE or lower SFT_MAX_NUM_BATCHED_TOKENS"
            )
        if step_tokens < max_num_seqs:
            raise EngineSizingError(
                f"max_num_batched_tokens={step_tokens} is below max_num_seqs={max_num_seqs}: "
                "a step must hold one decode token of every running sequence"
            )
        params["max_num_batched_tokens"] = step_tokens
        params["max_cudagraph_capture_size"] = capture
    else:
        params.pop("data_parallel_size", None)
    download_dir = params.get("download_dir")
    if download_dir and not _usable_directory(Path(str(download_dir))):
        # Older plans recorded the planning host's absolute path; here it may
        # not exist or not be writable. Fall back to HF_HOME for this host.
        params.pop("download_dir")
        warnings.append(f"ignored download_dir {download_dir!r} from the plan; it is not usable on this host")
    batching = generation.batching
    if batching.mode != "sequential":
        # The client must keep as many requests in flight as the engine can
        # batch, or the engine idles no matter how it was sized.
        # max_num_seqs is per engine core; data parallel runs one per rank.
        inflight = int(params.get("max_num_seqs", engine.max_num_seqs)) * data_parallel
        batching = BatchingConfig(
            mode="async",
            max_inflight_requests=inflight,
            queue_capacity=max(2 * inflight, 8),
            preparation_batch_size=max(1, tasks_per_document) * PREPARATION_GROUPS_PER_CHUNK,
            request_timeout_seconds=max(batching.request_timeout_seconds, 1_800.0),
        )

    runtime = generation.model_copy(update={"params": params, "batching": batching})
    record = {
        "derived": True,
        "gpus": [
            {"index": gpu.index, "name": gpu.name, "memory_gib": round(gpu.total_gib, 1)}
            for gpu in topology.gpus
        ],
        "interconnect": topology.interconnect,
        "engine": {
            **{key: params.get(key) for key in ENGINE_KEYS if key in params},
            "max_model_len": generation.context_window,
            "max_inflight_requests": batching.max_inflight_requests,
        },
        "pinned_by_plan": sorted(explicit),
        "pinned_by_environment": sorted(key for key in overrides if key in ENGINE_KEYS),
        "rationale": list(engine.rationale),
        "warnings": warnings,
    }
    return runtime, record


__all__ = ["ENGINE_KEYS", "EngineSizingError", "derive_runtime_generation"]
