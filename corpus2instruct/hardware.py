# Copyright (c) 2026.
#
# Hardware discovery and inference-engine planning.
#
# The engine parameters used to be pinned to one checkpoint on one four-GPU
# host. This module derives them instead, so the same configuration runs on a
# DGX H100, on a single RTX 5090 workstation and on an RTX PRO 6000 without
# editing code. Every derived value carries a rationale string so an operator
# can see why the planner chose it.
from __future__ import annotations

import json
import math
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# Compute capability at which vLLM can use an FP8 KV cache. Ada (8.9), Hopper
# (9.0) and Blackwell (12.0) qualify; Ampere (8.0/8.6) does not.
FP8_KV_MIN_CAPABILITY = (8, 9)

# Bytes actually occupied per parameter once packed, when the checkpoint size is
# unknown and has to be estimated. 4-bit group-quantised weights carry scales
# and zero points, and embeddings usually stay in bf16.
BYTES_PER_PARAM_BY_QUANT = {
    "compressed-tensors": 0.62,
    "awq": 0.62,
    "gptq": 0.62,
    "fp8": 1.05,
    "bf16": 2.0,
    "float16": 2.0,
}

# Headroom for activations, CUDA graphs, NCCL buffers and the sampler. vLLM
# needs this on top of weights and KV cache; starving it shows up as an OOM in
# the middle of a run rather than at startup.
ACTIVATION_RESERVE_FRACTION = 0.07
ACTIVATION_RESERVE_MIN_BYTES = 2 * 1024**3

# vLLM allocates KV in fixed-size blocks; keep derived windows on a boundary.
_KV_BLOCK = 1024

# Floor for the derived batch size. Below this the per-document group stops
# amortising its shared prefix and throughput falls off a cliff.
DEFAULT_MIN_CONCURRENCY = 4

_MIB = 1024**2
_GIB = 1024**3


class HardwareError(RuntimeError):
    """Raised when the requested plan cannot run on the detected hardware."""


@dataclass(frozen=True)
class GpuInfo:
    index: int
    uuid: str
    name: str
    total_bytes: int
    free_bytes: int
    compute_capability: tuple[int, int]
    driver: str

    @property
    def total_gib(self) -> float:
        return self.total_bytes / _GIB

    @property
    def supports_fp8_kv(self) -> bool:
        return self.compute_capability >= FP8_KV_MIN_CAPABILITY


@dataclass(frozen=True)
class Topology:
    gpus: tuple[GpuInfo, ...]
    interconnect: str  # "nvlink" | "pcie" | "unknown" | "none"

    @property
    def count(self) -> int:
        return len(self.gpus)

    @property
    def homogeneous(self) -> bool:
        return len({(gpu.name, gpu.total_bytes) for gpu in self.gpus}) <= 1

    @property
    def smallest_total_bytes(self) -> int:
        return min((gpu.total_bytes for gpu in self.gpus), default=0)

    @property
    def supports_fp8_kv(self) -> bool:
        return bool(self.gpus) and all(gpu.supports_fp8_kv for gpu in self.gpus)


@dataclass(frozen=True)
class ModelShape:
    """The parts of a checkpoint's config.json that drive memory planning."""

    name: str
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    weight_bytes: int
    quantization: str | None = None
    # Gemma-style interleaved attention. When layer_types is populated, sliding
    # layers hold at most sliding_window tokens of KV regardless of context.
    layer_types: tuple[str, ...] = ()
    sliding_window: int | None = None
    num_global_key_value_heads: int | None = None
    global_head_dim: int | None = None
    # Gemma 4 stores one tensor for K and V instead of two.
    k_eq_v: bool = False

    @property
    def sliding_layers(self) -> int:
        return sum(1 for item in self.layer_types if item == "sliding_attention")

    @property
    def full_layers(self) -> int:
        if not self.layer_types:
            return self.num_hidden_layers
        return self.num_hidden_layers - self.sliding_layers

    def kv_tensors_per_token(self) -> int:
        return 1 if self.k_eq_v else 2

    def kv_bytes_per_context_token(self, dtype_bytes: float) -> float:
        """KV bytes that grow with context length, summed over all layers.

        Sliding layers are excluded: their footprint is capped by the window
        and is accounted for by :meth:`kv_bytes_fixed_per_sequence`.
        """
        heads = self.num_global_key_value_heads or self.num_key_value_heads
        dim = self.global_head_dim or self.head_dim
        return self.full_layers * heads * dim * self.kv_tensors_per_token() * dtype_bytes

    def kv_bytes_fixed_per_sequence(self, dtype_bytes: float) -> float:
        """KV bytes a sequence holds regardless of how long its context is."""
        if not self.layer_types or not self.sliding_window:
            return 0.0
        return (
            self.sliding_layers
            * self.sliding_window
            * self.num_key_value_heads
            * self.head_dim
            * self.kv_tensors_per_token()
            * dtype_bytes
        )


@dataclass
class EnginePlan:
    tensor_parallel_size: int
    max_model_len: int
    max_num_seqs: int
    max_num_batched_tokens: int
    gpu_memory_utilization: float
    kv_cache_dtype: str
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    quantization: str | None = None
    rationale: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_vllm_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "tensor_parallel_size": self.tensor_parallel_size,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_num_seqs": self.max_num_seqs,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "enable_prefix_caching": self.enable_prefix_caching,
            "enable_chunked_prefill": self.enable_chunked_prefill,
        }
        if self.kv_cache_dtype != "auto":
            params["kv_cache_dtype"] = self.kv_cache_dtype
        if self.quantization:
            params["quantization"] = self.quantization
        return params


# --------------------------------------------------------------------------
# GPU discovery
# --------------------------------------------------------------------------


def _visible_selectors() -> list[str] | None:
    """Parse CUDA_VISIBLE_DEVICES into index or UUID selectors.

    nvidia-smi ignores the variable, so the filter has to be applied by hand or
    the planner counts GPUs the process cannot touch. An empty value means no
    GPU is visible, which is different from the variable being unset.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return None
    entries = [item.strip() for item in raw.split(",")]
    return [item for item in entries if item]


def _query_nvidia_smi(fields: str, extra: list[str] | None = None) -> list[str]:
    command = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", *(extra or [])]
    try:
        output = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=20)
    except (FileNotFoundError, subprocess.SubprocessError):
        return []
    return [line for line in output.splitlines() if line.strip()]


def detect_gpus() -> list[GpuInfo]:
    """Enumerate GPUs this process may use, honouring CUDA_VISIBLE_DEVICES."""
    lines = _query_nvidia_smi("index,uuid,name,memory.total,memory.free,compute_cap,driver_version")
    found: list[GpuInfo] = []
    for line in lines:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 7:
            continue
        index, uuid, name, total, free, capability, driver = parts
        major, _, minor = capability.partition(".")
        try:
            found.append(
                GpuInfo(
                    index=int(index),
                    uuid=uuid,
                    name=name,
                    total_bytes=int(float(total)) * _MIB,
                    free_bytes=int(float(free)) * _MIB,
                    compute_capability=(int(major), int(minor or 0)),
                    driver=driver,
                )
            )
        except ValueError:
            continue

    selectors = _visible_selectors()
    if selectors is None:
        return found
    by_index = {str(gpu.index): gpu for gpu in found}
    by_uuid = {gpu.uuid: gpu for gpu in found}
    visible: list[GpuInfo] = []
    for selector in selectors:
        gpu = by_uuid.get(selector) or by_index.get(selector)
        # CUDA stops at the first invalid entry, and so do we.
        if gpu is None:
            break
        if gpu not in visible:
            visible.append(gpu)
    return visible


def detect_interconnect(gpus: list[GpuInfo]) -> str:
    """Classify the link between GPUs as nvlink, pcie, none or unknown.

    Tensor parallelism over plain PCIe costs far more than it returns on
    workstation cards, so the planner needs to know the difference.
    """
    if len(gpus) < 2:
        return "none"
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "topo", "-m"], text=True, stderr=subprocess.DEVNULL, timeout=20
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return "unknown"
    visible = {str(gpu.index) for gpu in gpus}
    saw_pairing = False
    for line in output.splitlines():
        match = re.match(r"^GPU(\d+)\s+(.*)$", line.strip())
        if not match or match.group(1) not in visible:
            continue
        cells = match.group(2).split()
        for cell in cells:
            if cell in {"X", "GPU" + match.group(1)}:
                continue
            if cell.startswith("NV"):
                return "nvlink"
            if cell in {"PIX", "PXB", "PHB", "NODE", "SYS"}:
                saw_pairing = True
    return "pcie" if saw_pairing else "unknown"


def detect_topology() -> Topology:
    gpus = detect_gpus()
    return Topology(gpus=tuple(gpus), interconnect=detect_interconnect(gpus))


# --------------------------------------------------------------------------
# Model shape discovery
# --------------------------------------------------------------------------


def _read_local_config(model: str, cache_dir: Path | None) -> dict[str, Any] | None:
    candidates: list[Path] = []
    direct = Path(model).expanduser()
    if direct.is_dir():
        candidates.append(direct / "config.json")
    if cache_dir is not None:
        slug = "models--" + model.replace("/", "--")
        snapshots = Path(cache_dir).expanduser() / "huggingface" / "hub" / slug / "snapshots"
        if snapshots.is_dir():
            candidates.extend(sorted(snapshots.glob("*/config.json")))
    for candidate in candidates:
        try:
            return json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return None


def _fetch_hub_json(url: str, timeout: float) -> dict[str, Any] | None:
    import urllib.error
    import urllib.request

    request = urllib.request.Request(url)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def _weight_bytes(model: str, payload: dict[str, Any], text: dict[str, Any], timeout: float) -> int:
    """Best available estimate of resident weight bytes, in decreasing order of trust."""
    index = _fetch_hub_json(f"https://huggingface.co/{model}/resolve/main/model.safetensors.index.json", timeout)
    if index:
        total = index.get("metadata", {}).get("total_size")
        if isinstance(total, int) and total > 0:
            return total
    info = _fetch_hub_json(f"https://huggingface.co/api/models/{model}", timeout)
    if info:
        used = info.get("usedStorage")
        if isinstance(used, int) and used > 0:
            return used

    # Nothing authoritative: estimate from the transformer dimensions. This
    # ignores vision and audio towers, so it under-counts multimodal models.
    layers = int(text.get("num_hidden_layers") or 0)
    hidden = int(text.get("hidden_size") or 0)
    intermediate = int(text.get("intermediate_size") or 0)
    vocab = int(text.get("vocab_size") or 0)
    heads = int(text.get("num_attention_heads") or 0)
    kv_heads = int(text.get("num_key_value_heads") or heads or 0)
    head_dim = int(text.get("head_dim") or (hidden // heads if heads else 0))
    attention = hidden * head_dim * (heads + 2 * kv_heads) + head_dim * heads * hidden
    mlp = 3 * hidden * intermediate
    parameters = layers * (attention + mlp) + vocab * hidden
    quant = (payload.get("quantization_config") or {}).get("quant_method")
    per_parameter = BYTES_PER_PARAM_BY_QUANT.get(str(quant or text.get("dtype") or "bf16"), 2.0)
    return int(parameters * per_parameter)


def load_model_shape(
    model: str,
    *,
    cache_dir: Path | None = None,
    timeout: float = 20.0,
    weight_bytes_override: int | None = None,
) -> ModelShape:
    """Read a checkpoint's config.json without downloading its weights."""
    payload = _read_local_config(model, cache_dir)
    if payload is None:
        payload = _fetch_hub_json(f"https://huggingface.co/{model}/resolve/main/config.json", timeout)
    if payload is None:
        raise HardwareError(
            f"could not read config.json for {model!r}; pass --model-weight-gib and the engine overrides explicitly"
        )

    text = payload.get("text_config") or payload
    heads = int(text.get("num_attention_heads") or 0)
    hidden = int(text.get("hidden_size") or 0)
    head_dim = int(text.get("head_dim") or (hidden // heads if heads else 0))
    if not heads or not head_dim:
        raise HardwareError(f"config.json for {model!r} has no usable attention shape")

    layer_types = tuple(str(item) for item in (text.get("layer_types") or ()))
    quant = (payload.get("quantization_config") or {}).get("quant_method")

    return ModelShape(
        name=model,
        num_hidden_layers=int(text.get("num_hidden_layers") or len(layer_types) or 0),
        num_attention_heads=heads,
        num_key_value_heads=int(text.get("num_key_value_heads") or heads),
        head_dim=head_dim,
        max_position_embeddings=int(text.get("max_position_embeddings") or 0),
        weight_bytes=(
            weight_bytes_override
            if weight_bytes_override is not None
            else _weight_bytes(model, payload, text, timeout)
        ),
        quantization=str(quant) if quant else None,
        layer_types=layer_types,
        sliding_window=int(text["sliding_window"]) if text.get("sliding_window") else None,
        num_global_key_value_heads=(
            int(text["num_global_key_value_heads"]) if text.get("num_global_key_value_heads") else None
        ),
        global_head_dim=int(text["global_head_dim"]) if text.get("global_head_dim") else None,
        k_eq_v=bool(text.get("attention_k_eq_v", False)),
    )


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------


def _divisors_for_parallelism(shape: ModelShape, limit: int) -> list[int]:
    """Tensor-parallel sizes that evenly split both head groups."""
    kv_heads = shape.num_global_key_value_heads or shape.num_key_value_heads
    sizes = []
    size = 1
    while size <= limit:
        if shape.num_attention_heads % size == 0 and kv_heads % size == 0:
            sizes.append(size)
        size *= 2
    return sizes or [1]


def resolve_tensor_parallel_size(
    topology: Topology,
    shape: ModelShape,
    *,
    requested: int | None,
    utilization: float,
    rationale: list[str],
    warnings: list[str],
) -> int:
    allowed = _divisors_for_parallelism(shape, topology.count or 1)
    if requested is not None:
        if requested > topology.count:
            raise HardwareError(
                f"tensor_parallel_size={requested} but only {topology.count} GPU(s) are visible"
            )
        if requested not in allowed:
            warnings.append(
                f"tensor_parallel_size={requested} does not evenly divide the head groups "
                f"{shape.num_attention_heads}/{shape.num_global_key_value_heads or shape.num_key_value_heads}; "
                f"vLLM may refuse it. Even options here: {allowed}"
            )
        rationale.append(f"tensor_parallel_size={requested} pinned by configuration")
        return requested

    per_gpu = topology.smallest_total_bytes * utilization
    # Smallest split that leaves room for weights plus the activation reserve.
    needed = shape.weight_bytes + ACTIVATION_RESERVE_MIN_BYTES
    minimum = 1
    for size in allowed:
        if shape.weight_bytes / size + ACTIVATION_RESERVE_MIN_BYTES <= per_gpu:
            minimum = size
            break
    else:
        raise HardwareError(
            f"{shape.name} needs about {needed / _GIB:.1f} GiB but the largest usable split over "
            f"{topology.count} GPU(s) leaves {per_gpu / _GIB:.1f} GiB each. Use a smaller checkpoint on this host."
        )

    if minimum > 1:
        rationale.append(
            f"tensor_parallel_size={minimum} is the smallest split that fits "
            f"{shape.weight_bytes / _GIB:.1f} GiB of weights in {per_gpu / _GIB:.1f} GiB per GPU"
        )
        if topology.interconnect == "pcie":
            warnings.append(
                "the model only fits across several GPUs and this host has no NVLink; "
                "tensor parallelism over PCIe will cost throughput"
            )
        return minimum

    # The model fits on one GPU. Splitting it further would add an all-reduce
    # per layer to buy memory this workload does not need; the spare GPUs are
    # better spent on independent replicas, which plan_deployment arranges.
    if topology.count > 1:
        rationale.append(
            f"tensor_parallel_size=1 because {shape.name} fits on a single GPU; "
            "the remaining GPUs become replicas instead of shards"
        )
    else:
        rationale.append("tensor_parallel_size=1 (single GPU)")
    return 1


def plan_engine(  # noqa: PLR0913
    topology: Topology,
    shape: ModelShape,
    *,
    concurrency_target: int,
    context_tokens: int | None = None,
    max_output_tokens: int = 4_096,
    tensor_parallel_size: int | None = None,
    gpu_memory_utilization: float | None = None,
    kv_cache_dtype: str | None = None,
    max_num_seqs: int | None = None,
    max_model_len: int | None = None,
    min_concurrency: int = DEFAULT_MIN_CONCURRENCY,
    shared_prefix: bool = True,
) -> EnginePlan:
    """Derive vLLM engine parameters for this host, model and workload.

    ``concurrency_target`` is normally the number of tasks emitted per document.
    All of them carry the same prompt, so with prefix caching on they share the
    prompt's KV blocks and only their own output tokens cost extra memory.
    """
    if not topology.gpus:
        raise HardwareError("no usable GPU was detected; set CUDA_VISIBLE_DEVICES or use a remote backend")

    rationale: list[str] = []
    warnings: list[str] = []

    if not topology.homogeneous:
        warnings.append("GPUs are not identical; planning against the smallest one")

    utilization = gpu_memory_utilization if gpu_memory_utilization is not None else 0.90
    parallel = resolve_tensor_parallel_size(
        topology,
        shape,
        requested=tensor_parallel_size,
        utilization=utilization,
        rationale=rationale,
        warnings=warnings,
    )

    if kv_cache_dtype is None:
        kv_cache_dtype = "fp8" if topology.supports_fp8_kv else "auto"
        rationale.append(
            f"kv_cache_dtype={kv_cache_dtype} "
            + (
                "(compute capability >= 8.9 on every GPU)"
                if kv_cache_dtype == "fp8"
                else "(FP8 KV cache needs compute capability 8.9 or newer)"
            )
        )
    dtype_bytes = 1.0 if kv_cache_dtype.startswith("fp8") else 2.0

    per_gpu_total = topology.smallest_total_bytes
    reserve = max(ACTIVATION_RESERVE_MIN_BYTES, per_gpu_total * ACTIVATION_RESERVE_FRACTION)
    kv_budget = per_gpu_total * utilization - shape.weight_bytes / parallel - reserve
    if kv_budget <= 0:
        raise HardwareError(
            f"after {shape.weight_bytes / parallel / _GIB:.1f} GiB of weights and "
            f"{reserve / _GIB:.1f} GiB of working memory there is no room left for a KV cache on a "
            f"{per_gpu_total / _GIB:.0f} GiB GPU. Use a smaller checkpoint or more GPUs."
        )

    per_token = shape.kv_bytes_per_context_token(dtype_bytes) / parallel
    per_sequence_fixed = shape.kv_bytes_fixed_per_sequence(dtype_bytes) / parallel
    if shape.layer_types:
        rationale.append(
            f"{shape.full_layers} full-attention and {shape.sliding_layers} sliding-window layers: "
            f"{per_token / 1024:.1f} KiB per context token plus "
            f"{per_sequence_fixed / _MIB:.0f} MiB fixed per sequence, per GPU"
        )
    else:
        rationale.append(f"{per_token / 1024:.1f} KiB of KV per context token per GPU")

    ceiling = shape.max_position_embeddings or 0
    wanted = max_model_len or context_tokens or ceiling or 32_768
    if ceiling:
        wanted = min(wanted, ceiling)

    concurrency = max(1, max_num_seqs or concurrency_target)

    # With a shared prefix the prompt is stored once for the whole group, so
    # every sequence past the first costs only its own output tokens.
    def bytes_for(length: int, sequences: int) -> float:
        prefix_copies = 1 if shared_prefix else sequences
        return prefix_copies * length * per_token + sequences * (
            per_sequence_fixed + max_output_tokens * per_token
        )

    def longest_context(sequences: int) -> int:
        prefix_copies = 1 if shared_prefix else sequences
        spare = kv_budget - sequences * (per_sequence_fixed + max_output_tokens * per_token)
        if spare <= 0:
            return 0
        # vLLM allocates KV in blocks; keep the window on a block boundary.
        return int(math.floor(spare / (prefix_copies * per_token) / _KV_BLOCK) * _KV_BLOCK)

    # Shrink the batch before the window. A short batch costs throughput; a
    # short window truncates documents, which costs content we cannot recover.
    if max_num_seqs is None:
        while concurrency > min_concurrency and bytes_for(wanted, concurrency) > kv_budget:
            concurrency -= 1
    if max_model_len is None and bytes_for(wanted, concurrency) > kv_budget:
        wanted = max(longest_context(concurrency), _KV_BLOCK)
    # Only now, if a single sequence still does not fit, give up on the batch.
    while concurrency > 1 and bytes_for(wanted, concurrency) > kv_budget:
        concurrency -= 1
        if max_model_len is None:
            wanted = max(wanted, min(ceiling or wanted, longest_context(concurrency)))

    used = bytes_for(wanted, concurrency)
    if used > kv_budget:
        raise HardwareError(
            f"a single sequence of {wanted} tokens needs {used / _GIB:.1f} GiB of KV cache but only "
            f"{kv_budget / _GIB:.1f} GiB is available per GPU. Lower --max-model-len or add GPUs."
        )

    if max_model_len is None and context_tokens and wanted < context_tokens:
        warnings.append(
            f"max_model_len fell to {wanted} tokens, below the {context_tokens} the corpus asks for; "
            "long documents will be truncated"
        )
    if max_num_seqs is None and concurrency < concurrency_target:
        warnings.append(
            f"max_num_seqs fell to {concurrency}, below the {concurrency_target} tasks per document; "
            "the per-document group will not batch completely"
        )

    rationale.append(
        f"max_model_len={wanted} with max_num_seqs={concurrency} uses {used / _GIB:.1f} GiB of the "
        f"{kv_budget / _GIB:.1f} GiB KV budget per GPU"
        + (" (prompt blocks shared across the group)" if shared_prefix else "")
    )

    batched = max(2_048, min(wanted, 16_384))

    return EnginePlan(
        tensor_parallel_size=parallel,
        max_model_len=wanted,
        max_num_seqs=concurrency,
        max_num_batched_tokens=batched,
        gpu_memory_utilization=round(utilization, 3),
        kv_cache_dtype=kv_cache_dtype,
        quantization=shape.quantization,
        rationale=rationale,
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# Environment overrides
# --------------------------------------------------------------------------

#: Environment variables read by the planner. CLI flags always win over these,
#: and these win over detection, so a site can pin behaviour in config.env
#: without touching the command line.
ENV_OVERRIDES = {
    "SFT_TP_SIZE": "tensor_parallel_size",
    "SFT_MAX_NUM_SEQS": "max_num_seqs",
    "SFT_MAX_MODEL_LEN": "max_model_len",
    "SFT_GPU_MEMORY_UTILIZATION": "gpu_memory_utilization",
    "SFT_KV_CACHE_DTYPE": "kv_cache_dtype",
    "SFT_MODEL_WEIGHT_GIB": "weight_bytes",
    # Engine layout for mixture-of-experts checkpoints on one node: data
    # parallel attention with the experts spread over every GPU of the job.
    "SFT_DP_SIZE": "data_parallel_size",
    "SFT_EXPERT_PARALLEL": "enable_expert_parallel",
    "SFT_MAX_NUM_BATCHED_TOKENS": "max_num_batched_tokens",
    "SFT_ASYNC_SCHEDULING": "async_scheduling",
    "SFT_ALL2ALL_BACKEND": "all2all_backend",
    "SFT_MAX_CUDAGRAPH_CAPTURE_SIZE": "max_cudagraph_capture_size",
    "SFT_SCHEDULING_POLICY": "scheduling_policy",
}

_BOOLEAN_OVERRIDES = {"enable_expert_parallel", "async_scheduling"}
_TEXT_OVERRIDES = {"kv_cache_dtype", "all2all_backend", "scheduling_policy"}


def env_overrides() -> dict[str, Any]:
    """Read SFT_* engine overrides from the environment."""
    values: dict[str, Any] = {}
    for variable, key in ENV_OVERRIDES.items():
        raw = os.environ.get(variable)
        if raw is None or not raw.strip():
            continue
        raw = raw.strip()
        try:
            if key == "gpu_memory_utilization":
                values[key] = float(raw)
            elif key == "weight_bytes":
                values[key] = int(float(raw) * _GIB)
            elif key in _TEXT_OVERRIDES:
                values[key] = raw
            elif key in _BOOLEAN_OVERRIDES:
                lowered = raw.lower()
                if lowered not in {"1", "0", "true", "false", "yes", "no"}:
                    raise ValueError(raw)
                values[key] = lowered in {"1", "true", "yes"}
            else:
                values[key] = int(raw)
        except ValueError as exc:
            raise HardwareError(f"{variable}={raw!r} is not a valid value for {key}") from exc
    return values


@dataclass
class DeploymentPlan:
    """How to spread a host's GPUs over engine replicas.

    Tensor parallelism is the minimum needed to hold the weights; whatever GPUs
    remain become independent replicas. Replicas beat wider shards here because
    documents are independent, so an extra replica adds throughput while an
    extra shard only adds an all-reduce.
    """

    replicas: int
    gpus_per_replica: int
    engine: EnginePlan
    # CUDA device indices backing each replica, in launch order.
    assignments: tuple[tuple[int, ...], ...]
    idle_gpus: tuple[int, ...] = ()
    rationale: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def visible_devices(self, replica: int) -> str:
        """Value for CUDA_VISIBLE_DEVICES when launching one replica."""
        if not 0 <= replica < self.replicas:
            raise IndexError(f"replica {replica} is out of range for {self.replicas} replica(s)")
        return ",".join(str(index) for index in self.assignments[replica])

    @property
    def total_concurrency(self) -> int:
        return self.replicas * self.engine.max_num_seqs


def plan_deployment(  # noqa: PLR0913
    topology: Topology,
    shape: ModelShape,
    *,
    concurrency_target: int,
    context_tokens: int | None = None,
    max_output_tokens: int = 4_096,
    replicas: int | None = None,
    tensor_parallel_size: int | None = None,
    gpu_memory_utilization: float | None = None,
    **engine_kwargs: Any,
) -> DeploymentPlan:
    """Plan replicas and per-replica engine parameters for the visible GPUs."""
    if not topology.gpus:
        raise HardwareError("no usable GPU was detected; set CUDA_VISIBLE_DEVICES or use a remote backend")

    rationale: list[str] = []
    warnings: list[str] = []
    utilization = gpu_memory_utilization if gpu_memory_utilization is not None else 0.90

    parallel = resolve_tensor_parallel_size(
        topology,
        shape,
        requested=tensor_parallel_size,
        utilization=utilization,
        rationale=rationale,
        warnings=warnings,
    )

    available = topology.count // parallel
    if available < 1:
        raise HardwareError(
            f"tensor_parallel_size={parallel} needs {parallel} GPUs but only {topology.count} are visible"
        )
    count = available if replicas is None else replicas
    if count > available:
        raise HardwareError(
            f"{count} replicas of {parallel} GPU(s) need {count * parallel} GPUs; "
            f"only {topology.count} are visible"
        )
    count = max(1, count)

    ordered = sorted(topology.gpus, key=lambda gpu: gpu.index)
    assignments = tuple(
        tuple(gpu.index for gpu in ordered[start : start + parallel])
        for start in range(0, count * parallel, parallel)
    )
    idle = tuple(gpu.index for gpu in ordered[count * parallel :])
    if idle:
        warnings.append(
            f"GPU(s) {', '.join(str(index) for index in idle)} stay idle: "
            f"{topology.count} GPUs do not divide into replicas of {parallel}"
        )

    # Size the engine against one replica's share of the host, not the whole host.
    replica_topology = Topology(
        gpus=tuple(gpu for gpu in ordered if gpu.index in set(assignments[0])),
        interconnect=topology.interconnect if parallel > 1 else "none",
    )
    engine = plan_engine(
        replica_topology,
        shape,
        concurrency_target=concurrency_target,
        context_tokens=context_tokens,
        max_output_tokens=max_output_tokens,
        tensor_parallel_size=parallel,
        gpu_memory_utilization=utilization,
        **engine_kwargs,
    )

    if count > 1:
        rationale.append(
            f"{count} replicas x {parallel} GPU(s) each; documents are sharded across replicas so "
            f"every task group keeps its prompt on one engine"
        )
    else:
        rationale.append(f"single replica on {parallel} GPU(s)")

    return DeploymentPlan(
        replicas=count,
        gpus_per_replica=parallel,
        engine=engine,
        assignments=assignments,
        idle_gpus=idle,
        rationale=[*rationale, *engine.rationale],
        warnings=[*warnings, *engine.warnings],
    )


def describe(
    topology: Topology,
    shape: ModelShape | None = None,
    plan: EnginePlan | None = None,
    deployment: "DeploymentPlan | None" = None,
) -> dict[str, Any]:
    """A JSON-serialisable snapshot for `corpus2instruct hardware` and manifests."""
    payload: dict[str, Any] = {
        "gpus": [
            {
                "index": gpu.index,
                "name": gpu.name,
                "memory_total_gib": round(gpu.total_gib, 1),
                "memory_free_gib": round(gpu.free_bytes / _GIB, 1),
                "compute_capability": f"{gpu.compute_capability[0]}.{gpu.compute_capability[1]}",
                "driver": gpu.driver,
                "fp8_kv_cache": gpu.supports_fp8_kv,
            }
            for gpu in topology.gpus
        ],
        "gpu_count": topology.count,
        "interconnect": topology.interconnect,
        "homogeneous": topology.homogeneous,
    }
    if shape is not None:
        payload["model"] = {
            "name": shape.name,
            "weight_gib": round(shape.weight_bytes / _GIB, 2),
            "quantization": shape.quantization,
            "layers": shape.num_hidden_layers,
            "full_attention_layers": shape.full_layers,
            "sliding_attention_layers": shape.sliding_layers,
            "sliding_window": shape.sliding_window,
            "attention_heads": shape.num_attention_heads,
            "kv_heads": shape.num_key_value_heads,
            "global_kv_heads": shape.num_global_key_value_heads,
            "head_dim": shape.head_dim,
            "k_eq_v": shape.k_eq_v,
            "max_position_embeddings": shape.max_position_embeddings,
        }
    if plan is not None:
        payload["engine"] = {**plan.as_vllm_params(), "max_model_len": plan.max_model_len}
    if deployment is not None:
        payload["engine"] = {
            **deployment.engine.as_vllm_params(),
            "max_model_len": deployment.engine.max_model_len,
        }
        payload["deployment"] = {
            "replicas": deployment.replicas,
            "gpus_per_replica": deployment.gpus_per_replica,
            "assignments": [list(item) for item in deployment.assignments],
            "idle_gpus": list(deployment.idle_gpus),
            "total_concurrency": deployment.total_concurrency,
        }
    source = deployment or plan
    if source is not None:
        payload["rationale"] = list(source.rationale)
        payload["warnings"] = list(source.warnings)
    return payload


__all__ = [
    "DeploymentPlan",
    "EnginePlan",
    "ENV_OVERRIDES",
    "GpuInfo",
    "HardwareError",
    "ModelShape",
    "Topology",
    "describe",
    "detect_gpus",
    "detect_interconnect",
    "detect_topology",
    "env_overrides",
    "load_model_shape",
    "plan_deployment",
    "plan_engine",
    "resolve_tensor_parallel_size",
]
