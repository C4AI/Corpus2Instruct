from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from corpus2instruct.backends import BackendProcess
from corpus2instruct.config import AnyProjectConfig
from corpus2instruct.models import ChatMessage, GenerationRequest
from corpus2instruct.paths import active_map, resolve_path
from corpus2instruct.prompts import DOCTOR_SYSTEM_PROMPT, DOCTOR_USER_PROMPT
from corpus2instruct.registry import available_plugins


SMOKE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ok"],
    "properties": {"ok": {"type": "boolean"}},
}


def _gpu_report() -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=15)
    except (FileNotFoundError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 5:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "memory_total_mb": int(parts[2]),
                    "memory_free_mb": int(parts[3]),
                    "driver": parts[4],
                }
            )
    return gpus


def _path_report(path: Path) -> dict[str, Any]:
    nearest = path
    while not nearest.exists() and nearest != nearest.parent:
        nearest = nearest.parent
    usage = shutil.disk_usage(nearest)
    return {
        "path": str(path),
        "nearest_existing": str(nearest),
        "exists": path.exists(),
        "writable": os.access(nearest, os.W_OK),
        "free_gb": round(usage.free / 1024**3, 2),
    }


def _smoke_backend(config) -> dict[str, Any]:
    request = GenerationRequest(
        slot_id="doctor",
        document_id="doctor",
        task="doctor",
        difficulty="easy",
        messages=[
            ChatMessage(role="system", content=DOCTOR_SYSTEM_PROMPT),
            ChatMessage(role="user", content=DOCTOR_USER_PROMPT),
        ],
        response_schema=SMOKE_SCHEMA,
        max_output_tokens=32,
    )
    with BackendProcess(config) as backend:
        response = backend.generate_json(request)
    return {"ok": response.payload.get("ok") is True, "model": response.model, "backend": response.backend}


def collect_doctor_report(
    config: AnyProjectConfig | None = None,
    *,
    smoke_models: bool = False,
    reads_source: bool = True,
) -> dict[str, Any]:
    """Check this environment against a configuration.

    ``reads_source`` is False when the run works from a frozen plan: executing
    or resuming a plan reads the snapshot in the run directory, never the
    original source, so the libraries that read the source are not needed. The
    GPU image deliberately lacks `datasets`, whose pins clash with vLLM's.
    """
    report: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpus": _gpu_report(),
        "plugins": available_plugins(),
        "packages": {
            name: importlib.util.find_spec(name) is not None
            for name in (
                "pydantic",
                "typer",
                "rich",
                "datasets",
                "vllm",
                "openai",
                "tiktoken",
                "pyarrow",
            )
        },
        "paths": [],
        "models": [],
        "ready": True,
        "errors": [],
        "warnings": [],
    }
    if config is not None:
        report["paths"] = [
            _path_report(resolve_path(config.runtime.run_root)),
            _path_report(resolve_path(config.runtime.cache_dir)),
        ]
        path_map = active_map()
        if path_map.mappings:
            report["path_map"] = {
                "source": str(path_map.source),
                "mappings": [{"from": old, "to": new} for old, new in path_map.mappings],
            }
        for item in report["paths"]:
            if not item["writable"]:
                report["errors"].append(f"path is not writable: {item['nearest_existing']}")
        if reads_source and config.source.plugin == "huggingface" and not report["packages"]["datasets"]:
            report["errors"].append("datasets is not installed; install the 'hf' extra")
        if config.source.plugin == "huggingface" and not config.source.params.get("revision"):
            report["warnings"].append(
                "Hugging Face dataset revision is not pinned; use --dataset-revision for reproducibility"
            )
        if "parquet" in config.output.containers and not report["packages"]["pyarrow"]:
            report["errors"].append("Parquet output requires the 'hf' extra with pyarrow")
        for stage, model_config in (("generation", config.generation),):
            try:
                model_config.require_ready()
            except ValueError as exc:
                report["errors"].append(f"{stage}: {exc}")
            if model_config.plugin == "vllm_local":
                if not report["packages"]["vllm"]:
                    report["errors"].append(f"{stage} requires the 'local' extra with vLLM")
                tensor_parallel_size = int(model_config.params.get("tensor_parallel_size", 1))
                if len(report["gpus"]) < tensor_parallel_size:
                    report["errors"].append(
                        f"fewer GPUs detected than {stage}.tensor_parallel_size"
                    )
            if model_config.plugin == "openai_compatible" and not report["packages"]["openai"]:
                report["errors"].append(f"{stage} requires the 'openai' extra")
            if model_config.plugin == "openai_api":
                if not report["packages"]["openai"] or not report["packages"]["tiktoken"]:
                    report["errors"].append(
                        f"{stage} openai_api requires the openai and tiktoken packages"
                    )
                if not os.getenv("OPENAI_API_KEY"):
                    report["errors"].append("OPENAI_API_KEY is not set")
        report["warnings"].append("Deterministic-only evaluation enabled.")
        if smoke_models and not report["errors"]:
            try:
                smoke_config = config.generation
                if (
                    smoke_config.plugin == "openai_api"
                    and smoke_config.params.get("api_mode") == "batch"
                ):
                    smoke_config = smoke_config.model_copy(
                        update={
                            "params": {
                                **smoke_config.params,
                                "api_mode": "online",
                            }
                        }
                    )
                smoke = _smoke_backend(smoke_config)
                report["models"].append(smoke)
                if not smoke["ok"]:
                    report["errors"].append(
                        f"model smoke test returned invalid output for {config.generation.model}"
                    )
            except Exception as exc:
                report["errors"].append(f"model smoke test failed for {config.generation.model}: {exc}")
    report["ready"] = not report["errors"]
    return report


def attach_environment(run_dir: str | Path, report: dict[str, Any]) -> None:
    path = Path(run_dir) / "manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["environment"] = {
        "python": report["python"],
        "platform": report["platform"],
        "gpus": report["gpus"],
        "plugins": report["plugins"],
        "packages": report["packages"],
    }
    if report.get("path_map"):
        # Records that this execution opened recorded paths through a local map.
        payload["environment"]["path_map"] = report["path_map"]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
