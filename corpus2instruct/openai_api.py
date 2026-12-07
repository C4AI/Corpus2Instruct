from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from threading import Event
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from corpus2instruct.config import GenerationConfig
from corpus2instruct.models import BatchGenerationResult, BackendResponse, GenerationRequest


OPENAI_API_BASE_URL = "https://api.openai.com/v1"
PRICE_SNAPSHOT_DATE = date(2026, 7, 24).isoformat()
MICRO_USD_PER_USD = 1_000_000
PUBLIC_REASONING_OPEN = "JUSTIFICATIVA PÚBLICA:"
PUBLIC_REASONING_CLOSE = "FIM DA JUSTIFICATIVA"
PUBLIC_FINAL_OPEN = "RESPOSTA FINAL:"


@dataclass(frozen=True)
class ModelPrice:
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float
    context_window: int
    max_output_tokens: int = 128_000
    long_context_threshold: int | None = None
    long_input_multiplier: float = 1.0
    long_output_multiplier: float = 1.0
    cache_write_multiplier: float = 1.0


MODEL_PRICES: dict[str, ModelPrice] = {
    "gpt-5.6-sol": ModelPrice(5.0, 0.5, 30.0, 1_050_000, long_context_threshold=272_000, long_input_multiplier=2.0, long_output_multiplier=1.5, cache_write_multiplier=1.25),
    "gpt-5.6-terra": ModelPrice(2.5, 0.25, 15.0, 1_050_000, long_context_threshold=272_000, long_input_multiplier=2.0, long_output_multiplier=1.5, cache_write_multiplier=1.25),
    "gpt-5.6-luna": ModelPrice(1.0, 0.1, 6.0, 1_050_000, long_context_threshold=272_000, long_input_multiplier=2.0, long_output_multiplier=1.5, cache_write_multiplier=1.25),
    "gpt-5.4-mini": ModelPrice(0.75, 0.075, 4.5, 400_000),
    "gpt-5.4-nano": ModelPrice(0.2, 0.02, 1.25, 400_000),
}


class OpenAIAPIParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_mode: Literal["online", "batch"] = "online"
    api_key_env: Literal["OPENAI_API_KEY"] = "OPENAI_API_KEY"
    budget_usd: float = Field(default=100.0, gt=0.0)
    budget_stop_usd: float = Field(default=95.0, gt=0.0)
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh", "max"] = "low"
    text_verbosity: Literal["low", "medium", "high"] = "low"
    poll_interval_seconds: float = Field(default=30.0, gt=0.0)
    # 100 x 2 was a pilot setting. At that size a 25k-pair run needs 125
    # sequential waves, each against a 24h completion window.
    batch_max_requests: int = Field(default=5_000, ge=1, le=50_000)
    batch_max_queued_tokens: int = Field(default=4_500_000, ge=1)
    max_active_batches: int = Field(default=8, ge=1)
    token_estimate_margin: float = Field(default=1.10, ge=1.0)
    price_snapshot: dict[str, Any]

    @model_validator(mode="after")
    def validate_budget(self) -> "OpenAIAPIParams":
        if self.budget_stop_usd > self.budget_usd:
            raise ValueError("budget_stop_usd cannot exceed budget_usd")
        return self


def price_snapshot(model: str) -> dict[str, Any]:
    price = MODEL_PRICES.get(model)
    if price is None:
        raise ValueError(f"no pinned OpenAI price is configured for model {model!r}")
    return {
        "date": PRICE_SNAPSHOT_DATE,
        "source": f"https://developers.openai.com/api/docs/models/{model}",
        "model": model,
        "currency": "USD",
        "input_per_million": price.input_per_million,
        "cached_input_per_million": price.cached_input_per_million,
        "output_per_million": price.output_per_million,
        "context_window": price.context_window,
        "max_output_tokens": price.max_output_tokens,
        "long_context_threshold": price.long_context_threshold,
        "long_input_multiplier": price.long_input_multiplier,
        "long_output_multiplier": price.long_output_multiplier,
        "cache_write_multiplier": price.cache_write_multiplier,
        "batch_discount": 0.5,
    }


def openai_params(config: GenerationConfig) -> OpenAIAPIParams:
    return OpenAIAPIParams.model_validate(config.params)


def with_openai_defaults(
    params: dict[str, Any],
    *,
    model: str,
    api_mode: str = "online",
    budget_usd: float = 100.0,
    budget_stop_usd: float = 95.0,
    reasoning_effort: str = "low",
    poll_interval_seconds: float = 30.0,
) -> dict[str, Any]:
    output = dict(params)
    output.setdefault("api_mode", api_mode)
    output.setdefault("api_key_env", "OPENAI_API_KEY")
    output.setdefault("budget_usd", budget_usd)
    output.setdefault("budget_stop_usd", budget_stop_usd)
    output.setdefault("reasoning_effort", reasoning_effort)
    output.setdefault("text_verbosity", "low")
    output.setdefault("poll_interval_seconds", poll_interval_seconds)
    output.setdefault("batch_max_requests", 100)
    output.setdefault("batch_max_queued_tokens", 4_500_000)
    output.setdefault("max_active_batches", 2)
    output.setdefault("token_estimate_margin", 1.10)
    output.setdefault("price_snapshot", price_snapshot(model))
    OpenAIAPIParams.model_validate(output)
    return output


def calculate_cost_microusd(
    *,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    billing_mode: Literal["online", "batch"] = "online",
) -> int:
    price = MODEL_PRICES[model]
    cached = max(0, min(cached_input_tokens, input_tokens))
    cache_write = max(0, min(cache_write_tokens, input_tokens - cached))
    ordinary = max(0, input_tokens - cached - cache_write)
    long_request = price.long_context_threshold is not None and input_tokens > price.long_context_threshold
    input_multiplier = price.long_input_multiplier if long_request else 1.0
    output_multiplier = price.long_output_multiplier if long_request else 1.0
    discount = 0.5 if billing_mode == "batch" else 1.0
    usd = discount * (
        ordinary * price.input_per_million * input_multiplier / 1_000_000
        + cached * price.cached_input_per_million * input_multiplier / 1_000_000
        + cache_write
        * price.input_per_million
        * price.cache_write_multiplier
        * input_multiplier
        / 1_000_000
        + output_tokens * price.output_per_million * output_multiplier / 1_000_000
    )
    return int(round(usd * MICRO_USD_PER_USD))


def estimate_request_cost_microusd(
    *,
    config: GenerationConfig,
    input_tokens: int,
    billing_mode: Literal["online", "batch"],
) -> int:
    params = openai_params(config)
    padded_input = int(input_tokens * params.token_estimate_margin + 0.999)
    return calculate_cost_microusd(
        model=config.model,
        input_tokens=padded_input,
        output_tokens=config.max_output_tokens,
        billing_mode=billing_mode,
    )


def prompt_cache_key(request: GenerationRequest) -> str:
    return "sft-doc-" + hashlib.sha256(request.document_id.encode("utf-8")).hexdigest()[:32]


def _structured_output_schema(value: Any) -> Any:
    """Translate Pydantic unions to the subset accepted by Structured Outputs."""

    if isinstance(value, dict) and "oneOf" in value and "$defs" in value:
        definitions = value["$defs"]

        def resolve(branch: Any) -> dict[str, Any]:
            if isinstance(branch, dict) and set(branch) == {"$ref"}:
                prefix = "#/$defs/"
                reference = str(branch["$ref"])
                if reference.startswith(prefix):
                    return definitions[reference[len(prefix) :]]
            if not isinstance(branch, dict):
                raise ValueError("Structured Output union branch must be an object schema")
            return branch

        branches = [resolve(branch) for branch in value["oneOf"]]
        properties: dict[str, list[Any]] = {}
        for branch in branches:
            for name, schema in branch.get("properties", {}).items():
                properties.setdefault(name, []).append(schema)
        merged_properties: dict[str, Any] = {}
        for name, variants in properties.items():
            if name == "applicable":
                merged_properties[name] = {"type": "boolean"}
                continue
            normalized = [_structured_output_schema(schema) for schema in variants]
            if len(variants) < len(branches):
                normalized.append({"type": "null"})
            merged_properties[name] = (
                normalized[0] if len(normalized) == 1 else {"anyOf": normalized}
            )
        return {
            "$defs": _structured_output_schema(definitions),
            "type": "object",
            "properties": merged_properties,
            "required": list(merged_properties),
            "additionalProperties": False,
        }
    if isinstance(value, list):
        return [_structured_output_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    output = {
        key: _structured_output_schema(item)
        for key, item in value.items()
        if key != "oneOf"
    }
    if "oneOf" in value:
        output["anyOf"] = _structured_output_schema(value["oneOf"])
    return output


def _reasoning_transport_schema(schema: dict[str, Any]) -> dict[str, Any]:
    serialized = json.dumps(schema, ensure_ascii=False)
    serialized = serialized.replace("<think>", PUBLIC_REASONING_OPEN).replace(
        "</think>",
        PUBLIC_REASONING_CLOSE,
    )
    translated = json.loads(serialized)

    def remove_multiline_pattern(value: Any) -> Any:
        if isinstance(value, list):
            return [remove_multiline_pattern(item) for item in value]
        if not isinstance(value, dict):
            return value
        return {
            key: remove_multiline_pattern(item)
            for key, item in value.items()
            if key != "pattern"
        }

    return remove_multiline_pattern(translated)


def _uses_reasoning_tags(request: GenerationRequest) -> bool:
    # The legacy adapter restores blocks inside its output field. assigned-v1
    # receives structured explanation fields and adds any blocks in its renderer.
    return request.task == "reasoning" and request.metadata.get("recipe") != "assigned-v1"


def response_body(request: GenerationRequest, config: GenerationConfig) -> dict[str, Any]:
    params = openai_params(config)
    schema = _structured_output_schema(request.response_schema)
    body: dict[str, Any] = {
        "model": config.model,
        "input": [message.model_dump() for message in request.messages],
        "max_output_tokens": request.max_output_tokens,
        "reasoning": {"effort": params.reasoning_effort},
        "text": {
            "verbosity": params.text_verbosity,
            "format": {
                "type": "json_schema",
                "name": "response",
                "strict": True,
                "schema": (
                    _reasoning_transport_schema(schema)
                    if _uses_reasoning_tags(request)
                    else schema
                ),
            },
        },
        "prompt_cache_key": prompt_cache_key(request),
        "store": False,
        "truncation": "disabled",
    }
    if _uses_reasoning_tags(request):
        body["instructions"] = (
            "Compatibilidade de serialização: o campo output contém uma "
            "justificativa didática pública curta, não raciocínio privado. "
            f"Use exatamente {PUBLIC_REASONING_OPEN}\\nJustificativa pública.\\n"
            f"{PUBLIC_REASONING_CLOSE}\\n\\n{PUBLIC_FINAL_OPEN}\\nResposta final. "
            "Não use as tags <think> nesta resposta; o adaptador as restaura."
        )
    return body


def _nested_int(value: Any, *path: str) -> int:
    current = value
    for name in path:
        current = getattr(current, name, None)
        if current is None:
            return 0
    return int(current or 0)


def _error_response_usage(
    response: dict[str, Any],
    *,
    model: str,
    billing_mode: Literal["online", "batch"],
    remote_batch_id: str | None,
) -> dict[str, Any]:
    usage = response.get("usage") or {}
    input_details = usage.get("input_tokens_details") or {}
    output_details = usage.get("output_tokens_details") or {}
    input_tokens = int(usage.get("input_tokens") or 0)
    cached = int(input_details.get("cached_tokens") or 0)
    cache_write = int(input_details.get("cache_write_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    return {
        "input_tokens": input_tokens,
        "cached_input_tokens": cached,
        "cache_write_tokens": cache_write,
        "output_tokens": output_tokens,
        "reasoning_tokens": int(output_details.get("reasoning_tokens") or 0),
        "actual_cost_microusd": calculate_cost_microusd(
            model=model,
            input_tokens=input_tokens,
            cached_input_tokens=cached,
            cache_write_tokens=cache_write,
            output_tokens=output_tokens,
            billing_mode=billing_mode,
        ),
        "provider_request_id": str(response.get("id") or "") or None,
        "billing_mode": billing_mode,
        "remote_batch_id": remote_batch_id,
    }


def parse_openai_response(
    response: Any,
    *,
    model: str,
    billing_mode: Literal["online", "batch"],
    remote_batch_id: str | None = None,
) -> BackendResponse:
    def field(value: Any, name: str, default: Any = None) -> Any:
        return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)

    status = str(field(response, "status", "completed"))
    if status != "completed":
        details = field(response, "incomplete_details")
        raise RuntimeError(f"OpenAI response status is {status}: {details}")
    raw = str(field(response, "output_text", "") or "")
    if not raw and isinstance(response, dict):
        for item in response.get("output") or []:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "refusal":
                raise RuntimeError(f"OpenAI refused the request: {item.get('refusal') or item}")
            if item.get("type") != "message":
                continue
            for content in item.get("content") or []:
                if not isinstance(content, dict):
                    continue
                if content.get("type") == "refusal":
                    raise RuntimeError(
                        f"OpenAI refused the request: {content.get('refusal') or content}"
                    )
                if content.get("type") == "output_text":
                    raw += str(content.get("text") or "")
    if not raw:
        raise RuntimeError("OpenAI response did not contain output_text")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("OpenAI Structured Output was not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("OpenAI Structured Output was not a JSON object")
    payload = {key: value for key, value in payload.items() if value is not None}
    output = payload.get("output")
    if isinstance(output, str) and PUBLIC_REASONING_OPEN in output:
        public = output.split(PUBLIC_REASONING_OPEN, 1)[1].lstrip("\\n\n")
        justification, marker, remainder = public.partition(PUBLIC_REASONING_CLOSE)
        if marker:
            justification = justification.replace("\\n", "\n").strip()
            remainder = remainder.replace("\\n", "\n")
            if PUBLIC_FINAL_OPEN in remainder:
                final = remainder.split(PUBLIC_FINAL_OPEN, 1)[1]
            elif "</think>\n\n" in output:
                final = output.split("</think>\n\n", 1)[1]
            else:
                final = remainder
            if "</think>" in final:
                final = final.split("</think>", 1)[0]
            final = final.strip()
            payload["output"] = (
                f"<think>\n{justification}\n</think>\n\n{final}"
            )
    usage = field(response, "usage", {})
    if isinstance(usage, dict):
        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        input_details = usage.get("input_tokens_details") or {}
        output_details = usage.get("output_tokens_details") or {}
        cached = int(input_details.get("cached_tokens") or 0)
        cache_write = int(input_details.get("cache_write_tokens") or 0)
        reasoning = int(output_details.get("reasoning_tokens") or 0)
    else:
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        cached = _nested_int(usage, "input_tokens_details", "cached_tokens")
        cache_write = _nested_int(usage, "input_tokens_details", "cache_write_tokens")
        reasoning = _nested_int(usage, "output_tokens_details", "reasoning_tokens")
    return BackendResponse(
        payload=payload,
        raw_text=raw,
        input_tokens=input_tokens,
        cached_input_tokens=cached,
        cache_write_tokens=cache_write,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning,
        provider_request_id=str(field(response, "id", "") or "") or None,
        actual_cost_microusd=calculate_cost_microusd(
            model=model,
            input_tokens=input_tokens,
            cached_input_tokens=cached,
            cache_write_tokens=cache_write,
            output_tokens=output_tokens,
            billing_mode=billing_mode,
        ),
        billing_mode=billing_mode,
        remote_batch_id=remote_batch_id,
        backend="openai_api",
        model=model,
    )


class OpenAITokenCounter:
    def __init__(self, model: str) -> None:
        try:
            import tiktoken
        except ImportError as exc:
            raise ImportError("OpenAI token counting requires tiktoken") from exc
        try:
            self.encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            self.encoding = tiktoken.get_encoding("o200k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))

    def count_tokens_many(self, texts: Sequence[str]) -> list[int]:
        return [len(tokens) for tokens in self.encoding.encode_batch(list(texts))]


class OpenAIAPIBackend:
    def __init__(self, config: GenerationConfig) -> None:
        try:
            from openai import AsyncOpenAI, OpenAI
        except ImportError as exc:
            raise ImportError("The openai_api backend requires the 'openai' extra") from exc
        self.config = config
        self.params = openai_params(config)
        if self.params.api_mode != "online":
            raise ValueError("Batch mode is coordinated by the run engine, not BackendProcess")
        api_key = os.getenv(self.params.api_key_env)
        if not api_key:
            raise RuntimeError(f"{self.params.api_key_env} is not set")
        client_options = {
            "api_key": api_key,
            "base_url": OPENAI_API_BASE_URL,
            "timeout": config.batching.request_timeout_seconds,
            "max_retries": 0,
        }
        self.client = OpenAI(**client_options)
        self.async_client = AsyncOpenAI(**client_options)
        self.model = config.model
        self.counter = OpenAITokenCounter(config.model)

    def count_tokens(self, text: str) -> int:
        return self.counter.count_tokens(text)

    def count_tokens_many(self, texts: Sequence[str]) -> list[int]:
        return self.counter.count_tokens_many(texts)

    def generate_json(self, request: GenerationRequest) -> BackendResponse:
        response = self.client.responses.create(**response_body(request, self.config))
        return parse_openai_response(response, model=self.model, billing_mode="online")

    async def async_generate_json(self, request: GenerationRequest) -> BackendResponse:
        response = await self.async_client.responses.create(**response_body(request, self.config))
        return parse_openai_response(response, model=self.model, billing_mode="online")

    async def async_close(self) -> None:
        await self.async_client.close()
        self.client.close()


class OpenAIBatchCoordinator:
    """Durable OpenAI Batch submission and result collection.

    Slot/candidate validation remains in the engine. This class owns only
    remote lifecycle, local JSONL artifacts, usage parsing, and request IDs.
    """

    TERMINAL = {"completed", "failed", "expired", "cancelled"}

    def __init__(self, config: GenerationConfig, run_dir: str | Path, state: Any, run_id: str) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("OpenAI Batch requires the 'openai' extra") from exc
        self.config = config
        self.params = openai_params(config)
        if self.params.api_mode != "batch":
            raise ValueError("OpenAIBatchCoordinator requires api_mode=batch")
        api_key = os.getenv(self.params.api_key_env)
        if not api_key:
            raise RuntimeError(f"{self.params.api_key_env} is not set")
        self.client = OpenAI(
            api_key=api_key,
            base_url=OPENAI_API_BASE_URL,
            timeout=config.batching.request_timeout_seconds,
            max_retries=0,
        )
        self.run_dir = Path(run_dir)
        self.root = self.run_dir / "api_batches"
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = state
        self.run_id = run_id
        self.counter = OpenAITokenCounter(config.model)

    @staticmethod
    def batch_key(request_ids: Sequence[str]) -> str:
        canonical = "\n".join(sorted(request_ids))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _paths(self, batch_key: str) -> tuple[Path, Path, Path]:
        return (
            self.root / f"{batch_key}.input.jsonl",
            self.root / f"{batch_key}.output.jsonl",
            self.root / f"{batch_key}.error.jsonl",
        )

    @staticmethod
    def _atomic_bytes(path: Path, content: bytes) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(content)
        tmp.replace(path)

    def _input_bytes(self, requests: Sequence[GenerationRequest]) -> bytes:
        lines = [
            json.dumps(
                {
                    "custom_id": str(request.request_id),
                    "method": "POST",
                    "url": "/v1/responses",
                    "body": response_body(request, self.config),
                },
                ensure_ascii=False,
            )
            for request in requests
        ]
        return ("\n".join(lines) + "\n").encode("utf-8")

    def _partitions(
        self,
        requests: Sequence[GenerationRequest],
    ) -> list[list[GenerationRequest]]:
        groups: list[list[GenerationRequest]] = []
        current: list[GenerationRequest] = []
        queued_tokens = 0
        for request in requests:
            prompt = "\n".join(message.content for message in request.messages)
            request_tokens = self.counter.count_tokens(prompt) + request.max_output_tokens
            if request_tokens > self.params.batch_max_queued_tokens:
                raise ValueError(
                    f"request {request.request_id} exceeds batch_max_queued_tokens"
                )
            if current and (
                len(current) >= self.params.batch_max_requests
                or queued_tokens + request_tokens > self.params.batch_max_queued_tokens
            ):
                groups.append(current)
                current = []
                queued_tokens = 0
            current.append(request)
            queued_tokens += request_tokens
        if current:
            groups.append(current)
        return groups

    def _find_remote(self, batch_key: str) -> Any | None:
        for batch in self.client.batches.list(limit=100):
            metadata = getattr(batch, "metadata", None) or {}
            if metadata.get("run_id") == self.run_id and metadata.get("batch_key") == batch_key:
                return batch
        return None

    def _persist_remote(self, remote: Any, *, request_count: int = 0) -> None:
        metadata = dict(getattr(remote, "metadata", None) or {})
        key = str(metadata["batch_key"])
        counts = getattr(remote, "request_counts", None)
        self.state.upsert_remote_batch(
            batch_key=key,
            status=str(remote.status),
            remote_batch_id=str(remote.id),
            input_file_id=getattr(remote, "input_file_id", None),
            output_file_id=getattr(remote, "output_file_id", None),
            error_file_id=getattr(remote, "error_file_id", None),
            request_count=int(getattr(counts, "total", 0) or request_count),
            completed_count=int(getattr(counts, "completed", 0) or 0),
            failed_count=int(getattr(counts, "failed", 0) or 0),
            metadata=metadata,
        )

    def _submit(self, requests: Sequence[GenerationRequest]) -> Any:
        request_ids = [str(request.request_id) for request in requests]
        key = self.batch_key(request_ids)
        input_path, _output_path, _error_path = self._paths(key)
        content = self._input_bytes(requests)
        self._atomic_bytes(input_path, content)
        estimated = sum(
            int(row["estimated_cost_microusd"] or 0)
            for request in requests
            if (
                row := self.state.connection.execute(
                    "SELECT estimated_cost_microusd FROM attempts WHERE request_id = ?",
                    (str(request.request_id),),
                ).fetchone()
            )
            is not None
        )
        self.state.upsert_remote_batch(
            batch_key=key,
            status="prepared",
            request_count=len(requests),
            estimated_cost_microusd=estimated,
            metadata={"run_id": self.run_id, "batch_key": key},
        )
        remote = self._find_remote(key)
        input_file_id = None
        if remote is None:
            with input_path.open("rb") as handle:
                uploaded = self.client.files.create(file=handle, purpose="batch")
            input_file_id = str(uploaded.id)
            self.state.upsert_remote_batch(
                batch_key=key,
                status="uploaded",
                input_file_id=input_file_id,
                request_count=len(requests),
                estimated_cost_microusd=estimated,
                metadata={"run_id": self.run_id, "batch_key": key},
            )
            remote = self.client.batches.create(
                input_file_id=input_file_id,
                endpoint="/v1/responses",
                completion_window="24h",
                metadata={"run_id": self.run_id, "batch_key": key},
                output_expires_after={"anchor": "created_at", "seconds": 2_592_000},
            )
        remote_id = str(remote.id)
        input_file_id = str(getattr(remote, "input_file_id", None) or input_file_id or "")
        self._persist_remote(remote, request_count=len(requests))
        self.state.upsert_remote_batch(
            batch_key=key,
            status=str(remote.status),
            remote_batch_id=remote_id,
            input_file_id=input_file_id or None,
            request_count=len(requests),
            estimated_cost_microusd=estimated,
            metadata={"run_id": self.run_id, "batch_key": key},
        )
        self.state.link_attempts_to_remote_batch(
            request_ids=request_ids,
            remote_batch_id=remote_id,
        )
        return remote

    def _poll(
        self,
        remote: Any,
        stop_requested: Event,
        progress_callback: Callable[[], None] | None = None,
    ) -> Any:
        while str(remote.status) not in self.TERMINAL:
            if stop_requested.is_set():
                return remote
            time.sleep(self.params.poll_interval_seconds)
            remote = self.client.batches.retrieve(str(remote.id))
            self._persist_remote(remote)
            if progress_callback is not None:
                progress_callback()
        return remote

    def _download(self, file_id: str | None, path: Path) -> bytes:
        if not file_id:
            return b""
        if path.exists():
            return path.read_bytes()
        response = self.client.files.content(file_id)
        if hasattr(response, "read"):
            content = bytes(response.read())
        else:
            content = bytes(response.content)
        self._atomic_bytes(path, content)
        return content

    def _results(self, remote: Any) -> list[BatchGenerationResult]:
        metadata = dict(getattr(remote, "metadata", None) or {})
        key = str(metadata["batch_key"])
        _input_path, output_path, error_path = self._paths(key)
        output = self._download(getattr(remote, "output_file_id", None), output_path)
        errors = self._download(getattr(remote, "error_file_id", None), error_path)
        inflight = self.state.inflight_batch_attempts(str(remote.id))
        inflight_request_ids = {str(attempt["request_id"]) for attempt in inflight}
        results: dict[str, BatchGenerationResult] = {}
        actual = 0
        for raw_line in output.decode("utf-8").splitlines():
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            request_id = str(item["custom_id"])
            if request_id not in inflight_request_ids:
                continue
            response_info = item.get("response") or {}
            if int(response_info.get("status_code") or 0) != 200:
                results[request_id] = BatchGenerationResult(
                    request_id=request_id,
                    error=f"OpenAI Batch HTTP {response_info.get('status_code')}: {response_info.get('body')}",
                )
                continue
            try:
                response = parse_openai_response(
                    response_info["body"],
                    model=self.config.model,
                    billing_mode="batch",
                    remote_batch_id=str(remote.id),
                )
            except Exception as exc:
                usage = _error_response_usage(
                    response_info["body"],
                    model=self.config.model,
                    billing_mode="batch",
                    remote_batch_id=str(remote.id),
                )
                actual += int(usage["actual_cost_microusd"] or 0)
                results[request_id] = BatchGenerationResult(
                    request_id=request_id,
                    error=f"{type(exc).__name__}: {exc}",
                    usage=usage,
                )
            else:
                actual += int(response.actual_cost_microusd or 0)
                results[request_id] = BatchGenerationResult(
                    request_id=request_id,
                    response=response,
                )
        for raw_line in errors.decode("utf-8").splitlines():
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            request_id = str(item["custom_id"])
            if request_id not in inflight_request_ids:
                continue
            error = item.get("error") or {}
            results[request_id] = BatchGenerationResult(
                request_id=request_id,
                error=f"OpenAI Batch {error.get('code')}: {error.get('message')}",
            )
        for attempt in inflight:
            request_id = str(attempt["request_id"])
            results.setdefault(
                request_id,
                BatchGenerationResult(
                    request_id=request_id,
                    error=f"OpenAI Batch {remote.status} without a result for request",
                ),
            )
        counts = getattr(remote, "request_counts", None)
        self.state.upsert_remote_batch(
            batch_key=key,
            status="downloaded",
            remote_batch_id=str(remote.id),
            input_file_id=getattr(remote, "input_file_id", None),
            output_file_id=getattr(remote, "output_file_id", None),
            error_file_id=getattr(remote, "error_file_id", None),
            request_count=int(getattr(counts, "total", 0) or len(inflight)),
            completed_count=int(getattr(counts, "completed", 0) or 0),
            failed_count=int(getattr(counts, "failed", 0) or 0),
            actual_cost_microusd=actual,
            metadata=metadata,
        )
        return list(results.values())

    def submit_and_wait(
        self,
        requests: Sequence[GenerationRequest],
        stop_requested: Event,
        progress_callback: Callable[[], None] | None = None,
    ) -> tuple[list[str], list[BatchGenerationResult]]:
        if not requests:
            return [], []
        remote_ids: list[str] = []
        results: list[BatchGenerationResult] = []
        groups = self._partitions(requests)
        for start in range(0, len(groups), self.params.max_active_batches):
            if stop_requested.is_set():
                break
            remotes = [
                self._submit(group)
                for group in groups[start : start + self.params.max_active_batches]
            ]
            if progress_callback is not None:
                progress_callback()
            remote_ids.extend(str(remote.id) for remote in remotes)
            pending = {str(remote.id): remote for remote in remotes}
            while pending and not stop_requested.is_set():
                for remote_id, remote in list(pending.items()):
                    if str(remote.status) not in self.TERMINAL:
                        remote = self.client.batches.retrieve(remote_id)
                        self._persist_remote(remote)
                        if progress_callback is not None:
                            progress_callback()
                        pending[remote_id] = remote
                    if str(remote.status) in self.TERMINAL:
                        results.extend(self._results(remote))
                        pending.pop(remote_id)
                if pending and not stop_requested.is_set():
                    time.sleep(self.params.poll_interval_seconds)
        return remote_ids, results

    def _recover_remote(self, row: dict[str, Any]) -> Any | None:
        remote_id = row.get("remote_batch_id")
        if remote_id:
            return self.client.batches.retrieve(str(remote_id))
        key = str(row["batch_key"])
        remote = self._find_remote(key)
        if remote is None and row.get("input_file_id"):
            remote = self.client.batches.create(
                input_file_id=str(row["input_file_id"]),
                endpoint="/v1/responses",
                completion_window="24h",
                metadata={"run_id": self.run_id, "batch_key": key},
                output_expires_after={"anchor": "created_at", "seconds": 2_592_000},
            )
        if remote is None:
            return None
        self._persist_remote(remote, request_count=int(row.get("request_count") or 0))
        request_ids = [
            str(item["custom_id"])
            for item in (
                json.loads(line)
                for line in self._paths(key)[0].read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        ]
        self.state.link_attempts_to_remote_batch(
            request_ids=request_ids,
            remote_batch_id=str(remote.id),
        )
        return remote

    def reconcile(
        self,
        stop_requested: Event,
        progress_callback: Callable[[], None] | None = None,
    ) -> list[tuple[str, list[BatchGenerationResult]]]:
        collected: list[tuple[str, list[BatchGenerationResult]]] = []
        for row in self.state.remote_batches():
            if row["status"] == "processed":
                remote_id = row.get("remote_batch_id")
                if not remote_id or not self.state.inflight_batch_attempts(str(remote_id)):
                    continue
            remote = self._recover_remote(row)
            if remote is None:
                continue
            remote = self._poll(remote, stop_requested, progress_callback)
            if str(remote.status) not in self.TERMINAL:
                break
            collected.append((str(remote.id), self._results(remote)))
        return collected

    def mark_processed(self, remote_batch_id: str) -> None:
        row = self.state.connection.execute(
            "SELECT * FROM remote_batches WHERE remote_batch_id = ?",
            (remote_batch_id,),
        ).fetchone()
        if row is None:
            return
        metadata = json.loads(row["metadata_json"] or "{}")
        self.state.upsert_remote_batch(
            batch_key=str(row["batch_key"]),
            status="processed",
            remote_batch_id=remote_batch_id,
            input_file_id=row["input_file_id"],
            output_file_id=row["output_file_id"],
            error_file_id=row["error_file_id"],
            request_count=int(row["request_count"]),
            completed_count=int(row["completed_count"]),
            failed_count=int(row["failed_count"]),
            estimated_cost_microusd=int(row["estimated_cost_microusd"]),
            actual_cost_microusd=int(row["actual_cost_microusd"]),
            metadata=metadata,
        )

    def close(self) -> None:
        self.client.close()
