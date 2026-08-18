from __future__ import annotations

import json
import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from sft_dataset_creator.config import BatchingConfig, GenerationConfig
from sft_dataset_creator.engine import GenerationJob, _request_stream
from sft_dataset_creator.models import ChatMessage, GenerationRequest, PlannedSlot
from sft_dataset_creator.openai_api import (
    OPENAI_API_BASE_URL,
    PUBLIC_REASONING_CLOSE,
    PUBLIC_REASONING_OPEN,
    OpenAIAPIBackend,
    OpenAIBatchCoordinator,
    calculate_cost_microusd,
    parse_openai_response,
    response_body,
    with_openai_defaults,
)
from sft_dataset_creator.state import RunState
from sft_dataset_creator.task_contracts import response_schema_for_task


def _config(
    *,
    model: str = "gpt-5.6-luna",
    api_mode: str = "online",
    **param_overrides,
) -> GenerationConfig:
    params = with_openai_defaults(
        param_overrides,
        model=model,
        api_mode=api_mode,
        budget_usd=1.0,
        budget_stop_usd=0.95,
        poll_interval_seconds=0.001,
    )
    return GenerationConfig(
        plugin="openai_api",
        model=model,
        context_window=1_050_000 if model.startswith("gpt-5.6") else 400_000,
        max_input_tokens=1_045_904 if model.startswith("gpt-5.6") else 395_904,
        max_output_tokens=4_096,
        params=params,
        batching=BatchingConfig(
            mode="async",
            max_inflight_requests=4,
            queue_capacity=8,
        ),
    )


def _request(request_id: str = "slot-a1") -> GenerationRequest:
    return GenerationRequest(
        request_id=request_id,
        slot_id=request_id.rsplit("-a", 1)[0],
        document_id="brasil",
        task="definition",
        difficulty="easy",
        messages=[
            ChatMessage(role="system", content="Responda em JSON."),
            ChatMessage(role="user", content="Defina Brasil."),
            ChatMessage(role="assistant", content=""),
        ],
        response_schema={
            "type": "object",
            "additionalProperties": False,
            "required": ["ok"],
            "properties": {"ok": {"type": "boolean"}},
        },
        max_output_tokens=128,
    )


def _response(
    *,
    response_id: str = "resp_1",
    cached_tokens: int = 250,
    reasoning_tokens: int = 17,
) -> dict:
    return {
        "id": response_id,
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": '{"ok":true}'}],
            }
        ],
        "usage": {
            "input_tokens": 1_000,
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "output_tokens": 100,
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


def test_responses_body_is_strict_official_contract() -> None:
    body = response_body(_request(), _config())
    assert body["store"] is False
    assert body["truncation"] == "disabled"
    assert body["reasoning"] == {"effort": "low"}
    assert body["text"]["verbosity"] == "low"
    assert body["text"]["format"]["type"] == "json_schema"
    assert body["text"]["format"]["strict"] is True
    assert "oneOf" not in json.dumps(body["text"]["format"]["schema"])
    assert body["prompt_cache_key"].startswith("sft-doc-")
    assert "response_format" not in body


def test_task_union_is_flattened_to_strict_root_object() -> None:
    request = _request().model_copy(
        update={"response_schema": response_schema_for_task("definition")}
    )
    schema = response_body(request, _config())["text"]["format"]["schema"]
    assert schema["type"] == "object"
    assert "oneOf" not in schema
    assert set(schema["required"]) == set(schema["properties"])
    assert {"applicable", "reason", "system", "risk", "instruction", "input", "output", "evidence"} == set(
        schema["properties"]
    )


def test_reasoning_transport_uses_public_tags_and_restores_contract() -> None:
    request = _request().model_copy(
        update={
            "task": "reasoning",
            "response_schema": response_schema_for_task("reasoning"),
        }
    )
    body = response_body(request, _config())
    assert PUBLIC_REASONING_OPEN in body["instructions"]
    assert "<think>" not in json.dumps(body["text"]["format"]["schema"])
    response = _response()
    response["output"][0]["content"][0]["text"] = json.dumps(
        {
            "output": (
                f"{PUBLIC_REASONING_OPEN}\nJustificativa verificável.\n"
                f"{PUBLIC_REASONING_CLOSE}\n\nResposta final."
            )
        }
    )
    parsed = parse_openai_response(
        response,
        model="gpt-5.6-luna",
        billing_mode="online",
    )
    assert parsed.payload["output"] == (
        "<think>\nJustificativa verificável.\n</think>\n\nResposta final."
    )
    response["output"][0]["content"][0]["text"] = json.dumps(
        {
            "output": (
                f"<think>\n{PUBLIC_REASONING_OPEN}\nJustificativa verificável.\n"
                f"{PUBLIC_REASONING_CLOSE}\n\nRESPOSTA FINAL:\nResposta final.\n"
                "</think>\n\nResposta final."
            )
        }
    )
    hybrid = parse_openai_response(
        response,
        model="gpt-5.6-luna",
        billing_mode="online",
    )
    assert hybrid.payload["output"] == (
        "<think>\nJustificativa verificável.\n</think>\n\nResposta final."
    )
    response["output"][0]["content"][0]["text"] = json.dumps(
        {
            "output": (
                f"<think>\n{PUBLIC_REASONING_OPEN}\\nJustificativa verificável."
                f"\\n{PUBLIC_REASONING_CLOSE}\n\nRESPOSTA FINAL:\nResposta final."
            )
        }
    )
    escaped = parse_openai_response(
        response,
        model="gpt-5.6-luna",
        billing_mode="online",
    )
    assert escaped.payload["output"] == (
        "<think>\nJustificativa verificável.\n</think>\n\nResposta final."
    )


def test_parser_accepts_structured_output_and_detailed_usage() -> None:
    parsed = parse_openai_response(
        _response(),
        model="gpt-5.6-luna",
        billing_mode="online",
    )
    assert parsed.payload == {"ok": True}
    assert parsed.input_tokens == 1_000
    assert parsed.cached_input_tokens == 250
    assert parsed.reasoning_tokens == 17
    assert parsed.provider_request_id == "resp_1"
    assert parsed.actual_cost_microusd == calculate_cost_microusd(
        model="gpt-5.6-luna",
        input_tokens=1_000,
        cached_input_tokens=250,
        output_tokens=100,
    )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}, "incomplete"),
        (
            {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "refusal", "refusal": "Não posso."}],
                    }
                ],
            },
            "refused",
        ),
        (
            {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "não é json"}],
                    }
                ],
            },
            "valid JSON",
        ),
    ],
)
def test_parser_rejects_incomplete_refusal_and_unstructured_output(
    payload: dict,
    message: str,
) -> None:
    with pytest.raises((RuntimeError, ValueError), match=message):
        parse_openai_response(payload, model="gpt-5.6-luna", billing_mode="online")


def test_cost_calculation_handles_cache_batch_and_long_context() -> None:
    ordinary = calculate_cost_microusd(
        model="gpt-5.6-luna",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
    )
    cached = calculate_cost_microusd(
        model="gpt-5.6-luna",
        input_tokens=1_000_000,
        cached_input_tokens=1_000_000,
        output_tokens=1_000_000,
    )
    batch = calculate_cost_microusd(
        model="gpt-5.6-luna",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        billing_mode="batch",
    )
    short = calculate_cost_microusd(
        model="gpt-5.6-luna",
        input_tokens=272_000,
        output_tokens=1_000,
    )
    long = calculate_cost_microusd(
        model="gpt-5.6-luna",
        input_tokens=272_001,
        output_tokens=1_000,
    )
    assert ordinary == 11_000_000  # long-context multipliers: 2x input, 1.5x output
    assert cached == 9_200_000
    assert batch == ordinary // 2
    assert long > short * 1.9


def test_official_backend_ignores_openai_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []

    class Client:
        def __init__(self, **kwargs):
            captured.append(kwargs)
            self.responses = SimpleNamespace(create=lambda **_kwargs: _response())

        def close(self):
            return None

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://untrusted.invalid/v1")
    monkeypatch.setattr("openai.OpenAI", Client)
    monkeypatch.setattr("openai.AsyncOpenAI", Client)
    backend = OpenAIAPIBackend(_config())
    assert all(item["base_url"] == OPENAI_API_BASE_URL for item in captured)
    assert backend.generate_json(_request()).payload == {"ok": True}
    assert "test-key" not in json.dumps(backend.config.model_dump(mode="json"))


def test_official_backend_rejects_alternate_api_key_environment() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        _config(api_key_env="ANOTHER_API_KEY")


@pytest.mark.parametrize("message", ["429 rate limit", "request timed out", "500 server error"])
def test_online_transport_errors_propagate_without_unstructured_fallback(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
) -> None:
    class SyncClient:
        def __init__(self, **_kwargs):
            self.responses = SimpleNamespace(create=lambda **_kwargs: _response())

        def close(self):
            return None

    class AsyncResponses:
        async def create(self, **_kwargs):
            raise RuntimeError(message)

    class AsyncClient:
        def __init__(self, **_kwargs):
            self.responses = AsyncResponses()

        async def close(self):
            return None

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("openai.OpenAI", SyncClient)
    monkeypatch.setattr("openai.AsyncOpenAI", AsyncClient)
    backend = OpenAIAPIBackend(_config())
    with pytest.raises(RuntimeError, match=message):
        asyncio.run(backend.async_generate_json(_request()))


def test_budget_reservations_are_atomic_and_release_after_finished_error(tmp_path: Path) -> None:
    with RunState(tmp_path / "run.db") as state:
        state.insert_slots(
            [
                PlannedSlot(
                    id=f"slot-{index}",
                    document_id="brasil",
                    task="definition",
                    difficulty="easy",
                    ordinal=index,
                )
                for index in range(2)
            ]
        )
        for index in range(2):
            assert state.reserve_attempt(
                slot_id=f"slot-{index}",
                attempt=1,
                document_id="brasil",
                request_id=f"slot-{index}-a1",
                backend="openai_api",
                model="gpt-5.6-luna",
            )
            assert state.mark_attempt_prepared(f"slot-{index}-a1")
        assert state.reserve_attempt_cost(
            "slot-0-a1",
            estimated_cost_microusd=600_000,
            stop_microusd=950_000,
        )
        assert not state.reserve_attempt_cost(
            "slot-1-a1",
            estimated_cost_microusd=400_000,
            stop_microusd=950_000,
        )
        state.record_attempt(
            None,
            slot_id="slot-0",
            attempt=1,
            document_id="brasil",
            request_id="slot-0-a1",
            error="429 rate limit",
            backend="openai_api",
            model="gpt-5.6-luna",
        )
        assert state.reserve_attempt_cost(
            "slot-1-a1",
            estimated_cost_microusd=400_000,
            stop_microusd=950_000,
        )


def test_api_operational_metrics_track_retries_rate_limits_and_latency(
    tmp_path: Path,
) -> None:
    with RunState(tmp_path / "run.db") as state:
        state.insert_slots(
            [
                PlannedSlot(
                    id="slot-0",
                    document_id="brasil",
                    task="definition",
                    difficulty="easy",
                    ordinal=0,
                )
            ]
        )
        state.record_attempt(
            None,
            slot_id="slot-0",
            attempt=1,
            document_id="brasil",
            request_id="slot-0-a1",
            error="429 rate_limit_exceeded",
            latency_seconds=0.1,
            backend="openai_api",
            model="gpt-5.6-luna",
            dispatched=True,
            backend_result_received=True,
        )
        state.record_attempt(
            None,
            slot_id="slot-0",
            attempt=2,
            document_id="brasil",
            request_id="slot-0-a2",
            error="request timed out",
            latency_seconds=0.9,
            backend="openai_api",
            model="gpt-5.6-luna",
            dispatched=True,
            backend_result_received=True,
        )
        assert state.api_operational_metrics() == {
            "calls": 2,
            "retries": 1,
            "rate_limit_errors": 1,
            "timeout_errors": 1,
            "failed_attempts": 2,
            "latency_p50_seconds": 0.1,
            "latency_p95_seconds": 0.9,
            "batch_duration_p50_seconds": 0.0,
            "batch_duration_p95_seconds": 0.0,
            "remote_batches_by_status": {},
        }


def test_budget_stop_releases_every_prepared_request_that_was_not_dispatched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slots = [
        PlannedSlot(
            id=f"slot-{index}",
            document_id="brasil",
            task="definition",
            difficulty="easy",
            ordinal=index,
        )
        for index in range(4)
    ]
    jobs = [
        GenerationJob(slot=slot, attempt=1, document_id=slot.document_id)
        for slot in slots
    ]
    requests = [
        _request(f"slot-{index}-a1").model_copy(
            update={"slot_id": f"slot-{index}", "document_id": "brasil"}
        )
        for index in range(4)
    ]
    monkeypatch.setattr(
        "sft_dataset_creator.engine._prepare_matrix_request_chunk",
        lambda *_args, **_kwargs: (requests, []),
    )
    monkeypatch.setattr(
        "sft_dataset_creator.openai_api.estimate_request_cost_microusd",
        lambda **_kwargs: 400_000,
    )
    config = _config(api_mode="batch")
    with RunState(tmp_path / "run.db") as state:
        state.insert_slots(slots)
        yielded = list(
            _request_stream(
                state,
                jobs,
                None,  # type: ignore[arg-type]
                config,
                "pt-BR",
                42,
                SimpleNamespace(count_tokens=lambda _text: 1_000),
                {},
                threading.Lock(),
                None,
                threading.Event(),
                True,
                matrix=True,
            )
        )
        assert [str(request.request_id) for request in yielded] == [
            "slot-0-a1",
            "slot-1-a1",
        ]
        attempts = state.connection.execute(
            "SELECT request_id, status, estimated_cost_microusd "
            "FROM attempts ORDER BY request_id"
        ).fetchall()
        assert [tuple(row) for row in attempts] == [
            ("slot-0-a1", "prepared", 400_000),
            ("slot-1-a1", "prepared", 400_000),
        ]
        pending = [
            (slot.id, attempt)
            for slot, attempt in state.pending_slots(max_attempts=3)
        ]
        assert ("slot-2", 1) in pending
        assert ("slot-3", 1) in pending
        assert state.connection.execute(
            "SELECT attempt_count FROM slots WHERE id = 'slot-2'"
        ).fetchone()[0] == 0
        assert state.connection.execute(
            "SELECT attempt_count FROM slots WHERE id = 'slot-3'"
        ).fetchone()[0] == 0


class _FakeBatchService:
    def __init__(self) -> None:
        self.uploads: dict[str, bytes] = {}
        self.outputs: dict[str, bytes] = {}
        self.batches_by_id: dict[str, SimpleNamespace] = {}
        self.fail_after_create = False

    def client(self):
        service = self

        class Files:
            def create(self, *, file, purpose):
                file_id = f"file-{len(service.uploads) + 1}"
                service.uploads[file_id] = file.read()
                return SimpleNamespace(id=file_id)

            def content(self, file_id):
                return SimpleNamespace(content=service.outputs[file_id])

        class Batches:
            def list(self, limit=100):
                return list(service.batches_by_id.values())

            def create(self, *, input_file_id, endpoint, completion_window, metadata, **_kwargs):
                batch_id = f"batch-{len(service.batches_by_id) + 1}"
                output_file_id = f"output-{batch_id}"
                lines = []
                for raw in service.uploads[input_file_id].decode().splitlines():
                    custom_id = json.loads(raw)["custom_id"]
                    lines.append(
                        json.dumps(
                            {
                                "custom_id": custom_id,
                                "response": {"status_code": 200, "body": _response(response_id=f"resp-{custom_id}")},
                            }
                        )
                    )
                service.outputs[output_file_id] = ("\n".join(reversed(lines)) + "\n").encode()
                batch = SimpleNamespace(
                    id=batch_id,
                    status="completed",
                    metadata=metadata,
                    input_file_id=input_file_id,
                    output_file_id=output_file_id,
                    error_file_id=None,
                    request_counts=SimpleNamespace(total=len(lines), completed=len(lines), failed=0),
                )
                service.batches_by_id[batch_id] = batch
                if service.fail_after_create:
                    service.fail_after_create = False
                    raise RuntimeError("simulated crash after remote creation")
                return batch

            def retrieve(self, batch_id):
                return service.batches_by_id[batch_id]

        return SimpleNamespace(files=Files(), batches=Batches(), close=lambda: None)


def _prepared_batch_state(state: RunState, requests: list[GenerationRequest]) -> None:
    for index, request in enumerate(requests):
        state.insert_slots(
            [
                PlannedSlot(
                    id=request.slot_id,
                    document_id=request.document_id,
                    task=request.task,
                    difficulty=request.difficulty,
                    ordinal=index,
                )
            ]
        )
        assert state.reserve_attempt(
            slot_id=request.slot_id,
            attempt=1,
            document_id=request.document_id,
            request_id=str(request.request_id),
            backend="openai_api",
            model="gpt-5.6-luna",
        )
        assert state.mark_attempt_prepared(
            str(request.request_id),
            request_json=request.model_dump_json(),
        )
        assert state.reserve_attempt_cost(
            str(request.request_id),
            estimated_cost_microusd=1_000,
            stop_microusd=950_000,
        )


def test_batch_splits_results_out_of_order_and_persists_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _FakeBatchService()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("openai.OpenAI", lambda **_kwargs: service.client())
    config = _config(
        api_mode="batch",
        batch_max_requests=1,
        max_active_batches=2,
    )
    requests = [_request("slot-0-a1"), _request("slot-1-a1")]
    with RunState(tmp_path / "run.db") as state:
        _prepared_batch_state(state, requests)
        coordinator = OpenAIBatchCoordinator(config, tmp_path, state, "run-test")
        progress_updates: list[bool] = []
        remote_ids, results = coordinator.submit_and_wait(
            requests,
            SimpleNamespace(is_set=lambda: False),
            progress_callback=lambda: progress_updates.append(True),
        )
        assert remote_ids == ["batch-1", "batch-2"]
        assert {result.request_id for result in results} == {"slot-0-a1", "slot-1-a1"}
        assert all(result.response and result.response.billing_mode == "batch" for result in results)
        assert len(list((tmp_path / "api_batches").glob("*.input.jsonl"))) == 2
        assert len(state.remote_batches()) == 2
        assert progress_updates


def test_batch_resume_finds_remote_after_crash_between_create_and_persist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _FakeBatchService()
    service.fail_after_create = True
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("openai.OpenAI", lambda **_kwargs: service.client())
    config = _config(api_mode="batch")
    request = _request()
    with RunState(tmp_path / "run.db") as state:
        _prepared_batch_state(state, [request])
        first = OpenAIBatchCoordinator(config, tmp_path, state, "run-test")
        with pytest.raises(RuntimeError, match="simulated crash"):
            first.submit_and_wait([request], SimpleNamespace(is_set=lambda: False))
        assert state.remote_batches()[0]["remote_batch_id"] is None
        resumed = OpenAIBatchCoordinator(config, tmp_path, state, "run-test")
        reconciled = resumed.reconcile(SimpleNamespace(is_set=lambda: False))
        assert len(reconciled) == 1
        remote_id, results = reconciled[0]
        assert remote_id == "batch-1"
        assert results[0].request_id == request.request_id
        assert state.inflight_batch_attempts(remote_id)


def test_batch_resume_reconciles_processed_batch_with_inflight_attempts_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _FakeBatchService()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("openai.OpenAI", lambda **_kwargs: service.client())
    requests = [_request("slot-0-a1"), _request("slot-1-a1")]
    with RunState(tmp_path / "run.db") as state:
        _prepared_batch_state(state, requests)
        coordinator = OpenAIBatchCoordinator(
            _config(api_mode="batch"),
            tmp_path,
            state,
            "run-test",
        )
        remote = coordinator._submit(requests)
        state.record_attempt(
            None,
            slot_id="slot-0",
            attempt=1,
            document_id="brasil",
            request_id="slot-0-a1",
            error="already reconciled",
            dispatched=True,
            backend_result_received=True,
        )
        coordinator.mark_processed(str(remote.id))

        reconciled = coordinator.reconcile(SimpleNamespace(is_set=lambda: False))
        assert len(reconciled) == 1
        remote_id, results = reconciled[0]
        assert remote_id == str(remote.id)
        assert [result.request_id for result in results] == ["slot-1-a1"]

        state.record_attempt(
            None,
            slot_id="slot-1",
            attempt=1,
            document_id="brasil",
            request_id="slot-1-a1",
            error="reconciled",
            dispatched=True,
            backend_result_received=True,
        )
        coordinator.mark_processed(remote_id)
        assert coordinator.reconcile(SimpleNamespace(is_set=lambda: False)) == []


def test_batch_partial_failure_matches_each_custom_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _FakeBatchService()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("openai.OpenAI", lambda **_kwargs: service.client())
    requests = [_request("slot-0-a1"), _request("slot-1-a1")]
    with RunState(tmp_path / "run.db") as state:
        _prepared_batch_state(state, requests)
        coordinator = OpenAIBatchCoordinator(
            _config(api_mode="batch"),
            tmp_path,
            state,
            "run-test",
        )
        remote = coordinator._submit(requests)
        output_file_id = str(remote.output_file_id)
        service.outputs[output_file_id] = (
            json.dumps(
                {
                    "custom_id": "slot-0-a1",
                    "response": {
                        "status_code": 200,
                        "body": _response(response_id="resp-slot-0-a1"),
                    },
                }
            )
            + "\n"
        ).encode()
        remote.error_file_id = "errors-batch-1"
        service.outputs[remote.error_file_id] = (
            json.dumps(
                {
                    "custom_id": "slot-1-a1",
                    "error": {"code": "rate_limit_exceeded", "message": "retry later"},
                }
            )
            + "\n"
        ).encode()
        results = {
            result.request_id: result
            for result in coordinator._results(remote)
        }
        assert results["slot-0-a1"].response is not None
        assert results["slot-1-a1"].response is None
        assert "rate_limit_exceeded" in str(results["slot-1-a1"].error)


def test_expired_batch_marks_only_its_inflight_requests_as_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _FakeBatchService()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("openai.OpenAI", lambda **_kwargs: service.client())
    request = _request()
    with RunState(tmp_path / "run.db") as state:
        _prepared_batch_state(state, [request])
        coordinator = OpenAIBatchCoordinator(
            _config(api_mode="batch"),
            tmp_path,
            state,
            "run-test",
        )
        remote = coordinator._submit([request])
        remote.status = "expired"
        remote.output_file_id = None
        results = coordinator._results(remote)
        assert len(results) == 1
        assert results[0].request_id == request.request_id
        assert results[0].response is None
        assert "expired without a result" in str(results[0].error)


def test_incomplete_batch_response_preserves_billable_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _FakeBatchService()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("openai.OpenAI", lambda **_kwargs: service.client())
    request = _request()
    with RunState(tmp_path / "run.db") as state:
        _prepared_batch_state(state, [request])
        coordinator = OpenAIBatchCoordinator(
            _config(api_mode="batch"),
            tmp_path,
            state,
            "run-test",
        )
        remote = coordinator._submit([request])
        body = _response(response_id="resp-incomplete")
        body["status"] = "incomplete"
        body["incomplete_details"] = {"reason": "max_output_tokens"}
        service.outputs[str(remote.output_file_id)] = (
            json.dumps(
                {
                    "custom_id": str(request.request_id),
                    "response": {"status_code": 200, "body": body},
                }
            )
            + "\n"
        ).encode()

        result = coordinator._results(remote)[0]
        assert result.response is None
        assert "max_output_tokens" in str(result.error)
        assert result.usage["input_tokens"] == 1_000
        assert result.usage["output_tokens"] == 100
        assert result.usage["reasoning_tokens"] == 17
        assert result.usage["actual_cost_microusd"] > 0


def test_multi_run_dashboard_exposes_isolated_runs(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sft_dataset_creator.dashboard import create_dashboard_app

    roots = [tmp_path / "gemma", tmp_path / "openai"]
    for index, root in enumerate(roots):
        root.mkdir()
        (root / "progress.json").write_text(
            json.dumps(
                {
                    "status": "running",
                    "target": 25,
                    "finalized": index,
                    "attempted_calls": index,
                }
            ),
            encoding="utf-8",
        )
        (root / "config.resolved.json").write_text(
            json.dumps(
                {
                    "name": root.name,
                    "generation": {
                        "plugin": "vllm_local" if index == 0 else "openai_api",
                        "model": "gemma" if index == 0 else "gpt-5.6-luna",
                    },
                }
            ),
            encoding="utf-8",
        )
    client = TestClient(create_dashboard_app(roots))
    payload = client.get("/api/runs").json()
    assert [item["name"] for item in payload] == ["gemma", "openai"]
    assert [item["backend"] for item in payload] == ["vllm_local", "openai_api"]
    assert "Execuções SFT em paralelo" in client.get("/").text
