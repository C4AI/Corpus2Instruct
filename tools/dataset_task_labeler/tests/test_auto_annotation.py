from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dataset_task_labeler.auto_annotation import AnnotationSettings, run_auto_annotation
from dataset_task_labeler.taxonomy import TASK_NAMES


QUOTE = "A fotossíntese converte luz em energia."


def _sample(root: Path, count: int = 3) -> Path:
    path = root / "pilot/annotation/sample.jsonl"
    path.parent.mkdir(parents=True)
    rows = [
        {
            "sample_id": f"a{index:04d}",
            "input_id": index,
            "document": f"Documento número {index}. {QUOTE}",
            "split": "calibration" if index % 2 else "test",
            "family": f"f{index:04d}",
        }
        for index in range(count)
    ]
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def _payload(*, quote: str = QUOTE, label: int = 1) -> dict[str, Any]:
    tasks = {name: {"label": 0, "reason": "Falta requisito da tarefa.", "evidence": []} for name in TASK_NAMES}
    tasks["definition"] = {"label": label, "reason": "O processo está descrito explicitamente.", "evidence": [quote]}
    return {"tasks": tasks}


def _response(
    *,
    payload: Any = None,
    status: str = "completed",
    output_tokens: int = 2000,
    output_text: str | None = None,
    usage: bool = True,
    refusal: bool = False,
) -> dict[str, Any]:
    response: dict[str, Any] = {
        "id": "resp_fake",
        "model": "gpt-6.2-astra-snapshot",
        "status": status,
        "output_text": output_text if output_text is not None else json.dumps(payload if payload is not None else _payload()),
        "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "refused"}]}] if refusal else [],
    }
    if usage:
        response["usage"] = {
            "input_tokens": 1000,
            "output_tokens": output_tokens,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": output_tokens // 2},
        }
    if status == "incomplete":
        response["incomplete_details"] = {"reason": "max_output_tokens"}
    return response


class FakeResponses:
    def __init__(self, responses: list[Any] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def create(self, **kwargs: Any) -> Any:
        with self.lock:
            self.calls.append(kwargs)
            item = self.responses.pop(0) if self.responses else _response()
        if isinstance(item, BaseException):
            raise item
        return item


def _client(responses: list[Any] | None = None) -> Any:
    return SimpleNamespace(responses=FakeResponses(responses))


def _reference(root: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (root / "pilot/auto_annotation/reference.jsonl").read_text().splitlines()]


def _run(root: Path, client: Any, **kwargs: Any) -> dict[str, Any]:
    settings = kwargs.pop("settings", AnnotationSettings(concurrency=1))
    return run_auto_annotation(root, settings, client=client, log=lambda _message: None, **kwargs)


def test_small_smoke_then_resume_does_not_repeat_paid_calls(tmp_path: Path) -> None:
    sample = _sample(tmp_path)
    client = _client()
    first = _run(tmp_path, client, max_docs=1)
    assert first["complete"] is False
    assert first["completed_documents"] == 1
    assert first["total_documents"] == 3
    assert len(client.responses.calls) == 1
    full = _run(tmp_path, client)
    assert full["complete"] is True
    assert full["status"] == "completed"
    assert full["completed_documents"] == 3
    assert len(client.responses.calls) == 3
    assert full["cost_usd"] == pytest.approx(3 * 0.088)
    again = _run(tmp_path, client)
    assert again["cost_usd"] == full["cost_usd"]
    assert len(client.responses.calls) == 3
    rows = _reference(tmp_path)
    assert len({row["sample_id"] for row in rows}) == 3
    assert all(row["model"] == "gpt-6.2-astra" for row in rows)
    assert full["resolved_models"] == ["gpt-6.2-astra-snapshot"]
    assert full["sample_sha256"] == hashlib.sha256(sample.read_bytes()).hexdigest()
    assert full["reference_sha256"] == hashlib.sha256((tmp_path / "pilot/auto_annotation/reference.jsonl").read_bytes()).hexdigest()
    assert full["human_validated"] is False
    assert full["validation_kind"] == "automatic"


def test_requests_are_blind_named_and_standard_tier(tmp_path: Path) -> None:
    _sample(tmp_path, 1)
    client = _client()
    _run(tmp_path, client)
    body = client.responses.calls[0]
    assert body["store"] is False
    assert body["truncation"] == "disabled"
    assert body["service_tier"] == "default"
    assert body["reasoning"] == {"effort": "high"}
    assert "tools" not in body
    schema = body["text"]["format"]["schema"]
    assert body["text"]["format"]["strict"] is True
    assert set(schema["properties"]["tasks"]["required"]) == set(TASK_NAMES)
    assert "candidate" not in json.dumps(body["input"]).lower()
    assert "gemma" not in json.dumps(body["input"]).lower()


@pytest.mark.parametrize("quote", ["uma citação inventada", ""])
def test_false_positive_evidence_becomes_uncertain_not_negative(tmp_path: Path, quote: str) -> None:
    _sample(tmp_path, 1)
    result = _run(tmp_path, _client([_response(payload=_payload(quote=quote))]))
    row = _reference(tmp_path)[0]
    assert row["mask"][0] == "2"
    assert row["tasks"]["definition"]["label"] == 2
    assert row["tasks"]["definition"]["original_label"] == 1
    assert "evidence_errors" in row["tasks"]["definition"]
    assert result["uncertain_labels"] == 1


@pytest.mark.parametrize(
    "response",
    [
        _response(status="incomplete"),
        _response(output_text="{invalid json"),
        _response(refusal=True),
        _response(payload={"tasks": {}}),
    ],
)
def test_unusable_outputs_keep_their_usage_cost_and_do_not_create_labels(tmp_path: Path, response: Any) -> None:
    _sample(tmp_path, 1)
    client = _client([response])
    settings = AnnotationSettings(concurrency=1, max_attempts=1)
    result = _run(tmp_path, client, settings=settings)
    assert result["status"] == "failed"
    assert result["completed_documents"] == 0
    assert result["failed_documents"] == 1
    assert result["cost_usd"] == pytest.approx(0.088)
    assert _reference(tmp_path) == []
    again = _run(tmp_path, client, settings=settings)
    assert again["status"] == "failed"
    assert again["cost_usd"] == result["cost_usd"]
    assert len(client.responses.calls) == 1


def test_incomplete_reason_is_preserved_for_diagnosis(tmp_path: Path) -> None:
    _sample(tmp_path, 1)
    _run(tmp_path, _client([_response(status="incomplete")]), settings=AnnotationSettings(concurrency=1, max_attempts=1))
    with sqlite3.connect(tmp_path / "pilot/auto_annotation/ledger.sqlite3") as connection:
        raw = json.loads(connection.execute("SELECT response_json FROM attempts").fetchone()[0])
    assert raw["incomplete_details"]["reason"] == "max_output_tokens"


def test_budget_is_cumulative_after_resume_and_includes_reasoning(tmp_path: Path) -> None:
    _sample(tmp_path, 3)
    client = _client([_response(output_tokens=8192)])
    settings = AnnotationSettings(concurrency=1, budget_usd=0.8)
    first = _run(tmp_path, client, settings=settings)
    assert first["status"] == "budget_exhausted"
    assert first["completed_documents"] == 1
    # Reasoning tokens are part of output_tokens, not an extra line item.
    assert first["cost_usd"] == pytest.approx(0.33568)
    assert first["cost_usd"] < first["budget_usd"]
    again = _run(tmp_path, client, settings=settings)
    assert again["cost_usd"] == first["cost_usd"]
    assert len(client.responses.calls) == 1


def test_transport_errors_keep_unknown_reservations_and_hide_exception_text(tmp_path: Path) -> None:
    _sample(tmp_path, 2)
    client = _client([TimeoutError("SECRET_MUST_NOT_APPEAR")])
    settings = AnnotationSettings(concurrency=1, budget_usd=0.8, max_attempts=1)
    messages: list[str] = []
    first = run_auto_annotation(tmp_path, settings, client=client, log=messages.append)
    assert first["unknown_charge_attempts"] == 1
    assert first["reserved_unknown_usd"] > 0
    assert first["cost_usd"] == first["reserved_unknown_usd"]
    assert all("SECRET_MUST_NOT_APPEAR" not in message for message in messages)
    again = _run(tmp_path, client, settings=settings)
    assert again["cost_usd"] == first["cost_usd"]
    assert len(client.responses.calls) == 1


def test_missing_usage_keeps_a_reservation_even_for_valid_annotations(tmp_path: Path) -> None:
    _sample(tmp_path, 1)
    result = _run(tmp_path, _client([_response(usage=False)]))
    assert result["complete"] is True
    assert result["cost_usd"] > 0
    assert result["reserved_unknown_usd"] == result["cost_usd"]


@pytest.mark.parametrize(
    "settings",
    [AnnotationSettings(model="gpt-6.2-sol"), AnnotationSettings(reasoning_effort="medium"), AnnotationSettings(max_output_tokens=16384)],
)
def test_changed_model_or_prompt_settings_refuse_to_reuse_reference(tmp_path: Path, settings: AnnotationSettings) -> None:
    _sample(tmp_path, 1)
    client = _client()
    _run(tmp_path, client)
    with pytest.raises(ValueError, match="identity changed"):
        _run(tmp_path, client, settings=settings)
    assert len(client.responses.calls) == 1


def test_changed_sample_refuses_to_reuse_previous_reference(tmp_path: Path) -> None:
    path = _sample(tmp_path, 1)
    client = _client()
    _run(tmp_path, client)
    path.write_text(path.read_text().replace("fotossíntese", "outro processo"))
    with pytest.raises(ValueError, match="identity changed"):
        _run(tmp_path, client)


def test_budget_can_change_without_resetting_costs_or_annotations(tmp_path: Path) -> None:
    _sample(tmp_path, 2)
    client = _client()
    first = _run(tmp_path, client, max_docs=1)
    result = _run(tmp_path, client, settings=AnnotationSettings(budget_usd=1, concurrency=1))
    assert result["complete"] is True
    assert result["cost_usd"] == pytest.approx(first["cost_usd"] + 0.088)
    assert len(client.responses.calls) == 2


def test_stop_flag_prevents_new_paid_requests(tmp_path: Path) -> None:
    _sample(tmp_path, 2)
    client = _client()
    result = _run(tmp_path, client, stop=SimpleNamespace(requested=True))
    assert result["status"] == "interrupted"
    assert result["cost_usd"] == 0
    assert len(client.responses.calls) == 0


def test_completed_resume_preserves_manifest_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _sample(tmp_path, 1)
    client = _client()
    _run(tmp_path, client)
    path = tmp_path / "pilot/auto_annotation/manifest.json"
    before = path.read_bytes()
    monkeypatch.setattr("dataset_task_labeler.auto_annotation.time.strftime", lambda *_args: "2099-01-01T00:00:00Z")
    _run(tmp_path, client)
    assert path.read_bytes() == before
    assert len(client.responses.calls) == 1


def test_previous_process_unknown_attempt_keeps_its_charge_after_recovery(tmp_path: Path) -> None:
    _sample(tmp_path, 1)
    settings = AnnotationSettings(concurrency=1, max_attempts=2)
    client = _client()
    _run(tmp_path, client, settings=settings, stop=SimpleNamespace(requested=True))
    with sqlite3.connect(tmp_path / "pilot/auto_annotation/ledger.sqlite3") as connection:
        connection.execute(
            "INSERT INTO attempts(sample_id,number,reserved_microusd,status,started_at) VALUES ('a0000',1,123000,'started',0)"
        )
    result = _run(tmp_path, client, settings=settings)
    assert result["complete"] is True
    assert result["attempts"] == 2
    assert result["unknown_charge_attempts"] == 1
    assert result["cost_usd"] == pytest.approx(0.123 + 0.088)
    assert result["reserved_unknown_usd"] == 0.123


def test_cache_usage_is_billed_at_separate_rates(tmp_path: Path) -> None:
    _sample(tmp_path, 1)
    response = _response()
    response["usage"]["input_tokens_details"] = {"cached_tokens": 500, "cache_write_tokens": 100}
    result = _run(tmp_path, _client([response]))
    assert result["cost_usd"] == pytest.approx(0.0844)


def test_missing_cache_write_usage_is_charged_conservatively(tmp_path: Path) -> None:
    _sample(tmp_path, 1)
    response = _response()
    response["usage"]["input_tokens_details"] = {"cached_tokens": 500}
    result = _run(tmp_path, _client([response]))
    # 500 unknown uncached tokens reserve the cache-write premium, even though
    # older SDKs expose only cached reads in the typed usage object.
    assert result["cost_usd"] == pytest.approx(0.0852)
    assert result["conservative_cache_write_attempts"] == 1
    assert _reference(tmp_path)[0]["usage"]["cache_write_tokens_estimated"] == 1


@pytest.mark.parametrize("reported_writes", [0, 100])
def test_old_usage_records_are_reconciled_without_freeing_budget(tmp_path: Path, reported_writes: int) -> None:
    _sample(tmp_path, 1)
    response = _response()
    response["usage"]["input_tokens_details"] = {"cached_tokens": 500, "cache_write_tokens": reported_writes}
    client = _client([response])
    first = _run(tmp_path, client)
    database = tmp_path / "pilot/auto_annotation/ledger.sqlite3"
    with sqlite3.connect(database) as connection:
        usage = json.loads(connection.execute("SELECT usage_json FROM attempts").fetchone()[0])
        usage.pop("cache_write_tokens_estimated")
        connection.execute("UPDATE attempts SET usage_json=?", (json.dumps(usage),))
    resumed = _run(tmp_path, client)
    assert len(client.responses.calls) == 1
    if reported_writes:
        assert resumed["cost_usd"] == first["cost_usd"]
        assert resumed["conservative_cache_write_attempts"] == 0
    else:
        assert resumed["cost_usd"] > first["cost_usd"]
        assert resumed["conservative_cache_write_attempts"] == 1
        assert _reference(tmp_path)[0]["cost_usd"] == resumed["cost_usd"]


def test_inflight_request_is_reserved_without_being_counted_as_a_failure(tmp_path: Path) -> None:
    _sample(tmp_path, 2)
    second_started = threading.Event()
    release_second = threading.Event()
    lock = threading.Lock()
    calls = 0

    def create(**_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        with lock:
            number = calls
            calls += 1
        if number == 0:
            assert second_started.wait(timeout=5)
        else:
            second_started.set()
            assert release_second.wait(timeout=5)
        return _response()

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    path = tmp_path / "pilot/auto_annotation/manifest.json"
    with ThreadPoolExecutor(max_workers=1) as runner:
        future = runner.submit(_run, tmp_path, client, settings=AnnotationSettings(concurrency=2))
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if path.exists():
                    progress = json.loads(path.read_text())
                    if progress["completed_documents"] == 1:
                        break
                time.sleep(0.01)
            else:
                pytest.fail("did not observe a completed annotation with another request in flight")
            assert progress["failed_documents"] == 0
            assert progress["reserved_unknown_usd"] > 0
        finally:
            release_second.set()
        finished = future.result(timeout=5)
    assert finished["complete"] is True
    assert finished["failed_documents"] == 0
