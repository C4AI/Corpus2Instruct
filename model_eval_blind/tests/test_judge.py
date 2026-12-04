from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import pytest

from model_eval_blind import judge


def candidate(blind_id="item-001-A"):
    return {
        "blind_id": blind_id, "id_item": "item-001", "letra": "A",
        "documento": "A biblioteca foi inaugurada em 1952.", "tarefa": "closed_qa",
        "variante": {}, "dificuldade": "easy",
        "instrucoes_tarefa": "Crie uma pergunta autocontida sobre a data de inauguração.",
        "formato_resposta": "ano em algarismos",
        "exemplo": {"instrucao": "Em que ano a biblioteca foi inaugurada?", "entrada": "", "saida": "1952"},
        "checks": [], "document_cluster": "local-document-hash",
        "model_id": "PRIVATE-MODEL-CANARY", "candidate_id": "PRIVATE-CANDIDATE-CANARY",
        "braco": "PRIVATE-ARM-CANARY",
    }


def scores():
    return {
        **{criterion: {"justificativa": "O conteúdo atende ao requisito observado.", "nota": 4} for criterion in judge.CRITERIA},
        "veredito": "aceitavel",
    }


def response(**changes):
    value = SimpleNamespace(
        id="resp_fake", model=judge.MODEL, status="completed", output=[],
        output_text=json.dumps(scores(), ensure_ascii=False),
        usage=SimpleNamespace(
            input_tokens=4000, output_tokens=1600,
            input_tokens_details=SimpleNamespace(cached_tokens=0),
            output_tokens_details=SimpleNamespace(reasoning_tokens=1000),
        ),
    )
    for name, change in changes.items():
        setattr(value, name, change)
    return value


class FakeClient:
    def __init__(self, outcomes=None, delay=0):
        self.responses = self
        self.calls = []
        self.outcomes = list(outcomes or [])
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.delay = delay

    def create(self, **kwargs):
        with self.lock:
            self.calls.append(deepcopy(kwargs))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            outcome = self.outcomes.pop(0) if self.outcomes else response()
        try:
            if self.delay:
                time.sleep(self.delay)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        finally:
            with self.lock:
                self.active -= 1


class HTTPErrorForTest(Exception):
    def __init__(self, status_code):
        super().__init__("SECRET-ERROR-BODY-MUST-NOT-BE-LOGGED")
        self.status_code = status_code


def read_events(directory: Path):
    return [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]


def test_request_uses_allowlist_and_ordered_justifications():
    request = judge.build_request(candidate())
    encoded = json.dumps(request)
    assert "PRIVATE-" not in encoded
    assert "document_cluster" not in encoded
    assert "id_item" not in encoded
    assert "blind_id" not in encoded
    assert request["model"] == "gpt-6.2-sol"
    assert request["reasoning"] == {"effort": "medium"}
    assert request["extra_body"] == {"prompt_cache_options": {"mode": "explicit"}}
    assert request["store"] is False
    assert "temperature" not in request
    assert list(request["text"]["format"]["schema"]["properties"])[-1] == "veredito"
    for criterion in judge.CRITERIA:
        assert list(request["text"]["format"]["schema"]["properties"][criterion]["properties"]) == ["justificativa", "nota"]
    payload = json.loads(request["input"][1]["content"])
    assert set(payload) == {"letra", "documento", "tarefa", "variante", "dificuldade", "instrucoes_tarefa", "formato_resposta", "exemplo"}


def test_private_metadata_inside_variant_is_rejected():
    value = candidate()
    value["variante"] = {"nested": {"model_id": "PRIVATE-MODEL-CANARY"}}
    with pytest.raises(ValueError):
        judge.build_request(value)


@pytest.mark.parametrize("bad_grade", [True, 0, 6, 4.0, "4"])
def test_grades_are_strict_integers(bad_grade):
    value = scores()
    value["fidelidade"]["nota"] = bad_grade
    with pytest.raises(ValueError):
        judge.validate_scores(value)


def test_runner_resumes_without_repeating_completed_calls(tmp_path):
    client = FakeClient()
    manifest = judge.run_evaluations([candidate()], tmp_path, budget_usd=1, concurrency=2, client=client)
    assert manifest["status"] == "complete"
    assert manifest["valid_results"] == 3
    assert manifest["attempted_calls"] == 3
    assert manifest["known_cost_usd"] == pytest.approx(0.072)
    assert manifest["estimated_liability_usd"] == 0
    assert manifest["usage"]["output_tokens"] == 4800
    assert manifest["usage"]["reasoning_tokens"] == 3000
    assert len(client.calls) == 3
    config = json.loads((tmp_path / "config.json").read_text())
    assert manifest["config_hash"] == judge._digest(config)
    resumed = FakeClient()
    again = judge.run_evaluations([candidate()], tmp_path, budget_usd=1, client=resumed)
    assert again["status"] == "complete"
    assert again["known_cost_usd"] == manifest["known_cost_usd"]
    assert resumed.calls == []
    changed = candidate()
    changed["documento"] += " A data foi corrigida."
    with pytest.raises(ValueError, match="mudaram"):
        judge.run_evaluations([changed], tmp_path, budget_usd=1, client=resumed)


def test_budget_blocks_before_api_or_credential_access(tmp_path, monkeypatch):
    def forbidden(_env):
        raise AssertionError("Credentials should not be accessed")
    monkeypatch.setattr(judge, "_make_client", forbidden)
    result = judge.run_evaluations([candidate()], tmp_path, budget_usd=0.0001)
    assert result["status"] == "budget_exceeded"
    assert result["attempted_calls"] == 0
    assert result["valid_results"] == 0
    assert result["cost_usd"] == 0


def test_concurrent_reservations_wait_instead_of_exceeding_budget(tmp_path):
    cap = judge._reservation(judge.build_request(candidate()))
    client = FakeClient(delay=0.015)
    manifest = judge.run_evaluations(
        [candidate()], tmp_path, budget_usd=cap + 0.073, concurrency=3, client=client,
    )
    assert manifest["status"] == "complete"
    assert len(client.calls) == 3
    assert client.max_active == 1
    assert manifest["in_flight_reserved_usd"] == 0


@pytest.mark.parametrize("status_code", [429, 500])
def test_retry_records_all_attempts_without_logging_error_bodies(tmp_path, monkeypatch, status_code):
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    client = FakeClient([HTTPErrorForTest(status_code)])
    manifest = judge.run_evaluations([candidate()], tmp_path, budget_usd=1, concurrency=1, client=client)
    assert manifest["status"] == "complete"
    assert manifest["attempted_calls"] == 4
    assert manifest["known_cost_usd"] == pytest.approx(0.072)
    assert manifest["failed_calls"] == 1
    assert len(client.calls) == 4
    assert "SECRET-ERROR-BODY" not in (tmp_path / "events.jsonl").read_text()
    assert (manifest["estimated_liability_usd"] > 0) == (status_code == 500)


def test_retries_have_a_durable_per_repetition_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    client = FakeClient([HTTPErrorForTest(429) for _ in range(9)])
    manifest = judge.run_evaluations([candidate()], tmp_path, budget_usd=1, concurrency=1, client=client)
    assert manifest["status"] == "incomplete"
    assert len(client.calls) == 9
    assert manifest["valid_results"] == 0
    retry = FakeClient()
    again = judge.run_evaluations([candidate()], tmp_path, budget_usd=1, client=retry)
    assert again["status"] == "incomplete"
    assert retry.calls == []


@pytest.mark.parametrize("kind", ["refusal", "incomplete", "invalid_output"])
def test_non_scores_never_become_zero_grades(tmp_path, kind):
    if kind == "refusal":
        output = response(output_text="", output=[{"type": "message", "content": [{"type": "refusal", "refusal": "Refusal text"}]}])
    elif kind == "incomplete":
        output = response(status="incomplete", output_text="{")
    else:
        output = response(output_text='{"fidelidade": 0}')
    client = FakeClient([output, output, output])
    manifest = judge.run_evaluations([candidate()], tmp_path, budget_usd=1, client=client)
    assert manifest["status"] == "incomplete"
    assert manifest["valid_results"] == 0
    outcomes = [event for event in read_events(tmp_path) if event["status"] != "started"]
    assert len(outcomes) == 3
    assert all(event["status"] == kind and "result" not in event for event in outcomes)
    assert manifest["known_cost_usd"] == pytest.approx(0.072)


def test_crashed_attempt_keeps_unknown_cost_reserved_on_resume(tmp_path):
    judge.run_evaluations([candidate()], tmp_path, budget_usd=1, concurrency=1, client=FakeClient())
    events = read_events(tmp_path)
    lost = next(event for event in events if event["status"] == "completed")
    events.remove(lost)
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    client = FakeClient()
    result = judge.run_evaluations([candidate()], tmp_path, budget_usd=1, concurrency=1, client=client)
    assert result["status"] == "complete"
    assert len(client.calls) == 1
    assert result["unresolved_calls"] == 1
    assert result["estimated_liability_usd"] > 0
    assert result["known_cost_usd"] == pytest.approx(0.072)


def test_cost_counts_reasoning_once_and_handles_cache_accounting():
    usage = {"input_tokens": 4000, "output_tokens": 1600, "reasoning_tokens": 1000}
    assert judge.calculate_cost_usd(usage) == pytest.approx(0.024)
    assert judge.calculate_cost_usd({
        "input_tokens": 4000, "output_tokens": 1600, "reasoning_tokens": 1000,
        "cached_input_tokens": 1000, "cache_write_tokens": 1000, "cache_write_tokens_12h": 0,
    }) == pytest.approx(0.0226)


def test_audit_reconstructs_complete_run_without_mutating_artifacts(tmp_path):
    original = judge.run_evaluations([candidate()], tmp_path, budget_usd=1, client=FakeClient())
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    audit = judge.audit_run(tmp_path)
    after = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
    assert before == after
    assert audit["status"] == "complete"
    for field in ["known_cost_usd", "estimated_liability_usd", "cost_usd", "valid_results", "attempted_calls", "usage"]:
        assert audit[field] == original[field]


@pytest.mark.parametrize("corruption", [
    "manifest-cost", "event-cost", "manifest-usage", "event-usage", "manifest-count",
    "config", "missing-start", "duplicate-outcome", "orphan-reservation", "request-hash",
    "invalid-grade", "invalid-field-type",
])
def test_audit_rejects_stale_or_inconsistent_summaries(tmp_path, corruption):
    judge.run_evaluations([candidate()], tmp_path, budget_usd=1, concurrency=1, client=FakeClient())
    events = read_events(tmp_path)
    manifest_path = tmp_path / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if corruption == "manifest-cost":
        manifest["known_cost_usd"] = manifest["cost_usd"] = 0
    elif corruption == "manifest-usage":
        manifest["usage"]["output_tokens"] -= 1
    elif corruption == "manifest-count":
        manifest["attempted_calls"] += 1
    elif corruption == "config":
        path = tmp_path / "config.json"
        config = json.loads(path.read_text())
        config["candidates_hash"] = "changed"
        path.write_text(json.dumps(config))
    elif corruption == "event-cost":
        next(event for event in events if event["status"] == "completed")["cost_usd"] = 0
    elif corruption == "event-usage":
        next(event for event in events if event["status"] == "completed")["usage"]["reasoning_tokens"] = 1601
    elif corruption == "missing-start":
        events.pop(0)
    elif corruption == "duplicate-outcome":
        events.append(deepcopy(next(event for event in events if event["status"] == "completed")))
    elif corruption == "orphan-reservation":
        next(event for event in events if event["status"] == "started")["reserved_usd"] = -1
    elif corruption == "request-hash":
        next(event for event in events if event["status"] == "completed")["request_hash"] = "changed"
    elif corruption == "invalid-grade":
        next(event for event in events if event["status"] == "completed")["result"]["correcao"]["nota"] = 0
    else:
        events[0]["blind_id"] = []
    manifest_path.write_text(json.dumps(manifest))
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    with pytest.raises(ValueError):
        judge.audit_run(tmp_path)


def test_audit_reconciles_orphan_reservations_and_unknown_usage(tmp_path, monkeypatch):
    monkeypatch.setattr(judge.time, "sleep", lambda _: None)
    judge.run_evaluations([candidate()], tmp_path, budget_usd=2, concurrency=1, client=FakeClient([HTTPErrorForTest(500)]))
    events = read_events(tmp_path)
    lost = next(event for event in events if event["status"] == "completed")
    events.remove(lost)
    (tmp_path / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    manifest = judge.run_evaluations([candidate()], tmp_path, budget_usd=2, concurrency=1, client=FakeClient())
    audit = judge.audit_run(tmp_path)
    assert audit["status"] == "complete"
    assert audit["unresolved_calls"] == 1
    assert audit["estimated_liability_usd"] == manifest["estimated_liability_usd"]
    assert audit["estimated_liability_usd"] > judge._reservation(judge.build_request(candidate()))


def test_audit_accepts_a_budget_stop_before_any_api_call(tmp_path):
    manifest = judge.run_evaluations([candidate()], tmp_path, budget_usd=0.0001, client=FakeClient())
    audit = judge.audit_run(tmp_path)
    assert audit["status"] == "budget_exceeded"
    assert audit["attempted_calls"] == 0
    assert audit["cost_usd"] == manifest["cost_usd"] == 0
