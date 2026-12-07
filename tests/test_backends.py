from __future__ import annotations

import os
import pytest
from pydantic import ValidationError

from corpus2instruct.backends import FakeBackend, _parse_json
from corpus2instruct.config import GenerationConfig
from corpus2instruct.models import Document
from corpus2instruct.task_contracts import (
    CANONICAL_TASK_NAMES,
    InapplicableTaskResult,
    LEGACY_TASK_NAMES,
)
from corpus2instruct.tasks import GenericTaskRecipe


@pytest.fixture
def supported_document() -> Document:
    return Document(
        id="brasil",
        title="Brasil",
        source="test",
        text=(
            "Brasil é uma República Federativa localizada na América do Sul, com capital em Brasília. "
            "Em 1960, Brasília foi inaugurada como capital federal. "
            "A interiorização ocorreu porque a capital foi construída no Planalto Central. "
            "Em 1988, a Constituição Federal entrou em vigor. "
            "A cultura brasileira reúne samba, carnaval, literatura, culinária e tradições regionais. "
            "A geografia inclui Amazônia, Cerrado, Caatinga, Mata Atlântica, Pantanal e Pampa. "
            # Balanced sentiment slots may ask for either polarity.
            "Uma obra foi aclamada como excelente, enquanto outra recebeu avaliação terrível e negativa."
        ),
    )


def _request(
    task: str,
    document: Document,
    *,
    slot: str | None = None,
    require_evidence: bool = False,
):
    return GenericTaskRecipe(task, "pt-BR", require_evidence=require_evidence).build_request(
        document,
        slot_id=slot or f"slot-{task}",
        difficulty="medium",
        max_input_tokens=50_000,
        token_counter=lambda text: max(1, (len(text) + 3) // 4),
    )


def _parse(
    backend: FakeBackend,
    task: str,
    document: Document,
    *,
    slot: str | None = None,
    require_evidence: bool = False,
):
    recipe = GenericTaskRecipe(task, "pt-BR", require_evidence=require_evidence)
    response = backend.generate_json(
        _request(task, document, slot=slot, require_evidence=require_evidence)
    )
    return recipe.candidate_from_response(
        response,
        document=document,
        slot_id=slot or f"slot-{task}",
        attempt=1,
        generator="fake",
        model=backend.model,
    )


def _payload(
    backend: FakeBackend,
    task: str,
    document: Document,
    *,
    slot: str | None = None,
    require_evidence: bool = False,
) -> dict:
    return backend.generate_json(
        _request(task, document, slot=slot, require_evidence=require_evidence)
    ).payload


def _assert_literal_evidence(payload: dict, document: Document) -> None:
    evidence_items = list(payload.get("evidence", []))
    evidence_items.extend(payload.get("causal_evidence", []))
    evidence_items.extend(payload.get("brazilian_evidence", []))
    for choice in payload.get("choices", []):
        evidence_items.extend(choice["evidence"])
    for field in ("passage", "premise", "context"):
        if field in payload:
            evidence_items.append(payload[field])

    for evidence in evidence_items:
        assert document.text[evidence["start"] : evidence["end"]] == evidence["quote"]


@pytest.mark.parametrize("require_evidence", [False, True])
def test_fake_backend_produces_valid_results_for_all_25_tasks(
    supported_document: Document,
    require_evidence: bool,
) -> None:
    backend = FakeBackend(GenerationConfig(plugin="fake", model="fake"))
    for task in CANONICAL_TASK_NAMES:
        result = _parse(backend, task, supported_document, require_evidence=require_evidence)
        assert not isinstance(result, InapplicableTaskResult), task
        assert result.generator == "fake"
        assert bool(result.evidence) is require_evidence, task
        assert [message.role for message in result.messages] == [
            "system",
            "user",
            "assistant",
        ]


def test_json_parser_accepts_literal_newlines_for_reasoning_then_defers_to_contract() -> None:
    raw = (
        '{"applicable":true,"output":"<think>\n'
        'Raciocínio verificável.\n</think>\n\nResposta final."}'
    )

    assert _parse_json(raw)["output"] == (
        "<think>\nRaciocínio verificável.\n</think>\n\nResposta final."
    )


def test_fake_backend_legacy_tasks_are_specific_grounded_and_in_portuguese(
    supported_document: Document,
) -> None:
    backend = FakeBackend(GenerationConfig(plugin="fake", model="fake"))
    instructions: set[str] = set()

    for task in LEGACY_TASK_NAMES:
        payload = _payload(backend, task, supported_document, require_evidence=True)
        assert payload["applicable"] is True, task
        assert "Complete this" not in payload["instruction"]
        assert payload["system"].startswith("Você"), task
        assert payload["instruction"] not in instructions, task
        instructions.add(payload["instruction"])
        _assert_literal_evidence(payload, supported_document)

        candidate = _parse(
            backend, task, supported_document, slot=f"parse-{task}", require_evidence=True
        )
        assert not isinstance(candidate, InapplicableTaskResult), task
        if task == "reasoning":
            assert candidate.output.startswith("<think>\n")
            assert "\n</think>\n\n" in candidate.output
        else:
            assert "<think>" not in candidate.output
            assert "</think>" not in candidate.output


def test_fake_backend_timeline_is_chronological(
    supported_document: Document,
) -> None:
    backend = FakeBackend(GenerationConfig(plugin="fake", model="fake"))
    payload = _payload(backend, "timeline", supported_document)
    assert payload["output"].splitlines()[0].startswith("1960 —")
    assert payload["output"].splitlines()[1].startswith("1988 —")


@pytest.mark.parametrize(
    ("task", "expected_question_fragment", "expected_correct"),
    [
        (
            "multiple_choice_exact",
            "Qual entidade é uma República Federativa",
            "Brasil",
        ),
        (
            "causal_multiple_choice",
            "Qual alternativa apresenta a causa",
            "a capital foi construída no Planalto Central",
        ),
        (
            "brazilian_cultural_choice",
            "Qual entidade brasileira é uma República Federativa",
            "Brasil",
        ),
    ],
)
def test_fake_choice_tasks_are_semantically_coherent_and_grounded(
    supported_document: Document,
    task: str,
    expected_question_fragment: str,
    expected_correct: str,
) -> None:
    backend = FakeBackend(GenerationConfig(plugin="fake", model="fake"))
    payload = _payload(backend, task, supported_document, require_evidence=True)

    assert payload["applicable"] is True
    assert expected_question_fragment in payload["question"]
    assert "alternativa selecionada" not in payload["question"].casefold()
    assert "foi selecionada" not in payload["question"].casefold()
    assert [choice["label"] for choice in payload["choices"]] == list(
        "ABCDE"[: len(payload["choices"])]
    )
    correct_choices = [
        choice for choice in payload["choices"] if choice["is_correct"]
    ]
    assert len(correct_choices) == 1
    assert correct_choices[0]["label"] == payload["answer"] == "A"
    assert correct_choices[0]["text"] == expected_correct
    assert len({choice["text"].casefold() for choice in payload["choices"]}) == len(
        payload["choices"]
    )
    for choice in payload["choices"]:
        assert any(
            choice["text"].casefold() in evidence["quote"].casefold()
            for evidence in choice["evidence"]
        )
    _assert_literal_evidence(payload, supported_document)

    if task == "causal_multiple_choice":
        assert "porque" in payload["causal_evidence"][0]["quote"].casefold()
        assert expected_correct in payload["causal_evidence"][0]["quote"]
    if task == "brazilian_cultural_choice":
        assert "brasil" in payload["brazilian_evidence"][0]["quote"].casefold()


@pytest.mark.parametrize(
    ("task", "text"),
    [
        (
            "multiple_choice_exact",
            "O território contém rios, planaltos e extensas áreas naturais.",
        ),
        (
            "causal_multiple_choice",
            "Em 1960, Brasília foi inaugurada como capital federal.",
        ),
        (
            "brazilian_cultural_choice",
            "Portugal é um país europeu com longa costa atlântica.",
        ),
    ],
)
def test_fake_choice_tasks_skip_when_source_cannot_support_the_relation(
    task: str,
    text: str,
) -> None:
    document = Document(id=f"sem-suporte-{task}", source="test", text=text)
    backend = FakeBackend(GenerationConfig(plugin="fake", model="fake"))

    assert _payload(backend, task, document) == {
        "applicable": False,
        "reason": "insufficient_source_support",
    }


def test_fake_backend_extractive_answer_is_literal(
    supported_document: Document,
) -> None:
    backend = FakeBackend(GenerationConfig(plugin="fake", model="fake"))
    payload = _payload(backend, "extractive_qa", supported_document)
    passage = payload["passage"]
    assert isinstance(passage, str)
    assert passage in supported_document.text
    candidate = _parse(backend, "extractive_qa", supported_document)
    assert not isinstance(candidate, InapplicableTaskResult)
    assert candidate.output in passage
    assert passage in candidate.input


def test_fake_backend_retains_old_payload_when_request_has_no_evidence_flag(
    supported_document: Document,
) -> None:
    backend = FakeBackend(GenerationConfig(plugin="fake", model="fake"))
    request = _request("binary_qa_exact", supported_document, require_evidence=True)
    legacy_request = request.model_copy(update={"metadata": {}})

    payload = backend.generate_json(legacy_request).payload

    assert isinstance(payload["passage"], dict)
    _assert_literal_evidence(payload, supported_document)


def test_fake_backend_can_force_inapplicable_by_task(
    supported_document: Document,
) -> None:
    backend = FakeBackend(
        GenerationConfig(
            plugin="fake",
            model="fake",
            params={"inapplicable_tasks": ["timeline"]},
        )
    )
    result = _parse(backend, "timeline", supported_document)
    assert result == InapplicableTaskResult(
        reason="insufficient_source_support"
    )


def test_fake_backend_can_force_errors_before_success(
    supported_document: Document,
) -> None:
    backend = FakeBackend(
        GenerationConfig(
            plugin="fake",
            model="fake",
            params={"error_attempts_by_task": {"closed_qa": 1}},
        )
    )
    request = _request("closed_qa", supported_document)
    with pytest.raises(RuntimeError, match="forced fake backend error"):
        backend.generate_json(request)

    candidate = _parse(backend, "closed_qa", supported_document)
    assert not isinstance(candidate, InapplicableTaskResult)


def test_fake_backend_can_force_invalid_contract_before_success(
    supported_document: Document,
) -> None:
    backend = FakeBackend(
        GenerationConfig(
            plugin="fake",
            model="fake",
            params={"invalid_attempts_by_task": {"binary_qa_exact": 1}},
        )
    )
    recipe = GenericTaskRecipe("binary_qa_exact", "pt-BR")
    first = backend.generate_json(_request("binary_qa_exact", supported_document))
    with pytest.raises(ValidationError):
        recipe.candidate_from_response(
            first,
            document=supported_document,
            slot_id="slot-binary_qa_exact",
            attempt=1,
            generator="fake",
            model="fake",
        )

    candidate = _parse(backend, "binary_qa_exact", supported_document)
    assert not isinstance(candidate, InapplicableTaskResult)
    assert candidate.output in {"Sim", "Não"}


def test_fake_failure_counters_are_scoped_to_document_task_pair(
    supported_document: Document,
) -> None:
    backend = FakeBackend(
        GenerationConfig(
            plugin="fake",
            model="fake",
            params={"error_attempts_by_task": {"closed_qa": 1}},
        )
    )
    other = supported_document.model_copy(update={"id": "outro"})
    with pytest.raises(RuntimeError):
        backend.generate_json(_request("closed_qa", supported_document, slot="slot-a"))
    with pytest.raises(RuntimeError):
        backend.generate_json(_request("closed_qa", other, slot="slot-b"))

    assert not isinstance(
        _parse(backend, "closed_qa", supported_document, slot="slot-a"),
        InapplicableTaskResult,
    )


def test_data_parallel_routing_keeps_the_tasks_of_a_document_on_one_rank() -> None:
    """Each data parallel rank has its own prefix cache: the 20-odd tasks of a
    document must share one, and new documents go to the least loaded rank."""
    from collections import OrderedDict

    from corpus2instruct.backends import VLLMLocalBackend

    backend = object.__new__(VLLMLocalBackend)
    backend._dp_size = 2
    backend._dp_inflight = [0, 0]
    backend._dp_document_rank = OrderedDict()

    first = backend._data_parallel_rank("doc-a")
    backend._dp_inflight[first] += 5
    second = backend._data_parallel_rank("doc-b")

    assert second != first
    assert backend._data_parallel_rank("doc-a") == first
    assert backend._data_parallel_rank("doc-b") == second



def test_an_expert_parallel_engine_gets_its_own_flashinfer_autotune_cache(monkeypatch) -> None:
    """A cache saved by rank 0 on the previous start deadlocked DP8 + EP (job 14282)."""
    from corpus2instruct.backends import _isolate_flashinfer_autotune_cache

    # Empty counts as unset; monkeypatch restores the variable afterwards.
    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "")
    _isolate_flashinfer_autotune_cache({"tensor_parallel_size": 1, "data_parallel_size": 8, "enable_expert_parallel": True})
    first = os.environ["VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"]
    assert first and os.path.isdir(first)
    os.rmdir(first)

    # A directory chosen by the operator is kept.
    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "/cache/flashinfer")
    _isolate_flashinfer_autotune_cache({"tensor_parallel_size": 1, "data_parallel_size": 8, "enable_expert_parallel": True})
    assert os.environ["VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"] == "/cache/flashinfer"


def test_engines_without_expert_parallel_keep_the_shared_autotune_cache(monkeypatch) -> None:
    from corpus2instruct.backends import _isolate_flashinfer_autotune_cache

    monkeypatch.setenv("VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR", "")
    _isolate_flashinfer_autotune_cache({"tensor_parallel_size": 4})
    _isolate_flashinfer_autotune_cache({"tensor_parallel_size": 1, "enable_expert_parallel": True})
    assert os.environ["VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"] == ""


def test_older_documents_get_the_higher_priority() -> None:
    """vLLM serves lower priority values first: a document's siblings keep the
    order of its first task, ahead of documents that arrived later (job 14284)."""
    from collections import OrderedDict

    from corpus2instruct.backends import VLLMLocalBackend

    backend = object.__new__(VLLMLocalBackend)
    backend._document_order = OrderedDict()
    backend._next_document_order = 0

    a = backend._document_priority("doc-a")
    b = backend._document_priority("doc-b")
    assert a < b
    assert backend._document_priority("doc-a") == a
    assert backend._document_priority("doc-c") > b
