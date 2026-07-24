from __future__ import annotations

import pytest

from sft_dataset_creator.config import EvaluationConfig, GenerationConfig
from sft_dataset_creator.evaluators import deterministic_evaluation, should_route_to_llm
from sft_dataset_creator.models import ChatMessage, Document, EvidenceSpan, SFTCandidate


def _candidate(**updates) -> SFTCandidate:
    values = {
        "id": "slot-1-a1",
        "slot_id": "slot-1",
        "attempt": 1,
        "source": "test",
        "document_id": "doc",
        "task": "closed_qa",
        "difficulty": "hard",
        "instruction": "Answer this grounded question.",
        "output": "A factual answer.",
        "messages": [ChatMessage(role="user", content="Question"), ChatMessage(role="assistant", content="Answer")],
        "evidence": [EvidenceSpan(document_id="doc", section_id="0", start=0, end=24)],
        "generator": "fake",
        "model": "fake",
    }
    values.update(updates)
    return SFTCandidate(**values)


def test_invalid_evidence_is_rejected() -> None:
    document = Document(id="doc", text="short", source="test")
    result = deterministic_evaluation(_candidate(), document, [], EvaluationConfig())
    assert result.verdict == "reject"
    assert "invalid_evidence_offsets" in result.issues


def test_llm_routing_is_disabled_even_when_legacy_llm_is_configured() -> None:
    document = Document(id="doc", text="A sufficiently long grounded document passage.", source="test")
    config = EvaluationConfig(llm=GenerationConfig(plugin="fake", model="judge"))
    candidate = _candidate()
    result = deterministic_evaluation(candidate, document, [], config)
    assert result.verdict == "accept"
    assert not should_route_to_llm(candidate, result, config, seed=42)


def test_source_dependent_instruction_is_rejected() -> None:
    document = Document(id="doc", text="A sufficiently long grounded document passage.", source="test")
    candidate = _candidate(instruction="De acordo com o texto, qual é a resposta factual?")

    result = deterministic_evaluation(candidate, document, [], EvaluationConfig())

    assert result.verdict == "reject"
    assert "source_reference_in_candidate" in result.issues


def test_source_reference_in_output_is_rejected() -> None:
    document = Document(id="doc", text="A sufficiently long grounded document passage.", source="test")
    candidate = _candidate(output="De acordo com o texto, a resposta factual é esta.")

    result = deterministic_evaluation(candidate, document, [], EvaluationConfig())

    assert result.verdict == "reject"
    assert "source_reference_in_candidate" in result.issues


def test_valid_reasoning_format_is_accepted() -> None:
    document = Document(id="doc", text="A sufficiently long grounded document passage.", source="test")
    candidate = _candidate(
        task="reasoning",
        output="<think>\nA evidência permite concluir X.\n</think>\n\nA resposta final é X.",
    )

    result = deterministic_evaluation(candidate, document, [], EvaluationConfig())

    assert result.verdict == "accept"


@pytest.mark.parametrize(
    ("output", "issue"),
    [
        ("A resposta sem bloco.", "invalid_reasoning_format"),
        ("<think></think>\n\nResposta final.", "empty_reasoning"),
        ("<think>Raciocínio válido.</think>", "missing_final_answer"),
        (
            "<think>Primeiro.</think>\n<think>Segundo.</think>\nResposta.",
            "invalid_reasoning_format",
        ),
        ("</think><think>Raciocínio.</think>\nResposta.", "invalid_reasoning_format"),
    ],
)
def test_invalid_reasoning_formats_are_rejected(output: str, issue: str) -> None:
    document = Document(id="doc", text="A sufficiently long grounded document passage.", source="test")
    result = deterministic_evaluation(
        _candidate(task="reasoning", output=output),
        document,
        [],
        EvaluationConfig(),
    )

    assert result.verdict == "reject"
    assert issue in result.issues


def test_reasoning_cannot_refer_to_hidden_source() -> None:
    document = Document(id="doc", text="A sufficiently long grounded document passage.", source="test")
    candidate = _candidate(
        task="reasoning",
        output=(
            "<think>De acordo com o contexto fornecido, X é verdadeiro.</think>\n\n"
            "A resposta é X."
        ),
    )

    result = deterministic_evaluation(candidate, document, [], EvaluationConfig())

    assert result.verdict == "reject"
    assert "source_reference_in_candidate" in result.issues


def test_non_reasoning_task_cannot_use_think_tags() -> None:
    document = Document(id="doc", text="A sufficiently long grounded document passage.", source="test")
    result = deterministic_evaluation(
        _candidate(output="<think>Raciocínio.</think>\n\nResposta."),
        document,
        [],
        EvaluationConfig(),
    )

    assert result.verdict == "reject"
    assert "unexpected_reasoning_tags" in result.issues


def test_reasoning_tags_cannot_appear_in_user_message() -> None:
    document = Document(id="doc", text="A sufficiently long grounded document passage.", source="test")
    candidate = _candidate(
        task="reasoning",
        instruction="<think>Não coloque raciocínio aqui.</think> Responda à questão.",
        output="<think>Raciocínio válido.</think>\n\nResposta final.",
    )

    result = deterministic_evaluation(candidate, document, [], EvaluationConfig())

    assert result.verdict == "reject"
    assert "misplaced_reasoning_tags" in result.issues


def test_subject_matter_use_of_context_is_not_rejected() -> None:
    document = Document(id="doc", text="A sufficiently long grounded document passage.", source="test")
    candidate = _candidate(instruction="Explique o papel jurídico do contexto metropolitano.")

    result = deterministic_evaluation(candidate, document, [], EvaluationConfig())

    assert result.verdict == "accept"
    assert "source_reference_in_candidate" not in result.issues


def test_short_instruction_is_rejected() -> None:
    document = Document(id="doc", text="A sufficiently long grounded document passage.", source="test")
    result = deterministic_evaluation(
        _candidate(instruction="Explain it."), document, [], EvaluationConfig()
    )
    assert result.verdict == "reject"
    assert "instruction_too_short" in result.issues


def test_exact_normalized_duplicate_is_rejected() -> None:
    document = Document(id="doc", text="A sufficiently long grounded document passage.", source="test")
    accepted = _candidate(id="accepted", instruction="Answer this grounded question.")
    duplicate = _candidate(id="duplicate", instruction="  ANSWER  this grounded question. ")
    result = deterministic_evaluation(duplicate, document, [accepted], EvaluationConfig())
    assert result.verdict == "reject"
    assert "duplicate_candidate" in result.issues
