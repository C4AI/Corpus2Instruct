from __future__ import annotations

import pytest

from sft_dataset_creator.config import EvaluationConfig, GenerationConfig
from sft_dataset_creator.evaluators import deterministic_evaluation, should_route_to_llm
from sft_dataset_creator.models import ChatMessage, Document, EvidenceSpan, SFTCandidate


_DOCUMENT_TEXT = "A sufficiently long grounded document passage."


def _candidate(**updates) -> SFTCandidate:
    values = {
        "id": "slot-1-a1",
        "slot_id": "slot-1",
        "attempt": 1,
        "source": "test",
        "document_id": "doc",
        "task": "closed_qa",
        "difficulty": "hard",
        "instruction": "Responda a esta pergunta factual de modo objetivo.",
        "output": "Uma resposta factual.",
        "evidence": [
            EvidenceSpan(
                document_id="doc",
                section_id="0",
                start=0,
                end=24,
                quote=_DOCUMENT_TEXT[:24],
            )
        ],
        "generator": "fake",
        "model": "fake",
    }
    values.update(updates)
    if "messages" not in updates:
        values["messages"] = [
            ChatMessage(
                role="system",
                content="Você é um assistente preciso e objetivo.",
            ),
            ChatMessage(role="user", content=values["instruction"]),
            ChatMessage(role="assistant", content=values["output"]),
        ]
    return SFTCandidate(**values)


def _document() -> Document:
    return Document(id="doc", text=_DOCUMENT_TEXT, source="test")


def test_candidate_without_evidence_passes_quality_checks() -> None:
    result = deterministic_evaluation(
        _candidate(evidence=[]),
        _document(),
        [],
        EvaluationConfig(),
    )
    assert result.verdict == "accept"
    assert result.overall_score == 5.0
    assert result.scores == {}
    assert result.issues == []


def test_invalid_evidence_quote_is_ignored_by_default() -> None:
    result = deterministic_evaluation(
        _candidate(),
        Document(id="doc", text="x" * len(_DOCUMENT_TEXT), source="test"),
        [],
        EvaluationConfig(),
    )
    assert result.verdict == "accept"
    assert result.issues == []
    assert result.scores == {}


def test_invalid_evidence_is_rejected_when_required() -> None:
    result = deterministic_evaluation(
        _candidate(),
        Document(id="doc", text="short", source="test"),
        [],
        EvaluationConfig(),
        require_evidence=True,
    )
    assert result.verdict == "reject"
    assert "invalid_evidence_offsets" in result.issues
    assert result.scores == {"grounding": 0.0}


def test_llm_routing_is_disabled_even_when_legacy_llm_is_configured() -> None:
    config = EvaluationConfig(llm=GenerationConfig(plugin="fake", model="judge"))
    candidate = _candidate()
    result = deterministic_evaluation(candidate, _document(), [], config)
    assert result.verdict == "accept"
    assert not should_route_to_llm(candidate, result, config, seed=42)


def test_source_dependent_instruction_is_rejected() -> None:
    candidate = _candidate(
        instruction="De acordo com o texto, qual é a resposta factual?"
    )
    result = deterministic_evaluation(candidate, _document(), [], EvaluationConfig())
    assert result.verdict == "reject"
    assert "source_reference_in_candidate" in result.issues


def test_source_reference_in_output_is_rejected() -> None:
    candidate = _candidate(
        output="De acordo com o texto, a resposta factual é esta."
    )
    result = deterministic_evaluation(candidate, _document(), [], EvaluationConfig())
    assert result.verdict == "reject"
    assert "source_reference_in_candidate" in result.issues


def test_valid_reasoning_format_is_accepted() -> None:
    candidate = _candidate(
        task="reasoning",
        output="<think>\nA evidência permite concluir X.\n</think>\n\nA resposta final é X.",
    )
    result = deterministic_evaluation(candidate, _document(), [], EvaluationConfig())
    assert result.verdict == "accept"


@pytest.mark.parametrize(
    ("output", "issue"),
    [
        ("A resposta sem bloco.", "invalid_reasoning_format"),
        ("<think></think>\n\nResposta final.", "invalid_reasoning_format"),
        ("<think>Raciocínio válido.</think>", "invalid_reasoning_format"),
        (
            "<think>Primeiro.</think>\n<think>Segundo.</think>\nResposta.",
            "invalid_reasoning_format",
        ),
        ("</think><think>Raciocínio.</think>\nResposta.", "invalid_reasoning_format"),
    ],
)
def test_invalid_reasoning_formats_are_rejected(output: str, issue: str) -> None:
    result = deterministic_evaluation(
        _candidate(task="reasoning", output=output),
        _document(),
        [],
        EvaluationConfig(),
    )
    assert result.verdict == "reject"
    assert issue in result.issues


def test_reasoning_cannot_refer_to_hidden_source() -> None:
    candidate = _candidate(
        task="reasoning",
        output=(
            "<think>\nDe acordo com o contexto fornecido, X é verdadeiro.\n</think>\n\n"
            "A resposta é X."
        ),
    )
    result = deterministic_evaluation(candidate, _document(), [], EvaluationConfig())
    assert result.verdict == "reject"
    assert "source_reference_in_candidate" in result.issues


def test_non_reasoning_task_cannot_use_think_tags() -> None:
    result = deterministic_evaluation(
        _candidate(output="<think>Raciocínio.</think>\n\nResposta."),
        _document(),
        [],
        EvaluationConfig(),
    )
    assert result.verdict == "reject"
    assert "unexpected_reasoning_tags" in result.issues


def test_reasoning_tags_cannot_appear_in_user_message() -> None:
    candidate = _candidate(
        task="reasoning",
        instruction="<think>Não coloque raciocínio aqui.</think> Responda à questão.",
        output="<think>\nRaciocínio válido.\n</think>\n\nResposta final.",
    )
    result = deterministic_evaluation(candidate, _document(), [], EvaluationConfig())
    assert result.verdict == "reject"
    assert "misplaced_reasoning_tags" in result.issues


def test_subject_matter_use_of_context_is_not_rejected() -> None:
    candidate = _candidate(
        instruction="Explique o papel jurídico do contexto metropolitano."
    )
    result = deterministic_evaluation(candidate, _document(), [], EvaluationConfig())
    assert result.verdict == "accept"
    assert "source_reference_in_candidate" not in result.issues


def test_short_instruction_is_rejected() -> None:
    result = deterministic_evaluation(
        _candidate(instruction="Explique.", evidence=[]),
        _document(),
        [],
        EvaluationConfig(),
    )
    assert result.verdict == "reject"
    assert "instruction_too_short" in result.issues


def test_exact_normalized_duplicate_is_rejected() -> None:
    accepted = _candidate(id="accepted", instruction="Responda a esta pergunta factual.")
    duplicate = _candidate(
        id="duplicate",
        instruction="  RESPONDA  a esta pergunta factual. ",
    )
    result = deterministic_evaluation(
        duplicate,
        _document(),
        [accepted],
        EvaluationConfig(),
    )
    assert result.verdict == "reject"
    assert "duplicate_candidate" in result.issues


def test_exact_three_role_sequence_is_required() -> None:
    candidate = _candidate(
        messages=[
            ChatMessage(role="user", content="Pergunta"),
            ChatMessage(role="assistant", content="Uma resposta factual."),
        ]
    )
    result = deterministic_evaluation(candidate, _document(), [], EvaluationConfig())
    assert result.verdict == "reject"
    assert "invalid_message_roles" in result.issues


def test_assistant_message_must_equal_output() -> None:
    candidate = _candidate(
        messages=[
            ChatMessage(role="system", content="Você responde com precisão."),
            ChatMessage(role="user", content="Pergunta factual."),
            ChatMessage(role="assistant", content="Outra resposta."),
        ]
    )
    result = deterministic_evaluation(candidate, _document(), [], EvaluationConfig())
    assert result.verdict == "reject"
    assert "assistant_output_mismatch" in result.issues


def test_evidence_quote_is_required_and_must_be_exact() -> None:
    missing = _candidate(
        evidence=[
            EvidenceSpan(
                document_id="doc",
                section_id="0",
                start=0,
                end=24,
            )
        ]
    )
    mismatch = _candidate(
        evidence=[
            EvidenceSpan(
                document_id="doc",
                section_id="0",
                start=0,
                end=24,
                quote="conteúdo divergente",
            )
        ]
    )
    missing_result = deterministic_evaluation(
        missing,
        _document(),
        [],
        EvaluationConfig(),
        require_evidence=True,
    )
    mismatch_result = deterministic_evaluation(
        mismatch,
        _document(),
        [],
        EvaluationConfig(),
        require_evidence=True,
    )
    assert "missing_evidence_quote" in missing_result.issues
    assert "evidence_quote_mismatch" in mismatch_result.issues
