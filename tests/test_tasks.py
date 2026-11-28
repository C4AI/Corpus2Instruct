from __future__ import annotations

import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from sft_dataset_creator.backends import FakeBackend
from sft_dataset_creator.config import GenerationConfig
from sft_dataset_creator.models import BackendResponse, Document, Section
from sft_dataset_creator.prompts import (
    TASK_INSTRUCTIONS,
    _DEMO_SECTION_ID,
    _LEGACY_TASK_INSTRUCTION_SPECS,
    _TASK_INSTRUCTION_SPECS,
)
from sft_dataset_creator.registry import available_plugins
from sft_dataset_creator.task_contracts import (
    CANONICAL_TASK_NAMES,
    EXACT_TASK_NAMES,
    INTENT_LABELS,
    InapplicableTaskResult,
    response_schema_for_task,
    validate_task_response,
)
from sft_dataset_creator.tasks import CHAT_TEMPLATE_TOKEN_MARGIN, GenericTaskRecipe


@pytest.fixture
def brazil_document() -> Document:
    text = (
        "Brasil é uma República Federativa localizada na América do Sul, com capital em Brasília. "
        "A interiorização administrativa ocorreu porque a nova capital foi construída no Planalto Central. "
        "Brasília foi inaugurada em 1960. A atual Constituição foi promulgada em 1988. "
        "A cultura brasileira reúne samba, carnaval, literatura, culinária e muitas tradições regionais. "
        "O país possui Amazônia, Cerrado, Caatinga, Mata Atlântica, Pantanal e Pampa. "
        "Uma obra foi aclamada como excelente, enquanto outra recebeu avaliação terrível e negativa."
    )
    return Document(
        id="0",
        title="Brasil",
        text=text,
        sections=[Section(id="intro", title="Brasil", text=text)],
        source="test",
    )


def _request(task: str, document: Document, *, require_evidence: bool = True):
    return GenericTaskRecipe(task, language="pt-BR", require_evidence=require_evidence).build_request(
        document,
        slot_id=f"slot-{task}",
        difficulty="medium",
        max_input_tokens=50_000,
        token_counter=lambda value: max(1, (len(value) + 3) // 4),
    )


def _valid_payload(task: str, document: Document, *, require_evidence: bool = True) -> dict:
    backend = FakeBackend(GenerationConfig(plugin="fake", model="fake"))
    return backend.generate_json(_request(task, document, require_evidence=require_evidence)).payload


def _candidate(task: str, document: Document, *, require_evidence: bool = True):
    recipe = GenericTaskRecipe(task, language="pt-BR", require_evidence=require_evidence)
    response = BackendResponse(
        payload=_valid_payload(task, document, require_evidence=require_evidence),
        backend="fake",
        model="fake",
    )
    return recipe.candidate_from_response(
        response,
        document=document,
        slot_id=f"slot-{task}",
        attempt=1,
        generator="fake",
        model="fake",
    )


def _validate_legacy_response(task: str, payload: dict, document: Document):
    return validate_task_response(task, payload, document, require_evidence=True)


def test_registry_contains_exactly_the_25_canonical_tasks() -> None:
    expected = (
        "definition",
        "closed_qa",
        "summarization",
        "information_extraction",
        "comparison",
        "classification",
        "timeline",
        "rewrite",
        "concept_explanation",
        "structured_extraction",
        "fact_checking",
        "taxonomy",
        "short_answer",
        "didactic_explanation",
        "reasoning",
        "multiple_choice_exact",
        "binary_qa_exact",
        "textual_entailment",
        "semantic_similarity",
        "extractive_qa",
        "causal_multiple_choice",
        "brazilian_cultural_choice",
        "fact_verification_exact",
        "sentiment_exact",
        "intent_classification",
    )
    assert CANONICAL_TASK_NAMES == expected
    # The legacy baseline keeps its 25 tasks; the registry also hosts the two
    # tasks that only exist in the assigned-v1 catalog.
    new_tasks = {"numerical_reasoning", "procedural_qa"}
    assert set(available_plugins()["tasks"]) == set(expected) | new_tasks
    assert len(available_plugins()["tasks"]) == 27


def test_all_task_instructions_have_procedure_checks_and_complete_example() -> None:
    assert tuple(TASK_INSTRUCTIONS) == CANONICAL_TASK_NAMES
    assert tuple(_TASK_INSTRUCTION_SPECS) == CANONICAL_TASK_NAMES

    required_headings = (
        "Objetivo\n",
        "Procedimento interno — não serialize estas etapas\n",
        "Autoverificação antes de responder\n",
        "Exemplo demonstrativo — não copie conteúdo ou respostas\n",
        "Resposta JSON completa do exemplo:\n",
    )
    for task, guidance in TASK_INSTRUCTIONS.items():
        assert all(heading in guidance for heading in required_headings), task
        assert '"applicable": true' in guidance, task
        assert f"[section_id={_DEMO_SECTION_ID}]" in guidance, task


@pytest.mark.parametrize("require_evidence", (False, True))
def test_all_25_demonstration_payloads_pass_the_real_contract(require_evidence: bool) -> None:
    specs = _LEGACY_TASK_INSTRUCTION_SPECS if require_evidence else _TASK_INSTRUCTION_SPECS
    for task, spec in specs.items():
        document = Document(
            id=f"demo-{task}",
            title=f"Demonstração de {task}",
            text=spec.demonstration_source,
            sections=[
                Section(
                    id=_DEMO_SECTION_ID,
                    title="Demonstração",
                    text=spec.demonstration_source,
                )
            ],
            source="demonstration",
        )
        payload = json.loads(spec.demonstration_payload_json)
        parsed = validate_task_response(task, payload, document, require_evidence=require_evidence)
        assert not isinstance(parsed, InapplicableTaskResult), task
        assert bool(parsed.evidence) == require_evidence, task
        schema = response_schema_for_task(task, require_evidence=require_evidence)
        assert ("evidence" in json.dumps(schema).casefold()) == require_evidence, task


def test_information_extraction_rejects_unstructured_topics(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("information_extraction", brazil_document)
    payload["instruction"] = "Extraia capital e biomas, organizando as informações em tópicos."
    payload["output"] = "Capital: Brasília e biomas: Amazônia e Cerrado"

    with pytest.raises(ValueError, match="invalid_extraction_field_lines"):
        _validate_legacy_response("information_extraction", payload, brazil_document)


def test_structured_extraction_rejects_multiple_fields_on_one_line(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("structured_extraction", brazil_document)
    payload["instruction"] = "Extraia capital e biomas no formato Campo: valor."
    payload["output"] = "Capital: Brasília e biomas: Amazônia e Cerrado"

    with pytest.raises(ValueError, match="invalid_extraction_field_lines"):
        _validate_legacy_response("structured_extraction", payload, brazil_document)


def test_information_extraction_requires_semicolon_between_field_pairs(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("information_extraction", brazil_document)
    payload["instruction"] = "Extraia capital e biomas no formato Campo = valor."
    payload["output"] = "Capital = Brasília Biomas = Amazônia e Cerrado"

    with pytest.raises(ValueError, match="invalid_extraction_field_pairs"):
        _validate_legacy_response("information_extraction", payload, brazil_document)


def test_structured_extraction_rejects_malformed_json_when_requested(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("structured_extraction", brazil_document)
    payload["instruction"] = "Extraia a capital no formato JSON."
    payload["output"] = "// { capital: Brasília }"

    with pytest.raises(ValueError, match="invalid_structured_extraction_json"):
        _validate_legacy_response("structured_extraction", payload, brazil_document)


def test_only_reasoning_demonstration_contains_think_tags() -> None:
    for task, spec in _TASK_INSTRUCTION_SPECS.items():
        payload = json.loads(spec.demonstration_payload_json)
        serialized = spec.demonstration_payload_json
        if task == "reasoning":
            assert payload["output"].startswith("<think>\n")
            assert "\n</think>\n\n" in payload["output"]
            assert serialized.count("<think>") == 1
            assert serialized.count("</think>") == 1
        else:
            assert "<think>" not in serialized, task
            assert "</think>" not in serialized, task


def test_request_contains_only_the_selected_task_demonstration(
    brazil_document: Document,
) -> None:
    selected = "extractive_qa"
    request = _request(selected, brazil_document, require_evidence=False)
    user_payload = json.loads(request.messages[1].content)

    assert user_payload["task_guidance"] == TASK_INSTRUCTIONS[selected]
    assert (
        _TASK_INSTRUCTION_SPECS[selected].demonstration_payload_json
        in user_payload["task_guidance"]
    )
    for task, spec in _TASK_INSTRUCTION_SPECS.items():
        if task != selected:
            assert spec.demonstration_payload_json not in user_payload["task_guidance"]


def test_response_schema_is_discriminated_by_applicable(brazil_document: Document) -> None:
    request = _request("binary_qa_exact", brazil_document)
    assert "oneOf" in request.response_schema
    rendered = repr(request.response_schema)
    assert "applicable" in rendered
    assert "insufficient_source_support" in rendered


def test_applicable_false_returns_terminal_typed_result(brazil_document: Document) -> None:
    result = validate_task_response(
        "timeline",
        {"applicable": False, "reason": "insufficient_source_support"},
        brazil_document,
    )
    assert result == InapplicableTaskResult(reason="insufficient_source_support")


@pytest.mark.parametrize(
    "payload",
    [
        {"applicable": False},
        {"applicable": False, "reason": "outro"},
        {
            "applicable": False,
            "reason": "insufficient_source_support",
            "output": "não permitido",
        },
    ],
)
def test_inapplicable_payload_rejects_missing_wrong_or_extra_fields(
    payload: dict,
    brazil_document: Document,
) -> None:
    with pytest.raises(ValidationError):
        validate_task_response("timeline", payload, brazil_document)


@pytest.mark.parametrize("require_evidence", (False, True))
def test_all_25_fake_payloads_pass_strict_post_response_validation(
    brazil_document: Document,
    require_evidence: bool,
) -> None:
    for task in CANONICAL_TASK_NAMES:
        candidate = _candidate(task, brazil_document, require_evidence=require_evidence)
        assert not isinstance(candidate, InapplicableTaskResult), task
        assert [message.role for message in candidate.messages] == [
            "system",
            "user",
            "assistant",
        ]
        assert candidate.messages[2].content == candidate.output
        assert bool(candidate.evidence) == require_evidence, task
        for evidence in candidate.evidence:
            section = {item.id: item.text for item in brazil_document.evidence_sections()}[
                evidence.section_id
            ]
            assert evidence.quote == section[evidence.start : evidence.end]


@pytest.mark.parametrize("require_evidence", (False, True))
@pytest.mark.parametrize(
    ("task", "invalid_answer"),
    [
        ("multiple_choice_exact", "A."),
        ("binary_qa_exact", "sim"),
        ("textual_entailment", "Implicação."),
        ("semantic_similarity", 5),
        ("extractive_qa", "Brasil porque"),
        ("causal_multiple_choice", "Resposta: A"),
        ("brazilian_cultural_choice", " A"),
        ("fact_verification_exact", "verdadeiro"),
        ("sentiment_exact", "Neutra"),
        ("intent_classification", "notícia"),
    ],
)
def test_exact_contracts_reject_non_exact_answers(
    task: str,
    invalid_answer: object,
    brazil_document: Document,
    require_evidence: bool,
) -> None:
    payload = deepcopy(_valid_payload(task, brazil_document, require_evidence=require_evidence))
    payload["answer"] = invalid_answer
    with pytest.raises((ValidationError, ValueError)):
        validate_task_response(task, payload, brazil_document, require_evidence=require_evidence)


def test_extractive_contract_renders_the_visible_passage(brazil_document: Document) -> None:
    task = "extractive_qa"
    payload = _valid_payload(task, brazil_document, require_evidence=False)
    parsed = validate_task_response(task, payload, brazil_document)

    assert not isinstance(parsed, InapplicableTaskResult)
    assert parsed.input == f"Passagem:\n{payload['passage']}\n\nPergunta:\n{payload['question']}"
    assert parsed.output in payload["passage"]
    assert parsed.evidence == []

    with pytest.raises(ValidationError, match="extractive_answer_not_in_passage"):
        validate_task_response(task, {**payload, "answer": "Um trecho inventado"}, brazil_document)


def test_current_contract_uses_only_the_example_fields(brazil_document: Document) -> None:
    task = "closed_qa"
    payload = _valid_payload(task, brazil_document, require_evidence=False)
    payload["output"] = "1960."
    parsed = validate_task_response(task, payload, brazil_document)

    assert not isinstance(parsed, InapplicableTaskResult)
    assert parsed.output == "1960."
    assert parsed.evidence == []

    with pytest.raises(ValidationError, match="evidence"):
        validate_task_response(task, {**payload, "evidence": []}, brazil_document)


def _literal_evidence(document: Document, quote: str) -> dict:
    start = document.sections[0].text.index(quote)
    return {
        "section_id": "intro",
        "start": start,
        "end": start + len(quote),
        "quote": quote,
    }


@pytest.mark.parametrize(
    ("answer", "hypothesis"),
    [
        (
            "Implicação",
            "Brasil é uma República Federativa localizada na América do Sul, com capital em Brasília.",
        ),
        ("Contradição", "A capital do Brasil não é Brasília."),
        ("Nenhuma", "A população brasileira chegou a 300 milhões em 2030."),
    ],
)
def test_textual_entailment_accepts_semantically_compatible_labels(
    brazil_document: Document,
    answer: str,
    hypothesis: str,
) -> None:
    payload = _valid_payload("textual_entailment", brazil_document)
    payload["hypothesis"] = hypothesis
    payload["answer"] = answer
    parsed = _validate_legacy_response("textual_entailment", payload, brazil_document)
    assert not isinstance(parsed, InapplicableTaskResult)
    assert parsed.output == answer


@pytest.mark.parametrize(
    ("answer", "claim"),
    [
        (
            "Verdadeiro",
            "Brasil é uma República Federativa localizada na América do Sul, com capital em Brasília.",
        ),
        ("Falso", "A capital do Brasil é Buenos Aires."),
        ("Nenhum", "A população brasileira chegou a 300 milhões em 2030."),
    ],
)
def test_fact_verification_accepts_semantically_compatible_labels(
    brazil_document: Document,
    answer: str,
    claim: str,
) -> None:
    payload = _valid_payload("fact_verification_exact", brazil_document)
    payload["claim"] = claim
    payload["answer"] = answer
    parsed = _validate_legacy_response("fact_verification_exact", payload, brazil_document)
    assert not isinstance(parsed, InapplicableTaskResult)
    assert parsed.output == answer


@pytest.mark.parametrize(
    ("answer", "text"),
    [
        (
            "neutra",
            "Brasil é uma República Federativa localizada na América do Sul, com capital em Brasília.",
        ),
        ("positiva", "Uma obra foi aclamada como excelente"),
        ("negativa", "outra recebeu avaliação terrível e negativa"),
    ],
)
def test_sentiment_accepts_only_explicitly_compatible_polarity(
    brazil_document: Document,
    answer: str,
    text: str,
) -> None:
    payload = _valid_payload("sentiment_exact", brazil_document)
    payload["text"] = text
    payload["evidence"] = [_literal_evidence(brazil_document, text)]
    payload["answer"] = answer
    parsed = _validate_legacy_response("sentiment_exact", payload, brazil_document)
    assert not isinstance(parsed, InapplicableTaskResult)
    assert parsed.output == answer


@pytest.mark.parametrize(
    ("answer", "utterance"),
    [
        ("geral", "Ajude-me com uma tarefa."),
        ("data/hora", "Que horas são?"),
        ("recomendação", "Recomende um passeio."),
        ("entrega", "Onde está minha entrega?"),
        ("áudio", "Aumente o volume do áudio."),
        ("calendário", "Inclua uma reunião na agenda."),
        ("transporte", "Qual é a rota do ônibus?"),
        ("listas", "Adicione arroz à lista."),
        ("clima", "Qual é a previsão do clima?"),
        ("IoT", "Apague a luz do dispositivo IoT."),
        ("tocar/jogar", "Quero jogar uma partida."),
        ("culinária", "Mostre uma receita de bolo."),
        ("social", "Envie uma mensagem ao meu contato."),
        ("email", "Envie um email para a equipe."),
        ("perguntas e respostas", "Quero saber qual é a capital."),
        ("alarme", "Defina um alarme para amanhã."),
        ("notícias", "Leia as principais notícias."),
        ("música", "Toque uma música brasileira."),
    ],
)
def test_intent_accepts_each_label_with_matching_utterance(
    brazil_document: Document,
    answer: str,
    utterance: str,
) -> None:
    payload = _valid_payload("intent_classification", brazil_document)
    payload["utterance"] = utterance
    payload["answer"] = answer
    parsed = _validate_legacy_response("intent_classification", payload, brazil_document)
    assert not isinstance(parsed, InapplicableTaskResult)
    assert parsed.output == answer


@pytest.mark.parametrize(
    ("task", "labels"),
    [
        ("multiple_choice_exact", ("A", "B", "C", "D")),
        ("causal_multiple_choice", ("A", "B", "C", "D")),
        ("brazilian_cultural_choice", ("A", "B", "C", "D", "E")),
    ],
)
def test_multiple_choice_schemas_expose_all_exact_labels_and_fake_is_coherent(
    task: str,
    labels: tuple[str, ...],
    brazil_document: Document,
) -> None:
    request = _request(task, brazil_document)
    for label in labels:
        assert label in repr(request.response_schema)
    payload = _valid_payload(task, brazil_document)
    parsed = _validate_legacy_response(task, payload, brazil_document)
    assert not isinstance(parsed, InapplicableTaskResult)
    assert parsed.output == next(
        choice["label"] for choice in payload["choices"] if choice["is_correct"]
    )


@pytest.mark.parametrize("score", ("1", "2", "3", "4", "5"))
def test_every_semantic_similarity_score_is_accepted(
    score: str,
    brazil_document: Document,
) -> None:
    payload = deepcopy(_valid_payload("semantic_similarity", brazil_document))
    if score != "5":
        sentence = (
            "A cultura brasileira reúne samba, carnaval, literatura, culinária "
            "e muitas tradições regionais."
        )
        start = brazil_document.sections[0].text.index(sentence)
        payload["sentence_2"] = sentence
        payload["sentence_2_evidence"] = [
            {
                "section_id": "intro",
                "start": start,
                "end": start + len(sentence),
                "quote": sentence,
            }
        ]
    payload["answer"] = score
    parsed = _validate_legacy_response(
        "semantic_similarity",
        payload,
        brazil_document,
    )
    assert not isinstance(parsed, InapplicableTaskResult)
    assert parsed.output == score


@pytest.mark.parametrize("task", EXACT_TASK_NAMES)
def test_exact_tasks_reject_think_tags(
    task: str,
    brazil_document: Document,
) -> None:
    payload = deepcopy(_valid_payload(task, brazil_document))
    payload["system"] = "Você responde com precisão. <think>"
    with pytest.raises(ValueError, match="unexpected_reasoning_tags"):
        _validate_legacy_response(task, payload, brazil_document)


def test_multiple_choice_requires_four_unique_labels_and_one_correct_answer(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("multiple_choice_exact", brazil_document)

    too_few = deepcopy(payload)
    too_few["choices"].pop()
    with pytest.raises(ValidationError):
        _validate_legacy_response("multiple_choice_exact", too_few, brazil_document)

    duplicate = deepcopy(payload)
    duplicate["choices"][1]["text"] = duplicate["choices"][0]["text"]
    with pytest.raises(ValidationError, match="duplicate_choices"):
        _validate_legacy_response("multiple_choice_exact", duplicate, brazil_document)

    two_correct = deepcopy(payload)
    two_correct["choices"][1]["is_correct"] = True
    with pytest.raises(ValidationError, match="answer_does_not_match_unique_correct_choice"):
        _validate_legacy_response("multiple_choice_exact", two_correct, brazil_document)


def test_choice_evidence_must_correspond_to_each_option(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("multiple_choice_exact", brazil_document)
    target = payload["choices"][1]
    unrelated = (
        "A interiorização administrativa ocorreu porque a nova capital foi construída "
        "no Planalto Central."
    )
    target["evidence"] = [_literal_evidence(brazil_document, unrelated)]
    with pytest.raises(ValueError, match="choice_evidence_mismatch:B"):
        _validate_legacy_response("multiple_choice_exact", payload, brazil_document)


def test_literal_quote_repairs_unambiguous_model_offsets(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("closed_qa", brazil_document)
    expected_quote = payload["evidence"][0]["quote"]
    expected_start = brazil_document.sections[0].text.index(expected_quote)
    payload["evidence"][0]["start"] = 3
    payload["evidence"][0]["end"] = 8

    parsed = _validate_legacy_response("closed_qa", payload, brazil_document)

    assert not isinstance(parsed, InapplicableTaskResult)
    assert parsed.evidence[0].start == expected_start
    assert parsed.evidence[0].end == expected_start + len(expected_quote)


def test_literal_quote_repairs_unambiguous_section_id() -> None:
    quote = "Brasília é a capital federal do Brasil."
    document = Document(
        id="d",
        text=quote,
        sections=[
            Section(id="0", text="Outra seção sem a evidência procurada."),
            Section(id="7", text=f"Introdução. {quote} Encerramento."),
        ],
        source="test",
    )
    payload = {
        "applicable": True,
        "system": "Você responde com precisão.",
        "instruction": "Informe qual cidade é a capital federal do Brasil.",
        "input": "",
        "output": "Brasília.",
        "risk": "low",
        "evidence": [
            {"section_id": "0", "start": 0, "end": 1, "quote": quote}
        ],
    }

    parsed = _validate_legacy_response("closed_qa", payload, document)

    assert not isinstance(parsed, InapplicableTaskResult)
    assert parsed.evidence[0].section_id == "7"
    assert parsed.evidence[0].start == len("Introdução. ")
    assert parsed.evidence[0].end == len("Introdução. ") + len(quote)


def test_literal_quote_repairs_unique_case_only_difference() -> None:
    quote = "O vínculo colonial foi rompido em 1808."
    document = Document(id="d", text=quote, source="test")
    payload = {
        "applicable": True,
        "system": "Você responde com precisão.",
        "instruction": "Informe quando o vínculo colonial foi rompido.",
        "input": "",
        "output": "O vínculo colonial foi rompido em 1808.",
        "risk": "low",
        "evidence": [
            {
                "section_id": "0",
                "start": 0,
                "end": len(quote),
                "quote": "o vínculo colonial foi rompido em 1808.",
            }
        ],
    }

    parsed = _validate_legacy_response("closed_qa", payload, document)

    assert not isinstance(parsed, InapplicableTaskResult)
    assert parsed.evidence[0].quote == quote


def test_multiple_choice_rejects_generic_correct_option_question(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("brazilian_cultural_choice", brazil_document)
    payload["question"] = "Qual das seguintes afirmações está correta?"
    with pytest.raises(ValueError, match="multiple_choice_requires_specific_relation"):
        _validate_legacy_response("brazilian_cultural_choice", payload, brazil_document)


def test_ambiguous_quote_with_wrong_offsets_is_rejected() -> None:
    document = Document(id="d", text="Brasil e Brasil.", source="test")
    payload = {
        "applicable": True,
        "system": "Você responde com precisão.",
        "instruction": "Informe o nome solicitado de forma objetiva.",
        "input": "",
        "output": "Brasil",
        "risk": "low",
        "evidence": [
            {"section_id": "0", "start": 1, "end": 2, "quote": "Brasil"}
        ],
    }
    with pytest.raises(ValueError, match="ambiguous_evidence_quote"):
        _validate_legacy_response("closed_qa", payload, document)


def test_visible_passage_is_literal_and_present_in_final_user_message(
    brazil_document: Document,
) -> None:
    candidate = _candidate("binary_qa_exact", brazil_document)
    assert not isinstance(candidate, InapplicableTaskResult)
    quote = candidate.evidence[0].quote
    assert quote
    assert f"Passagem:\n{quote}" in candidate.input
    assert quote in candidate.messages[1].content


def test_anchored_hidden_source_scaffold_is_removed_but_literal_stimulus_is_allowed(
    brazil_document: Document,
) -> None:
    hidden = _valid_payload("closed_qa", brazil_document)
    hidden["instruction"] = "Segundo o texto fornecido, qual é a resposta?"
    sanitized = _validate_legacy_response("closed_qa", hidden, brazil_document)
    assert not isinstance(sanitized, InapplicableTaskResult)
    assert sanitized.instruction == "Qual é a resposta?"

    literal_text = (
        "Segundo o documento fornecido ao órgão, o Brasil possui informações "
        "administrativas registradas."
    )
    visible_document = Document(id="visível", text=literal_text, source="test")
    visible = _valid_payload("binary_qa_exact", visible_document)
    parsed = _validate_legacy_response(
        "binary_qa_exact",
        visible,
        visible_document,
    )
    assert not isinstance(parsed, InapplicableTaskResult)
    assert literal_text in parsed.input


def test_non_scaffolding_hidden_source_reference_remains_invalid(
    brazil_document: Document,
) -> None:
    hidden = _valid_payload("closed_qa", brazil_document)
    hidden["instruction"] = "Resuma a literatura citada no texto."
    with pytest.raises(ValueError, match="source_reference_in_candidate"):
        _validate_legacy_response("closed_qa", hidden, brazil_document)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("input", "passage: [section_id=intro]\nConteúdo exposto."),
        ("output", "Resposta {evidence: [section_id=intro, start: 0]}"),
    ],
)
def test_generation_artifacts_are_rejected_from_final_candidate(
    brazil_document: Document,
    field: str,
    value: str,
) -> None:
    payload = _valid_payload("closed_qa", brazil_document)
    payload[field] = value
    with pytest.raises(ValueError, match="generation_artifact_in_candidate"):
        _validate_legacy_response("closed_qa", payload, brazil_document)


@pytest.mark.parametrize(
    ("output", "issue"),
    [
        ("Brasília tornou-se capital em 2025.", "ungrounded_output_number"),
        ("A capital foi transferida por João VI.", "ungrounded_output_entity"),
    ],
)
def test_generic_output_factual_anchors_require_corresponding_evidence(
    brazil_document: Document,
    output: str,
    issue: str,
) -> None:
    payload = _valid_payload("closed_qa", brazil_document)
    payload["output"] = output
    with pytest.raises(ValueError, match=issue):
        _validate_legacy_response("closed_qa", payload, brazil_document)


def test_generic_grounding_accepts_equivalent_brazilian_number_formatting(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("closed_qa", brazil_document)
    payload["output"] = "A atual Constituição foi promulgada em 1.988."
    quote = "A atual Constituição foi promulgada em 1988."
    payload["evidence"] = [_literal_evidence(brazil_document, quote)]

    parsed = _validate_legacy_response("closed_qa", payload, brazil_document)

    assert not isinstance(parsed, InapplicableTaskResult)


def test_generic_grounding_ignores_ordered_list_markers(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("timeline", brazil_document)
    payload["output"] = (
        "1. Brasília foi inaugurada em 1960. "
        "2. A atual Constituição foi promulgada em 1988."
    )

    parsed = _validate_legacy_response("timeline", payload, brazil_document)

    assert not isinstance(parsed, InapplicableTaskResult)


@pytest.mark.parametrize("output", ["True", "False", "timeline"])
def test_generic_output_rejects_foreign_exact_labels(
    brazil_document: Document,
    output: str,
) -> None:
    payload = _valid_payload("fact_checking", brazil_document)
    payload["output"] = output
    with pytest.raises(ValueError, match="non_brazilian_portuguese_output"):
        _validate_legacy_response("fact_checking", payload, brazil_document)


@pytest.mark.parametrize(
    ("task", "field"),
    [
        ("binary_qa_exact", "question"),
        ("textual_entailment", "hypothesis"),
        ("semantic_similarity", "sentence_1"),
        ("extractive_qa", "question"),
        ("fact_verification_exact", "claim"),
        ("sentiment_exact", "text"),
        ("intent_classification", "utterance"),
    ],
)
def test_exact_task_text_fields_reject_blank_or_outer_whitespace(
    brazil_document: Document,
    task: str,
    field: str,
) -> None:
    payload = _valid_payload(task, brazil_document)
    payload[field] = "   "
    with pytest.raises(ValueError):
        _validate_legacy_response(task, payload, brazil_document)

    payload = _valid_payload(task, brazil_document)
    payload[field] = f" {payload[field]}"
    with pytest.raises(ValueError):
        _validate_legacy_response(task, payload, brazil_document)


def test_extractive_answer_is_nonempty_contiguous_span(
    brazil_document: Document,
) -> None:
    valid = _candidate("extractive_qa", brazil_document)
    assert not isinstance(valid, InapplicableTaskResult)
    assert valid.output in valid.input

    payload = _valid_payload("extractive_qa", brazil_document)
    payload["answer"] = "expressão ausente"
    with pytest.raises(ValidationError, match="extractive_answer_not_in_passage"):
        _validate_legacy_response("extractive_qa", payload, brazil_document)


def test_causal_task_requires_explicit_causal_evidence(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("causal_multiple_choice", brazil_document)
    neutral_quote = "Brasil é uma República Federativa localizada na América do Sul, com capital em Brasília."
    start = brazil_document.sections[0].text.index(neutral_quote)
    payload["causal_evidence"] = [
        {
            "section_id": "intro",
            "start": start,
            "end": start + len(neutral_quote),
            "quote": neutral_quote,
        }
    ]
    with pytest.raises(ValueError, match="missing_explicit_causal_support"):
        _validate_legacy_response("causal_multiple_choice", payload, brazil_document)


def test_cultural_task_requires_brazilian_evidence(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("brazilian_cultural_choice", brazil_document)
    neutral_quote = (
        "A interiorização administrativa ocorreu porque a nova capital foi construída "
        "no Planalto Central."
    )
    start = brazil_document.sections[0].text.index(neutral_quote)
    payload["brazilian_evidence"] = [
        {
            "section_id": "intro",
            "start": start,
            "end": start + len(neutral_quote),
            "quote": neutral_quote,
        }
    ]
    with pytest.raises(ValueError, match="missing_explicit_brazilian_content"):
        _validate_legacy_response("brazilian_cultural_choice", payload, brazil_document)


def test_cultural_evidence_can_expand_to_adjacent_brazilian_relation(
    brazil_document: Document,
) -> None:
    suffix = (
        " Algumas variações de esportes têm suas origens no Brasil. "
        "Futebol de praia, futsal, futetênis, futebol de saco e futevôlei "
        "emergiram de variações do futebol."
    )
    text = brazil_document.text + suffix
    document = brazil_document.model_copy(
        update={
            "text": text,
            "sections": [Section(id="intro", title="Brasil", text=text)],
        }
    )
    payload = _valid_payload("brazilian_cultural_choice", document)
    quote = (
        "Futebol de praia, futsal, futetênis, futebol de saco e futevôlei "
        "emergiram de variações do futebol."
    )
    start = text.index(quote)
    payload["brazilian_evidence"] = [
        {
            "section_id": "intro",
            "start": start,
            "end": start + len(quote),
            "quote": quote,
        }
    ]
    parsed = _validate_legacy_response(
        "brazilian_cultural_choice",
        payload,
        document,
    )
    assert not isinstance(parsed, InapplicableTaskResult)
    assert any("Brasil" in item.quote for item in parsed.evidence)


def test_semantic_similarity_requires_evidence_for_each_sentence(
    brazil_document: Document,
) -> None:
    payload = _valid_payload("semantic_similarity", brazil_document)
    payload["sentence_2"] = "Uma sentença sem suporte."
    with pytest.raises(ValueError, match="sentence_2_evidence_mismatch"):
        _validate_legacy_response("semantic_similarity", payload, brazil_document)


def test_reasoning_uses_task_specific_prompt_and_exact_block(
    brazil_document: Document,
) -> None:
    reasoning = GenericTaskRecipe("reasoning", language="pt-BR")
    regular = GenericTaskRecipe("closed_qa", language="pt-BR")
    assert "<think>" in reasoning.generator_system_prompt
    assert "única task" in reasoning.generator_system_prompt
    assert "Não use <think>" in regular.generator_system_prompt

    candidate = _candidate("reasoning", brazil_document)
    assert not isinstance(candidate, InapplicableTaskResult)
    assert candidate.output.startswith("<think>\n")
    assert "\n</think>\n\n" in candidate.output
    schema = _request("reasoning", brazil_document).response_schema
    assert (
        schema["$defs"]["ReasoningApplicableResponse"]["properties"]["output"]["pattern"]
        == r"^<think>\n[\s\S]+\n</think>\n\n[\s\S]+$"
    )

    invalid = _valid_payload("reasoning", brazil_document)
    invalid["output"] = "<think>sem quebras</think>resposta"
    with pytest.raises(ValidationError):
        _validate_legacy_response("reasoning", invalid, brazil_document)


def test_generation_context_reserves_full_prompt_overhead() -> None:
    recipe = GenericTaskRecipe("summarization", language="pt-BR")
    # The procedural guidance and its complete demonstration are part of the
    # measured overhead; leave enough room for them plus a truncated context.
    max_input_tokens = 6_000
    request = recipe.build_request(
        Document(id="doc", title="Documento longo", text="A" * 5_000, source="test"),
        slot_id="slot-1",
        difficulty="medium",
        max_input_tokens=max_input_tokens,
        token_counter=len,
    )

    rendered_prompt = "\n".join(message.content for message in request.messages)
    assert len(rendered_prompt) <= max_input_tokens - CHAT_TEMPLATE_TOKEN_MARGIN
    assert request.metadata["context_truncated"] is True


def test_generation_rejects_budget_smaller_than_prompt_overhead() -> None:
    recipe = GenericTaskRecipe("closed_qa")
    with pytest.raises(ValueError, match="too small for the generation prompt"):
        recipe.build_request(
            Document(id="doc", text="Fonte factual.", source="test"),
            slot_id="slot-1",
            difficulty="easy",
            max_input_tokens=32,
            token_counter=len,
        )
