from __future__ import annotations

import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from corpus2instruct import engine as engine_module
from corpus2instruct import evaluators as evaluators_module
from corpus2instruct import planner as planner_module
from corpus2instruct.assigned import recipe as recipe_module
from corpus2instruct.assigned.catalog import (
    ACTIVE_TASKS,
    INTENT_LABELS,
    INTENT_SCENARIOS,
    TASK_LABELS_V1_IDS,
    VARIANT_SPACES,
    VariantScheduler,
    active_tasks_for_contract,
    resolve_assigned_tasks,
    variant_key,
    variant_params,
)
from corpus2instruct.assigned.contracts import (
    FormatError,
    InapplicableResponse,
    compute_numerical_answer,
    NumericalOperation,
    render_response,
    response_schema,
)
from corpus2instruct.assigned.fake import fake_assigned_envelope
from corpus2instruct.assigned.planner import InputContractError, check_assigned_input
from corpus2instruct.assigned.prompts import DEMONSTRATIONS, GENERATOR_SYSTEM_PROMPT
from corpus2instruct.assigned.recipe import AssignedTaskRecipe, SlotRequest
from corpus2instruct.backends import ApproximateTokenCounter
from corpus2instruct.config import (
    AssignedProjectConfig,
    BatchingConfig,
    CheckpointConfig,
    GenerationConfig,
    InputContractConfig,
    MatrixTargetConfig,
    RuntimeConfig,
    SourceConfig,
    StudentConfig,
    load_config,
    save_config,
)
from corpus2instruct.engine import execute_plan, task_recipe
from corpus2instruct.models import BackendResponse, Document, GenerationRequest, PlannedSlot
from corpus2instruct.openai_api import (
    _structured_output_schema,
    parse_openai_response,
    response_body,
    with_openai_defaults,
)
from corpus2instruct.planner import build_plan, load_plan
from corpus2instruct.prompt_export import assigned_export, baseline_export
from corpus2instruct.revalidation import revalidate_stored_responses
from corpus2instruct.state import RunState


FIXTURES = Path(__file__).parent / "fixtures" / "assigned"
DOCS = Path(__file__).resolve().parents[1] / "docs"
ACCEPTANCE_PAIRS = [
    ("a3f1c0de0001", "summarization"),
    ("a3f1c0de0001", "extractive_qa"),
    ("a3f1c0de0003", "timeline"),
    ("a3f1c0de0003", "multiple_choice_exact"),
    ("a3f1c0de0003", "fact_verification_exact"),
]


def _write_base(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    return path


def _config(
    tmp_path: Path,
    base: Path,
    *,
    params: dict[str, Any] | None = None,
    task_ids: list[str] | None = None,
    max_attempts: int = 3,
    scheduler_batch_size: int = 4_096,
    attempt_storage: str = "compact",
    generation: GenerationConfig | None = None,
    **contract: Any,
) -> AssignedProjectConfig:
    input_contract = InputContractConfig(
        **({"task_ids": task_ids} if task_ids is not None else {}),
        **contract,
    )
    return AssignedProjectConfig(
        name="cutia-assigned-test",
        source=SourceConfig(plugin="local", params={"path": str(base), "format": "jsonl"}),
        input_contract=input_contract,
        # Historical fixtures and replay contracts use their original style.
        student=StudentConfig(reasoning_style="direct"),
        target=MatrixTargetConfig(max_attempts_per_slot=max_attempts),
        generation=generation
        or GenerationConfig(plugin="fake", model="fake-generator", params=params or {}),
        runtime=RuntimeConfig(
            run_root=tmp_path / "runs",
            cache_dir=tmp_path / "cache",
            checkpoint=CheckpointConfig(
                scheduler_batch_size=scheduler_batch_size,
                attempt_storage=attempt_storage,
            ),
        ),
    )


def _logged_requests(path: Path) -> list[GenerationRequest]:
    if not path.exists():
        return []
    return [GenerationRequest.model_validate_json(line) for line in path.read_text().splitlines()]


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for item in value.values() for key in _keys(item)}
    if isinstance(value, list):
        return {key for item in value for key in _keys(item)}
    return set()


def _delivered_rows(run_dir: Path) -> dict[str, list[dict[str, Any]]]:
    delivered = {
        f"exports/{name}": _rows(run_dir / "exports" / name / "train.jsonl")
        for name in ("messages", "prompt_completion", "alpaca")
    }
    for directory in sorted((run_dir / "checkpoints").glob("*/train")):
        delivered[f"checkpoints/{directory.parent.name}"] = [
            row for part in sorted(directory.glob("*.jsonl")) for row in _rows(part)
        ]
    return delivered


def _forbidden(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("selection, labeling or judging must not run for assigned pairs")


def _slot(task: str, params: dict[str, Any], document_id: str = "doc") -> PlannedSlot:
    return PlannedSlot(
        id=f"slot-{task}",
        document_id=document_id,
        task=task,
        difficulty="medium",
        ordinal=1,
        variant=variant_key(params),
        metadata={"source_task_ids": [task]},
    )


DOCUMENT = Document(
    id="doc",
    title="Biblioteca Municipal de Vila Aurora",
    text=(
        "A Biblioteca Municipal de Vila Aurora foi inaugurada em 1952. Em 1978, ganhou uma sala "
        "infantil com 2.400 livros. Em 2015, passou a emprestar livros digitais. A biblioteca "
        "funciona de terça a sábado, das 9h às 18h."
    ),
    source="test",
)


def _candidate(task: str, params: dict[str, Any], payload: dict[str, Any], *, document: Document = DOCUMENT):
    recipe = AssignedTaskRecipe(task, seed=42, reasoning_style="direct")
    return recipe.candidate_from_response(
        BackendResponse(payload=payload, backend="test", model="test"),
        document=document,
        slot_id=f"slot-{task}",
        attempt=1,
        generator="test",
        model="test",
        slot=_slot(task, params, document.id),
    )


# --- catalog and base contract -------------------------------------------------


def test_revised_catalog_has_25_tasks_with_merged_ids_and_two_new_tasks() -> None:
    assert len(ACTIVE_TASKS) == 25
    assert "short_answer" not in ACTIVE_TASKS and "structured_extraction" not in ACTIVE_TASKS
    assert {"numerical_reasoning", "procedural_qa"} <= set(ACTIVE_TASKS)
    # The labeler's taxonomy activates 23 tasks: the merges, not the new tasks.
    active = active_tasks_for_contract(TASK_LABELS_V1_IDS)
    assert len(active) == 23
    assert "numerical_reasoning" not in active and "procedural_qa" not in active
    assert set(active_tasks_for_contract([*TASK_LABELS_V1_IDS, "numerical_reasoning", "procedural_qa"])) == set(ACTIVE_TASKS)


def test_aliases_resolve_and_duplicate_pairs_merge_before_scheduling() -> None:
    resolved = resolve_assigned_tasks(
        ["closed_qa", "short_answer", "structured_extraction", "timeline"],
        TASK_LABELS_V1_IDS,
    )
    assert [(item.task, item.source_ids) for item in resolved] == [
        ("closed_qa", ("closed_qa", "short_answer")),
        ("information_extraction", ("structured_extraction",)),
        ("timeline", ("timeline",)),
    ]
    with pytest.raises(KeyError):
        resolve_assigned_tasks(["numerical_reasoning"], TASK_LABELS_V1_IDS)


def test_variant_scheduler_is_deterministic_and_balanced() -> None:
    first = VariantScheduler(7)
    second = VariantScheduler(7)
    sequence = [first.next("semantic_similarity") for _ in range(10)]
    assert sequence == [second.next("semantic_similarity") for _ in range(10)]
    scores = [variant_params("semantic_similarity", key)["nota"] for key, _difficulty in sequence]
    assert sorted(scores) == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    assert {difficulty for _key, difficulty in sequence} == {"easy", "medium", "hard"}


def test_intent_enum_is_generated_from_the_18_scenario_registry() -> None:
    assert len(INTENT_SCENARIOS) == 18
    assert dict(INTENT_SCENARIOS)["cooking"] == "culinária"
    schema = response_schema("intent_classification", {})
    enum = next(
        definition["properties"]["scenario"]["enum"]
        for definition in schema["$defs"].values()
        if "scenario" in definition.get("properties", {})
    )
    assert enum == list(INTENT_LABELS)


# --- schemas, prompts and demonstrations -----------------------------------------


@pytest.mark.parametrize("task", ACTIVE_TASKS)
def test_every_variant_schema_has_no_evidence_and_is_strict_after_openai_adaptation(task: str) -> None:
    def check(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False
                assert set(node.get("required", [])) == set(node.get("properties", {}))
            assert "default" not in node
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)

    for params in VARIANT_SPACES[task]:
        schema = response_schema(task, dict(params))
        assert "evidence" not in json.dumps(schema)
        check(_structured_output_schema(schema))


@pytest.mark.parametrize("task", ACTIVE_TASKS)
def test_every_demonstration_passes_parser_renderer_and_validator(task: str) -> None:
    for demo in DEMONSTRATIONS[task]:
        assert "evidence" not in demo.payload
        result = render_response(task, demo.match, demo.payload, seed=42, document_id="demo")
        assert not isinstance(result, InapplicableResponse)


def test_choice_demonstrations_do_not_always_mark_the_first_option() -> None:
    positions = {
        next(index for index, option in enumerate(demo.payload["options"]) if option["is_correct"])
        for task in ("multiple_choice_exact", "causal_multiple_choice", "brazilian_cultural_choice")
        for demo in DEMONSTRATIONS[task]
    }
    assert len(positions) >= 3


def test_entailment_and_similarity_demonstrations_never_repeat_the_premise() -> None:
    for demo in DEMONSTRATIONS["textual_entailment"]:
        assert demo.payload["premise"] != demo.payload["hypothesis"]
    for demo in DEMONSTRATIONS["semantic_similarity"]:
        assert demo.payload["sentence_1"] != demo.payload["sentence_2"]
    assert len({demo.payload["score"] for demo in DEMONSTRATIONS["semantic_similarity"]}) == 3


def test_generator_request_uses_shared_system_and_excerpt_first() -> None:
    recipe = AssignedTaskRecipe("closed_qa", seed=42)
    request = recipe.build_slot_requests(
        [SlotRequest(document=DOCUMENT, slot=_slot("closed_qa", {"passagem": "com"}))],
        max_input_tokens=50_000,
        token_counter_many=ApproximateTokenCounter().count_tokens_many,
    )[0]
    assert request.messages[0].content == GENERATOR_SYSTEM_PROMPT
    user = json.loads(request.messages[1].content)
    assert list(user)[:2] == ["source_excerpt", "context_truncated"]
    assert {"task", "variante", "dificuldade", "formato_resposta", "instrucoes"} <= set(user)
    assert "[section_id=" not in user["source_excerpt"]
    assert user["source_excerpt"] == DOCUMENT.text and user["context_truncated"] is False
    assert "evidence" not in request.model_dump_json()


def test_long_documents_are_truncated_and_flagged() -> None:
    long_document = DOCUMENT.model_copy(update={"text": "Frase longa sobre a biblioteca. " * 4_000})
    recipe = AssignedTaskRecipe("definition", seed=42)
    request = recipe.build_slot_requests(
        [SlotRequest(document=long_document, slot=_slot("definition", {}))],
        max_input_tokens=6_000,
        token_counter_many=ApproximateTokenCounter().count_tokens_many,
    )[0]
    user = json.loads(request.messages[1].content)
    assert user["context_truncated"] is True
    assert 0 < len(user["source_excerpt"]) < len(long_document.text)


def test_retry_feedback_reaches_the_generator_payload() -> None:
    recipe = AssignedTaskRecipe("extractive_qa", seed=42)
    request = recipe.build_slot_requests(
        [
            SlotRequest(
                document=DOCUMENT,
                slot=_slot("extractive_qa", {}),
                retry_feedback="answer: answer_not_in_passage",
            )
        ],
        max_input_tokens=50_000,
        token_counter_many=ApproximateTokenCounter().count_tokens_many,
    )[0]
    assert "answer: answer_not_in_passage" in json.loads(request.messages[1].content)["correcao"]


# --- CutIA fixtures --------------------------------------------------------------


@pytest.mark.parametrize("name", ["cutia_numerical_reasoning.json", "cutia_procedural_qa.json"])
def test_cutia_fixture_conversations_are_rendered_exactly(name: str) -> None:
    fixture = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    candidate = _candidate(fixture["task"], variant_params(fixture["task"], fixture["variant"]), fixture["envelope"])
    assert [message.model_dump() for message in candidate.messages] == fixture["messages"]


# --- local consistency checks ----------------------------------------------------


def test_extractive_span_keeps_comma_and_symbol_and_must_be_contiguous() -> None:
    payload = {
        "applicable": True,
        "risk": "low",
        "passage": "Em 2023, a taxa de reciclagem chegou a 12,5%, contra 9,8% em 2022.",
        "question": "Qual foi a taxa de reciclagem em 2023?",
        "answer": "12,5%",
    }
    assert _candidate("extractive_qa", {}, payload).output == "12,5%"
    with pytest.raises(FormatError) as error:
        _candidate("extractive_qa", {}, {**payload, "answer": "12,5 %"})
    assert (error.value.code, error.value.field) == ("answer_not_in_passage", "answer")


def test_multiple_choice_permutation_is_stable_and_private_fields_stay_out() -> None:
    payload = DEMONSTRATIONS["multiple_choice_exact"][1].payload
    params = {"opcoes": 5, "resposta": "letra_ponto"}
    first = _candidate("multiple_choice_exact", params, payload)
    second = _candidate("multiple_choice_exact", params, payload)
    assert first.messages == second.messages
    contract = first.metadata["task_contract"]
    letter = contract["correct_letter"]
    assert first.output == f"{letter}."
    shown = contract["option_order"]
    assert first.messages[1].content.splitlines()[2 + shown.index("nove")] == f"{letter}) 9 ovos"
    for private in ("is_correct", "nove", "correct_option_id", "seis"):
        assert private not in first.messages[1].content
    with pytest.raises(FormatError) as error:
        _candidate("multiple_choice_exact", params, {**payload, "correct_option_id": "oito"})
    assert error.value.code == "correct_option_id_mismatch"
    with pytest.raises(FormatError) as error:
        _candidate("multiple_choice_exact", {"opcoes": 4, "resposta": "letra"}, payload)
    assert error.value.code == "schema_too_long"


def test_permutation_spreads_correct_letters_across_documents() -> None:
    payload = DEMONSTRATIONS["multiple_choice_exact"][0].payload
    letters = {
        _candidate(
            "multiple_choice_exact",
            {"opcoes": 4, "resposta": "letra"},
            payload,
            document=DOCUMENT.model_copy(update={"id": f"doc-{index}"}),
        ).output
        for index in range(24)
    }
    assert letters == {"A", "B", "C", "D"}


@pytest.mark.parametrize("fmt", ["pares", "objeto_json"])
def test_extraction_output_format_is_chosen_before_the_call(fmt: str) -> None:
    payload = DEMONSTRATIONS["information_extraction"][1].payload
    candidate = _candidate("information_extraction", {"formato": fmt}, payload)
    if fmt == "objeto_json":
        assert json.loads(candidate.output) == {"modelo": "Trilha 500", "peso": "21 kg", "autonomia": "60 km", "preco": "R$ 6.900"}
        assert not candidate.output.startswith("```")
        assert '"modelo"' in candidate.messages[1].content
    else:
        assert candidate.output == "modelo = Trilha 500; peso = 21 kg; autonomia = 60 km; preco = R$ 6.900"


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ({"operacao": "variacao_percentual", "valor_a": 120, "valor_b": 150, "casas_decimais": 0}, ("25%", "Responda apenas com a porcentagem.")),
        ({"operacao": "variacao_percentual", "valor_a": 80, "valor_b": 70, "casas_decimais": 1}, ("-12,5%", "Responda apenas com a porcentagem, com uma casa decimal.")),
        ({"operacao": "proporcao", "valor_a": 1, "valor_b": 3, "casas_decimais": 0}, ("33%", "Responda apenas com a porcentagem, arredondada para o número inteiro mais próximo.")),
        ({"operacao": "diferenca", "valor_a": 3250, "valor_b": 5000, "unidade": "litros", "casas_decimais": 0}, ("1.750 litros", "Responda apenas com o valor e a unidade.")),
    ],
)
def test_numerical_answer_is_derived_in_code(operation: dict[str, Any], expected: tuple[str, str]) -> None:
    assert compute_numerical_answer(NumericalOperation(**{"unidade": "", **operation})) == expected


def test_numerical_values_must_be_visible_and_denominator_nonzero() -> None:
    base = {
        "applicable": True,
        "risk": "low",
        "statement": "A loja vendeu 40 peças em março e 50 em abril. Qual foi a variação percentual?",
        "operation": {"operacao": "variacao_percentual", "valor_a": 40, "valor_b": 55, "unidade": "", "casas_decimais": 0},
    }
    with pytest.raises(FormatError) as error:
        _candidate("numerical_reasoning", {"operacao": "variacao_percentual"}, base)
    assert (error.value.code, error.value.field) == ("value_not_in_statement", "operation.valor_b")
    zero = {**base, "statement": "Havia 0 peças e depois 50. Qual foi a variação percentual?"}
    zero["operation"] = {**base["operation"], "valor_a": 0, "valor_b": 50}
    with pytest.raises(FormatError) as error:
        _candidate("numerical_reasoning", {"operacao": "variacao_percentual"}, zero)
    assert error.value.code == "zero_denominator"


def test_timeline_count_is_requested_and_checked() -> None:
    payload = DEMONSTRATIONS["timeline"][0].payload
    candidate = _candidate("timeline", {}, payload)
    assert "os 3 eventos" in candidate.messages[1].content
    assert len(candidate.output.splitlines()) == 3
    with pytest.raises(FormatError) as error:
        _candidate("timeline", {}, {**payload, "event_count": 2})
    assert error.value.code == "event_count_mismatch"


def test_summary_input_is_visible_and_word_limit_is_verifiable() -> None:
    payload = DEMONSTRATIONS["summarization"][0].payload
    candidate = _candidate("summarization", {"limite_palavras": 50}, payload)
    assert payload["passage"] in candidate.messages[1].content
    assert candidate.messages[1].content.endswith("Use no máximo 50 palavras.")
    long_output = {**payload, "output": " ".join(["palavra"] * 60)}
    with pytest.raises(FormatError) as error:
        _candidate("summarization", {"limite_palavras": 50}, long_output)
    assert error.value.code == "summary_exceeds_word_limit"


@pytest.mark.parametrize("profile", ["sim_nao_nenhuma", "verdadeiro_falso_nenhum"])
@pytest.mark.parametrize("state", ["suportada", "refutada", "insuficiente"])
def test_fact_verification_maps_each_state_to_the_profile_label(profile: str, state: str) -> None:
    payload = {
        "applicable": True,
        "risk": "low",
        "context": "A feira acontece aos sábados na praça central.",
        "claim": {"suportada": "A feira ocorre aos sábados.", "refutada": "A feira ocorre às segundas.", "insuficiente": "A feira tem 50 barracas."}[state],
        "state": state,
    }
    expected = {
        "sim_nao_nenhuma": {"suportada": "Sim", "refutada": "Não", "insuficiente": "Nenhuma"},
        "verdadeiro_falso_nenhum": {"suportada": "Verdadeiro", "refutada": "Falso", "insuficiente": "Nenhum"},
    }[profile][state]
    candidate = _candidate("fact_verification_exact", {"estado": state, "rotulos": profile}, payload)
    assert candidate.output == expected
    assert expected in candidate.messages[1].content


@pytest.mark.parametrize(
    ("mode", "relation", "target", "label"),
    [
        ("binaria", "implicacao", "implicacao", "Sim"),
        ("binaria", "contradicao", "nao_implicacao", "Não"),
        ("binaria", "neutra", "nao_implicacao", "Não"),
        ("ternaria", "implicacao", "implicacao", "Implicação"),
        ("ternaria", "contradicao", "contradicao", "Contradição"),
        ("ternaria", "neutra", "neutra", "Nenhuma"),
    ],
)
def test_entailment_states_map_to_binary_and_ternary_labels(mode: str, relation: str, target: str, label: str) -> None:
    payload = {
        "applicable": True,
        "risk": "low",
        "premise": "A padaria abre às 6h, inclusive aos domingos.",
        "hypothesis": "A padaria funciona aos domingos.",
        "relation": relation,
    }
    candidate = _candidate("textual_entailment", {"modo": mode, "alvo": target}, payload)
    assert candidate.output == label


def test_binary_sentiment_schema_rejects_neutral_and_ternary_accepts_it() -> None:
    payload = {"applicable": True, "risk": "low", "text": "A biblioteca abre às 9h.", "polarity": "neutra"}
    assert _candidate("sentiment_exact", {"modo": "ternaria"}, payload).output == "neutra"
    with pytest.raises(FormatError) as error:
        _candidate("sentiment_exact", {"modo": "binaria"}, payload)
    assert error.value.field == "polarity"


def test_legacy_direct_reasoning_answers_in_plain_text_and_rejects_thinking_tags() -> None:
    payload = DEMONSTRATIONS["reasoning"][0].payload
    shown = _candidate("reasoning", {"justificativa": "sim"}, payload)
    assert shown.output == f"{payload['conclusion']} {payload['justification']}"
    assert _candidate("reasoning", {"justificativa": "nao"}, payload).output == payload["conclusion"]
    with pytest.raises(FormatError) as error:
        _candidate("reasoning", {"justificativa": "sim"}, {**payload, "conclusion": "<think>x</think> Machado."})
    assert error.value.code == "reasoning_tags_in_conversation"


def test_visible_passages_may_be_named_but_hidden_source_references_fail() -> None:
    visible = {
        "applicable": True,
        "risk": "low",
        "passage": "O clube promove um torneio todo mês de agosto.",
        "question": "De acordo com o texto acima, em que mês ocorre o torneio?",
        "answer": "Em agosto.",
    }
    assert _candidate("closed_qa", {"passagem": "com"}, visible).output == "Em agosto."
    hidden = {"applicable": True, "risk": "low", "question": "Segundo o texto, quando ocorre o torneio?", "answer": "Em agosto."}
    with pytest.raises(FormatError) as error:
        _candidate("closed_qa", {"passagem": "sem"}, hidden)
    assert error.value.code == "reference_to_absent_text"


def test_technical_markers_and_marked_options_are_rejected() -> None:
    payload = DEMONSTRATIONS["multiple_choice_exact"][0].payload
    marked = json.loads(json.dumps(payload))
    marked["options"][1]["text"] = "Marte (correta)"
    with pytest.raises(FormatError) as error:
        _candidate("multiple_choice_exact", {"opcoes": 4, "resposta": "letra"}, marked)
    assert error.value.code == "technical_marker_in_conversation"
    positional = json.loads(json.dumps(payload))
    positional["options"][0]["text"] = "Todas as alternativas anteriores"
    with pytest.raises(FormatError) as error:
        _candidate("multiple_choice_exact", {"opcoes": 4, "resposta": "letra"}, positional)
    assert error.value.code == "position_dependent_option"


def test_class_and_score_targets_assigned_by_code_are_enforced() -> None:
    similarity = DEMONSTRATIONS["semantic_similarity"][0].payload
    with pytest.raises(FormatError) as error:
        _candidate("semantic_similarity", {"nota": 2}, similarity)
    assert (error.value.code, error.value.field) == ("score_does_not_match_request", "score")
    binary = DEMONSTRATIONS["binary_qa_exact"][0].payload
    with pytest.raises(FormatError):
        _candidate("binary_qa_exact", {"resposta": "Não"}, binary)


def test_inapplicable_is_terminal_and_malformed_envelope_names_the_field() -> None:
    result = _candidate("definition", {}, {"applicable": False, "reason": "insufficient_source_support"})
    assert result.reason == "insufficient_source_support"
    with pytest.raises(FormatError) as error:
        _candidate("definition", {}, {"applicable": True, "risk": "low", "instruction": "Defina X."})
    assert (error.value.code, error.value.field) == ("schema_missing", "output")
    with pytest.raises(FormatError) as error:
        _candidate("definition", {}, {"applicable": True, "risk": "low", "instruction": "Defina X.", "output": "Y.", "evidence": []})
    assert error.value.code == "schema_extra_forbidden"


# --- input contract --------------------------------------------------------------


def _row(document_id: str | None, tasks: Any, text: str = "Texto de teste suficiente para gerar.") -> dict[str, Any]:
    row: dict[str, Any] = {"text": text, "title": ""}
    if document_id is not None:
        row["id"] = document_id
    if tasks is not ...:
        row["sft_applicable_tasks"] = tasks
    return row


@pytest.mark.parametrize(
    ("row", "code"),
    [
        (_row("d1", ...), "missing_task_list"),
        (_row("d1", None), "missing_task_list"),
        (_row("d1", "closed_qa"), "invalid_task_list"),
        (_row("d1", ["closed_qa", "made_up_task"]), "unknown_task"),
        (_row("d1", ["short_answer"]), "unknown_task"),
        (_row(None, ["closed_qa"]), "missing_document_id"),
        (_row("d1", ["closed_qa"], text=""), "missing_text"),
    ],
)
def test_input_errors_are_identifiable_and_create_no_run(tmp_path: Path, row: dict[str, Any], code: str) -> None:
    base = _write_base(tmp_path / "base.jsonl", [_row("d0", ["definition"]), row])
    config = _config(tmp_path, base, params={"request_log_path": str(tmp_path / "log.jsonl")})
    with pytest.raises(InputContractError) as error:
        build_plan(config, tmp_path / "run")
    assert error.value.codes == [code]
    assert error.value.issues[0].row == 1
    assert not (tmp_path / "run").exists()
    assert not (tmp_path / "log.jsonl").exists()


@pytest.mark.parametrize(
    ("taxonomy", "accepted", "rejected"),
    [
        ("task-labels-v1", ["short_answer", "structured_extraction"], "numerical_reasoning"),
        ("task-labels-v2", ["numerical_reasoning", "procedural_qa"], "short_answer"),
    ],
)
def test_known_taxonomies_define_the_base_contract(
    tmp_path: Path, taxonomy: str, accepted: list[str], rejected: str
) -> None:
    good = _write_base(tmp_path / "good.jsonl", [_row("d0", accepted)])
    summary, issues, total = check_assigned_input(_config(tmp_path, good, taxonomy_version=taxonomy))
    assert total == 0 and summary.planned_pairs == 2
    bad = _write_base(tmp_path / "bad.jsonl", [_row("d0", [rejected])])
    _summary, issues, total = check_assigned_input(_config(tmp_path, bad, taxonomy_version=taxonomy))
    assert total == 1 and issues[0].code == "unknown_task"


def test_duplicate_document_ids_are_input_errors(tmp_path: Path) -> None:
    base = _write_base(tmp_path / "base.jsonl", [_row("d0", ["definition"]), _row("d0", ["timeline"])])
    _summary, issues, total = check_assigned_input(_config(tmp_path, base))
    assert total == 1 and issues[0].code == "duplicate_document_id"


def test_empty_lists_make_zero_calls_and_complete(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    base = _write_base(tmp_path / "base.jsonl", [_row("d0", []), _row("d1", [], text="")])
    config = _config(tmp_path, base, params={"request_log_path": str(log)})
    plan = build_plan(config, tmp_path / "run")
    report = execute_plan(plan, config, run_dir=tmp_path / "run")
    assert plan.planned_pairs == 0
    assert report.status == "completed" and report.attempted_calls == 0
    assert _logged_requests(log) == []
    assert _rows(tmp_path / "run" / "exports" / "messages" / "train.jsonl") == []


def test_new_tasks_activate_only_when_the_base_contract_declares_them(tmp_path: Path) -> None:
    fixtures = [
        json.loads((FIXTURES / name).read_text(encoding="utf-8"))
        for name in ("cutia_numerical_reasoning.json", "cutia_procedural_qa.json")
    ]
    base = _write_base(
        tmp_path / "base.jsonl",
        [
            {
                "id": "manual-1",
                "text": "Manual da biblioteca com dados de empréstimo e etapas de renovação.",
                "sft_applicable_tasks": ["numerical_reasoning", "procedural_qa"],
                "sft_task_variants": {"numerical_reasoning": "operacao=variacao_percentual"},
                "sft_difficulty": "easy",
            }
        ],
    )
    config = _config(
        tmp_path,
        base,
        task_ids=[*TASK_LABELS_V1_IDS, "numerical_reasoning", "procedural_qa"],
        taxonomy_version="task-labels-v2",
        variant_field="sft_task_variants",
        difficulty_field="sft_difficulty",
        params={
            "scripted_responses": {
                f"manual-1:{fixture['task']}": [fixture["envelope"]] for fixture in fixtures
            }
        },
    )
    plan = build_plan(config, tmp_path / "run")
    assert plan.task_names == ["numerical_reasoning", "procedural_qa"]
    report = execute_plan(plan, config, run_dir=tmp_path / "run")
    assert report.accepted_examples == 2
    rows = {row["task"]: row for row in _rows(tmp_path / "run" / "exports" / "messages" / "train.jsonl")}
    for fixture in fixtures:
        assert rows[fixture["task"]]["messages"] == fixture["messages"]
        assert rows[fixture["task"]]["difficulty"] == "easy"


def test_text_reference_is_resolved_relative_to_the_base(tmp_path: Path) -> None:
    (tmp_path / "texts").mkdir()
    (tmp_path / "texts" / "d0.txt").write_text(DOCUMENT.text, encoding="utf-8")
    base = _write_base(tmp_path / "base.jsonl", [{"id": "d0", "text_path": "texts/d0.txt", "sft_applicable_tasks": ["definition"]}])
    config = _config(tmp_path, base, text_ref_field="text_path")
    plan = build_plan(config, tmp_path / "run")
    assert plan.planned_pairs == 1
    report = execute_plan(plan, config, run_dir=tmp_path / "run")
    assert report.accepted_examples == 1


# --- step 4 acceptance -----------------------------------------------------------


def test_acceptance_three_documents_make_five_calls_and_five_conversations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner_module, "_select_documents", _forbidden)
    monkeypatch.setattr(evaluators_module, "llm_evaluation", _forbidden)
    monkeypatch.setattr(evaluators_module, "should_route_to_llm", _forbidden)
    monkeypatch.setattr(engine_module, "deterministic_evaluation", _forbidden)
    log = tmp_path / "requests.jsonl"
    config = _config(tmp_path, FIXTURES / "acceptance_base.jsonl", params={"request_log_path": str(log)})
    run_dir = tmp_path / "run"
    plan = build_plan(config, run_dir)
    report = execute_plan(plan, config, run_dir=run_dir)

    assert "dataset_task_labeler" not in sys.modules
    assert plan.planned_pairs == 5 and plan.recipe == "assigned-v1"
    assert report.status == "completed"
    assert report.attempted_calls == 5 and report.accepted_examples == 5
    requests = _logged_requests(log)
    assert sorted((request.document_id, request.task) for request in requests) == sorted(ACCEPTANCE_PAIRS)
    for request in requests:
        # The schema the backend received is the strict per-variant contract.
        params = variant_params(request.task, request.metadata["variant"])
        assert request.response_schema == response_schema(request.task, params)
        assert "evidence" not in request.model_dump_json()
    delivered = _delivered_rows(run_dir)
    assert {name for name in delivered} >= {"exports/messages", "checkpoints/canonical", "checkpoints/messages"}
    for name, rows in delivered.items():
        assert len(rows) == 5, name
        assert all("evidence" not in _keys(row) for row in rows), name
    for row in delivered["exports/messages"]:
        assert [message["role"] for message in row["messages"]] == ["system", "user", "assistant"]
        assert row["messages"][0]["content"] == "Responda em português brasileiro."
        assert row["document_id"] in {"a3f1c0de0001", "a3f1c0de0003"}
    assert sorted(row["slot_id"] for row in delivered["checkpoints/canonical"]) == [
        f"slot-{index:08d}" for index in range(1, 6)
    ]
    outcomes = report.metrics["attempt_outcomes"]
    assert outcomes["accepted"] == 5 and sum(outcomes.values()) == report.attempted_examples
    info = json.loads((run_dir / "exports" / "generation_info.json").read_text())
    assert info["recipe"] == "assigned-v1"
    assert info["contract"]["student"]["checkpoint"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert info["contract"]["generator"] == {"plugin": "fake", "model": "fake-generator", "model_revision": None}


def test_assigned_scheduler_reuses_counts_when_scheduling_and_resuming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path, FIXTURES / "acceptance_base.jsonl")
    run_dir = tmp_path / "run"
    plan = build_plan(config, run_dir)
    with RunState(run_dir / "run.db") as state:
        pending = state.pending_slots(3)
        first, _attempt = pending[0]
        assert state.reserve_attempt(
            slot_id=first.id, attempt=1, document_id=first.document_id,
            request_id=f"{first.id}-a1", backend="fake", model="fake",
        )
        assert state.mark_attempt_inflight(f"{first.id}-a1")
        assert state.recover_inflight_attempts() == 1
        counts = state.progress_counts(3)
        monkeypatch.setattr(state, "counts", _forbidden)
        monkeypatch.setattr(state, "slot_count", _forbidden)
        jobs = engine_module._generation_jobs(state, plan, config, [], counts=counts)
        assert len(jobs) == 5
        assert jobs[0].slot.id == first.id and jobs[0].attempt == 2
        assert all(job.attempt == 1 for job in jobs[1:])


def test_malformed_response_retries_the_same_pair_with_a_field_hint(tmp_path: Path) -> None:
    log = tmp_path / "requests.jsonl"
    config = _config(
        tmp_path,
        FIXTURES / "acceptance_base.jsonl",
        params={"request_log_path": str(log), "invalid_attempts_by_task": {"extractive_qa": 1}},
    )
    run_dir = tmp_path / "run"
    report = execute_plan(build_plan(config, run_dir), config, run_dir=run_dir)

    assert report.status == "completed" and report.accepted_examples == 5
    requests = _logged_requests(log)
    assert len(requests) == 6
    retried = [request for request in requests if request.task == "extractive_qa"]
    assert [request.request_id for request in retried] == ["slot-00000002-a1", "slot-00000002-a2"]
    assert {request.document_id for request in retried} == {"a3f1c0de0001"}
    assert "correcao" not in json.loads(retried[0].messages[1].content)
    assert "risk: schema_missing" in json.loads(retried[1].messages[1].content)["correcao"]
    with RunState(run_dir / "run.db") as state:
        attempts = state.connection.execute(
            "SELECT attempt_no, status, failure_kind, failure_code, failure_field "
            "FROM attempts WHERE slot_id = 'slot-00000002' ORDER BY attempt_no"
        ).fetchall()
        assert [tuple(row) for row in attempts] == [
            (1, "error", "format", "schema_missing", "risk"),
            (2, "accept", None, None, None),
        ]
    outcomes = report.metrics["attempt_outcomes"]
    assert outcomes["accepted"] == 5 and outcomes["format_invalid"] == 1
    assert sum(outcomes.values()) == 6
    assert report.metrics["failure_codes"] == {"schema_missing@risk": 1}
    rows = _rows(run_dir / "exports" / "messages" / "train.jsonl")
    assert len(rows) == 5 and len({row["id"] for row in rows}) == 5


def test_transport_failures_are_kept_apart_from_format_failures(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        FIXTURES / "acceptance_base.jsonl",
        params={"error_attempts_by_task": {"timeline": 1}},
    )
    report = execute_plan(build_plan(config, tmp_path / "run"), config, run_dir=tmp_path / "run")
    assert report.accepted_examples == 5
    assert report.metrics["attempt_outcomes"]["transport_error"] == 1
    assert report.metrics["attempt_outcomes"]["format_invalid"] == 0
    assert report.metrics["failure_codes"] == {}


def test_resume_after_interruption_has_no_duplicate_calls_or_rows(tmp_path: Path) -> None:
    log = tmp_path / "requests.jsonl"
    config = _config(
        tmp_path,
        FIXTURES / "acceptance_base.jsonl",
        params={"request_log_path": str(log)},
        scheduler_batch_size=2,
    )
    run_dir = tmp_path / "run"
    plan = build_plan(config, run_dir)

    def interrupt(kind: str, payload: dict) -> None:
        if kind == "round_finished" and payload["round"] == 1:
            signal.raise_signal(signal.SIGINT)

    first = execute_plan(plan, config, run_dir=run_dir, callback=interrupt)
    assert first.status == "interrupted" and first.accepted_examples == 2
    second = execute_plan(load_plan(run_dir / "plan.json"), load_config(run_dir / "config.resolved.json"), run_dir=run_dir)
    assert second.status == "completed" and second.accepted_examples == 5

    requests = _logged_requests(log)
    assert len(requests) == 5
    assert len({request.request_id for request in requests}) == 5
    for name, rows in _delivered_rows(run_dir).items():
        assert len(rows) == 5, name
        assert len({row["id"] for row in rows}) == 5, name


def test_revalidation_reaches_the_same_conversation_without_calling_the_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log = tmp_path / "requests.jsonl"
    reference_dir = tmp_path / "reference"
    reference_config = _config(tmp_path, FIXTURES / "acceptance_base.jsonl")
    execute_plan(build_plan(reference_config, reference_dir), reference_config, run_dir=reference_dir)
    reference = {row["task"]: row["messages"] for row in _rows(reference_dir / "exports" / "messages" / "train.jsonl")}

    original = recipe_module.render_response

    def stricter(task: str, *args: Any, **kwargs: Any) -> Any:
        if task == "extractive_qa":
            raise FormatError("simulated_older_validator", "answer")
        return original(task, *args, **kwargs)

    monkeypatch.setattr(recipe_module, "render_response", stricter)
    config = _config(
        tmp_path,
        FIXTURES / "acceptance_base.jsonl",
        params={"request_log_path": str(log)},
        max_attempts=1,
        attempt_storage="full",
    )
    run_dir = tmp_path / "run"
    first = execute_plan(build_plan(config, run_dir), config, run_dir=run_dir)
    assert first.status == "partial" and first.accepted_examples == 4

    monkeypatch.setattr(recipe_module, "render_response", original)
    assert revalidate_stored_responses(run_dir) == 1
    second = execute_plan(load_plan(run_dir / "plan.json"), load_config(run_dir / "config.resolved.json"), run_dir=run_dir)
    assert second.status == "completed" and second.accepted_examples == 5
    assert len(_logged_requests(log)) == 5
    rows = {row["task"]: row["messages"] for row in _rows(run_dir / "exports" / "messages" / "train.jsonl")}
    assert rows == reference


def test_plan_manifest_records_student_template_and_generator_choice(tmp_path: Path) -> None:
    config = _config(tmp_path, FIXTURES / "acceptance_base.jsonl")
    config = config.model_copy(
        update={
            "student": config.student.model_copy(
                update={"checkpoint_revision": "rev-x", "chat_template_sha256": "abc"}
            )
        }
    )
    save_config(config, tmp_path / "config.json")
    loaded = load_config(tmp_path / "config.json")
    assert isinstance(loaded, AssignedProjectConfig)
    plan = build_plan(loaded, tmp_path / "run")
    assert plan.contract["student"]["checkpoint_revision"] == "rev-x"
    assert plan.contract["student"]["reasoning_style"] == "direct"
    assert plan.contract["input"]["taxonomy_version"] == "task-labels-v2"
    assert plan.contract["input"]["task_ids"] == list(ACTIVE_TASKS)
    assert plan.contract["aliases"] == {}
    assert task_recipe("closed_qa", plan=plan, config=loaded).recipe == "assigned-v1"
    legacy = build_plan(
        _config(tmp_path, FIXTURES / "acceptance_base.jsonl", taxonomy_version="task-labels-v1"),
        tmp_path / "run-v1",
    )
    assert legacy.contract["aliases"] == {
        "short_answer": "closed_qa",
        "structured_extraction": "information_extraction",
    }


# --- OpenAI online and Batch adapters ---------------------------------------------


def _openai_generation(api_mode: str) -> GenerationConfig:
    return GenerationConfig(
        plugin="openai_api",
        model="gpt-5.6-terra",
        context_window=1_050_000,
        max_input_tokens=1_045_904,
        max_output_tokens=4_096,
        params=with_openai_defaults(
            {},
            model="gpt-5.6-terra",
            api_mode=api_mode,
            budget_usd=5.0,
            budget_stop_usd=4.5,
            poll_interval_seconds=0.001,
        ),
        batching=BatchingConfig(mode="async", max_inflight_requests=4, queue_capacity=8),
    )


def _structured_output(body: dict[str, Any], envelope: dict[str, Any]) -> dict[str, Any]:
    """What Structured Outputs returns: every flattened property, absent ones null."""

    properties = body["text"]["format"]["schema"]["properties"]
    text = json.dumps({name: envelope.get(name) for name in properties}, ensure_ascii=False)
    return {
        "id": "resp-test",
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 1_000, "output_tokens": 100},
    }


@pytest.mark.parametrize("task", ACTIVE_TASKS)
def test_online_adapter_roundtrip_gives_the_same_conversation_as_the_fake(task: str) -> None:
    params = dict(VARIANT_SPACES[task][-1])
    recipe = AssignedTaskRecipe(task, seed=42)
    slot = _slot(task, params)
    request = recipe.build_slot_requests(
        [SlotRequest(document=DOCUMENT, slot=slot)],
        max_input_tokens=50_000,
        token_counter_many=ApproximateTokenCounter().count_tokens_many,
    )[0]
    envelope = fake_assigned_envelope(task, json.loads(request.messages[1].content))
    if envelope["applicable"] is False:
        pytest.skip(f"fake envelope is inapplicable for {task} on the test document")
    body = response_body(request, _openai_generation("online"))
    assert "instructions" not in body
    assert body["text"]["format"]["schema"] == _structured_output_schema(request.response_schema)
    response = parse_openai_response(_structured_output(body, envelope), model="gpt-5.6-terra", billing_mode="online")
    direct = recipe.candidate_from_response(
        BackendResponse(payload=envelope, backend="fake", model="fake"),
        document=DOCUMENT, slot_id=slot.id, attempt=1, generator="fake", model="fake", slot=slot,
    )
    adapted = recipe.candidate_from_response(
        response, document=DOCUMENT, slot_id=slot.id, attempt=1, generator="openai_api", model="gpt-5.6-terra", slot=slot,
    )
    assert adapted.messages == direct.messages


class _AssignedBatchService:
    """In-process stand-in for the OpenAI Files and Batches APIs."""

    def __init__(self, malformed_once: set[str]) -> None:
        self.uploads: dict[str, bytes] = {}
        self.outputs: dict[str, bytes] = {}
        self.batches: dict[str, SimpleNamespace] = {}
        self.malformed_once = set(malformed_once)
        self.calls: list[tuple[str, str]] = []

    def client(self) -> SimpleNamespace:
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
                return list(service.batches.values())

            def create(self, *, input_file_id, endpoint, completion_window, metadata, **_kwargs):
                batch_id = f"batch-{len(service.batches) + 1}"
                lines = []
                for raw in service.uploads[input_file_id].decode().splitlines():
                    item = json.loads(raw)
                    body = item["body"]
                    user = json.loads(body["input"][1]["content"])
                    service.calls.append((item["custom_id"], user["task"]))
                    if user["task"] in service.malformed_once:
                        service.malformed_once.discard(user["task"])
                        envelope = {"applicable": True}
                    else:
                        envelope = fake_assigned_envelope(user["task"], user)
                    lines.append(
                        json.dumps(
                            {
                                "custom_id": item["custom_id"],
                                "response": {"status_code": 200, "body": _structured_output(body, envelope)},
                            },
                            ensure_ascii=False,
                        )
                    )
                output_file_id = f"output-{batch_id}"
                service.outputs[output_file_id] = ("\n".join(lines) + "\n").encode()
                batch = SimpleNamespace(
                    id=batch_id,
                    status="completed",
                    metadata=metadata,
                    input_file_id=input_file_id,
                    output_file_id=output_file_id,
                    error_file_id=None,
                    request_counts=SimpleNamespace(total=len(lines), completed=len(lines), failed=0),
                )
                service.batches[batch_id] = batch
                return batch

            def retrieve(self, batch_id):
                return service.batches[batch_id]

        return SimpleNamespace(files=Files(), batches=Batches(), close=lambda: None)


def test_batch_mode_matches_the_fake_run_and_retries_in_the_same_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference_dir = tmp_path / "reference"
    reference_config = _config(tmp_path, FIXTURES / "acceptance_base.jsonl")
    execute_plan(build_plan(reference_config, reference_dir), reference_config, run_dir=reference_dir)
    reference = {row["task"]: row["messages"] for row in _rows(reference_dir / "exports" / "messages" / "train.jsonl")}

    service = _AssignedBatchService(malformed_once={"timeline"})
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("openai.OpenAI", lambda **_kwargs: service.client())
    monkeypatch.setattr(engine_module, "create_token_counter", lambda _config: ApproximateTokenCounter())
    monkeypatch.setattr(RunState, "slots", _forbidden)
    config = _config(tmp_path, FIXTURES / "acceptance_base.jsonl", generation=_openai_generation("batch"))
    run_dir = tmp_path / "batch"
    report = execute_plan(build_plan(config, run_dir), config, run_dir=run_dir)

    assert report.status == "completed" and report.accepted_examples == 5
    assert len(service.calls) == 6
    assert [call for call in service.calls if call[1] == "timeline"] == [
        ("slot-00000003-a1", "timeline"),
        ("slot-00000003-a2", "timeline"),
    ]
    rows = _rows(run_dir / "exports" / "messages" / "train.jsonl")
    assert {row["task"]: row["messages"] for row in rows} == reference
    assert all("evidence" not in _keys(row) for row in rows)
    assert report.metrics["attempt_outcomes"]["format_invalid"] == 1


def test_batch_resume_reconciles_only_received_slots_without_reloading_the_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _AssignedBatchService(malformed_once=set())
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("openai.OpenAI", lambda **_kwargs: service.client())
    monkeypatch.setattr(engine_module, "create_token_counter", lambda _config: ApproximateTokenCounter())
    monkeypatch.setattr(RunState, "slots", _forbidden)
    original = engine_module._record_backend_result

    def interrupt_result(**_kwargs):
        raise RuntimeError("simulated interruption after remote Batch completion")

    monkeypatch.setattr(engine_module, "_record_backend_result", interrupt_result)
    config = _config(tmp_path, FIXTURES / "acceptance_base.jsonl", generation=_openai_generation("batch"))
    run_dir = tmp_path / "batch-resume"
    plan = build_plan(config, run_dir)
    first = execute_plan(plan, config, run_dir=run_dir)
    assert first.status == "interrupted" and first.accepted_examples == 0
    monkeypatch.setattr(engine_module, "_record_backend_result", original)
    second = execute_plan(load_plan(run_dir / "plan.json"), config, run_dir=run_dir)
    assert second.status == "completed" and second.accepted_examples == 5
    assert len(service.calls) == len({request_id for request_id, _task in service.calls}) == 5


# --- prompt exports (A/B reference and regression) --------------------------------


def test_baseline_export_reproduces_the_reviewed_legacy_requests() -> None:
    reference = json.loads((DOCS / "prompts-25-tarefas.json").read_text(encoding="utf-8"))
    assert baseline_export()["requests"] == reference["requests"]


def test_revised_prompt_export_matches_the_committed_snapshot() -> None:
    snapshot = json.loads((DOCS / "prompts-assigned-v1.json").read_text(encoding="utf-8"))
    assert assigned_export() == snapshot, (
        "assigned-v1 prompts changed; review and regenerate with "
        "`corpus2instruct export-prompts --recipe assigned-v1 --output docs/prompts-assigned-v1.json`"
    )


def test_audit_sample_reviews_the_conversation_without_evidence(tmp_path: Path) -> None:
    from corpus2instruct.audit import create_audit_sample

    config = _config(tmp_path, FIXTURES / "acceptance_base.jsonl")
    execute_plan(build_plan(config, tmp_path / "run"), config, run_dir=tmp_path / "run")
    rows = _rows(create_audit_sample(tmp_path / "run", size=5))
    assert len(rows) == 5
    assert all("evidence" not in row and row["messages"][0]["role"] == "system" for row in rows)


def test_resume_evaluates_every_waiting_candidate_before_generating(tmp_path: Path) -> None:
    """An interrupted round may leave more unevaluated candidates than one batch.

    Rounds can be larger than the config's batch (SFT_SCHEDULER_BATCH_SIZE), so
    the recovery evaluation must drain them all; one batch left the rest's
    slots pending, and they were generated again.
    """
    log = tmp_path / "log.jsonl"
    rows = [_row(f"d{i}", ["definition"], text=f"Documento {i} com texto distinto o bastante para gerar.") for i in range(5)]
    base = _write_base(tmp_path / "base.jsonl", rows)
    config = _config(tmp_path, base, params={"request_log_path": str(log)}, scheduler_batch_size=1)
    run_dir = tmp_path / "run"
    plan = build_plan(config, run_dir)
    assert execute_plan(plan, config, run_dir=run_dir).status == "completed"
    calls_before = len(_logged_requests(log))
    with RunState(run_dir / "run.db") as state:
        accepted = state.connection.execute("SELECT COUNT(*) FROM slots WHERE status = 'accepted'").fetchone()[0]
        assert accepted == 5
        # Back to "generated, not yet evaluated", as a stop mid-round leaves it.
        state.connection.execute("UPDATE attempts SET status = 'generated', evaluation_json = NULL WHERE status = 'accept'")
        state.connection.execute("UPDATE slots SET status = 'pending', accepted_candidate = NULL WHERE status = 'accepted'")
        state.connection.execute("DELETE FROM accepted_fingerprints")
        state.connection.commit()

    report = execute_plan(plan, config, run_dir=run_dir)

    assert report.status == "completed"
    assert len(_logged_requests(log)) == calls_before
    with RunState(run_dir / "run.db") as state:
        assert state.connection.execute("SELECT COUNT(*) FROM slots WHERE status = 'accepted'").fetchone()[0] == 5


def test_candidates_are_evaluated_while_the_round_is_still_generating(tmp_path: Path, monkeypatch) -> None:
    """Evaluated only after the round, candidates left the GPUs idle for about a
    minute per 16,384-request round (CutIA run, 02/12/2026). The verdicts must not
    change: every candidate is still evaluated once and every slot is settled."""
    from corpus2instruct import engine as engine_module

    rows = [_row(f"d{i}", ["definition"], text=f"Documento {i} com texto distinto o bastante para gerar.") for i in range(6)]
    base = _write_base(tmp_path / "base.jsonl", rows)
    config = _config(tmp_path, base)
    run_dir = tmp_path / "run"
    plan = build_plan(config, run_dir)
    monkeypatch.setattr(engine_module, "INLINE_EVALUATION_BATCH", 2)
    calls: list[tuple[bool, int]] = []
    original = engine_module._evaluate_generated

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append((bool(kwargs.get("inline", False)), int(result.get("candidates", 0))))
        return result

    monkeypatch.setattr(engine_module, "_evaluate_generated", spy)

    report = execute_plan(plan, config, run_dir=run_dir)

    assert report.status == "completed"
    assert sum(count for inline, count in calls if inline) >= 4
    with RunState(run_dir / "run.db") as state:
        assert state.connection.execute("SELECT COUNT(*) FROM slots WHERE status = 'accepted'").fetchone()[0] == 6
        assert state.connection.execute("SELECT COUNT(*) FROM attempts WHERE status = 'generated'").fetchone()[0] == 0
        evaluated = state.connection.execute(
            "SELECT COUNT(*) FROM attempts WHERE evaluation_json IS NOT NULL"
        ).fetchone()[0]
        assert evaluated == state.connection.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]


def test_requests_are_prepared_in_the_feeder_thread_as_the_engine_takes_them(tmp_path: Path, monkeypatch) -> None:
    """Prepared up front, a round kept the GPUs idle while the main thread built
    every request. The feeder thread now prepares them as the engine takes them,
    on its own SQLite connection; the run must end exactly as before."""
    import threading

    from corpus2instruct import engine as engine_module

    threads: list[str] = []
    original = engine_module._request_stream

    def spy(*args, **kwargs):
        threads.append(threading.current_thread().name)
        yield from original(*args, **kwargs)

    monkeypatch.setattr(engine_module, "_request_stream", spy)
    rows = [_row(f"d{i}", ["definition"], text=f"Documento {i} com texto distinto o bastante para gerar.") for i in range(6)]
    base = _write_base(tmp_path / "base.jsonl", rows)
    config = _config(tmp_path, base)
    run_dir = tmp_path / "run"
    plan = build_plan(config, run_dir)

    report = execute_plan(plan, config, run_dir=run_dir)

    assert report.status == "completed"
    assert threads and all(name.startswith("backend-feeder") for name in threads)
    with RunState(run_dir / "run.db") as state:
        assert state.connection.execute("SELECT COUNT(*) FROM slots WHERE status = 'accepted'").fetchone()[0] == 6
        statuses = dict(state.connection.execute("SELECT status, COUNT(*) FROM attempts GROUP BY status").fetchall())
        assert set(statuses) == {"accept"}


def test_requests_are_prepared_up_front_when_lazy_preparation_is_off(tmp_path: Path, monkeypatch) -> None:
    import threading

    from corpus2instruct import engine as engine_module

    monkeypatch.setenv("SFT_LAZY_PREPARATION", "0")
    threads: list[str] = []
    original = engine_module._request_stream

    def spy(*args, **kwargs):
        threads.append(threading.current_thread().name)
        yield from original(*args, **kwargs)

    monkeypatch.setattr(engine_module, "_request_stream", spy)
    rows = [_row(f"d{i}", ["definition"], text=f"Documento {i} com texto distinto o bastante para gerar.") for i in range(3)]
    base = _write_base(tmp_path / "base.jsonl", rows)
    config = _config(tmp_path, base)
    run_dir = tmp_path / "run"
    plan = build_plan(config, run_dir)

    assert execute_plan(plan, config, run_dir=run_dir).status == "completed"
    assert threads and all(name == "MainThread" for name in threads)
