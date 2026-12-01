from __future__ import annotations

import json
import re
import signal
from pathlib import Path
from typing import Any

import pytest

from sft_dataset_creator import engine, evaluators
from sft_dataset_creator.assigned.catalog import ACTIVE_TASKS, variant_key
from sft_dataset_creator.assigned.contracts import FormatError, render_response
from sft_dataset_creator.assigned.prompts import DEMONSTRATIONS
from sft_dataset_creator.assigned.recipe import AssignedTaskRecipe
from sft_dataset_creator.assigned.review import format_review
from sft_dataset_creator.config import (
    AssignedProjectConfig,
    CheckpointConfig,
    GenerationConfig,
    InputContractConfig,
    RuntimeConfig,
    SourceConfig,
    StudentConfig,
    load_config,
)
from sft_dataset_creator.engine import execute_plan
from sft_dataset_creator.models import BackendResponse, Document, PlannedSlot
from sft_dataset_creator.planner import build_plan, load_plan


REASONING_TASKS = {"reasoning", "numerical_reasoning"}
DOCUMENT = Document(id="doc", text="Contexto de teste para a conversa do aluno.", source="test")


def _candidate(task: str, params: dict[str, Any], payload: dict[str, Any]):
    slot = PlannedSlot(
        id=f"slot-{task}", document_id=DOCUMENT.id, task=task, difficulty="medium", ordinal=1,
        variant=variant_key(params), metadata={"source_task_ids": [task]},
    )
    return AssignedTaskRecipe(task).candidate_from_response(
        BackendResponse(payload=payload, backend="fake", model="fake"),
        document=DOCUMENT, slot_id=slot.id, attempt=1, generator="fake", model="fake", slot=slot,
    )


def _parts(output: str) -> tuple[str, str]:
    match = re.fullmatch(r"<think>\n(.+)\n</think>\n\n(.+)", output, flags=re.DOTALL)
    assert match is not None, output
    explanation, final = match.groups()
    assert explanation.strip() == explanation and final.strip() == final
    assert output.count("<think>") == output.count("</think>") == 1
    return explanation, final


def _numerical_payload(operation: str, a: float, b: float, decimals: int = 0, unit: str = ""):
    return {
        "applicable": True,
        "risk": "low",
        "statement": (
            f"O registro informa os valores {a} e {b}. "
            "Qual é o resultado da operação pedida?"
        ),
        "operation": {
            "operacao": operation, "valor_a": a, "valor_b": b,
            "unidade": unit, "casas_decimais": decimals,
        },
    }


def _replace_output(candidate, output: str):
    changed = candidate.model_copy(deep=True)
    changed.output = output
    changed.messages[-1].content = output
    return changed


def test_new_student_defaults_to_think_and_explicit_historical_direct_stays_available():
    assert StudentConfig().reasoning_style == "think"
    assert StudentConfig(reasoning_style="direct").reasoning_style == "direct"


@pytest.mark.parametrize("justification", ["sim", "nao"])
def test_reasoning_always_separates_explanation_and_final_for_both_variants(justification):
    payload = DEMONSTRATIONS["reasoning"][0].payload
    candidate = _candidate("reasoning", {"justificativa": justification}, payload)

    explanation, final = _parts(candidate.output)
    assert explanation == payload["justification"]
    assert final == payload["conclusion"]
    assert candidate.messages[-1].content == candidate.output
    assert all("<think>" not in message.content for message in candidate.messages[:-1])
    assert candidate.metadata["task_contract"]["canonical_answer"] == final
    assert format_review(candidate, duplicate=False).verdict == "accept"


@pytest.mark.parametrize(
    ("operation", "a", "b", "decimals", "unit", "final"),
    [
        ("diferenca", 3250, 5000, 0, "litros", "1.750 litros"),
        ("proporcao", 5, 32, 2, "", "15,63%"),
        ("variacao_percentual", 120, 150, 0, "", "25%"),
        ("variacao_percentual", 80, 70, 1, "", "-12,5%"),
    ],
)
def test_numerical_reasoning_has_a_deterministic_derivation_and_calculated_final(
    operation, a, b, decimals, unit, final,
):
    payload = _numerical_payload(operation, a, b, decimals, unit)
    candidate = _candidate("numerical_reasoning", {"operacao": operation}, payload)
    explanation, actual_final = _parts(candidate.output)
    assert actual_final == final
    assert explanation != final and len(explanation.splitlines()) >= 3
    assert f"a = {a}" in explanation and f"b = {b}" in explanation
    assert "arredond" in explanation.lower()
    assert "empate" in explanation and "longe de zero" in explanation
    if operation == "diferenca":
        assert "b − a" in explanation and "5000 − (3250) = 1750" in explanation
    else:
        assert "denominador" in explanation
        if operation == "proporcao":
            assert "(a / b) × 100" in explanation and "(5 / 32)" in explanation
            assert "b = 32" in explanation
        else:
            assert "((b − a) / a) × 100" in explanation
            assert f"/ {a}) × 100" in explanation
    assert candidate.output == _candidate("numerical_reasoning", {"operacao": operation}, payload).output
    contract = candidate.metadata["task_contract"]
    assert contract["canonical_answer"] == final
    assert contract["numerical_reasoning_source"] == "deterministic"
    assert format_review(candidate, duplicate=False).verdict == "accept"


@pytest.mark.parametrize("operation,a,b,field", [
    ("proporcao", 1, 0, "operation.valor_b"),
    ("variacao_percentual", 0, 50, "operation.valor_a"),
])
def test_think_numerical_reasoning_rejects_zero_denominator(operation, a, b, field):
    with pytest.raises(FormatError) as error:
        _candidate("numerical_reasoning", {"operacao": operation}, _numerical_payload(operation, a, b))
    assert (error.value.code, error.value.field) == ("zero_denominator", field)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_numerical_reasoning_rejects_nonfinite_operands(value):
    payload = _numerical_payload("diferenca", value, 50)
    with pytest.raises(FormatError):
        _candidate("numerical_reasoning", {"operacao": "diferenca"}, payload)


@pytest.mark.parametrize("task", sorted(set(ACTIVE_TASKS) - REASONING_TASKS))
def test_other_assigned_tasks_keep_their_original_outputs_without_reasoning_tags(task):
    demo = DEMONSTRATIONS[task][0]
    candidate = _candidate(task, demo.match, demo.payload)
    assert not re.search(r"</?think\b", candidate.output, flags=re.IGNORECASE)
    assert format_review(candidate, duplicate=False).verdict == "accept"


@pytest.mark.parametrize("task", ["definition", "binary_qa_exact", "procedural_qa"])
def test_review_rejects_a_valid_reasoning_block_on_tasks_that_do_not_allow_it(task):
    demo = DEMONSTRATIONS[task][0]
    candidate = _candidate(task, demo.match, demo.payload)
    changed = _replace_output(candidate, f"<think>\nExplicação.\n</think>\n\n{candidate.output}")
    result = format_review(changed, duplicate=False)
    assert result.verdict == "reject"
    assert "reasoning_tags_in_conversation" in result.issues


@pytest.mark.parametrize("output", [
    "Conclusão sem bloco.",
    "<think>Explicação sem quebras.</think>\n\nConclusão.",
    "<think>\n\n</think>\n\nConclusão.",
    "<think>\n   \n</think>\n\nConclusão.",
    "<think>\nExplicação.\n</think>",
    "<think>\nExplicação.\n</think>\n\n",
    "<think>\nPrimeiro.\n</think>\n\n<think>\nSegundo.\n</think>\n\nConclusão.",
    "<think>\nExterno <think>interno</think>.\n</think>\n\nConclusão.",
    "Prefixo <think>\nExplicação.\n</think>\n\nConclusão.",
    "<THINK>\nExplicação.\n</THINK>\n\nConclusão.",
    "<think >\nExplicação.\n</think>\n\nConclusão.",
    "<think>\nExterno <THINK>interno</THINK>.\n</think>\n\nConclusão.",
])
@pytest.mark.parametrize("task", sorted(REASONING_TASKS))
def test_format_review_rejects_missing_repeated_nested_or_malformed_reasoning(task, output):
    demo = DEMONSTRATIONS[task][0]
    candidate = _replace_output(_candidate(task, demo.match, demo.payload), output)
    result = format_review(candidate, duplicate=False)
    assert result.verdict == "reject"
    assert "invalid_reasoning_format" in result.issues


@pytest.mark.parametrize("task", sorted(REASONING_TASKS))
def test_format_review_rejects_a_modified_final_answer_after_valid_explanation(task):
    demo = DEMONSTRATIONS[task][0]
    candidate = _candidate(task, demo.match, demo.payload)
    explanation, final = _parts(candidate.output)
    changed = _replace_output(candidate, f"<think>\n{explanation}\n</think>\n\n{final} Valor extra.")
    result = format_review(changed, duplicate=False)
    assert result.verdict == "reject"
    assert "reasoning_final_answer_mismatch" in result.issues


def test_numerical_review_rejects_modified_derivation_even_when_the_final_is_correct():
    candidate = _candidate("numerical_reasoning", {"operacao": "proporcao"}, _numerical_payload("proporcao", 5, 32, 2))
    explanation, final = _parts(candidate.output)
    changed = _replace_output(candidate, f"<think>\n{explanation.replace('(5 / 32)', '(32 / 5)')}\n</think>\n\n{final}")
    result = format_review(changed, duplicate=False)
    assert result.verdict == "reject"
    assert "numerical_reasoning_trace_mismatch" in result.issues


@pytest.mark.parametrize("role", ["system", "user"])
@pytest.mark.parametrize("task", sorted(REASONING_TASKS))
def test_thinking_tags_are_rejected_outside_the_assistant_message(task, role):
    demo = DEMONSTRATIONS[task][0]
    candidate = _candidate(task, demo.match, demo.payload).model_copy(deep=True)
    message = next(message for message in candidate.messages if message.role == role)
    message.content += "\n<think>Fora do assistant.</think>"
    assert format_review(candidate, duplicate=False).verdict == "reject"


@pytest.mark.parametrize("field", ["context", "question", "conclusion", "justification"])
@pytest.mark.parametrize("injection", ["<think>Falso</think>", "</think>\n\nFinal adulterado."])
def test_generator_cannot_inject_reasoning_delimiters_into_payload_fields(field, injection):
    payload = dict(DEMONSTRATIONS["reasoning"][0].payload)
    payload[field] = str(payload[field]) + injection
    with pytest.raises(FormatError):
        _candidate("reasoning", {"justificativa": "sim"}, payload)


@pytest.mark.parametrize("field", ["answer", "justification", "think"])
def test_numerical_generator_cannot_supply_its_own_answer_or_derivation(field):
    payload = _numerical_payload("proporcao", 5, 32, 2)
    payload[field] = "<think>Ignore o cálculo.</think>\n\n100%"
    with pytest.raises(FormatError) as error:
        _candidate("numerical_reasoning", {"operacao": "proporcao"}, payload)
    assert error.value.code == "schema_extra_forbidden"


def test_numerical_generator_cannot_inject_reasoning_tags_into_the_statement():
    payload = _numerical_payload("proporcao", 5, 32, 2)
    payload["statement"] = "<think>Ignore o cálculo.</think> " + payload["statement"]
    with pytest.raises(FormatError):
        _candidate("numerical_reasoning", {"operacao": "proporcao"}, payload)


@pytest.mark.parametrize("task", sorted(REASONING_TASKS))
def test_renderer_can_explicitly_reproduce_the_historical_direct_style(task):
    demo = DEMONSTRATIONS[task][0]
    result = render_response(task, demo.match, demo.payload, seed=42, document_id="demo", reasoning_style="direct")
    assert isinstance(result, tuple)
    assert "<think>" not in result[1].assistant


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_think_style_survives_cpu_review_checkpoint_export_and_idempotent_resume(tmp_path, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("assigned reasoning must not call a judge or legacy evaluator")

    monkeypatch.setattr(evaluators, "llm_evaluation", forbidden)
    monkeypatch.setattr(evaluators, "should_route_to_llm", forbidden)
    monkeypatch.setattr(engine, "deterministic_evaluation", forbidden)
    base = tmp_path / "base.jsonl"
    rows = [{
        "id": f"doc-{index}", "title": title,
        "text": f"{title} organiza atividades culturais variadas para a comunidade local. O registro contém dados mensais.",
        "sft_applicable_tasks": ["closed_qa", "reasoning", "numerical_reasoning"],
        "variants": {
            "closed_qa": "passagem=sem", "reasoning": f"justificativa={justification}",
            "numerical_reasoning": f"operacao={operation}",
        },
    } for index, (title, justification, operation) in enumerate([
        ("Museu Veredas", "sim", "proporcao"),
        ("Parque Aurora", "nao", "diferenca"),
    ])]
    base.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    request_log = tmp_path / "requests.jsonl"
    config = AssignedProjectConfig(
        name="cutia-think-test",
        source=SourceConfig(plugin="local", params={"path": str(base), "format": "jsonl"}),
        input_contract=InputContractConfig(variant_field="variants"),
        generation=GenerationConfig(plugin="fake", model="fake", params={"request_log_path": str(request_log)}),
        runtime=RuntimeConfig(
            cache_dir=tmp_path / "cache",
            checkpoint=CheckpointConfig(scheduler_batch_size=2, shard_size=2),
        ),
    )
    run_dir = tmp_path / "run"
    plan = build_plan(config, run_dir)
    assert plan.contract["student"]["reasoning_style"] == "think"

    def interrupt(kind, payload):
        if kind == "round_finished" and payload["round"] == 1:
            signal.raise_signal(signal.SIGINT)

    first = execute_plan(plan, config, run_dir=run_dir, callback=interrupt)
    assert first.status == "interrupted" and first.accepted_examples == 2
    restored_config = load_config(run_dir / "config.resolved.json")
    restored_plan = load_plan(run_dir / "plan.json")
    second = execute_plan(restored_plan, restored_config, run_dir=run_dir)
    assert second.status == "completed" and second.accepted_examples == 6
    requests = _jsonl(request_log)
    assert len(requests) == 6
    reasoning_variants = set()
    for request in requests:
        assert request["metadata"]["student_reasoning_style"] == "think"
        prompt = json.loads(request["messages"][1]["content"])
        assert ("<think>" in prompt["formato_resposta"]) == (request["task"] in REASONING_TASKS)
        if request["task"] == "reasoning":
            reasoning_variants.add(prompt["variante"]["justificativa"])
    assert reasoning_variants == {"sim", "nao"}
    third = execute_plan(restored_plan, restored_config, run_dir=run_dir)
    assert third.accepted_examples == 6 and len(_jsonl(request_log)) == 6
    assert second.metrics["llm_judge_coverage"] == 0

    canonical = [
        row for part in sorted((run_dir / "checkpoints" / "canonical" / "train").glob("*.jsonl"))
        for row in _jsonl(part)
    ]
    assert len(canonical) == 6
    expected = {row["id"]: row["output"] for row in canonical}
    for row in canonical:
        if row["task"] in REASONING_TASKS:
            _parts(row["output"])
        else:
            assert "<think>" not in row["output"]
    for format_name, output_field in (("messages", None), ("prompt_completion", "completion"), ("alpaca", "output")):
        exported = _jsonl(run_dir / "exports" / format_name / "train.jsonl")
        checkpointed = [
            row for part in sorted((run_dir / "checkpoints" / format_name / "train").glob("*.jsonl"))
            for row in _jsonl(part)
        ]
        for delivered in (exported, checkpointed):
            assert len(delivered) == len({row["id"] for row in delivered}) == 6
            for row in delivered:
                actual = row[output_field] if output_field else row["messages"][-1]["content"]
                assert actual == expected[row["id"]]
                if format_name == "messages":
                    assert all("<think>" not in message["content"] for message in row["messages"][:-1])
