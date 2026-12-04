from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random
import subprocess

import pytest

from model_eval_blind import core, replay_provenance
from model_eval_blind.tests.test_core import _fixture


def _checks(example: dict, task: str, contract: dict) -> dict:
    return {check["name"]: check["status"] for check in core.replay_checks(example, task, contract)}


def _example(instruction: str, output: str) -> dict:
    return {"instrucao": instruction, "entrada": "", "saida": output}


@pytest.mark.parametrize("task,contract,output,expected", [
    ("binary_qa_exact", {"allowed_outputs": ["Sim", "Não"], "expected_outputs": ["Sim"]}, "Sim", "aprovado"),
    ("binary_qa_exact", {"allowed_outputs": ["Sim", "Não"], "expected_outputs": ["Sim"]}, "Não", "reprovado"),
    ("textual_entailment", {"allowed_outputs": ["Implicação", "Contradição", "Nenhuma"], "expected_outputs": ["Contradição", "Nenhuma"]}, "Nenhuma", "aprovado"),
    ("fact_checking", {"expected_prefixes": ["Falsa. "]}, "Falsa. O texto diz outra data.", "aprovado"),
    ("fact_checking", {"expected_prefixes": ["Falsa. "]}, "Verdadeira. O texto confirma.", "reprovado"),
])
def test_variant_labels_are_checked_against_the_replayed_contract(task, contract, output, expected):
    assert _checks(_example("Pergunta sobre o texto.", output), task, contract)["rotulo_da_variante"] == expected


def test_choices_check_arity_and_letter_style_but_leave_correctness_unverifiable():
    instruction = "Qual alternativa?\n\nA) um\nB) dois\nC) três\nD) quatro\n\nResponda apenas com a letra da alternativa correta, seguida de ponto."
    contract = {"choice_arity": [4, 4], "answer_style": "letra_ponto", "allowed_outputs": ["A.", "B.", "C.", "D."]}
    checks = _checks(_example(instruction, "C."), "multiple_choice_exact", contract)
    assert checks["alternativas"] == "aprovado"
    assert checks["gabarito_alternativas"] == "nao_verificavel"
    five = {"choice_arity": [5, 5], "answer_style": "letra_ponto", "allowed_outputs": ["A.", "B.", "C.", "D.", "E."]}
    assert _checks(_example(instruction, "C."), "multiple_choice_exact", five)["alternativas"] == "reprovado"
    assert _checks(_example(instruction, "C"), "multiple_choice_exact", contract)["valor_permitido"] == "reprovado"


def test_format_rules_from_the_variant():
    assert _checks(_example("Texto.", " ".join(["palavra"] * 51)), "summarization", {"word_limit": 50})["limite_palavras"] == "reprovado"
    assert _checks(_example("Texto.", "Primeira frase. Segunda frase."), "rewrite", {"sentence_count": 2})["numero_de_frases"] == "aprovado"
    assert _checks(_example("Texto.", "Uma só frase."), "rewrite", {"sentence_count": 2})["numero_de_frases"] == "reprovado"
    assert _checks(_example("Texto.", "nome = Ana; idade = 30"), "information_extraction", {"output_format": "pares"})["formato_extracao"] == "aprovado"
    assert _checks(_example("Texto.", '{"nome": "Ana"}'), "information_extraction", {"output_format": "objeto_json"})["formato_extracao"] == "aprovado"
    assert _checks(_example("Texto.", "nome = Ana"), "information_extraction", {"output_format": "objeto_json"})["formato_extracao"] == "reprovado"
    passage = "A ponte foi inaugurada em 1974.\n\nQuando a ponte foi inaugurada? Responda apenas com o trecho."
    assert _checks(_example(passage, "em 1974"), "extractive_qa", {"literal_answer": True})["trecho_literal"] == "aprovado"
    assert _checks(_example(passage, "1975"), "extractive_qa", {"literal_answer": True})["trecho_literal"] == "reprovado"
    numeric = _checks(_example("Dados.", "12,5"), "numerical_reasoning", {"percent_result": True})
    assert numeric["unidade_resultado"] == "reprovado" and numeric["calculo"] == "nao_verificavel"
    categories = "Item.\n\nClassifique. Categorias: rio; lago; mar. Responda apenas com a categoria."
    assert _checks(_example(categories, "lago"), "classification", {})["valor_permitido"] == "aprovado"
    assert _checks(_example(categories, "oceano"), "classification", {})["valor_permitido"] == "reprovado"
    assert _checks(_example("<think>x</think> Texto.", "Sim"), "binary_qa_exact", {"allowed_outputs": ["Sim", "Não"]})["formato_raciocinio"] == "reprovado"


def _replay_provenance(provenance: list[dict]) -> list[dict]:
    rows = []
    for row in provenance:
        rows.append({
            **{field: row[field] for field in ("braco", "candidate_id", "document_id", "task", "variant", "difficulty", "task_instructions", "response_format")},
            "task_contract": {"source": "replay", "variant_key": "padrao", "reasoning_style": "direct", "reasoning_expected": False},
            "original_payload": None, "rendered_example": None,
            "provenance_revision": "replay:sft_dataset_creator@test", "provenance_kind": "replay",
        })
    return rows


def test_prepare_accepts_a_verified_replay_and_records_its_kind(tmp_path):
    _, _, provenance, provenance_path, key_path = _fixture(tmp_path)
    core.write_jsonl(provenance_path, _replay_provenance(provenance))
    candidates, manifest = core.prepare_dataset(tmp_path, provenance_path, key_path)
    assert manifest["provenance_kind"] == "replay"
    assert all(any(check["name"] == "formato_raciocinio" for check in row["checks"]) for row in candidates)
    assert all("original_payload" not in row for row in candidates)


@pytest.mark.parametrize("corruption", ["claims-payload", "claims-archive", "not-replay-contract", "mixed-kinds", "unknown-kind", "extra-field"])
def test_replay_rows_cannot_pretend_to_be_original_records(tmp_path, corruption):
    _, _, provenance, provenance_path, key_path = _fixture(tmp_path)
    rows = _replay_provenance(provenance)
    if corruption == "claims-payload":
        rows[0]["original_payload"] = {"options": []}
    elif corruption == "claims-archive":
        rows[0]["rendered_example"] = {"instrucao": "x", "entrada": "", "saida": "y"}
    elif corruption == "not-replay-contract":
        rows[0]["task_contract"] = {"allowed_outputs": []}
    elif corruption == "mixed-kinds":
        rows[0] = deepcopy(provenance[0])
    elif corruption == "unknown-kind":
        rows[0]["provenance_kind"] = "guess"
    else:
        rows[0]["model_id"] = "generator-0"
    core.write_jsonl(provenance_path, rows)
    with pytest.raises(core.InputError):
        core.prepare_dataset(tmp_path, provenance_path, key_path)


def _replay_output(key_rows: list[dict], items: list[dict]) -> dict:
    tasks = {item["item"]: item["tarefa"] for item in items}
    slots = {}
    for row in key_rows:
        slot = row["candidate_id"].rsplit("-a", 1)[0]
        slots[slot] = {
            "document_id": row["document_id"], "task": tasks[row["id_item"]], "difficulty": "medium",
            "variant": {}, "variant_key": "padrao", "task_instructions": "Tarefa.", "response_format": "texto",
            "derived_contract": {"reasoning_expected": False},
        }
    return {
        "planned_pairs": replay_provenance.REPLAY_SPEC["expected_pairs"],
        "shard_rows": replay_provenance.REPLAY_SPEC["expected_shard_rows"],
        "selected_rows": list(range(replay_provenance.REPLAY_SPEC["selection_size"])),
        "style": "direct", "slots": slots,
    }


def _slot_fixture(tmp_path):
    items, key_rows, _, _, _ = _fixture(tmp_path)
    for row in key_rows:
        row["candidate_id"] = f"slot-{int(row['id_item'][-3:]):08d}-a{1 + int(row['braco'][-1]) % 2}"
    csv_rows = [{"id_saida_cega": row["id_saida_cega"], "dificuldade": "medium"} for row in key_rows]
    return items, key_rows, csv_rows


def test_build_rows_joins_by_slot_and_verifies_document_task_and_difficulty(tmp_path):
    items, key_rows, csv_rows = _slot_fixture(tmp_path)
    rows, summary = replay_provenance.build_rows(_replay_output(key_rows, items), key_rows, items, csv_rows, "replay:test")
    assert summary["provenance_rows"] == len(key_rows) == 14
    assert summary["matched_slots"] == 2
    assert {(row["braco"], row["candidate_id"]) for row in rows} == {(row["braco"], row["candidate_id"]) for row in key_rows}
    assert all(row["provenance_kind"] == "replay" and row["original_payload"] is None for row in rows)


@pytest.mark.parametrize("corruption", ["pairs", "difficulty", "document", "task", "missing-slot", "style"])
def test_build_rows_rejects_a_replay_that_diverges_from_the_sample(tmp_path, corruption):
    items, key_rows, csv_rows = _slot_fixture(tmp_path)
    replay = _replay_output(key_rows, items)
    first = sorted(replay["slots"])[0]
    if corruption == "pairs":
        replay["planned_pairs"] -= 1
    elif corruption == "difficulty":
        replay["slots"][first]["difficulty"] = "hard"
    elif corruption == "document":
        replay["slots"][first]["document_id"] = "another-document"
    elif corruption == "task":
        replay["slots"][first]["task"] = "another-task"
    elif corruption == "missing-slot":
        del replay["slots"][first]
    else:
        replay["style"] = "think"
    with pytest.raises(core.InputError):
        replay_provenance.build_rows(replay, key_rows, items, csv_rows, "replay:test")


def _pinned_code_available() -> bool:
    revision = replay_provenance.REPLAY_SPEC["code_revision"]
    result = subprocess.run(
        ["git", "-C", str(core.ROOT.parent), "cat-file", "-e", f"{revision}^{{commit}}"],
        capture_output=True,
    )
    return result.returncode == 0


@pytest.mark.skipif(not _pinned_code_available(), reason="revisão histórica do gerador ausente deste clone")
def test_worker_replays_the_plan_with_the_pinned_generator(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("pydantic")
    code_dir = replay_provenance.export_generator_code(core.ROOT.parent, tmp_path)
    assert (code_dir / "sft_dataset_creator" / "assigned" / "catalog.py").is_file()
    # Re-exporting reuses the verified tree instead of overwriting it.
    assert replay_provenance.export_generator_code(core.ROOT.parent, tmp_path) == code_dir
    task_sets = [
        ["definition", "binary_qa_exact", "multiple_choice_exact"],
        ["textual_entailment", "summarization"],
        ["numerical_reasoning", "fact_verification_exact", "reasoning"],
        ["closed_qa"], ["semantic_similarity", "rewrite"], ["fact_checking", "information_extraction"],
    ]
    table = pa.table({
        "id": [f"doc-{index}" for index in range(6)],
        "title": [f"Título {index}" for index in range(6)],
        "sft_applicable_tasks": task_sets,
    })
    shard = tmp_path / "shard.parquet"
    pq.write_table(table, shard)
    order = list(range(6))
    random.Random(7).shuffle(order)
    expected_pairs = sum(len(task_sets[index]) for index in order[:4])
    output = tmp_path / "replay.json"
    (tmp_path / "tasks.json").write_text(json.dumps(replay_provenance.REPLAY_SPEC["task_ids"]))
    (tmp_path / "slots.json").write_text(json.dumps(["slot-00000001", "slot-00000002"]))
    command = [
        __import__("sys").executable, "-I", str(Path(replay_provenance.__file__).with_name("replay_worker.py")),
        "--code-dir", str(code_dir), "--shard", str(shard), "--selection-seed", "7", "--selection-size", "4",
        "--plan-seed", "42", "--style", "direct", "--task-ids", str(tmp_path / "tasks.json"),
        "--slots", str(tmp_path / "slots.json"), "--output", str(output),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr[-2000:]
    result = json.loads(output.read_text())
    assert result["planned_pairs"] == expected_pairs
    assert result["selected_rows"] == order[:4]
    assert set(result["slots"]) == {"slot-00000001", "slot-00000002"}
    first = result["slots"]["slot-00000001"]
    assert first["document_id"] == f"doc-{order[0]}"
    assert first["difficulty"] in {"easy", "medium", "hard"}
    assert first["task_instructions"].startswith(f"Tarefa {first['task']} (catálogo")
    assert "<think>" not in result["generator_system_prompt"] or "Não use tags de pensamento" in result["generator_system_prompt"]
