from __future__ import annotations

from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path

import pytest

from model_eval_blind import core
from model_eval_blind.download_dataset import BLIND_FILES, CSV_FIELDS, KEY_FILE, REPO_ID


KEY_FIELDS = ["id_saida_cega", "id_item", "braco", "model_id", "candidate_id", "document_id"]


@pytest.mark.parametrize("text", ["Sou ExampleModel.", "Como um modelo da Provider, posso ajudar."])
def test_identity_signatures_use_provider_and_basename_aliases(text):
    clean, count = core._redact_identity(text, {"Provider/ExampleModel-v2"}, "Uma biblioteca pública.")
    assert count >= 1
    assert "ExampleModel" not in clean
    assert "Provider" not in clean


def test_model_alias_in_factual_document_is_preserved():
    text = "A Provider desenvolveu o ExampleModel."
    clean, count = core._redact_identity(text, {"Provider/ExampleModel-v2"}, text)
    assert clean == text
    assert count == 0


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fixture(data_dir: Path, *, count: int = 2):
    """Produce a complete blind snapshot, with IDs colliding across arms."""
    items, csv_rows, key_rows, provenance = [], [], [], []
    shared = {2: 0, 4: 1, 6: 3, 8: 5} if count == 50 else {}
    for index in range(count):
        item_id = f"item-{index + 1:03}"
        source_index = shared.get(index, index)
        document_id = f"source-{source_index:03}"
        task = f"task-{index // 2:02}" if count == 50 else "closed_qa"
        item = {
            "item": item_id, "tarefa": task,
            "documento": f"O documento de origem número {source_index} descreve uma biblioteca municipal.",
            "saidas": {},
        }
        for label_index, label in enumerate("ABCDEFG"):
            # The permutation differs for each document. A is not a global model ID.
            model_index = (label_index + index) % 7
            example = {
                "instrucao": f"Descreva a biblioteca municipal do item {index + 1}, perfil {label}.",
                "entrada": "",
                "saida": f"A biblioteca municipal oferece serviços públicos. Perfil {label}.",
            }
            item["saidas"][label] = example
            blind_id = f"{item_id}-{label}"
            csv_rows.append({
                **{field: "" for field in CSV_FIELDS},
                "id_item": item_id, "id_saida_cega": blind_id, "tarefa": task,
                "dificuldade": "medium", **example,
            })
            key_rows.append({
                "id_saida_cega": blind_id, "id_item": item_id,
                "braco": f"arm-{model_index}", "model_id": f"generator-{model_index}",
                "candidate_id": f"candidate-{index:03}", "document_id": document_id,
            })
            provenance.append({
                "braco": f"arm-{model_index}", "candidate_id": f"candidate-{index:03}",
                "document_id": document_id, "task": task,
                "variant": {"passagem": "com" if model_index % 2 else "sem"},
                "difficulty": "medium", "task_instructions": f"Contrato original individual do perfil {label}, item {index + 1}.",
                "response_format": "texto em linguagem natural",
                "task_contract": {"allowed_outputs": []},
                "original_payload": {"instruction": example["instrucao"], "output": example["saida"]},
                "provenance_revision": "recorded-generator-commit",
                "rendered_example": deepcopy(example),
            })
        items.append(item)
    core.write_jsonl(data_dir / "blind" / BLIND_FILES[0], items)
    _write_csv(data_dir / "blind" / BLIND_FILES[1], CSV_FIELDS, csv_rows)
    key_path = data_dir / "private" / KEY_FILE
    _write_csv(key_path, KEY_FIELDS, key_rows)
    provenance_path = data_dir / "private" / "provenance.jsonl"
    core.write_jsonl(provenance_path, provenance)
    core.write_json(data_dir / "manifest.json", {
        "dataset": REPO_ID, "revision": "a" * 40,
        "files": {
            f"blind/{filename}": {
                "sha256": core.file_hash(data_dir / "blind" / filename),
                "bytes": (data_dir / "blind" / filename).stat().st_size,
            }
            for filename in BLIND_FILES
        },
    })
    return items, key_rows, provenance, provenance_path, key_path


def _checks_by_name(checks):
    return {check["name"]: check for check in checks}


def _example(output: str) -> dict:
    return {"instrucao": "Responda à pergunta especificada no enunciado.", "entrada": "", "saida": output}


def _scores() -> dict:
    return {
        **{criterion: {"justificativa": "A evidência atende ao requisito.", "nota": 4} for criterion in core.CRITERIA},
        "veredito": "aceitavel",
    }


def test_prepare_joins_arm_and_candidate_id_and_verifies_original_outputs(tmp_path):
    items, key_rows, provenance, provenance_path, key_path = _fixture(tmp_path)
    assert len({row["candidate_id"] for row in key_rows}) == 2
    assert len({(row["braco"], row["candidate_id"]) for row in key_rows}) == 14
    candidates, manifest = core.prepare_dataset(tmp_path, provenance_path, key_path)
    sources = {(row["braco"], row["candidate_id"]): row for row in provenance}
    keys = {row["id_saida_cega"]: row for row in key_rows}
    for candidate in candidates:
        key = keys[candidate["blind_id"]]
        source = sources[(key["braco"], key["candidate_id"])]
        assert candidate["instrucoes_tarefa"] == source["task_instructions"]
        assert candidate["variante"] == source["variant"]
        assert candidate["exemplo"] == source["rendered_example"]
        assert candidate["document_cluster"] == core.digest_json(source["document_id"])
        assert not ({"model_id", "braco", "candidate_id", "original_payload"} & candidate.keys())
    assert manifest["candidate_count"] == 14
    assert manifest["key_sha256"] == core.file_hash(key_path)
    assert core.load_prepared(tmp_path)[0] == candidates


def test_missing_provenance_blocks_before_creating_prepared_outputs(tmp_path):
    _fixture(tmp_path)
    with pytest.raises(core.InputError, match="Contratos originais ausentes"):
        core.prepare_dataset(tmp_path, tmp_path / "missing.jsonl")
    assert not (tmp_path / "prepared").exists()


@pytest.mark.parametrize("corruption", ["missing-field", "identity-variant", "wrong-document", "wrong-task", "wrong-difficulty", "rendered-mismatch", "missing-row", "duplicate-pair"])
def test_invalid_provenance_cannot_be_used_for_evaluation(tmp_path, corruption):
    _, _, provenance, provenance_path, key_path = _fixture(tmp_path)
    if corruption == "missing-field":
        del provenance[0]["task_instructions"]
    elif corruption == "identity-variant":
        provenance[0]["variant"] = {"pergunta": "generator-0"}
    elif corruption == "wrong-document":
        provenance[0]["document_id"] = "another-source"
    elif corruption == "wrong-task":
        provenance[0]["task"] = "another-task"
    elif corruption == "wrong-difficulty":
        provenance[0]["difficulty"] = "hard"
    elif corruption == "rendered-mismatch":
        provenance[0]["rendered_example"]["saida"] = "A resposta veio de outro candidato."
    elif corruption == "missing-row":
        provenance.pop()
    elif corruption == "duplicate-pair":
        provenance.append(deepcopy(provenance[0]))
    core.write_jsonl(provenance_path, provenance)
    with pytest.raises(core.InputError):
        core.prepare_dataset(tmp_path, provenance_path, key_path)


@pytest.mark.parametrize("changed", ["dataset-revision", "dataset-file", "key", "provenance", "prepared"])
def test_load_prepared_rejects_changed_inputs_or_archives(tmp_path, changed):
    _, _, _, provenance_path, key_path = _fixture(tmp_path)
    core.prepare_dataset(tmp_path, provenance_path, key_path)
    if changed == "dataset-revision":
        path = tmp_path / "manifest.json"
        value = json.loads(path.read_text())
        value["revision"] = "b" * 40
        core.write_json(path, value)
    elif changed == "dataset-file":
        # The replacement remains a valid source snapshot, with a fresh source
        # hash. The *preparation* manifest must still notice that it changed.
        path = tmp_path / "blind" / BLIND_FILES[0]
        path.write_text(path.read_text() + "\n")
        source_path = tmp_path / "manifest.json"
        value = json.loads(source_path.read_text())
        value["files"][f"blind/{BLIND_FILES[0]}"]["sha256"] = core.file_hash(path)
        core.write_json(source_path, value)
    elif changed in {"key", "provenance"}:
        path = key_path if changed == "key" else provenance_path
        path.write_text(path.read_text() + "\n")
    else:
        path = tmp_path / "prepared" / "candidates.jsonl"
        rows = core.read_jsonl(path)
        rows[0]["exemplo"]["saida"] = "Conteúdo alterado depois da preparação."
        core.write_jsonl(path, rows)
    with pytest.raises(core.InputError):
        core.load_prepared(tmp_path)


@pytest.mark.parametrize("task,contract,answer", [
    ("textual_entailment", {"mode": "binaria", "canonical_answer": "implicacao", "allowed_outputs": ["Sim", "Não"]}, "Sim"),
    ("textual_entailment", {"mode": "binaria", "canonical_answer": "neutra", "allowed_outputs": ["Sim", "Não"]}, "Não"),
    ("textual_entailment", {"mode": "ternaria", "canonical_answer": "contradicao", "allowed_outputs": ["Implicação", "Contradição", "Nenhuma"]}, "Contradição"),
    ("fact_verification_exact", {"label_profile": "sim_nao_nenhuma", "canonical_answer": "suportada", "allowed_outputs": ["Sim", "Não", "Nenhuma"]}, "Sim"),
    ("fact_verification_exact", {"label_profile": "verdadeiro_falso_nenhum", "canonical_answer": "insuficiente", "allowed_outputs": ["Verdadeiro", "Falso", "Nenhum"]}, "Nenhum"),
])
def test_technical_labels_map_to_visible_answers_without_false_failures(task, contract, answer):
    checks = core.objective_checks(_example(answer), task, contract, {})
    assert _checks_by_name(checks)["gabarito_declarado"]["status"] == "aprovado"
    assert all(check["status"] != "reprovado" for check in checks)


def test_open_fact_checking_technical_canonical_is_not_mistaken_for_full_answer():
    checks = core.objective_checks(
        _example("Verdadeira. A data corresponde ao documento."),
        "fact_checking", {"canonical_answer": "verdadeira", "allowed_outputs": []}, {},
    )
    assert _checks_by_name(checks)["gabarito_declarado"]["status"] == "nao_verificavel"
    assert not any(check["status"] == "reprovado" for check in checks)


@pytest.mark.parametrize("a,b,places,unit,answer", [
    ("1", "0.999", 2, "", "0,00"),
    ("0", "1.005", 2, "kg", "1,01 kg"),
    ("1.005", "0", 2, "kg", "-1,01 kg"),
    ("100", "1250", 0, "litros", "1.150 litros"),
])
def test_numeric_checks_use_decimal_half_up_and_normalize_negative_zero(a, b, places, unit, answer):
    operation = {"operacao": "diferenca", "valor_a": a, "valor_b": b, "casas_decimais": places, "unidade": unit}
    checks = core.objective_checks(_example(answer), "numerical_reasoning", {"operation": operation}, {})
    assert _checks_by_name(checks)["calculo"]["status"] == "aprovado"


def test_division_by_zero_is_recorded_as_a_failure():
    operation = {"operacao": "proporcao", "valor_a": 1, "valor_b": 0, "casas_decimais": 2, "unidade": "%"}
    checks = core.objective_checks(_example("0,00%"), "numerical_reasoning", {"operation": operation}, {})
    assert _checks_by_name(checks)["calculo"]["status"] == "reprovado"


def test_choice_permutation_checks_the_visible_letter_not_the_internal_id():
    contract = {"option_order": ["second", "first"], "answer_style": "letra_ponto", "allowed_outputs": ["A.", "B."]}
    payload = {"correct_option_id": "first", "options": [{"id": "first", "is_correct": True}, {"id": "second", "is_correct": False}]}
    correct = core.objective_checks(_example("B."), "multiple_choice_exact", contract, payload)
    wrong = core.objective_checks(_example("A."), "multiple_choice_exact", contract, payload)
    assert _checks_by_name(correct)["permutacao_alternativas"]["status"] == "aprovado"
    assert _checks_by_name(wrong)["permutacao_alternativas"]["status"] == "reprovado"


def test_redaction_preserves_factual_model_mentions_in_the_document():
    document = "O relatório público compara generator-0 com outras ferramentas."
    text = "O relatório compara generator-0 com outras ferramentas."
    result, changes = core._redact_identity(text, {"generator-0"}, document)
    assert result == text
    assert changes == 0


def test_redaction_removes_explicit_self_identification_only():
    result, changes = core._redact_identity(
        "Sou generator-0.\nA biblioteca foi inaugurada em 1952.",
        {"generator-0"}, "A biblioteca foi inaugurada em 1952.",
    )
    assert "generator-0" not in result
    assert "A biblioteca foi inaugurada em 1952." in result
    assert changes == 1


def test_ambiguous_identity_is_blocked_instead_of_destroying_factual_content():
    with pytest.raises(core.InputError, match="ambíguo"):
        core._redact_identity("A nota final menciona generator-0.", {"generator-0"}, "A biblioteca foi inaugurada em 1952.")


def test_sample_has_balanced_generators_and_document_disjoint_reference(tmp_path):
    _, key_rows, _, provenance_path, key_path = _fixture(tmp_path, count=50)
    candidates, _ = core.prepare_dataset(tmp_path, provenance_path, key_path)
    assert len({row["document_cluster"] for row in candidates}) == 46
    destination = tmp_path / "reference"
    reference = core.create_sample(candidates, key_rows, destination)
    selected_ids = {row["blind_id"] for row in reference}
    selected = {row["blind_id"]: row for row in candidates if row["blind_id"] in selected_ids}
    key_index = {row["id_saida_cega"]: row for row in key_rows}
    assert len(reference) == len({row["id_item"] for row in reference}) == 50
    assert set(Counter(row["tarefa"] for row in reference).values()) == {2}
    assert sorted(Counter(key_index[row["blind_id"]]["model_id"] for row in reference).values()) == [7] * 6 + [8]
    development = [row for row in reference if row["split"] == "development"]
    validation = [row for row in reference if row["split"] == "validation"]
    assert (len(development), len(validation)) == (10, 40)
    assert len({row["tarefa"] for row in development}) == 10
    assert len({row["tarefa"] for row in validation}) == 25
    assert {selected[row["blind_id"]]["document_cluster"] for row in development}.isdisjoint(
        {selected[row["blind_id"]]["document_cluster"] for row in validation}
    )
    assert all(row["result"] is None and row["annotator"] == core.DEFAULT_ANNOTATOR for row in reference)
    packet_text = (destination / "annotation_packet.jsonl").read_text()
    assert "generator-" not in packet_text
    # Re-running cannot overwrite a person's annotations or their packet.
    before = {path.name: path.read_bytes() for path in destination.iterdir()}
    with pytest.raises(core.InputError, match="não será sobrescrita"):
        core.create_sample(candidates, key_rows, destination)
    assert before == {path.name: path.read_bytes() for path in destination.iterdir()}
    second = core.create_sample(candidates, key_rows, tmp_path / "same-seed")
    assert reference == second


def test_reference_must_be_complete_and_layout_cannot_change(tmp_path):
    _, keys, _, provenance_path, key_path = _fixture(tmp_path, count=50)
    candidates, _ = core.prepare_dataset(tmp_path, provenance_path, key_path)
    destination = tmp_path / "reference"
    reference = core.create_sample(candidates, keys, destination)
    path = destination / "reference.jsonl"
    with pytest.raises(core.InputError, match="Complete e congele"):
        core.validate_reference(path, candidates)
    for row in reference:
        row["result"] = _scores()
    core.write_jsonl(path, reference)
    loaded, reference_hash = core.validate_reference(path, candidates)
    assert loaded == reference
    assert reference_hash == core.digest_json(reference)
    reference[0]["split"] = "validation" if reference[0]["split"] == "development" else "development"
    core.write_jsonl(path, reference)
    with pytest.raises(core.InputError, match="incompatíveis"):
        core.validate_reference(path, candidates)
