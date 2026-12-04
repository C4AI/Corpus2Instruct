from __future__ import annotations

from copy import deepcopy
import csv
import json
from pathlib import Path
import sqlite3

import pytest

from model_eval_blind.core import InputError, PROVENANCE_FIELDS, file_hash, read_jsonl
from model_eval_blind.import_provenance import import_from_runs


def _fixture(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    items, keys = [], []
    for index in range(2):
        item_id = f"item-{index:03}"
        item = {"item": item_id, "tarefa": "closed_qa", "documento": f"A biblioteca {index} abriu em 1952.", "saidas": {}}
        for arm, label in enumerate("AB"):
            item["saidas"][label] = {"instrucao": f"Quando a biblioteca {index} abriu? Perfil {arm}.", "entrada": "", "saida": "Em 1952."}
            keys.append({"id_saida_cega": f"{item_id}-{label}", "id_item": item_id, "braco": f"arm-{arm}",
                         "model_id": f"private-generator-{arm}", "candidate_id": f"candidate-{index}", "document_id": f"doc-{index}"})
        items.append(item)
    key_path = root / "key.csv"
    with key_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(keys[0]))
        writer.writeheader()
        writer.writerows(keys)
    index = {"runs": []}
    for arm, label in enumerate("AB"):
        directory = root / f"run-{arm}"
        directory.mkdir()
        database = directory / "run.db"
        connection = sqlite3.connect(database)
        connection.executescript("""
            CREATE TABLE slots (id TEXT, document_id TEXT, task TEXT, difficulty TEXT, variant TEXT);
            CREATE TABLE attempts (candidate_id TEXT, slot_id TEXT, document_id TEXT, candidate_json TEXT, request_json TEXT, response_json TEXT);
            CREATE TABLE documents (id TEXT, shard_path TEXT, byte_offset INTEGER, byte_length INTEGER);
        """)
        for number, item in enumerate(items):
            candidate = {"id": f"candidate-{number}", "slot_id": f"slot-{number}", "document_id": f"doc-{number}",
                         "task": "closed_qa", "difficulty": "medium", "instruction": item["saidas"][label]["instrucao"],
                         "input": "", "output": "Em 1952.", "metadata": {"variant": "passagem=com", "task_contract": {
                             "task": "closed_qa", "variant": "passagem=com", "allowed_outputs": [],
                         }}, "model": f"private-generator-{arm}"}
            payload = {"source_excerpt": item["documento"], "task": "closed_qa", "variante": {"passagem": "com"},
                       "dificuldade": "medium", "instrucoes": f"INSTRUÇÕES ORIGINAIS DO BRAÇO {arm}",
                       "formato_resposta": "texto em linguagem natural"}
            request = {"slot_id": f"slot-{number}", "document_id": f"doc-{number}", "task": "closed_qa", "difficulty": "medium",
                       "messages": [{"role": "system", "content": "Regras da geração original."},
                                    {"role": "user", "content": json.dumps(payload)}]}
            response = {"payload": {"applicable": True, "question": candidate["instruction"], "answer": candidate["output"]}}
            connection.execute("INSERT INTO slots VALUES (?, ?, ?, ?, ?)", (f"slot-{number}", f"doc-{number}", "closed_qa", "medium", "passagem=com"))
            connection.execute("INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?)", (f"candidate-{number}", f"slot-{number}", f"doc-{number}", json.dumps(candidate), json.dumps(request), json.dumps(response)))
            source = json.dumps({"id": f"doc-{number}", "text": item["documento"]}).encode() + b"\n"
            shard = directory / f"source-{number}.jsonl"
            shard.write_bytes(source)
            connection.execute("INSERT INTO documents VALUES (?, ?, ?, ?)", (f"doc-{number}", shard.name, 0, len(source)))
        connection.commit()
        connection.close()
        index["runs"].append({"braco": f"arm-{arm}", "database": f"run-{arm}/run.db", "revision": "a" * 40})
    index_path = root / "runs-index.json"
    index_path.write_text(json.dumps(index))
    return items, key_path, index_path, root / "provenance.jsonl"


def _update(root: Path, field: str, transform):
    connection = sqlite3.connect(root / "run-0/run.db")
    value = connection.execute(f"SELECT {field} FROM attempts WHERE candidate_id='candidate-0'").fetchone()[0]
    result = transform(json.loads(value))
    connection.execute(f"UPDATE attempts SET {field}=? WHERE candidate_id='candidate-0'", (json.dumps(result) if result is not None else None,))
    connection.commit()
    connection.close()


def test_import_uses_branch_and_preserves_recorded_contract_without_mutating_runs(tmp_path, monkeypatch):
    items, key_path, index_path, destination = _fixture(tmp_path / "inputs")
    fingerprints = [file_hash(index_path.parent / f"run-{arm}/run.db") for arm in range(2)]
    monkeypatch.chdir(tmp_path)
    result = import_from_runs(index_path, key_path, items, destination)
    rows = read_jsonl(destination)
    assert result["rows"] == 4 and result["runs"] == 2
    assert result["sha256"] == file_hash(destination)
    assert all(set(row) == PROVENANCE_FIELDS for row in rows)
    assert len({row["candidate_id"] for row in rows}) == 2
    for row in rows:
        arm = row["braco"].split("-")[-1]
        assert row["task_instructions"] == f"INSTRUÇÕES ORIGINAIS DO BRAÇO {arm}"
        assert row["variant"] == {"passagem": "com"}
        assert row["original_payload"]["answer"] == "Em 1952."
        assert "sqlite-sha256=" in row["provenance_revision"]
        assert not {"model", "generator", "model_id"}.intersection(row)
    assert fingerprints == [file_hash(index_path.parent / f"run-{arm}/run.db") for arm in range(2)]


@pytest.mark.parametrize("field", ["request_json", "response_json", "candidate_json"])
def test_missing_recorded_io_fails_without_replacing_existing_sidecar(tmp_path, field):
    items, key_path, index_path, destination = _fixture(tmp_path)
    destination.write_text("previous complete sidecar\n")
    _update(tmp_path, field, lambda value: None)
    with pytest.raises(InputError):
        import_from_runs(index_path, key_path, items, destination)
    assert destination.read_text() == "previous complete sidecar\n"


@pytest.mark.parametrize("change", ["document", "rendered", "slot", "difficulty", "task", "model", "contract", "response-payload", "variant"])
def test_historical_collisions_or_incomplete_contracts_are_rejected(tmp_path, change):
    items, key_path, index_path, destination = _fixture(tmp_path)
    if change in {"document", "rendered", "slot", "difficulty", "task", "model", "contract"}:
        def mutate(value):
            if change == "document": value["document_id"] = "historical-document"
            elif change == "rendered": value["output"] = "Em outra data."
            elif change == "slot": value["slot_id"] = "historical-slot"
            elif change == "difficulty": value["difficulty"] = "hard"
            elif change == "task": value["task"] = "definition"
            elif change == "model": value["model"] = "another-private-generator"
            else: value["metadata"].pop("task_contract")
            return value
        _update(tmp_path, "candidate_json", mutate)
    elif change == "response-payload":
        _update(tmp_path, "response_json", lambda value: {"raw_text": "No structured payload."})
    else:
        def mutate_request(value):
            payload = json.loads(value["messages"][1]["content"])
            payload["variante"] = {"passagem": "sem"}
            value["messages"][1]["content"] = json.dumps(payload)
            return value
        _update(tmp_path, "request_json", mutate_request)
    with pytest.raises(InputError):
        import_from_runs(index_path, key_path, items, destination)
    assert not destination.exists()


def test_truncated_context_requires_and_verifies_original_source_shard(tmp_path):
    items, key_path, index_path, destination = _fixture(tmp_path)
    def truncate(request):
        payload = json.loads(request["messages"][1]["content"])
        payload["source_excerpt"] = payload["source_excerpt"][:12]
        payload["context_truncated"] = True
        request["messages"][1]["content"] = json.dumps(payload)
        return request
    _update(tmp_path, "request_json", truncate)
    import_from_runs(index_path, key_path, items, destination)
    shard = tmp_path / "run-0/source-0.jsonl"
    shard.unlink()
    with pytest.raises(InputError, match="shard"):
        import_from_runs(index_path, key_path, items, destination)
    shard.write_text(json.dumps({"id": "doc-0", "text": "Texto de outra origem."}) + "\n")
    with pytest.raises(InputError, match="texto"):
        import_from_runs(index_path, key_path, items, destination)


def test_duplicate_candidate_rows_are_ambiguous_even_if_contents_agree(tmp_path):
    items, key_path, index_path, destination = _fixture(tmp_path)
    with sqlite3.connect(tmp_path / "run-0/run.db") as connection:
        connection.execute("INSERT INTO attempts SELECT * FROM attempts WHERE candidate_id='candidate-0'")
    with pytest.raises(InputError, match="ambíguo"):
        import_from_runs(index_path, key_path, items, destination)


@pytest.mark.parametrize("change", ["duplicate-arm", "missing-arm", "mutable-revision", "missing-database"])
def test_index_must_identify_one_available_original_run_per_branch(tmp_path, change):
    items, key_path, index_path, destination = _fixture(tmp_path)
    index = json.loads(index_path.read_text())
    if change == "duplicate-arm": index["runs"].append(deepcopy(index["runs"][0]))
    elif change == "missing-arm": index["runs"].pop()
    elif change == "mutable-revision": index["runs"][0]["revision"] = "main"
    else: index["runs"][0]["database"] = "missing/run.db"
    index_path.write_text(json.dumps(index))
    with pytest.raises(InputError):
        import_from_runs(index_path, key_path, items, destination)
    assert not destination.exists()
