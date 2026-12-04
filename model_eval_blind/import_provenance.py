"""Import recorded generation contracts from the original SQLite runs.

The private index is ``{"runs": [{"braco": "arm-0", "database":
"relative/run.db", "revision": "<immutable generation revision>"}]}``.
Relative database paths resolve against the index directory. Keep source
document shards next to their run database when generator context was truncated.
This adapter never rebuilds a request from the current generation code.
"""

from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import sqlite3
from typing import Any

from .core import InputError, PROVENANCE_FIELDS, file_hash, load_key, write_jsonl


def _object(value: Any, description: str) -> dict:
    try:
        result = json.loads(value) if isinstance(value, str) else value
    except (ValueError, TypeError) as error:
        raise InputError(f"{description} ausente ou inválido na run original.") from error
    if not isinstance(result, dict) or not result:
        raise InputError(f"{description} ausente ou inválido na run original.")
    return result


def _variant_key(variant: dict) -> str:
    return ";".join(f"{key}={variant[key]}" for key in sorted(variant)) or "padrao"


def _same_variant(recorded: Any, variant: dict) -> bool:
    if isinstance(recorded, dict):
        return recorded == variant
    if not isinstance(recorded, str):
        return False
    try:
        decoded = json.loads(recorded)
    except ValueError:
        return recorded == _variant_key(variant)
    return decoded == variant if isinstance(decoded, dict) else recorded == _variant_key(variant)


def _request_payload(request: dict) -> dict:
    messages = request.get("messages")
    if not isinstance(messages, list):
        raise InputError("request_json não preserva as mensagens originais.")
    payloads = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        try:
            payload = json.loads(message.get("content", ""))
        except (ValueError, TypeError):
            continue
        if isinstance(payload, dict) and {"task", "variante", "dificuldade", "instrucoes", "formato_resposta"}.issubset(payload):
            payloads.append(payload)
    if len(payloads) != 1:
        raise InputError("Falta uma mensagem original inequívoca com variante, instruções e formato.")
    return payloads[0]


def _fingerprint(database: Path) -> dict:
    wal = Path(str(database) + "-wal")
    return {"database_sha256": file_hash(database), "wal_sha256": file_hash(wal) if wal.is_file() else None}


def _verify_document(connection: sqlite3.Connection, database: Path, document_id: str,
                     expected: str, payload: dict) -> None:
    # A saved request containing the complete blind document directly proves
    # which text was supplied, without requiring a separate source shard.
    if payload.get("source_excerpt") == expected:
        return
    try:
        rows = connection.execute(
            "SELECT shard_path, byte_offset, byte_length FROM documents WHERE id = ?", (document_id,),
        ).fetchall()
        if len(rows) != 1:
            raise InputError("Falta o documento original para conferir um contexto truncado.")
        location = rows[0]
        path = Path(location["shard_path"])
        if not path.is_absolute():
            path = database.parent / path
        offset, length = location["byte_offset"], location["byte_length"]
        if type(offset) is not int or type(length) is not int or offset < 0 or length <= 0:
            raise InputError("A localização do documento original é inválida.")
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(length)
        document = _object(data.decode("utf-8"), "Documento original")
    except (OSError, UnicodeError, sqlite3.Error, KeyError, TypeError) as error:
        raise InputError("É necessário disponibilizar o shard do documento original quando o contexto foi truncado.") from error
    if document.get("id") != document_id or document.get("text") != expected:
        raise InputError("O texto do documento original difere do documento cego.")


def _import_row(connection: sqlite3.Connection, database: Path, key: dict, item: dict,
                revision: str, fingerprint: dict) -> dict:
    try:
        attempts = connection.execute(
            "SELECT candidate_id, slot_id, document_id, candidate_json, request_json, response_json "
            "FROM attempts WHERE candidate_id = ?", (key["candidate_id"],),
        ).fetchall()
        if len(attempts) != 1:
            raise InputError("Candidato ausente ou ambíguo na run indicada para o braço.")
        attempt = attempts[0]
        slots = connection.execute(
            "SELECT id, document_id, task, difficulty, variant FROM slots WHERE id = ?", (attempt["slot_id"],),
        ).fetchall()
        if len(slots) != 1:
            raise InputError("Slot original ausente ou ambíguo.")
        slot = slots[0]
    except sqlite3.Error as error:
        raise InputError("A base original não contém os registros attempts/slots exigidos pelo adaptador.") from error
    candidate = _object(attempt["candidate_json"], "candidate_json")
    request = _object(attempt["request_json"], "request_json (store_model_io=true)")
    response = _object(attempt["response_json"], "response_json (store_model_io=true)")
    payload = _request_payload(request)
    label = key["id_saida_cega"].removeprefix(item["item"] + "-")
    expected = item["saidas"][label]
    rendered = {"instrucao": candidate.get("instruction"), "entrada": candidate.get("input"), "saida": candidate.get("output")}
    if candidate.get("id") != key["candidate_id"] or rendered != expected:
        raise InputError("O candidato arquivado não corresponde ao conteúdo da saída cega.")
    if candidate.get("model") != key["model_id"]:
        raise InputError("O modelo registrado no candidato original diverge da chave privada.")
    if candidate.get("slot_id") != slot["id"] or request.get("slot_id") != slot["id"]:
        raise InputError("Os registros originais apontam para slots diferentes.")
    if any(value != key["document_id"] for value in (
        attempt["document_id"], slot["document_id"], candidate.get("document_id"), request.get("document_id"),
    )):
        raise InputError("Os identificadores do documento divergem na run original.")
    task, difficulty = item["tarefa"], slot["difficulty"]
    if any(value != task for value in (slot["task"], candidate.get("task"), request.get("task"), payload.get("task"))):
        raise InputError("A tarefa original difere da tarefa cega.")
    if difficulty not in {"easy", "medium", "hard"} or any(
        value != difficulty for value in (candidate.get("difficulty"), request.get("difficulty"), payload.get("dificuldade"))
    ):
        raise InputError("A dificuldade diverge entre os registros originais.")
    variant = payload.get("variante")
    if not isinstance(variant, dict) or any(type(value) not in (str, int) for value in variant.values()):
        raise InputError("A variante original não é um objeto plano válido.")
    metadata = _object(candidate.get("metadata"), "Metadados do candidato")
    contract = _object(metadata.get("task_contract"), "metadata.task_contract")
    for recorded in (slot["variant"], metadata.get("variant"), contract.get("variant")):
        if recorded not in (None, "") and not _same_variant(recorded, variant):
            raise InputError("A variante diverge entre slot, requisição e contrato.")
    if contract.get("task", task) != task:
        raise InputError("O contrato arquivado pertence a outra tarefa.")
    for field in ("instrucoes", "formato_resposta"):
        if not isinstance(payload.get(field), str) or not payload[field].strip():
            raise InputError("Faltam instruções ou formato originais não vazios.")
    source_excerpt = payload.get("source_excerpt")
    if not isinstance(source_excerpt, str) or not source_excerpt:
        raise InputError("A requisição original não preserva o contexto documental.")
    _verify_document(connection, database, key["document_id"], item["documento"], payload)
    original_payload = _object(response.get("payload"), "Payload da resposta original")
    result = {
        "braco": key["braco"], "candidate_id": key["candidate_id"], "document_id": key["document_id"],
        "task": task, "variant": variant, "difficulty": difficulty,
        "task_instructions": payload["instrucoes"], "response_format": payload["formato_resposta"],
        "task_contract": contract, "original_payload": original_payload,
        "provenance_revision": revision + ";sqlite-sha256=" + fingerprint["database_sha256"]
        + (";wal-sha256=" + fingerprint["wal_sha256"] if fingerprint["wal_sha256"] else ""),
        "rendered_example": rendered,
    }
    if set(result) != PROVENANCE_FIELDS:
        raise InputError("O schema de proveniência do adaptador diverge do schema da avaliação.")
    return result


def import_from_runs(index_path: Path, key_path: Path, blind_items: list[dict], destination: Path) -> dict:
    """Import all requested records atomically, or fail without replacing output."""
    try:
        index = json.loads(index_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise InputError("Não foi possível ler o índice privado das runs originais.") from error
    if not isinstance(index, dict) or set(index) != {"runs"} or not isinstance(index["runs"], list) or not index["runs"]:
        raise InputError("O índice deve conter uma lista não vazia runs.")
    key_rows = load_key(key_path, blind_items)
    sources = {}
    for source in index["runs"]:
        if not isinstance(source, dict) or set(source) != {"braco", "database", "revision"} or any(
            not isinstance(value, str) or not value.strip() for value in source.values()
        ):
            raise InputError("Cada run exige braco, database e revision não vazios.")
        arm = source["braco"]
        if arm in sources:
            raise InputError("O índice associa mais de uma run ao mesmo braço.")
        path = Path(source["database"])
        if not path.is_absolute():
            path = index_path.resolve().parent / path
        path = path.resolve()
        if not path.is_file():
            raise InputError("Uma base original indicada pelo índice não está disponível.")
        if source["revision"].casefold() in {"main", "master", "head", "latest"}:
            raise InputError("Informe uma revisão imutável, em vez de uma referência móvel.")
        sources[arm] = {**source, "database": path}
    if set(sources) != {key["braco"] for key in key_rows}:
        raise InputError("O índice de runs deve cobrir exatamente os braços da chave.")
    item_index = {item["item"]: item for item in blind_items}
    results, fingerprints = [], []
    try:
        with ExitStack() as stack:
            connections = {}
            for arm, source in sources.items():
                database = source["database"]
                fingerprint = _fingerprint(database)
                fingerprints.append(fingerprint)
                source["fingerprint"] = fingerprint
                connection = sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)
                stack.callback(connection.close)
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA query_only = ON")
                connections[arm] = connection
            for key in sorted(key_rows, key=lambda row: row["id_saida_cega"]):
                source = sources[key["braco"]]
                results.append(_import_row(
                    connections[key["braco"]], source["database"], key, item_index[key["id_item"]],
                    source["revision"], source["fingerprint"],
                ))
            if any(_fingerprint(source["database"]) != source["fingerprint"] for source in sources.values()):
                raise InputError("Uma base ou seu WAL mudou durante a importação; use um snapshot estável.")
    except (sqlite3.Error, OSError, KeyError, TypeError) as error:
        raise InputError("Não foi possível importar integralmente as runs originais.") from error
    write_jsonl(destination, results)
    return {"rows": len(results), "runs": len(sources), "destination": str(destination.resolve()),
            "sha256": file_hash(destination), "source_fingerprints": fingerprints}
