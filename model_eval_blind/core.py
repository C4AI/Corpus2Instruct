"""Local inputs, provenance, objective checks and blinded reference sampling."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
import hashlib
import json
import os
from pathlib import Path
import random
import re
from typing import Any

from .download_dataset import BLIND_FILES, KEY_FILE, REPO_ID, inspect_blind_files


CRITERIA = ("fidelidade", "cumprimento", "autocontencao", "correcao", "portugues")
SEED = 20261204
ROOT = Path(__file__).resolve().parent
VARIANT_KEYS = {
    "passagem", "limite_palavras", "formato", "transformacao", "veredito",
    "justificativa", "opcoes", "resposta", "modo", "alvo", "nota", "pergunta",
    "estado", "rotulos", "operacao",
}
VARIANT_VALUES = {
    "passagem": {"sem", "com"}, "limite_palavras": {0, 50, 80},
    "formato": {"pares", "objeto_json"}, "transformacao": {"encurtar", "registro", "duas_frases"},
    "veredito": {"verdadeira", "falsa"}, "justificativa": {"nao", "sim"},
    "opcoes": {4, 5}, "resposta": {"letra", "letra_ponto", "Sim", "Não"},
    "modo": {"binaria", "ternaria"}, "alvo": {"implicacao", "nao_implicacao", "contradicao", "neutra"},
    "nota": {1, 2, 3, 4, 5}, "pergunta": {"causa", "efeito"},
    "estado": {"suportada", "refutada", "insuficiente"},
    "rotulos": {"sim_nao_nenhuma", "verdadeiro_falso_nenhum"},
    "operacao": {"diferenca", "proporcao", "variacao_percentual"},
}
PROVENANCE_FIELDS = {
    "braco", "candidate_id", "document_id", "task", "variant", "difficulty",
    "task_instructions", "response_format", "task_contract", "original_payload",
    "provenance_revision", "rendered_example",
}
# "original": records exported from the generation run.db (payload included).
# "replay": contracts reproduced from the pinned planner and generator code,
# verified against the sample; generator payloads are then unavailable.
PROVENANCE_KINDS = {"original", "replay"}
DEFAULT_ANNOTATOR = "claude-opus-5-5"
# Same sentence split as the pinned generator's ``sentence_count``.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[\"“(]?[A-ZÁÀÂÃÉÊÍÓÔÕÚÜÇ0-9])")


class InputError(ValueError):
    """An actionable local input error whose text contains no credentials."""


def digest_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    try:
        with path.open(encoding="utf-8-sig") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    except (OSError, ValueError) as error:
        raise InputError(f"Não foi possível ler o JSONL: {path.name}.") from error
    if any(not isinstance(row, dict) for row in rows):
        raise InputError(f"O JSONL deve conter objetos: {path.name}.")
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_blind_dataset(data_dir: Path) -> tuple[list[dict], list[dict], dict]:
    try:
        manifest = json.loads((data_dir / "manifest.json").read_text())
    except (OSError, ValueError) as error:
        raise InputError("Falta um manifest.json válido; baixe primeiro o dataset.") from error
    if manifest.get("dataset") != REPO_ID or not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("revision", ""))):
        raise InputError("O manifesto não identifica a revisão esperada do dataset.")
    for filename in BLIND_FILES:
        record = manifest.get("files", {}).get(f"blind/{filename}", {})
        path = data_dir / "blind" / filename
        if not path.is_file() or file_hash(path) != record.get("sha256"):
            raise InputError("Arquivo cego ausente ou alterado em relação ao manifesto.")
    inspect_blind_files(data_dir / "blind")
    items = read_jsonl(data_dir / "blind" / BLIND_FILES[0])
    with (data_dir / "blind" / BLIND_FILES[1]).open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    return items, csv_rows, manifest


def download_key(data_dir: Path, env_file: Path) -> Path:
    """Download only the private index, pinned to the already selected commit."""
    from dotenv import dotenv_values
    from huggingface_hub import hf_hub_download

    _, _, manifest = load_blind_dataset(data_dir)
    token = str(os.environ.get("HF_TOKEN") or dotenv_values(env_file, interpolate=False).get("HF_TOKEN") or "").strip()
    if not token:
        raise InputError("HF_TOKEN é necessário para baixar a chave privada.")
    return Path(hf_hub_download(
        repo_id=REPO_ID, filename=KEY_FILE, repo_type="dataset",
        revision=manifest["revision"], token=token, local_dir=data_dir / "private",
    ))


def load_key(path: Path, items: list[dict]) -> list[dict]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if set(reader.fieldnames or []) != {"id_saida_cega", "id_item", "braco", "model_id", "candidate_id", "document_id"}:
                raise InputError("A chave tem colunas inesperadas.")
            rows = list(reader)
    except OSError as error:
        raise InputError("Falta a chave privada da revisão selecionada.") from error
    expected = {f"{item['item']}-{label}": item["item"] for item in items for label in item["saidas"]}
    seen, composite = set(), set()
    model_items, item_models, source_texts = defaultdict(set), defaultdict(set), defaultdict(set)
    item_index = {item["item"]: item for item in items}
    for row in rows:
        if None in row or any(not isinstance(value, str) or not value.strip() for value in row.values()):
            raise InputError("A chave contém uma linha incompleta.")
        blind_id = row["id_saida_cega"]
        if blind_id in seen or expected.get(blind_id) != row["id_item"]:
            raise InputError("A chave contém identificadores cegos duplicados ou incompatíveis.")
        pair = (row["braco"], row["candidate_id"])
        if pair in composite or row["model_id"] in item_models[row["id_item"]]:
            raise InputError("A chave não associa cada candidato/gerador unicamente ao item.")
        seen.add(blind_id)
        composite.add(pair)
        item_models[row["id_item"]].add(row["model_id"])
        model_items[row["model_id"]].add(row["id_item"])
        source_texts[row["document_id"]].add(digest_json(item_index[row["id_item"]]["documento"]))
    if seen != set(expected) or any(len(hashes) != 1 for hashes in source_texts.values()):
        raise InputError("A chave não cobre os dados ou associa textos incompatíveis ao documento.")
    expected_items = set(item_index)
    if any(ids != expected_items for ids in model_items.values()):
        raise InputError("Os geradores não têm cobertura pareada completa.")
    return rows


def _numeric_answer(operation: dict) -> str:
    with localcontext() as context:
        context.prec = 50
        a, b = Decimal(str(operation["valor_a"])), Decimal(str(operation["valor_b"]))
        places = operation["casas_decimais"]
        if isinstance(places, bool) or not isinstance(places, int) or not 0 <= places <= 2 or not a.is_finite() or not b.is_finite():
            raise ValueError("invalid operation")
        name = operation["operacao"]
        if name == "diferenca":
            value, unit = b - a, str(operation["unidade"])
        elif name == "proporcao":
            value, unit = a / b * 100, "%"
        elif name == "variacao_percentual":
            value, unit = (b - a) / a * 100, "%"
        else:
            raise ValueError("unknown operation")
        rounded = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
        if rounded == 0:
            rounded = abs(rounded)
        number = f"{rounded:,.{places}f}".replace(",", "_").replace(".", ",").replace("_", ".")
        return number + ("%" if unit == "%" else f" {unit}" if unit else "")


def objective_checks(example: dict, task: str, contract: dict, payload: dict) -> list[dict]:
    checks = []

    def add(name: str, status: str, detail: str) -> None:
        checks.append({"name": name, "status": status, "detail": detail})

    output = example["saida"]
    valid_fields = bool(example["instrucao"].strip() and output.strip())
    add("campos_obrigatorios", "aprovado" if valid_fields else "reprovado", "Instrução e saída não vazias.")
    has_tags = any("<think>" in value or "</think>" in value for value in example.values())
    reasoning_expected = contract.get("reasoning_expected") is True
    final = output
    if reasoning_expected:
        match = re.fullmatch(r"<think>\s*(.+?)\s*</think>\s*(\S.*)", output, re.DOTALL)
        valid = bool(match and output.count("<think>") == output.count("</think>") == 1)
        add("formato_raciocinio", "aprovado" if valid else "reprovado", "Bloco contratual e resposta final separados.")
        if valid:
            final = match.group(2).strip()
    elif has_tags:
        add("formato_raciocinio", "reprovado", "Tags de raciocínio fora do contrato.")
    allowed = contract.get("allowed_outputs")
    if allowed:
        if not isinstance(allowed, list) or any(not isinstance(value, str) for value in allowed):
            raise InputError("allowed_outputs inválido na proveniência.")
        add("valor_permitido", "aprovado" if final in allowed else "reprovado", "Pertencimento aos valores previstos, sem afirmar verdade factual.")
    else:
        add("valor_permitido", "nao_verificavel", "Tarefa aberta ou conjunto de valores não disponível.")
    order = contract.get("option_order")
    if order:
        options = payload.get("options")
        if not isinstance(order, list) or len(set(order)) != len(order) or not isinstance(options, list):
            raise InputError("Permutação ou alternativas inválidas na proveniência.")
        correct = [option.get("id") for option in options if option.get("is_correct") is True]
        correct_id = payload.get("correct_option_id")
        valid_payload = len(correct) == 1 and correct[0] == correct_id and correct_id in order and set(order) == {option.get("id") for option in options}
        expected = ""
        if valid_payload:
            expected = chr(ord("A") + order.index(correct_id)) + ("." if contract.get("answer_style") == "letra_ponto" else "")
        add("permutacao_alternativas", "aprovado" if valid_payload and final == expected else "reprovado", "Consistência mecânica com a marcação declarada pelo gerador; sem prova semântica.")
    elif task in {"multiple_choice_exact", "causal_multiple_choice", "brazilian_cultural_choice"}:
        add("permutacao_alternativas", "nao_verificavel", "Faltam alternativas originais ou sua ordem.")
    if task == "numerical_reasoning":
        operation = contract.get("operation") or payload.get("operation")
        if operation:
            try:
                expected = _numeric_answer(operation)
                add("calculo", "aprovado" if final == expected else "reprovado", "Recálculo Decimal com arredondamento meio para cima; operandos ainda exigem suporte documental.")
            except (KeyError, TypeError, ValueError, InvalidOperation, ZeroDivisionError):
                add("calculo", "reprovado", "Operação inválida ou divisão por zero.")
        else:
            add("calculo", "nao_verificavel", "Operandos ou operação originais ausentes.")
    if not order and contract.get("canonical_answer") is not None and task != "numerical_reasoning":
        canonical = contract["canonical_answer"]
        expected = str(canonical) if isinstance(canonical, (str, int)) and not isinstance(canonical, bool) else None
        if task == "textual_entailment":
            labels = {
                "binaria": {"implicacao": "Sim", "contradicao": "Não", "neutra": "Não"},
                "ternaria": {"implicacao": "Implicação", "contradicao": "Contradição", "neutra": "Nenhuma"},
            }
            expected = labels.get(contract.get("mode"), {}).get(canonical)
        elif task == "fact_verification_exact":
            labels = {
                "sim_nao_nenhuma": {"suportada": "Sim", "refutada": "Não", "insuficiente": "Nenhuma"},
                "verdadeiro_falso_nenhum": {"suportada": "Verdadeiro", "refutada": "Falso", "insuficiente": "Nenhum"},
            }
            expected = labels.get(contract.get("label_profile"), {}).get(canonical)
        elif expected not in (allowed or []) and task != "extractive_qa" and not reasoning_expected:
            expected = None
        if expected is not None:
            add("gabarito_declarado", "aprovado" if final == expected else "reprovado", "Consistência com gabarito declarado pelo gerador, sem validação factual independente.")
        else:
            add("gabarito_declarado", "nao_verificavel", "Não há mapeamento seguro entre o gabarito técnico e o texto final.")
    return checks


def _sentence_count(text: str) -> int:
    text = text.strip()
    return len([part for part in _SENTENCE_BREAK.split(text) if part.strip()]) if text else 0


def replay_checks(example: dict, task: str, contract: dict) -> list[dict]:
    """Checks fixed by the replayed task and variant, without generator payloads.

    The pinned renderer enforced several of these rules before accepting an
    output, so they mainly confirm that the replayed contract matches the
    archived example. Rules that would need the original payload (which
    alternative the generator marked as correct, the operands of a calculation)
    are recorded as not verifiable instead of being approved.
    """

    checks = []

    def add(name: str, status: str, detail: str) -> None:
        checks.append({"name": name, "status": status, "detail": detail})

    def verdict(condition: bool) -> str:
        return "aprovado" if condition else "reprovado"

    final = example["saida"]
    add("campos_obrigatorios", verdict(bool(example["instrucao"].strip() and final.strip())), "Instrução e saída não vazias.")
    has_tags = any(re.search(r"</?think>", value, re.IGNORECASE) for value in example.values())
    if contract.get("reasoning_expected") is True:
        add("formato_raciocinio", "nao_verificavel", "Estilo com bloco de raciocínio não previsto no replay direto.")
    else:
        add("formato_raciocinio", verdict(not has_tags), "Estilo direto: nenhuma tag <think> no exemplo.")
    allowed = contract.get("allowed_outputs")
    if task == "classification":
        match = re.search(r"Categorias: (.+?)\.\s*Responda apenas com a categoria\.\s*$", example["instrucao"], re.DOTALL)
        allowed = match.group(1).split("; ") if match else None
        if not match:
            add("valor_permitido", "reprovado", "A lista visível de categorias não foi encontrada no enunciado.")
    if allowed:
        add("valor_permitido", verdict(final in allowed), "Pertencimento aos valores previstos pelo contrato, sem afirmar verdade factual.")
    elif task != "classification":
        add("valor_permitido", "nao_verificavel", "Tarefa aberta ou conjunto de valores não fixado pela variante.")
    if contract.get("expected_outputs"):
        add("rotulo_da_variante", verdict(final in contract["expected_outputs"]), "Rótulo fixado pela variante atribuída ao gerador.")
    elif contract.get("expected_prefixes"):
        add("rotulo_da_variante", verdict(any(final.startswith(prefix) for prefix in contract["expected_prefixes"])), "Veredito fixado pela variante atribuída ao gerador.")
    arity = contract.get("choice_arity")
    if arity:
        letters = re.findall(r"^([A-E])\) \S", example["instrucao"], re.MULTILINE)
        suffix = "." if contract.get("answer_style") == "letra_ponto" else ""
        shown = [letter + suffix for letter in letters]
        valid = arity[0] <= len(letters) <= arity[1] and letters == list("ABCDE"[: len(letters)]) and final in shown
        add("alternativas", verdict(valid), "Número de alternativas da variante, letras em sequência e resposta entre as letras exibidas.")
        add("gabarito_alternativas", "nao_verificavel", "Marcação original da alternativa correta indisponível; a correção fica com o juiz.")
    if task == "numerical_reasoning":
        add("calculo", "nao_verificavel", "Operandos originais indisponíveis; o resultado foi calculado pelo código do gerador.")
        if contract.get("percent_result") is True:
            add("unidade_resultado", verdict(final.endswith("%")), "Proporção e variação percentual são exibidas em porcentagem.")
    if contract.get("word_limit"):
        add("limite_palavras", verdict(len(final.split()) <= int(contract["word_limit"])), "Limite de palavras da variante.")
    if contract.get("max_answer_words"):
        add("resposta_curta", verdict(len(final.split()) <= int(contract["max_answer_words"])), "Resposta curta exigida pelo contrato.")
    if contract.get("sentence_count"):
        add("numero_de_frases", verdict(_sentence_count(final) == int(contract["sentence_count"])), "Número de frases da transformação pedida.")
    if contract.get("output_format") == "pares":
        add("formato_extracao", verdict(bool(re.fullmatch(r"[^;=\n]+ = [^;=\n]+(?:; [^;=\n]+ = [^;=\n]+)*", final))), "Linha campo = valor; pares separados por ponto e vírgula.")
    elif contract.get("output_format") == "objeto_json":
        try:
            value = json.loads(final)
            valid = isinstance(value, dict) and bool(value) and all(isinstance(item, str) for item in value.values())
        except ValueError:
            valid = False
        add("formato_extracao", verdict(valid), "Objeto JSON com valores textuais.")
    if contract.get("literal_answer"):
        add("trecho_literal", verdict(final in example["instrucao"]), "A resposta é um trecho literal do texto exibido.")
    return checks


def _redact_identity(text: str, identity_terms: set[str], document: str) -> tuple[str, int]:
    changed = 0
    aliases = set(identity_terms)
    generic = {"model", "models", "instruct", "chat", "base", "arm", "small", "medium", "large", "latest", "test"}
    for identity in identity_terms:
        parts = identity.split("/")
        aliases.update(parts)
        family = re.split(r"[-_\s]", parts[-1])[0]
        aliases.add(family)
        aliases.add(re.sub(r"\d.*$", "", family))
    aliases = {term for term in aliases if term.casefold() not in generic}
    for term in sorted(aliases, key=len, reverse=True):
        if len(term) < 3 or term.casefold() not in text.casefold():
            continue
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        lines = text.splitlines(keepends=True)
        for index, line in enumerate(lines):
            if not re.search(pattern, line, re.IGNORECASE):
                continue
            if re.match(r"\s*(?:eu sou\b|sou\b|como (?:um |uma )?(?:modelo|assistente|llm)\b|(?:resposta )?gerad[oa] por\b|produzid[oa] por\b|assinado\b|assinatura\b|assistente:)", line, re.IGNORECASE):
                lines[index], count = re.subn(pattern, "[identificador removido]", line, flags=re.IGNORECASE)
                changed += count
            elif term.casefold() not in document.casefold():
                raise InputError("Possível identidade em conteúdo ambíguo; revise a sanitização sem alterar os fatos.")
        text = "".join(lines)
    return text, changed


def prepare_dataset(data_dir: Path, provenance_path: Path, key_path: Path | None = None) -> tuple[list[dict], dict]:
    items, csv_rows, manifest = load_blind_dataset(data_dir)
    if not provenance_path.is_file():
        raise InputError("Contratos originais ausentes: forneça --provenance com os registros de geração; nenhuma avaliação foi enviada.")
    keys = load_key(key_path or data_dir / "private" / KEY_FILE, items)
    provenance = read_jsonl(provenance_path)
    index = {}
    kinds = set()
    for row in provenance:
        if not PROVENANCE_FIELDS.issubset(row) or not set(row).issubset(PROVENANCE_FIELDS | {"provenance_kind"}):
            raise InputError("Proveniência incompleta; consulte o schema documentado.")
        kind = row.get("provenance_kind", "original")
        if kind not in PROVENANCE_KINDS:
            raise InputError("Tipo de proveniência desconhecido.")
        kinds.add(kind)
        pair = (row["braco"], row["candidate_id"])
        if pair in index:
            raise InputError("Proveniência duplicada por braço e candidato.")
        if any(not isinstance(row[field], str) or not row[field].strip() for field in ("braco", "candidate_id", "document_id", "task", "difficulty", "task_instructions", "response_format", "provenance_revision")):
            raise InputError("A proveniência exige identificadores e instruções originais não vazios.")
        variant = row["variant"]
        if not isinstance(variant, dict) or not set(variant).issubset(VARIANT_KEYS) or any(type(value) not in (str, int) or value not in VARIANT_VALUES[key] for key, value in variant.items()):
            raise InputError("Variante inválida ou com campos fora da projeção cega.")
        if kind == "original":
            if not isinstance(row["task_contract"], dict) or not isinstance(row["original_payload"], dict) or not row["task_contract"] or not row["original_payload"]:
                raise InputError("Contrato técnico e payload originais são obrigatórios.")
        else:
            contract = row["task_contract"]
            if not isinstance(contract, dict) or contract.get("source") != "replay" or not row["provenance_revision"].startswith("replay:"):
                raise InputError("O contrato reconstruído precisa identificar o replay fixado.")
            if row["original_payload"] is not None or row["rendered_example"] is not None:
                raise InputError("Um replay não pode alegar payload ou exemplo arquivado originais.")
        index[pair] = row
    if len(kinds) > 1:
        raise InputError("A proveniência mistura registros originais e reconstruídos.")
    provenance_kind = kinds.pop() if kinds else "original"
    item_index = {item["item"]: item for item in items}
    csv_index = {row["id_saida_cega"]: row for row in csv_rows}
    identity_terms = {row[field] for row in keys for field in ("model_id", "braco")}
    candidates = []
    for key in keys:
        source = index.get((key["braco"], key["candidate_id"]))
        item = item_index[key["id_item"]]
        csv_row = csv_index[key["id_saida_cega"]]
        if source is None:
            raise InputError("Faltam registros originais para uma ou mais saídas cegas.")
        if source["document_id"] != key["document_id"] or source["task"] != item["tarefa"] or source["difficulty"] != csv_row["dificuldade"]:
            raise InputError("Documento, tarefa ou dificuldade divergem na proveniência.")
        label = key["id_saida_cega"].removeprefix(item["item"] + "-")
        if label not in item["saidas"]:
            raise InputError("Letra cega incompatível com o item.")
        original = item["saidas"][label]
        if provenance_kind == "original" and source["rendered_example"] != original:
            raise InputError("O conteúdo arquivado do candidato não corresponde à saída cega.")
        example, changes = {}, 0
        for field, value in original.items():
            example[field], count = _redact_identity(value, identity_terms, item["documento"])
            changes += count
            if source["task_contract"].get("reasoning_expected") is not True:
                example[field], count = re.subn(r"<think>.*?</think>", "", example[field], flags=re.DOTALL)
                changes += count
        instructions, count = _redact_identity(source["task_instructions"], identity_terms, item["documento"])
        changes += count
        response_format, count = _redact_identity(source["response_format"], identity_terms, item["documento"])
        changes += count
        candidates.append({
            "blind_id": key["id_saida_cega"], "id_item": key["id_item"], "letra": label,
            "documento": item["documento"], "document_cluster": digest_json(key["document_id"]),
            "tarefa": item["tarefa"], "variante": source["variant"],
            "dificuldade": source["difficulty"], "instrucoes_tarefa": instructions,
            "formato_resposta": response_format, "exemplo": example,
            "checks": (
                objective_checks(original, item["tarefa"], source["task_contract"], source["original_payload"])
                if provenance_kind == "original" else replay_checks(original, item["tarefa"], source["task_contract"])
            ),
            "sanitizations": changes,
        })
    candidates.sort(key=lambda row: row["blind_id"])
    prepared_manifest = {
        "version": "blind-eval-inputs-v1", "dataset": REPO_ID, "dataset_revision": manifest["revision"],
        "key_sha256": file_hash(key_path or data_dir / "private" / KEY_FILE),
        "key_path": str((key_path or data_dir / "private" / KEY_FILE).resolve()),
        "provenance_sha256": file_hash(provenance_path), "candidates_hash": digest_json(candidates),
        "provenance_path": str(provenance_path.resolve()),
        "blind_files": {filename: file_hash(data_dir / "blind" / filename) for filename in BLIND_FILES},
        "candidate_count": len(candidates), "item_count": len(items),
        "task_count": len({row["tarefa"] for row in candidates}),
        "document_count": len({row["document_cluster"] for row in candidates}),
        "provenance_revisions": sorted({row["provenance_revision"] for row in index.values()}),
        "provenance_kind": provenance_kind,
    }
    output_dir = data_dir / "prepared"
    write_jsonl(output_dir / "candidates.jsonl", candidates)
    write_json(output_dir / "manifest.json", prepared_manifest)
    return candidates, prepared_manifest


def load_prepared(data_dir: Path) -> tuple[list[dict], dict]:
    candidates = read_jsonl(data_dir / "prepared" / "candidates.jsonl")
    try:
        manifest = json.loads((data_dir / "prepared" / "manifest.json").read_text())
    except (OSError, ValueError) as error:
        raise InputError("Falta o manifesto de preparação.") from error
    if digest_json(candidates) != manifest.get("candidates_hash"):
        raise InputError("As entradas preparadas foram alteradas; execute prepare novamente.")
    _, _, source_manifest = load_blind_dataset(data_dir)
    if source_manifest["revision"] != manifest.get("dataset_revision") or any(
        file_hash(data_dir / "blind" / filename) != manifest.get("blind_files", {}).get(filename)
        for filename in BLIND_FILES
    ):
        raise InputError("O dataset de origem mudou após a preparação.")
    for name in ("key", "provenance"):
        path = Path(manifest.get(f"{name}_path", ""))
        if not path.is_file() or file_hash(path) != manifest.get(f"{name}_sha256"):
            raise InputError("A chave ou proveniência mudou após a preparação.")
    return candidates, manifest


def create_sample(candidates: list[dict], key_rows: list[dict], destination: Path, annotator: str = DEFAULT_ANNOTATOR) -> list[dict]:
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,63}", annotator):
        raise InputError("Identifique o anotador com um nome simples, sem dados pessoais.")
    by_item = defaultdict(dict)
    key_index = {row["id_saida_cega"]: row for row in key_rows}
    for candidate in candidates:
        by_item[candidate["id_item"]][key_index[candidate["blind_id"]]["model_id"]] = candidate
    models = sorted({row["model_id"] for row in key_rows})
    if len(by_item) != 50 or len(models) != 7 or Counter(row["tarefa"] for row in (next(iter(group.values())) for group in by_item.values())) != Counter({task: 2 for task in {row["tarefa"] for row in candidates}}):
        raise InputError("A amostragem v1 exige 50 itens, 25 tarefas e sete geradores.")
    rng = random.Random(SEED)
    item_order, model_order = sorted(by_item), models[:]
    rng.shuffle(item_order)
    rng.shuffle(model_order)
    selected = [by_item[item][model_order[index % len(model_order)]] for index, item in enumerate(item_order)]
    counts = Counter(row["document_cluster"] for row in selected)
    shuffled = selected[:]
    rng.shuffle(shuffled)
    development, tasks = set(), set()
    for row in shuffled:
        if counts[row["document_cluster"]] == 1 and row["tarefa"] not in tasks:
            development.add(row["blind_id"])
            tasks.add(row["tarefa"])
        if len(development) == 10:
            break
    if len(development) != 10:
        raise InputError("Não foi possível separar desenvolvimento e validação por documento.")
    reference = [{
        "blind_id": row["blind_id"], "id_item": row["id_item"], "tarefa": row["tarefa"],
        "split": "development" if row["blind_id"] in development else "validation",
        "annotator": annotator, "result": None,
    } for row in sorted(selected, key=lambda item: item["blind_id"])]
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "reference.jsonl").exists():
        raise InputError("A referência já existe; ela não será sobrescrita.")
    write_jsonl(destination / "annotation_packet.jsonl", sorted(selected, key=lambda item: item["blind_id"]))
    write_jsonl(destination / "reference.jsonl", reference)
    write_json(destination / "sample_manifest.json", {
        "seed": SEED, "candidates_hash": digest_json(candidates),
        "reference_layout_hash": digest_json([{key: value for key, value in row.items() if key != "result"} for row in reference]),
        "sample_ids": [row["blind_id"] for row in reference],
        "annotator": annotator,
        "reference_type": "AI-generated reference, not independent human annotation",
        "development_count": 10, "validation_count": 40,
    })
    return reference


def validate_reference(path: Path, candidates: list[dict]) -> tuple[list[dict], str]:
    from .judge import validate_scores

    reference = read_jsonl(path)
    try:
        manifest = json.loads((path.parent / "sample_manifest.json").read_text())
    except (OSError, ValueError) as error:
        raise InputError("Falta o manifesto da amostra de referência.") from error
    layout = [{key: value for key, value in row.items() if key != "result"} for row in reference]
    if manifest.get("candidates_hash") != digest_json(candidates) or digest_json(layout) != manifest.get("reference_layout_hash"):
        raise InputError("Referência, amostra e entradas preparadas são incompatíveis.")
    if len(reference) != 50 or len({row.get("blind_id") for row in reference}) != 50:
        raise InputError("A referência deve conter 50 saídas únicas.")
    annotator = manifest.get("annotator", "codex")
    for row in reference:
        if row.get("annotator") != annotator or row.get("split") not in {"development", "validation"} or row.get("result") is None:
            raise InputError("Complete e congele as 50 anotações cegas de referência antes do piloto.")
        validate_scores(row["result"])
    return reference, digest_json(reference)
