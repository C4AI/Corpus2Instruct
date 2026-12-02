from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import multiprocessing
import os
import re
import threading
import time
import traceback
import uuid
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from corpus2instruct.config import GenerationConfig
from corpus2instruct.models import BatchGenerationResult, BackendResponse, GenerationRequest
from corpus2instruct.paths import resolve_model_reference, resolve_path
from corpus2instruct.prompts import without_evidence_payload
from corpus2instruct.registry import create, register


def _parse_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError as strict_error:
        try:
            # Local constrained decoders can emit literal newlines inside a
            # JSON string. Non-strict mode accepts those control characters;
            # task-specific Pydantic validation still runs afterwards.
            value = json.loads(cleaned, strict=False)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start < 0 or end <= start:
                raise strict_error
            value = json.loads(cleaned[start : end + 1], strict=False)
    if not isinstance(value, dict):
        raise ValueError("model response is not a JSON object")
    return value


class ApproximateTokenCounter:
    def count_tokens(self, text: str) -> int:
        return max(1, (len(text) + 3) // 4)

    def count_tokens_many(self, texts: Sequence[str]) -> list[int]:
        return [self.count_tokens(text) for text in texts]


class HuggingFaceTokenCounter:
    def __init__(self, config: GenerationConfig) -> None:
        config.require_ready()
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ImportError("Exact local token counting requires transformers") from exc
        params = config.params
        self.tokenizer = AutoTokenizer.from_pretrained(
            resolve_model_reference(str(params.get("tokenizer") or config.model)),
            revision=params.get("tokenizer_revision") or config.model_revision,
            trust_remote_code=bool(params.get("trust_remote_code", False)),
            cache_dir=resolve_path(params.get("download_dir")),
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def count_tokens_many(self, texts: Sequence[str]) -> list[int]:
        if not texts:
            return []
        encoded = self.tokenizer(list(texts), add_special_tokens=False, return_length=True)
        lengths = encoded.get("length")
        if lengths is not None:
            return [int(length) for length in lengths]
        return [len(token_ids) for token_ids in encoded["input_ids"]]


def create_token_counter(config: GenerationConfig) -> ApproximateTokenCounter | HuggingFaceTokenCounter:
    config.require_ready()
    if config.plugin == "vllm_local":
        return HuggingFaceTokenCounter(config)
    if config.plugin == "openai_api":
        from corpus2instruct.openai_api import OpenAITokenCounter

        return OpenAITokenCounter(config.model)
    return ApproximateTokenCounter()


_SECTION_HEADER = re.compile(r"(?m)^\[section_id=([^\]\n]+)\]\n")
_WORD = re.compile(r"\b[\wÀ-ÿ][\wÀ-ÿ-]{3,}\b", re.UNICODE)
_SENTENCE = re.compile(r"\S(?:.*?)(?:[.!?](?=\s|$)|$)", re.DOTALL)
_ENTITY = re.compile(
    r"\b[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ-]{1,}"
    r"(?:\s+(?:(?:d[aeo]s?|e)\s+)?[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ-]{1,}){0,3}",
    re.UNICODE,
)
_COPULAR_RELATION = re.compile(
    r"^(?P<subject>[A-ZÁÉÍÓÚÂÊÔÃÕÇ][^,.;:]{0,70}?)\s+"
    r"(?P<verb>é|foi|era|são|eram|is|was|are|were)\s+"
    r"(?P<predicate>[^.;]{3,180})",
    re.IGNORECASE,
)
_CAUSAL_RELATION = re.compile(
    r"^(?P<effect>[^.;]{3,180}?)\s+"
    r"(?:ocorreu\s+|aconteceu\s+|sucedeu\s+)?"
    r"(?:porque|devido a(?:o|os|à|às)?|because|due to)\s+"
    r"(?P<cause>[^.;]{3,180})",
    re.IGNORECASE,
)
_FAKE_STOPWORDS = {
    "para",
    "como",
    "uma",
    "mais",
    "sobre",
    "entre",
    "document",
    "contains",
    "with",
    "this",
    "that",
}


def _request_source(request: GenerationRequest) -> tuple[str | None, list[tuple[str, str]]]:
    payload: dict[str, Any] = {}
    for message in reversed(request.messages):
        if message.role != "user":
            continue
        try:
            value = json.loads(message.content)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            payload = value
            break
    context = str(payload.get("source_excerpt") or "")
    title = str(payload.get("title") or "").strip() or None
    matches = list(_SECTION_HEADER.finditer(context))
    sections: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(context)
        text = context[match.end() : end]
        if index + 1 < len(matches) and text.endswith("\n\n"):
            text = text[:-2]
        sections.append((match.group(1), text))
    if not sections:
        fallback = context or (
            "Brasil possui história, cultura, geografia e instituições públicas. "
            "Esse conteúdo existe porque o backend fake precisa de evidência determinística."
        )
        sections = [(str(request.metadata.get("chunk_id") or "0"), fallback)]
    return title, sections


def _first_sentence(section_id: str, text: str) -> dict[str, Any]:
    match = _SENTENCE.search(text)
    if match is None or not match.group(0).strip():
        quote = text[: max(1, min(len(text), 120))]
        start = 0
    else:
        quote = match.group(0).strip()
        start = text.find(quote, match.start())
    return {
        "section_id": section_id,
        "start": start,
        "end": start + len(quote),
        "quote": quote,
    }


def _evidence_for_text(section_id: str, section: str, quote: str) -> dict[str, Any]:
    start = section.find(quote)
    if start < 0:
        raise ValueError("fake evidence quote is not present in its section")
    return {
        "section_id": section_id,
        "start": start,
        "end": start + len(quote),
        "quote": quote,
    }


def _sentence_evidence(
    sections: list[tuple[str, str]],
) -> list[tuple[str, dict[str, Any]]]:
    sentences: list[tuple[str, dict[str, Any]]] = []
    for section_id, text in sections:
        for match in _SENTENCE.finditer(text):
            quote = match.group(0).strip()
            if quote:
                sentences.append(
                    (quote, _evidence_for_text(section_id, text, quote))
                )
    return sentences


def _relation(
    sentences: list[tuple[str, dict[str, Any]]],
) -> tuple[str, str, dict[str, Any]] | None:
    for sentence, evidence in sentences:
        match = _COPULAR_RELATION.match(sentence)
        if match is None:
            continue
        subject = match.group("subject").strip()
        predicate = match.group("predicate").strip()
        if subject and predicate:
            return subject, predicate, evidence
    return None


def _causal_relation(
    sentences: list[tuple[str, dict[str, Any]]],
) -> tuple[str, str, dict[str, Any]] | None:
    for sentence, evidence in sentences:
        match = _CAUSAL_RELATION.match(sentence)
        if match is None:
            continue
        effect = match.group("effect").strip()
        cause = match.group("cause").strip()
        if effect and cause:
            return effect, cause, evidence
    return None


def _evidence_containing(
    sections: list[tuple[str, str]],
    phrase: str,
) -> dict[str, Any] | None:
    for section_id, text in sections:
        position = text.find(phrase)
        if position < 0:
            continue
        for match in _SENTENCE.finditer(text):
            if match.start() <= position < match.end():
                quote = match.group(0).strip()
                return _evidence_for_text(section_id, text, quote)
        return _evidence_for_text(section_id, text, phrase)
    return None


def _entity_options(
    sections: list[tuple[str, str]],
    *,
    correct: str,
    correct_evidence: dict[str, Any],
    count: int,
) -> list[dict[str, Any]]:
    values: list[tuple[str, dict[str, Any]]] = [(correct, correct_evidence)]
    seen = {correct.casefold()}
    for _section_id, text in sections:
        for match in _ENTITY.finditer(text):
            entity = match.group(0).strip()
            normalized = entity.casefold()
            if normalized in seen or len(entity) < 3:
                continue
            if normalized in correct.casefold() or correct.casefold() in normalized:
                continue
            if normalized in _FAKE_STOPWORDS:
                continue
            evidence = _evidence_containing(sections, entity)
            if evidence is None:
                continue
            seen.add(normalized)
            values.append((entity, evidence))
            if len(values) == count:
                labels = ("A", "B", "C", "D", "E")
                return [
                    {
                        "label": labels[index],
                        "text": text_value,
                        "is_correct": index == 0,
                        "evidence": [item_evidence],
                    }
                    for index, (text_value, item_evidence) in enumerate(values)
                ]
    return []


def _variation(request: GenerationRequest) -> str:
    return hashlib.sha256(
        f"{request.slot_id}:{request.document_id}:{request.task}".encode("utf-8")
    ).hexdigest()[:8]


def _legacy_payload(
    *,
    system: str,
    instruction: str,
    input_text: str,
    output: str,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "applicable": True,
        "system": system,
        "instruction": instruction,
        "input": input_text,
        "output": output,
        "risk": "low",
        "evidence": evidence,
    }


def _fake_legacy_task_payload(
    request: GenerationRequest,
    title: str | None,
    sections: list[tuple[str, str]],
    sentences: list[tuple[str, dict[str, Any]]],
) -> dict[str, Any]:
    if not sentences:
        return {"applicable": False, "reason": "insufficient_source_support"}
    first_sentence, first_evidence = sentences[0]
    relation = _relation(sentences)
    subject = (
        relation[0]
        if relation is not None
        else first_sentence.split(maxsplit=1)[0]
    )
    predicate = relation[1] if relation is not None else first_sentence
    relation_evidence = relation[2] if relation is not None else first_evidence
    marker = f"Código do exercício: {_variation(request)}."
    system = "Você é um assistente preciso, didático e fiel às informações apresentadas."

    if request.task == "definition":
        return _legacy_payload(
            system=system,
            instruction=f"Defina {subject} de maneira precisa e direta.",
            input_text=marker,
            output=first_sentence,
            evidence=[first_evidence],
        )
    if request.task == "closed_qa":
        return _legacy_payload(
            system=system,
            instruction=f"O que é {subject}?",
            input_text=marker,
            output=predicate,
            evidence=[relation_evidence],
        )
    if request.task == "summarization":
        selected = sentences[:2]
        return _legacy_payload(
            system=system,
            instruction=f"Resuma os aspectos centrais de {subject} em até duas frases.",
            input_text=marker,
            output=" ".join(sentence for sentence, _evidence in selected),
            evidence=[evidence for _sentence, evidence in selected],
        )
    if request.task == "information_extraction":
        return _legacy_payload(
            system=system,
            instruction="Extraia o tema principal e uma característica factual.",
            input_text=marker,
            output=f"Tema: {subject}\nCaracterística: {predicate}",
            evidence=[relation_evidence],
        )
    if request.task == "comparison":
        if len(sentences) < 2:
            return {"applicable": False, "reason": "insufficient_source_support"}
        second_sentence, second_evidence = sentences[1]
        return _legacy_payload(
            system=system,
            instruction="Compare objetivamente as duas informações apresentadas.",
            input_text=(
                f"Informação A: {first_sentence}\n"
                f"Informação B: {second_sentence}\n\n{marker}"
            ),
            output=(
                f"A informação A caracteriza {subject}; "
                f"a informação B acrescenta que {second_sentence}"
            ),
            evidence=[first_evidence, second_evidence],
        )
    if request.task == "classification":
        return _legacy_payload(
            system=system,
            instruction="Classifique a afirmação como factual ou opinativa.",
            input_text=f"Afirmação: {first_sentence}\n\n{marker}",
            output="factual",
            evidence=[first_evidence],
        )
    if request.task == "timeline":
        dated: list[tuple[int, str, dict[str, Any]]] = []
        for sentence, evidence in sentences:
            year_match = re.search(r"\b(?:1[0-9]{3}|20[0-9]{2})\b", sentence)
            if year_match is not None:
                dated.append((int(year_match.group(0)), sentence, evidence))
        if len(dated) < 2:
            return {"applicable": False, "reason": "insufficient_source_support"}
        dated.sort(key=lambda item: item[0])
        return _legacy_payload(
            system=system,
            instruction="Organize cronologicamente os eventos datados.",
            input_text=marker,
            output="\n".join(
                f"{year} — {sentence}" for year, sentence, _evidence in dated
            ),
            evidence=[evidence for _year, _sentence, evidence in dated],
        )
    if request.task == "rewrite":
        return _legacy_payload(
            system=system,
            instruction="Reescreva a afirmação de modo conciso, sem alterar os fatos.",
            input_text=f"Afirmação: {first_sentence}\n\n{marker}",
            output=f"Em outras palavras, {first_sentence[0].lower() + first_sentence[1:]}",
            evidence=[first_evidence],
        )
    if request.task == "concept_explanation":
        selected = sentences[:2]
        return _legacy_payload(
            system=system,
            instruction=f"Explique o conceito de {subject} com clareza.",
            input_text=marker,
            output=" ".join(sentence for sentence, _evidence in selected),
            evidence=[evidence for _sentence, evidence in selected],
        )
    if request.task == "structured_extraction":
        return _legacy_payload(
            system=system,
            instruction="Extraia o tema e a informação principal em JSON compacto.",
            input_text=marker,
            output=json.dumps(
                {"tema": subject, "informação": predicate},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            evidence=[relation_evidence],
        )
    if request.task == "fact_checking":
        return _legacy_payload(
            system=system,
            instruction="Verifique a afirmação e apresente o veredito com justificativa curta.",
            input_text=f"Afirmação: {first_sentence}\n\n{marker}",
            output=f"Verdadeiro. {first_sentence}",
            evidence=[first_evidence],
        )
    if request.task == "taxonomy":
        options = _entity_options(
            sections,
            correct=subject,
            correct_evidence=relation_evidence,
            count=4,
        )
        if len(options) != 4:
            return {"applicable": False, "reason": "insufficient_source_support"}
        names = [option["text"] for option in options]
        evidence = [option["evidence"][0] for option in options]
        return _legacy_payload(
            system=system,
            instruction="Organize os elementos identificados em uma categoria temática.",
            input_text=marker,
            output=f"Entidades e conceitos mencionados: {'; '.join(names)}.",
            evidence=evidence,
        )
    if request.task == "short_answer":
        return _legacy_payload(
            system=system,
            instruction=f"Qual entidade é caracterizada como {predicate}?",
            input_text=marker,
            output=subject,
            evidence=[relation_evidence],
        )
    if request.task == "didactic_explanation":
        selected = sentences[:2]
        return _legacy_payload(
            system=system,
            instruction=f"Explique {subject} de forma simples para um estudante.",
            input_text=marker,
            output=(
                "Em termos simples, "
                + " ".join(sentence for sentence, _evidence in selected)
            ),
            evidence=[evidence for _sentence, evidence in selected],
        )
    if request.task == "reasoning":
        output = (
            "<think>\n"
            f"A característica apresentada identifica diretamente {subject}, "
            "sem exigir informação externa.\n"
            "</think>\n\n"
            f"{first_sentence}"
        )
        return _legacy_payload(
            system="Você resolve problemas com raciocínio conciso, verificável e factual.",
            instruction=f"Explique por que {subject} corresponde à característica apresentada.",
            input_text=marker,
            output=output,
            evidence=[first_evidence],
        )
    raise ValueError(f"fake backend does not implement legacy task {request.task!r}")


def _fake_task_payload(request: GenerationRequest) -> dict[str, Any]:
    title, sections = _request_source(request)
    section_id, section = sections[0]
    passage = _first_sentence(section_id, section)
    sentences = _sentence_evidence(sections)
    system = "Você é um assistente preciso e segue rigorosamente o formato solicitado."
    risk = "low"
    subject = title or passage["quote"].split(maxsplit=1)[0]

    if request.task in {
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
    }:
        return _fake_legacy_task_payload(request, title, sections, sentences)
    if request.task == "multiple_choice_exact":
        relation = _relation(sentences)
        if relation is None:
            return {"applicable": False, "reason": "insufficient_source_support"}
        correct, predicate, relation_evidence = relation
        choices_4 = _entity_options(
            sections,
            correct=correct,
            correct_evidence=relation_evidence,
            count=4,
        )
        if len(choices_4) != 4:
            return {"applicable": False, "reason": "insufficient_source_support"}
        return {
            "applicable": True,
            "system": system,
            "risk": risk,
            "question": f"Qual entidade é {predicate}?",
            "choices": choices_4,
            "answer": "A",
        }
    if request.task == "binary_qa_exact":
        return {
            "applicable": True,
            "system": system,
            "risk": risk,
            "passage": passage,
            "question": f"{subject} é mencionado explicitamente?",
            "answer": "Sim",
        }
    if request.task == "textual_entailment":
        return {
            "applicable": True,
            "system": system,
            "risk": risk,
            "premise": passage,
            "hypothesis": passage["quote"],
            "answer": "Implicação",
            "evidence": [passage],
        }
    if request.task == "semantic_similarity":
        return {
            "applicable": True,
            "system": system,
            "risk": risk,
            "sentence_1": passage["quote"],
            "sentence_2": passage["quote"],
            "answer": "5",
            "sentence_1_evidence": [passage],
            "sentence_2_evidence": [passage],
        }
    if request.task == "extractive_qa":
        answer_match = _WORD.search(passage["quote"])
        answer = answer_match.group(0) if answer_match is not None else passage["quote"]
        return {
            "applicable": True,
            "system": system,
            "risk": risk,
            "passage": passage,
            "question": "Qual expressão aparece literalmente na passagem?",
            "answer": answer,
        }
    if request.task == "causal_multiple_choice":
        causal = _causal_relation(sentences)
        if causal is None:
            return {"applicable": False, "reason": "insufficient_source_support"}
        effect, cause, causal_evidence = causal
        choices_4 = _entity_options(
            sections,
            correct=cause,
            correct_evidence=causal_evidence,
            count=4,
        )
        if len(choices_4) != 4:
            return {"applicable": False, "reason": "insufficient_source_support"}
        return {
            "applicable": True,
            "system": system,
            "risk": risk,
            "question": f"Qual alternativa apresenta a causa de {effect}?",
            "choices": choices_4,
            "answer": "A",
            "causal_evidence": [causal_evidence],
        }
    if request.task == "brazilian_cultural_choice":
        relation = _relation(sentences)
        if relation is None:
            return {"applicable": False, "reason": "insufficient_source_support"}
        correct, predicate, brazilian_evidence = relation
        if re.search(
            r"\b(?:Brasil|brasileir\w*|Brasília)\b",
            f"{correct} {predicate} {brazilian_evidence['quote']}",
            re.IGNORECASE,
        ) is None:
            return {"applicable": False, "reason": "insufficient_source_support"}
        choices_5 = _entity_options(
            sections,
            correct=correct,
            correct_evidence=brazilian_evidence,
            count=5,
        )
        if len(choices_5) != 5:
            return {"applicable": False, "reason": "insufficient_source_support"}
        return {
            "applicable": True,
            "system": system,
            "risk": risk,
            "question": f"Qual entidade brasileira é {predicate}?",
            "choices": choices_5,
            "answer": "A",
            "brazilian_evidence": [brazilian_evidence],
        }
    if request.task == "fact_verification_exact":
        return {
            "applicable": True,
            "system": system,
            "risk": risk,
            "context": passage,
            "claim": passage["quote"],
            "answer": "Verdadeiro",
        }
    if request.task == "sentiment_exact":
        return {
            "applicable": True,
            "system": system,
            "risk": risk,
            "text": passage["quote"],
            "answer": "neutra",
            "evidence": [passage],
        }
    if request.task == "intent_classification":
        return {
            "applicable": True,
            "system": system,
            "risk": risk,
            "utterance": f"Quero fazer uma pergunta sobre {subject}.",
            "answer": "perguntas e respostas",
            "evidence": [passage],
        }
    raise ValueError(f"fake backend does not implement task {request.task!r}")


class FakeBackend:
    def __init__(self, config: GenerationConfig) -> None:
        self.config = config
        self.model = config.model
        self._calls_by_pair: dict[tuple[str, str], int] = {}

    def count_tokens(self, text: str) -> int:
        return max(1, (len(text) + 3) // 4)

    def count_tokens_many(self, texts: Sequence[str]) -> list[int]:
        return [self.count_tokens(text) for text in texts]

    def _delay(self, request: GenerationRequest) -> float:
        delays = self.config.params.get("delay_by_request") or {}
        return float(delays.get(request.request_id, 0.0)) if isinstance(delays, dict) else 0.0

    def _response(self, request: GenerationRequest) -> BackendResponse:
        if request.task == "doctor":
            payload = {"ok": True}
        elif request.task == "judge":
            payload = {
                "verdict": "accept",
                "overall_score": 4.8,
                "scores": {"grounding": 5.0, "instruction_quality": 4.5, "output_quality": 4.8},
                "issues": [],
            }
        else:
            key = (request.document_id, request.task)
            call = self._calls_by_pair.get(key, 0) + 1
            self._calls_by_pair[key] = call
            error_limits = self.config.params.get("error_attempts_by_task") or {}
            error_limit = int(error_limits.get(request.task, 0)) if isinstance(error_limits, dict) else 0
            if call <= error_limit:
                raise RuntimeError(
                    f"forced fake backend error for {request.task} attempt {call}"
                )
            invalid_limits = self.config.params.get("invalid_attempts_by_task") or {}
            invalid_limit = (
                int(invalid_limits.get(request.task, 0))
                if isinstance(invalid_limits, dict)
                else 0
            )
            scripted = self.config.params.get("scripted_responses") or {}
            sequence = (
                scripted.get(f"{request.document_id}:{request.task}")
                if isinstance(scripted, dict)
                else None
            )
            if call <= invalid_limit:
                payload = {"applicable": True}
            elif sequence:
                # Scripted envelopes per document-task pair, one per call; the
                # last one repeats for later calls.
                payload = dict(sequence[min(call, len(sequence)) - 1])
            elif request.task in set(self.config.params.get("inapplicable_tasks") or []):
                payload = {
                    "applicable": False,
                    "reason": "insufficient_source_support",
                }
            elif request.metadata.get("recipe") == "assigned-v1":
                from corpus2instruct.assigned.fake import fake_assigned_payload

                payload = fake_assigned_payload(request)
            else:
                payload = _fake_task_payload(request)
                if request.metadata.get("require_evidence") is False:
                    payload = without_evidence_payload(payload)
        return BackendResponse(payload=payload, backend="fake", model=self.model)

    def _log_request(self, request: GenerationRequest) -> None:
        """Append the request exactly as the backend received it (tests, audits)."""

        path = self.config.params.get("request_log_path")
        if not path:
            return
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(request.model_dump_json() + "\n")

    def generate_json(self, request: GenerationRequest) -> BackendResponse:
        self._log_request(request)
        delay = self._delay(request)
        if delay:
            time.sleep(delay)
        return self._response(request)

    async def async_generate_json(self, request: GenerationRequest) -> BackendResponse:
        self._log_request(request)
        delay = self._delay(request)
        if delay:
            await asyncio.sleep(delay)
        return self._response(request)

    def close(self) -> None:
        return None


class OpenAICompatibleBackend:
    def __init__(self, config: GenerationConfig) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("OpenAI-compatible backends require the 'openai' extra") from exc
        self.config = config
        self.model = config.model
        params = config.params
        api_key = os.getenv(str(params.get("api_key_env") or "OPENAI_API_KEY"), "local-token")
        self.client = OpenAI(
            base_url=params.get("base_url"),
            api_key=api_key,
            timeout=float(params.get("timeout", 180)),
        )

    def count_tokens(self, text: str) -> int:
        return max(1, (len(text) + 3) // 4)

    def count_tokens_many(self, texts: Sequence[str]) -> list[int]:
        return [self.count_tokens(text) for text in texts]

    def generate_json(self, request: GenerationRequest) -> BackendResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [message.model_dump() for message in request.messages],
            "temperature": self.config.temperature,
            "max_tokens": request.max_output_tokens,
        }
        if request.seed is not None:
            kwargs["seed"] = request.seed
        try:
            response = self.client.chat.completions.create(
                **kwargs,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "response", "strict": True, "schema": request.response_schema},
                },
            )
        except TypeError:
            kwargs.pop("seed", None)
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            message = str(exc).lower()
            if status_code == 400 and ("response_format" in message or "json_schema" in message):
                response = self.client.chat.completions.create(**kwargs)
            else:
                raise
        raw = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        return BackendResponse(
            payload=_parse_json(raw),
            raw_text=raw,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            backend="openai_compatible",
            model=self.model,
        )

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close:
            close()


class VLLMLocalBackend:
    def __init__(self, config: GenerationConfig) -> None:
        config.require_ready()
        try:
            from transformers import AutoTokenizer
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise ImportError("Local inference requires the 'local' extra with vLLM") from exc
        self.config = config
        self.model = config.model
        self._sampling_cls = SamplingParams
        params = dict(config.params)
        self.enable_thinking = bool(params.pop("enable_thinking", False))
        self.async_mode = config.batching.mode != "sequential"
        # Recorded local paths (model, tokenizer, download_dir) may name an
        # old checkout root; the configuration keeps them for its hash.
        for key in ("download_dir", "tokenizer"):
            if params.get(key) is not None:
                params[key] = resolve_path(str(params[key]))
        tokenizer_name = str(params.get("tokenizer") or resolve_model_reference(config.model))
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            revision=params.get("tokenizer_revision") or config.model_revision,
            trust_remote_code=bool(params.get("trust_remote_code", False)),
            cache_dir=params.get("download_dir"),
        )
        llm_kwargs: dict[str, Any] = {
            "model": resolve_model_reference(config.model),
            "revision": config.model_revision,
            "tensor_parallel_size": int(params.pop("tensor_parallel_size", 1)),
            "gpu_memory_utilization": float(params.pop("gpu_memory_utilization", 0.92)),
            "max_model_len": config.context_window,
            "dtype": params.pop("dtype", "auto"),
            "trust_remote_code": bool(params.pop("trust_remote_code", False)),
        }
        forwarded = (
            "download_dir",
            "tokenizer",
            "tokenizer_revision",
            "quantization",
            "enforce_eager",
            "kv_cache_dtype",
            "max_num_seqs",
            "max_num_batched_tokens",
            "enable_chunked_prefill",
            "enable_prefix_caching",
            "disable_log_stats",
            "cpu_offload_gb",
            "kv_cache_memory_bytes",
        )
        for key in forwarded:
            if key in params and params[key] is not None:
                llm_kwargs[key] = params.pop(key)
        if llm_kwargs["revision"] is None:
            llm_kwargs.pop("revision")
        if self.async_mode:
            try:
                from vllm.engine.arg_utils import AsyncEngineArgs
                from vllm.v1.engine.async_llm import AsyncLLM
            except ImportError as exc:
                if config.batching.mode == "async":
                    raise ImportError("vLLM 0.23 AsyncLLM is required for async batching") from exc
                self.async_mode = False
            else:
                self.llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**llm_kwargs))
        if not self.async_mode:
            self.llm = LLM(**llm_kwargs)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def count_tokens_many(self, texts: Sequence[str]) -> list[int]:
        if not texts:
            return []
        encoded = self.tokenizer(list(texts), add_special_tokens=False, return_length=True)
        lengths = encoded.get("length")
        if lengths is not None:
            return [int(length) for length in lengths]
        return [len(token_ids) for token_ids in encoded["input_ids"]]

    def _sampling(self, request: GenerationRequest):
        kwargs: dict[str, Any] = {
            "temperature": self.config.temperature,
            "max_tokens": request.max_output_tokens,
        }
        if request.seed is not None:
            kwargs["seed"] = request.seed
        try:
            from vllm.sampling_params import StructuredOutputsParams

            kwargs["structured_outputs"] = StructuredOutputsParams(json=request.response_schema)
        except ImportError:
            pass
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"vLLM rejected the structured-output schema for task {request.task}"
            ) from exc
        return self._sampling_cls(**kwargs)

    def _messages(self, request: GenerationRequest) -> list[dict[str, Any]]:
        return [message.model_dump() for message in request.messages]

    def _prompt(self, request: GenerationRequest) -> str:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        try:
            return str(
                self.tokenizer.apply_chat_template(
                    self._messages(request),
                    **kwargs,
                    enable_thinking=self.enable_thinking,
                )
            )
        except TypeError:
            return str(self.tokenizer.apply_chat_template(self._messages(request), **kwargs))

    @staticmethod
    def _response_from_output(output: Any, model: str) -> BackendResponse:
        if output is None or not output.outputs:
            raise RuntimeError("vLLM returned no output")
        raw = output.outputs[0].text
        return BackendResponse(
            payload=_parse_json(raw),
            raw_text=raw,
            input_tokens=len(output.prompt_token_ids or []),
            output_tokens=len(output.outputs[0].token_ids or []),
            backend="vllm_local",
            model=model,
        )

    def generate_json(self, request: GenerationRequest) -> BackendResponse:
        if self.async_mode:
            raise RuntimeError("async vLLM requests must be submitted through BackendProcess.generate_many")
        messages = self._messages(request)
        sampling = self._sampling(request)
        try:
            outputs = self.llm.chat(
                messages,
                sampling_params=sampling,
                chat_template_kwargs={"enable_thinking": self.enable_thinking},
            )
        except TypeError:
            outputs = self.llm.chat(messages, sampling_params=sampling)
        return self._response_from_output(outputs[0] if outputs else None, self.model)

    async def async_generate_json(self, request: GenerationRequest) -> BackendResponse:
        if not self.async_mode:
            return await asyncio.to_thread(self.generate_json, request)
        final_output = None
        request_id = request.request_id or uuid.uuid4().hex
        async for output in self.llm.generate(self._prompt(request), self._sampling(request), request_id):
            final_output = output
        return self._response_from_output(final_output, self.model)

    async def async_close(self) -> None:
        shutdown = getattr(self.llm, "shutdown", None)
        if shutdown:
            result = shutdown()
            if inspect.isawaitable(result):
                await result

    def close(self) -> None:
        shutdown = getattr(self.llm, "shutdown", None)
        if shutdown and not self.async_mode:
            shutdown()


async def _close_backend(backend: Any) -> None:
    async_close = getattr(backend, "async_close", None)
    if async_close is not None:
        await async_close()
        return
    close = getattr(backend, "close", None)
    if close is not None:
        close()


async def _generate_one(backend: Any, request: GenerationRequest, use_async: bool) -> BackendResponse:
    async_generate = getattr(backend, "async_generate_json", None)
    if use_async and async_generate is not None:
        return await async_generate(request)
    return backend.generate_json(request)


async def _connection_recv(connection: Any) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    future: asyncio.Future[dict[str, Any]] = loop.create_future()
    descriptor = connection.fileno()

    def receive() -> None:
        loop.remove_reader(descriptor)
        try:
            future.set_result(connection.recv())
        except BaseException as exc:
            future.set_exception(exc)

    loop.add_reader(descriptor, receive)
    try:
        return await future
    finally:
        loop.remove_reader(descriptor)


async def _process_batch(connection: Any, backend: Any, config: GenerationConfig, batch_id: str) -> None:
    use_async = config.batching.mode != "sequential" and hasattr(backend, "async_generate_json")
    concurrency = config.batching.max_inflight_requests if use_async else 1
    pending: dict[asyncio.Task[BackendResponse], tuple[str, float]] = {}
    ended = False
    submitted = 0
    completed = 0

    while not ended or pending:
        while not ended and len(pending) < concurrency:
            command = await _connection_recv(connection)
            if command.get("batch_id") != batch_id:
                raise RuntimeError("backend command stream became desynchronized")
            if command["kind"] == "batch_end":
                ended = True
                break
            if command["kind"] != "batch_item":
                raise ValueError(f"unexpected command during batch: {command['kind']}")
            request = GenerationRequest.model_validate(command["request"])
            request_id = request.request_id or f"request-{submitted:08d}"
            if request.request_id is None:
                request = request.model_copy(update={"request_id": request_id})
            task = asyncio.create_task(_generate_one(backend, request, use_async))
            pending[task] = (request_id, time.perf_counter())
            submitted += 1
        if not pending:
            continue
        done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            request_id, started = pending.pop(task)
            latency = time.perf_counter() - started
            try:
                response = task.result()
                result = BatchGenerationResult(
                    request_id=request_id,
                    response=response,
                    latency_seconds=latency,
                    queue_depth=len(pending),
                )
            except BaseException as exc:
                result = BatchGenerationResult(
                    request_id=request_id,
                    error=f"{type(exc).__name__}: {exc}",
                    latency_seconds=latency,
                    queue_depth=len(pending),
                )
            completed += 1
            connection.send({"kind": "batch_result", "batch_id": batch_id, "result": result.model_dump(mode="json")})
    connection.send({"kind": "batch_done", "batch_id": batch_id, "submitted": submitted, "completed": completed})


async def _worker_async(connection: Any, config_payload: dict[str, Any]) -> None:
    backend = None
    try:
        config = GenerationConfig.model_validate(config_payload)
        backend = create("backends", config.plugin, config)
        connection.send({"kind": "ready", "ok": True, "model": backend.model})
        while True:
            command = await _connection_recv(connection)
            kind = command["kind"]
            if kind == "close":
                break
            if kind == "count_tokens":
                count = backend.count_tokens(command["text"])
                connection.send({"kind": "call_result", "call_id": command["call_id"], "ok": True, "result": count})
                continue
            if kind == "count_tokens_many":
                counter = getattr(backend, "count_tokens_many", None)
                if counter is None:
                    counts = [backend.count_tokens(text) for text in command["texts"]]
                else:
                    counts = counter(command["texts"])
                connection.send(
                    {"kind": "call_result", "call_id": command["call_id"], "ok": True, "result": counts}
                )
                continue
            if kind == "batch_start":
                await _process_batch(connection, backend, config, command["batch_id"])
                continue
            raise ValueError(f"unknown backend command: {kind}")
    except BaseException as exc:
        try:
            connection.send({"kind": "fatal", "ok": False, "error": str(exc), "traceback": traceback.format_exc()})
        except (BrokenPipeError, EOFError):
            pass
    finally:
        if backend is not None:
            try:
                await _close_backend(backend)
            except Exception:
                pass
        connection.close()


def _worker(connection: Any, config_payload: dict[str, Any]) -> None:
    asyncio.run(_worker_async(connection, config_payload))


class BackendProcess:
    def __init__(self, config: GenerationConfig, startup_timeout: float = 1800.0) -> None:
        self.config = config
        self.startup_timeout = startup_timeout
        self.process: multiprocessing.Process | None = None
        self.connection: Any = None
        self.startup_seconds = 0.0
        self._lock = threading.Lock()

    def __enter__(self) -> "BackendProcess":
        self.config.require_ready()
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        self.process = context.Process(
            target=_worker,
            args=(child, self.config.model_dump(mode="json")),
        )
        started = time.perf_counter()
        self.process.start()
        self.connection = parent
        message = self._get_result(self.startup_timeout)
        self.startup_seconds = time.perf_counter() - started
        self._raise_if_failed(message)
        if message.get("kind") != "ready":
            raise RuntimeError(f"unexpected backend startup message: {message.get('kind')}")
        return self

    def _get_result(self, timeout: float | None = None) -> dict[str, Any]:
        if self.connection is None:
            raise RuntimeError("backend process is not running")
        if not self.connection.poll(timeout):
            if self.process is not None and not self.process.is_alive():
                raise RuntimeError(f"backend process exited with code {self.process.exitcode}")
            raise TimeoutError("timed out waiting for backend process")
        try:
            return self.connection.recv()
        except EOFError as exc:
            raise RuntimeError("backend process closed its connection") from exc

    @staticmethod
    def _raise_if_failed(message: dict[str, Any]) -> None:
        if message.get("kind") == "fatal" or message.get("ok") is False:
            raise RuntimeError(f"backend process failed: {message.get('error')}\n{message.get('traceback', '')}")

    def _call(self, kind: str, **payload: Any) -> Any:
        if self.connection is None:
            raise RuntimeError("backend process is not running")
        call_id = uuid.uuid4().hex
        with self._lock:
            self.connection.send({"kind": kind, "call_id": call_id, **payload})
            message = self._get_result(self.config.batching.request_timeout_seconds)
            self._raise_if_failed(message)
            if message.get("kind") != "call_result" or message.get("call_id") != call_id:
                raise RuntimeError("backend call response did not match its request")
            return message.get("result")

    def count_tokens(self, text: str) -> int:
        return int(self._call("count_tokens", text=text))

    def count_tokens_many(self, texts: Sequence[str]) -> list[int]:
        return [int(value) for value in self._call("count_tokens_many", texts=list(texts))]

    def generate_many(self, requests: Iterable[GenerationRequest]) -> Iterator[BatchGenerationResult]:
        if self.connection is None:
            raise RuntimeError("backend process is not running")
        batch_id = uuid.uuid4().hex
        feeder_error: list[BaseException] = []
        window = threading.Condition()
        counters = {"submitted": 0, "completed": 0, "stopped": False}

        def feed() -> None:
            try:
                self.connection.send({"kind": "batch_start", "batch_id": batch_id})
                for index, request in enumerate(requests):
                    with window:
                        window.wait_for(
                            lambda: counters["stopped"]
                            or counters["submitted"] - counters["completed"] < self.config.batching.queue_capacity
                        )
                        if counters["stopped"]:
                            return
                    if request.request_id is None:
                        request = request.model_copy(update={"request_id": f"{batch_id}-{index:08d}"})
                    self.connection.send(
                        {"kind": "batch_item", "batch_id": batch_id, "request": request.model_dump(mode="json")}
                    )
                    with window:
                        counters["submitted"] += 1
                self.connection.send({"kind": "batch_end", "batch_id": batch_id})
            except BaseException as exc:
                feeder_error.append(exc)
                try:
                    self.connection.send({"kind": "batch_end", "batch_id": batch_id})
                except Exception:
                    pass

        with self._lock:
            feeder = threading.Thread(target=feed, name=f"backend-feeder-{batch_id[:8]}", daemon=True)
            feeder.start()
            try:
                while True:
                    message = self._get_result(self.config.batching.request_timeout_seconds)
                    self._raise_if_failed(message)
                    if message.get("batch_id") != batch_id:
                        raise RuntimeError("backend batch response did not match its request")
                    if message["kind"] == "batch_done":
                        break
                    if message["kind"] != "batch_result":
                        raise RuntimeError(f"unexpected backend batch message: {message['kind']}")
                    with window:
                        counters["completed"] += 1
                        window.notify_all()
                    yield BatchGenerationResult.model_validate(message["result"])
            finally:
                with window:
                    counters["stopped"] = True
                    window.notify_all()
                feeder.join(timeout=10)
            if feeder_error:
                raise RuntimeError(f"failed to submit backend batch: {feeder_error[0]}")

    def generate_json(self, request: GenerationRequest) -> BackendResponse:
        results = list(self.generate_many([request]))
        if len(results) != 1:
            raise RuntimeError("backend returned an invalid number of responses")
        result = results[0]
        if result.error is not None:
            raise RuntimeError(result.error)
        if result.response is None:
            raise RuntimeError("backend returned no response")
        return result.response

    def __exit__(self, *_args: Any) -> None:
        if self.connection is not None:
            try:
                self.connection.send({"kind": "close"})
            except (BrokenPipeError, EOFError):
                pass
        if self.process is not None:
            self.process.join(timeout=60)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=10)
        if self.connection is not None:
            self.connection.close()


register("backends", "fake", lambda config: FakeBackend(GenerationConfig.model_validate(config)))
register(
    "backends",
    "openai_compatible",
    lambda config: OpenAICompatibleBackend(GenerationConfig.model_validate(config)),
)
register(
    "backends",
    "openai_api",
    lambda config: __import__(
        "corpus2instruct.openai_api",
        fromlist=["OpenAIAPIBackend"],
    ).OpenAIAPIBackend(GenerationConfig.model_validate(config)),
)
register("backends", "vllm_local", lambda config: VLLMLocalBackend(GenerationConfig.model_validate(config)))
