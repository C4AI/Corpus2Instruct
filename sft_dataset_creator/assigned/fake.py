"""Deterministic fake envelopes for ``assigned-v1`` requests.

The fake reads only the generator request (``source_excerpt`` and
``variante``) and returns a format-valid envelope. It is a plumbing double for
tests and smoke runs: the content is synthetic and makes no factual claim.
"""

from __future__ import annotations

import json
import re
from typing import Any

from sft_dataset_creator.models import GenerationRequest


_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")
_WORD = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ-]{3,}")


def _user_payload(request: GenerationRequest) -> dict[str, Any]:
    for message in reversed(request.messages):
        if message.role == "user":
            try:
                value = json.loads(message.content)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(value, dict):
                return value
    return {}


def _sentences(text: str) -> list[str]:
    return [item.strip() for item in _SENTENCE.findall(text) if len(item.strip().split()) >= 3]


def _words(text: str) -> list[str]:
    seen: dict[str, str] = {}
    for word in _WORD.findall(text):
        seen.setdefault(word.casefold(), word)
    return list(seen.values())


def _ensure_period(text: str) -> str:
    text = text.rstrip(" ,;:")
    return text if text.endswith((".", "!", "?")) else f"{text}."


def _inapplicable() -> dict[str, Any]:
    return {"applicable": False, "reason": "insufficient_source_support"}


def _options(words: list[str], count: int) -> list[dict[str, Any]] | None:
    if len(words) < count:
        return None
    return [
        {"id": f"opcao-{index + 1}", "text": f"Termo {word}", "is_correct": index == 0}
        for index, word in enumerate(words[:count])
    ]


def fake_assigned_payload(request: GenerationRequest) -> dict[str, Any]:
    return fake_assigned_envelope(request.task, _user_payload(request))


def fake_assigned_envelope(task: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Format-valid envelope for one task from the generator's user JSON."""

    excerpt = str(payload.get("source_excerpt") or "")
    params: dict[str, Any] = dict(payload.get("variante") or {})
    sentences = _sentences(excerpt)
    words = _words(excerpt)
    if not sentences or len(words) < 5:
        return _inapplicable()
    first = _ensure_period(sentences[0])
    subject = str(payload.get("titulo") or words[0])
    passage = " ".join(_ensure_period(item) for item in sentences[:3])
    base = {"applicable": True, "risk": "low"}

    if task in {"definition", "concept_explanation"}:
        return {**base, "instruction": f"Explique o que é {subject}.", "output": first}
    if task == "didactic_explanation":
        return {
            **base,
            "audience": "um estudante do ensino médio",
            "instruction": f"Explique {subject} para um estudante do ensino médio.",
            "output": first,
        }
    if task == "closed_qa":
        answer = " ".join(first.split()[:12])
        if params.get("passagem") == "com":
            return {**base, "passage": first, "question": f"O que se afirma sobre {subject}?", "answer": answer}
        return {**base, "question": f"O que se sabe sobre {subject}?", "answer": answer}
    if task == "procedural_qa":
        return {**base, "passage": passage, "question": "Quais são as etapas descritas?", "answer": first}
    if task == "summarization":
        limit = int(params.get("limite_palavras") or 0) or 40
        size = min(limit, max(1, len(passage.split()) - 1), 20)
        return {
            **base,
            "passage": passage,
            "instruction": f"Resuma o trecho sobre {subject}.",
            "output": _ensure_period(" ".join(passage.split()[:size])),
        }
    if task == "information_extraction":
        json_keys = params.get("formato") == "objeto_json"
        return {
            **base,
            "passage": first,
            "instruction": f"Extraia os dados sobre {subject}.",
            "fields": [
                {"key": "tema" if json_keys else "Tema", "value": subject},
                {"key": "termo" if json_keys else "Termo", "value": words[1]},
            ],
        }
    if task == "comparison":
        return {
            **base,
            "passage": passage,
            "entity_a": words[0],
            "entity_b": words[1],
            "axis": "papel no texto",
            "instruction": f"Compare {words[0]} e {words[1]} quanto ao papel no texto.",
            "output": f"{words[0]} e {words[1]} aparecem no mesmo trecho com papéis diferentes.",
        }
    if task == "classification":
        return {
            **base,
            "item": first,
            "instruction": "Classifique o tipo deste trecho.",
            "labels": ["informativo", "opinativo", "instrucional"],
            "answer": "informativo",
        }
    if task == "timeline":
        dated = []
        for sentence in sentences:
            match = re.search(r"(?<!\d)(1[0-9]{3}|20[0-9]{2})(?!\d)", sentence)
            if match:
                dated.append((int(match.group(1)), _ensure_period(sentence)))
        dated = sorted(dict(dated).items())[:5]
        if len(dated) < 2:
            return _inapplicable()
        return {
            **base,
            "passage": " ".join(sentence for _year, sentence in dated),
            "event_count": len(dated),
            "events": [
                {"date": str(year), "event": sentence.rstrip(".")} for year, sentence in dated
            ],
        }
    if task == "rewrite":
        transformation = params.get("transformacao")
        tokens = first.rstrip(".").split()
        if transformation == "duas_frases":
            if len(tokens) < 4:
                return _inapplicable()
            half = len(tokens) // 2
            second = " ".join(tokens[half:])
            output = f"{' '.join(tokens[:half])}. {second[0].upper()}{second[1:]}."
            instruction = "Reescreva o texto em exatamente duas frases."
        elif transformation == "encurtar":
            if len(tokens) < 3:
                return _inapplicable()
            output = _ensure_period(" ".join(tokens[:-1]))
            instruction = "Reescreva o texto de forma mais curta."
        else:
            output = f"Em linguagem simples: {first}"
            instruction = "Reescreva o texto em linguagem simples."
        return {**base, "original": first, "instruction": instruction, "output": output}
    if task == "fact_checking":
        verdict = params["veredito"]
        claim = first if verdict == "verdadeira" else f"Nunca se afirmou que {first[0].lower()}{first[1:]}"
        return {
            **base,
            "context": first,
            "claim": claim,
            "verdict": verdict,
            "justification": f"O contexto diz: {first}",
        }
    if task == "taxonomy":
        items = words[:4]
        return {
            **base,
            "axis": "posição no trecho",
            "items": items,
            "categories": [
                {"name": "início", "items": items[:2]},
                {"name": "continuação", "items": items[2:]},
            ],
        }
    if task == "reasoning":
        return {
            **base,
            "context": passage,
            "question": f"Que conclusão se tira sobre {subject}?",
            "conclusion": first,
            "justification": (
                f"1. A premissa relevante informa: {first}\n"
                f"2. A pergunta pede uma conclusão sobre {subject}; a informação da premissa "
                "se aplica diretamente a esse assunto.\n"
                "3. A conclusão conserva a relação afirmada na premissa e seus qualificadores, "
                "sem introduzir causas, datas ou condições que o contexto não informa.\n"
                "4. Ao confrontar a conclusão com a premissa, a afirmação relevante permanece "
                "a mesma; portanto a conclusão está sustentada pelo dado apresentado."
            ),
        }
    if task == "multiple_choice_exact":
        options = _options(words, int(params["opcoes"]))
        if options is None:
            return _inapplicable()
        return {
            **base,
            "question": f"Qual termo está ligado a {subject}?",
            "options": options,
            "correct_option_id": "opcao-1",
        }
    if task == "causal_multiple_choice":
        options = _options(words, 4)
        if options is None:
            return _inapplicable()
        return {
            **base,
            "question": f"Qual termo indica a {params['pergunta']} descrita sobre {subject}?",
            "direction": params["pergunta"],
            "options": options,
            "correct_option_id": "opcao-1",
        }
    if task == "brazilian_cultural_choice":
        options = _options(words, 5) or _options(words, 4)
        if options is None:
            return _inapplicable()
        return {
            **base,
            "question": f"Qual termo está ligado a {subject} no Brasil?",
            "options": options,
            "correct_option_id": "opcao-1",
        }
    if task == "binary_qa_exact":
        return {
            **base,
            "passage": first,
            "question": f"O trecho trata de {words[0]}?",
            "answer": params["resposta"],
        }
    if task == "textual_entailment":
        target = params["alvo"]
        relation = "neutra" if target == "nao_implicacao" else target
        hypothesis = {
            "implicacao": first,
            "contradicao": f"Nunca se afirmou que {first[0].lower()}{first[1:]}",
            "neutra": f"{words[0]} tem mais de mil anos.",
        }[relation]
        return {**base, "premise": first, "hypothesis": hypothesis, "relation": relation}
    if task == "semantic_similarity":
        score = int(params["nota"])
        second = first if score == 5 else f"Uma frase de nota {score} sobre {words[0]}."
        return {**base, "sentence_1": first, "sentence_2": second, "score": score}
    if task == "extractive_qa":
        return {**base, "passage": first, "question": f"Qual termo do trecho começa por {words[0][0]}?", "answer": words[0]}
    if task == "fact_verification_exact":
        state = params["estado"]
        claim = {
            "suportada": first,
            "refutada": f"Nunca se afirmou que {first[0].lower()}{first[1:]}",
            "insuficiente": f"{words[0]} tem mais de mil anos.",
        }[state]
        return {**base, "context": first, "claim": claim, "state": state}
    if task == "sentiment_exact":
        if params["modo"] == "binaria":
            return {**base, "text": f"Gostei muito de ler sobre {subject}.", "polarity": "positiva"}
        return {**base, "text": first, "polarity": "neutra"}
    if task == "intent_classification":
        return {**base, "utterance": f"Quero saber mais sobre {subject}", "scenario": "perguntas e respostas"}
    if task == "numerical_reasoning":
        operation = params["operacao"]
        questions = {
            "diferenca": "Quantos itens a mais houve no segundo período?",
            "proporcao": "Que porcentagem do segundo valor o primeiro representa?",
            "variacao_percentual": "Qual foi a variação percentual entre os períodos?",
        }
        return {
            **base,
            "statement": f"Um registro sobre {subject} indica 40 itens em um período e 50 no seguinte. {questions[operation]}",
            "operation": {
                "operacao": operation,
                "valor_a": 40,
                "valor_b": 50,
                "unidade": "itens" if operation == "diferenca" else "",
                "casas_decimais": 0,
            },
        }
    raise ValueError(f"fake backend does not implement assigned task {task!r}")
