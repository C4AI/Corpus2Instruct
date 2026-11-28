"""The 25 SFT tasks, their applicability rubrics and the label encodings.

The task names and their order mirror the generator's active catalog,
``sft_dataset_creator.assigned.catalog.ACTIVE_TASKS`` (``cutia-catalog-v2``).
This package stays installable on its own, so the names are duplicated here and
a test checks that both lists stay identical.

``task-labels-v2`` follows that catalog: ``short_answer`` is now a variant of
``closed_qa`` and ``structured_extraction`` a variant of
``information_extraction`` (their criteria merged), and ``numerical_reasoning``
and ``procedural_qa`` are new. The other 21 criteria are unchanged from
``task-labels-v1``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


TAXONOMY_VERSION = "task-labels-v2"

TASK_NAMES: tuple[str, ...] = (
    "definition",
    "closed_qa",
    "summarization",
    "information_extraction",
    "comparison",
    "classification",
    "timeline",
    "rewrite",
    "concept_explanation",
    "fact_checking",
    "taxonomy",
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
    "numerical_reasoning",
    "procedural_qa",
)
TASK_COUNT = len(TASK_NAMES)
TASK_INDEX = {name: index for index, name in enumerate(TASK_NAMES)}

INAPPLICABLE = "0"
APPLICABLE = "1"
UNCERTAIN = "2"

# vLLM matches structured-output regexes against the whole completion, so the
# pattern needs no anchors. The plan writes it as ^[012]{25}$.
MASK_REGEX = "[012]{%d}" % TASK_COUNT
_MASK_FULLMATCH = re.compile(r"[012]{%d}" % TASK_COUNT)

_ID = r"(?:[1-9]|1[0-9]|2[0-5])"
_ID_LIST = r"\[(?:%s(?:,%s){0,24})?\]" % (_ID, _ID)
IDS_REGEX = r'\{"a":%s,"u":%s\}' % (_ID_LIST, _ID_LIST)
_IDS_FULLMATCH = re.compile(IDS_REGEX)

# Anchored format: the grammar writes each task name and the model only picks
# the digit. Small models lose track of positions in a bare 25-digit mask.
NAMED_REGEX = "\n".join(f"{name}=[012]" for name in TASK_NAMES)
_NAMED_LINE = re.compile(r"([a-z_]+)=([012])")

OUTPUT_FORMATS = ("mask", "ids", "named")


@dataclass(frozen=True)
class TaskRubric:
    number: int
    name: str
    criterion: str


_CRITERIA: dict[str, str] = {
    "definition": (
        "Há um termo, conceito ou entidade central cuja definição ou função essencial "
        "está explícita, permitindo defini-lo com precisão."
    ),
    "closed_qa": (
        "Há pelo menos um fato explícito e não trivial (um nome, número, data ou "
        "expressão curta) que responde a uma pergunta fechada com uma única resposta "
        "breve e inequívoca."
    ),
    "summarization": (
        "Há vários fatos ou ideias relacionados sobre um tema, suficientes para um "
        "resumo focado e útil; frase isolada ou lista solta não basta."
    ),
    "information_extraction": (
        "Há pelo menos dois atributos factuais explícitos e estáveis (nomes, datas, "
        "locais, números, cargos, quantidades) extraíveis em campos, como pares "
        "Campo = valor ou um objeto JSON."
    ),
    "comparison": (
        "Há pelo menos dois elementos (entidades, períodos, conceitos ou opções) com "
        "informação sobre ambos numa mesma dimensão, permitindo compará-los."
    ),
    "classification": (
        "Há um item que pode receber um rótulo ou categoria inequívoca a partir de "
        "uma propriedade explicitamente declarada."
    ),
    "timeline": (
        "Há pelo menos quatro eventos distintos com datas explícitas (ano, mês ou "
        "dia) que formam uma sequência cronológica útil."
    ),
    "rewrite": (
        "Há pelo menos uma frase completa, informativa e autossuficiente que pode ser "
        "reescrita (mais concisa, outro registro ou outra ordem) mantendo o sentido."
    ),
    "concept_explanation": (
        "Há um conceito cujas partes, componentes ou mecanismo, e a relação entre "
        "eles, estão explícitos."
    ),
    "fact_checking": (
        "Há uma afirmação factual concreta que pode ser confirmada ou refutada "
        "diretamente por um trecho decisivo."
    ),
    "taxonomy": (
        "Há pelo menos três entidades que podem ser agrupadas em categorias "
        "explícitas, coerentes e do mesmo nível de abstração."
    ),
    "didactic_explanation": (
        "Há um conceito, processo ou fenômeno com elementos e conexões suficientes "
        "para uma explicação pedagógica completa."
    ),
    "reasoning": (
        "Há pelo menos dois fatos explícitos que, combinados ou ordenados, levam a "
        "uma conclusão qualitativa não trivial (ordem, compatibilidade ou relação), "
        "sem conhecimento externo nem cálculo derivado."
    ),
    "multiple_choice_exact": (
        "Há pelo menos quatro entidades reais da mesma categoria no texto, e só uma "
        "satisfaz uma relação concreta, permitindo alternativas A–D."
    ),
    "binary_qa_exact": (
        "Há uma passagem com um fato decisivo que permite uma pergunta respondida "
        "exatamente com Sim ou Não."
    ),
    "textual_entailment": (
        "Há uma frase factual que serve de premissa para uma hipótese implicada, "
        "contradita ou não decidida por ela."
    ),
    "semantic_similarity": (
        "Há pelo menos duas sentenças sobre o mesmo tema cuja semelhança de sentido "
        "pode ser avaliada de 1 a 5."
    ),
    "extractive_qa": (
        "Há um trecho curto e contíguo que responde literalmente a uma pergunta, "
        "dentro de uma passagem que pode ser mostrada ao usuário."
    ),
    "causal_multiple_choice": (
        "Há uma relação causal explícita (porque, devido a, em razão de, por isso, "
        "causou, provocou, resultou, levou a, permitiu, contribuiu ou decorreu) e "
        "outros fatos reais para três distratores plausíveis; mera sequência "
        "temporal (depois de, após, quando, em seguida) não basta."
    ),
    "brazilian_cultural_choice": (
        "O texto trata inequivocamente do Brasil (cultura, história, geografia, "
        "sociedade ou cidadania), com marcador explícito de brasilidade e pelo menos "
        "cinco opções reais da mesma categoria para alternativas A–E."
    ),
    "fact_verification_exact": (
        "Há um contexto factual suficiente para julgar uma afirmação como "
        "Verdadeiro, Falso ou Nenhum usando apenas esse contexto."
    ),
    "sentiment_exact": (
        "Há linguagem avaliativa ou opinativa explícita (elogio, crítica, juízo de "
        "valor ou emoção expressa) cuja polaridade pode ser classificada; texto "
        "apenas descritivo ou enciclopédico não basta."
    ),
    "intent_classification": (
        "O tema sustenta naturalmente um pedido a um assistente virtual com intenção "
        "específica (música, culinária, clima, transporte, notícias, calendário, "
        "alarme, data/hora, listas, e-mail, entrega, áudio, IoT, tocar/jogar, social "
        "ou recomendação); as intenções geral e perguntas e respostas não bastam."
    ),
    "numerical_reasoning": (
        "Há pelo menos dois valores numéricos explícitos da mesma grandeza e unidade "
        "(quantidades, preços, populações, distâncias, durações, percentuais) que "
        "permitem um cálculo verificável, como diferença, proporção ou variação "
        "percentual, cujo resultado não está escrito no texto."
    ),
    "procedural_qa": (
        "Há um procedimento descrito com etapas, ordem ou condições explícitas "
        "(instruções, receita, manual, regulamento, processo técnico ou "
        "administrativo), permitindo perguntar sobre uma etapa, sua ordem ou uma "
        "condição."
    ),
}

assert tuple(_CRITERIA) == TASK_NAMES

RUBRICS: tuple[TaskRubric, ...] = tuple(
    TaskRubric(number=index + 1, name=name, criterion=_CRITERIA[name])
    for index, name in enumerate(TASK_NAMES)
)


def taxonomy_payload() -> dict[str, object]:
    return {
        "version": TAXONOMY_VERSION,
        "tasks": [
            {"number": rubric.number, "name": rubric.name, "criterion": rubric.criterion}
            for rubric in RUBRICS
        ],
    }


def taxonomy_fingerprint() -> str:
    encoded = json.dumps(taxonomy_payload(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class InvalidLabelOutput(ValueError):
    """Raised when a model completion cannot be decoded into a label mask."""


def parse_mask(text: str) -> str:
    value = text.strip()
    if not _MASK_FULLMATCH.fullmatch(value):
        raise InvalidLabelOutput(f"expected {TASK_COUNT} digits 0/1/2, got {text[:80]!r}")
    return value


def parse_ids(text: str) -> str:
    value = text.strip()
    if not _IDS_FULLMATCH.fullmatch(value):
        raise InvalidLabelOutput(f"expected compact JSON of task ids, got {text[:120]!r}")
    payload = json.loads(value)
    applicable = set(payload["a"])
    uncertain = set(payload["u"])
    mask = [INAPPLICABLE] * TASK_COUNT
    for number in applicable:
        mask[number - 1] = APPLICABLE
    # A task listed as both applicable and uncertain stays uncertain: the model
    # did not commit to it, so it goes to review like any other uncertain task.
    for number in uncertain:
        mask[number - 1] = UNCERTAIN
    return "".join(mask)


def parse_named(text: str) -> str:
    lines = text.strip().splitlines()
    if len(lines) != TASK_COUNT:
        raise InvalidLabelOutput(f"expected {TASK_COUNT} name=digit lines, got {len(lines)}")
    digits = []
    for name, line in zip(TASK_NAMES, lines, strict=True):
        match = _NAMED_LINE.fullmatch(line.strip())
        if match is None or match.group(1) != name:
            raise InvalidLabelOutput(f"expected {name}=<0|1|2>, got {line[:80]!r}")
        digits.append(match.group(2))
    return "".join(digits)


def mask_to_named(mask: str) -> str:
    parse_mask(mask)
    return "\n".join(f"{name}={value}" for name, value in zip(TASK_NAMES, mask, strict=True))


def parse_output(text: str, output_format: str) -> str:
    if output_format == "mask":
        return parse_mask(text)
    if output_format == "ids":
        return parse_ids(text)
    if output_format == "named":
        return parse_named(text)
    raise ValueError(f"unknown output format: {output_format}")


def output_regex(output_format: str) -> str:
    if output_format == "mask":
        return MASK_REGEX
    if output_format == "ids":
        return IDS_REGEX
    if output_format == "named":
        return NAMED_REGEX
    raise ValueError(f"unknown output format: {output_format}")


def mask_to_ids_json(mask: str) -> str:
    """Render a mask in the compact ids format (used by tests and the fake backend)."""
    parse_mask(mask)
    applicable = [index + 1 for index, value in enumerate(mask) if value == APPLICABLE]
    uncertain = [index + 1 for index, value in enumerate(mask) if value == UNCERTAIN]
    return json.dumps({"a": applicable, "u": uncertain}, separators=(",", ":"))


def needs_review(mask: str) -> bool:
    return UNCERTAIN in mask


def merge_review(primary_mask: str, review_mask: str) -> tuple[str, tuple[int, ...]]:
    """Resolve the primary model's uncertain positions with the reviewer's decisions.

    Positions the primary model decided (0 or 1) are kept. Uncertain positions
    take the reviewer's value. Returns the merged mask and the positions that
    remain uncertain after review; those stay out of the published list.
    """

    parse_mask(primary_mask)
    parse_mask(review_mask)
    merged: list[str] = []
    unresolved: list[int] = []
    for index, (first, second) in enumerate(zip(primary_mask, review_mask, strict=True)):
        if first != UNCERTAIN:
            merged.append(first)
            continue
        merged.append(second)
        if second == UNCERTAIN:
            unresolved.append(index)
    return "".join(merged), tuple(unresolved)


def mask_to_tasks(mask: str) -> list[str]:
    """Convert a final mask to the canonical list of applicable task names.

    Uncertain positions are excluded, as the plan requires for decisions that
    stay uncertain after review.
    """

    parse_mask(mask)
    return [TASK_NAMES[index] for index, value in enumerate(mask) if value == APPLICABLE]


def tasks_to_mask(tasks: Iterable[str]) -> str:
    values = list(tasks)
    validate_task_list(values)
    mask = [INAPPLICABLE] * TASK_COUNT
    for name in values:
        mask[TASK_INDEX[name]] = APPLICABLE
    return "".join(mask)


def validate_task_list(values: Sequence[str]) -> None:
    """Check that a published list is canonical: known names, no duplicates, fixed order."""

    seen: set[str] = set()
    previous = -1
    for name in values:
        if name not in TASK_INDEX:
            raise ValueError(f"unknown task name: {name!r}")
        if name in seen:
            raise ValueError(f"duplicate task name: {name!r}")
        position = TASK_INDEX[name]
        if position < previous:
            raise ValueError("task names are not in canonical order")
        seen.add(name)
        previous = position
