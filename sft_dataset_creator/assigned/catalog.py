"""Revised task catalog for generation from externally assigned document-task pairs.

This module has no package imports so configuration, planning and the CLI can
load it without pulling the legacy prompt or backend modules.

Catalog numbers refer to the attachment agreed with the producer of the base:
historical IDs 13 (``short_answer``) and 10 (``structured_extraction``) are
variants of 2 (``closed_qa``) and 4 (``information_extraction``). With the two
new tasks the active catalog keeps 25 tasks.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


ASSIGNED_RECIPE = "assigned-v1"
ASSIGNED_PAIRS = "assigned_pairs"
CATALOG_VERSION = "cutia-catalog-v2"
BASELINE_RECIPE = "legacy-v3"

# Task IDs written by tools/dataset_task_labeler (taxonomy ``task-labels-v1``).
TASK_LABELS_V1_VERSION = "task-labels-v1"
TASK_LABELS_V1_IDS: tuple[str, ...] = (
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
)

# Historical IDs that stay interpretable when reading old runs, configurations
# and datasets. They resolve to the task that now hosts them as a variant.
TASK_ALIASES: dict[str, str] = {
    "short_answer": "closed_qa",
    "structured_extraction": "information_extraction",
}

NEW_TASKS: tuple[str, ...] = ("numerical_reasoning", "procedural_qa")

ACTIVE_TASKS: tuple[str, ...] = (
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
assert len(ACTIVE_TASKS) == 25

CATALOG_NUMBERS: dict[str, str] = {
    "definition": "1",
    "closed_qa": "2 + 13",
    "summarization": "3",
    "information_extraction": "4 + 10",
    "comparison": "5",
    "classification": "6",
    "timeline": "7",
    "rewrite": "8",
    "concept_explanation": "9",
    "fact_checking": "11",
    "taxonomy": "12",
    "didactic_explanation": "14",
    "reasoning": "15",
    "multiple_choice_exact": "16",
    "binary_qa_exact": "17",
    "textual_entailment": "18",
    "semantic_similarity": "19",
    "extractive_qa": "20",
    "causal_multiple_choice": "21",
    "brazilian_cultural_choice": "22",
    "fact_verification_exact": "23",
    "sentiment_exact": "24",
    "intent_classification": "25",
    "numerical_reasoning": "nova",
    "procedural_qa": "nova",
}
assert tuple(CATALOG_NUMBERS) == ACTIVE_TASKS

# Every ID a base contract may declare: active tasks plus historical aliases.
KNOWN_BASE_IDS: frozenset[str] = frozenset((*ACTIVE_TASKS, *TASK_ALIASES))

# ``task-labels-v2`` labels the revised catalog directly: the merged IDs are
# gone and the two new tasks are present.
TASK_LABELS_V2_VERSION = "task-labels-v2"
TASK_LABELS_V2_IDS: tuple[str, ...] = ACTIVE_TASKS

KNOWN_BASE_CONTRACTS: dict[str, tuple[str, ...]] = {
    TASK_LABELS_V1_VERSION: TASK_LABELS_V1_IDS,
    TASK_LABELS_V2_VERSION: TASK_LABELS_V2_IDS,
}

DIFFICULTY_CYCLE: tuple[str, ...] = ("easy", "medium", "medium", "hard")
DIFFICULTIES: frozenset[str] = frozenset(DIFFICULTY_CYCLE)

# MASSIVE scenario registry (18 scenarios in the upstream code, ``cooking``
# included although the textual description omits it). The schema enum and
# the visible label list are both generated from this registry.
INTENT_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("alarm", "alarme"),
    ("audio", "áudio"),
    ("calendar", "calendário"),
    ("cooking", "culinária"),
    ("datetime", "data/hora"),
    ("email", "email"),
    ("general", "geral"),
    ("iot", "IoT"),
    ("lists", "listas"),
    ("music", "música"),
    ("news", "notícias"),
    ("play", "tocar/jogar"),
    ("qa", "perguntas e respostas"),
    ("recommendation", "recomendação"),
    ("social", "social"),
    ("takeaway", "entrega"),
    ("transport", "transporte"),
    ("weather", "clima"),
)
assert len(INTENT_SCENARIOS) == 18
INTENT_LABELS: tuple[str, ...] = tuple(label for _scenario, label in INTENT_SCENARIOS)

# Semantic states and the label profiles that display them.
ENTAILMENT_LABELS: dict[str, dict[str, str]] = {
    "binaria": {"implicacao": "Sim", "contradicao": "Não", "neutra": "Não"},
    "ternaria": {"implicacao": "Implicação", "contradicao": "Contradição", "neutra": "Nenhuma"},
}
FACT_VERIFICATION_LABELS: dict[str, dict[str, str]] = {
    # Public VitaminC template.
    "sim_nao_nenhuma": {"suportada": "Sim", "refutada": "Não", "insuficiente": "Nenhuma"},
    # Local form, available when the visible instruction asks for these labels.
    "verdadeiro_falso_nenhum": {
        "suportada": "Verdadeiro",
        "refutada": "Falso",
        "insuficiente": "Nenhum",
    },
}
SENTIMENT_LABELS: dict[str, tuple[str, ...]] = {
    "binaria": ("positiva", "negativa"),
    "ternaria": ("positiva", "neutra", "negativa"),
}
CHOICE_LETTERS: tuple[str, ...] = ("A", "B", "C", "D", "E")


def _product(**axes: Sequence[Any]) -> list[dict[str, Any]]:
    combos: list[dict[str, Any]] = [{}]
    for name, values in axes.items():
        combos = [{**combo, name: value} for combo in combos for value in values]
    return combos


# Variant spaces. The planner cycles each task through a seeded permutation of
# its space, so classes, arities and formats stay balanced across documents.
VARIANT_SPACES: dict[str, tuple[dict[str, Any], ...]] = {
    "definition": ({},),
    "closed_qa": ({"passagem": "sem"}, {"passagem": "com"}),
    "summarization": (
        {"limite_palavras": 0},
        {"limite_palavras": 0},
        {"limite_palavras": 50},
        {"limite_palavras": 80},
    ),
    "information_extraction": ({"formato": "pares"}, {"formato": "objeto_json"}),
    "comparison": ({},),
    "classification": ({},),
    "timeline": ({},),
    "rewrite": (
        {"transformacao": "encurtar"},
        {"transformacao": "registro"},
        {"transformacao": "duas_frases"},
    ),
    "concept_explanation": ({},),
    "fact_checking": ({"veredito": "verdadeira"}, {"veredito": "falsa"}),
    "taxonomy": ({},),
    "didactic_explanation": ({},),
    "reasoning": ({"justificativa": "nao"}, {"justificativa": "sim"}),
    "multiple_choice_exact": tuple(
        _product(opcoes=(4, 5), resposta=("letra", "letra_ponto"))
    ),
    "binary_qa_exact": ({"resposta": "Sim"}, {"resposta": "Não"}),
    "textual_entailment": (
        {"modo": "binaria", "alvo": "implicacao"},
        {"modo": "binaria", "alvo": "nao_implicacao"},
        {"modo": "ternaria", "alvo": "implicacao"},
        {"modo": "ternaria", "alvo": "contradicao"},
        {"modo": "ternaria", "alvo": "neutra"},
    ),
    "semantic_similarity": tuple({"nota": score} for score in (1, 2, 3, 4, 5)),
    "extractive_qa": ({},),
    "causal_multiple_choice": tuple(
        _product(pergunta=("causa", "efeito"), resposta=("letra", "letra_ponto"))
    ),
    "brazilian_cultural_choice": ({"resposta": "letra"}, {"resposta": "letra_ponto"}),
    "fact_verification_exact": tuple(
        _product(
            estado=("suportada", "refutada", "insuficiente"),
            rotulos=tuple(FACT_VERIFICATION_LABELS),
        )
    ),
    "sentiment_exact": ({"modo": "binaria"}, {"modo": "ternaria"}),
    "intent_classification": ({},),
    "numerical_reasoning": (
        {"operacao": "diferenca"},
        {"operacao": "proporcao"},
        {"operacao": "variacao_percentual"},
    ),
    "procedural_qa": ({},),
}
assert tuple(VARIANT_SPACES) == ACTIVE_TASKS

DEFAULT_VARIANT_KEY = "padrao"


def variant_key(params: Mapping[str, Any]) -> str:
    """Return the stable textual key stored in ``slots.variant``."""

    if not params:
        return DEFAULT_VARIANT_KEY
    return ";".join(f"{name}={params[name]}" for name in sorted(params))


def variant_params(task: str, key: str | None) -> dict[str, Any]:
    """Resolve a stored key back to its parameters, validating it for ``task``."""

    space = VARIANT_SPACES[task]
    wanted = key or DEFAULT_VARIANT_KEY
    for params in space:
        if variant_key(params) == wanted:
            return dict(params)
    raise ValueError(f"unknown variant {wanted!r} for task {task!r}")


def variant_keys(task: str) -> list[str]:
    return list(dict.fromkeys(variant_key(params) for params in VARIANT_SPACES[task]))


def stable_int(*parts: object) -> int:
    digest = hashlib.sha256(":".join(str(part) for part in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class VariantScheduler:
    """Deterministic, per-task balanced assignment of variants and difficulty."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._counters: dict[str, int] = {}
        self._orders: dict[str, list[int]] = {}
        self._difficulty_orders: dict[str, list[int]] = {}

    def _order(self, cache: dict[str, list[int]], task: str, size: int, salt: str) -> list[int]:
        order = cache.get(task)
        if order is None:
            order = list(range(size))
            random.Random(stable_int(self.seed, salt, task)).shuffle(order)
            cache[task] = order
        return order

    def next(self, task: str) -> tuple[str, str]:
        position = self._counters.get(task, 0)
        self._counters[task] = position + 1
        space = VARIANT_SPACES[task]
        variant = space[self._order(self._orders, task, len(space), "variant")[position % len(space)]]
        difficulty_order = self._order(
            self._difficulty_orders, task, len(DIFFICULTY_CYCLE), "difficulty"
        )
        difficulty = DIFFICULTY_CYCLE[difficulty_order[position % len(DIFFICULTY_CYCLE)]]
        return variant_key(variant), difficulty


@dataclass(frozen=True)
class ResolvedTask:
    task: str
    source_ids: tuple[str, ...]


def validate_base_task_ids(task_ids: Iterable[str]) -> list[str]:
    values = [str(item).strip() for item in task_ids]
    if not values:
        raise ValueError("the base contract must declare at least one task id")
    if len(set(values)) != len(values):
        raise ValueError("the base contract declares duplicate task ids")
    unknown = sorted(set(values) - KNOWN_BASE_IDS)
    if unknown:
        raise ValueError(f"the base contract declares unknown task id(s): {', '.join(unknown)}")
    return values


def active_tasks_for_contract(task_ids: Iterable[str]) -> list[str]:
    """Tasks that a base with these IDs can activate, in catalog order."""

    resolved = {TASK_ALIASES.get(item, item) for item in task_ids}
    return [task for task in ACTIVE_TASKS if task in resolved]


def resolve_assigned_tasks(values: Sequence[str], allowed_ids: Iterable[str]) -> list[ResolvedTask]:
    """Map a row's assigned IDs to catalog tasks, resolving aliases and duplicates.

    ``allowed_ids`` is the base contract. An ID outside it is an input error:
    the generator never adds or substitutes a task for the document.
    """

    allowed = set(allowed_ids)
    sources: dict[str, list[str]] = {}
    for value in values:
        if value not in allowed:
            raise KeyError(value)
        task = TASK_ALIASES.get(value, value)
        sources.setdefault(task, [])
        if value not in sources[task]:
            sources[task].append(value)
    return [
        ResolvedTask(task=task, source_ids=tuple(sources[task]))
        for task in ACTIVE_TASKS
        if task in sources
    ]
