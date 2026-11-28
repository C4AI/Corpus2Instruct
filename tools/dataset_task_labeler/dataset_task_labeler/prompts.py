"""Classifier prompt and token-exact prompt rendering.

All fixed instructions (role, scale and the 25 rubrics in canonical order) live
in the system message, so every request shares one prefix. The document goes
last. ``PromptRenderer`` tokenizes the prefix and suffix once and concatenates
the document tokens between them, which keeps the prefix token-identical across
documents and lets vLLM's prefix cache reuse it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from dataset_task_labeler.taxonomy import RUBRICS, TASK_COUNT, taxonomy_fingerprint


PROMPT_VERSION = "task-labels-prompt-v2"

_SYSTEM_HEADER = """\
Você é um anotador especialista de dados para fine-tuning supervisionado (SFT) em português do Brasil.

Leia o documento enviado pelo usuário e decida, para cada uma das 25 tarefas abaixo, se o documento sozinho oferece material suficiente para criar um exemplo de alta qualidade dessa tarefa, sem conhecimento externo.

Escala:
0 = inaplicável: o documento não contém o que o critério exige.
1 = aplicável: o critério é claramente satisfeito por conteúdo explícito do documento.
2 = incerta: há indícios, mas não é possível decidir com segurança.

Regras:
- Julgue somente o conteúdo explícito do documento.
- Avalie cada tarefa de forma independente; várias tarefas podem ser aplicáveis ao mesmo documento.
- Texto truncado, corrompido, repetitivo ou sem conteúdo informativo (menus, listas de links, palavras soltas) recebe 0 na maioria das tarefas.
- Use 2 apenas quando houver dúvida real.

Tarefas (número. nome: critério de aplicabilidade):"""

_OUTPUT_RULES = {
    "mask": (
        "Formato da resposta: exatamente 25 dígitos (0, 1 ou 2), sem espaços nem separadores. "
        "O 1º dígito corresponde à tarefa 1, o 2º à tarefa 2, e assim por diante até o 25º, "
        "que corresponde à tarefa 25."
    ),
    "ids": (
        'Formato da resposta: JSON compacto {"a":[...],"u":[...]}, com os números das tarefas '
        'aplicáveis em "a" e os das incertas em "u", em ordem crescente e sem espaços. '
        "Tarefas ausentes das duas listas são inaplicáveis."
    ),
    "named": (
        "Formato da resposta: 25 linhas, uma por tarefa e na ordem das tarefas, no formato nome=dígito "
        "(0, 1 ou 2), sem espaços. Decida cada linha pelo critério daquela tarefa."
    ),
}

_USER_TEMPLATE = "Documento:\n<documento>\n{document}\n</documento>\n\n{reminder}"

_REMINDERS = {
    "mask": "Responda somente com os 25 dígitos, na ordem das tarefas 1 a 25.",
    "ids": 'Responda somente com o JSON {"a":[...],"u":[...]}.',
    "named": "Responda somente com as 25 linhas nome=dígito, na ordem das tarefas 1 a 25.",
}

# A private-use code point never appears in the corpus text we render, so the
# chat template can be split around it unambiguously.
_SENTINEL = "DOCUMENT"


def system_prompt(output_format: str) -> str:
    if output_format not in _OUTPUT_RULES:
        raise ValueError(f"unknown output format: {output_format}")
    lines = [_SYSTEM_HEADER]
    lines.extend(f"{rubric.number}. {rubric.name}: {rubric.criterion}" for rubric in RUBRICS)
    lines.append("")
    lines.append(_OUTPUT_RULES[output_format])
    return "\n".join(lines)


def document_block(title: str | None, text: str) -> str:
    """The exact classifier input for one row. Its hash drives deduplication."""

    clean_title = (title or "").strip()
    if clean_title:
        return f"Título: {clean_title}\n\n{text}"
    return text


def user_message(document: str, output_format: str) -> str:
    return _USER_TEMPLATE.format(document=document, reminder=_REMINDERS[output_format])


def messages(document: str, output_format: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt(output_format)},
        {"role": "user", "content": user_message(document, output_format)},
    ]


def prompt_fingerprint(output_format: str) -> str:
    payload = {
        "version": PROMPT_VERSION,
        "system": system_prompt(output_format),
        "user": user_message(_SENTINEL, output_format),
        "taxonomy": taxonomy_fingerprint(),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RenderedPrompt:
    token_ids: list[int]
    document_tokens: int

    @property
    def total_tokens(self) -> int:
        return len(self.token_ids)


class PromptRenderer:
    """Render classifier prompts as token ids with a fixed, cacheable prefix."""

    def __init__(
        self,
        tokenizer: Any,
        output_format: str,
        *,
        chat_template_kwargs: dict[str, Any] | None = None,
        answer_prefix: str = "",
    ) -> None:
        self.tokenizer = tokenizer
        self.output_format = output_format
        rendered = tokenizer.apply_chat_template(
            messages(_SENTINEL, output_format),
            tokenize=False,
            add_generation_prompt=True,
            **(chat_template_kwargs or {}),
        )
        if not isinstance(rendered, str) or rendered.count(_SENTINEL) != 1:
            raise RuntimeError("chat template did not render the document placeholder exactly once")
        self.prefix_text, self.suffix_text = rendered.split(_SENTINEL)
        # E.g. " to=user<|message|>" for Muse Glimmer: the answer starts on the final channel, with no reasoning.
        self.suffix_text += answer_prefix
        self.prefix_ids = self._encode(self.prefix_text)
        self.suffix_ids = self._encode(self.suffix_text)
        self.overhead_tokens = len(self.prefix_ids) + len(self.suffix_ids)

    def _encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def render_many(self, documents: Sequence[str]) -> list[RenderedPrompt]:
        if not documents:
            return []
        encoded = self.tokenizer(list(documents), add_special_tokens=False)["input_ids"]
        return [
            RenderedPrompt(token_ids=[*self.prefix_ids, *ids, *self.suffix_ids], document_tokens=len(ids))
            for ids in encoded
        ]

    def truncate(self, prompt: RenderedPrompt, budget: int) -> RenderedPrompt:
        """Keep the leading document tokens that fit in ``budget`` (prefix and suffix intact)."""

        keep = max(budget - self.overhead_tokens, 0)
        start = len(self.prefix_ids)
        document = prompt.token_ids[start : start + prompt.document_tokens]
        return RenderedPrompt(token_ids=[*self.prefix_ids, *document[:keep], *self.suffix_ids], document_tokens=min(keep, len(document)))

    def warmup_prompt(self) -> list[int]:
        """A minimal prompt that fills the prefix cache with the shared instructions."""

        return [*self.prefix_ids, *self._encode("."), *self.suffix_ids]


class CharTokenizer:
    """Deterministic stand-in tokenizer for tests and the fake backend.

    One token per four characters, rounded up. It renders a minimal chat
    template so ``PromptRenderer`` can be exercised without model downloads.
    """

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **_kwargs: Any,
    ) -> str:
        parts = [f"<{item['role']}>\n{item['content']}\n</{item['role']}>\n" for item in conversation]
        if add_generation_prompt:
            parts.append("<assistant>\n")
        return "".join(parts)

    @staticmethod
    def _ids(text: str) -> list[int]:
        return [len(text[index : index + 4]) for index in range(0, len(text), 4)]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._ids(text)

    def __call__(self, texts: list[str], add_special_tokens: bool = False) -> dict[str, list[list[int]]]:
        return {"input_ids": [self._ids(text) for text in texts]}


assert TASK_COUNT == len(RUBRICS)
