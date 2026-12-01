from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from sft_dataset_creator.assigned.catalog import ACTIVE_TASKS, ASSIGNED_RECIPE
from sft_dataset_creator.assigned.prompts import DEFAULT_STUDENT_SYSTEM_PROMPT

from sft_dataset_creator.models import (
    BackendResponse,
    ChatMessage,
    Document,
    EvidenceSpan,
    GenerationRequest,
    SFTCandidate,
)
from sft_dataset_creator.prompts import (
    GENERATOR_SYSTEM_PROMPT,
    LEGACY_GENERATOR_SYSTEM_PROMPT,
    LEGACY_REASONING_GENERATOR_SYSTEM_PROMPT,
    LEGACY_TASK_INSTRUCTIONS,
    REASONING_GENERATOR_SYSTEM_PROMPT,
    TASK_INSTRUCTIONS,
)
from sft_dataset_creator.registry import register
from sft_dataset_creator.task_contracts import (
    CANONICAL_TASK_NAMES,
    InapplicableTaskResult,
    response_schema_for_task,
    validate_task_response,
)


# Backward-compatible import for integrations that inspected the former shared
# schema. New requests use the task-specific schema returned below.
CANDIDATE_SCHEMA = response_schema_for_task("closed_qa", require_evidence=True)

CHAT_TEMPLATE_TOKEN_MARGIN = 128


def _escaped_context(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)[1:-1]


def _render_context(document: Document, content_characters: int | None = None) -> str:
    remaining = content_characters
    blocks: list[str] = []
    for section in document.evidence_sections():
        header = f"[section_id={section.id}]\n"
        if remaining is None:
            blocks.append(header + section.text)
            continue
        if remaining <= 0:
            break
        take = min(remaining, len(section.text))
        if take:
            blocks.append(header + section.text[:take])
        remaining -= take
        if take < len(section.text):
            break
    return "\n\n".join(blocks)


def _contexts(
    documents: Sequence[Document],
    max_tokens: int | Sequence[int],
    counter_many: Callable[[Sequence[str]], list[int]],
    render: Callable[[Document, int | None], str] = _render_context,
) -> list[tuple[str, bool]]:
    budgets = (
        [max_tokens] * len(documents)
        if isinstance(max_tokens, int)
        else list(max_tokens)
    )
    if len(budgets) != len(documents):
        raise ValueError("context token budgets must match document count")
    full = [render(document, None) for document in documents]
    counts = counter_many(full)
    results: list[tuple[str, bool] | None] = [None] * len(documents)
    active: list[int] = []
    lows: dict[int, int] = {}
    highs: dict[int, int] = {}
    for index, (document, text, count, budget) in enumerate(
        zip(documents, full, counts, budgets, strict=True)
    ):
        if budget <= 0:
            raise ValueError("max_input_tokens is too small for the generation prompt")
        if count <= budget:
            results[index] = (text, False)
            continue
        active.append(index)
        lows[index] = 0
        highs[index] = sum(len(section.text) for section in document.evidence_sections())
    while active:
        probes: list[str] = []
        middles: list[int] = []
        for index in active:
            middle = (lows[index] + highs[index] + 1) // 2
            middles.append(middle)
            probes.append(render(documents[index], middle))
        probe_counts = counter_many(probes)
        next_active: list[int] = []
        for index, middle, count in zip(active, middles, probe_counts, strict=True):
            if count <= budgets[index]:
                lows[index] = middle
            else:
                highs[index] = middle - 1
            if lows[index] < highs[index]:
                next_active.append(index)
        active = next_active
    for index, value in enumerate(results):
        if value is None:
            results[index] = (render(documents[index], lows[index]), True)
    return [value for value in results if value is not None]


def _context(document: Document, max_tokens: int, counter: Callable[[str], int]) -> tuple[str, bool]:
    return _contexts([document], max_tokens, lambda texts: [counter(text) for text in texts])[0]


class GenericTaskRecipe:
    def __init__(self, name: str, language: str = "pt-BR", *, require_evidence: bool = False) -> None:
        if name not in TASK_INSTRUCTIONS:
            raise ValueError(f"unknown built-in task: {name}")
        self.name = name
        self.language = language
        self.require_evidence = require_evidence

    @property
    def generator_system_prompt(self) -> str:
        if self.name == "reasoning":
            return (
                LEGACY_REASONING_GENERATOR_SYSTEM_PROMPT
                if self.require_evidence
                else REASONING_GENERATOR_SYSTEM_PROMPT
            )
        return LEGACY_GENERATOR_SYSTEM_PROMPT if self.require_evidence else GENERATOR_SYSTEM_PROMPT

    def build_request(
        self,
        document: Document,
        *,
        slot_id: str,
        difficulty: str,
        max_input_tokens: int,
        token_counter: Callable[[str], int],
    ) -> GenerationRequest:
        overhead = token_counter(self._prompt_without_context(document, difficulty))
        context, truncated = _context(
            document,
            max_input_tokens - overhead - CHAT_TEMPLATE_TOKEN_MARGIN,
            lambda value: token_counter(_escaped_context(value)),
        )
        return self._request(document, slot_id, difficulty, context, truncated)

    def build_requests(
        self,
        items: Sequence[tuple[Document, str, str]],
        *,
        max_input_tokens: int,
        token_counter_many: Callable[[Sequence[str]], list[int]],
    ) -> list[GenerationRequest]:
        overheads = token_counter_many(
            [
                self._prompt_without_context(document, difficulty)
                for document, _slot_id, difficulty in items
            ]
        )
        contexts = _contexts(
            [document for document, _slot_id, _difficulty in items],
            [
                max_input_tokens - overhead - CHAT_TEMPLATE_TOKEN_MARGIN
                for overhead in overheads
            ],
            lambda values: token_counter_many([_escaped_context(value) for value in values]),
        )
        return [
            self._request(document, slot_id, difficulty, context, truncated)
            for (document, slot_id, difficulty), (context, truncated) in zip(items, contexts, strict=True)
        ]

    def _user_payload(
        self,
        document: Document,
        difficulty: str,
        context: str,
        truncated: bool,
    ) -> dict[str, object]:
        task_instructions = LEGACY_TASK_INSTRUCTIONS if self.require_evidence else TASK_INSTRUCTIONS
        return {
            "source_excerpt": context,
            "document_id": document.id,
            "title": document.title,
            "context_truncated": truncated,
            "task": self.name,
            "language": self.language,
            "difficulty": difficulty,
            "task_guidance": task_instructions[self.name],
        }

    def _prompt_without_context(self, document: Document, difficulty: str) -> str:
        user = self._user_payload(document, difficulty, "", True)
        return f"{self.generator_system_prompt}\n{json.dumps(user, ensure_ascii=False)}"

    def _request(
        self,
        document: Document,
        slot_id: str,
        difficulty: str,
        context: str,
        truncated: bool,
    ) -> GenerationRequest:
        user = self._user_payload(document, difficulty, context, truncated)
        metadata = {"context_truncated": truncated}
        if not self.require_evidence:
            metadata["require_evidence"] = False
        return GenerationRequest(
            slot_id=slot_id,
            document_id=document.id,
            task=self.name,
            difficulty=difficulty,
            messages=[
                ChatMessage(role="system", content=self.generator_system_prompt),
                ChatMessage(role="user", content=json.dumps(user, ensure_ascii=False)),
            ],
            response_schema=response_schema_for_task(self.name, require_evidence=self.require_evidence),
            max_output_tokens=4096,
            metadata=metadata,
        )

    def candidate_from_response(
        self,
        response: BackendResponse,
        *,
        document: Document,
        slot_id: str,
        attempt: int,
        generator: str,
        model: str,
    ) -> SFTCandidate | InapplicableTaskResult:
        parsed = validate_task_response(
            self.name, response.payload, document, require_evidence=self.require_evidence
        )
        if isinstance(parsed, InapplicableTaskResult):
            return parsed
        evidence = [
            EvidenceSpan(
                document_id=document.id,
                section_id=item.section_id,
                start=item.start,
                end=item.end,
                quote=item.quote,
            )
            for item in parsed.evidence
        ]
        user_content = (
            parsed.instruction
            if not parsed.input
            else f"{parsed.instruction}\n\nEntrada:\n{parsed.input}"
        )
        return SFTCandidate(
            id=f"{slot_id}-a{attempt}",
            slot_id=slot_id,
            attempt=attempt,
            source=document.source,
            document_id=document.id,
            source_title=document.title,
            task=self.name,
            difficulty="medium",
            instruction=parsed.instruction,
            input=parsed.input,
            output=parsed.output,
            messages=[
                ChatMessage(role="system", content=parsed.system),
                ChatMessage(role="user", content=user_content),
                ChatMessage(role="assistant", content=parsed.output),
            ],
            evidence=evidence,
            metadata={
                "risk": parsed.risk,
                "raw_response_stored": response.raw_text is not None,
                **parsed.metadata,
            },
            generator=generator,
            model=model,
        )


def _task_factory(name: str) -> Callable[[Any], Any]:
    def factory(config: Any) -> Any:
        options = config if isinstance(config, dict) else {}
        language = str(options.get("language", "pt-BR"))
        if options.get("recipe") == ASSIGNED_RECIPE:
            from sft_dataset_creator.assigned.recipe import AssignedTaskRecipe

            return AssignedTaskRecipe(
                name,
                language=language,
                seed=int(options.get("seed", 42)),
                student_system_prompt=str(
                    options.get("student_system_prompt") or DEFAULT_STUDENT_SYSTEM_PROMPT
                ),
                metadata_fields=tuple(options.get("metadata_fields") or ()),
                reasoning_style=str(options.get("reasoning_style", "think")),
            )
        if name not in CANONICAL_TASK_NAMES:
            raise ValueError(f"task {name!r} is only available in recipe {ASSIGNED_RECIPE}")
        return GenericTaskRecipe(
            name,
            language=language,
            require_evidence=bool(options.get("require_evidence", False)),
        )

    return factory


for _task_name in dict.fromkeys((*CANONICAL_TASK_NAMES, *ACTIVE_TASKS)):
    register("tasks", _task_name, _task_factory(_task_name))
