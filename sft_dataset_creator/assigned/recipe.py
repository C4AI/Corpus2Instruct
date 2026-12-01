"""Task recipe for ``assigned-v1``: one request and one candidate per assigned pair."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from sft_dataset_creator.assigned.catalog import (
    ACTIVE_TASKS,
    ASSIGNED_RECIPE,
    variant_key,
    variant_params,
)
from sft_dataset_creator.assigned.contracts import (
    InapplicableResponse,
    render_response,
    response_schema,
)
from sft_dataset_creator.assigned.prompts import (
    DEFAULT_STUDENT_SYSTEM_PROMPT,
    DIRECT_GENERATOR_SYSTEM_PROMPT,
    GENERATOR_SYSTEM_PROMPT,
    answer_format,
    choose_demonstration,
    render_task_block,
)
from sft_dataset_creator.models import (
    BackendResponse,
    ChatMessage,
    Document,
    GenerationRequest,
    PlannedSlot,
    SFTCandidate,
)
from sft_dataset_creator.sources import get_nested
from sft_dataset_creator.task_contracts import InapplicableTaskResult
from sft_dataset_creator.tasks import CHAT_TEMPLATE_TOKEN_MARGIN, _contexts, _escaped_context


def render_plain_context(document: Document, content_characters: int | None = None) -> str:
    """Document text for the generator, without technical section markers.

    Section titles are kept as plain headings only when the document has
    explicit sections; the document title travels separately in ``titulo``.
    """

    sections = document.evidence_sections()
    titled = bool(document.sections) and len(sections) > 1
    remaining = content_characters
    blocks: list[str] = []
    for section in sections:
        heading = f"{section.title}\n" if titled and section.title else ""
        if remaining is None:
            blocks.append(heading + section.text)
            continue
        if remaining <= 0:
            break
        take = min(remaining, len(section.text))
        if take:
            blocks.append(heading + section.text[:take])
        remaining -= take
        if take < len(section.text):
            break
    return "\n\n".join(blocks)


@dataclass(frozen=True)
class SlotRequest:
    document: Document
    slot: PlannedSlot
    retry_feedback: str | None = None


class AssignedTaskRecipe:
    """Builds generator requests and student conversations for one task."""

    accepts_slot = True
    recipe = ASSIGNED_RECIPE
    generator_system_prompt = GENERATOR_SYSTEM_PROMPT

    def __init__(
        self,
        name: str,
        *,
        language: str = "pt-BR",
        seed: int = 42,
        student_system_prompt: str = DEFAULT_STUDENT_SYSTEM_PROMPT,
        metadata_fields: Sequence[str] = (),
        reasoning_style: str = "think",
    ) -> None:
        if name not in ACTIVE_TASKS:
            raise ValueError(f"unknown assigned task: {name}")
        if reasoning_style not in {"direct", "think"}:
            raise ValueError(f"unknown student reasoning style: {reasoning_style}")
        self.name = name
        self.language = language
        self.seed = seed
        self.student_system_prompt = student_system_prompt
        self.metadata_fields = tuple(metadata_fields)
        self.reasoning_style = reasoning_style
        self.generator_system_prompt = (
            DIRECT_GENERATOR_SYSTEM_PROMPT if reasoning_style == "direct" else GENERATOR_SYSTEM_PROMPT
        )

    def _user_payload(self, item: SlotRequest, context: str, truncated: bool) -> dict[str, Any]:
        params = variant_params(self.name, item.slot.variant)
        demonstration = choose_demonstration(
            self.name, params, seed=self.seed, document_id=item.document.id
        )
        # source_excerpt stays first so every task for a document shares the
        # same request prefix after the common system prompt.
        payload: dict[str, Any] = {
            "source_excerpt": context,
            "context_truncated": truncated,
        }
        if item.document.title:
            payload["titulo"] = item.document.title
        metadata = {
            name: value
            for name in self.metadata_fields
            if (value := get_nested(item.document.metadata, name)) not in (None, "", [], {})
        }
        if metadata:
            payload["metadados"] = metadata
        payload.update(
            {
                "task": self.name,
                "variante": params,
                "dificuldade": item.slot.difficulty,
                "formato_resposta": answer_format(self.name, params, reasoning_style=self.reasoning_style),
                "instrucoes": render_task_block(
                    self.name, params, demonstration, reasoning_style=self.reasoning_style,
                ),
            }
        )
        if item.retry_feedback:
            payload["correcao"] = (
                f"A tentativa anterior foi recusada por formato ({item.retry_feedback}). "
                "Corrija esse ponto."
            )
        return payload

    def _prompt_without_context(self, item: SlotRequest) -> str:
        user = self._user_payload(item, "", True)
        return f"{self.generator_system_prompt}\n{json.dumps(user, ensure_ascii=False)}"

    def build_slot_requests(
        self,
        items: Sequence[SlotRequest],
        *,
        max_input_tokens: int,
        token_counter_many: Callable[[Sequence[str]], list[int]],
    ) -> list[GenerationRequest]:
        if not items:
            return []
        overheads = token_counter_many([self._prompt_without_context(item) for item in items])
        contexts = _contexts(
            [item.document for item in items],
            [max_input_tokens - overhead - CHAT_TEMPLATE_TOKEN_MARGIN for overhead in overheads],
            lambda values: token_counter_many([_escaped_context(value) for value in values]),
            render=render_plain_context,
        )
        return [
            self._request(item, context, truncated)
            for item, (context, truncated) in zip(items, contexts, strict=True)
        ]

    def _request(self, item: SlotRequest, context: str, truncated: bool) -> GenerationRequest:
        params = variant_params(self.name, item.slot.variant)
        user = self._user_payload(item, context, truncated)
        return GenerationRequest(
            slot_id=item.slot.id,
            document_id=item.document.id,
            task=self.name,
            difficulty=item.slot.difficulty,
            messages=[
                ChatMessage(role="system", content=self.generator_system_prompt),
                ChatMessage(role="user", content=json.dumps(user, ensure_ascii=False)),
            ],
            response_schema=response_schema(self.name, params),
            max_output_tokens=4096,
            metadata={
                "recipe": ASSIGNED_RECIPE,
                "student_reasoning_style": self.reasoning_style,
                "variant": variant_key(params),
                "context_truncated": truncated,
                "source_task_ids": list(item.slot.metadata.get("source_task_ids") or [self.name]),
            },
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
        slot: PlannedSlot,
    ) -> SFTCandidate | InapplicableTaskResult:
        params = variant_params(self.name, slot.variant)
        result = render_response(
            self.name,
            params,
            response.payload,
            seed=self.seed,
            document_id=document.id,
            reasoning_style=self.reasoning_style,
        )
        if isinstance(result, InapplicableResponse):
            return InapplicableTaskResult(reason=result.reason)
        envelope, rendered = result
        contract = {
            "task": self.name,
            "variant": variant_key(params),
            "stimulus_visible": rendered.stimulus_visible,
            "allowed_outputs": list(rendered.allowed_outputs),
            "canonical_answer": rendered.canonical_answer,
            # Only generator-written texts without a visible stimulus must
            # avoid pointing to "the text"; visible passages may be named.
            "reference_values": list(rendered.hidden_source_texts),
            "student_system_prompt": self.student_system_prompt,
            **rendered.details,
        }
        return SFTCandidate(
            id=f"{slot_id}-a{attempt}",
            slot_id=slot_id,
            attempt=attempt,
            source=document.source,
            document_id=document.id,
            source_title=document.title,
            task=self.name,
            difficulty=slot.difficulty,
            instruction=rendered.user,
            input="",
            output=rendered.assistant,
            messages=[
                ChatMessage(role="system", content=self.student_system_prompt),
                ChatMessage(role="user", content=rendered.user),
                ChatMessage(role="assistant", content=rendered.assistant),
            ],
            metadata={
                "recipe": ASSIGNED_RECIPE,
                "student_reasoning_style": self.reasoning_style,
                "variant": variant_key(params),
                "source_task_ids": list(slot.metadata.get("source_task_ids") or [self.name]),
                # Generator-declared risk stays in the technical metadata.
                "risk": envelope.risk,
                "raw_response_stored": response.raw_text is not None,
                "task_contract": contract,
            },
            generator=generator,
            model=model,
        )
