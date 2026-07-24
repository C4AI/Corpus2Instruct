from __future__ import annotations

import pytest

from sft_dataset_creator.exporters import MessagesExporter
from sft_dataset_creator.models import BackendResponse, Document
from sft_dataset_creator.tasks import CANDIDATE_SCHEMA, CHAT_TEMPLATE_TOKEN_MARGIN, GenericTaskRecipe


def test_candidate_schema_requires_system_message() -> None:
    assert "system" in CANDIDATE_SCHEMA["required"]
    assert CANDIDATE_SCHEMA["properties"]["system"]["minLength"] == 1


def test_reasoning_uses_task_specific_system_prompt() -> None:
    reasoning = GenericTaskRecipe("reasoning", language="pt-BR")
    regular = GenericTaskRecipe("closed_qa", language="pt-BR")

    assert "<think>" in reasoning.generator_system_prompt
    assert "Brazilian culture and history" in reasoning.generator_system_prompt
    assert "Do not expose chain of thought" in regular.generator_system_prompt
    assert "<think>" not in regular.generator_system_prompt


def test_reasoning_candidate_exports_three_roles_with_think_block() -> None:
    recipe = GenericTaskRecipe("reasoning", language="pt-BR")
    document = Document(
        id="brasil",
        text="Brasília é a capital federal do Brasil.",
        source="test",
    )
    response = BackendResponse(
        payload={
            "system": "Você é um assistente que resolve questões sobre o Brasil.",
            "instruction": "Qual é a capital federal do Brasil e por quê?",
            "input": "",
            "output": (
                "<think>\nA informação identifica Brasília como a capital federal.\n"
                "</think>\n\nBrasília é a capital federal do Brasil."
            ),
            "risk": "low",
            "evidence": [{"section_id": "0", "start": 0, "end": len(document.text)}],
        },
        backend="fake",
        model="fake",
    )

    candidate = recipe.candidate_from_response(
        response,
        document=document,
        slot_id="slot-1",
        attempt=1,
        generator="fake",
        model="fake",
    )
    exported = MessagesExporter().render(candidate)

    assert [message["role"] for message in exported["messages"]] == [
        "system",
        "user",
        "assistant",
    ]
    assert exported["messages"][2]["content"].startswith("<think>")
    assert "</think>\n\nBrasília" in exported["messages"][2]["content"]


def test_generation_context_reserves_full_prompt_overhead() -> None:
    recipe = GenericTaskRecipe("summarization", language="pt-BR")
    request = recipe.build_request(
        Document(id="doc", title="Long document", text="A" * 5_000, source="test"),
        slot_id="slot-1",
        difficulty="medium",
        max_input_tokens=1_500,
        token_counter=len,
    )

    rendered_prompt = "\n".join(message.content for message in request.messages)
    assert len(rendered_prompt) <= 1_500 - CHAT_TEMPLATE_TOKEN_MARGIN
    assert request.metadata["context_truncated"] is True


def test_generation_rejects_budget_smaller_than_prompt_overhead() -> None:
    recipe = GenericTaskRecipe("closed_qa")
    with pytest.raises(ValueError, match="too small for the generation prompt"):
        recipe.build_request(
            Document(id="doc", text="Grounded source text.", source="test"),
            slot_id="slot-1",
            difficulty="easy",
            max_input_tokens=32,
            token_counter=len,
        )
