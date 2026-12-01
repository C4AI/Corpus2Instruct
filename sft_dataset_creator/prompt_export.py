"""Render one generator request per task for review, A/B comparison and regression tests.

``legacy-v3`` reproduces the baseline catalog (``require_evidence=False``) with
the placeholder document used by ``docs/prompts-25-tarefas.json``.
``assigned-v1`` renders the revised catalog with a fictitious source and,
side by side for each task, the baseline task(s) it replaces: request,
Pydantic model, parser, renderer and validator result in the same mode.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from sft_dataset_creator.assigned.catalog import (
    ACTIVE_TASKS,
    ASSIGNED_RECIPE,
    BASELINE_RECIPE,
    CATALOG_NUMBERS,
    CATALOG_VERSION,
    TASK_ALIASES,
    VARIANT_SPACES,
    variant_key,
)
from sft_dataset_creator.assigned.contracts import (
    FormatError,
    InapplicableResponse,
    render_response,
    response_model,
)
from sft_dataset_creator.assigned.prompts import (
    DEFAULT_STUDENT_SYSTEM_PROMPT,
    DEMONSTRATIONS,
    GENERATOR_SYSTEM_PROMPT,
)
from sft_dataset_creator.assigned.recipe import AssignedTaskRecipe, SlotRequest
from sft_dataset_creator.models import BackendResponse, Document, PlannedSlot
from sft_dataset_creator.prompts import _TASK_INSTRUCTION_SPECS
from sft_dataset_creator.task_contracts import CANONICAL_TASK_NAMES, _TASK_MODELS
from sft_dataset_creator.tasks import GenericTaskRecipe


BASELINE_NOTES = (
    "Requisições atuais, montadas pelo próprio GenericTaskRecipe. O documento de entrada usa "
    "marcadores, a dificuldade de exemplo é medium e o contexto de exemplo não foi truncado. "
    "Nenhuma chamada a modelo foi executada."
)

PLACEHOLDER_DOCUMENT = Document(
    id="<document_id>",
    title="<título do documento>",
    text="<conteúdo da seção do documento>",
    source="exemplo",
)

FICTITIOUS_DOCUMENT = Document(
    id="doc-ficticio-0001",
    title="Biblioteca Municipal de Vila Aurora",
    text=(
        "A Biblioteca Municipal de Vila Aurora foi inaugurada em 1952, em um casarão da Praça do "
        "Cedro. Em 1978, ganhou uma sala infantil com 2.400 livros, e em 2015 passou a emprestar "
        "livros digitais. Para fazer a carteirinha, o leitor apresenta um documento de "
        "identidade e confirma o endereço; quem mudou de endereço também leva um comprovante. "
        "Em abril, a biblioteca registrou 120 empréstimos; em maio, foram 150. A reforma do "
        "telhado, concluída em 2019, foi necessária porque as chuvas de 2018 danificaram o "
        "acervo de jornais."
    ),
    source="exemplo-ficticio",
)


def _baseline_request(task: str) -> dict[str, Any]:
    recipe = GenericTaskRecipe(task, language="pt-BR", require_evidence=False)
    request = recipe._request(
        PLACEHOLDER_DOCUMENT,
        f"<slot_id:{task}>",
        "medium",
        "[section_id=0]\n<conteúdo da seção do documento>",
        False,
    )
    return request.model_dump(mode="json")


def baseline_export() -> dict[str, Any]:
    return {
        "exported_on": date.today().isoformat(),
        "require_evidence": False,
        "notes": BASELINE_NOTES,
        "requests": [_baseline_request(task) for task in CANONICAL_TASK_NAMES],
    }


def _baseline_comparison(task: str) -> dict[str, Any]:
    """Baseline prompt, model, parser, renderer and validator for one legacy task."""

    spec = _TASK_INSTRUCTION_SPECS[task]
    payload = json.loads(spec.demonstration_payload_json)
    demo_document = Document(id="demo", text=spec.demonstration_source, source="demo")
    recipe = GenericTaskRecipe(task, language="pt-BR", require_evidence=False)
    model = _TASK_MODELS[task]
    entry: dict[str, Any] = {
        "task": task,
        "request": _baseline_request(task),
        "pydantic_model": getattr(model, "__name__", str(model)),
        "demonstration": payload,
    }
    try:
        candidate = recipe.candidate_from_response(
            BackendResponse(payload=payload, backend="export", model="export"),
            document=demo_document,
            slot_id=f"demo-{task}",
            attempt=1,
            generator="export",
            model="export",
        )
    except Exception as exc:  # the comparison records the outcome, it does not fail
        entry["validator"] = f"rejected: {exc}"
        return entry
    entry["validator"] = "accepted"
    entry["rendered_conversation"] = [message.model_dump() for message in candidate.messages]
    return entry


def _demo_slot(task: str, params: dict[str, Any]) -> PlannedSlot:
    return PlannedSlot(
        id=f"<slot_id:{task}>",
        document_id=FICTITIOUS_DOCUMENT.id,
        task=task,
        difficulty="medium",
        ordinal=1,
        variant=variant_key(params),
        metadata={"source_task_ids": [task, *[alias for alias, target in TASK_ALIASES.items() if target == task]]},
    )


def _assigned_entry(task: str, *, seed: int) -> dict[str, Any]:
    params = dict(VARIANT_SPACES[task][0])
    recipe = AssignedTaskRecipe(task, seed=seed)
    slot = _demo_slot(task, params)
    request = recipe.build_slot_requests(
        [SlotRequest(document=FICTITIOUS_DOCUMENT, slot=slot)],
        max_input_tokens=200_000,
        token_counter_many=lambda texts: [max(1, (len(text) + 3) // 4) for text in texts],
    )[0]
    demonstrations = []
    for demo in DEMONSTRATIONS[task]:
        item: dict[str, Any] = {"variant": variant_key(demo.match), "payload": demo.payload}
        try:
            result = render_response(task, demo.match, demo.payload, seed=seed, document_id="demo")
        except FormatError as exc:
            item["validator"] = f"rejected: {exc}"
        else:
            if isinstance(result, InapplicableResponse):
                item["validator"] = "inapplicable"
            else:
                _envelope, rendered = result
                item["validator"] = "accepted"
                item["rendered_conversation"] = [
                    {"role": "system", "content": DEFAULT_STUDENT_SYSTEM_PROMPT},
                    {"role": "user", "content": rendered.user},
                    {"role": "assistant", "content": rendered.assistant},
                ]
        demonstrations.append(item)
    baseline_tasks = [task] if task in CANONICAL_TASK_NAMES else []
    baseline_tasks += [alias for alias, target in TASK_ALIASES.items() if target == task]
    return {
        "task": task,
        "catalog_number": CATALOG_NUMBERS[task],
        "variants": [variant_key(item) for item in VARIANT_SPACES[task]],
        "revised": {
            "recipe": ASSIGNED_RECIPE,
            "request_variant": variant_key(params),
            "request": request.model_dump(mode="json"),
            "pydantic_model": response_model(task, params).__name__,
            "demonstrations": demonstrations,
        },
        "baseline": [_baseline_comparison(name) for name in baseline_tasks],
    }


def assigned_export(*, seed: int = 42) -> dict[str, Any]:
    return {
        "recipe": ASSIGNED_RECIPE,
        "baseline_recipe": BASELINE_RECIPE,
        "catalog_version": CATALOG_VERSION,
        "require_evidence": False,
        "notes": (
            "Uma requisição por tarefa do catálogo revisado, com demonstração e schema, sobre "
            "uma fonte fictícia, dificuldade medium e a primeira variante de cada tarefa. "
            "baseline traz, no mesmo modo sem evidence, a(s) tarefa(s) legada(s) correspondente(s). "
            "Nenhuma chamada a modelo foi executada."
        ),
        "generator_system_prompt": GENERATOR_SYSTEM_PROMPT,
        "student_system_prompt": DEFAULT_STUDENT_SYSTEM_PROMPT,
        "student_reasoning_style": "think",
        "source_document": FICTITIOUS_DOCUMENT.model_dump(mode="json"),
        "tasks": [_assigned_entry(task, seed=seed) for task in ACTIVE_TASKS],
    }


def assigned_text(export: dict[str, Any]) -> str:
    """Human-readable view of the revised prompts for catalog review."""

    lines = [
        "PROMPTS DO CATÁLOGO REVISADO — RECEITA assigned-v1",
        "",
        f"Catálogo: {export['catalog_version']}. Sem evidence. Fonte fictícia; nenhuma chamada a modelo.",
        "",
        "=" * 78,
        "SYSTEM DO GERADOR — COMUM ÀS 25 TAREFAS",
        "=" * 78,
        "",
        export["generator_system_prompt"],
        "",
        f"System do aluno (exportado no treino): {export['student_system_prompt']}",
        f"Formato de raciocínio do aluno: {export['student_reasoning_style']}",
        "",
    ]
    for entry in export["tasks"]:
        user = json.loads(entry["revised"]["request"]["messages"][1]["content"])
        lines.extend(
            [
                "=" * 78,
                f"{entry['catalog_number']}. {entry['task']}",
                "=" * 78,
                f"Variantes: {', '.join(entry['variants'])}",
                f"Variante desta requisição: {entry['revised']['request_variant']}",
                f"Modelo Pydantic: {entry['revised']['pydantic_model']}",
                f"formato_resposta: {user['formato_resposta']}",
                "",
                user["instrucoes"],
                "",
            ]
        )
        for demo in entry["revised"]["demonstrations"]:
            lines.append(f"Demonstração [{demo['variant']}]: {demo['validator']}")
            for message in demo.get("rendered_conversation", [])[1:]:
                lines.append(f"  {message['role']}: {message['content']}")
        baseline = ", ".join(item["task"] for item in entry["baseline"]) or "nenhuma (tarefa nova)"
        lines.extend(["", f"Baseline: {baseline}", ""])
    return "\n".join(lines)


def write_export(recipe: str, output: str | Path, *, seed: int = 42) -> list[Path]:
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    if recipe == BASELINE_RECIPE:
        payload = baseline_export()
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return [target]
    if recipe != ASSIGNED_RECIPE:
        raise ValueError(f"unknown recipe: {recipe}")
    payload = assigned_export(seed=seed)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    text_path = target.with_suffix(".txt")
    text_path.write_text(assigned_text(payload) + "\n", encoding="utf-8")
    return [target, text_path]
