"""Replay the historical ``assigned-v1`` plan with a pinned generator revision.

Run in a separate interpreter (``python -I``) by ``replay_provenance``. The
historical package ``sft_dataset_creator`` is imported from an exported git
tree, never from the current checkout, so the generator-facing contract is the
one produced by the pinned code. Nothing here reads credentials or calls an
API: the worker only reads one Parquet shard and writes one JSON file.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import random
import sys


def _digest(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _choice_arity(schema: object) -> tuple[int, int] | None:
    """Find the options array bounds in the pinned response schema."""

    if isinstance(schema, dict):
        options = schema.get("properties", {}).get("options") if isinstance(schema.get("properties"), dict) else None
        if isinstance(options, dict) and "minItems" in options and "maxItems" in options:
            return int(options["minItems"]), int(options["maxItems"])
        for value in schema.values():
            found = _choice_arity(value)
            if found:
                return found
    elif isinstance(schema, list):
        for value in schema:
            found = _choice_arity(value)
            if found:
                return found
    return None


def derived_contract(task: str, params: dict, catalog, contracts, style: str) -> dict:
    """Contract facts fixed by task and variant alone, without the generator payload."""

    derived: dict = {"reasoning_expected": style == "think" and task in {"reasoning", "numerical_reasoning"}}
    if task == "binary_qa_exact":
        derived.update(allowed_outputs=["Sim", "Não"], expected_outputs=[params["resposta"]])
    elif task == "textual_entailment":
        labels = catalog.ENTAILMENT_LABELS[params["modo"]]
        relations = [name for name in labels if name != "implicacao"] if params["alvo"] == "nao_implicacao" else [params["alvo"]]
        derived.update(
            allowed_outputs=list(dict.fromkeys(labels.values())),
            expected_outputs=sorted({labels[name] for name in relations}),
        )
    elif task == "fact_verification_exact":
        labels = catalog.FACT_VERIFICATION_LABELS[params["rotulos"]]
        derived.update(allowed_outputs=list(labels.values()), expected_outputs=[labels[params["estado"]]])
    elif task == "semantic_similarity":
        derived.update(allowed_outputs=["1", "2", "3", "4", "5"], expected_outputs=[str(params["nota"])])
    elif task == "sentiment_exact":
        derived.update(allowed_outputs=list(catalog.SENTIMENT_LABELS[params["modo"]]))
    elif task == "intent_classification":
        derived.update(allowed_outputs=list(catalog.INTENT_LABELS))
    elif task == "fact_checking":
        derived.update(expected_prefixes=["Verdadeira. " if params["veredito"] == "verdadeira" else "Falsa. "])
    elif task in {"multiple_choice_exact", "causal_multiple_choice", "brazilian_cultural_choice"}:
        bounds = _choice_arity(contracts.response_schema(task, params))
        if bounds is None:
            raise SystemExit(f"Esquema de alternativas não encontrado para {task}.")
        style_name = str(params.get("resposta", "letra"))
        letters = list(catalog.CHOICE_LETTERS[: bounds[1]])
        derived.update(
            choice_arity=list(bounds), answer_style=style_name,
            allowed_outputs=[letter + "." if style_name == "letra_ponto" else letter for letter in letters],
        )
    elif task == "summarization":
        derived.update(word_limit=int(params.get("limite_palavras") or 0) or None)
    elif task == "rewrite":
        derived.update(transformation=params["transformacao"], sentence_count=2 if params["transformacao"] == "duas_frases" else None)
    elif task == "information_extraction":
        derived.update(output_format=params["formato"])
    elif task == "closed_qa":
        derived.update(max_answer_words=30)
    elif task == "numerical_reasoning":
        derived.update(operation=params["operacao"], percent_result=params["operacao"] in {"proporcao", "variacao_percentual"})
    elif task == "extractive_qa":
        derived.update(literal_answer=True)
    return derived


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-dir", type=Path, required=True)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--selection-seed", type=int, required=True)
    parser.add_argument("--selection-size", type=int, required=True)
    parser.add_argument("--plan-seed", type=int, required=True)
    parser.add_argument("--style", choices=("direct", "think"), required=True)
    parser.add_argument("--task-ids", type=Path, required=True, help="JSON list: input contract task IDs")
    parser.add_argument("--slots", type=Path, required=True, help="JSON list: slot IDs to export")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    code_dir = args.code_dir.resolve()
    sys.path.insert(0, str(code_dir))
    import pyarrow.parquet as pq
    from sft_dataset_creator.assigned import catalog, contracts, recipe as recipe_module
    from sft_dataset_creator.models import Document, PlannedSlot

    package_file = Path(catalog.__file__).resolve()
    if code_dir not in package_file.parents:
        raise SystemExit("O pacote histórico não foi importado do diretório fixado.")

    table = pq.read_table(args.shard, columns=["id", "title", "sft_applicable_tasks"])
    ids = table.column("id").to_pylist()
    titles = table.column("title").to_pylist()
    tasks = table.column("sft_applicable_tasks").to_pylist()
    order = list(range(len(ids)))
    random.Random(args.selection_seed).shuffle(order)
    selected = order[: args.selection_size]

    allowed = json.loads(args.task_ids.read_text(encoding="utf-8"))
    scheduler = catalog.VariantScheduler(args.plan_seed)
    plan: dict[str, tuple[int, object, str, str]] = {}
    ordinal = 0
    for row in selected:
        for resolved in catalog.resolve_assigned_tasks(list(tasks[row]), allowed):
            variant, difficulty = scheduler.next(resolved.task)
            ordinal += 1
            plan[f"slot-{ordinal:08d}"] = (row, resolved, variant, difficulty)

    accepts_style = "reasoning_style" in inspect.signature(recipe_module.AssignedTaskRecipe.__init__).parameters
    if args.style != "direct" and not accepts_style:
        raise SystemExit("A revisão fixada só oferece o estilo direto.")
    style_kwargs = {"reasoning_style": args.style} if accepts_style else {}
    wanted = json.loads(args.slots.read_text(encoding="utf-8"))
    exported, system_prompts = {}, set()
    for slot_id in sorted(set(wanted)):
        if slot_id not in plan:
            raise SystemExit(f"Slot ausente do plano reconstruído: {slot_id}")
        row, resolved, variant_key, difficulty = plan[slot_id]
        params = catalog.variant_params(resolved.task, variant_key)
        recipe = recipe_module.AssignedTaskRecipe(resolved.task, seed=args.plan_seed, **style_kwargs)
        document = Document(id=ids[row], text="-", title=titles[row] or "", source="-")
        slot = PlannedSlot(
            id=slot_id, document_id=ids[row], task=resolved.task, difficulty=difficulty,
            ordinal=int(slot_id.removeprefix("slot-")), chunk_id=None, variant=variant_key,
            metadata={"source_task_ids": list(resolved.source_ids)},
        )
        payload = recipe._user_payload(recipe_module.SlotRequest(document=document, slot=slot), "", False)
        system_prompts.add(recipe.generator_system_prompt)
        exported[slot_id] = {
            "document_id": ids[row], "pool_row": row, "task": resolved.task,
            "variant_key": variant_key, "variant": params, "difficulty": difficulty,
            "task_instructions": payload["instrucoes"], "response_format": payload["formato_resposta"],
            "generator_payload_fields": sorted(payload),
            "derived_contract": derived_contract(resolved.task, params, catalog, contracts, args.style),
        }
    if len(system_prompts) != 1:
        raise SystemExit("O prompt de sistema do gerador variou entre tarefas.")
    result = {
        "planned_pairs": ordinal, "selected_rows": selected, "shard_rows": len(ids),
        "style": args.style, "style_parameter_supported": accepts_style,
        "generator_system_prompt": system_prompts.pop(),
        "plan_hash": _digest([(slot_id, ids[row], resolved.task, variant, difficulty) for slot_id, (row, resolved, variant, difficulty) in plan.items()]),
        "slots": exported,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
