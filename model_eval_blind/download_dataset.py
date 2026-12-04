#!/usr/bin/env python3
"""Download the blind evaluation inputs without importing Corpus2Instruct."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
REPO_ID = "br-llm-data/cutia-sft-generator-blind-eval-v1"
BLIND_FILES = ("para_juiz.jsonl", "amostra_cega.csv")
KEY_FILE = "chave/chave_modelos.csv"
OUTPUT_FIELDS = {"instrucao", "entrada", "saida"}
CSV_FIELDS = [
    "id_item", "id_saida_cega", "tarefa", "dificuldade", "instrucao", "entrada",
    "saida", "fidelidade", "correcao", "formato", "nota_total", "comentario",
]


def inspect_blind_files(directory: Path) -> dict:
    """Check schemas, unique IDs and agreement between JSONL and CSV."""
    with (directory / BLIND_FILES[0]).open(encoding="utf-8-sig") as stream:
        items = [json.loads(line) for line in stream if line.strip()]
    if not items:
        raise ValueError("O JSONL está vazio.")

    item_ids = set()
    expected_responses = {}
    task_counts: Counter[str] = Counter()
    for item in items:
        if not isinstance(item, dict) or set(item) != {"item", "tarefa", "documento", "saidas"}:
            raise ValueError("Esquema inesperado no JSONL cego.")
        if any(not isinstance(item[field], str) for field in ("item", "tarefa", "documento")):
            raise ValueError("Campos de identificação, tarefa e documento devem ser texto.")
        item_id = item["item"]
        if not item_id or item_id in item_ids:
            raise ValueError("O JSONL contém um identificador de item vazio ou duplicado.")
        item_ids.add(item_id)
        task_counts[item["tarefa"]] += 1
        outputs = item["saidas"]
        if not isinstance(outputs, dict) or set(outputs) != set("ABCDEFG"):
            raise ValueError("Cada item deve conter as sete saídas cegas A–G.")
        for label, output in outputs.items():
            if not isinstance(output, dict) or set(output) != OUTPUT_FIELDS:
                raise ValueError("Esquema inesperado em uma saída cega.")
            if any(not isinstance(value, str) for value in output.values()):
                raise ValueError("Os campos de uma saída cega devem ser texto.")
            expected_responses[f"{item_id}-{label}"] = (item_id, item["tarefa"], output)

    with (directory / BLIND_FILES[1]).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != CSV_FIELDS:
            raise ValueError("Esquema inesperado no CSV cego.")
        rows = list(reader)
    seen = set()
    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("O CSV contém uma linha incompleta ou com campos extras.")
        response_id = row["id_saida_cega"]
        if response_id in seen or response_id not in expected_responses:
            raise ValueError("O CSV contém uma saída duplicada ou ausente do JSONL.")
        seen.add(response_id)
        item_id, task, output = expected_responses[response_id]
        if row["id_item"] != item_id or row["tarefa"] != task:
            raise ValueError("A identificação de uma saída difere entre CSV e JSONL.")
        if any(row[field] != output[field] for field in OUTPUT_FIELDS):
            raise ValueError("O conteúdo de uma saída difere entre CSV e JSONL.")
    if seen != set(expected_responses):
        raise ValueError("O CSV não contém todas as saídas do JSONL.")

    return {
        "items": len(items),
        "responses": len(rows),
        "tasks": len(task_counts),
        "items_per_task": dict(sorted(task_counts.items())),
        "jsonl_fields": list(items[0]),
        "output_fields": sorted(OUTPUT_FIELDS),
        "csv_fields": CSV_FIELDS,
        "score_fields_blank": all(
            not row[field].strip()
            for row in rows
            for field in ("fidelidade", "correcao", "formato", "nota_total", "comentario")
        ),
    }


def download(args: argparse.Namespace) -> dict:
    from dotenv import dotenv_values
    from huggingface_hub import HfApi, hf_hub_download

    token = str(
        os.environ.get("HF_TOKEN")
        or dotenv_values(args.env_file, interpolate=False).get("HF_TOKEN")
        or ""
    ).strip()
    if not token:
        raise ValueError("Defina HF_TOKEN no ambiente ou no arquivo indicado por --env-file.")

    info = HfApi(token=token).repo_info(REPO_ID, repo_type="dataset", revision=args.revision)
    if not info.sha:
        raise ValueError("O Hub não retornou a revisão do dataset.")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    # Invalidate a previous completion marker before replacing any inputs.
    manifest_path = output_dir / "manifest.json"
    manifest_path.unlink(missing_ok=True)
    paths = []
    for filename in BLIND_FILES:
        paths.append(Path(hf_hub_download(
            repo_id=REPO_ID, filename=filename, repo_type="dataset", revision=info.sha,
            token=token, local_dir=output_dir / "blind",
        )))
    summary = inspect_blind_files(output_dir / "blind")
    if args.include_key:
        paths.append(Path(hf_hub_download(
            repo_id=REPO_ID, filename=KEY_FILE, repo_type="dataset", revision=info.sha,
            token=token, local_dir=output_dir / "private",
        )))
    manifest = {
        "dataset": REPO_ID,
        "revision": info.sha,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_key_downloaded": args.include_key,
        "model_key_present_locally": (output_dir / "private" / KEY_FILE).is_file(),
        "labels_are_item_specific": True,
        "summary": summary,
        "files": {
            str(path.relative_to(output_dir)): {
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in paths
        },
    }
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=HERE.parent / ".env")
    parser.add_argument("--output-dir", type=Path, default=HERE / "data")
    parser.add_argument("--revision", default="main", help="Branch, tag ou commit do dataset.")
    parser.add_argument("--include-key", action="store_true", help="Baixa a chave em private/, separada dos dados cegos.")
    args = parser.parse_args()
    try:
        manifest = download(args)
    except ImportError:
        print("Instale as dependências de model_eval_blind/requirements.txt.", file=sys.stderr)
        return 1
    except (ValueError, OSError) as error:
        print(f"Falha ao preparar o dataset ({type(error).__name__}).", file=sys.stderr)
        return 1
    except Exception as error:
        # Do not print requests, headers or exception bodies containing credentials.
        status = getattr(getattr(error, "response", None), "status_code", None)
        detail = f"HTTP {status}" if status else type(error).__name__
        print(f"Falha ao acessar o Hugging Face ({detail}).", file=sys.stderr)
        return 1
    summary = manifest["summary"]
    print(f"Dataset: {REPO_ID}")
    print(f"Revisão: {manifest['revision']}")
    print(f"Validados: {summary['items']} itens, {summary['responses']} respostas, {summary['tasks']} tarefas.")
    print(f"Dados: {args.output_dir.resolve()}")
    print(f"Chave de modelos presente: {'sim' if manifest['model_key_present_locally'] else 'não'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
