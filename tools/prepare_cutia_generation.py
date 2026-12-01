"""Prepare an assigned-v1 configuration from a completed, published CutIA label run.

This command reads publication evidence and writes configuration only. It never
creates a generation plan or starts a model. The default template uses local
inference; model selection can remain pending until the local checkpoint is chosen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from dataset_task_labeler.config import CONFIG_FILE, load_config as load_labeler_config
from dataset_task_labeler.export import MANIFEST_NAME
from dataset_task_labeler.publish import read_token
from dataset_task_labeler.split_publish import _sidecar, publication_receipt_path
from dataset_task_labeler.taxonomy import TASK_NAMES, TAXONOMY_VERSION, taxonomy_fingerprint
from sft_dataset_creator.config import LOCAL_MODEL_PLACEHOLDER, AssignedProjectConfig, SourceConfig, load_config


DEFAULT_TEMPLATE = Path(__file__).resolve().parents[1] / "configs/cutia-sft-v1.local.example.json"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _published_manifest(repo_id: str, sha: str, token_env: str, filename: str = MANIFEST_NAME) -> bytes:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id,
        filename,
        repo_type="dataset",
        revision=sha,
        token=read_token(token_env),
    )
    return Path(path).read_bytes()


def prepare_generation_config(
    labeler_work_dir: Path, template: Path, output: Path,
    *, local_model: Path | None = None,
) -> dict[str, Any]:
    """Validate the published export, preserve the template, and write a new config."""

    if output.exists():
        raise FileExistsError(f"{output} já existe; escolha outro --output")
    manifest_path = labeler_work_dir / "export" / MANIFEST_NAME
    labeler = load_labeler_config(labeler_work_dir) if (labeler_work_dir / CONFIG_FILE).is_file() else None
    split_receipts = (
        publication_receipt_path(labeler_work_dir, "train", labeler.dataset.repo_id),
        labeler_work_dir / "publish-split-train.json",
    ) if labeler is not None else ()
    publication_path = next((path for path in split_receipts if path.is_file()), labeler_work_dir / "publish.json")
    split_publication = publication_path.name != "publish.json"
    _require(
        manifest_path.is_file() and publication_path.is_file(),
        "A rotulagem/exportação/publicação ainda não está concluída: faltam "
        f"{manifest_path} ou o recibo de publicação do train. "
        "Aguarde a execução e conclua watch-publish, publish-split ou export e publish.",
    )
    labeler = labeler or load_labeler_config(labeler_work_dir)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    publication = json.loads(publication_path.read_text(encoding="utf-8"))
    expected_rows = {"train": 300_000, "reserve": 300_000}
    _require(
        labeler.dataset.repo_id == "br-llm-data/cutia-sft-base-pool-v1"
        and labeler.dataset.expected_rows == expected_rows
        and labeler.dataset.label_splits == ("train",),
        "O diretório precisa corresponder ao pool CutIA com train/reserve de 300 mil linhas.",
    )
    _require(
        manifest.get("format") == "dataset-task-labeler/manifest-v1"
        and manifest["dataset"]["repo_id"] == labeler.dataset.repo_id
        and manifest["dataset"]["base_revision"] == labeler.dataset.revision
        and publication["repo_id"] == labeler.dataset.repo_id
        and publication["base_revision"] == labeler.dataset.revision,
        "O export, a publicação e labeler.json não correspondem ao mesmo dataset/revisão base.",
    )
    taxonomy = manifest["taxonomy"]
    _require(
        taxonomy["version"] == TAXONOMY_VERSION
        and taxonomy["fingerprint"] == taxonomy_fingerprint()
        and tuple(task["name"] for task in taxonomy["tasks"]) == TASK_NAMES
        and manifest["fingerprints"] == labeler.fingerprints(),
        "O export usa modelos, prompts ou taxonomia diferentes da configuração atual.",
    )
    coverage = manifest["coverage"]
    splits = manifest["splits"]
    _require(
        coverage["labeled_splits"] == ["train"]
        and coverage["labeled_rows"] == expected_rows["train"]
        and not coverage.get("scope")
        and coverage.get("out_of_scope_rows", 0) == 0
        and set(splits) == set(expected_rows)
        and all(splits[name]["rows"] == rows for name, rows in expected_rows.items())
        and splits["train"]["labeled"] is True
        and splits["reserve"]["labeled"] is False
        and splits["train"].get("out_of_scope_rows", 0) == 0,
        "O export precisa conter todo o train rotulado e reserve não avaliado, sem escopo parcial.",
    )
    files = manifest["files"]
    _require(
        len(files) == 12
        and len({item["path"] for item in files}) == 12
        and all(
            sum(item["rows"] for item in files if item["split"] == split) == rows
            for split, rows in expected_rows.items()
        ),
        "A lista de arquivos do export não cobre os 12 shards do pool completo.",
    )
    sha = publication["sha"]
    validation = publication["validation"]
    published_files = [item for item in files if item["split"] == "train"] if split_publication else files
    published_splits = ("train",) if split_publication else tuple(expected_rows)
    _require(
        isinstance(sha, str)
        and re.fullmatch(r"[0-9a-f]{40}", sha) is not None
        and sha != labeler.dataset.revision
        and validation["sha"] == sha
        and validation["files_checked"] == len(published_files)
        and validation["footers_checked"] == len(published_files)
        and all(validation["streamed_rows"].get(split, 0) > 0 for split in published_splits),
        "O recibo de publicação não contém um commit completo validado por SHA, arquivos e leitura dos splits.",
    )
    if split_publication:
        sidecar_path = "task_labels_manifests/train.json"
        sidecar_bytes = _sidecar(manifest, "train", published_files)
        _require(
            publication.get("source_repo_id") == labeler.dataset.repo_id
            and publication.get("split") == "train"
            and publication.get("manifest_path") == sidecar_path
            and publication.get("manifest_sha256") == hashlib.sha256(sidecar_bytes).hexdigest()
            and len(published_files) == 6,
            "O recibo por split não corresponde ao train completo e ao manifesto do export atual.",
        )
        remote_manifest = _published_manifest(publication["repo_id"], sha, labeler.publish.token_env, sidecar_path)
        expected_manifest = sidecar_bytes
    else:
        remote_manifest = _published_manifest(publication["repo_id"], sha, labeler.publish.token_env)
        expected_manifest = manifest_bytes
    _require(
        remote_manifest == expected_manifest,
        "O manifesto publicado no SHA fixado difere do export local; publique o export atual.",
    )
    config = load_config(template)
    _require(isinstance(config, AssignedProjectConfig), "O template precisa usar assigned_pairs/assigned-v1.")
    _require(
        config.input_contract.taxonomy_version == TAXONOMY_VERSION
        and tuple(config.input_contract.task_ids) == TASK_NAMES
        and config.input_contract.task_field == manifest["column"] == labeler.output_column,
        "O contrato de entrada do template precisa corresponder às tarefas e à coluna do export.",
    )
    if local_model is not None:
        _require(
            config.generation.plugin == "vllm_local",
            "--local-model exige um template com generation.plugin=vllm_local.",
        )
        checkpoint = local_model.expanduser().resolve()
        _require(
            checkpoint.is_dir() and (checkpoint / "config.json").is_file(),
            "--local-model precisa apontar para um checkpoint local existente com config.json.",
        )
        config = config.model_copy(update={
            "generation": config.generation.model_copy(update={"model": str(checkpoint)}),
        })
    field_map = {"id": "id", "text": labeler.dataset.text_column}
    if labeler.dataset.title_column:
        field_map["title"] = labeler.dataset.title_column
    if labeler.dataset.stratum_column:
        field_map["source"] = labeler.dataset.stratum_column
    config = config.model_copy(update={"source": SourceConfig(
        plugin="huggingface",
        params={
            "dataset": publication["repo_id"], "revision": sha, "split": "train",
            "streaming": True, "token_env": labeler.publish.token_env,
        },
        field_map=field_map,
    )})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(config.model_dump_json(indent=2) + "\n")
    summary = {
        "config": str(output),
        "dataset": publication["repo_id"],
        "revision": sha,
        "split": "train",
        "documents": coverage["labeled_rows"],
        "generator": {"plugin": config.generation.plugin, "model": config.generation.model},
        "model_selection_pending": (
            config.generation.plugin == "vllm_local" and config.generation.model == LOCAL_MODEL_PLACEHOLDER
        ),
        "local_model_overridden": local_model is not None,
        "template_settings_preserved": local_model is None,
    }
    if config.generation.plugin == "openai_api":
        summary.update(
            budget_usd=config.generation.params.get("budget_usd"),
            budget_stop_usd=config.generation.params.get("budget_stop_usd"),
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeler-work-dir", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-model", type=Path, help="Checkpoint local existente para substituir somente o modelo do template vllm_local.")
    args = parser.parse_args()
    try:
        summary = prepare_generation_config(args.labeler_work_dir, args.template, args.output, local_model=args.local_model)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(
        "Configuração preparada; nenhum plano ou inferência iniciado. "
        "Parâmetros do gerador, aluno, tentativas e checkpoints foram preservados do template."
    )
    if summary["model_selection_pending"]:
        print(
            "Seleção do modelo local pendente. Defina generation.model com o checkpoint escolhido "
            "ou prepare outra configuração com --local-model antes de iniciar a inferência."
        )


if __name__ == "__main__":
    main()
