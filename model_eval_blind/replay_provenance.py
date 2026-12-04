"""Reconstruct the generation contracts of the blind sample by replaying its plan.

The seven generator runs (``lab-*`` arms) ran on a DGX H100 whose ``run.db``
files are not available. Their plan is deterministic, however, and can be
replayed exactly:

* documents: ``random.Random(20261201).shuffle`` over the 50,000 rows of the
  first ``train`` shard of ``br-llm-data/cutia-sft-base-pool-v1`` at the
  labelled revision, keeping the first 200;
* slots, variants and difficulties: the ``assigned-v1`` planner with seed 42;
* task instructions and answer format: ``sft_dataset_creator`` at the pinned
  commit, in the ``direct`` student style (no ``<think>`` blocks).

The replay is accepted only when it reproduces the published facts of the
sample: 3,921 planned pairs and, for every blind output, the same slot,
document, task and difficulty. Generator payloads (option marks, operands) are
not recoverable; checks that depend on them are recorded as not verifiable.
"""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

from .core import InputError, digest_json, file_hash, load_key, write_json, write_jsonl
from .download_dataset import BLIND_FILES


REPLAY_SPEC = {
    "format": "model-eval-blind/replay-spec-v1",
    "pool_repo": "br-llm-data/cutia-sft-base-pool-v1",
    "pool_revision": "e89dfcb07d9586c03ad6e4b19f5a1ce5c8c6771a",
    "pool_file": "data/train-00000-of-00006.parquet",
    "selection_seed": 20261201,
    "selection_size": 200,
    "expected_shard_rows": 50_000,
    "plan_seed": 42,
    "expected_pairs": 3921,
    "code_revision": "7f19f1b7ee65fd7ca7dd184604cc6270ad038f64",
    "code_package": "sft_dataset_creator",
    "code_tree": "3b13161f5425a7f6d0971b2e3566cc502d6b6792",
    "style": "direct",
    "taxonomy_version": "task-labels-v2",
    "task_ids": [
        "definition", "closed_qa", "summarization", "information_extraction", "comparison",
        "classification", "timeline", "rewrite", "concept_explanation", "fact_checking",
        "taxonomy", "didactic_explanation", "reasoning", "multiple_choice_exact",
        "binary_qa_exact", "textual_entailment", "semantic_similarity", "extractive_qa",
        "causal_multiple_choice", "brazilian_cultural_choice", "fact_verification_exact",
        "sentiment_exact", "intent_classification", "numerical_reasoning", "procedural_qa",
    ],
}
SLOT_PATTERN = re.compile(r"(slot-\d{8})-a\d+")


def _git(repo: Path, *args: str) -> bytes:
    try:
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise InputError("Não foi possível ler a revisão fixada do gerador no histórico git.") from error


def export_generator_code(repo: Path, destination: Path) -> Path:
    """Export the pinned package from git history, never from the working tree."""

    revision, package = REPLAY_SPEC["code_revision"], REPLAY_SPEC["code_package"]
    if _git(repo, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip() != revision:
        raise InputError("O commit fixado do gerador não está disponível neste clone.")
    tree = _git(repo, "rev-parse", f"{revision}:{package}").decode().strip()
    if tree != REPLAY_SPEC["code_tree"]:
        raise InputError("A árvore do pacote histórico difere da registrada.")
    target = destination / f"code-{revision[:12]}"
    marker = target / ".tree"
    if marker.is_file() and marker.read_text().strip() == tree:
        return target
    archive = _git(repo, "archive", "--format=tar", revision, package)
    staging = Path(tempfile.mkdtemp(prefix="code-", dir=destination))
    with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
        stream.extractall(staging, filter="data")
    (staging / ".tree").write_text(tree + "\n")
    if target.exists():
        raise InputError("Já existe uma exportação incompleta do pacote histórico; remova-a antes de repetir.")
    staging.replace(target)
    return target


def fetch_pool_shard(destination: Path, env_file: Path) -> dict:
    """Download the pinned shard and verify it against the Hub's LFS hash."""

    from dotenv import dotenv_values
    from huggingface_hub import HfApi, hf_hub_download

    token = str(os.environ.get("HF_TOKEN") or dotenv_values(env_file, interpolate=False).get("HF_TOKEN") or "").strip()
    if not token:
        raise InputError("HF_TOKEN é necessário para ler o pool base fixado.")
    repo, revision, name = REPLAY_SPEC["pool_repo"], REPLAY_SPEC["pool_revision"], REPLAY_SPEC["pool_file"]
    info = HfApi(token=token).get_paths_info(repo, [name], revision=revision, repo_type="dataset", expand=True)
    expected = getattr(getattr(info[0], "lfs", None), "sha256", None) if info else None
    if not expected:
        raise InputError("O Hub não informou o hash do shard fixado.")
    path = Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision, token=token, local_dir=destination))
    actual = file_hash(path)
    if actual != expected:
        raise InputError("O shard baixado não corresponde ao hash do Hub.")
    return {"path": path, "sha256": actual, "bytes": path.stat().st_size}


def run_worker(code_dir: Path, shard: Path, slots: list[str], workdir: Path) -> dict:
    with tempfile.TemporaryDirectory(dir=workdir) as temporary:
        temp = Path(temporary)
        (temp / "task_ids.json").write_text(json.dumps(REPLAY_SPEC["task_ids"]))
        (temp / "slots.json").write_text(json.dumps(sorted(set(slots))))
        output = temp / "replay.json"
        command = [
            sys.executable, "-I", str(Path(__file__).with_name("replay_worker.py")),
            "--code-dir", str(code_dir), "--shard", str(shard),
            "--selection-seed", str(REPLAY_SPEC["selection_seed"]),
            "--selection-size", str(REPLAY_SPEC["selection_size"]),
            "--plan-seed", str(REPLAY_SPEC["plan_seed"]), "--style", REPLAY_SPEC["style"],
            "--task-ids", str(temp / "task_ids.json"), "--slots", str(temp / "slots.json"),
            "--output", str(output),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip().splitlines()[-1:] or ["sem detalhe"]
            raise InputError(f"O replay do plano falhou: {detail[0][:300]}")
        return json.loads(output.read_text(encoding="utf-8"))


def build_rows(replay: dict, key_rows: list[dict], items: list[dict], csv_rows: list[dict], revision: str) -> tuple[list[dict], dict]:
    """Join the replay to the identity key and verify every published fact."""

    if replay.get("planned_pairs") != REPLAY_SPEC["expected_pairs"]:
        raise InputError("O replay não reproduz os 3.921 pares do plano original.")
    if replay.get("shard_rows") != REPLAY_SPEC["expected_shard_rows"] or len(replay.get("selected_rows", [])) != REPLAY_SPEC["selection_size"]:
        raise InputError("A seleção reconstruída não tem o tamanho esperado.")
    if replay.get("style") != REPLAY_SPEC["style"]:
        raise InputError("O estilo do replay difere do fixado.")
    item_index = {item["item"]: item for item in items}
    difficulty = {row["id_saida_cega"]: row["dificuldade"] for row in csv_rows}
    slots = replay.get("slots", {})
    rows, matched_slots = [], set()
    for key in sorted(key_rows, key=lambda row: row["id_saida_cega"]):
        match = SLOT_PATTERN.fullmatch(key["candidate_id"])
        if not match:
            raise InputError("candidate_id fora do padrão slot-NNNNNNNN-aN.")
        slot = slots.get(match.group(1))
        item = item_index[key["id_item"]]
        if slot is None:
            raise InputError("O replay não contém um slot da amostra cega.")
        if slot["document_id"] != key["document_id"] or slot["task"] != item["tarefa"] or slot["difficulty"] != difficulty[key["id_saida_cega"]]:
            raise InputError("O replay diverge da amostra em documento, tarefa ou dificuldade.")
        matched_slots.add(match.group(1))
        rows.append({
            "braco": key["braco"], "candidate_id": key["candidate_id"], "document_id": key["document_id"],
            "task": slot["task"], "variant": slot["variant"], "difficulty": slot["difficulty"],
            "task_instructions": slot["task_instructions"], "response_format": slot["response_format"],
            "task_contract": {
                "source": "replay", "variant_key": slot["variant_key"],
                "reasoning_style": REPLAY_SPEC["style"], **slot["derived_contract"],
            },
            "original_payload": None, "rendered_example": None,
            "provenance_revision": revision, "provenance_kind": "replay",
        })
    summary = {
        "provenance_rows": len(rows), "matched_slots": len(matched_slots),
        "matched_documents": len({row["document_id"] for row in rows}),
        "verified_fields": ["slot", "document_id", "task", "difficulty"],
    }
    return rows, summary


def reconstruct(data_dir: Path, env_file: Path, key_path: Path, destination: Path, repo: Path) -> dict:
    from .core import load_blind_dataset

    items, csv_rows, manifest = load_blind_dataset(data_dir)
    key_rows = load_key(key_path, items)
    workdir = data_dir / "private" / "replay"
    workdir.mkdir(parents=True, exist_ok=True)
    code_dir = export_generator_code(repo, workdir)
    shard = fetch_pool_shard(workdir / "pool", env_file)
    slots = [SLOT_PATTERN.fullmatch(row["candidate_id"]).group(1) for row in key_rows if SLOT_PATTERN.fullmatch(row["candidate_id"])]
    replay = run_worker(code_dir, shard["path"], slots, workdir)
    revision = (
        f"replay:{REPLAY_SPEC['code_package']}@{REPLAY_SPEC['code_revision']};style={REPLAY_SPEC['style']};"
        f"plan_seed={REPLAY_SPEC['plan_seed']};selection=random.Random({REPLAY_SPEC['selection_seed']})"
        f".shuffle(range({REPLAY_SPEC['expected_shard_rows']}))[:{REPLAY_SPEC['selection_size']}];"
        f"pool={REPLAY_SPEC['pool_repo']}@{REPLAY_SPEC['pool_revision']}:{REPLAY_SPEC['pool_file']}#sha256={shard['sha256']}"
    )
    rows, summary = build_rows(replay, key_rows, items, csv_rows, revision)
    write_jsonl(destination, rows)
    report = {
        "format": "model-eval-blind/replay-provenance-v1", "spec": REPLAY_SPEC,
        "dataset_revision": manifest["revision"],
        "blind_files": {name: file_hash(data_dir / "blind" / name) for name in BLIND_FILES},
        "key_sha256": file_hash(key_path), "pool_shard": {"sha256": shard["sha256"], "bytes": shard["bytes"]},
        "planned_pairs": replay["planned_pairs"], "plan_hash": replay["plan_hash"],
        "selected_rows_hash": digest_json(replay["selected_rows"]),
        "generator_system_prompt": replay["generator_system_prompt"],
        "generator_system_prompt_sha256": digest_json(replay["generator_system_prompt"]),
        "provenance_sha256": file_hash(destination), "provenance_path": str(destination.resolve()),
        "unavailable": ["original_payload", "rendered_example (arquivo original da geração)"],
        **summary,
    }
    write_json(destination.with_name("replay_manifest.json"), report)
    return report
