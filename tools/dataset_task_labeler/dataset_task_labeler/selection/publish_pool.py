"""Publish the materialized pool dataset to the Hugging Face Hub without ever exposing it ungated.

The repository is created private, the files are uploaded (resumable) and
checked against the local manifest by size and LFS sha256, and only then is
gating switched on and the repository made visible. A repository that already
exists public and ungated is refused, since uploading there would publish the
texts without the access gate.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dataset_task_labeler.selection.materialize import MANIFEST_FILE


class PoolPublishError(RuntimeError):
    pass


def _remote_files(api: Any, repo_id: str) -> dict[str, Any]:
    info = api.dataset_info(repo_id, files_metadata=True)
    return {sibling.rfilename: sibling for sibling in info.siblings or []}


def verify_remote_files(api: Any, repo_id: str, manifest: dict[str, Any]) -> int:
    """Every manifest file is on the Hub with the same size and LFS sha256."""

    remote = _remote_files(api, repo_id)
    for entry in manifest["files"]:
        sibling = remote.get(entry["path"])
        if sibling is None:
            raise PoolPublishError(f"{entry['path']} is missing from {repo_id}")
        lfs = getattr(sibling, "lfs", None)
        remote_sha = getattr(lfs, "sha256", None) if lfs is not None else None
        if remote_sha != entry["sha256"] or (sibling.size is not None and sibling.size != entry["size"]):
            raise PoolPublishError(f"{entry['path']} differs on the Hub (size or sha256)")
    for name in ("README.md", MANIFEST_FILE):
        if name not in remote:
            raise PoolPublishError(f"{name} is missing from {repo_id}")
    return len(manifest["files"])


def publish_pool_dataset(
    folder: Path,
    repo_id: str,
    *,
    api: Any,
    gated: str = "manual",
    stream_check: Callable[[str], dict[str, int]] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Upload ``folder`` (README.md, the manifest and data/*.parquet) to ``repo_id`` and gate it."""

    manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
    if not (folder / "README.md").exists():
        raise PoolPublishError(f"{folder}/README.md is missing; build the dataset first")
    try:
        info = api.dataset_info(repo_id)
    except Exception as exc:  # noqa: BLE001 - any lookup failure that means "not there"
        if exc.__class__.__name__ not in {"RepositoryNotFoundError", "RevisionNotFoundError", "KeyError"}:
            raise
        info = None
    if info is None:
        api.create_repo(repo_id, repo_type="dataset", private=True)
        log(f"repositório {repo_id} criado privado")
    elif not getattr(info, "private", False) and not getattr(info, "gated", False):
        raise PoolPublishError(f"{repo_id} already exists public and ungated; refusing to upload the texts there")
    else:
        log(f"repositório {repo_id} já existe (privado={info.private}, gated={info.gated}); retomando o envio")
    api.upload_large_folder(repo_id=repo_id, folder_path=str(folder), repo_type="dataset")
    checked = verify_remote_files(api, repo_id, manifest)
    log(f"{checked} arquivos conferidos no Hub (tamanho e sha256)")
    api.update_repo_settings(repo_id, repo_type="dataset", gated=gated)
    api.update_repo_settings(repo_id, repo_type="dataset", private=False)
    final = api.dataset_info(repo_id)
    if getattr(final, "private", True) or getattr(final, "gated", None) != gated:
        raise PoolPublishError(f"{repo_id} ended with private={final.private}, gated={final.gated}; expected public and gated={gated}")
    streamed = stream_check(repo_id) if stream_check is not None else {}
    return {"repo_id": repo_id, "sha": getattr(final, "sha", None), "files_checked": checked, "gated": final.gated, "private": final.private, "streamed": streamed}


def stream_splits(repo_id: str, splits: list[str], token: str | None, rows: int = 3) -> dict[str, int]:
    """Read the first rows of each split through ``datasets``, as a user would."""

    from datasets import load_dataset

    seen = {}
    for split in splits:
        stream = load_dataset(repo_id, split=split, streaming=True, token=token)
        seen[split] = sum(1 for _row in stream.take(rows))
        if not seen[split]:
            raise PoolPublishError(f"{repo_id}: no rows streamed from split {split}")
    return seen
