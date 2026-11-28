"""Publication of a verified export to a staging branch, remote validation and tagging."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from dataset_task_labeler.config import LabelerConfig
from dataset_task_labeler.export import EXPORT_DIR, MANIFEST_NAME
from dataset_task_labeler.taxonomy import validate_task_list


PUBLISH_REPORT = "publish.json"


class PublishError(RuntimeError):
    pass


def read_token(env_name: str, *, dotenv_path: Path | None = None) -> str | None:
    """Token from the environment, else the same key in ``.env`` (only that key is read)."""

    value = os.environ.get(env_name)
    if value:
        return value
    path = dotenv_path or Path(".env")
    if path.exists():
        try:
            from dotenv import dotenv_values
        except ImportError:
            return None
        found = dotenv_values(path).get(env_name)
        return found or None
    return None


def _load_manifest(work_dir: Path) -> dict[str, Any]:
    path = work_dir / EXPORT_DIR / MANIFEST_NAME
    if not path.exists():
        raise PublishError(f"{path} not found; run `export` first")
    return json.loads(path.read_text(encoding="utf-8"))


class HubRemote:
    """Reads a dataset repository at a fixed commit."""

    def __init__(self, repo_id: str, token: str | None) -> None:
        self.repo_id = repo_id
        self.token = token

    def open(self, path: str, sha: str) -> Any:
        from huggingface_hub import HfFileSystem

        return HfFileSystem(token=self.token).open(f"datasets/{self.repo_id}@{sha}/{path}", "rb")

    def read_bytes(self, path: str, sha: str) -> bytes:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.repo_id, path, repo_type="dataset", revision=sha, token=self.token)).read_bytes()


def validate_remote(
    api: Any,
    config: LabelerConfig,
    manifest: dict[str, Any],
    sha: str,
    *,
    export_dir: Path,
    remote: Any = None,
    sample_rows: int = 64,
    use_datasets: bool = True,
) -> dict[str, Any]:
    """Reopen the remote commit by SHA and check files, schema and both splits."""

    remote = remote or HubRemote(config.dataset.repo_id, getattr(api, "token", None))

    info = api.dataset_info(config.dataset.repo_id, revision=sha, files_metadata=True)
    if info.sha != sha:
        raise PublishError(f"remote resolved {sha} to {info.sha}")
    siblings = {item.rfilename: item for item in info.siblings or []}
    checked = 0
    for entry in manifest["files"]:
        sibling = siblings.get(entry["path"])
        if sibling is None:
            raise PublishError(f"{entry['path']} is missing at {sha}")
        lfs = getattr(sibling, "lfs", None)
        remote_sha = getattr(lfs, "sha256", None)
        if remote_sha != entry["sha256"] or sibling.size != entry["size"]:
            raise PublishError(f"{entry['path']} differs at {sha}: sha256 {remote_sha} size {sibling.size}")
        checked += 1
    for name in ("README.md", MANIFEST_NAME):
        if remote.read_bytes(name, sha) != (export_dir / name).read_bytes():
            raise PublishError(f"{name} at the remote commit differs from the export")

    import pyarrow.parquet as pq

    footers = 0
    for entry in manifest["files"]:
        with remote.open(entry["path"], sha) as handle:
            metadata = pq.ParquetFile(handle)
            if metadata.metadata.num_rows != entry["rows"]:
                raise PublishError(f"{entry['path']} has {metadata.metadata.num_rows} rows at {sha}")
            if config.output_column not in metadata.schema_arrow.names:
                raise PublishError(f"{entry['path']} has no {config.output_column} column at {sha}")
        footers += 1
    splits: dict[str, Any] = {}
    # With a selection pool only its rows were evaluated; the rest of train is null by design.
    scoped = bool((manifest.get("coverage") or {}).get("scope"))
    if use_datasets:
        from datasets import load_dataset

        for split in config.dataset.splits:
            stream = load_dataset(config.dataset.repo_id, split=split, revision=sha, streaming=True, token=getattr(api, "token", None))
            seen = 0
            for row in stream.take(sample_rows):
                value = row[config.output_column]
                if split in config.dataset.label_splits:
                    if value is None and scoped:
                        seen += 1
                        continue
                    if not isinstance(value, list):
                        raise PublishError(f"{split}: {config.output_column} is {type(value).__name__}, expected list")
                    validate_task_list(value)
                elif value is not None:
                    raise PublishError(f"{split}: {config.output_column} must be null")
                seen += 1
            if seen == 0:
                raise PublishError(f"{split}: no rows streamed from {sha}")
            splits[split] = seen
    return {"sha": sha, "files_checked": checked, "footers_checked": footers, "streamed_rows": splits}


def publish(
    work_dir: Path,
    config: LabelerConfig,
    *,
    token: str | None,
    tag: str | None = None,
    staging_branch: str | None = None,
    api: Any = None,
    remote: Any = None,
    num_workers: int | None = None,
    log: Any = print,
    use_datasets: bool = True,
) -> dict[str, Any]:
    from huggingface_hub import HfApi

    manifest = _load_manifest(work_dir)
    if manifest["dataset"]["base_revision"] != config.dataset.revision:
        raise PublishError("the export was built from a different base revision")
    if manifest["fingerprints"] != config.fingerprints():
        raise PublishError("the export was built with different models, prompt or taxonomy; run `export` again")
    tag = tag or config.publish.tag
    branch = staging_branch or config.publish.staging_branch
    repo = config.dataset.repo_id
    api = api or HfApi(token=token)
    export_dir = work_dir / EXPORT_DIR

    refs = api.list_repo_refs(repo, repo_type="dataset")
    tags = {item.name: item.target_commit for item in refs.tags}
    branches = {item.name: item.target_commit for item in refs.branches}
    if tag in tags:
        existing = tags[tag]
        report_path = work_dir / PUBLISH_REPORT
        if report_path.exists() and json.loads(report_path.read_text(encoding="utf-8")).get("sha") == existing:
            log(f"tag {tag} já aponta para {existing}; nada a fazer")
            return json.loads(report_path.read_text(encoding="utf-8"))
        raise PublishError(f"tag {tag} already exists at {existing}; choose another tag")

    if branch not in branches:
        log(f"criando a branch {branch} a partir de {config.dataset.revision}")
        api.create_branch(repo, repo_type="dataset", branch=branch, revision=config.dataset.revision)
    else:
        history = {commit.commit_id for commit in api.list_repo_commits(repo, repo_type="dataset", revision=branch)}
        if config.dataset.revision not in history:
            raise PublishError(f"branch {branch} does not descend from {config.dataset.revision}")

    log(f"enviando {len(manifest['files'])} arquivos para {repo}@{branch} (upload retomável)")
    api.upload_large_folder(
        repo_id=repo,
        folder_path=export_dir,
        repo_type="dataset",
        revision=branch,
        allow_patterns=["data/*.parquet", "README.md", MANIFEST_NAME],
        num_workers=num_workers,
        print_report=False,
    )
    head = {item.name: item.target_commit for item in api.list_repo_refs(repo, repo_type="dataset").branches}[branch]
    log(f"validando o commit remoto {head}")
    validation = validate_remote(api, config, manifest, head, export_dir=export_dir, remote=remote, use_datasets=use_datasets)
    api.create_tag(
        repo,
        repo_type="dataset",
        tag=tag,
        revision=head,
        tag_message=(
            f"{config.output_column} ({manifest['taxonomy']['version']}) over {config.dataset.revision}; "
            f"primary={config.primary.model}, review={config.review.model}"
        ),
    )
    report = {
        "repo_id": repo,
        "tag": tag,
        "branch": branch,
        "sha": head,
        "base_revision": config.dataset.revision,
        "validation": validation,
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": f"https://huggingface.co/datasets/{repo}/tree/{tag}",
    }
    (work_dir / PUBLISH_REPORT).write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"tag {tag} criada em {head}")
    return report
