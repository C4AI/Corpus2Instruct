"""Publish one completely labeled split without replacing any other split."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import time
from pathlib import Path, PurePosixPath
from typing import Any

from dataset_task_labeler.config import LabelerConfig
from dataset_task_labeler.export import EXPORT_DIR, MANIFEST_NAME
from dataset_task_labeler.publish import HubRemote, PublishError
from dataset_task_labeler.source import sha256_file
from dataset_task_labeler.state import RunState
from dataset_task_labeler.taxonomy import TAXONOMY_VERSION, taxonomy_fingerprint, validate_task_list


class SplitPublishError(PublishError):
    pass


def publication_receipt_path(work_dir: Path, split: str, repo_id: str) -> Path:
    """Keep an independent receipt for every destination repository."""

    parts = PurePosixPath(repo_id).parts
    _require(len(parts) == 2 and all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) and part not in {".", ".."} for part in parts), "invalid destination repository id")
    _require(bool(re.fullmatch(r"[A-Za-z0-9_-]+", split)), "invalid split name")
    return work_dir / "publications" / parts[0] / parts[1] / f"{split}.json"


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise SplitPublishError(message)


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _identity(sibling: Any) -> tuple[int, str]:
    size = _field(sibling, "size")
    lfs = _field(sibling, "lfs")
    digest = _field(lfs, "sha256") if lfs else None
    blob = _field(sibling, "blob_id")
    _require(size is not None and (digest or blob), "remote file metadata lacks a size or content hash")
    digest = f"sha256:{digest}" if digest else f"git:{blob}"
    return int(size), digest


def _inventory(api: Any, repo: str, sha: str) -> dict[str, Any]:
    info = api.dataset_info(repo, revision=sha, files_metadata=True)
    _require(info.sha == sha, f"Hub resolved immutable revision {sha} to {info.sha}")
    entries = {item.rfilename: item for item in info.siblings or []}
    for item in entries.values():
        _identity(item)
    return entries


def _matches(sibling: Any, entry: dict[str, Any], *, source: bool = False) -> bool:
    digest = entry["source_sha256" if source else "sha256"]
    identity = _identity(sibling)
    return identity[1] == f"sha256:{digest}" and (source or identity[0] == entry["size"])


def _local_export(work_dir: Path, config: LabelerConfig, split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    _require(split in config.dataset.splits and config.dataset.label_splits == (split,), "configure exactly the requested labeled split")
    expected = config.dataset.expected_rows.get(split)
    _require(isinstance(expected, int) and expected > 0, f"expected_rows must fix the full size of {split}")
    path = work_dir / EXPORT_DIR / MANIFEST_NAME
    _require(path.is_file(), "no export manifest; run export first")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    _require(manifest.get("format") == "dataset-task-labeler/manifest-v1", "unsupported export manifest")
    _require(manifest.get("dataset") == {"repo_id": config.dataset.repo_id, "base_revision": config.dataset.revision}, "export dataset/base revision differs from the configuration")
    _require(manifest.get("fingerprints") == config.fingerprints(), "export models, prompt or taxonomy differ; export again")
    _require(manifest.get("column") == config.output_column, "export label column differs")
    taxonomy = manifest.get("taxonomy", {})
    _require(taxonomy.get("version") == TAXONOMY_VERSION and taxonomy.get("fingerprint") == taxonomy_fingerprint(), "export taxonomy differs")
    coverage = manifest.get("coverage", {})
    split_info = manifest.get("splits", {}).get(split, {})
    _require(not coverage.get("scope") and not coverage.get("out_of_scope_rows") and coverage.get("labeled_splits") == [split] and coverage.get("labeled_rows") == expected, "split export is scoped or incomplete")
    _require(split_info.get("labeled") is True and split_info.get("rows") == expected and not split_info.get("out_of_scope_rows"), "split export does not cover all expected rows")
    files = [item for item in manifest.get("files", []) if item.get("split") == split]
    names = [item["path"] for item in files]
    pattern = config.dataset.file_glob.format(split=split)
    _require(files and len(set(names)) == len(names), "split export repeats or omits file paths")
    for name in names:
        relative = PurePosixPath(name)
        _require(not relative.is_absolute() and ".." not in relative.parts and fnmatch.fnmatch(name, pattern), f"invalid split file path: {name}")
    _require(sum(item["rows"] for item in files) == expected and split_info.get("files") == len(files), "split export row/file counts differ")
    with RunState.open(work_dir, read_only=True) as state:
        _require(not state.scope_size(), "a scoped run cannot publish a complete split")
        primary = state.find_fingerprint(config.fingerprints()["primary"])
        review = state.find_fingerprint(config.fingerprints()["review"])
        _require(primary is not None and review is not None, "current model results are missing")
        counts = state.scope_counts(primary, review, limit_global=expected, max_attempts=config.max_attempts)
        _require(counts["target_rows"] == expected and counts["finalized_rows"] == expected and not any(counts[key] for key in ("review_rows", "long_rows", "error_rows")), "labeling is not complete for the full split")
        row = state.connection.execute("SELECT COUNT(*), COALESCE(MAX(updated_at), 0) FROM results").fetchone()
        _require(manifest.get("results_version") == {"results": int(row[0]), "last_update": float(row[1])}, "export is stale relative to current results; export again")
        shards = {shard.path: shard for shard in state.shards(split)}
        _require(set(names) == set(shards), "export does not match the indexed split file inventory")
        for item in files:
            shard = shards[item["path"]]
            _require(item["rows"] == shard.num_rows and item["source_sha256"] == shard.sha256, f"export source identity differs: {item['path']}")
    for item in files:
        local = work_dir / EXPORT_DIR / item["path"]
        _require(local.is_file() and local.stat().st_size == item["size"] and sha256_file(local) == item["sha256"], f"local exported file differs from its manifest: {item['path']}")
        parquet = pq.ParquetFile(local)
        _require(parquet.metadata.num_rows == item["rows"] and parquet.num_row_groups == item["row_groups"], f"local Parquet row counts differ: {item['path']}")
        _require(config.output_column in parquet.schema_arrow.names, f"local Parquet lacks labels: {item['path']}")
        kind = parquet.schema_arrow.field(config.output_column).type
        _require(pa.types.is_list(kind) and pa.types.is_string(kind.value_type), f"invalid label column type: {item['path']}")
        for batch in parquet.iter_batches(columns=[config.output_column]):
            for value in batch.column(0).to_pylist():
                _require(value is not None, f"null label in completed split: {item['path']}")
                try:
                    validate_task_list(value)
                except ValueError as exc:
                    raise SplitPublishError(f"invalid label in {item['path']}: {exc}") from exc
    return manifest, files


def _sidecar(manifest: dict[str, Any], split: str, files: list[dict[str, Any]]) -> bytes:
    payload = {key: value for key, value in manifest.items() if key not in {"created_at", "replicas", "results_version"}}
    payload.update(format="dataset-task-labeler/split-manifest-v1", split=split, files=files, splits={split: manifest["splits"][split]})
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _conflict(exc: Exception) -> bool:
    from huggingface_hub.utils import HfHubHTTPError

    if not isinstance(exc, HfHubHTTPError):
        return False
    status = getattr(exc.response, "status_code", None)
    return status in (409, 412) or (status == 400 and any(word in str(exc).lower() for word in ("parent commit", "parent_commit", "commit has happened")))


def publish_split(
    work_dir: Path,
    config: LabelerConfig,
    *,
    split: str,
    token: str | None,
    branch: str | None = None,
    repo_id: str | None = None,
    api: Any = None,
    remote: Any = None,
    use_datasets: bool = True,
    log: Any = print,
    max_conflicts: int = 3,
) -> dict[str, Any]:
    """Commit only this split and its sidecar. Caller must hold the run lock."""
    import pyarrow.parquet as pq
    from huggingface_hub import CommitOperationAdd, HfApi

    work_dir = Path(work_dir)
    manifest, files = _local_export(work_dir, config, split)
    repo = repo_id or config.dataset.repo_id
    receipt = publication_receipt_path(work_dir, split, repo)
    branch = branch or config.publish.staging_branch
    api = api or HfApi(token=token)
    remote = remote or HubRemote(repo, token)
    sidecar_path = f"task_labels_manifests/{split}.json"
    sidecar = _sidecar(manifest, split, files)
    target_paths = {item["path"] for item in files}
    mutable_paths = target_paths | {sidecar_path}
    pattern = config.dataset.file_glob.format(split=split)
    # A content-identical personal mirror has its own commit history. Always
    # authenticate the original source at its pinned revision, then compare
    # destination files by content instead of changing the run's dataset id.
    base_files = _inventory(api, config.dataset.repo_id, config.dataset.revision)
    _require({name for name in base_files if fnmatch.fnmatch(name, pattern)} == target_paths, "export target inventory differs from the original dataset revision")
    for item in files:
        _require(_matches(base_files[item["path"]], item, source=True), f"original source hash differs: {item['path']}")

    def head() -> str | None:
        return next((ref.target_commit for ref in api.list_repo_refs(repo, repo_type="dataset").branches if ref.name == branch), None)

    if head() is None:
        try:
            api.create_branch(repo, repo_type="dataset", branch=branch, revision=config.dataset.revision if repo == config.dataset.repo_id else "main")
        except Exception as exc:
            if not _conflict(exc) or head() is None:
                raise

    created = False
    for attempt in range(max_conflicts + 1):
        parent = head()
        _require(parent is not None, f"publication branch disappeared: {branch}")
        if repo == config.dataset.repo_id:
            history = {item.commit_id for item in api.list_repo_commits(repo, repo_type="dataset", revision=parent)}
            _require(config.dataset.revision in history, "publication branch does not descend from the source revision")
        before = _inventory(api, repo, parent)
        _require({name for name in before if fnmatch.fnmatch(name, pattern)} == target_paths, "remote target split inventory changed unexpectedly")
        for item in files:
            _require(_matches(before[item["path"]], item, source=True) or _matches(before[item["path"]], item), f"remote target file has unexpected prior edits: {item['path']}")
        already = all(_matches(before[item["path"]], item) for item in files)
        if already and sidecar_path in before and remote.read_bytes(sidecar_path, parent) == sidecar:
            sha = parent
            log(f"{split} já está publicado em {sha}; validando sem criar outro commit")
            break
        operations = [CommitOperationAdd(path_in_repo=item["path"], path_or_fileobj=work_dir / EXPORT_DIR / item["path"]) for item in files]
        operations.append(CommitOperationAdd(path_in_repo=sidecar_path, path_or_fileobj=sidecar))
        try:
            log(f"publicando somente {split}: {len(files)} Parquets em {repo}@{branch}")
            commit = api.create_commit(repo_id=repo, repo_type="dataset", revision=branch, parent_commit=parent, operations=operations, commit_message=f"Label {split} with {manifest['taxonomy']['version']}")
        except Exception as exc:
            if attempt < max_conflicts and _conflict(exc) and head() != parent:
                log("a branch avançou durante o envio; atualizando o commit pai e preservando os outros arquivos")
                continue
            raise
        sha = _field(commit, "oid")
        _require(isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha), "Hub returned an invalid commit SHA")
        created = True
        break
    else:
        raise SplitPublishError("publication conflict retry limit exhausted")

    after = _inventory(api, repo, sha)
    _require(set(after) == set(before) | {sidecar_path}, "remote commit added or removed unexpected paths")
    for name in set(before) - mutable_paths:
        _require(_identity(after[name]) == _identity(before[name]), f"remote commit changed an unrelated file: {name}")
    for item in files:
        _require(_matches(after[item["path"]], item), f"remote target hash/size differs: {item['path']}")
        with remote.open(item["path"], sha) as handle:
            parquet = pq.ParquetFile(handle)
            _require(parquet.metadata.num_rows == item["rows"] and parquet.num_row_groups == item["row_groups"] and config.output_column in parquet.schema_arrow.names, f"remote Parquet metadata differs: {item['path']}")
            batch = next(parquet.iter_batches(batch_size=64, columns=[config.output_column]), None)
            _require(batch is not None, f"remote target file is empty: {item['path']}")
            for value in batch.column(0).to_pylist():
                _require(value is not None, f"remote completed split has null labels: {item['path']}")
                validate_task_list(value)
    _require(remote.read_bytes(sidecar_path, sha) == sidecar, "remote split manifest differs")
    streamed: dict[str, int] = {}
    if use_datasets:
        from datasets import load_dataset

        stream = load_dataset(repo, split=split, revision=sha, streaming=True, token=token)
        seen = 0
        for row in stream.take(64):
            _require(isinstance(row.get(config.output_column), list), f"streamed {split} label is not a list")
            validate_task_list(row[config.output_column])
            seen += 1
        _require(seen > 0, "no rows streamed from the published split")
        streamed[split] = seen
    report = {
        "repo_id": repo, "branch": branch, "split": split, "sha": sha,
        "parent_sha": parent, "base_revision": config.dataset.revision,
        "source_repo_id": config.dataset.repo_id,
        "created_commit": created, "manifest_path": sidecar_path,
        "manifest_sha256": hashlib.sha256(sidecar).hexdigest(),
        "validation": {"sha": sha, "files_checked": len(files), "footers_checked": len(files), "untouched_files_checked": len(set(before) - mutable_paths), "streamed_rows": streamed},
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": f"https://huggingface.co/datasets/{repo}/commit/{sha}",
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temporary = receipt.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(receipt)
    if repo == config.dataset.repo_id:
        legacy = work_dir / f"publish-split-{split}.json"
        temporary = legacy.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(legacy)
    log(f"{split} publicado e validado no commit {sha}")
    return report
