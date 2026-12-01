from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import requests
from huggingface_hub.utils import HfHubHTTPError

from conftest import build_dataset, fake_config
from dataset_task_labeler.config import LabelerConfig
from dataset_task_labeler.engine import run_labeling
from dataset_task_labeler.export import export_dataset
from dataset_task_labeler.split_publish import SplitPublishError, publish_split
from dataset_task_labeler.state import RunState


@dataclass
class Repository:
    commits: dict[str, dict[str, bytes]]
    branches: dict[str, str]
    parents: dict[str, str] = field(default_factory=dict)


class AtomicHub:
    """Hub fixture retaining immutable trees and checking optimistic parents."""

    def __init__(self, config: LabelerConfig) -> None:
        root = config.dataset.local_path
        assert root is not None
        source = {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}
        source[".gitattributes"] = b"*.parquet filter=lfs diff=lfs merge=lfs -text\n"
        source["pool_manifest.json"] = b'{"original_pool":true}\n'
        self.repos = {
            config.dataset.repo_id: Repository({config.dataset.revision: source}, {"main": config.dataset.revision})
        }
        self.calls: list[dict[str, Any]] = []
        self.counter = 0
        self.race_changes: dict[str, bytes] | None = None
        self.corrupt_path: str | None = None
        self.extra_change: str | None = None

    def clone(self, source_repo: str, target_repo: str, sha: str) -> None:
        origin = self.repos[source_repo]
        source_sha = origin.branches["main"]
        self.repos[target_repo] = Repository({sha: dict(origin.commits[source_sha])}, {"main": sha})

    def tree(self, repo: str, revision: str) -> dict[str, bytes]:
        storage = self.repos[repo]
        return storage.commits[storage.branches.get(revision, revision)]

    def side_commit(self, repo: str, changes: dict[str, bytes], branch: str = "main") -> str:
        storage = self.repos[repo]
        parent = storage.branches[branch]
        files = {**storage.commits[parent], **changes}
        self.counter += 1
        sha = hashlib.sha1(f"{repo}:{parent}:{self.counter}".encode()).hexdigest()
        storage.commits[sha] = files
        storage.parents[sha] = parent
        storage.branches[branch] = sha
        return sha

    def list_repo_refs(self, repo_id: str, *, repo_type: str) -> Any:
        assert repo_type == "dataset"
        storage = self.repos[repo_id]
        return SimpleNamespace(
            branches=[SimpleNamespace(name=name, target_commit=sha) for name, sha in storage.branches.items()],
            tags=[],
        )

    def list_repo_commits(self, repo_id: str, *, repo_type: str, revision: str) -> list[Any]:
        storage = self.repos[repo_id]
        sha = storage.branches.get(revision, revision)
        commits = []
        while sha:
            commits.append(SimpleNamespace(commit_id=sha))
            sha = storage.parents.get(sha, "")
        return commits

    def dataset_info(self, repo_id: str, *, revision: str, files_metadata: bool) -> Any:
        assert files_metadata
        storage = self.repos[repo_id]
        sha = storage.branches.get(revision, revision)
        files = storage.commits[sha]
        siblings = []
        for name, data in files.items():
            # Exercise both LFS and ordinary Git blob identities.
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if name.endswith(".parquet") else None
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            siblings.append(SimpleNamespace(rfilename=name, size=len(data), lfs=lfs, blob_id=blob))
        return SimpleNamespace(sha=sha, siblings=siblings)

    def create_branch(self, repo_id: str, *, repo_type: str, branch: str, revision: str) -> None:
        storage = self.repos[repo_id]
        sha = storage.branches.get(revision, revision)
        assert sha in storage.commits
        storage.branches[branch] = sha

    def create_commit(
        self, *, repo_id: str, repo_type: str, revision: str, parent_commit: str,
        operations: Any, commit_message: str,
    ) -> Any:
        assert repo_type == "dataset"
        operations = list(operations)
        self.calls.append({"repo": repo_id, "branch": revision, "parent": parent_commit,
                           "paths": [operation.path_in_repo for operation in operations]})
        if self.race_changes is not None:
            changes, self.race_changes = self.race_changes, None
            self.side_commit(repo_id, changes, revision)
        if self.repos[repo_id].branches[revision] != parent_commit:
            response = requests.Response()
            response.status_code = 409
            response.url = "https://huggingface.co/api/datasets/test/commit/main"
            raise HfHubHTTPError("parent commit does not match", response=response)
        changes = {}
        for operation in operations:
            source = operation.path_or_fileobj
            if isinstance(source, bytes):
                data = source
            elif isinstance(source, (str, Path)):
                data = Path(source).read_bytes()
            else:
                source.seek(0)
                data = source.read()
            changes[operation.path_in_repo] = data
        if self.corrupt_path:
            changes[self.corrupt_path] = changes[self.corrupt_path] + b"corrupt"
        if self.extra_change:
            changes[self.extra_change] = b"unexpected write"
        return SimpleNamespace(oid=self.side_commit(repo_id, changes, revision))


class AtomicRemote:
    def __init__(self, hub: AtomicHub, repo: str) -> None:
        self.hub = hub
        self.repo = repo

    def open(self, path: str, sha: str) -> io.BytesIO:
        return io.BytesIO(self.hub.tree(self.repo, sha)[path])

    def read_bytes(self, path: str, sha: str) -> bytes:
        return self.hub.tree(self.repo, sha)[path]


@dataclass
class ExportedSplit:
    work: Path
    config: LabelerConfig
    hub: AtomicHub

    def publish(self, **kwargs: Any) -> dict[str, Any]:
        repo = kwargs.get("repo_id") or self.config.dataset.repo_id
        return publish_split(
            self.work, self.config, split="train", token="test-token", branch="main",
            api=self.hub, remote=AtomicRemote(self.hub, repo), use_datasets=False,
            log=lambda _message: None, **kwargs,
        )


@pytest.fixture
def exported_split(tmp_path: Path) -> ExportedSplit:
    root = build_dataset(tmp_path / "source", markers={3: "⟦uncertain⟧"})
    (root / "data" / "validation-00000-of-00001.parquet").rename(root / "data" / "reserve-00000-of-00001.parquet")
    readme = root / "README.md"
    readme.write_text(readme.read_text().replace("validation", "reserve"))
    config = fake_config(root, tmp_path, train_rows=48)
    config.dataset.splits = ("train", "reserve")
    config.dataset.expected_rows = {"train": 48, "reserve": 9}
    work = tmp_path / "run"
    result = run_labeling(work, config)
    assert result.status == "completed"
    export_dataset(work, config, workers=2, log=lambda _message: None)
    return ExportedSplit(work, config, AtomicHub(config))


def _annotated_reserve(raw: bytes) -> bytes:
    table = pq.read_table(io.BytesIO(raw))
    table = table.append_column("sft_applicable_tasks", pa.array([["closed_qa"]] * table.num_rows, type=pa.list_(pa.string())))
    output = io.BytesIO()
    pq.write_table(table, output)
    return output.getvalue()


def test_commit_updates_only_train_and_its_sidecar_preserving_labeled_reserve(exported_split: ExportedSplit) -> None:
    data = exported_split
    repo = data.config.dataset.repo_id
    reserve_path = "data/reserve-00000-of-00001.parquet"
    reserve = _annotated_reserve(data.hub.tree(repo, "main")[reserve_path])
    parent = data.hub.side_commit(repo, {reserve_path: reserve,
        "task_labels_manifests/reserve.json": b'{"split":"reserve","labeled":true}\n'})
    before = dict(data.hub.tree(repo, parent))

    report = data.publish()

    assert len(data.hub.calls) == 1
    assert data.hub.calls[0]["branch"] == "main"
    assert data.hub.calls[0]["parent"] == parent
    allowed = {"data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet",
               "task_labels_manifests/train.json"}
    assert set(data.hub.calls[0]["paths"]) == allowed
    after = data.hub.tree(repo, report["sha"])
    assert {name: content for name, content in after.items() if name not in allowed} == {
        name: content for name, content in before.items() if name not in allowed}
    assert after[reserve_path] == reserve
    assert report["parent_sha"] == parent
    assert report["created_commit"] is True
    sidecar = json.loads(after["task_labels_manifests/train.json"])
    assert sidecar["coverage"]["labeled_splits"] == ["train"]
    assert {item["split"] for item in sidecar["files"]} == {"train"}
    assert sidecar["splits"]["train"]["rows"] == 48
    assert report["validation"]["files_checked"] == 2


def test_stale_export_is_rejected_before_any_commit(exported_split: ExportedSplit) -> None:
    data = exported_split
    with RunState.open(data.work) as state:
        with state.connection:
            state.connection.execute("UPDATE results SET updated_at = updated_at + 1 WHERE input_id = (SELECT MIN(input_id) FROM results)")
    with pytest.raises(SplitPublishError, match="stale"):
        data.publish()
    assert not data.hub.calls


def test_incomplete_manifest_is_rejected_before_any_commit(exported_split: ExportedSplit) -> None:
    data = exported_split
    path = data.work / "export" / "task_labels_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["coverage"]["labeled_rows"] -= 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(SplitPublishError, match="incomplete"):
        data.publish()
    assert not data.hub.calls


def test_missing_result_blocks_publication_even_when_manifest_claims_complete(exported_split: ExportedSplit) -> None:
    data = exported_split
    with RunState.open(data.work) as state:
        with state.connection:
            state.connection.execute("DELETE FROM results WHERE input_id = (SELECT MIN(input_id) FROM results)")
    with pytest.raises(SplitPublishError, match="not complete"):
        data.publish()
    assert not data.hub.calls


def test_corrupted_local_parquet_is_rejected_before_upload(exported_split: ExportedSplit) -> None:
    data = exported_split
    path = data.work / "export/data/train-00000-of-00002.parquet"
    with path.open("ab") as handle:
        handle.write(b"corrupt")
    with pytest.raises(SplitPublishError, match="local exported file differs"):
        data.publish()
    assert not data.hub.calls


@pytest.mark.parametrize("failure", ["target", "unrelated"])
def test_remote_validation_failure_never_writes_success_receipt(exported_split: ExportedSplit, failure: str) -> None:
    data = exported_split
    if failure == "target":
        data.hub.corrupt_path = "data/train-00000-of-00002.parquet"
    else:
        data.hub.extra_change = "README.md"
    with pytest.raises(SplitPublishError, match="differs|unrelated"):
        data.publish()
    assert not list(data.work.rglob("publish-split-*.json"))
    assert not list((data.work / "publications").rglob("*.json"))


def test_identical_publication_is_idempotent_even_without_local_receipt(exported_split: ExportedSplit) -> None:
    data = exported_split
    first = data.publish()
    receipts = list(data.work.rglob("publish-split-*.json")) + list((data.work / "publications").rglob("*.json"))
    for receipt in receipts:
        receipt.unlink()
    second = data.publish()
    assert len(data.hub.calls) == 1
    assert second["sha"] == first["sha"]
    assert second["created_commit"] is False


def test_concurrent_reserve_commit_is_preserved_after_parent_conflict(exported_split: ExportedSplit) -> None:
    data = exported_split
    repo = data.config.dataset.repo_id
    path = "data/reserve-00000-of-00001.parquet"
    reserve = _annotated_reserve(data.hub.tree(repo, "main")[path])
    data.hub.race_changes = {path: reserve, "task_labels_manifests/reserve.json": b'{"published":"in parallel"}'}
    report = data.publish()
    assert len(data.hub.calls) == 2
    assert data.hub.calls[0]["parent"] != data.hub.calls[1]["parent"]
    after = data.hub.tree(repo, report["sha"])
    assert after[path] == reserve
    assert after["task_labels_manifests/reserve.json"] == b'{"published":"in parallel"}'


def test_unexpected_prior_train_edit_is_not_overwritten(exported_split: ExportedSplit) -> None:
    data = exported_split
    data.hub.side_commit(data.config.dataset.repo_id, {"data/train-00000-of-00002.parquet": b"someone else's data"})
    with pytest.raises(SplitPublishError, match="unexpected prior edits"):
        data.publish()
    assert not data.hub.calls


def test_publish_to_source_and_personal_mirror_keeps_separate_receipts(exported_split: ExportedSplit) -> None:
    data = exported_split
    origin = data.config.dataset.repo_id
    mirror = "costadev00/fake-dataset"
    mirror_base = "f" * 40
    data.hub.clone(origin, mirror, mirror_base)
    reserve_path = "data/reserve-00000-of-00001.parquet"
    reserve = _annotated_reserve(data.hub.tree(mirror, "main")[reserve_path])
    mirror_parent = data.hub.side_commit(mirror, {reserve_path: reserve})
    origin_before = dict(data.hub.tree(origin, "main"))
    mirror_before = dict(data.hub.tree(mirror, "main"))

    origin_report = data.publish()
    mirror_report = data.publish(repo_id=mirror)

    assert [call["repo"] for call in data.hub.calls] == [origin, mirror]
    assert origin_report["sha"] != mirror_report["sha"]
    assert mirror_report["repo_id"] == mirror
    assert mirror_report["source_repo_id"] == origin
    assert data.config.dataset.repo_id == origin
    mirror_manifest = json.loads(data.hub.tree(mirror, mirror_report["sha"])["task_labels_manifests/train.json"])
    assert mirror_manifest["dataset"]["repo_id"] == origin
    assert mirror_manifest["dataset"]["base_revision"] == data.config.dataset.revision
    assert mirror_report["parent_sha"] == mirror_parent
    assert data.config.dataset.revision not in data.hub.repos[mirror].commits
    assert data.hub.tree(origin, origin_report["sha"])[reserve_path] == origin_before[reserve_path]
    assert data.hub.tree(mirror, mirror_report["sha"])[reserve_path] == mirror_before[reserve_path] == reserve
    for repo, report in ((origin, origin_report), (mirror, mirror_report)):
        receipt = data.work / "publications" / repo / "train.json"
        assert json.loads(receipt.read_text())["sha"] == report["sha"]
    legacy = json.loads((data.work / "publish-split-train.json").read_text())
    assert legacy["repo_id"] == origin
    assert legacy["sha"] == origin_report["sha"]


def test_personal_mirror_with_foreign_train_is_refused(exported_split: ExportedSplit) -> None:
    data = exported_split
    mirror = "costadev00/fake-dataset"
    data.hub.clone(data.config.dataset.repo_id, mirror, "e" * 40)
    data.hub.side_commit(mirror, {"data/train-00000-of-00002.parquet": b"unrelated dataset"})
    with pytest.raises(SplitPublishError, match="unexpected prior edits"):
        data.publish(repo_id=mirror)
    assert not data.hub.calls
