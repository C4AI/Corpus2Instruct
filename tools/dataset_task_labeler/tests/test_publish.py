from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dataset_task_labeler.config import LabelerConfig
from dataset_task_labeler.engine import run_labeling
from dataset_task_labeler.export import export_dataset
from dataset_task_labeler.publish import PublishError, publish, read_token


@dataclass
class FakeHub:
    """In-memory stand-in for the Hub API, keyed by commit SHA."""

    base: str
    calls: list[str] = field(default_factory=list)
    branches: dict[str, str] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)
    commits: dict[str, dict[str, bytes]] = field(default_factory=dict)
    parents: dict[str, str] = field(default_factory=dict)
    token: str = "secret"
    corrupt: str | None = None

    def __post_init__(self) -> None:
        self.branches["main"] = self.base
        self.commits[self.base] = {}

    def list_repo_refs(self, repo_id: str, repo_type: str) -> Any:
        return SimpleNamespace(
            branches=[SimpleNamespace(name=name, target_commit=sha) for name, sha in self.branches.items()],
            tags=[SimpleNamespace(name=name, target_commit=sha) for name, sha in self.tags.items()],
        )

    def create_branch(self, repo_id: str, *, repo_type: str, branch: str, revision: str) -> None:
        self.calls.append(f"create_branch:{branch}@{revision}")
        self.branches[branch] = revision

    def list_repo_commits(self, repo_id: str, *, repo_type: str, revision: str) -> list[Any]:
        sha = self.branches[revision]
        history = []
        while sha:
            history.append(SimpleNamespace(commit_id=sha))
            sha = self.parents.get(sha, "")
        return history

    def upload_large_folder(self, *, repo_id: str, folder_path: Path, repo_type: str, revision: str, allow_patterns: list[str], **_: Any) -> None:
        self.calls.append(f"upload:{revision}")
        files = dict(self.commits[self.branches[revision]])
        for path in Path(folder_path).rglob("*"):
            if path.is_file():
                relative = path.relative_to(folder_path).as_posix()
                if relative == "README.md" or relative.startswith("data/") or relative.endswith(".json"):
                    files[relative] = path.read_bytes()
        if self.corrupt:
            files[self.corrupt] = files[self.corrupt][:-10] + b"0" * 10
        sha = hashlib.sha1(repr(sorted(files)).encode() + revision.encode() + str(len(self.commits)).encode()).hexdigest()
        self.parents[sha] = self.branches[revision]
        self.commits[sha] = files
        self.branches[revision] = sha

    def dataset_info(self, repo_id: str, *, revision: str, files_metadata: bool) -> Any:
        files = self.commits[revision]
        siblings = [
            SimpleNamespace(rfilename=name, size=len(data), lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()))
            for name, data in files.items()
        ]
        return SimpleNamespace(sha=revision, siblings=siblings)

    def create_tag(self, repo_id: str, *, repo_type: str, tag: str, revision: str, tag_message: str) -> None:
        self.calls.append(f"create_tag:{tag}@{revision}")
        self.tags[tag] = revision


@dataclass
class FakeRemote:
    hub: FakeHub

    def open(self, path: str, sha: str) -> Any:
        return io.BytesIO(self.hub.commits[sha][path])

    def read_bytes(self, path: str, sha: str) -> bytes:
        return self.hub.commits[sha][path]


@pytest.fixture
def exported(tmp_path: Path, config: LabelerConfig) -> Path:
    work_dir = tmp_path / "work"
    run_labeling(work_dir, config)
    export_dataset(work_dir, config, workers=2, log=lambda _message: None)
    return work_dir


def test_publish_uploads_to_staging_validates_then_tags(exported: Path, config: LabelerConfig) -> None:
    hub = FakeHub(base=config.dataset.revision)
    report = publish(exported, config, token="secret", api=hub, remote=FakeRemote(hub), log=lambda _m: None, use_datasets=False)
    assert hub.calls[0] == f"create_branch:labels-staging@{config.dataset.revision}"
    assert hub.calls[1] == "upload:labels-staging"
    assert hub.calls[2].startswith("create_tag:labels-v1@")
    assert hub.tags["labels-v1"] == report["sha"] == hub.branches["labels-staging"]
    assert hub.branches["main"] == config.dataset.revision
    assert report["validation"]["files_checked"] == 3
    # A second publish is a no-op once the tag exists at the reported commit.
    again = publish(exported, config, token="secret", api=hub, remote=FakeRemote(hub), log=lambda _m: None, use_datasets=False)
    assert again["sha"] == report["sha"]
    assert sum(call.startswith("create_tag") for call in hub.calls) == 1


def test_publish_never_tags_a_corrupted_upload(exported: Path, config: LabelerConfig) -> None:
    hub = FakeHub(base=config.dataset.revision, corrupt="data/train-00001-of-00002.parquet")
    with pytest.raises(PublishError, match="differs"):
        publish(exported, config, token="secret", api=hub, remote=FakeRemote(hub), log=lambda _m: None, use_datasets=False)
    assert "labels-v1" not in hub.tags


def test_publish_refuses_an_existing_foreign_tag(exported: Path, config: LabelerConfig) -> None:
    hub = FakeHub(base=config.dataset.revision)
    hub.tags["labels-v1"] = "f" * 40
    with pytest.raises(PublishError, match="already exists"):
        publish(exported, config, token="secret", api=hub, remote=FakeRemote(hub), log=lambda _m: None, use_datasets=False)


def test_publish_refuses_a_stale_export(exported: Path, config: LabelerConfig) -> None:
    other = config.model_copy(update={"primary": config.primary.model_copy(update={"model": "fake/other"})})
    with pytest.raises(PublishError, match="different models"):
        publish(exported, other, token="secret", api=FakeHub(base=config.dataset.revision), log=lambda _m: None, use_datasets=False)


def test_read_token_prefers_environment_then_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("TEST_HF_TOKEN=from-file\nHF_HOME=/nowhere\n", encoding="utf-8")
    monkeypatch.delenv("TEST_HF_TOKEN", raising=False)
    assert read_token("TEST_HF_TOKEN", dotenv_path=dotenv) == "from-file"
    monkeypatch.setenv("TEST_HF_TOKEN", "from-env")
    assert read_token("TEST_HF_TOKEN", dotenv_path=dotenv) == "from-env"
    import os

    assert os.environ.get("HF_HOME") != "/nowhere"
