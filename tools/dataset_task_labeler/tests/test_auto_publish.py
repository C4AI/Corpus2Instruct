from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataset_task_labeler import auto_publish
from dataset_task_labeler.config import LabelerConfig, save_config
from dataset_task_labeler.engine import run_labeling
from dataset_task_labeler.state import RunLock, RunState


@pytest.fixture
def completed(tmp_path: Path, config: LabelerConfig, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, LabelerConfig]:
    work = tmp_path / "work"
    save_config(config, work)
    run_labeling(work, config)
    monkeypatch.setenv(config.publish.token_env, "test-token-not-for-logs")
    return work, config


def _mock_publication(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def export(work_dir: Path, config: LabelerConfig, **kwargs: object) -> dict:
        # The coordinator cannot restart during export/publication.
        with pytest.raises(RuntimeError, match="already locked"):
            with RunLock(work_dir):
                pass
        calls.append("export")
        return {}

    def publish(work_dir: Path, config: LabelerConfig, **kwargs: object) -> dict:
        calls.append("publish")
        assert kwargs["split"] == "train"
        assert kwargs["branch"] == "main"
        return {"sha": "f" * 40, "split": "train", "branch": "main"}

    monkeypatch.setattr(auto_publish, "export_dataset", export)
    monkeypatch.setattr(auto_publish, "publish_split", publish)
    return calls


def test_full_run_is_rechecked_under_lock_then_exported_and_published(completed, monkeypatch):
    work, _config = completed
    calls = _mock_publication(monkeypatch)
    report = auto_publish.watch_and_publish(work, split="train", branch="main", once=True, log=lambda _m: None)
    assert calls == ["export", "publish"]
    assert report["sha"] == "f" * 40
    status = json.loads((work / auto_publish.STATUS_FILE).read_text())
    assert status["status"] == "published"
    assert "test-token-not-for-logs" not in json.dumps(status)


def test_completed_smoke_never_triggers_publication(tmp_path, config, monkeypatch):
    work = tmp_path / "work"
    save_config(config, work)
    run_labeling(work, config, max_rows=20)
    monkeypatch.setenv(config.publish.token_env, "token")
    calls = _mock_publication(monkeypatch)
    assert auto_publish.watch_and_publish(work, split="train", branch="main", once=True, log=lambda _m: None) is None
    assert calls == []
    status = json.loads((work / auto_publish.STATUS_FILE).read_text())
    assert status["status"] == "waiting"
    assert "only part" in status["reason"]
    # Waiting watchers never hold the coordinator lock.
    with RunLock(work):
        pass


def test_database_counts_override_incorrect_completed_progress(completed, monkeypatch):
    work, config = completed
    with RunState.open(work) as state:
        primary = state.find_fingerprint(config.fingerprints()["primary"])
        with state.connection:
            state.connection.execute("DELETE FROM results WHERE fp_id = ? AND input_id = (SELECT MIN(input_id) FROM inputs)", (primary,))
    calls = _mock_publication(monkeypatch)
    assert auto_publish.watch_and_publish(work, split="train", branch="main", once=True, log=lambda _m: None) is None
    assert calls == []
    assert "database results" in json.loads((work / auto_publish.STATUS_FILE).read_text())["reason"]


@pytest.mark.parametrize("status", ["running", "interrupted", "completed_with_errors", "partial"])
def test_unfinished_run_never_publishes(completed, monkeypatch, status):
    work, _config = completed
    with RunState.open(work) as state:
        progress = state.read_progress()
        progress["status"] = status
        state.write_progress(progress)
    calls = _mock_publication(monkeypatch)
    assert auto_publish.watch_and_publish(work, split="train", branch="main", once=True, log=lambda _m: None) is None
    assert calls == []


def test_live_coordinator_prevents_export_even_if_progress_is_completed(completed, monkeypatch):
    work, _config = completed
    calls = _mock_publication(monkeypatch)
    with RunLock(work):
        assert auto_publish.watch_and_publish(work, split="train", branch="main", once=True, log=lambda _m: None) is None
    assert calls == []
    assert "coordinator" in json.loads((work / auto_publish.STATUS_FILE).read_text())["reason"]


def test_duplicate_watcher_is_rejected_without_overwriting_status(completed):
    work, _config = completed
    with auto_publish.watcher_lock(work):
        with pytest.raises(auto_publish.AutoPublishError, match="another publication watcher"):
            auto_publish.watch_and_publish(work, split="train", once=True)
    assert not (work / auto_publish.STATUS_FILE).exists()


def test_missing_token_fails_without_export_or_secret_output(completed, monkeypatch):
    work, _config = completed
    monkeypatch.setattr(auto_publish, "read_token", lambda _name: None)
    calls = _mock_publication(monkeypatch)
    with pytest.raises(auto_publish.AutoPublishError, match="token is absent"):
        auto_publish.watch_and_publish(work, split="train", once=True)
    assert calls == []
    assert json.loads((work / auto_publish.STATUS_FILE).read_text())["status"] == "error"


def test_database_fingerprint_mismatch_fails_closed(completed, monkeypatch):
    work, _config = completed
    with RunState.open(work) as state:
        state.set_meta("fingerprints", {"primary": "wrong", "review": "wrong"})
    calls = _mock_publication(monkeypatch)
    with pytest.raises(auto_publish.AutoPublishError, match="fingerprints do not match"):
        auto_publish.watch_and_publish(work, split="train", once=True)
    assert calls == []


def test_expected_rows_are_required(completed, monkeypatch):
    work, config = completed
    config.dataset.expected_rows = {}
    save_config(config, work)
    calls = _mock_publication(monkeypatch)
    with pytest.raises(auto_publish.AutoPublishError, match="expected_rows"):
        auto_publish.watch_and_publish(work, split="train", once=True)
    assert calls == []


def test_source_identity_change_is_detected_but_throughput_change_is_allowed(completed):
    work, config = completed
    identity = auto_publish._identity(config)
    config.primary.max_num_seqs += 1
    save_config(config, work)
    assert auto_publish._current_config(work, identity).primary.max_num_seqs == config.primary.max_num_seqs
    config.primary.model = "another/model"
    save_config(config, work)
    with pytest.raises(auto_publish.AutoPublishError, match="changed after"):
        auto_publish._current_config(work, identity)


def test_publication_failure_is_recorded_without_exception_secrets(completed, monkeypatch):
    work, _config = completed
    calls = _mock_publication(monkeypatch)

    def fail(*_args, **_kwargs):
        raise RuntimeError("sensitive-data-in-an-external-error")

    monkeypatch.setattr(auto_publish, "publish_split", fail)
    with pytest.raises(RuntimeError):
        auto_publish.watch_and_publish(work, split="train", branch="main", once=True, log=lambda _m: None)
    assert calls == ["export"]
    raw = (work / auto_publish.STATUS_FILE).read_text()
    assert "sensitive-data" not in raw
    assert json.loads(raw)["error_type"] == "RuntimeError"


def test_every_destination_must_be_validated_before_success(completed, monkeypatch):
    work, config = completed
    calls = _mock_publication(monkeypatch)
    destinations = (config.dataset.repo_id, "personal/mirror")
    observed = []

    def publish(_work, _config, **kwargs):
        observed.append(kwargs["repo_id"])
        status = json.loads((work / auto_publish.STATUS_FILE).read_text())
        assert status["status"] == "publishing"
        assert len(status["publications"]) == len(observed) - 1
        return {"repo_id": kwargs["repo_id"], "sha": str(len(observed)) * 40, "url": "https://example.com/commit"}

    monkeypatch.setattr(auto_publish, "publish_split", publish)
    result = auto_publish.watch_and_publish(
        work, split="train", branch="main", repo_ids=destinations, once=True, log=lambda _m: None,
    )
    assert calls == ["export"]
    assert observed == list(destinations)
    assert [report["repo_id"] for report in result["publications"]] == list(destinations)
    status = json.loads((work / auto_publish.STATUS_FILE).read_text())
    assert status["status"] == "published"
    assert len(status["publications"]) == 2


def test_second_destination_failure_preserves_first_success(completed, monkeypatch):
    work, config = completed
    _mock_publication(monkeypatch)
    destinations = (config.dataset.repo_id, "personal/mirror")

    def publish(_work, _config, **kwargs):
        if kwargs["repo_id"] == destinations[1]:
            raise RuntimeError("second repository unavailable")
        return {"repo_id": kwargs["repo_id"], "sha": "f" * 40}

    monkeypatch.setattr(auto_publish, "publish_split", publish)
    with pytest.raises(RuntimeError, match="second repository"):
        auto_publish.watch_and_publish(
            work, split="train", branch="main", repo_ids=destinations, once=True, log=lambda _m: None,
        )
    status = json.loads((work / auto_publish.STATUS_FILE).read_text())
    assert status["status"] == "error"
    assert status["current_target"] == destinations[1]
    assert [report["repo_id"] for report in status["publications"]] == [destinations[0]]


def test_repeated_destination_is_published_once(completed, monkeypatch):
    work, config = completed
    _mock_publication(monkeypatch)
    observed = []

    def publish(_work, _config, **kwargs):
        observed.append(kwargs["repo_id"])
        return {"repo_id": kwargs["repo_id"], "sha": "f" * 40}

    monkeypatch.setattr(auto_publish, "publish_split", publish)
    auto_publish.watch_and_publish(
        work, split="train", branch="main", repo_ids=(config.dataset.repo_id, config.dataset.repo_id),
        once=True, log=lambda _m: None,
    )
    assert observed == [config.dataset.repo_id]


def test_cli_forwards_both_destinations_and_reports_both_commits(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from dataset_task_labeler.cli import app

    calls = []

    def watch(work, **kwargs):
        calls.append((work, kwargs))
        return {"publications": [
            {"sha": "a" * 40, "url": "https://huggingface.co/datasets/lab/pool/commit/a"},
            {"sha": "b" * 40, "url": "https://huggingface.co/datasets/personal/pool/commit/b"},
        ]}

    monkeypatch.setattr(auto_publish, "watch_and_publish", watch)
    result = CliRunner().invoke(app, [
        "watch-publish", "--work-dir", str(tmp_path), "--split", "train", "--branch", "main",
        "--repo-id", "lab/pool", "--repo-id", "personal/pool", "--once",
    ])
    assert result.exit_code == 0, result.output
    assert calls[0][0] == tmp_path
    assert calls[0][1]["repo_ids"] == ("lab/pool", "personal/pool")
    assert calls[0][1]["branch"] == "main"
    assert calls[0][1]["once"] is True
    assert "lab/pool/commit/a" in result.output
    assert "personal/pool/commit/b" in result.output


def test_transient_mirror_failure_retries_without_republishing_origin(completed, monkeypatch):
    work, config = completed
    _mock_publication(monkeypatch)
    monkeypatch.setattr(auto_publish, "PUBLICATION_RETRY_SECONDS", 0.001)
    calls = []

    def publish(_work, _config, **kwargs):
        repo = kwargs["repo_id"]
        calls.append(repo)
        if repo == "personal/mirror" and calls.count(repo) == 1:
            raise TimeoutError("temporary outage")
        if repo == "personal/mirror":
            status = json.loads((work / auto_publish.STATUS_FILE).read_text())
            assert status["status"] == "retrying"
            assert len(status["publications"]) == 1
        return {"repo_id": repo, "sha": "f" * 40}

    monkeypatch.setattr(auto_publish, "publish_split", publish)
    result = auto_publish.watch_and_publish(
        work, split="train", branch="main", repo_ids=(config.dataset.repo_id, "personal/mirror"),
        once=True, log=lambda _m: None,
    )
    assert calls == [config.dataset.repo_id, "personal/mirror", "personal/mirror"]
    assert len(result["publications"]) == 2
    assert json.loads((work / auto_publish.STATUS_FILE).read_text())["status"] == "published"


@pytest.mark.parametrize("code, retryable", [(401, False), (403, False), (429, True), (503, True)])
def test_only_transient_http_errors_are_retried(code, retryable):
    from types import SimpleNamespace

    exc = RuntimeError("HTTP error")
    exc.response = SimpleNamespace(status_code=code)
    assert auto_publish._retryable_publication_error(exc) is retryable
