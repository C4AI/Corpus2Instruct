from __future__ import annotations

from pathlib import Path

import pytest
import typer

from dataset_task_labeler.cli import _config
from dataset_task_labeler.config import load_config, save_config
from dataset_task_labeler.profiles import resolve_profile


def test_pool_profile_labels_the_published_train_and_preserves_reserve() -> None:
    config = resolve_profile("cutia-sft-base-pool-v1")
    assert config.dataset.repo_id == "br-llm-data/cutia-sft-base-pool-v1"
    assert config.dataset.revision == "c493037939378c2f232b344e1c6b510f44b84aa1"
    assert config.dataset.local_path is None
    assert config.dataset.splits == ("train", "reserve")
    assert config.dataset.label_splits == ("train",)
    assert config.dataset.expected_rows == {"train": 300_000, "reserve": 300_000}
    assert config.primary.name == "muse-glimmer-30b/named"
    assert config.primary.model == "meta-models/Muse-Glimmer-30B"
    assert config.primary.revision == "1297fd7dfeac4598948a5d15886968435c81c2b7"
    assert config.candidate_models[config.primary.name] == config.primary
    assert config.primary.replicas == ((0, 1, 2, 3),)
    assert config.review.name == "gemma4-31b-qat/tp2x2"
    assert config.review.replicas == ((0, 1), (2, 3))
    assert config.publish.tag == "task-labels-v2"
    assert config.publish.staging_branch == "task-labels-v2-staging"
    assert config.publish.token_env == "HF_ORG_TOKEN"
    assert all(name in config.candidate_models for name in config.pilot.candidates)


def test_new_pool_workdir_persists_a_resumable_configuration(tmp_path: Path) -> None:
    work_dir = tmp_path / "pool-labels"
    config = _config(work_dir, "cutia-sft-base-pool-v1")
    assert load_config(work_dir) == config
    assert _config(work_dir, None) == config
    assert _config(work_dir, "cutia-sft-base-pool-v1") == config


@pytest.mark.parametrize(
    ("stored_profile", "requested_profile"),
    [
        ("carolina-wikipedia26tf-high", "cutia-sft-base-pool-v1"),
        ("cutia-sft-base-pool-v1", "carolina-wikipedia26tf-high"),
    ],
)
def test_profiles_cannot_reuse_each_others_workdir(
    tmp_path: Path, stored_profile: str, requested_profile: str
) -> None:
    original = resolve_profile(stored_profile)
    save_config(original, tmp_path)
    with pytest.raises(typer.BadParameter, match="Use outro --work-dir"):
        _config(tmp_path, requested_profile)
    assert load_config(tmp_path) == original
