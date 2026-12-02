"""Corpus2Instruct 0.4.0 identity: one package, one command, unchanged run identities."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

import corpus2instruct
from corpus2instruct import config as config_module
from corpus2instruct.cli import app
from corpus2instruct.config import (
    AssignedProjectConfig,
    CorpusSelection,
    GenerationConfig,
    MatrixProjectConfig,
    ProjectConfig,
    RuntimeConfig,
    SourceConfig,
    TargetConfig,
    load_config,
    save_config,
)
from corpus2instruct.planner import load_plan
from corpus2instruct.registry import _ENTRY_POINT_GROUPS


ROOT = Path(__file__).resolve().parents[1]
LEGACY_PACKAGE = "sft_dataset_creator"

# Computed with the 0.3.0 code (package ``sft_dataset_creator``) before the
# migration. Run directories compare these hashes on resume, so they must not move.
GOLDEN_CONFIG_HASHES = {
    "configs/cutia-sft-v1.local.example.json": "712beb68925a73d4fdb3b71f0f55b396fd896edd58260a43a23a4f289e46c0b3",
    "smoke/cutia-assigned-v1.example.json": "315f078f3abda00cf75cb844ba9b7b3841ab400a531f8f4ce95602923bb3f071",
    "smoke/gemma4-wikipedia-brasil-matrix.json": "f105d4d5b6eb3667b568271007138e8cb4d47bbcc68e6800aed5206a0f4e0ec1",
    "smoke/openai-pilot-gpt-5.4-mini-brasil.json": "4ab107fd0f2a2dc93a86e3eb0013520b18493af00cae171c206ddeadbd0d539c",
}
GOLDEN_DEFAULT_HASHES = {
    "matrix": "10794b7999649116edaa8a35160a6c90e27059939a17941f979f06b1f1742838",
    "assigned": "3f0a6f4934477d81f020ef9d6c43029e65f2a6b9919b2e5ec98f594471c7f083",
    "legacy": "a3f825c60ed99bce5fe535a65cee762958e72242e0fd72788f0adf85f48b6d0c",
}


def test_single_package_version_and_command():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["name"] == "corpus2instruct"
    assert project["version"] == corpus2instruct.__version__ == "0.4.0"
    assert project["scripts"] == {"corpus2instruct": "corpus2instruct.cli:app"}
    assert set(project["entry-points"]) == {"corpus2instruct.sources", "corpus2instruct.evaluators"}
    for group in project["entry-points"].values():
        assert all(target.startswith("corpus2instruct.") for target in group.values())
    packages = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]
    assert packages["packages"]["find"]["include"] == ["corpus2instruct*"]
    assert all(group.startswith("corpus2instruct.") for group in _ENTRY_POINT_GROUPS.values())


def test_legacy_namespace_and_command_are_gone():
    assert not (ROOT / LEGACY_PACKAGE).exists()
    assert importlib.util.find_spec(LEGACY_PACKAGE) is None
    process = subprocess.run(
        [sys.executable, "-c", f"import {LEGACY_PACKAGE}"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert process.returncode != 0 and "ModuleNotFoundError" in process.stderr
    # The migration checker reads checkouts that are still on 0.3.0, so it may
    # fall back to the old package by design; nothing else may import it.
    allowed = {ROOT / "tools" / "migration_checks.py"}
    sources = [
        path
        for folder in ("corpus2instruct", "tests", "tools", "smoke")
        for path in (ROOT / folder).rglob("*.py")
        if path not in allowed
    ]
    offenders = [str(path) for path in sources if f"import {LEGACY_PACKAGE}" in path.read_text(encoding="utf-8")
                 or f"from {LEGACY_PACKAGE}" in path.read_text(encoding="utf-8")]
    assert offenders == []


def test_module_command_lists_builtin_plugins():
    process = subprocess.run(
        [sys.executable, "-m", "corpus2instruct", "plugins"],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert process.returncode == 0, process.stderr
    assert "huggingface" in process.stdout and "vllm_local" in process.stdout


@pytest.mark.parametrize("relative", sorted(GOLDEN_CONFIG_HASHES))
def test_recorded_configuration_hashes_are_unchanged(relative):
    assert load_config(ROOT / relative).config_hash == GOLDEN_CONFIG_HASHES[relative]


def test_default_values_keep_configuration_hashes():
    # The historical cache name is part of every resolved configuration.
    assert RuntimeConfig().cache_dir == Path(".cache/sft-dataset-creator")
    source = SourceConfig(plugin="local", params={"path": "data/docs.jsonl"})
    generation = GenerationConfig(plugin="fake", model="fake-model")
    hashes = {
        "matrix": MatrixProjectConfig(
            name="golden", source=source, selection=CorpusSelection(count=3), generation=generation,
        ).config_hash,
        "assigned": AssignedProjectConfig(name="golden", source=source, generation=generation).config_hash,
        "legacy": ProjectConfig(
            name="golden", source=source, selection=CorpusSelection(count=3),
            target=TargetConfig(examples=5), generation=generation,
        ).config_hash,
    }
    assert hashes == GOLDEN_DEFAULT_HASHES


def test_cli_validates_and_plans_with_the_same_identity(project_config, tmp_path):
    config_path = save_config(project_config, tmp_path / "config.json")
    assert config_module.load_config(config_path).config_hash == project_config.config_hash
    result = CliRunner().invoke(app, ["validate", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    run_dir = tmp_path / "run"
    plan = corpus2instruct.build_plan(project_config, run_dir=run_dir)
    restored = load_plan(run_dir / "plan.json")
    resolved = load_config(run_dir / "config.resolved.json")
    assert restored.config_hash == plan.config_hash == resolved.config_hash == project_config.config_hash
