from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import corpus2instruct
import sft_dataset_creator
from typer.testing import CliRunner

from corpus2instruct.cli import app
from sft_dataset_creator.cli import app as legacy_app
from sft_dataset_creator.config import save_config
from sft_dataset_creator.planner import load_plan


ROOT = Path(__file__).resolve().parents[1]


def test_public_api_and_cli_preserve_existing_object_identities():
    assert app is legacy_app
    assert corpus2instruct.__version__ == sft_dataset_creator.__version__
    for name in corpus2instruct.__all__:
        assert getattr(corpus2instruct, name) is getattr(sft_dataset_creator, name)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert project["project"]["name"] == "corpus2instruct"
    assert project["project"]["scripts"]["sft-dataset"] == "sft_dataset_creator.cli:app"
    for group in ("sft_dataset_creator.sources", "sft_dataset_creator.evaluators"):
        assert group in project["project"]["entry-points"]


def test_new_module_command_can_read_the_same_configuration_as_legacy(
    project_config, tmp_path,
):
    config_path = save_config(project_config, tmp_path / "config.json")
    loaded = corpus2instruct.load_config(config_path)
    assert loaded.config_hash == project_config.config_hash
    result = CliRunner().invoke(app, ["validate", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    process = subprocess.run(
        [sys.executable, "-m", "corpus2instruct", "plugins"],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert process.returncode == 0, process.stderr
    assert "huggingface" in process.stdout and "vllm_local" in process.stdout


def test_branding_preserves_resolved_config_and_plan_identity(project_config, tmp_path):
    run_dir = tmp_path / "run"
    plan = corpus2instruct.build_plan(project_config, run_dir=run_dir)
    restored = load_plan(run_dir / "plan.json")
    config = sft_dataset_creator.load_config(run_dir / "config.resolved.json")
    assert restored.config_hash == plan.config_hash == config.config_hash == project_config.config_hash
