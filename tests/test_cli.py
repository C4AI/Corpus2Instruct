from __future__ import annotations

import json
import os

from click import unstyle
from typer.testing import CliRunner

from corpus2instruct.cli import (
    DEFAULT_TASKS,
    DEFAULT_MODEL,
    GEMMA_4_CONTEXT_WINDOW,
    GEMMA_4_MAX_INPUT_TOKENS,
    GEMMA_4_MAX_OUTPUT_TOKENS,
    _configure_cache_environment,
    _model_params,
    _model_token_limits,
    _task_filter,
    app,
)
from corpus2instruct.config import CANONICAL_TASKS, save_config


runner = CliRunner()


def test_default_task_filter_contains_exactly_the_canonical_25_tasks() -> None:
    assert DEFAULT_TASKS == CANONICAL_TASKS
    assert len(DEFAULT_TASKS) == 25


def test_task_filter_normalizes_to_canonical_order() -> None:
    assert _task_filter(["reasoning", "definition", "closed_qa"]) == [
        "definition",
        "closed_qa",
        "reasoning",
    ]


def test_cli_validate_and_schema(project_config, tmp_path) -> None:
    config_path = save_config(project_config, tmp_path / "project.json")
    result = runner.invoke(app, ["validate", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    schema_path = tmp_path / "schema.json"
    result = runner.invoke(app, ["schema", "--output", str(schema_path)])
    assert result.exit_code == 0, result.output
    assert schema_path.exists()


def test_cli_plugins() -> None:
    result = runner.invoke(app, ["plugins"])
    assert result.exit_code == 0, result.output
    assert "vllm_local" in result.output


def test_cli_run_help_has_no_judge_options() -> None:
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0, result.output
    for option in (
        "judge-model",
        "judge-plugin",
        "judge-param",
        "audit-fraction",
        "--examples",
        "--per-document-min",
        "--per-document-max",
        "--reserve-fraction",
        "--same-document-attempts",
        "--attempt-multiplier",
        "--difficulty",
    ):
        assert option not in result.output


def test_vllm_params_no_longer_pin_a_host_shaped_preset(tmp_path) -> None:
    """Engine sizing and host paths are resolved at run time, not written into the plan."""
    params = _model_params(
        [],
        "--generator-param",
        plugin="vllm_local",
        model=DEFAULT_MODEL,
        cache_dir=tmp_path,
    )
    assert DEFAULT_MODEL == "google/gemma-4-31B-it-qat-w4a16-ct"
    # Neither engine sizing nor this host's absolute model path belongs in a
    # plan: both are resolved on the host that runs it.
    assert "download_dir" not in params
    for derived in ("tensor_parallel_size", "max_num_seqs", "max_model_len", "kv_cache_dtype"):
        assert derived not in params
    explicit = _model_params(
        ["download_dir=/data/models"], "--generator-param",
        plugin="vllm_local", model=DEFAULT_MODEL, cache_dir=tmp_path,
    )
    assert explicit["download_dir"] == "/data/models"
    assert _model_token_limits(DEFAULT_MODEL) == (
        GEMMA_4_CONTEXT_WINDOW,
        GEMMA_4_MAX_INPUT_TOKENS,
        GEMMA_4_MAX_OUTPUT_TOKENS,
    )


def test_non_gemma_models_keep_generic_token_limits() -> None:
    assert _model_token_limits("example/model") == (65_536, 53_248, 4_096)
    assert _model_token_limits("google/gemma-4-e4b-it") == (65_536, 53_248, 4_096)


def test_explicit_gemma_vllm_batch_size_wins(tmp_path) -> None:
    params = _model_params(
        ["max_num_batched_tokens=8192"],
        "--generator-param",
        plugin="vllm_local",
        model=DEFAULT_MODEL,
        cache_dir=tmp_path,
    )
    assert params["max_num_batched_tokens"] == 8_192


def test_cli_cache_overrides_stale_huggingface_environment(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HF_HOME", "/stale/unwritable/cache")
    monkeypatch.setenv("HF_DATASETS_CACHE", "/stale/unwritable/datasets")
    _configure_cache_environment(tmp_path)
    assert os.environ["HF_HOME"] == str((tmp_path / "huggingface").resolve())
    assert os.environ["HF_HUB_CACHE"] == str((tmp_path / "huggingface" / "hub").resolve())
    assert os.environ["HF_DATASETS_CACHE"] == str((tmp_path / "huggingface" / "datasets").resolve())
    assert os.environ["HF_XET_CACHE"] == str((tmp_path / "huggingface" / "xet").resolve())
    assert os.environ["TRANSFORMERS_CACHE"] == str(
        (tmp_path / "huggingface" / "transformers").resolve()
    )


def test_cli_run_with_fake_backend_without_input_config(corpus_path, tmp_path) -> None:
    run_dir = tmp_path / "cli-run"
    result = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(corpus_path),
            "--source",
            "local",
            "--documents",
            "1",
            "--generator-plugin",
            "fake",
            "--model",
            "fake-generator",
            "--task",
            "reasoning",
            "--generator-param",
            "custom=true",
            "--context-window",
            "8192",
            "--max-input-tokens",
            "6144",
            "--max-output-tokens",
            "2048",
            "--smoke-models",
            "--run-dir",
            str(run_dir),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (run_dir / "report.json").exists()
    assert (run_dir / "exports" / "alpaca" / "train.jsonl").exists()
    resolved = json.loads((run_dir / "config.resolved.json").read_text(encoding="utf-8"))
    assert resolved["source"]["params"]["path"] == str(corpus_path)
    assert resolved["planning_mode"] == "document_task_matrix"
    assert resolved["task_names"] == ["reasoning"]
    assert resolved["target"] == {"max_attempts_per_slot": 3}
    assert resolved["generation"]["context_window"] == 8_192
    assert resolved["generation"]["max_input_tokens"] == 6_144
    assert resolved["generation"]["max_output_tokens"] == 2_048
    assert resolved["generation"]["params"]["custom"] is True
    assert resolved["evaluation"]["llm"] is None
    plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan["version"] == "3"
    assert plan["require_evidence"] is False
    assert plan["planned_pairs"] == 1
    alpaca_row = json.loads(
        (run_dir / "exports" / "alpaca" / "train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert alpaca_row["output"].startswith("<think>")
    assert "</think>\n\n" in alpaca_row["output"]
    assert alpaca_row["evidence"] == []
    resumed = runner.invoke(app, ["run", "--resume", str(run_dir)])
    assert resumed.exit_code == 0, resumed.output
    status = runner.invoke(app, ["status", str(run_dir)])
    assert status.exit_code == 0, status.output
    assert "Finalized" in status.output
    assert "Skipped" in status.output


def test_cli_run_requires_exactly_one_selection_volume(corpus_path) -> None:
    result = runner.invoke(app, ["run", "--dataset", str(corpus_path), "--source", "local"])
    assert result.exit_code != 0
    assert "provide exactly one of --documents or --selection-fraction" in unstyle(result.output)


def test_cli_run_rejects_discontinued_legacy_planning_flags(corpus_path) -> None:
    for option, value in (
        ("--examples", "1"),
        ("--per-document-min", "1"),
        ("--per-document-max", "1"),
        ("--reserve-fraction", "0.1"),
        ("--same-document-attempts", "1"),
        ("--attempt-multiplier", "1"),
    ):
        result = runner.invoke(
            app,
            [
                "run",
                "--dataset",
                str(corpus_path),
                "--source",
                "local",
                "--documents",
                "1",
                option,
                value,
            ],
        )
        assert result.exit_code == 2
        assert "No such option" in result.output


def test_cli_run_rejects_dataset_revision_placeholder(corpus_path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(corpus_path),
            "--source",
            "local",
            "--dataset-revision",
            "DATASET_COMMIT_SHA",
            "--documents",
            "1",
        ],
    )
    assert result.exit_code != 0
    assert "replace DATASET_COMMIT_SHA" in result.output


def test_cli_run_rejects_multiple_selection_sizes(corpus_path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(corpus_path),
            "--source",
            "local",
            "--documents",
            "2",
            "--selection-fraction",
            "0.5",
        ],
    )
    assert result.exit_code != 0
    assert "provide exactly one of --documents or --selection-fraction" in unstyle(result.output)


def test_cli_run_rejects_unknown_task(corpus_path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(corpus_path),
            "--source",
            "local",
            "--documents",
            "1",
            "--task",
            "not-a-task",
        ],
    )
    assert result.exit_code != 0
    assert "unknown --task value: not-a-task" in unstyle(result.output)


def test_cli_run_rejects_weighted_task_filter(corpus_path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(corpus_path),
            "--source",
            "local",
            "--documents",
            "1",
            "--task",
            "closed_qa=1",
        ],
    )
    assert result.exit_code != 0
    assert "--task is a filter and accepts NAME only" in unstyle(result.output)
    assert "NAME=WEIGHT values are not supported" in unstyle(result.output)


def test_cli_run_rejects_duplicate_task_filter(corpus_path) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(corpus_path),
            "--source",
            "local",
            "--documents",
            "1",
            "--task",
            "closed_qa",
            "--task",
            "closed_qa",
        ],
    )
    assert result.exit_code != 0
    assert "duplicate --task value: closed_qa" in unstyle(result.output)


def test_cli_preflight_computes_matrix_from_document_count(corpus_path) -> None:
    result = runner.invoke(
        app,
        [
            "preflight",
            "--dataset",
            str(corpus_path),
            "--source",
            "local",
            "--documents",
            "4",
            "--task",
            "reasoning",
            "--task",
            "definition",
            "--max-attempts",
            "4",
            "--progress-every",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "TOTAL_ROWS=8" in result.output
    assert "ELIGIBLE_DOCS=8" in result.output
    assert "SELECTED_DOCS=4" in result.output
    assert "TASK_COUNT=2" in result.output
    assert "TASKS_PER_DOCUMENT=2" in result.output
    assert "PLANNED_PAIRS=8" in result.output
    assert "INITIAL_REQUESTS=8" in result.output
    assert "MAX_REQUESTS=32" in result.output


def test_cli_preflight_computes_matrix_from_selection_fraction(corpus_path) -> None:
    result = runner.invoke(
        app,
        [
            "preflight",
            "--dataset",
            str(corpus_path),
            "--source",
            "local",
            "--selection-fraction",
            "0.25",
            "--progress-every",
            "0",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "TOTAL_ROWS=8" in result.output
    assert "ELIGIBLE_DOCS=8" in result.output
    assert "SELECTED_DOCS=2" in result.output
    assert "TASK_COUNT=25" in result.output
    assert "PLANNED_PAIRS=50" in result.output
    assert "INITIAL_REQUESTS=50" in result.output
    assert "MAX_REQUESTS=150" in result.output


def test_cli_preflight_shell_output_is_machine_readable(corpus_path) -> None:
    result = runner.invoke(
        app,
        [
            "preflight",
            "--dataset",
            str(corpus_path),
            "--source",
            "local",
            "--selection-fraction",
            "0.25",
            "--shell",
        ],
    )
    assert result.exit_code == 0, result.output
    assert result.output.strip().splitlines() == [
        "TOTAL_ROWS=8",
        "ELIGIBLE_DOCS=8",
        "SELECTED_DOCS=2",
        "TASK_COUNT=25",
        "TASKS_PER_DOCUMENT=25",
        "PLANNED_PAIRS=50",
        "INITIAL_REQUESTS=50",
        "MAX_REQUESTS=150",
    ]


def test_cli_preflight_rejects_multiple_selection_sizes(corpus_path) -> None:
    result = runner.invoke(
        app,
        [
            "preflight",
            "--dataset",
            str(corpus_path),
            "--source",
            "local",
            "--documents",
            "2",
            "--selection-fraction",
            "0.25",
        ],
    )
    assert result.exit_code != 0
    assert "provide exactly one of --documents or --selection-fraction" in unstyle(result.output)


def test_cli_preflight_rejects_zero_selection_fraction(corpus_path) -> None:
    result = runner.invoke(
        app,
        [
            "preflight",
            "--dataset",
            str(corpus_path),
            "--source",
            "local",
            "--selection-fraction",
            "0",
        ],
    )
    assert result.exit_code != 0
    assert "--selection-fraction must be greater than zero" in unstyle(result.output)


def test_cli_tune_writes_profile_artifacts(project_config, tmp_path) -> None:
    config_path = save_config(project_config, tmp_path / "project.json")
    output = tmp_path / "project.tuned.json"
    result = runner.invoke(
        app,
        [
            "tune",
            "--config",
            str(config_path),
            "--output",
            str(output),
            "--stage",
            "generation",
            "--samples",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()
    assert (tmp_path / "project.tuned.tuning-report.json").exists()
