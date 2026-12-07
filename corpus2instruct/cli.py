from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn, TimeRemainingColumn
from rich.table import Table

from corpus2instruct.audit import create_audit_sample, score_audit
from corpus2instruct.config import (
    BatchingConfig,
    CANONICAL_TASKS,
    CorpusSelection,
    DOCUMENT_TASK_MATRIX,
    EvaluationConfig,
    GenerationConfig,
    MatrixProjectConfig,
    MatrixTargetConfig,
    OutputConfig,
    RuntimeConfig,
    SourceConfig,
    SplitConfig,
    load_config,
    write_config_schema,
)
from corpus2instruct.doctor import attach_environment, collect_doctor_report
from corpus2instruct.backends import BackendProcess
from corpus2instruct.document_store import SQLiteDocumentStore
from corpus2instruct.engine import Shard, execute_plan
from corpus2instruct.runtime_engine import EngineSizingError
from corpus2instruct import context_profile, hardware
from corpus2instruct.exporters import export_run
from corpus2instruct.checkpoints import CheckpointWriter
from corpus2instruct.paths import resolve_path
from corpus2instruct.planner import build_plan, load_plan
from corpus2instruct.preflight import count_preflight
from corpus2instruct.publisher import publish_run
from corpus2instruct.registry import available_plugins
from corpus2instruct.state import RunState
from corpus2instruct.tuning import tune_project


load_dotenv(Path(".env"))


app = typer.Typer(
    name="corpus2instruct",
    help="Corpus2Instruct: plan, generate, validate, and publish instruction datasets.",
    no_args_is_help=True,
)
console = Console()


DEFAULT_MODEL = "google/gemma-4-31B-it-qat-w4a16-ct"
GEMMA_4_CONTEXT_WINDOW = 262_144
GEMMA_4_MAX_INPUT_TOKENS = 258_048
GEMMA_4_MAX_OUTPUT_TOKENS = 4_096
DEFAULT_TASKS = CANONICAL_TASKS

# Room left for the chat template and role scaffolding on top of the rendered
# document, so a prompt sized to the window does not overflow it.
CONTEXT_SAFETY_MARGIN_TOKENS = 512

OPENAI_ONLINE_CONCURRENCY = 4

# Judging is a short, structured answer over a small payload, so the judge needs
# a fraction of the generator's window.
JUDGE_CONTEXT_WINDOW = 32_768
SCORE_FLUSH_EVERY = 200

# Apache-2.0, trained across 72 languages including Portuguese, rubric-agnostic.
# The "tgt-prompt" variant takes its instructions in the target language, which
# matches our Portuguese rubric; "en-thinking" keeps its reasoning in English,
# the mode its base model reasons best in. There is no bare "mR3-Qwen3-14B" repo.


def _is_full_context_gemma_4(model: str) -> bool:
    model_name = model.casefold()
    return "gemma-4" in model_name and "31b" in model_name


def _key_values(values: list[str], option: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for value in values:
        key, separator, raw = value.partition("=")
        if not separator or not key.strip() or not raw.strip():
            raise typer.BadParameter(f"{option} values must use KEY=VALUE")
        try:
            parsed[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            parsed[key.strip()] = raw
    return parsed


def _task_filter(values: list[str]) -> list[str]:
    if not values:
        return list(CANONICAL_TASKS)
    selected: set[str] = set()
    for raw_value in values:
        value = raw_value.strip()
        if not value:
            raise typer.BadParameter("--task requires a non-empty NAME")
        if "=" in value:
            raise typer.BadParameter(
                "--task is a filter and accepts NAME only; weighted NAME=WEIGHT values are not supported"
            )
        if value in selected:
            raise typer.BadParameter(f"duplicate --task value: {value}")
        if value not in CANONICAL_TASKS:
            raise typer.BadParameter(f"unknown --task value: {value}")
        selected.add(value)
    return [name for name in CANONICAL_TASKS if name in selected]


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    return Path(raw).expanduser() if raw else None


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise typer.BadParameter(f"{name}={raw!r} is not an integer") from exc


def _model_params(
    values: list[str],
    option: str,
    *,
    plugin: str,
    model: str,
    cache_dir: Path,
) -> dict[str, Any]:
    # No download_dir is written here: an absolute path from the planning host
    # does not exist on the host that runs the plan. Weights go to HF_HOME,
    # which each run points at its own cache. An explicit value is kept.
    return _key_values(values, option)


def _model_token_limits(model: str) -> tuple[int, int, int]:
    if model in {
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
    }:
        from corpus2instruct.openai_api import MODEL_PRICES

        price = MODEL_PRICES[model]
        return (
            price.context_window,
            price.context_window - 4_096,
            4_096,
        )
    if _is_full_context_gemma_4(model):
        return (
            GEMMA_4_CONTEXT_WINDOW,
            GEMMA_4_MAX_INPUT_TOKENS,
            GEMMA_4_MAX_OUTPUT_TOKENS,
        )
    defaults = GenerationConfig.model_fields
    return (
        int(defaults["context_window"].default),
        int(defaults["max_input_tokens"].default),
        int(defaults["max_output_tokens"].default),
    )


def _configure_cache_environment(cache_dir: Path) -> None:
    root = resolve_path(cache_dir.expanduser()).resolve()
    huggingface = root / "huggingface"
    values = {
        "HF_HOME": huggingface,
        "HF_HUB_CACHE": huggingface / "hub",
        "HF_DATASETS_CACHE": huggingface / "datasets",
        "HF_XET_CACHE": huggingface / "xet",
        "TRANSFORMERS_CACHE": huggingface / "transformers",
    }
    for key, path in values.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _project_name(dataset: str) -> str:
    value = Path(dataset).stem if Path(dataset).suffix else dataset.rstrip("/").rsplit("/", 1)[-1]
    normalized = "".join(character.lower() if character.isalnum() else "-" for character in value)
    return normalized.strip("-") or "synthetic-sft"


def _source_config_from_options(
    *,
    dataset: str,
    dataset_revision: str | None,
    source_plugin: str,
    subset: str | None,
    split: str,
    streaming: bool,
    source_format: str | None,
    cache_dir: Path,
    id_field: str,
    text_field: str,
    title_field: str,
    sections_field: str,
    license_field: str,
) -> SourceConfig:
    if dataset_revision and dataset_revision.strip().upper() == "DATASET_COMMIT_SHA":
        raise typer.BadParameter(
            "replace DATASET_COMMIT_SHA with a real Hugging Face revision or omit --dataset-revision"
        )
    if source_plugin == "huggingface":
        source_params: dict[str, Any] = {
            "dataset": dataset,
            "split": split,
            "streaming": streaming,
            "cache_dir": str(cache_dir),
        }
        if subset is not None:
            source_params["subset"] = subset
        if dataset_revision is not None:
            source_params["revision"] = dataset_revision
    elif source_plugin == "local":
        source_params = {"path": dataset}
        if source_format is not None:
            source_params["format"] = source_format
    else:
        raise typer.BadParameter("--source must be 'huggingface' or 'local'")
    return SourceConfig(
        plugin=source_plugin,
        params=source_params,
        field_map={
            "id": id_field,
            "text": text_field,
            "title": title_field,
            "sections": sections_field,
            "license": license_field,
        },
    )


def _matrix_direct_config(
    *,
    dataset: str,
    dataset_revision: str | None,
    name: str | None,
    language: str,
    source_plugin: str,
    subset: str | None,
    split: str,
    streaming: bool,
    source_format: str | None,
    cache_dir: Path,
    id_field: str,
    text_field: str,
    title_field: str,
    sections_field: str,
    license_field: str,
    document_count: int | None,
    selection_fraction: float | None,
    seed: int,
    profile: str | None,
    max_attempts_per_slot: int,
    task_values: list[str],
    generator_plugin: str,
    model: str,
    generator_params: list[str],
    api_mode: str,
    budget_usd: float,
    budget_stop_usd: float,
    reasoning_effort: str,
    api_poll_interval: float,
    context_window: int | None,
    max_input_tokens: int | None,
    max_output_tokens: int | None,
    formats: str,
    containers: str,
    train_split: float,
    validation_split: float,
    test_split: float,
    store_model_io: bool,
    fail_on_partial: bool,
) -> MatrixProjectConfig:
    if (document_count is None) == (selection_fraction is None):
        raise typer.BadParameter(
            "provide exactly one of --documents or --selection-fraction"
        )
    selection = (
        CorpusSelection(count=document_count, seed=seed)
        if document_count is not None
        else CorpusSelection(fraction=selection_fraction, seed=seed)
    )
    source_config = _source_config_from_options(
        dataset=dataset,
        dataset_revision=dataset_revision,
        source_plugin=source_plugin,
        subset=subset,
        split=split,
        streaming=streaming,
        source_format=source_format,
        cache_dir=cache_dir,
        id_field=id_field,
        text_field=text_field,
        title_field=title_field,
        sections_field=sections_field,
        license_field=license_field,
    )
    if generator_plugin == "openai_api" and model == DEFAULT_MODEL:
        model = "gpt-5.6-luna"

    generation_params = _model_params(
        generator_params,
        "--generator-param",
        plugin=generator_plugin,
        model=model,
        cache_dir=cache_dir,
    )
    if generator_plugin == "openai_api":
        from corpus2instruct.openai_api import with_openai_defaults

        generation_params = with_openai_defaults(
            generation_params,
            model=model,
            api_mode=api_mode,
            budget_usd=budget_usd,
            budget_stop_usd=budget_stop_usd,
            reasoning_effort=reasoning_effort,
            poll_interval_seconds=api_poll_interval,
        )
    default_context_window, default_max_input_tokens, default_max_output_tokens = (
        _model_token_limits(model)
    )
    resolved_output_tokens = max_output_tokens or default_max_output_tokens
    task_names = _task_filter(task_values)

    # The window is part of the plan: it decides how much of each document the
    # prompt carries. It comes from the command line or SFT_CONTEXT_TOKENS (the
    # corpus p99 from `context-profile`), never from whichever host happens to
    # write the plan. Engine sizing is derived later, on the host that runs it.
    env_window = _env_int("SFT_CONTEXT_TOKENS")
    resolved_window = context_window or env_window or default_context_window
    if max_input_tokens:
        resolved_input_tokens = max_input_tokens
    elif context_window or env_window:
        resolved_input_tokens = resolved_window - resolved_output_tokens - CONTEXT_SAFETY_MARGIN_TOKENS
    else:
        resolved_input_tokens = default_max_input_tokens
    local_batching = BatchingConfig()

    openai_batching = generator_plugin == "openai_api"
    generation = GenerationConfig(
        plugin=generator_plugin,
        model=model,
        params=generation_params,
        context_window=resolved_window,
        max_input_tokens=resolved_input_tokens,
        max_output_tokens=resolved_output_tokens,
        batching=(
            BatchingConfig(
                mode="async",
                max_inflight_requests=OPENAI_ONLINE_CONCURRENCY,
                queue_capacity=2 * OPENAI_ONLINE_CONCURRENCY,
                request_timeout_seconds=900,
            )
            if openai_batching
            else local_batching
        ),
    )
    return MatrixProjectConfig(
        planning_mode=DOCUMENT_TASK_MATRIX,
        name=name or _project_name(dataset),
        language=language,
        profile=profile,
        source=source_config,
        selection=selection,
        target=MatrixTargetConfig(
            max_attempts_per_slot=max_attempts_per_slot,
        ),
        task_names=task_names,
        generation=generation,
        evaluation=EvaluationConfig(),
        output=OutputConfig(
            formats=_csv(formats),
            containers=_csv(containers),
            splits=SplitConfig(train=train_split, validation=validation_split, test=test_split),
        ),
        runtime=RuntimeConfig(
            run_root=Path("runs"),
            cache_dir=cache_dir,
            store_model_io=store_model_io,
            fail_on_partial=fail_on_partial,
        ),
    )


def _doctor_table(report: dict) -> None:
    gpu_table = Table(title="GPUs")
    for column in ("Index", "Name", "Total MB", "Free MB", "Driver"):
        gpu_table.add_column(column)
    for gpu in report["gpus"]:
        gpu_table.add_row(
            str(gpu["index"]), gpu["name"], str(gpu["memory_total_mb"]), str(gpu["memory_free_mb"]), gpu["driver"]
        )
    console.print(gpu_table)
    package_table = Table(title="Runtime packages")
    package_table.add_column("Package")
    package_table.add_column("Available")
    for name, available in report["packages"].items():
        package_table.add_row(name, "yes" if available else "no")
    console.print(package_table)
    for error in report["errors"]:
        console.print(f"[red]Error:[/red] {error}")
    for warning in report["warnings"]:
        console.print(f"[yellow]Warning:[/yellow] {warning}")
    console.print("[green]Ready[/green]" if report["ready"] else "[red]Not ready[/red]")


@app.command("schema")
def schema_command(
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("sft-project.schema.json"),
) -> None:
    """Write the JSON Schema for project configurations."""
    write_config_schema(output)
    console.print(f"[green]Schema written:[/green] {output}")


@app.command("validate")
def validate_command(config: Annotated[Path, typer.Option("--config", "-c")]) -> None:
    """Validate a project configuration without creating artifacts."""
    value = load_config(config)
    console.print(f"[green]Valid configuration[/green] {value.name} ({value.config_hash})")


@app.command("plugins")
def plugins_command() -> None:
    """List built-in and installed extension plugins."""
    table = Table(title="Plugins")
    table.add_column("Kind")
    table.add_column("Names")
    for kind, names in available_plugins().items():
        table.add_row(kind, ", ".join(names))
    console.print(table)


@app.command()
def doctor(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    smoke_models: Annotated[bool, typer.Option("--smoke-models", help="Load configured models sequentially")] = False,
) -> None:
    """Inspect plugins, storage, GPUs, dependencies, and optionally model loading."""
    value = load_config(config) if config else None
    if value is not None:
        _configure_cache_environment(_env_path("SFT_CACHE_DIR") or value.runtime.cache_dir)
    report = collect_doctor_report(value, smoke_models=smoke_models)
    _doctor_table(report)
    if not report["ready"]:
        raise typer.Exit(3)


def _resolve_shard(shard_index: int | None, shard_count: int | None) -> Shard:
    """Command line wins over the scheduler's environment."""
    if shard_index is None and shard_count is None:
        try:
            return Shard.from_environment()
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    if shard_index is None or shard_count is None:
        raise typer.BadParameter("--shard-index and --shard-count must be given together")
    try:
        return Shard(index=shard_index, count=shard_count)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("context-profile")
def context_profile_command(  # noqa: PLR0913
    dataset: Annotated[str, typer.Option("--dataset", help="Hugging Face dataset id or local corpus path")],
    dataset_revision: Annotated[str | None, typer.Option("--dataset-revision")] = None,
    source_plugin: Annotated[str, typer.Option("--source", help="huggingface or local")] = "huggingface",
    subset: Annotated[str | None, typer.Option("--subset")] = None,
    split: Annotated[str, typer.Option("--split")] = "train",
    streaming: Annotated[bool, typer.Option("--streaming/--no-streaming")] = True,
    source_format: Annotated[str | None, typer.Option("--source-format")] = None,
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path(".cache/sft-dataset-creator"),
    id_field: Annotated[str, typer.Option("--id-field")] = "id",
    text_field: Annotated[str, typer.Option("--text-field")] = "text",
    title_field: Annotated[str, typer.Option("--title-field")] = "title",
    sections_field: Annotated[str, typer.Option("--sections-field")] = "sections",
    license_field: Annotated[str, typer.Option("--license-field")] = "license",
    profile: Annotated[str | None, typer.Option("--profile")] = None,
    model: Annotated[str, typer.Option("--model", help="Tokenizer to measure with")] = DEFAULT_MODEL,
    sample_size: Annotated[int, typer.Option("--sample", min=1, help="Documents to measure")] = 2_000,
    strategy: Annotated[
        str,
        typer.Option("--strategy", help="head: stop once sampled. reservoir: unbiased, one full pass"),
    ] = "head",
    max_output_tokens: Annotated[int, typer.Option("--max-output-tokens", min=1)] = 4_096,
    refresh: Annotated[bool, typer.Option("--refresh", help="Ignore any cached profile")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Measure how long the corpus documents are and recommend a context window.

    Sizing the engine for the model maximum wastes batch width. This reports
    the distribution and the window that covers the p99, which is what
    SFT_CONTEXT_TOKENS should hold.
    """
    source_config = _source_config_from_options(
        dataset=dataset,
        dataset_revision=dataset_revision,
        source_plugin=source_plugin,
        subset=subset,
        split=split,
        streaming=streaming,
        source_format=source_format,
        cache_dir=cache_dir,
        id_field=id_field,
        text_field=text_field,
        title_field=title_field,
        sections_field=sections_field,
        license_field=license_field,
    )
    key = context_profile.cache_key(
        source_config, profile, model, strategy, sample_size, max_output_tokens
    )
    result = None if refresh else context_profile.load_cached(cache_dir, key)
    if result is None:
        _configure_cache_environment(cache_dir)
        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console
        ) as progress_bar:
            task_id = progress_bar.add_task("Sampling corpus...", total=None)

            def report(scanned: int, sampled: int) -> None:
                progress_bar.update(task_id, description=f"Scanned {scanned:,} documents, sampled {sampled:,}")

            try:
                result = context_profile.profile_corpus(
                    source_config,
                    profile=profile,
                    model=model,
                    cache_dir=cache_dir,
                    sample_size=sample_size,
                    strategy=strategy,
                    max_output_tokens=max_output_tokens,
                    progress=report,
                )
            except ValueError as exc:
                raise typer.BadParameter(str(exc)) from exc
        try:
            context_profile.save_cached(cache_dir, key, result)
        except OSError as exc:
            # The measurement is done; losing the cache only costs a rerun.
            console.print(f"[yellow]could not cache the profile ({exc}); it will be recomputed next time[/yellow]")

    if as_json:
        console.print_json(json.dumps(result.as_dict()))
        return

    table = Table(title=f"Document length in tokens ({result.counter})")
    table.add_column("Percentile")
    table.add_column("Tokens", justify="right")
    for name, value in result.percentiles.items():
        table.add_row(name, f"{value:,}")
    console.print(table)
    console.print(
        f"Sampled [bold]{result.sampled:,}[/bold] documents out of {result.scanned:,} scanned "
        f"({result.strategy})"
    )
    console.print(
        f"Recommended: [bold green]SFT_CONTEXT_TOKENS={result.recommended_context_tokens}[/bold green] "
        f"(p99 + prompt overhead + {result.max_output_tokens} output tokens)"
    )
    console.print(
        f"About {result.truncated_above_recommended:.1%} of documents exceed the p99 and would be truncated."
    )
    for warning in result.warnings:
        console.print(f"[yellow]  ! {warning}[/yellow]")


@app.command("hardware")
def hardware_command(  # noqa: PLR0913
    model: Annotated[str, typer.Option("--model", help="Checkpoint to plan for")] = DEFAULT_MODEL,
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path(".cache/sft-dataset-creator"),
    tasks_per_document: Annotated[
        int, typer.Option("--tasks-per-document", min=1, help="Concurrency target; one group shares a prompt")
    ] = len(CANONICAL_TASKS),
    context_tokens: Annotated[
        int | None,
        typer.Option("--context-tokens", min=1024, help="Context to size for; use the corpus p99, not the model maximum"),
    ] = None,
    replicas: Annotated[int | None, typer.Option("--replicas", min=1)] = None,
    tensor_parallel_size: Annotated[int | None, typer.Option("--tensor-parallel-size", min=1)] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit the plan as JSON")] = False,
) -> None:
    """Show the GPUs found here and the engine plan derived for them.

    Reads the checkpoint's config.json but never its weights, so it is safe to
    run on a login node or a workstation before committing to a run.
    """
    topology = hardware.detect_topology()
    shape = None
    deployment = None
    failure: str | None = None
    if topology.gpus:
        try:
            overrides = hardware.env_overrides()
            shape = hardware.load_model_shape(
                model, cache_dir=cache_dir, weight_bytes_override=overrides.pop("weight_bytes", None)
            )
            deployment = hardware.plan_deployment(
                topology,
                shape,
                concurrency_target=tasks_per_document,
                context_tokens=context_tokens or _env_int("SFT_CONTEXT_TOKENS"),
                replicas=replicas,
                tensor_parallel_size=tensor_parallel_size or overrides.get("tensor_parallel_size"),
                max_num_seqs=overrides.get("max_num_seqs"),
                max_model_len=overrides.get("max_model_len"),
                gpu_memory_utilization=overrides.get("gpu_memory_utilization"),
                kv_cache_dtype=overrides.get("kv_cache_dtype"),
            )
        except hardware.HardwareError as exc:
            failure = str(exc)

    report = hardware.describe(topology, shape, deployment=deployment)
    if failure:
        report["error"] = failure
    if as_json:
        console.print_json(json.dumps(report))
        raise typer.Exit(0 if deployment else 1)

    if not topology.gpus:
        console.print("[yellow]No GPU detected here.[/yellow] Plan on the target host, or use a remote backend.")
        raise typer.Exit(1)

    gpu_table = Table(title=f"GPUs ({topology.interconnect} interconnect)")
    for column in ("Index", "Name", "Total GiB", "Free GiB", "Capability", "FP8 KV"):
        gpu_table.add_column(column)
    for gpu in report["gpus"]:
        gpu_table.add_row(
            str(gpu["index"]),
            gpu["name"],
            f"{gpu['memory_total_gib']:.1f}",
            f"{gpu['memory_free_gib']:.1f}",
            gpu["compute_capability"],
            "yes" if gpu["fp8_kv_cache"] else "no",
        )
    console.print(gpu_table)

    if failure:
        console.print(f"[red]Cannot run {model} here:[/red] {failure}")
        raise typer.Exit(1)

    plan_table = Table(title=f"Engine plan for {model}")
    plan_table.add_column("Setting")
    plan_table.add_column("Value")
    for key, value in (
        ("replicas", report["deployment"]["replicas"]),
        ("gpus per replica", report["deployment"]["gpus_per_replica"]),
        ("CUDA_VISIBLE_DEVICES", " | ".join(",".join(map(str, item)) for item in report["deployment"]["assignments"])),
        ("max_model_len", f"{report['engine']['max_model_len']:,}"),
        ("max_num_seqs", report["engine"]["max_num_seqs"]),
        ("concurrency across replicas", report["deployment"]["total_concurrency"]),
        ("kv_cache_dtype", report["engine"].get("kv_cache_dtype", "auto")),
        ("gpu_memory_utilization", report["engine"]["gpu_memory_utilization"]),
    ):
        plan_table.add_row(key, str(value))
    console.print(plan_table)

    for line in report["rationale"]:
        console.print(f"  [dim]. {line}[/dim]")
    for line in report["warnings"]:
        console.print(f"[yellow]  ! {line}[/yellow]")


@app.command("tune")
def tune_command(
    config: Annotated[Path, typer.Option("--config", "-c")],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("sft-project.tuned.json"),
    stage: Annotated[str, typer.Option("--stage", help="generation")] = "generation",
    samples: Annotated[int, typer.Option("--samples", min=2)] = 32,
) -> None:
    """Benchmark serial and async profiles and write a reproducible tuned configuration."""
    if stage != "generation":
        raise typer.BadParameter("--stage must be generation")
    value = load_config(config)
    _configure_cache_environment(_env_path("SFT_CACHE_DIR") or value.runtime.cache_dir)
    tuned, report_path = tune_project(value, output, stage=stage, samples=samples)
    table = Table(title="Selected batching profiles")
    table.add_column("Stage")
    table.add_column("Mode")
    table.add_column("Inflight")
    table.add_row("generation", tuned.generation.batching.mode, str(tuned.generation.batching.max_inflight_requests))
    console.print(table)
    console.print(f"[green]Tuned configuration:[/green] {output}")
    console.print(f"[green]Benchmark report:[/green] {report_path}")


@app.command("plan")
def plan_command(
    config: Annotated[Path, typer.Option("--config", "-c")],
    run_dir: Annotated[Path | None, typer.Option("--run-dir")] = None,
) -> None:
    """Scan the corpus and create an immutable execution plan."""
    value = load_config(config)
    _configure_cache_environment(_env_path("SFT_CACHE_DIR") or value.runtime.cache_dir)
    with console.status("Scanning source and allocating slots..."):
        plan = build_plan(value, run_dir=run_dir)
    root = Path(plan.corpus_snapshot).parent
    table = Table(title="Dataset plan")
    table.add_column("Run")
    table.add_column("Documents")
    table.add_column("Reserve")
    table.add_column("Planned pairs")
    planned_total = (
        plan.planned_pairs
        if plan.planned_pairs is not None
        else int(plan.estimates.get("planned_examples", 0))
    )
    table.add_row(
        plan.run_id,
        str(plan.estimates["selected_documents"]),
        str(plan.estimates["reserve_documents"]),
        str(planned_total),
    )
    console.print(table)
    console.print(f"[green]Plan written:[/green] {root / 'plan.json'}")


@app.command("preflight")
def preflight_command(
    dataset: Annotated[
        str,
        typer.Option("--dataset", help="Hugging Face dataset id or local corpus path"),
    ],
    dataset_revision: Annotated[
        str | None,
        typer.Option("--dataset-revision", help="Pinned Hugging Face commit, tag, or branch"),
    ] = None,
    source_plugin: Annotated[str, typer.Option("--source", help="huggingface or local")] = "huggingface",
    subset: Annotated[str | None, typer.Option("--subset")] = None,
    split: Annotated[str, typer.Option("--split")] = "train",
    streaming: Annotated[bool, typer.Option("--streaming/--no-streaming")] = True,
    source_format: Annotated[str | None, typer.Option("--source-format", help="json, jsonl, or parquet")] = None,
    cache_dir: Annotated[Path, typer.Option("--cache-dir")] = Path(".cache/sft-dataset-creator"),
    id_field: Annotated[str, typer.Option("--id-field")] = "id",
    text_field: Annotated[str, typer.Option("--text-field")] = "text",
    title_field: Annotated[str, typer.Option("--title-field")] = "title",
    sections_field: Annotated[str, typer.Option("--sections-field")] = "sections",
    license_field: Annotated[str, typer.Option("--license-field")] = "license",
    document_count: Annotated[int | None, typer.Option("--documents", min=1)] = None,
    selection_fraction: Annotated[float | None, typer.Option("--selection-fraction", min=0.0, max=1.0)] = None,
    profile: Annotated[str | None, typer.Option("--profile")] = None,
    task_values: Annotated[
        list[str],
        typer.Option("--task", help="Repeat NAME to filter the canonical task list"),
    ] = [],
    max_attempts: Annotated[int, typer.Option("--max-attempts", min=1)] = 3,
    progress_every: Annotated[
        int,
        typer.Option("--progress-every", min=0, help="Print scanned/eligible counters every N rows; 0 disables"),
    ] = 100_000,
    shell: Annotated[bool, typer.Option("--shell", help="Print only shell-compatible KEY=VALUE lines")] = False,
) -> None:
    """Count eligible documents and derive the document-task matrix volume."""
    if (document_count is None) == (selection_fraction is None):
        raise typer.BadParameter(
            "provide exactly one of --documents or --selection-fraction"
        )
    if selection_fraction is not None and selection_fraction <= 0.0:
        raise typer.BadParameter("--selection-fraction must be greater than zero")
    task_names = _task_filter(task_values)
    _configure_cache_environment(cache_dir)
    source_config = _source_config_from_options(
        dataset=dataset,
        dataset_revision=dataset_revision,
        source_plugin=source_plugin,
        subset=subset,
        split=split,
        streaming=streaming,
        source_format=source_format,
        cache_dir=cache_dir,
        id_field=id_field,
        text_field=text_field,
        title_field=title_field,
        sections_field=sections_field,
        license_field=license_field,
    )

    progress_console = Console(stderr=shell)

    def progress_callback(total: int, eligible: int) -> None:
        progress_console.print(f"scanned={total:,} eligible={eligible:,}")

    result = count_preflight(
        source_config,
        profile=profile,
        document_count=document_count,
        selection_fraction=selection_fraction,
        task_names=task_names,
        max_attempts=max_attempts,
        progress_every=progress_every,
        progress_callback=progress_callback,
    )

    lines = [
        f"TOTAL_ROWS={result.total_rows}",
        f"ELIGIBLE_DOCS={result.eligible_documents}",
        f"SELECTED_DOCS={result.selected_documents}",
        f"TASK_COUNT={result.task_count}",
        f"TASKS_PER_DOCUMENT={result.tasks_per_document}",
        f"PLANNED_PAIRS={result.planned_pairs}",
        f"INITIAL_REQUESTS={result.initial_requests}",
        f"MAX_REQUESTS={result.max_requests}",
    ]
    if shell:
        typer.echo("\n".join(lines))
        return

    table = Table(title="Preflight")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Total rows", str(result.total_rows))
    table.add_row("Eligible documents", str(result.eligible_documents))
    table.add_row("Selected documents", str(result.selected_documents))
    table.add_row("Task count", str(result.task_count))
    table.add_row("Tasks per document", str(result.tasks_per_document))
    table.add_row("Planned pairs", str(result.planned_pairs))
    table.add_row("Initial requests", str(result.initial_requests))
    table.add_row("Maximum requests", str(result.max_requests))
    console.print(table)
    console.print(Panel("\n".join(lines), title="Shell variables"))


@app.command("run")
def run_command(
    dataset: Annotated[
        str | None,
        typer.Option("--dataset", help="Hugging Face dataset id or local corpus path"),
    ] = None,
    dataset_revision: Annotated[
        str | None,
        typer.Option("--dataset-revision", help="Pinned Hugging Face commit, tag, or branch"),
    ] = None,
    name: Annotated[str | None, typer.Option("--name", help="Project name; derived from the dataset by default")] = None,
    language: Annotated[str, typer.Option("--language")] = "pt-BR",
    source_plugin: Annotated[str, typer.Option("--source", help="huggingface or local")] = "huggingface",
    subset: Annotated[str | None, typer.Option("--subset")] = None,
    split: Annotated[str, typer.Option("--split")] = "train",
    streaming: Annotated[bool, typer.Option("--streaming/--no-streaming")] = True,
    source_format: Annotated[str | None, typer.Option("--source-format", help="json, jsonl, or parquet")] = None,
    cache_dir: Annotated[
        Path | None,
        typer.Option("--cache-dir", help="Model and HF cache; defaults to SFT_CACHE_DIR, then the plan's"),
    ] = None,
    id_field: Annotated[str, typer.Option("--id-field")] = "id",
    text_field: Annotated[str, typer.Option("--text-field")] = "text",
    title_field: Annotated[str, typer.Option("--title-field")] = "title",
    sections_field: Annotated[str, typer.Option("--sections-field")] = "sections",
    license_field: Annotated[str, typer.Option("--license-field")] = "license",
    document_count: Annotated[int | None, typer.Option("--documents", min=1)] = None,
    selection_fraction: Annotated[float | None, typer.Option("--selection-fraction", min=0.0, max=1.0)] = None,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    profile: Annotated[str | None, typer.Option("--profile")] = None,
    max_attempts_per_slot: Annotated[int, typer.Option("--max-attempts", min=1)] = 3,
    task_values: Annotated[
        list[str],
        typer.Option("--task", help="Repeat NAME to filter the canonical task list"),
    ] = [],
    generator_plugin: Annotated[str, typer.Option("--generator-plugin")] = "vllm_local",
    model: Annotated[str, typer.Option("--model")] = DEFAULT_MODEL,
    generator_params: Annotated[
        list[str],
        typer.Option("--generator-param", help="Repeat backend-specific KEY=VALUE"),
    ] = [],
    api_mode: Annotated[
        str,
        typer.Option("--api-mode", help="OpenAI execution mode: online or batch"),
    ] = "online",
    budget_usd: Annotated[
        float,
        typer.Option("--budget-usd", min=0.01, help="Nominal OpenAI run budget in USD"),
    ] = 100.0,
    budget_stop_usd: Annotated[
        float,
        typer.Option("--budget-stop-usd", min=0.01, help="Stop dispatching before this USD amount"),
    ] = 95.0,
    reasoning_effort: Annotated[
        str,
        typer.Option("--reasoning-effort", help="OpenAI reasoning effort"),
    ] = "low",
    api_poll_interval: Annotated[
        float,
        typer.Option("--api-poll-interval", min=1.0, help="Seconds between OpenAI Batch polls"),
    ] = 30.0,
    context_window: Annotated[
        int | None,
        typer.Option("--context-window", min=1, help="Total model context window in tokens"),
    ] = None,
    max_input_tokens: Annotated[
        int | None,
        typer.Option("--max-input-tokens", min=1, help="Maximum input tokens per request"),
    ] = None,
    max_output_tokens: Annotated[
        int | None,
        typer.Option("--max-output-tokens", min=1, help="Maximum generated tokens per request"),
    ] = None,
    formats: Annotated[str, typer.Option("--formats", help="Comma-separated output views")] = "messages,prompt_completion,alpaca",
    containers: Annotated[str, typer.Option("--containers", help="Comma-separated jsonl/parquet containers")] = "jsonl",
    train_split: Annotated[float, typer.Option("--train-split", min=0.0, max=1.0)] = 1.0,
    validation_split: Annotated[float, typer.Option("--validation-split", min=0.0, max=1.0)] = 0.0,
    test_split: Annotated[float, typer.Option("--test-split", min=0.0, max=1.0)] = 0.0,
    shard_index: Annotated[
        int | None,
        typer.Option("--shard-index", min=0, help="This worker's slice; defaults to SFT_SHARD_INDEX or SLURM_ARRAY_TASK_ID"),
    ] = None,
    shard_count: Annotated[
        int | None,
        typer.Option("--shard-count", min=1, help="Total workers; defaults to SFT_SHARD_COUNT or SLURM_ARRAY_TASK_COUNT"),
    ] = None,
    store_model_io: Annotated[bool, typer.Option("--store-model-io/--no-store-model-io")] = False,
    fail_on_partial: Annotated[bool, typer.Option("--fail-on-partial/--allow-partial")] = True,
    smoke_models: Annotated[
        bool,
        typer.Option("--smoke-models", help="Load configured models and test structured output before planning"),
    ] = False,
    plan: Annotated[Path | None, typer.Option("--plan", "-p")] = None,
    run_dir: Annotated[Path | None, typer.Option("--run-dir")] = None,
    resume: Annotated[Path | None, typer.Option("--resume", help="Existing run directory")] = None,
) -> None:
    """Build and execute a project directly from CLI options, or resume a run."""
    supplied = sum((dataset is not None, plan is not None, resume is not None))
    if supplied != 1:
        raise typer.BadParameter("provide exactly one of --dataset, --plan, or --resume")
    if dataset is not None:
        value = _matrix_direct_config(
            dataset=dataset,
            dataset_revision=dataset_revision,
            name=name,
            language=language,
            source_plugin=source_plugin,
            subset=subset,
            split=split,
            streaming=streaming,
            source_format=source_format,
            cache_dir=cache_dir or _env_path("SFT_CACHE_DIR") or Path(".cache/sft-dataset-creator"),
            id_field=id_field,
            text_field=text_field,
            title_field=title_field,
            sections_field=sections_field,
            license_field=license_field,
            document_count=document_count,
            selection_fraction=selection_fraction,
            seed=seed,
            profile=profile,
            max_attempts_per_slot=max_attempts_per_slot,
            task_values=task_values,
            generator_plugin=generator_plugin,
            model=model,
            generator_params=generator_params,
            api_mode=api_mode,
            budget_usd=budget_usd,
            budget_stop_usd=budget_stop_usd,
            reasoning_effort=reasoning_effort,
            api_poll_interval=api_poll_interval,
            context_window=context_window,
            max_input_tokens=max_input_tokens,
            max_output_tokens=max_output_tokens,
            formats=formats,
            containers=containers,
            train_split=train_split,
            validation_split=validation_split,
            test_split=test_split,
            store_model_io=store_model_io,
            fail_on_partial=fail_on_partial,
        )
    elif plan:
        dataset_plan = load_plan(plan)
        root = Path(plan).parent
        value = load_config(root / "config.resolved.json")
    else:
        root = Path(resume)
        dataset_plan = load_plan(root / "plan.json")
        value = load_config(root / "config.resolved.json")
    # A plan records the cache and run paths of the host that wrote it, and
    # those paths are part of its hash, so they cannot be rewritten. Resolve
    # this host's cache here instead, and check the paths this run will really
    # use rather than the planning host's.
    host_cache = cache_dir or _env_path("SFT_CACHE_DIR") or value.runtime.cache_dir
    _configure_cache_environment(host_cache)
    # On the --dataset path the run directory does not exist yet.
    doctor_root = root if dataset is None else (Path(run_dir) if run_dir else value.runtime.run_root)
    doctor_view = value.model_copy(
        update={"runtime": value.runtime.model_copy(update={"cache_dir": host_cache, "run_root": doctor_root})}
    )
    report = collect_doctor_report(doctor_view, smoke_models=smoke_models, reads_source=dataset is not None)
    if not report["ready"]:
        _doctor_table(report)
        raise typer.Exit(3)
    for warning in report["warnings"]:
        console.print(f"[yellow]Warning:[/yellow] {warning}")
    if dataset is not None:
        dataset_plan = build_plan(value, run_dir=run_dir)
        root = Path(dataset_plan.corpus_snapshot).parent
    attach_environment(root, report)
    target_total = (
        int(dataset_plan.planned_pairs)
        if dataset_plan.planned_pairs is not None
        else int(
            dataset_plan.estimates.get(
                "planned_examples",
                getattr(value.target, "examples", 0),
            )
        )
    )
    progress = Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeRemainingColumn(),
        console=console,
    )
    task_id = progress.add_task("Starting run", total=target_total)

    def callback(kind: str, payload: dict) -> None:
        if kind == "generation_started":
            progress.update(task_id, description=f"Generating round {payload['round']} ({payload['slots']} slots)")
        elif kind == "evaluation_started":
            progress.update(task_id, description=f"Evaluating {payload['candidates']} candidates")
        elif kind == "round_finished":
            completed = int(payload["accepted"]) + int(payload.get("skipped", 0))
            progress.update(
                task_id,
                completed=completed,
                description=(
                    f"Round {payload['round']}: {completed}/{payload['target']} terminal "
                    f"({payload.get('attempted', 0)} attempts)"
                ),
            )
        elif kind == "stop_requested":
            progress.update(task_id, description=f"Stopping after signal {payload['signal']}...")
        elif kind == "engine_plan" and payload.get("derived"):
            engine = payload["engine"]
            console.print(
                f"[cyan]engine:[/cyan] tp={engine.get('tensor_parallel_size')} "
                f"max_num_seqs={engine.get('max_num_seqs')} max_model_len={engine.get('max_model_len'):,} "
                f"kv={engine.get('kv_cache_dtype', 'auto')} on {len(payload['gpus'])} GPU(s)"
            )
            for warning in payload.get("warnings", []):
                console.print(f"[yellow]engine:[/yellow] {warning}")

    shard = _resolve_shard(shard_index, shard_count)
    if not shard.is_whole_run:
        console.print(f"[cyan]Shard {shard.index + 1} of {shard.count}[/cyan]")
    try:
        with progress:
            result = execute_plan(dataset_plan, value, run_dir=root, callback=callback, shard=shard)
    except EngineSizingError as exc:
        console.print(f"[red]This host cannot run the plan:[/red] {exc}")
        raise typer.Exit(2) from exc
    console.print(Panel.fit(result.model_dump_json(indent=2), title="Run report"))
    if result.status == "interrupted":
        # A signal is a resumable state, not a failure. Exiting non-zero here
        # makes a scheduler mark a healthy, restartable job as FAILED and
        # breaks any afterok dependency behind it.
        console.print("[yellow]Interrupted; rerun with --resume to continue.[/yellow]")
        raise typer.Exit(0)
    if result.status == "partial" and value.runtime.fail_on_partial:
        raise typer.Exit(4)


@app.command("status")
def status_command(
    run_dir: Annotated[Path, typer.Argument()],
    watch: Annotated[bool, typer.Option("--watch", help="Refresh status until interrupted")] = False,
    interval: Annotated[float, typer.Option("--interval", min=1.0)] = 5.0,
) -> None:
    """Show resumable run counters and the latest report."""
    if not watch:
        _print_status(run_dir)
        return
    try:
        while True:
            console.clear()
            _print_status(run_dir)
            time.sleep(interval)
    except KeyboardInterrupt:
        return


def _print_status(run_dir: Path) -> None:
    with RunState(run_dir / "run.db") as state:
        config = load_config(run_dir / "config.resolved.json")
        counts = state.progress_counts(config.target.max_attempts_per_slot)
        deficits = state.deficits()
        shards = state.checkpoint_shards()
    table = Table(title=f"Run status: {run_dir.name}")
    for column in (
        "Target",
        "Finalized",
        "Accepted",
        "Skipped",
        "Attempted",
        "Rejected",
        "Errors",
        "Pending",
        "Exhausted",
        "Shards",
    ):
        table.add_column(column)
    table.add_row(
        str(counts["target"]),
        str(counts["finalized"]),
        str(counts["accepted"]),
        str(counts["skipped"]),
        str(counts["attempted"]),
        str(counts["rejected"]),
        str(counts["errors"]),
        str(counts["pending"]),
        str(counts["exhausted"]),
        str(len(shards)),
    )
    console.print(table)
    console.print(
        f"Finalized={counts['finalized']} "
        f"Accepted={counts['accepted']} "
        f"Skipped={counts['skipped']}"
    )
    if deficits:
        console.print_json(json.dumps(deficits))


@app.command("inspect")
def inspect_command(
    run_dir: Annotated[Path, typer.Argument()],
    limit: Annotated[int, typer.Option("--limit", "-n", min=1)] = 10,
) -> None:
    """Inspect accepted examples from a run."""
    with RunState(run_dir / "run.db") as state:
        candidates = list(state.accepted_candidates())[:limit]
    for candidate in candidates:
        console.print(
            Panel(
                f"[bold]{candidate.instruction}[/bold]\n\n{candidate.output}",
                title=f"{candidate.id} | {candidate.task} | {candidate.difficulty}",
            )
        )


@app.command("export")
def export_command(run_dir: Annotated[Path, typer.Argument()]) -> None:
    """Regenerate configured output views from accepted canonical records."""
    target = export_run(run_dir)
    console.print(f"[green]Exports written:[/green] {target}")


@app.command("checkpoint")
def checkpoint_command(run_dir: Annotated[Path, typer.Argument()]) -> None:
    """Write missing incremental checkpoint shards from accepted records."""
    config = load_config(run_dir / "config.resolved.json")
    with RunState(run_dir / "run.db") as state:
        writer = CheckpointWriter(run_dir, state, config)
        written = writer.catch_up()
    console.print(f"[green]Checkpoint catch-up complete:[/green] {written} accepted candidates processed")


@app.command("revalidate")
def revalidate_command(
    run_dir: Annotated[Path, typer.Argument()],
    tasks: Annotated[
        list[str],
        typer.Option("--task", help="Only revalidate these tasks"),
    ] = [],
) -> None:
    """Explicitly reparse stored responses after validator improvements."""
    from corpus2instruct.assigned.catalog import ACTIVE_TASKS

    unknown = sorted(set(tasks) - set(CANONICAL_TASKS) - set(ACTIVE_TASKS))
    if unknown:
        raise typer.BadParameter(f"unknown task(s): {', '.join(unknown)}")
    from corpus2instruct.revalidation import revalidate_stored_responses

    converted = revalidate_stored_responses(run_dir, tasks=tasks)
    console.print(
        f"[green]Stored responses revalidated:[/green] {converted}. "
        "Resume the run to evaluate converted candidates."
    )


@app.command("check-input")
def check_input_command(
    config: Annotated[Path, typer.Option("--config", "-c", help="assigned_pairs configuration")],
    max_issues: Annotated[int, typer.Option("--max-issues", min=1)] = 20,
) -> None:
    """Validate a prepared base against its input contract without creating a run."""
    from corpus2instruct.assigned.planner import check_assigned_input
    from corpus2instruct.config import AssignedProjectConfig

    value = load_config(config)
    if not isinstance(value, AssignedProjectConfig):
        raise typer.BadParameter("check-input requires planning_mode=assigned_pairs")
    _configure_cache_environment(value.runtime.cache_dir)
    summary, issues, total = check_assigned_input(value, max_issues=max_issues)
    console.print_json(json.dumps(summary.as_dict(), ensure_ascii=False))
    if total:
        for issue in issues:
            console.print(f"[red]{issue.describe()}[/red]")
        if total > len(issues):
            console.print(f"[red]... and {total - len(issues)} more[/red]")
        raise typer.Exit(2)
    console.print(f"[green]Input contract satisfied:[/green] {summary.planned_pairs} pairs")


@app.command("export-prompts")
def export_prompts_command(
    output: Annotated[Path, typer.Option("--output", "-o")],
    recipe: Annotated[str, typer.Option("--recipe", help="assigned-v1 or legacy-v3")] = "assigned-v1",
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Render one request per task (prompt, schema, demonstration) without calling a model."""
    from corpus2instruct.prompt_export import write_export

    try:
        written = write_export(recipe, output, seed=seed)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    for path in written:
        console.print(f"[green]Prompt export written:[/green] {path}")


@app.command("dashboard")
def dashboard_command(
    run_dir: Annotated[list[Path], typer.Argument(help="One or more run directories")],
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535)] = 8765,
) -> None:
    """Serve a read-only dashboard for one run or compare several side by side."""
    try:
        import uvicorn
        from corpus2instruct.dashboard import create_dashboard_app
    except ImportError as exc:
        raise typer.BadParameter("install the dashboard extra: python -m pip install -e '.[dashboard]'") from exc
    app_value = create_dashboard_app(run_dir)
    console.print(f"[green]Dashboard:[/green] http://{host}:{port}")
    uvicorn.run(app_value, host=host, port=port)


@app.command("openai-bakeoff")
def openai_bakeoff_command(
    run_dir: Annotated[list[Path], typer.Argument(help="Completed OpenAI pilot runs")],
    budget_usd: Annotated[
        float,
        typer.Option("--budget-usd", min=0.01, help="Combined actual-cost ceiling"),
    ] = 5.0,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional JSON report path"),
    ] = None,
) -> None:
    """Select the cheapest qualified OpenAI pilot by actual accepted-example cost."""
    from corpus2instruct.bakeoff import evaluate_openai_bakeoff

    report = evaluate_openai_bakeoff(run_dir, budget_usd=budget_usd)
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    console.print(Panel.fit(serialized, title="OpenAI bake-off"))


@app.command("audit-sample")
def audit_sample_command(
    run_dir: Annotated[Path, typer.Argument()],
    size: Annotated[int, typer.Option("--size", min=1)] = 300,
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    """Create a blinded, stratified manual-review sample and a separate answer key."""
    path = create_audit_sample(run_dir, size=size, seed=seed)
    console.print(f"[green]Audit sample written:[/green] {path}")


@app.command("audit-score")
def audit_score_command(run_dir: Annotated[Path, typer.Argument()]) -> None:
    """Score a completed manual audit against deterministic gates."""
    report = score_audit(run_dir)
    console.print(Panel.fit(json.dumps(report, indent=2), title="Audit report"))


@app.command("publish")
def publish_command(
    run_dir: Annotated[Path, typer.Argument()],
    repo_id: Annotated[str | None, typer.Option("--repo-id")] = None,
    public: Annotated[bool, typer.Option("--public", help="Publish publicly instead of the private default")] = False,
) -> None:
    """Publish a completed generic export to the Hugging Face Hub."""
    report_path = run_dir / "report.json"
    if report_path.exists() and json.loads(report_path.read_text())["status"] != "completed":
        raise typer.BadParameter("partial runs cannot be published without completing the target")
    url = publish_run(run_dir, repo_id=repo_id, private=not public)
    console.print(f"[green]Published:[/green] {url}")
