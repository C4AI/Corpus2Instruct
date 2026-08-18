from __future__ import annotations

import argparse
from pathlib import Path

from sft_dataset_creator.config import (
    BatchingConfig,
    CANONICAL_TASKS,
    CorpusSelection,
    DOCUMENT_TASK_MATRIX,
    GenerationConfig,
    MatrixProjectConfig,
    MatrixTargetConfig,
    OutputConfig,
    RuntimeConfig,
    SourceConfig,
    save_config,
)
from sft_dataset_creator.openai_api import MODEL_PRICES, with_openai_defaults


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an isolated OpenAI Brasil×25 matrix smoke configuration."
    )
    parser.add_argument("--model", required=True, choices=sorted(MODEL_PRICES))
    parser.add_argument("--api-mode", choices=("online", "batch"), required=True)
    parser.add_argument("--budget-usd", type=float, required=True)
    parser.add_argument("--budget-stop-usd", type=float, required=True)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--poll-interval", type=float, default=30.0)
    parser.add_argument("--task", action="append", choices=list(CANONICAL_TASKS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    price = MODEL_PRICES[args.model]
    config = MatrixProjectConfig(
        planning_mode=DOCUMENT_TASK_MATRIX,
        name=f"smoke-openai-{args.model}-{args.api_mode}-wikipedia-brasil-25",
        language="pt-BR",
        profile=None,
        source=SourceConfig(
            plugin="local",
            params={
                "path": "runs/wiki-brazil-full-1000/corpus-selected.jsonl",
                "format": "jsonl",
            },
            field_map={
                "id": "id",
                "text": "text",
                "title": "title",
                "sections": "sections",
                "license": "license",
                "source": "source",
            },
        ),
        selection=CorpusSelection(
            count=1,
            seed=42,
            filters={"id": "0"},
        ),
        target=MatrixTargetConfig(max_attempts_per_slot=args.max_attempts),
        task_names=args.task or list(CANONICAL_TASKS),
        generation=GenerationConfig(
            plugin="openai_api",
            model=args.model,
            params=with_openai_defaults(
                {},
                model=args.model,
                api_mode=args.api_mode,
                budget_usd=args.budget_usd,
                budget_stop_usd=args.budget_stop_usd,
                reasoning_effort="low",
                poll_interval_seconds=args.poll_interval,
            ),
            context_window=price.context_window,
            max_input_tokens=price.context_window - 4_096,
            max_output_tokens=4_096,
            batching=BatchingConfig(
                mode="async",
                max_inflight_requests=4,
                queue_capacity=8,
                preparation_batch_size=25,
                request_timeout_seconds=900.0,
            ),
        ),
        output=OutputConfig(),
        runtime=RuntimeConfig(
            run_root=Path("runs"),
            cache_dir=Path(".cache/sft-dataset-creator"),
            fail_on_partial=True,
            checkpoint={
                "enabled": True,
                "formats": ["canonical", "messages", "prompt_completion", "alpaca"],
                "shard_size": 25,
                "progress_interval_seconds": 5.0,
                "scheduler_batch_size": 25,
                "document_cache_size": 1,
                "attempt_storage": "full",
            },
        ),
    )
    save_config(config, args.output)


if __name__ == "__main__":
    main()
