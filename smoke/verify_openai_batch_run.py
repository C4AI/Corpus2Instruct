from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from sft_dataset_creator.config import load_config
from sft_dataset_creator.document_store import SQLiteDocumentStore
from sft_dataset_creator.models import DatasetPlan, RunReport, SFTCandidate
from sft_dataset_creator.state import RunState
from sft_dataset_creator.task_contracts import (
    CANONICAL_TASK_NAMES,
    exact_output_issue,
    validate_task_response,
)


def _preview(value: str, limit: int = 100) -> str:
    compact = " ".join(value.split())
    return compact if len(compact) <= limit else compact[: limit - 1] + "…"


def verify(run_dir: Path) -> None:
    plan = DatasetPlan.model_validate_json(
        (run_dir / "plan.json").read_text(encoding="utf-8")
    )
    report = RunReport.model_validate_json(
        (run_dir / "report.json").read_text(encoding="utf-8")
    )
    config = load_config(run_dir / "config.resolved.json")
    connection = sqlite3.connect(run_dir / "run.db")
    connection.row_factory = sqlite3.Row
    try:
        documents = connection.execute(
            "SELECT id, title, source FROM documents ORDER BY ordinal"
        ).fetchall()
        slots = connection.execute(
            "SELECT id, document_id, task, status, attempt_count, accepted_candidate "
            "FROM slots ORDER BY ordinal"
        ).fetchall()
        attempt_rows = connection.execute(
            "SELECT slot_id, COUNT(*) AS attempts, SUM(dispatched) AS dispatched, "
            "SUM(backend_result_received) AS results, "
            "GROUP_CONCAT(DISTINCT backend) AS backends, "
            "GROUP_CONCAT(DISTINCT model) AS models, "
            "GROUP_CONCAT(DISTINCT billing_mode) AS billing_modes "
            "FROM attempts GROUP BY slot_id"
        ).fetchall()
        attempts_by_slot = {str(row["slot_id"]): row for row in attempt_rows}
        accepted_responses = {
            str(row["slot_id"]): json.loads(str(row["response_json"]))["payload"]
            for row in connection.execute(
                "SELECT slot_id, response_json FROM attempts WHERE status = 'accept'"
            )
        }
        physical_calls = connection.execute(
            "SELECT COUNT(*) FROM attempts WHERE backend_result_received = 1"
        ).fetchone()[0]
        physical_cost = connection.execute(
            "SELECT COALESCE(SUM(actual_cost_microusd), 0) FROM attempts "
            "WHERE backend_result_received = 1"
        ).fetchone()[0]
        unfinished_attempts = connection.execute(
            "SELECT COUNT(*) FROM attempts "
            "WHERE status IN ('reserved', 'prepared', 'inflight')"
        ).fetchone()[0]
        batches = connection.execute(
            "SELECT * FROM remote_batches ORDER BY created_at, batch_key"
        ).fetchall()
    finally:
        connection.close()

    assert plan.version == "3"
    assert plan.planning_mode == "document_task_matrix"
    assert len(documents) == 1
    assert dict(documents[0]) == {
        "id": "0",
        "title": "Brasil",
        "source": "huggingface",
    }
    assert len(slots) == 25
    assert [str(row["task"]) for row in slots] == list(CANONICAL_TASK_NAMES)
    assert len({(str(row["document_id"]), str(row["task"])) for row in slots}) == 25
    assert plan.task_names == list(CANONICAL_TASK_NAMES)
    assert plan.tasks_per_document == plan.planned_pairs == plan.initial_requests == 25
    assert config.generation.plugin == "openai_api"
    assert config.generation.model == "gpt-5.6-terra"
    assert config.generation.params["api_mode"] == "batch"
    assert config.generation.context_window == 1_050_000
    assert config.generation.max_output_tokens == 4_096

    assert report.status == "completed"
    assert report.planned_pairs == report.accepted_examples == 25
    assert report.skipped_pairs == report.exhausted_pairs == 0
    assert report.attempted_calls == physical_calls
    assert unfinished_attempts == 0

    metrics = report.metrics
    assert metrics["backend_calls"] == {
        "dispatched": physical_calls,
        "results_received": physical_calls,
    }
    assert metrics["cost"]["actual_cost_microusd"] == physical_cost
    assert metrics["cost"]["reserved_cost_microusd"] == 0
    assert sum(int(row["actual_cost_microusd"]) for row in batches) == physical_cost
    assert batches
    for batch in batches:
        assert str(batch["status"]) == "processed"
        assert int(batch["completed_count"]) == int(batch["request_count"])
        assert int(batch["failed_count"]) == 0
        assert batch["remote_batch_id"]
        batch_key = str(batch["batch_key"])
        assert (run_dir / "api_batches" / f"{batch_key}.input.jsonl").is_file()
        assert (run_dir / "api_batches" / f"{batch_key}.output.jsonl").is_file()

    accepted_ids: set[str] = set()
    rows_for_print: list[tuple[str, str, int, int, str]] = []
    with RunState(run_dir / "run.db") as state:
        document = SQLiteDocumentStore(run_dir, state, cache_size=1).get("0")
        for slot in slots:
            slot_id = str(slot["id"])
            task = str(slot["task"])
            assert str(slot["status"]) == "accepted"
            aggregate = attempts_by_slot[slot_id]
            assert int(aggregate["dispatched"]) >= 1
            assert int(aggregate["results"]) >= 1
            assert str(aggregate["backends"]) == "openai_api"
            assert str(aggregate["models"]) == "gpt-5.6-terra"
            assert str(aggregate["billing_modes"]) == "batch"

            candidate = SFTCandidate.model_validate_json(slot["accepted_candidate"])
            accepted_ids.add(candidate.id)
            assert candidate.slot_id == slot_id
            assert candidate.document_id == "0"
            assert candidate.task == task
            assert candidate.generator == "openai_api"
            assert candidate.model == "gpt-5.6-terra"
            assert [message.role for message in candidate.messages] == [
                "system",
                "user",
                "assistant",
            ]
            assert candidate.messages[-1].content == candidate.output
            assert exact_output_issue(task, candidate.output) is None
            parsed = validate_task_response(
                task=task,
                payload=accepted_responses[slot_id],
                document=document,
            )
            assert parsed.output == candidate.output
            rows_for_print.append(
                (
                    task,
                    str(slot["status"]),
                    int(slot["attempt_count"]),
                    int(aggregate["results"]),
                    _preview(candidate.output),
                )
            )

    generation_info = json.loads(
        (run_dir / "exports" / "generation_info.json").read_text(encoding="utf-8")
    )
    assert generation_info["generator_backend"] == "openai_api"
    assert generation_info["billing_mode"] == "batch"
    assert generation_info["task_names"] == list(CANONICAL_TASK_NAMES)
    assert generation_info["planned_pairs"] == generation_info["accepted_examples"] == 25
    assert generation_info["cost"]["actual_cost_microusd"] == physical_cost
    assert len(generation_info["remote_batches"]) == len(batches)

    for format_name in ("messages", "prompt_completion", "alpaca"):
        path = run_dir / "exports" / format_name / "train.jsonl"
        exported = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(exported) == 25
        assert {str(item["id"]) for item in exported} == accepted_ids
        if format_name == "messages":
            assert all(
                [message["role"] for message in item["messages"]]
                == ["system", "user", "assistant"]
                for item in exported
            )

    print("task\tstatus\tattempts\tbackend_results\tpreview")
    for row in rows_for_print:
        print("\t".join(str(value) for value in row))
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "status": report.status,
                "planned_pairs": report.planned_pairs,
                "accepted": report.accepted_examples,
                "skipped": report.skipped_pairs,
                "exhausted": report.exhausted_pairs,
                "backend_results": physical_calls,
                "backend": "openai_api",
                "billing_mode": "batch",
                "model": "gpt-5.6-terra",
                "remote_batches": [str(row["remote_batch_id"]) for row in batches],
                "actual_cost_usd": physical_cost / 1_000_000,
                "cache_hit_rate": metrics["tokens"]["cache_hit_rate"],
            },
            ensure_ascii=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    arguments = parser.parse_args()
    verify(arguments.run_dir)


if __name__ == "__main__":
    main()
