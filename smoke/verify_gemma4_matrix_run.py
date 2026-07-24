from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from sft_dataset_creator.config import load_config
from sft_dataset_creator.document_store import SQLiteDocumentStore
from sft_dataset_creator.evaluators import deterministic_evaluation
from sft_dataset_creator.models import DatasetPlan, RunReport, SFTCandidate
from sft_dataset_creator.quality import candidate_source_reference
from sft_dataset_creator.state import RunState
from sft_dataset_creator.task_contracts import (
    CANONICAL_TASK_NAMES,
    candidate_contract_reference_values,
    exact_output_issue,
)


def _preview(value: str, limit: int = 120) -> str:
    compact = " ".join(value.split())
    return compact if len(compact) <= limit else compact[: limit - 1] + "…"


def verify(run_dir: Path) -> None:
    plan = DatasetPlan.model_validate_json((run_dir / "plan.json").read_text(encoding="utf-8"))
    report = RunReport.model_validate_json((run_dir / "report.json").read_text(encoding="utf-8"))
    config = load_config(run_dir / "config.resolved.json")
    connection = sqlite3.connect(run_dir / "run.db")
    connection.row_factory = sqlite3.Row
    try:
        documents = connection.execute(
            "SELECT id, title, source FROM documents ORDER BY ordinal"
        ).fetchall()
        slots = connection.execute(
            "SELECT id, document_id, task, status, attempt_count, accepted_candidate, skip_reason "
            "FROM slots ORDER BY ordinal"
        ).fetchall()
        attempts = connection.execute(
            "SELECT slot_id, COUNT(*) AS calls, GROUP_CONCAT(DISTINCT backend) AS backends, "
            "GROUP_CONCAT(DISTINCT model) AS models, "
            "SUM(dispatched) AS dispatched_calls, "
            "SUM(backend_result_received) AS backend_results "
            "FROM attempts GROUP BY slot_id"
        ).fetchall()
        attempts_by_slot = {str(row["slot_id"]): row for row in attempts}
        all_attempts = connection.execute(
            "SELECT slot_id, attempt_no, document_id, request_json, backend, model "
            "FROM attempts ORDER BY slot_id, attempt_no"
        ).fetchall()
    finally:
        connection.close()

    assert plan.version == "3"
    assert plan.planning_mode == "document_task_matrix"
    assert len(documents) == 1
    assert dict(documents[0]) == {"id": "0", "title": "Brasil", "source": "huggingface"}
    assert len(slots) == 25
    assert [str(row["task"]) for row in slots] == list(CANONICAL_TASK_NAMES)
    assert len({str(row["task"]) for row in slots}) == 25
    assert plan.task_names == list(CANONICAL_TASK_NAMES)
    assert plan.tasks_per_document == 25
    assert plan.planned_pairs == plan.initial_requests == 25
    assert plan.max_requests == 25 * config.target.max_attempts_per_slot
    assert config.generation.plugin == "vllm_local"
    assert config.generation.context_window == 262_144
    assert config.generation.max_input_tokens == 258_048
    assert config.generation.params["tensor_parallel_size"] == 4
    assert config.generation.params["quantization"] == "compressed-tensors"
    assert config.generation.params["kv_cache_dtype"] == "fp8"
    assert config.generation.params["max_num_seqs"] == 1

    accepted = 0
    skipped = 0
    accepted_ids: set[str] = set()
    results: list[tuple[str, str, int, str, str]] = []
    with RunState(run_dir / "run.db") as state:
        document = SQLiteDocumentStore(run_dir, state, cache_size=1).get("0")
        accepted_so_far: list[SFTCandidate] = []
        for row in slots:
            slot_id = str(row["id"])
            task = str(row["task"])
            status = str(row["status"])
            assert str(row["document_id"]) == "0"
            assert status in {"accepted", "skipped"}, (task, status)
            attempt_row = attempts_by_slot[slot_id]
            calls = int(attempt_row["calls"])
            dispatched_calls = int(attempt_row["dispatched_calls"])
            backend_results = int(attempt_row["backend_results"])
            backends = str(attempt_row["backends"])
            assert calls == int(row["attempt_count"])
            assert 1 <= calls <= config.target.max_attempts_per_slot
            assert dispatched_calls >= 1
            assert backend_results >= 1
            assert backend_results <= dispatched_calls <= calls
            assert backends == "vllm_local", (task, backends)
            assert str(attempt_row["models"]) == config.generation.model
            if status == "accepted":
                accepted += 1
                candidate = SFTCandidate.model_validate_json(row["accepted_candidate"])
                accepted_ids.add(candidate.id)
                assert candidate.slot_id == slot_id
                assert candidate.document_id == "0"
                assert candidate.task == task
                assert candidate.generator == "vllm_local"
                assert candidate.model == config.generation.model
                assert [message.role for message in candidate.messages] == [
                    "system",
                    "user",
                    "assistant",
                ]
                assert candidate.messages[2].content == candidate.output
                assert exact_output_issue(task, candidate.output) is None
                assert candidate_source_reference(
                    *candidate_contract_reference_values(candidate)
                ) is None
                evaluation = deterministic_evaluation(
                    candidate,
                    document,
                    accepted_so_far,
                    config.evaluation,
                )
                assert evaluation.verdict == "accept", (task, evaluation.issues)
                accepted_so_far.append(candidate)
                preview = _preview(candidate.output)
            else:
                skipped += 1
                assert row["accepted_candidate"] is None
                assert str(row["skip_reason"]) == "insufficient_source_support"
                preview = "insufficient_source_support"
            results.append((task, status, int(row["attempt_count"]), backends, preview))

    slot_by_id = {str(row["id"]): row for row in slots}
    for attempt in all_attempts:
        slot = slot_by_id[str(attempt["slot_id"])]
        assert str(attempt["document_id"]) == "0"
        assert str(attempt["backend"]) == "vllm_local"
        assert str(attempt["model"]) == config.generation.model
        assert 1 <= int(attempt["attempt_no"]) <= config.target.max_attempts_per_slot
        request = json.loads(str(attempt["request_json"]))
        assert request["slot_id"] == slot["id"]
        assert request["document_id"] == "0"
        assert request["task"] == slot["task"]
        assert request["metadata"]["context_truncated"] is False
        assert request["messages"][0]["role"] == "system"
        assert request["messages"][1]["role"] == "user"
        source_payload = json.loads(request["messages"][1]["content"])
        assert source_payload["document_id"] == "0"
        assert source_payload["context_truncated"] is False
        assert len(source_payload["source_excerpt"]) >= len(document.text)
        assert source_payload["source_excerpt"].count("[section_id=") == 12

    assert report.status == "completed"
    assert report.planned_pairs == 25
    assert report.accepted_examples == accepted
    assert report.skipped_pairs == skipped
    assert report.exhausted_pairs == 0
    dispatched_total = sum(
        int(row["dispatched_calls"]) for row in attempts_by_slot.values()
    )
    assert report.attempted_calls == dispatched_total
    assert report.attempted_calls <= plan.max_requests
    assert report.skips_by_reason.get("insufficient_source_support", 0) == skipped

    generation_info = json.loads(
        (run_dir / "exports" / "generation_info.json").read_text(encoding="utf-8")
    )
    assert generation_info["planning_mode"] == "document_task_matrix"
    assert generation_info["task_names"] == list(CANONICAL_TASK_NAMES)
    assert generation_info["planned_pairs"] == 25
    assert generation_info["accepted_examples"] == accepted
    assert generation_info["skipped_pairs"] == skipped
    assert generation_info["generator_backend"] == "vllm_local"

    for format_name in ("messages", "prompt_completion", "alpaca"):
        export_path = run_dir / "exports" / format_name / "train.jsonl"
        exported = [
            json.loads(line)
            for line in export_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(exported) == accepted
        assert {str(row["id"]) for row in exported} == accepted_ids
        if format_name == "messages":
            for exported_row in exported:
                assert [message["role"] for message in exported_row["messages"]] == [
                    "system",
                    "user",
                    "assistant",
                ]

    print("task\tstatus\tattempts\tbackend\tpreview")
    for result in results:
        print("\t".join(str(value) for value in result))
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "status": report.status,
                "planned_pairs": 25,
                "accepted": accepted,
                "skipped": skipped,
                "exhausted": report.exhausted_pairs,
                "attempted_calls": report.attempted_calls,
                "backend": "vllm_local",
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
