from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from sft_dataset_creator.state import RunState


def evaluate_openai_bakeoff(
    run_dirs: Sequence[str | Path],
    *,
    budget_usd: float = 5.0,
) -> dict[str, Any]:
    """Apply the pinned model-selection rule to completed pilot runs."""

    pilots: list[dict[str, Any]] = []
    for value in run_dirs:
        root = Path(value)
        config = json.loads((root / "config.resolved.json").read_text(encoding="utf-8"))
        report = json.loads((root / "report.json").read_text(encoding="utf-8"))
        with RunState(root / "run.db", read_only=True) as state:
            counts = state.progress_counts(config["target"]["max_attempts_per_slot"])
            costs = state.cost_totals()
            first_attempt_accepted = int(
                state.connection.execute(
                    "SELECT COUNT(*) FROM attempts WHERE attempt_no = 1 AND status = 'accept'"
                ).fetchone()[0]
            )
        planned = int(report.get("planned_pairs") or counts["target"])
        first_attempt_rate = first_attempt_accepted / planned if planned else 0.0
        accepted = int(report["accepted_examples"])
        actual = float(costs["actual_cost_usd"])
        qualified = (
            report["status"] == "completed"
            and counts["finalized"] == planned
            and counts["exhausted"] == 0
            and first_attempt_rate >= 0.92
        )
        pilots.append(
            {
                "run_dir": str(root),
                "model": config["generation"]["model"],
                "status": report["status"],
                "planned_pairs": planned,
                "accepted": accepted,
                "skipped": counts["skipped"],
                "exhausted": counts["exhausted"],
                "attempted_calls": report.get("attempted_calls"),
                "first_attempt_accepted": first_attempt_accepted,
                "first_attempt_acceptance_rate": round(first_attempt_rate, 6),
                "actual_cost_usd": actual,
                "cost_per_accepted_usd": round(actual / accepted, 6)
                if accepted
                else None,
                "qualified": qualified,
            }
        )
    total_cost = round(sum(float(item["actual_cost_usd"]) for item in pilots), 6)
    if total_cost > budget_usd:
        raise ValueError(
            f"bake-off actual cost ${total_cost:.6f} exceeds budget ${budget_usd:.6f}"
        )
    qualified = [item for item in pilots if item["qualified"]]
    winner = (
        min(
            qualified,
            key=lambda item: (
                float(item["cost_per_accepted_usd"]),
                str(item["model"]),
            ),
        )
        if qualified
        else None
    )
    return {
        "budget_usd": budget_usd,
        "actual_cost_usd": total_cost,
        "qualification": {
            "terminal_pairs": "25/25",
            "max_exhausted": 0,
            "minimum_first_attempt_acceptance_rate": 0.92,
            "selection": "lowest_actual_cost_per_accepted_example",
        },
        "pilots": pilots,
        "winner": winner,
    }
