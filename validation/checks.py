"""Host-side checks for the validation battery. Standard library only.

Runs on the compute node's own python3 against run directories, so it needs no
image and can inspect a run even when the images failed to build.

    python3 validation/checks.py integrity RUN_DIR SHARDS
    python3 validation/checks.py summary RUN_DIR
    python3 validation/checks.py hardware HARDWARE_JSON EXPECTED_GPUS
    python3 validation/checks.py throughput BATCH1_DIR DERIVED_DIR
    python3 validation/checks.py balance RUN_DIR
    python3 validation/checks.py agreement AGREEMENT_JSON [--extra KEY=INT ...]
    python3 validation/checks.py coverage RUN_DIR

Each prints one JSON object and exits 0 when the check passes, 1 when it fails.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path


def _db(run: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{run / 'run.db'}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


# Mirrors state.failure_code: which failed attempts the retry prompt can name.
# Kept here so the check runs without the package; a divergence shows up as a
# T7 failure, which is the point.
_CONTRACT_CODE = re.compile(r"^[a-z][a-z0-9_]*(?::[\w.-]+)?$")
_BACKEND_MARKERS = ("backend", "timeout", "timed out", "connection", "runtimeerror", "no result", "not replayed")


def _diagnosable(status: str, evaluation_json: str | None, error: str | None) -> bool:
    if status == "reject":
        try:
            return bool((json.loads(evaluation_json or "{}") or {}).get("issues"))
        except (json.JSONDecodeError, AttributeError):
            return False
    if status != "error" or not error:
        return False
    first = error.strip().splitlines()[0].strip()
    lowered = first.lower()
    if any(marker in lowered for marker in _BACKEND_MARKERS):
        return False
    return bool(_CONTRACT_CODE.match(first)) or "validation error" in lowered or "json" in lowered


def _metadata(connection: sqlite3.Connection, prefix: str) -> dict:
    return {
        row["key"]: json.loads(row["value"])
        for row in connection.execute(
            "SELECT key, value FROM run_metadata WHERE key = ? OR key LIKE ?", (prefix, f"{prefix}.%")
        )
    }


def integrity(run: Path, shards: int) -> tuple[bool, dict]:
    """Every document in exactly one shard, every example written exactly once."""
    connection = _db(run)
    partition = [
        {"shard": row[0], "documents": row[1], "slots": row[2]}
        for row in connection.execute(
            "SELECT d.ordinal % ? shard, COUNT(DISTINCT s.document_id), COUNT(*) "
            "FROM slots s JOIN documents d ON d.id = s.document_id GROUP BY 1 ORDER BY 1",
            (shards,),
        )
    ]
    split_documents = connection.execute(
        "SELECT COUNT(*) FROM (SELECT s.document_id FROM slots s JOIN documents d ON d.id = s.document_id "
        "GROUP BY s.document_id HAVING COUNT(DISTINCT d.ordinal % ?) > 1)",
        (shards,),
    ).fetchone()[0]
    formats = {}
    duplicated = False
    checkpoints = run / "checkpoints"
    for directory in sorted(checkpoints.glob("*/train")) if checkpoints.exists() else []:
        ids = [json.loads(line)["id"] for path in directory.glob("*.jsonl") for line in path.open(encoding="utf-8")]
        formats[directory.parent.name] = {"rows": len(ids), "unique": len(set(ids))}
        duplicated = duplicated or len(ids) != len(set(ids))
    orphans = len(list(checkpoints.rglob("*.tmp"))) if checkpoints.exists() else 0
    open_indices = connection.execute("SELECT COUNT(*) FROM checkpoint_shards WHERE status = 'open'").fetchone()[0]

    reports = sorted(run.glob("report.shard-*.json"))
    report_sum = {"target_examples": 0, "accepted_examples": 0, "exhausted_pairs": 0, "attempted_calls": 0}
    for path in reports:
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in report_sum:
            report_sum[key] += int(data.get(key) or 0)
    totals = connection.execute(
        "SELECT COUNT(*), SUM(status = 'accepted') FROM slots"
    ).fetchone()
    reports_match = (not reports) or (
        report_sum["target_examples"] == totals[0] and report_sum["accepted_examples"] == (totals[1] or 0)
    )

    passed = not duplicated and orphans == 0 and open_indices == 0 and split_documents == 0 and reports_match
    return passed, {
        "partition": partition,
        "documents_split_across_shards": split_documents,
        "checkpoint_formats": formats,
        "orphan_tmp_files": orphans,
        "open_checkpoint_indices": open_indices,
        "shard_reports": len(reports),
        "shard_report_sum": report_sum,
        "run_totals": {"slots": totals[0], "accepted": totals[1] or 0},
        "shard_reports_match_run": reports_match,
    }


def summary(run: Path) -> tuple[bool, dict]:
    """What the run produced and what engine it actually used."""
    connection = _db(run)
    status = {row[0]: row[1] for row in connection.execute("SELECT status, COUNT(*) FROM slots GROUP BY status")}
    max_attempts = 3
    exhausted = connection.execute(
        "SELECT COUNT(*) FROM slots WHERE status = 'pending' AND attempt_count >= ?", (max_attempts,)
    ).fetchone()[0]
    first_try = connection.execute(
        "SELECT COUNT(*) FROM attempts WHERE status = 'accept' AND attempt_no = 1"
    ).fetchone()[0]
    retried_accepts = connection.execute(
        "SELECT COUNT(*) FROM attempts WHERE status = 'accept' AND attempt_no > 1"
    ).fetchone()[0]
    retries = connection.execute("SELECT COUNT(*) FROM attempts WHERE attempt_no > 1").fetchone()[0]
    # Revision feedback: a retry whose slot already failed for a nameable reason
    # must carry that diagnosis, after every other field so the document prefix
    # is untouched. Retries after a backend failure have nothing to name.
    history: dict[str, list[tuple[int, bool]]] = {}
    for row in connection.execute("SELECT slot_id, attempt_no, status, evaluation_json, error FROM attempts"):
        history.setdefault(row["slot_id"], []).append(
            (row["attempt_no"], _diagnosable(row["status"], row["evaluation_json"], row["error"]))
        )
    revision = {
        "retries_with_request": 0,
        "expected_diagnosis": 0,
        "carrying_diagnosis": 0,
        "missing_diagnosis": 0,
        "diagnosis_last": 0,
    }
    for row in connection.execute(
        "SELECT slot_id, attempt_no, request_json FROM attempts "
        "WHERE attempt_no > 1 AND request_json IS NOT NULL ORDER BY slot_id, attempt_no LIMIT 500"
    ):
        revision["retries_with_request"] += 1
        expected = any(ok for number, ok in history.get(row["slot_id"], []) if number < row["attempt_no"])
        revision["expected_diagnosis"] += expected
        request = json.loads(row["request_json"])
        user = json.loads(request["messages"][-1]["content"])
        keys = list(user)
        if "previous_attempt_rejected_for" in user:
            revision["carrying_diagnosis"] += 1
            if keys[0] == "source_excerpt" and keys.index("previous_attempt_rejected_for") > keys.index("task"):
                revision["diagnosis_last"] += 1
        elif expected:
            revision["missing_diagnosis"] += 1
    truncated = connection.execute(
        "SELECT COUNT(*) FROM attempts WHERE status = 'accept' AND ("
        "candidate_json LIKE '%\"context_truncated\":true%' OR candidate_json LIKE '%\"context_truncated\": true%')"
    ).fetchone()[0]

    metrics = {}
    for path in [run / "report.json", *sorted(run.glob("report.shard-*.json"))]:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            generation = (data.get("metrics") or {}).get("generation") or {}
            metrics[path.name] = {
                "status": data.get("status"),
                "requests_per_minute": generation.get("requests_per_minute"),
                "tokens_per_second": generation.get("tokens_per_second"),
                "duration_seconds": generation.get("duration_seconds"),
                "model_startup_seconds": generation.get("model_startup_seconds"),
                "gpu": generation.get("gpu"),
            }
    engines = _metadata(connection, "engine")
    detail = {
        "slots": status,
        "exhausted": exhausted,
        "accepted_first_attempt": first_try,
        "accepted_after_retry": retried_accepts,
        "retries": retries,
        "revision_feedback": revision,
        "accepted_with_truncated_context": truncated,
        "reports": metrics,
        "engines": {key: value.get("engine") for key, value in engines.items()},
        "engine_warnings": {key: value.get("warnings") for key, value in engines.items() if value.get("warnings")},
    }
    derived_everywhere = all(value.get("derived") for value in engines.values()) if engines else False
    revision_ok = (
        revision["missing_diagnosis"] == 0 and revision["diagnosis_last"] == revision["carrying_diagnosis"]
    )
    passed = bool(status) and derived_everywhere and revision_ok and status.get("accepted", 0) > 0
    return passed, detail


def hardware(path: Path, expected: int) -> tuple[bool, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    gpus = data.get("gpus") or []
    deployment = data.get("deployment") or {}
    detail = {
        "gpu_count": len(gpus),
        "expected": expected,
        "names": sorted({gpu.get("name") for gpu in gpus}),
        "interconnect": data.get("interconnect"),
        "replicas": deployment.get("replicas"),
        "gpus_per_replica": deployment.get("gpus_per_replica"),
        "engine": data.get("engine"),
        "error": data.get("error"),
    }
    return len(gpus) == expected and not data.get("error"), detail


def throughput(batch1: Path, derived: Path) -> tuple[bool, dict]:
    """The claim the redesign rests on: the derived batch beats batch 1."""
    def load(run: Path) -> dict:
        _passed, detail = summary(run)
        report = next(iter(detail["reports"].values()), {})
        return {
            "requests_per_minute": report.get("requests_per_minute"),
            "tokens_per_second": report.get("tokens_per_second"),
            "gpu_utilization": (report.get("gpu") or {}).get("average_utilization_percent"),
            "max_num_seqs": next(iter(detail["engines"].values()), {}).get("max_num_seqs"),
            "accepted": detail["slots"].get("accepted", 0),
        }

    a, b = load(batch1), load(derived)
    speedup = None
    if a["requests_per_minute"] and b["requests_per_minute"]:
        speedup = round(b["requests_per_minute"] / a["requests_per_minute"], 2)
    return bool(speedup and speedup > 1.5), {"batch1": a, "derived": b, "speedup": speedup}


# Labelled tasks get a required answer per slot; choice tasks a shuffle. Rounds
# 3-4 found 100% "Implicação" and 100% "perguntas e respostas" without them.
# semantic_similarity picks its own level (task_contracts.BALANCED_ANSWER_TASKS)
# and is listed here so a collapse of that free choice still shows.
LABELLED_TASKS = (
    "binary_qa_exact",
    "textual_entailment",
    "semantic_similarity",
    "fact_verification_exact",
    "sentiment_exact",
    "intent_classification",
)
CHOICE_TASKS = ("multiple_choice_exact", "causal_multiple_choice", "brazilian_cultural_choice")
# One answer above this share of a task's accepted examples is a collapse.
COLLAPSE_SHARE = 0.7
COLLAPSE_MIN_EXAMPLES = 6


def balance(run: Path) -> tuple[bool, dict]:
    """Do accepted labelled and choice examples spread over their answers?

    Also reports, per required answer, how its slots ended: a target the
    generator cannot meet shows up as skipped or unresolved, and the accepted
    distribution then drifts back toward the easy labels.
    """
    connection = _db(run)
    tasks = (*LABELLED_TASKS, *CHOICE_TASKS)
    placeholders = ",".join("?" * len(tasks))
    accepted: dict[str, dict[str, int]] = {}
    for row in connection.execute(
        f"SELECT task, accepted_candidate FROM slots WHERE status = 'accepted' AND task IN ({placeholders})",
        tasks,
    ):
        output = json.loads(row["accepted_candidate"])["output"]
        bucket = accepted.setdefault(row["task"], {})
        bucket[output] = bucket.get(output, 0) + 1

    # The required answer travels in each attempt's request; the slot's latest
    # attempt says what it was asked for.
    outcomes: dict[str, dict[str, dict[str, int]]] = {}
    labelled = ",".join("?" * len(LABELLED_TASKS))
    for row in connection.execute(
        "SELECT s.task, s.status, a.request_json FROM slots s JOIN attempts a ON a.slot_id = s.id "
        f"WHERE s.task IN ({labelled}) AND a.request_json IS NOT NULL "
        "AND a.attempt_no = (SELECT MAX(attempt_no) FROM attempts WHERE slot_id = s.id)",
        LABELLED_TASKS,
    ):
        try:
            user = json.loads(json.loads(row["request_json"])["messages"][-1]["content"])
        except (KeyError, TypeError, json.JSONDecodeError):
            continue
        target = user.get("required_answer")
        if target is None:
            continue
        status = row["status"] if row["status"] in ("accepted", "skipped") else "unresolved"
        per_task = outcomes.setdefault(row["task"], {})
        per_target = per_task.setdefault(str(target), {"accepted": 0, "skipped": 0, "unresolved": 0})
        per_target[status] += 1

    collapsed = {}
    for task, counts in accepted.items():
        total = sum(counts.values())
        if total >= COLLAPSE_MIN_EXAMPLES and max(counts.values()) / total > COLLAPSE_SHARE:
            collapsed[task] = counts
    detail = {
        "accepted": {task: dict(sorted(counts.items())) for task, counts in sorted(accepted.items())},
        "by_required_answer": outcomes,
        "collapsed": collapsed,
        "required_answers_seen": bool(outcomes),
    }
    return bool(accepted) and bool(outcomes) and not collapsed, detail


def agreement_report(path: Path, extra: list[str]) -> tuple[bool, dict]:
    """A judge-agreement report is usable with enough overlap and no flat judge.

    Agreement with a judge that gives nearly everything the same score is not a
    measurement (rounds 3 and 4). The report itself is returned either way, so
    a failure still records why.
    """
    try:
        detail = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        detail = {}
    for item in extra:
        key, _, value = item.partition("=")
        detail[key] = int(value) if value.lstrip("-").isdigit() else value
    flat = [warning for warning in detail.get("warnings", []) if "barely varies" in warning]
    return detail.get("compared", 0) >= 100 and not flat, detail


# Rounds 5-7, before slots were pointed at different stretches of their
# document (tasks.focus_anchors): the reference the coverage check compares to.
COVERAGE_BASELINE = {"repeated_share": 0.47, "first_half_share": 0.65}


def coverage(run: Path) -> tuple[bool, dict]:
    """How much accepted examples of one document repeat each other's citations.

    An example "repeats" when one of its evidence spans overlaps a span another
    accepted example of the same document cited before it. Reported, not
    judged: there is no right number, only a direction.
    """
    lengths: dict[tuple[str, str], int] = {}
    for path in sorted((run / "corpus-selected").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            document = json.loads(line)
            for section in document.get("sections") or [{"id": "0", "text": document.get("text", "")}]:
                lengths[(document["id"], str(section["id"]))] = len(section.get("text") or "")
    connection = _db(run)
    by_document: dict[str, list[dict]] = {}
    for row in connection.execute("SELECT accepted_candidate FROM slots WHERE status = 'accepted' ORDER BY ordinal"):
        candidate = json.loads(row["accepted_candidate"])
        by_document.setdefault(candidate["document_id"], []).append(candidate)
    examples = repeated = 0
    positions: list[float] = []
    for document_id, candidates in by_document.items():
        cited: list[tuple[str, int, int]] = []
        for candidate in candidates:
            spans = [(str(item["section_id"]), int(item["start"]), int(item["end"])) for item in candidate["evidence"]]
            examples += 1
            repeated += any(
                section == other_section and start < other_end and other_start < end
                for section, start, end in spans
                for other_section, other_start, other_end in cited
            )
            cited.extend(spans)
            for section, start, _end in spans:
                length = lengths.get((document_id, section))
                if length:
                    positions.append(start / length)
    detail = {
        "examples": examples,
        "repeated_share": round(repeated / examples, 3) if examples else None,
        "first_half_share": round(sum(1 for value in positions if value < 0.5) / len(positions), 3) if positions else None,
        "first_fifth_share": round(sum(1 for value in positions if value < 0.2) / len(positions), 3) if positions else None,
        "baseline": COVERAGE_BASELINE,
    }
    return bool(examples), detail


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    command, *args = sys.argv[1:]
    if command == "integrity":
        passed, detail = integrity(Path(args[0]), int(args[1]))
    elif command == "summary":
        passed, detail = summary(Path(args[0]))
    elif command == "hardware":
        passed, detail = hardware(Path(args[0]), int(args[1]))
    elif command == "throughput":
        passed, detail = throughput(Path(args[0]), Path(args[1]))
    elif command == "balance":
        passed, detail = balance(Path(args[0]))
    elif command == "coverage":
        passed, detail = coverage(Path(args[0]))
    elif command == "agreement":
        extra = args[args.index("--extra") + 1 :] if "--extra" in args else []
        passed, detail = agreement_report(Path(args[0]), extra)
    else:
        print(f"unknown check {command!r}", file=sys.stderr)
        return 2
    print(json.dumps(detail, ensure_ascii=False, default=str))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
