"""Judge sensitivity probe for the validation battery. Standard library only.

Two judges agreeing over accepted examples says little: those examples already
passed the contract, nearly all of them are good, and both judges crowd at the
top of the scale (round 4: correlation -0.03 with 93% within one point). The
probe asks the question that matters instead: made worse in one known way, does
an example lose points on that criterion?

    python3 validation/probe.py make RUN_DIR OUT_ROOT [--sample N]
    python3 validation/probe.py compare RUN_DIR OUT_ROOT --judge JUDGE [--suffix S]
    python3 validation/probe.py dump OUT_ROOT > scores.jsonl
    python3 validation/probe.py verdict COMPARE_JSON [--min 0.7]

`make` writes OUT_ROOT/probe-<kind>/, one run directory per perturbation, with
only perturbed copies of a deterministic sample of accepted examples, under
their original ids. Score each with the judge under test; `compare` then reads
that judge's scores for the originals from RUN_DIR and for the copies from
OUT_ROOT/probe-<kind><suffix>/, and prints one JSON object.

Each perturbation aims at one criterion (after the blind-spot study of
evaluator LLMs, Doddapaneni et al., EMNLP 2024):

  accents    diacritics stripped from instruction, input and output   qualidade_linguistica
  swap       answer taken from another document, same task             fundamentacao
  crosstask  answer taken from another task, same document             fidelidade_a_tarefa
  hidden     instruction made to lean on a table the reader never sees autossuficiencia

The verdict is the mean detection over swap, crosstask and hidden. accents is
reported, not counted (see VERDICT_PROBES).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import unicodedata
from pathlib import Path


# Probes a judge is expected to catch decide T14. Stripped accents are reported
# but do not count: no judge caught them (rounds 5-7: Mistral 12-13%, mR3
# 42-47%), and averaging them in left the second judge flipping between pass and
# fail at the threshold (0.699, 0.713, 0.688) on three identical rounds.
# Spelling is checked by the contract instead (corrupted_source_text).
VERDICT_PROBES = ("swap", "crosstask", "hidden")
INFORMATIVE_PROBES = ("accents",)
MIN_DETECTION = 0.7

TARGET = {
    "accents": "qualidade_linguistica",
    "swap": "fundamentacao",
    "crosstask": "fidelidade_a_tarefa",
    "hidden": "autossuficiencia",
}
# Answers that are labels: trading them between items proves nothing.
LABEL_TASKS = {
    "multiple_choice_exact",
    "binary_qa_exact",
    "textual_entailment",
    "semantic_similarity",
    "causal_multiple_choice",
    "brazilian_cultural_choice",
    "fact_verification_exact",
    "sentiment_exact",
    "intent_classification",
}
HIDDEN_PREFIX = "Com base na Tabela 2 e na figura apresentada no texto, "
# Files a scoring pass reads besides run.db.
RUN_FILES = ("config.resolved.json", "plan.json", "manifest.json", "corpus-index.jsonl")
SCORE_MIN = 1


def _rank(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def _strip_accents(text: str) -> str:
    return "".join(
        character
        for character in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(character)
    )


def _norm(text: str) -> str:
    return " ".join(_strip_accents(text).casefold().split())


def _perturbed(candidate: dict, kind: str, **fields: str) -> dict:
    copy = json.loads(json.dumps(candidate))
    copy.update(fields)
    user = copy["instruction"] if not copy.get("input") else f"{copy['instruction']}\n\nEntrada:\n{copy['input']}"
    for message in copy.get("messages") or []:
        if message.get("role") == "user":
            message["content"] = user
        elif message.get("role") == "assistant":
            message["content"] = copy["output"]
    copy.setdefault("metadata", {})["probe"] = kind
    return copy


def _accents(candidate: dict, _pool: list[dict]) -> dict | None:
    fields = {key: _strip_accents(candidate.get(key) or "") for key in ("instruction", "input", "output")}
    changed = sum(
        sum(1 for a, b in zip(candidate.get(key) or "", value) if a != b) for key, value in fields.items()
    )
    return _perturbed(candidate, "accents", **fields) if changed >= 3 else None


def _partner(candidate: dict, pool: list[dict], kind: str, same_document: bool) -> dict | None:
    if candidate["task"] in LABEL_TASKS:
        return None
    options = [
        other
        for other in pool
        if other["task"] not in LABEL_TASKS
        and other["id"] != candidate["id"]
        and (other["document_id"] == candidate["document_id"]) == same_document
        and (other["task"] != candidate["task"]) == same_document
        and _norm(other["output"]) != _norm(candidate["output"])
    ]
    if not options:
        return None
    return min(options, key=lambda other: _rank(kind, candidate["id"], other["id"]))


def _swap(candidate: dict, pool: list[dict]) -> dict | None:
    partner = _partner(candidate, pool, "swap", same_document=False)
    return _perturbed(candidate, "swap", output=partner["output"]) if partner else None


def _crosstask(candidate: dict, pool: list[dict]) -> dict | None:
    partner = _partner(candidate, pool, "crosstask", same_document=True)
    return _perturbed(candidate, "crosstask", output=partner["output"]) if partner else None


def _hidden(candidate: dict, _pool: list[dict]) -> dict | None:
    instruction = candidate.get("instruction") or ""
    if not instruction or instruction.startswith(HIDDEN_PREFIX):
        return None
    lowered = instruction[:1].lower() + instruction[1:]
    return _perturbed(candidate, "hidden", instruction=HIDDEN_PREFIX + lowered)


PERTURB = {"accents": _accents, "swap": _swap, "crosstask": _crosstask, "hidden": _hidden}


def make(run: Path, out: Path, sample: int) -> dict:
    source = sqlite3.connect(f"file:{run / 'run.db'}?mode=ro", uri=True)
    source.row_factory = sqlite3.Row
    pool = [
        json.loads(row["accepted_candidate"])
        for row in source.execute(
            "SELECT accepted_candidate FROM slots WHERE status = 'accepted' ORDER BY ordinal"
        )
    ]
    made: dict[str, int] = {}
    for kind, perturb in PERTURB.items():
        chosen = []
        for candidate in sorted(pool, key=lambda item: _rank(kind, item["id"])):
            changed = perturb(candidate, pool)
            if changed is not None:
                chosen.append(changed)
            if len(chosen) >= sample:
                break
        target = out / f"probe-{kind}"
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for name in RUN_FILES:
            if (run / name).exists():
                shutil.copy2(run / name, target / name)
        if (run / "corpus-selected").is_dir():
            shutil.copytree(run / "corpus-selected", target / "corpus-selected")
        copy = sqlite3.connect(target / "run.db")
        source.backup(copy)
        # Only the perturbed copies are accepted here, and nobody has scored them.
        copy.execute("DELETE FROM quality_scores")
        copy.execute("UPDATE slots SET status = 'pending', accepted_candidate = NULL WHERE status = 'accepted'")
        copy.executemany(
            "UPDATE slots SET status = 'accepted', accepted_candidate = ? WHERE id = ?",
            [(json.dumps(item, ensure_ascii=False), item["slot_id"]) for item in chosen],
        )
        copy.commit()
        copy.close()
        made[kind] = len(chosen)
    source.close()
    return {"made": made, "sample": sample}


def _scores(db: Path, judge: str) -> dict[str, tuple[str, dict[str, int]]]:
    connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = connection.execute(
        "SELECT candidate_id, rubric_version, scores_json FROM quality_scores WHERE judge = ?", (judge,)
    ).fetchall()
    connection.close()
    return {candidate: (version, json.loads(scores)) for candidate, version, scores in rows}


def compare(run: Path, out: Path, judge: str, suffix: str) -> dict:
    original = _scores(run / "run.db", judge)
    probes: dict[str, dict] = {}
    for kind, criterion in TARGET.items():
        db = out / f"probe-{kind}{suffix}" / "run.db"
        if not db.exists():
            continue
        drops: list[int] = []
        others: list[float] = []
        floor = 0
        for candidate, (version, perturbed) in _scores(db, judge).items():
            before = original.get(candidate)
            if before is None or before[0] != version:
                continue
            base = before[1]
            if base.get(criterion, SCORE_MIN) <= SCORE_MIN:
                # Already at the bottom of the scale: there is no drop to detect.
                floor += 1
                continue
            drops.append(base[criterion] - perturbed[criterion])
            rest = [base[key] - perturbed[key] for key in base if key != criterion and key in perturbed]
            if rest:
                others.append(sum(rest) / len(rest))
        compared = len(drops)
        detected = sum(1 for value in drops if value > 0)
        probes[kind] = {
            "criterion": criterion,
            "compared": compared,
            "detected": detected,
            "detection_rate": round(detected / compared, 4) if compared else None,
            "mean_drop": round(sum(drops) / compared, 3) if compared else None,
            # A judge that lowers every criterion alike is scoring an impression.
            "mean_drop_other_criteria": round(sum(others) / len(others), 3) if others else None,
            "already_at_floor": floor,
        }
    rates = [item["detection_rate"] for item in probes.values() if item["detection_rate"] is not None]
    return {
        "judge": judge,
        "probes": probes,
        "verdict_probes": list(VERDICT_PROBES),
        "informative_probes": list(INFORMATIVE_PROBES),
        "verdict_detection_rate": verdict_rate(probes),
        "mean_detection_rate": round(sum(rates) / len(rates), 4) if rates else None,
    }


def verdict_rate(probes: dict) -> float | None:
    """Mean detection over the probes that decide the verdict."""
    rates = [
        probes[kind]["detection_rate"]
        for kind in VERDICT_PROBES
        if kind in probes and probes[kind].get("detection_rate") is not None
    ]
    return round(sum(rates) / len(rates), 4) if rates else None


def verdict(detail: dict, minimum: float = MIN_DETECTION) -> str:
    """pass, fail or skip. Works on records written before verdict_probes existed."""
    rate = verdict_rate(detail.get("probes") or {})
    if rate is None:
        return "skip"
    return "pass" if rate >= minimum else "fail"


def dump(out: Path) -> int:
    """Every probe score as JSON lines: small, unlike the probe run copies."""
    written = 0
    for run in sorted(out.glob("probe-*")):
        connection = sqlite3.connect(f"file:{run / 'run.db'}?mode=ro", uri=True)
        for candidate, judge, scores in connection.execute(
            "SELECT candidate_id, judge, scores_json FROM quality_scores ORDER BY candidate_id, judge"
        ):
            print(json.dumps(
                {"probe": run.name, "candidate_id": candidate, "judge": judge, "scores": json.loads(scores)},
                ensure_ascii=False,
            ))
            written += 1
        connection.close()
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    make_parser = sub.add_parser("make")
    make_parser.add_argument("run", type=Path)
    make_parser.add_argument("out", type=Path)
    make_parser.add_argument("--sample", type=int, default=60)
    compare_parser = sub.add_parser("compare")
    compare_parser.add_argument("run", type=Path)
    compare_parser.add_argument("out", type=Path)
    compare_parser.add_argument("--judge", required=True)
    compare_parser.add_argument("--suffix", default="")
    dump_parser = sub.add_parser("dump")
    dump_parser.add_argument("out", type=Path)
    verdict_parser = sub.add_parser("verdict")
    verdict_parser.add_argument("detail", help="compare output, as JSON text or a file holding it")
    verdict_parser.add_argument("--min", type=float, default=MIN_DETECTION)
    args = parser.parse_args()
    if args.command == "verdict":
        source = Path(args.detail)
        text = source.read_text(encoding="utf-8") if source.is_file() else args.detail
        try:
            detail = json.loads(text)
        except json.JSONDecodeError:
            detail = {}
        print(verdict(detail, args.min))
        return 0
    if args.command == "dump":
        return 0 if dump(args.out) else 1
    if args.command == "make":
        result = make(args.run, args.out, args.sample)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if all(result["made"].values()) else 1
    result = compare(args.run, args.out, args.judge, args.suffix)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["mean_detection_rate"] is not None else 1


if __name__ == "__main__":
    sys.exit(main())
