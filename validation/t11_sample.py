"""T11 review sample: scored examples for a human to read. Standard library only.

    python3 validation/t11_sample.py RUN_DIR OUT_STEM [--size 30]

Writes OUT_STEM.jsonl and OUT_STEM.md. The first sample took the first 30
examples in plan order: 4 of 28 documents, with the same fact three times.
This one deals examples round-robin over documents in a stable shuffled
order, one task per document per round, so the reader sees the spread of the
run. Only examples scored by at least two judges are eligible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path


CRITERIA_ORDER = (
    "fundamentacao",
    "autossuficiencia",
    "respondivel_sem_fonte",
    "qualidade_linguistica",
    "nao_trivialidade",
    "fidelidade_a_tarefa",
)
SHORT = {
    "fundamentacao": "fund",
    "autossuficiencia": "auto",
    "respondivel_sem_fonte": "resp",
    "qualidade_linguistica": "ling",
    "nao_trivialidade": "trivial",
    "fidelidade_a_tarefa": "fiel",
}


def _rank(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def _judge_name(judge: str) -> str:
    if "mR3" in judge:
        return "mR3"
    if "Mistral" in judge:
        return "Mistral"
    return judge.split("/")[-1]


def sample(run: Path, size: int) -> list[dict]:
    connection = sqlite3.connect(f"file:{run / 'run.db'}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    scores: dict[str, list[dict]] = {}
    for row in connection.execute(
        "SELECT candidate_id, judge, rubric_version, scores_json, overall, justification FROM quality_scores"
    ):
        scores.setdefault(row["candidate_id"], []).append(
            {
                "judge": row["judge"],
                "rubric_version": row["rubric_version"],
                "scores": json.loads(row["scores_json"]),
                "overall": row["overall"],
                "justification": row["justification"],
            }
        )
    by_document: dict[str, list[dict]] = {}
    for row in connection.execute("SELECT accepted_candidate FROM slots WHERE status = 'accepted'"):
        candidate = json.loads(row["accepted_candidate"])
        if len(scores.get(candidate["id"], [])) >= 2:
            by_document.setdefault(candidate["document_id"], []).append(candidate)
    connection.close()
    queues = {
        document: sorted(items, key=lambda item: _rank("t11", item["id"]))
        for document, items in by_document.items()
    }
    order = sorted(queues, key=lambda document: _rank("t11-doc", document))
    chosen: list[dict] = []
    while len(chosen) < size and any(queues.values()):
        for document in order:
            if queues[document] and len(chosen) < size:
                candidate = queues[document].pop(0)
                chosen.append(
                    {
                        "id": candidate["id"],
                        "document_id": candidate["document_id"],
                        "task": candidate["task"],
                        "instruction": candidate["instruction"],
                        "input": candidate["input"],
                        "output": candidate["output"],
                        "evidence": [item.get("quote") for item in candidate["evidence"]],
                        "judges": scores[candidate["id"]],
                    }
                )
    return chosen


def markdown(rows: list[dict]) -> str:
    criteria = [key for key in CRITERIA_ORDER if any(key in judge["scores"] for row in rows for judge in row["judges"])]
    documents = len({row["document_id"] for row in rows})
    lines = [
        "# T11 — amostra para leitura humana",
        "",
        f"{len(rows)} exemplos aceitos, de {documents} documentos, com as notas de cada juiz (1 a 5).",
        "Leia o exemplo **antes** das notas e anote se concorda com o mR3.",
        "A justificativa mostrada é a do critério mais fraco de cada juiz.",
        "",
        "Critérios: " + " · ".join(f"**{SHORT.get(key, key)}** = {key}" for key in criteria) + ".",
        "",
    ]
    for index, row in enumerate(rows, 1):
        lines += [f"## {index}. `{row['task']}` — {row['id']}", ""]
        lines += ["**Instrução**", "", "> " + row["instruction"].replace("\n", "\n> "), ""]
        if row.get("input"):
            lines += ["**Entrada**", "", "> " + row["input"].replace("\n", "\n> "), ""]
        lines += ["**Resposta**", "", "> " + row["output"].replace("\n", "\n> "), ""]
        quotes = [quote for quote in row.get("evidence") or [] if quote]
        if quotes:
            lines += ["**Evidências citadas**", ""] + [f"- “{quote}”" for quote in quotes] + [""]
        lines += [
            "| Juiz | " + " | ".join(SHORT.get(key, key) for key in criteria) + " | geral |",
            "|---" * (len(criteria) + 2) + "|",
        ]
        judges = sorted(row["judges"], key=lambda judge: _judge_name(judge["judge"]))
        for judge in judges:
            cells = " | ".join(str(judge["scores"].get(key, "")) for key in criteria)
            lines.append(f"| {_judge_name(judge['judge'])} | {cells} | **{judge['overall']:.1f}** |")
        lines.append("")
        for judge in judges:
            if judge.get("justification"):
                lines.append(f"- *{_judge_name(judge['judge'])}:* {judge['justification']}")
        lines += ["", "**Sua leitura:** concordo com o mR3? ☐ sim ☐ não — observação:", "", "---", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("out_stem", type=Path)
    parser.add_argument("--size", type=int, default=30)
    args = parser.parse_args()
    rows = sample(args.run, args.size)
    with open(f"{args.out_stem}.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(f"{args.out_stem}.md").write_text(markdown(rows), encoding="utf-8")
    print(json.dumps({"examples": len(rows), "documents": len({row["document_id"] for row in rows})}))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
