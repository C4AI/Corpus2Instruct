"""Deterministic sample of one source of the CPT release, as JSONL for `plan`.

Reads only doc_id and n_chars of every part to choose, then the text of the
chosen rows, so a 288-file source costs one metadata pass. Standard library and
pyarrow only (both in the CPU image).

    python3 validation/sample_release.py --kept /kept --source bdtd \
        --count 40 --seed 42 --output /out/bdtd-40.jsonl
    python3 validation/sample_release.py --kept /kept --source wikipedia_ptbr_2026 \
        --count 200 --min-chars 2000 --seed 42 --output /out/wiki-200.jsonl

Prints a JSON summary: rows in the source, rows passing --min-chars, and the
length percentiles of the sample, so a run can be read against its corpus.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random

import pyarrow.parquet as pq

KEEP = ("doc_id", "text", "url", "source_dataset", "n_chars", "n_tokens", "content_date")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kept", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--min-chars", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.kept, f"source={args.source}", "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet for source={args.source} under {args.kept}")

    total = 0
    eligible: list[tuple[str, int, int]] = []
    for file_index, path in enumerate(files):
        table = pq.read_table(path, columns=["n_chars"])
        for row, n_chars in enumerate(table.column("n_chars").to_pylist()):
            total += 1
            if (n_chars or 0) >= args.min_chars:
                eligible.append((path, row, n_chars or 0))
    if len(eligible) < args.count:
        raise SystemExit(f"only {len(eligible)} rows pass --min-chars {args.min_chars}")

    chosen = random.Random(args.seed).sample(eligible, args.count)
    by_file: dict[str, list[int]] = {}
    for path, row, _ in chosen:
        by_file.setdefault(path, []).append(row)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    lengths = []
    with open(args.output, "w", encoding="utf-8") as handle:
        for path in sorted(by_file):
            table = pq.read_table(path, columns=list(KEEP)).take(sorted(by_file[path]))
            for record in table.to_pylist():
                record["id"] = record.pop("doc_id")
                if record.get("content_date") is not None:
                    record["content_date"] = record["content_date"].isoformat()
                lengths.append(len(record["text"]))
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    lengths.sort()

    def pct(q: float) -> int:
        return lengths[min(len(lengths) - 1, int(q * len(lengths)))]

    print(json.dumps({
        "source": args.source,
        "rows_in_source": total,
        "rows_passing_min_chars": len(eligible),
        "min_chars": args.min_chars,
        "sampled": len(lengths),
        "seed": args.seed,
        "chars_p10_p50_p90_max": [pct(0.1), pct(0.5), pct(0.9), lengths[-1]],
        "output": args.output,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
