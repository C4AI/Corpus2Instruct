"""Build a small, real validation corpus from nemo-extractor output.

GPU validation should run on the documents production will see, not on a toy:
long theses exercise the context window, short articles exercise throughput.
This samples both from consolidated extraction directories and writes a JSONL
the planner reads directly.

    python validation/build_corpus.py \
        --source DIR:MIN_CHARS:MAX_CHARS:COUNT [--source ...] \
        --output runs/validation-corpus.jsonl

Each DIR is a consolidated extraction (dataset_final.jsonl, txt/, json/).
Selection is deterministic: the same inputs always give the same corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


SECTION_TARGET_CHARS = 4_000
MIN_ALPHA_RATIO = 0.6


def _sections(text: str) -> list[dict[str, str]]:
    """Group paragraphs into sections near SECTION_TARGET_CHARS.

    Evidence spans point into a section. One section per thesis would make every
    quote an offset into 300 thousand characters.
    """
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    sections: list[dict[str, str]] = []
    buffer: list[str] = []
    size = 0
    for paragraph in paragraphs:
        buffer.append(paragraph)
        size += len(paragraph)
        if size >= SECTION_TARGET_CHARS:
            sections.append({"id": str(len(sections)), "text": "\n\n".join(buffer)})
            buffer, size = [], 0
    if buffer:
        sections.append({"id": str(len(sections)), "text": "\n\n".join(buffer)})
    return sections


def _looks_like_text(text: str) -> bool:
    sample = text[:20_000]
    if not sample:
        return False
    alpha = sum(1 for character in sample if character.isalpha())
    return alpha / len(sample) >= MIN_ALPHA_RATIO


def _title(sidecar: dict, text: str) -> str:
    title = str(sidecar.get("title") or "").strip()
    if title:
        return title
    for line in text.splitlines():
        line = line.strip()
        if len(line) > 20:
            return line[:160]
    return "(sem titulo)"


def _pick(directory: Path, low: int, high: int, count: int) -> list[dict]:
    manifest = directory / "dataset_final.jsonl"
    candidates = []
    with manifest.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("status") != "ok":
                continue
            if not low <= int(row.get("char_count") or 0) <= high:
                continue
            candidates.append(row)
    # Hash order: deterministic, and not biased by the manifest's own ordering.
    candidates.sort(key=lambda row: hashlib.sha256(str(row["id"]).encode()).hexdigest())

    picked = []
    for row in candidates:
        text_path = directory / "txt" / f"{row['id']}.txt"
        sidecar_path = directory / "json" / f"{row['id']}.json"
        try:
            text = text_path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        sidecar = {}
        if sidecar_path.exists():
            try:
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                sidecar = {}
        if sidecar.get("lang") not in (None, "", "pt"):
            continue
        if not _looks_like_text(text):
            continue
        picked.append(
            {
                "id": str(row["id"]),
                "title": _title(sidecar, text),
                "text": text,
                "sections": _sections(text),
                "license": "desconhecida",
                "source": str(row.get("source") or directory.name),
                # Unmapped fields land in document metadata, which is what the
                # planner's selection filters can see: metadata.collection.
                "collection": str(row.get("source") or directory.name),
                "char_count": len(text),
            }
        )
        if len(picked) >= count:
            break
    return picked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", action="append", required=True, help="DIR:MIN_CHARS:MAX_CHARS:COUNT")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    documents = []
    for spec in args.source:
        try:
            directory, low, high, count = spec.rsplit(":", 3)
        except ValueError:
            parser.error(f"--source must be DIR:MIN_CHARS:MAX_CHARS:COUNT, got {spec!r}")
        picked = _pick(Path(directory), int(low), int(high), int(count))
        if len(picked) < int(count):
            print(f"warning: {directory} yielded {len(picked)} of {count} documents", file=sys.stderr)
        documents.extend(picked)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document, ensure_ascii=False) + "\n")

    chars = [len(item["text"]) for item in documents]
    print(f"{len(documents)} documents -> {args.output}")
    if chars:
        print(f"characters: min {min(chars):,} | max {max(chars):,} | total {sum(chars):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
