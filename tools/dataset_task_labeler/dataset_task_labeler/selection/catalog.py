"""Per-input catalog of the train split.

Every classifier input (a deduplicated train row) is described by its first
occurrence: source, rewrite style, Carolina genre and provenance, length and a
hash of the raw text. Later selection stages read only this catalog.
"""

from __future__ import annotations

import collections
import hashlib
import json
import multiprocessing
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dataset_task_labeler.config import LabelerConfig
from dataset_task_labeler.selection import SELECTION_DIR
from dataset_task_labeler.source import source_root
from dataset_task_labeler.state import RunState


CATALOG_FILE = "catalog.parquet"
CATALOG_SUMMARY = "catalog.json"
TEXT_HASH_BYTES = 16

_URL = re.compile(r"https?://[^\s<>\"'\\]+")
_TEI_TITLE = re.compile(r"<title>(.*?)</title>", re.S)
_IGNORED_HOSTS = frozenset({"www.tei-c.org", "tei-c.org", "creativecommons.org", "www.creativecommons.org"})

CATALOG_SCHEMA = pa.schema(
    [
        ("input_id", pa.int64()),
        ("shard_id", pa.int32()),
        ("row", pa.int32()),
        ("n_rows", pa.int32()),
        ("source", pa.string()),
        ("style", pa.string()),
        ("genre", pa.string()),
        ("target", pa.string()),
        ("url", pa.string()),
        ("host", pa.string()),
        ("publication", pa.string()),
        ("chars", pa.int64()),
        ("text_sha", pa.binary(TEXT_HASH_BYTES)),
    ]
)


@dataclass(frozen=True)
class CatalogColumns:
    """Dataset columns the catalog reads; a column the dataset lacks is recorded as null."""

    text: str = "text"
    source: str = "__source__"
    style: str = "prompt_id"
    genre: str = "__domain__"
    target: str = "__target__"
    meta: str = "meta"


def text_hash(text: str) -> bytes:
    """Leading bytes of the SHA-256 of the exact text (collisions are negligible at 16 bytes)."""

    return hashlib.sha256(text.encode("utf-8")).digest()[:TEXT_HASH_BYTES]


def provenance(meta: str | None) -> tuple[str | None, str | None, str | None]:
    """Source URL, its host and the publication named in a TEI header, if any.

    Carolina headers list the schema and license URLs before the document's
    own source; the second ``<title>`` names the publication when there is one.
    """

    if not meta:
        return None, None, None
    url = next((found for found in _URL.findall(meta) if urlsplit(found).hostname not in _IGNORED_HOSTS), None)
    host = urlsplit(url).hostname if url else None
    titles = [title.strip() for title in _TEI_TITLE.findall(meta)]
    publication = titles[1] if len(titles) > 1 and titles[1] else None
    return url, host, publication


def _blank(value: Any) -> Any:
    return value if value not in ("", None) else None


def _scan(job: tuple[str, int, list[int], list[int], list[int], CatalogColumns]) -> pa.Table:
    path, shard_id, rows, input_ids, counts, columns = job
    available = set(pq.ParquetFile(path).schema_arrow.names)
    names = [name for name in (columns.text, columns.source, columns.style, columns.genre, columns.target, columns.meta) if name in available]
    table = pq.read_table(path, columns=names).take(pa.array(rows, pa.int64()))

    def values(name: str) -> list[Any]:
        return table[name].to_pylist() if name in available else [None] * len(rows)

    texts, sources, styles = values(columns.text), values(columns.source), values(columns.style)
    genres, targets, metas = values(columns.genre), values(columns.target), values(columns.meta)
    urls, hosts, publications, hashes, chars = [], [], [], [], []
    for text, meta in zip(texts, metas, strict=True):
        url, host, publication = provenance(meta)
        urls.append(url)
        hosts.append(host)
        publications.append(publication)
        text = text or ""
        hashes.append(text_hash(text))
        chars.append(len(text))
    return pa.table(
        {
            "input_id": input_ids,
            "shard_id": [shard_id] * len(rows),
            "row": rows,
            "n_rows": counts,
            "source": [_blank(value) for value in sources],
            "style": [_blank(value) for value in styles],
            "genre": [_blank(value) for value in genres],
            "target": [_blank(value) for value in targets],
            "url": urls,
            "host": hosts,
            "publication": publications,
            "chars": chars,
            "text_sha": hashes,
        },
        schema=CATALOG_SCHEMA,
    )


def catalog_path(work_dir: Path) -> Path:
    return work_dir / SELECTION_DIR / CATALOG_FILE


def write_table(table: pa.Table, path: Path) -> None:
    """Write a Parquet file atomically (readers never see a partial file)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    pq.write_table(table, partial, compression="zstd")
    os.replace(partial, path)


def write_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(partial, path)


def build_catalog(
    work_dir: Path,
    config: LabelerConfig,
    *,
    workers: int = 16,
    columns: CatalogColumns | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Describe every train input from its first occurrence and write ``catalog.parquet``."""

    columns = columns or CatalogColumns()
    root = source_root(config.dataset, work_dir)
    with RunState.open(work_dir, read_only=True) as state:
        shards = {shard.shard_id: shard for shard in state.shards("train")}
        if not shards or state.max_input_id() == 0:
            raise RuntimeError("the train split is not scanned yet; run `pilot` or `run` once first")
        firsts: dict[int, tuple[list[int], list[int], list[int]]] = collections.defaultdict(lambda: ([], [], []))
        for input_id, shard_id, row, n_rows in state.connection.execute(
            "SELECT input_id, first_shard, first_row, n_rows FROM inputs ORDER BY first_shard, first_row"
        ):
            rows, ids, counts = firsts[int(shard_id)]
            rows.append(int(row))
            ids.append(int(input_id))
            counts.append(int(n_rows))
    unknown = sorted(set(firsts) - set(shards))
    if unknown:
        raise RuntimeError(f"inputs reference shards that are not registered: {unknown[:5]}")
    jobs = [(str(shards[shard_id].local_path(root)), shard_id, *firsts[shard_id], columns) for shard_id in sorted(firsts)]
    started = time.monotonic()
    tables = []
    context = multiprocessing.get_context("spawn")
    with context.Pool(max(1, min(workers, len(jobs)))) as pool:
        for done, table in enumerate(pool.imap_unordered(_scan, jobs), 1):
            tables.append(table)
            if done == len(jobs) or done % 8 == 0:
                log(f"catálogo: {done}/{len(jobs)} shards ({time.monotonic() - started:.0f} s)")
    catalog = pa.concat_tables(tables).sort_by("input_id")
    write_table(catalog, catalog_path(work_dir))
    summary = summarize_catalog(catalog)
    summary.update(dataset_revision=config.dataset.revision, created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_json(summary, work_dir / SELECTION_DIR / CATALOG_SUMMARY)
    return summary


def _counts(values: list[Any], limit: int | None = None) -> dict[str, int]:
    counter = collections.Counter("—" if value is None else str(value) for value in values)
    return dict(counter.most_common(limit))


def summarize_catalog(catalog: pa.Table) -> dict[str, Any]:
    sources = catalog["source"].to_pylist()
    by_source: dict[str, dict[str, Any]] = {}
    for source in sorted({value for value in sources if value is not None}):
        part = catalog.filter(pc.equal(catalog["source"], source))
        by_source[source] = {
            "inputs": part.num_rows,
            "rows": int(pc.sum(part["n_rows"]).as_py() or 0),
            "chars": int(pc.sum(part["chars"]).as_py() or 0),
            "styles": _counts(part["style"].to_pylist(), 12),
            "genres": _counts(part["genre"].to_pylist(), 12),
            "hosts": _counts(part["host"].to_pylist(), 12),
        }
    return {"inputs": catalog.num_rows, "rows": int(pc.sum(catalog["n_rows"]).as_py() or 0), "sources": by_source}
