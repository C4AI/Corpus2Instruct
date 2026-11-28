"""Families: inputs that are versions of one article, so selection treats them as one topic.

A Wikipedia rewrite joins its article's family through the upstream link.
Every other input (an original Wikipedia article, a Carolina document, a
rewrite without a link) starts as a family of its own; near-duplicates across
sources are merged later, by semantic similarity.
"""

from __future__ import annotations

import collections
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dataset_task_labeler.selection import SELECTION_DIR
from dataset_task_labeler.selection.catalog import catalog_path, write_json, write_table
from dataset_task_labeler.selection.upstream import links_path


FAMILIES_FILE = "families.parquet"
FAMILIES_SUMMARY = "families.json"

FAMILY_SCHEMA = pa.schema(
    [
        ("input_id", pa.int64()),
        ("family_id", pa.int64()),
        ("family_key", pa.string()),
        ("family_size", pa.int32()),
    ]
)


def families_path(work_dir: Path) -> Path:
    return work_dir / SELECTION_DIR / FAMILIES_FILE


def family_keys(input_ids: list[int], links: dict[int, str]) -> list[str]:
    return [f"article:{links[input_id]}" if input_id in links else f"input:{input_id}" for input_id in input_ids]


def repeated_picks(sizes: np.ndarray, fraction: float) -> float:
    """Expected inputs a uniform sample takes from families it already sampled.

    A family of ``n`` members contributes ``n·f − (1 − (1 − f)ⁿ)``: its
    expected picks minus the chance it is picked at all.
    """

    sizes = sizes.astype(float)
    return float(np.sum(sizes * fraction - (1.0 - np.power(1.0 - fraction, sizes))))


def build_families(work_dir: Path, *, sample_sizes: tuple[int, ...] = (217_000, 300_000), log: Callable[[str], None] = print) -> dict[str, Any]:
    catalog = pq.read_table(catalog_path(work_dir), columns=["input_id", "source", "style"])
    input_ids = catalog["input_id"].to_pylist()
    link_table = pq.read_table(links_path(work_dir), columns=["input_id", "article_id"])
    links = dict(zip(link_table["input_id"].to_pylist(), link_table["article_id"].to_pylist(), strict=True))
    keys = family_keys(input_ids, links)
    ordered = sorted(set(keys))
    dense = {key: position for position, key in enumerate(ordered)}
    family_ids = np.fromiter((dense[key] for key in keys), dtype=np.int64, count=len(keys))
    sizes = np.bincount(family_ids)
    table = pa.table(
        {"input_id": input_ids, "family_id": family_ids, "family_key": keys, "family_size": sizes[family_ids].astype(np.int32)},
        schema=FAMILY_SCHEMA,
    )
    write_table(table, families_path(work_dir))

    styles = catalog["style"].to_pylist()
    sources = catalog["source"].to_pylist()
    article_members: dict[int, list[str | None]] = collections.defaultdict(list)
    for family_id, key, style in zip(family_ids.tolist(), keys, styles, strict=True):
        if key.startswith("article:"):
            article_members[family_id].append(style)
    article_sizes = collections.Counter(len(members) for members in article_members.values())
    repeated_style = sum(1 for members in article_members.values() if len(members) != len(set(members)))
    summary: dict[str, Any] = {
        "inputs": len(input_ids),
        "families": len(ordered),
        "article_families": len(article_members),
        "inputs_in_article_families": int(sum(article_sizes[size] * size for size in article_sizes)),
        "versions_per_article": {str(size): article_sizes[size] for size in sorted(article_sizes)},
        "article_families_with_a_repeated_style": repeated_style,
        "singleton_families_by_source": dict(
            collections.Counter(source for source, key in zip(sources, keys, strict=True) if key.startswith("input:"))
        ),
        "random_sample_repeats": {},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    for size in sample_sizes:
        fraction = min(1.0, size / len(input_ids))
        repeats = repeated_picks(sizes, fraction)
        summary["random_sample_repeats"][str(size)] = {"repeated_inputs": round(repeats), "fraction": repeats / size}
    write_json(summary, work_dir / SELECTION_DIR / FAMILIES_SUMMARY)
    log(
        f"famílias: {len(ordered):,} para {len(input_ids):,} entradas; {len(article_members):,} artigos reúnem "
        f"{summary['inputs_in_article_families']:,} reescritas".replace(",", ".")
    )
    return summary
