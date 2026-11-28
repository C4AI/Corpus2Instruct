"""Choose the ordered pool of base documents from the topic map.

* Units (families merged by near-duplicate similarity) are the candidates;
  the pool takes at most one input per unit.
* Each topic (k-means cluster) receives a quota proportional to its number of
  units raised to ``alpha`` (``alpha < 1`` flattens the long tail of
  near-identical stubs), capped by the units it has.
* Inside a topic units are taken in a seeded random order. The global order
  interleaves topics in proportion to their quotas, so any prefix of the pool
  is itself a balanced selection: label the first 300 thousand, generate from
  the first 217 thousand, and both stay diverse.
* A unit with several versions contributes the one whose format (original
  article or rewrite style) is furthest below its target share; Carolina
  documents keep their own genre.
* Inputs outside a length band are not candidates: the generator sends the
  whole document with every task, so very long texts multiply its cost, and
  very short ones support few instructions.
"""

from __future__ import annotations

import collections
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dataset_task_labeler.selection import SELECTION_DIR
from dataset_task_labeler.selection.catalog import catalog_path, write_json, write_table
from dataset_task_labeler.selection.grouping import families_path
from dataset_task_labeler.selection.topics import topics_path


POOL_FILE = "pool.parquet"
POOL_SUMMARY = "pool.json"
ORIGINAL_FORMAT = "original"
WIKIPEDIA_SOURCES = ("wikipedia", "wikipedia_rephrase_pt")


@dataclass(frozen=True)
class PoolSettings:
    size: int = 300_000
    alpha: float = 0.5
    seed: int = 20261128
    min_chars: int = 400
    max_chars: int = 40_000
    format_weights: dict[str, float] = field(default_factory=dict)
    """Relative target share of each Wikipedia format (``original`` or a rewrite style); missing ones weigh 1."""


def pool_path(work_dir: Path) -> Path:
    return work_dir / SELECTION_DIR / POOL_FILE


def document_format(source: str | None, style: str | None, genre: str | None) -> str:
    if source == "wikipedia_rephrase_pt" and style:
        return style
    if source == "wikipedia":
        return ORIGINAL_FORMAT
    return f"{source}:{genre}" if genre else str(source)


def allocate(capacity: np.ndarray, size: int, alpha: float) -> np.ndarray:
    """Quotas proportional to ``capacity ** alpha`` that never exceed ``capacity`` and sum to ``min(size, capacity.sum())``."""

    capacity = capacity.astype(np.int64)
    target = int(min(size, capacity.sum()))
    quota = np.zeros_like(capacity)
    open_ = capacity > 0
    remaining = target
    while remaining > 0 and open_.any():
        weights = np.where(open_, np.power(capacity.astype(float), alpha), 0.0)
        share = weights / weights.sum() * remaining
        room = capacity - quota
        grant = np.minimum(np.floor(share).astype(np.int64), room)
        if grant.sum() == 0:
            # Hand the last units out one by one, largest share first.
            order = np.argsort(-share)
            for index in order[:remaining]:
                if room[index] > 0:
                    grant[index] = 1
        quota += grant
        remaining = target - int(quota.sum())
        open_ = quota < capacity
    return quota


def build_pool(work_dir: Path, *, settings: PoolSettings | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    settings = settings or PoolSettings()
    rng = np.random.default_rng(settings.seed)
    catalog = pq.read_table(catalog_path(work_dir), columns=["input_id", "source", "style", "genre", "host", "chars"])
    families = pq.read_table(families_path(work_dir), columns=["input_id", "family_id"])
    topics = pq.read_table(topics_path(work_dir), columns=["family_id", "cluster_id", "unit_id"])
    family_ids = families["family_id"].to_numpy()
    order = np.argsort(topics["family_id"].to_numpy())
    topic_family = topics["family_id"].to_numpy()[order]
    positions = np.searchsorted(topic_family, family_ids)
    if np.any(positions >= len(topic_family)) or np.any(topic_family[np.minimum(positions, len(topic_family) - 1)] != family_ids):
        raise RuntimeError("topics.parquet does not cover every family; redo the topics phase")
    unit_of_input = topics["unit_id"].to_numpy()[order][positions]
    cluster_of_input = topics["cluster_id"].to_numpy()[order][positions]
    chars = catalog["chars"].to_numpy()
    eligible = (chars >= settings.min_chars) & (chars <= settings.max_chars)
    formats = [document_format(source, style, genre) for source, style, genre in zip(
        catalog["source"].to_pylist(), catalog["style"].to_pylist(), catalog["genre"].to_pylist(), strict=True
    )]
    input_ids = catalog["input_id"].to_numpy()

    # Candidate versions of every unit with at least one eligible input.
    by_unit: dict[int, list[int]] = collections.defaultdict(list)
    for position in np.flatnonzero(eligible):
        by_unit[int(unit_of_input[position])].append(int(position))
    units = np.fromiter(by_unit, dtype=np.int64, count=len(by_unit))
    unit_cluster = np.fromiter((cluster_of_input[by_unit[unit][0]] for unit in units), dtype=np.int64, count=len(units))
    clusters = int(cluster_of_input.max()) + 1
    capacity = np.bincount(unit_cluster, minlength=clusters)
    quota = allocate(capacity, settings.size, settings.alpha)
    log(f"pool: {len(units):,} unidades elegíveis em {int((capacity > 0).sum())} temas; cota de {int(quota.sum()):,}".replace(",", "."))

    # Seeded order inside each topic, then a global interleaving by quota.
    shuffled = rng.permutation(len(units))
    grouped = shuffled[np.argsort(unit_cluster[shuffled], kind="stable")]
    starts = np.searchsorted(unit_cluster[grouped], np.arange(clusters + 1))
    chosen_units: list[int] = []
    priorities: list[float] = []
    for cluster in np.flatnonzero(quota):
        members = grouped[starts[cluster] : starts[cluster + 1]][: quota[cluster]]
        chosen_units.extend(units[members].tolist())
        priorities.extend(((np.arange(len(members)) + rng.random(len(members))) / quota[cluster]).tolist())
    ranking = np.argsort(np.asarray(priorities), kind="stable")
    chosen_units = [chosen_units[index] for index in ranking]

    wikipedia_formats = sorted({value for value, source in zip(formats, catalog["source"].to_pylist(), strict=True) if source in WIKIPEDIA_SOURCES})
    weights = {name: settings.format_weights.get(name, 1.0) for name in wikipedia_formats}
    total_weight = sum(weights.values()) or 1.0
    counts: collections.Counter[str] = collections.Counter()
    wiki_taken = 0
    rows = []
    for rank, unit in enumerate(chosen_units):
        candidates = by_unit[unit]
        options = [position for position in candidates if formats[position] in weights]
        if options:
            # Format furthest below its target share; ties broken by a seeded draw.
            def deficit(position: int) -> float:
                name = formats[position]
                return counts[name] - weights[name] / total_weight * (wiki_taken + 1)

            best = min(deficit(position) for position in options)
            tied = [position for position in options if deficit(position) == best]
            pick = tied[int(rng.integers(len(tied)))] if len(tied) > 1 else tied[0]
            wiki_taken += 1
        else:
            pick = candidates[int(rng.integers(len(candidates)))]
        counts[formats[pick]] += 1
        rows.append((rank, int(input_ids[pick]), unit, int(family_ids[pick]), int(cluster_of_input[pick]), formats[pick], int(chars[pick])))
    table = pa.table(
        {
            "rank": [row[0] for row in rows], "input_id": [row[1] for row in rows], "unit_id": [row[2] for row in rows],
            "family_id": [row[3] for row in rows], "cluster_id": [row[4] for row in rows], "format": [row[5] for row in rows],
            "chars": [row[6] for row in rows],
        }
    )
    write_table(table, pool_path(work_dir))
    summary = _summarize(table, catalog, unit_of_input, cluster_of_input, eligible, capacity, settings, rng)
    write_json(summary, work_dir / SELECTION_DIR / POOL_SUMMARY)
    return summary


def _summarize(pool: pa.Table, catalog: pa.Table, unit_of_input: np.ndarray, cluster_of_input: np.ndarray, eligible: np.ndarray, capacity: np.ndarray, settings: PoolSettings, rng: np.random.Generator) -> dict[str, Any]:
    size = pool.num_rows
    sources = np.asarray(catalog["source"].to_pylist(), dtype=object)
    chosen_positions = np.searchsorted(catalog["input_id"].to_numpy(), pool["input_id"].to_numpy())
    random_positions = rng.choice(np.flatnonzero(eligible), size=min(size, int(eligible.sum())), replace=False)

    def describe(positions: np.ndarray) -> dict[str, Any]:
        clusters = cluster_of_input[positions]
        counts = np.bincount(clusters, minlength=len(capacity)).astype(float)
        shares = counts[counts > 0] / counts.sum()
        return {
            "documents": int(len(positions)),
            "distinct_units": int(len(np.unique(unit_of_input[positions]))),
            "repeated_units": int(len(positions) - len(np.unique(unit_of_input[positions]))),
            "topics_covered": int((counts > 0).sum()),
            "topic_entropy_bits": float(-(shares * np.log2(shares)).sum()),
            "largest_topic_share": float(shares.max()) if len(shares) else 0.0,
            "sources": dict(collections.Counter(sources[positions].tolist()).most_common()),
            "median_chars": int(np.median(catalog["chars"].to_numpy()[positions])) if len(positions) else 0,
        }

    return {
        "settings": {"size": settings.size, "alpha": settings.alpha, "seed": settings.seed, "min_chars": settings.min_chars, "max_chars": settings.max_chars, "format_weights": settings.format_weights},
        "eligible_inputs": int(eligible.sum()),
        "topics_with_candidates": int((capacity > 0).sum()),
        "pool": describe(chosen_positions),
        "random_sample_same_size": describe(random_positions),
        "formats": dict(collections.Counter(pool["format"].to_pylist()).most_common()),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
