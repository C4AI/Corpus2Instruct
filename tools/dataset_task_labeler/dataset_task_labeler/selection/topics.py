"""Topic map: cluster family representatives, then merge near-duplicates into units.

1. Spherical k-means on the representative vectors gives coarse topics, the
   strata of the pool's quotas.
2. Inside each topic, representatives whose cosine similarity reaches ``τ``
   are near-duplicates (an original Wikipedia article and its rewrites, a
   Carolina copy of a Wikipedia page, two stubs that differ only in a name):
   their families merge into one *unit*, and the pool takes at most one unit
   member.
3. ``τ`` defaults to 0.92. Rewrites of one article in different styles are
   no guide: a ``math_pt`` or ``table_pt`` version sits as far from the
   article's representative as a different article on the same subject (a
   threshold that merged 90% of such pairs also merged 85% of distinct-article
   neighbours). Rewrites are already linked exactly upstream; this step is for
   copies. Measured on the Carolina/Wikipedia HIGH corpus, nearest neighbours
   at or above 0.92: 70% of Carolina pages from pt.wikipedia.org (median
   0.973) against 0.35% of pairs of distinct articles. The calibration on
   rewrite pairs is still reported.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dataset_task_labeler.selection import SELECTION_DIR
from dataset_task_labeler.selection.catalog import write_json, write_table


TOPICS_FILE = "topics.parquet"
TOPICS_SUMMARY = "topics.json"


@dataclass(frozen=True)
class TopicSettings:
    clusters: int = 4096
    iterations: int = 25
    threshold: float | None = 0.92
    """Cosine similarity that merges two families; ``None`` uses the rewrite-pair calibration (merges far too much)."""
    calibration_recall: float = 0.90
    """Share of known duplicate pairs the calibrated threshold must merge."""
    seed: int = 20261128
    device: str | None = None
    batch: int = 131_072


def topics_path(work_dir: Path) -> Path:
    return work_dir / SELECTION_DIR / TOPICS_FILE


def _device(requested: str | None) -> str:
    import torch

    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def spherical_kmeans(vectors: np.ndarray, clusters: int, *, iterations: int, seed: int, device: str, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """Cluster unit vectors by cosine similarity; returns (assignment, similarity to the centroid)."""

    import torch

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    data = torch.from_numpy(vectors).to(device=device, dtype=dtype)
    count = data.shape[0]
    clusters = max(1, min(clusters, count))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    centroids = data[torch.randperm(count, generator=generator)[:clusters].to(device)].float()
    assignment = torch.zeros(count, dtype=torch.int64, device=device)
    similarity = torch.zeros(count, dtype=torch.float32, device=device)
    for _iteration in range(iterations):
        normalized = torch.nn.functional.normalize(centroids, dim=1).to(dtype)
        for start in range(0, count, batch):
            scores = data[start : start + batch] @ normalized.T
            best = scores.max(dim=1)
            assignment[start : start + batch] = best.indices
            similarity[start : start + batch] = best.values.float()
        sums = torch.zeros((clusters, data.shape[1]), dtype=torch.float32, device=device)
        sums.index_add_(0, assignment, data.float())
        sizes = torch.bincount(assignment, minlength=clusters)
        empty = sizes == 0
        if bool(empty.any()):
            # Reseed empty clusters with the points farthest from their centroid.
            far = torch.argsort(similarity)[: int(empty.sum())]
            sums[empty] = data[far].float()
        centroids = sums
    return assignment.cpu().numpy(), similarity.cpu().numpy()


class _Union:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)

    def find(self, item: int) -> int:
        parent = self.parent
        root = item
        while parent[root] != root:
            root = parent[root]
        while parent[item] != root:
            parent[item], item = root, parent[item]
        return int(root)

    def union(self, first: int, second: int) -> None:
        a, b = self.find(first), self.find(second)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def near_duplicate_pairs(vectors: np.ndarray, members: np.ndarray, threshold: float, *, device: str, block: int = 8192) -> np.ndarray:
    """Pairs ``(i, j)``, ``i < j``, of rows in ``members`` whose cosine similarity is at least ``threshold``."""

    import torch

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    data = torch.from_numpy(vectors[members]).to(device=device, dtype=dtype)
    found = []
    for start in range(0, len(members), block):
        scores = data[start : start + block] @ data.T
        rows, cols = torch.nonzero(scores >= threshold, as_tuple=True)
        rows = rows + start
        keep = rows < cols
        if bool(keep.any()):
            found.append(torch.stack((rows[keep], cols[keep]), dim=1).cpu().numpy())
    if not found:
        return np.empty((0, 2), dtype=np.int64)
    pairs = np.concatenate(found)
    return np.stack((members[pairs[:, 0]], members[pairs[:, 1]]), axis=1)


def calibrate_threshold(positive: np.ndarray, negative: np.ndarray, recall: float) -> dict[str, float]:
    """Highest threshold that still merges ``recall`` of the known duplicate pairs."""

    positive = np.sort(positive)
    threshold = float(positive[int(np.floor((1.0 - recall) * (len(positive) - 1)))]) if len(positive) else 0.95
    return {
        "threshold": threshold,
        "known_duplicates_merged": float(np.mean(positive >= threshold)) if len(positive) else 0.0,
        "distinct_neighbours_merged": float(np.mean(negative >= threshold)) if len(negative) else 0.0,
        "known_duplicate_similarity_p10_p50_p90": [float(value) for value in np.percentile(positive, [10, 50, 90])] if len(positive) else [],
        "distinct_neighbour_similarity_p10_p50_p90": [float(value) for value in np.percentile(negative, [10, 50, 90])] if len(negative) else [],
    }


def build_topics(
    work_dir: Path,
    vectors: np.ndarray,
    family_ids: np.ndarray,
    *,
    calibration: tuple[np.ndarray, np.ndarray] | None = None,
    article_family: np.ndarray | None = None,
    settings: TopicSettings | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Cluster representatives, merge near-duplicates and write ``topics.parquet``.

    ``calibration`` holds, for a sample of article families, the row of the
    family's representative in ``vectors`` and the vector of another of its
    rewrites. ``article_family`` flags representatives of article families
    (their neighbours from other articles are the distinct-article sample).
    """

    settings = settings or TopicSettings()
    device = _device(settings.device)
    started = time.monotonic()
    assignment, centroid_similarity = spherical_kmeans(
        vectors, settings.clusters, iterations=settings.iterations, seed=settings.seed, device=device, batch=settings.batch
    )
    log(f"temas: k-means com {settings.clusters} grupos em {time.monotonic() - started:.0f} s")
    calibration_report: dict[str, Any] = {}
    threshold = settings.threshold
    if calibration is not None and len(calibration[0]):
        rows, others = calibration
        positive = np.einsum("ij,ij->i", vectors[rows].astype(np.float32), others.astype(np.float32))
        negative = _distinct_neighbours(vectors, assignment, rows, article_family, device=device)
        calibration_report = calibrate_threshold(positive, negative, settings.calibration_recall)
        if threshold is None:
            threshold = calibration_report["threshold"]
    if threshold is None:
        threshold = 0.95
    if calibration_report:
        calibration_report["at_threshold"] = {
            "threshold": float(threshold),
            "known_duplicates_merged": float(np.mean(positive >= threshold)) if len(positive) else 0.0,
            "distinct_neighbours_merged": float(np.mean(negative >= threshold)) if len(negative) else 0.0,
        }
    union = _Union(len(vectors))
    pair_count = 0
    order = np.argsort(assignment, kind="stable")
    bounds = np.flatnonzero(np.diff(assignment[order])) + 1
    for members in np.split(order, bounds):
        if len(members) < 2:
            continue
        pairs = near_duplicate_pairs(vectors, members, threshold, device=device)
        pair_count += len(pairs)
        for first, second in pairs:
            union.union(int(first), int(second))
    roots = np.fromiter((union.find(index) for index in range(len(vectors))), dtype=np.int64, count=len(vectors))
    _unique, unit_ids, unit_sizes = np.unique(roots, return_inverse=True, return_counts=True)
    table = pa.table(
        {
            "family_id": family_ids.astype(np.int64),
            "cluster_id": assignment.astype(np.int32),
            "centroid_similarity": centroid_similarity.astype(np.float32),
            "unit_id": unit_ids.astype(np.int64),
            "unit_size": unit_sizes[unit_ids].astype(np.int32),
        }
    )
    write_table(table, topics_path(work_dir))
    cluster_sizes = np.bincount(assignment, minlength=settings.clusters)
    summary = {
        "representatives": int(len(vectors)),
        "clusters": int(settings.clusters),
        "cluster_size_p10_p50_p90_max": [int(value) for value in np.percentile(cluster_sizes, [10, 50, 90])] + [int(cluster_sizes.max())],
        "threshold": float(threshold),
        "calibration": calibration_report,
        "near_duplicate_pairs": int(pair_count),
        "units": int(len(unit_sizes)),
        "families_merged_away": int(len(vectors) - len(unit_sizes)),
        "unit_sizes": {str(size): int(count) for size, count in zip(*np.unique(unit_sizes, return_counts=True), strict=True) if size <= 10},
        "units_larger_than_10": int(np.sum(unit_sizes > 10)),
        "device": device,
        "seconds": round(time.monotonic() - started, 1),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(summary, work_dir / SELECTION_DIR / TOPICS_SUMMARY)
    return summary


def _distinct_neighbours(vectors: np.ndarray, assignment: np.ndarray, rows: np.ndarray, article_family: np.ndarray | None, *, device: str) -> np.ndarray:
    """Similarity of each sampled article representative to its closest other article in its topic."""

    import torch

    if article_family is None:
        article_family = np.ones(len(vectors), dtype=bool)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    best = np.full(len(rows), -1.0, dtype=np.float32)
    candidates = np.flatnonzero(article_family)
    candidates = candidates[np.argsort(assignment[candidates], kind="stable")]
    starts = np.searchsorted(assignment[candidates], np.arange(assignment.max() + 2))
    query_clusters = assignment[rows]
    for cluster in np.unique(query_clusters):
        members = np.sort(candidates[starts[cluster] : starts[cluster + 1]])
        queries = np.flatnonzero(query_clusters == cluster)
        if len(members) < 2 or not len(queries):
            continue
        data = torch.from_numpy(vectors[members]).to(device=device, dtype=dtype)
        query = torch.from_numpy(vectors[rows[queries]]).to(device=device, dtype=dtype)
        scores = (query @ data.T).float()
        self_positions = np.searchsorted(members, rows[queries])
        scores[torch.arange(len(queries)), torch.from_numpy(self_positions).to(device)] = -1.0
        best[queries] = scores.max(dim=1).values.cpu().numpy()
    return best[best > -1.0]


def run_topics(work_dir: Path, *, settings: TopicSettings | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Load the embeddings and the calibration sample, then build the topic map."""

    from dataset_task_labeler.selection.embed import load_calibration, load_embeddings
    from dataset_task_labeler.selection.grouping import families_path

    vectors, family_ids = load_embeddings(work_dir)
    families = pq.read_table(families_path(work_dir), columns=["family_id", "family_key"])
    keys = families["family_key"].to_pylist()
    article_ids = np.unique(families["family_id"].to_numpy()[np.fromiter((key.startswith("article:") for key in keys), dtype=bool, count=len(keys))])
    is_article = np.isin(family_ids, article_ids)
    calibration_vectors, calibration_families = load_calibration(work_dir)
    order = np.argsort(family_ids, kind="stable")
    positions = np.searchsorted(family_ids[order], calibration_families)
    found = (positions < len(order)) & (family_ids[order][np.minimum(positions, len(order) - 1)] == calibration_families)
    rows = order[positions[found]]
    log(f"temas: {len(vectors):,} representantes, {int(found.sum()):,} pares de calibração".replace(",", "."))
    return build_topics(
        work_dir, vectors, family_ids, calibration=(rows, calibration_vectors[found]), article_family=is_article, settings=settings, log=log
    )
