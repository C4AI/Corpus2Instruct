"""2D map of the family representatives for visual inspection.

Samples representatives, projects them with UMAP (cosine), groups the 4,096
topics into macro areas (k-means on topic centroids) and writes one CSV row
per point, plus a JSON with example titles per macro area for naming.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

WORK = Path("/home/matheuscm/sft-dataset-creator/runs/carolina-task-labels-v1")
SEL = WORK / "selection"
EMB = SEL / "embeddings"
OUT = Path(sys.argv[1])
SAMPLE = 40_000
MACROS = 16
SEED = 20261128


def load_vectors() -> tuple[np.ndarray, np.ndarray]:
    reps = pq.read_table(EMB / "representatives.parquet", columns=["chunk"])
    chunks = sorted(set(reps["chunk"].to_pylist()))
    vectors = np.concatenate([np.load(EMB / f"part-{chunk:05d}.npy") for chunk in chunks])
    families = np.concatenate([np.load(EMB / f"part-{chunk:05d}.family.npy") for chunk in chunks])
    return vectors, families


def spherical_kmeans(points: np.ndarray, k: int, iterations: int = 50) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    centers = points[rng.choice(len(points), size=k, replace=False)].copy()
    for _ in range(iterations):
        labels = np.argmax(points @ centers.T, axis=1)
        for index in range(k):
            members = points[labels == index]
            if len(members):
                center = members.sum(axis=0)
                centers[index] = center / np.linalg.norm(center)
    return np.argmax(points @ centers.T, axis=1)


def main() -> None:
    import umap

    OUT.mkdir(parents=True, exist_ok=True)
    vectors, families = load_vectors()
    topics = pq.read_table(SEL / "topics.parquet", columns=["family_id", "cluster_id", "unit_id"]).to_pandas().set_index("family_id")
    reps = pq.read_table(EMB / "representatives.parquet", columns=["family_id", "input_id", "shard_id", "row", "source", "style", "chars"]).to_pandas().set_index("family_id")
    catalog = pq.read_table(SEL / "catalog.parquet", columns=["input_id", "genre", "host"]).to_pandas().set_index("input_id")
    pool_units = set(pq.read_table(SEL / "pool.parquet", columns=["unit_id", "rank"]).to_pandas().query("rank < 300000")["unit_id"].tolist())

    clusters = topics.loc[families, "cluster_id"].to_numpy()
    # Topic centroids over all representatives, then macro areas over the centroids.
    sums = np.zeros((clusters.max() + 1, vectors.shape[1]), dtype=np.float64)
    for dimension in range(vectors.shape[1]):
        sums[:, dimension] = np.bincount(clusters, weights=vectors[:, dimension].astype(np.float64), minlength=len(sums))
    centroids = (sums / np.linalg.norm(sums, axis=1, keepdims=True)).astype(np.float32)
    macro_of_topic = spherical_kmeans(centroids, MACROS)
    topic_sizes = np.bincount(clusters, minlength=len(centroids))

    rng = np.random.default_rng(SEED)
    picked = np.sort(rng.choice(len(vectors), size=SAMPLE, replace=False))
    sample = vectors[picked].astype(np.float32)
    layout = umap.UMAP(n_neighbors=30, min_dist=0.12, metric="cosine", random_state=SEED, low_memory=True).fit_transform(sample)

    rows = reps.loc[families[picked]].reset_index()
    rows["topic"] = clusters[picked]
    rows["macro"] = macro_of_topic[rows["topic"].to_numpy()]
    rows["x"], rows["y"] = layout[:, 0], layout[:, 1]
    rows["unit_id"] = topics.loc[rows["family_id"].to_numpy(), "unit_id"].to_numpy()
    rows["in_pool"] = rows["unit_id"].isin(pool_units).astype(int)
    rows["genre"] = catalog.loc[rows["input_id"].to_numpy(), "genre"].to_numpy()

    # Short label per point: the title of an original, else the opening words.
    import sqlite3

    database = sqlite3.connect(f"file:{WORK / 'run.db'}?mode=ro", uri=True)
    shard_paths = {int(shard_id): WORK / "source" / path for shard_id, path in database.execute("SELECT shard_id, path FROM shards WHERE split = 'train'")}
    labels = {}
    for shard_id, group in rows.groupby("shard_id"):
        text = pq.read_table(shard_paths[int(shard_id)], columns=["text", "title"]).take(pa.array(group["row"].to_numpy(), pa.int64()))
        for family_id, title, body in zip(group["family_id"], text["title"].to_pylist(), text["text"].to_pylist()):
            if title:
                labels[family_id] = title.strip()
            else:
                first = re.sub(r"[#*_>|`]+", " ", (body or "")[:400])
                labels[family_id] = re.sub(r"\s+", " ", first).strip()[:90]
    rows["label"] = rows["family_id"].map(labels)
    kind = np.where(rows["source"] == "wikipedia", "Wikipedia original", np.where(rows["source"] == "wikipedia_rephrase_pt", "Reescrita da Wikipedia", "Carolina"))
    rows["kind"] = kind
    rows["format"] = np.where(rows["source"] == "wikipedia_rephrase_pt", rows["style"].fillna(""), np.where(rows["source"] == "carolina", rows["genre"].fillna(""), "original"))

    columns = ["x", "y", "macro", "topic", "kind", "format", "in_pool", "label"]
    out = rows[columns].copy()
    out["x"] = out["x"].round(3)
    out["y"] = out["y"].round(3)
    out.to_csv(OUT / "points.csv", index=False)

    # Example titles per macro area (originals near the area's biggest topics), for naming.
    examples = {}
    for macro in range(MACROS):
        members = rows[(rows["macro"] == macro) & (rows["source"] == "wikipedia")]
        examples[macro] = {
            "points": int((rows["macro"] == macro).sum()),
            "topics": int((macro_of_topic == macro).sum()),
            "titles": members["label"].sample(n=min(25, len(members)), random_state=SEED).tolist(),
            "other": rows[(rows["macro"] == macro) & (rows["source"] != "wikipedia")]["label"].head(6).tolist(),
        }
    (OUT / "macro_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=1))
    print(f"{len(out)} pontos; macroáreas: {sorted(rows['macro'].value_counts().to_dict().items())}")
    print(f"no pool (assunto incluído entre os 300 mil primeiros): {rows['in_pool'].mean():.1%}")


if __name__ == "__main__":
    main()
