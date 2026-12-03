"""Nearest cross-family similarity by kind of pair, to choose the near-duplicate threshold.

For each representative, the most similar representative of another family in
the same k-means topic, split by what the pair is:
  original→article   a Wikipedia original and the closest rewrite family
  carolina-wp→wiki   a Carolina page from pt.wikipedia.org and the closest Wikipedia family
  article→article    two different articles' rewrite families (known distinct)
"""

import collections
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from dataset_task_labeler.selection.embed import load_embeddings, representatives_path

WORK = Path("/home/matheuscm/sft-dataset-creator/runs/carolina-task-labels-v1")
SEL = WORK / "selection"


def main() -> None:
    vectors, family_ids = load_embeddings(WORK)
    topics = pq.read_table(SEL / "topics.parquet", columns=["family_id", "cluster_id"]).to_pandas().set_index("family_id")
    reps = pq.read_table(representatives_path(WORK), columns=["family_id", "input_id", "source", "style"]).to_pandas().set_index("family_id")
    catalog = pq.read_table(SEL / "catalog.parquet", columns=["input_id", "host"]).to_pandas().set_index("input_id")
    clusters = topics.loc[family_ids, "cluster_id"].to_numpy()
    sources = reps.loc[family_ids, "source"].to_numpy()
    hosts = catalog.loc[reps.loc[family_ids, "input_id"].to_numpy(), "host"].to_numpy()
    kind = np.where(sources == "wikipedia_rephrase_pt", "article", np.where(sources == "wikipedia", "original",
                    np.where(hosts == "pt.wikipedia.org", "carolina-wp", "carolina-other")))
    print(collections.Counter(kind.tolist()))
    device = "cuda"
    data = torch.from_numpy(vectors).to(device)
    order = np.argsort(clusters, kind="stable")
    bounds = np.flatnonzero(np.diff(clusters[order])) + 1
    best = {name: [] for name in ("original→article", "carolina-wp→wiki", "carolina-other→wiki", "article→article", "original→original")}
    wiki_kinds = np.isin(kind, ["article", "original"])
    for members in np.split(order, bounds):
        block = data[torch.from_numpy(members).to(device)]
        scores = (block @ block.T).float()
        scores.fill_diagonal_(-1.0)
        member_kind = kind[members]
        for query_kind, target_mask, name in (
            ("original", member_kind == "article", "original→article"),
            ("carolina-wp", np.isin(member_kind, ["article", "original"]), "carolina-wp→wiki"),
            ("carolina-other", np.isin(member_kind, ["article", "original"]), "carolina-other→wiki"),
            ("article", member_kind == "article", "article→article"),
            ("original", member_kind == "original", "original→original"),
        ):
            queries = np.flatnonzero(member_kind == query_kind)
            targets = np.flatnonzero(target_mask)
            if not len(queries) or not len(targets):
                continue
            sub = scores[torch.from_numpy(queries).to(device)][:, torch.from_numpy(targets).to(device)]
            best[name].append(sub.max(dim=1).values.cpu().numpy())
    report = {}
    for name, parts in best.items():
        values = np.concatenate(parts) if parts else np.array([])
        quantiles = {f"p{q}": round(float(np.percentile(values, q)), 3) for q in (10, 50, 90, 95, 99, 99.9)} if len(values) else {}
        above = {str(t): round(float(np.mean(values >= t)), 4) for t in (0.85, 0.88, 0.90, 0.92, 0.94, 0.96)} if len(values) else {}
        report[name] = {"n": int(len(values)), **quantiles, "share_at_or_above": above}
        print(name, json.dumps(report[name]))
    (SEL / "neighbour_similarity.json").write_text(json.dumps(report, indent=1))
    rng = np.random.default_rng(0)
    arrays = {}
    for name, parts in best.items():
        values = np.concatenate(parts) if parts else np.array([])
        arrays[name.replace("→", "_to_").replace("-", "_")] = rng.choice(values, size=min(100_000, len(values)), replace=False) if len(values) else values
    np.savez_compressed("/tmp/claude-1012/-home-matheuscm-sft-dataset-creator/e19dd852-f9db-4616-aa10-b841267d0770/scratchpad/neighbour_arrays.npz", **arrays)


if __name__ == "__main__":
    main()
