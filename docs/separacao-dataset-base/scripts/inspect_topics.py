"""Sanity-check the topic map: duplicate similarity by style, and sampled merges at the threshold."""

import collections
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from dataset_task_labeler.config import load_config
from dataset_task_labeler.selection.embed import calibration_path, load_calibration, load_embeddings, representatives_path
from dataset_task_labeler.source import read_documents, source_root
from dataset_task_labeler.state import RunState

WORK = Path("/home/matheuscm/sft-dataset-creator/runs/carolina-task-labels-v1")
SEL = WORK / "selection"


def main() -> None:
    config = load_config(WORK)
    vectors, family_ids = load_embeddings(WORK)
    order = np.argsort(family_ids)
    cal_vectors, cal_families = load_calibration(WORK)
    cal = pq.read_table(calibration_path(WORK), columns=["family_id", "style"]).to_pylist()
    style_of = {row["family_id"]: row["style"] for row in cal}
    rows = order[np.searchsorted(family_ids[order], cal_families)]
    sims = np.einsum("ij,ij->i", vectors[rows].astype(np.float32), cal_vectors.astype(np.float32))
    by_style = collections.defaultdict(list)
    for family, sim in zip(cal_families.tolist(), sims.tolist()):
        by_style[style_of.get(family)].append(sim)
    print("similaridade representante x outra versão do mesmo artigo (p10 / p50):")
    for style, values in sorted(by_style.items(), key=lambda kv: str(kv[0])):
        print(f"  {str(style):16s} n={len(values):4d}  p10={np.percentile(values, 10):.3f}  p50={np.percentile(values, 50):.3f}")
    summary = json.loads((SEL / "topics.json").read_text())
    print(json.dumps({key: summary[key] for key in ("threshold", "units", "families_merged_away", "units_larger_than_10", "cluster_size_p10_p50_p90_max")}, indent=1))
    print(json.dumps(summary.get("calibration"), indent=1))

    topics = pq.read_table(SEL / "topics.parquet").to_pandas()
    reps = pq.read_table(representatives_path(WORK), columns=["family_id", "input_id", "source", "style", "shard_id", "row"]).to_pandas()
    merged = topics.merge(reps, on="family_id")
    multi = merged[merged["unit_size"] > 1]
    print("\nfontes nas unidades com mais de uma família:")
    print(multi.groupby("unit_id")["source"].agg(lambda s: "+".join(sorted(set(s)))).value_counts().head(8).to_string())
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    units = rng.choice(multi["unit_id"].unique(), size=min(8, multi["unit_id"].nunique()), replace=False)
    root = source_root(config.dataset, WORK)
    with RunState.open(WORK, read_only=True) as state:
        shards = {shard.shard_id: shard for shard in state.shards("train")}
    for unit in units:
        members = multi[multi["unit_id"] == unit].head(4)
        print("=" * 100, f"\nunidade {unit} ({int(members['unit_size'].iloc[0])} famílias), tema {int(members['cluster_id'].iloc[0])}")
        for _, member in members.iterrows():
            text = read_documents(shards[int(member["shard_id"])].local_path(root), config.dataset, [int(member["row"])])[0]
            print(f"  [{member['source']}/{member['style']}] {text[:220].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
