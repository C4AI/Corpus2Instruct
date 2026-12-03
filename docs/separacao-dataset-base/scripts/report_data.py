"""Collect every number and example the report cites, straight from the run's artifacts."""

import collections
import glob
import json
import sqlite3
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dataset_task_labeler.config import load_config
from dataset_task_labeler.pilot import load_predictions
from dataset_task_labeler.prompts import system_prompt
from dataset_task_labeler.taxonomy import RUBRICS

W = Path("/home/matheuscm/sft-dataset-creator/runs/carolina-task-labels-v1")
SEL = W / "selection"
OUT = Path("/tmp/claude-1012/-home-matheuscm-sft-dataset-creator/e19dd852-f9db-4616-aa10-b841267d0770/scratchpad/report_data.json")
V1_TASKS = ("definition", "closed_qa", "summarization", "information_extraction", "comparison", "classification", "timeline",
            "rewrite", "concept_explanation", "structured_extraction", "fact_checking", "taxonomy", "short_answer",
            "didactic_explanation", "reasoning", "multiple_choice_exact", "binary_qa_exact", "textual_entailment",
            "semantic_similarity", "extractive_qa", "causal_multiple_choice", "brazilian_cultural_choice",
            "fact_verification_exact", "sentiment_exact", "intent_classification")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def texts_for(rows: list[tuple[str, int]]) -> list[str]:
    out = []
    for path, row in rows:
        out.append(pq.read_table(W / "source" / path, columns=["text", "title"]).slice(row, 1).to_pylist()[0])
    return out


def main() -> None:
    data: dict = {}
    report = read(W / "pilot/phases/report.json")
    data["candidates"] = {
        name: {key: row["estimate"].get(key) for key in ("primary_docs_per_second", "review_fraction", "total_days", "gpu_hours")}
        for name, row in report["candidates"].items()
    }
    decision = read(W / "pilot/automatic_decision.json")
    data["auto"] = {}
    for name, ev in decision["evaluations"].items():
        test = ev["test"]
        data["auto"][name] = {
            "cp": test["conservative_macro_precision"], "cr": test["conservative_macro_recall"],
            "p": test["macro_precision"], "r": test["macro_recall"], "passes": ev["passes"],
            "tasks": {row["task"]: {"precision": row["precision"], "recall": row["recall"], "support": row["support"]} for row in test["tasks"]},
        }
    data["auto_reference"] = read(W / "pilot/auto_annotation/manifest.json")
    for key in ("price_snapshot",):
        data["auto_reference"].pop(key, None)
    ref = [json.loads(line) for line in open(W / "pilot/auto_annotation/reference.jsonl")]
    data["reference_tasks_per_doc"] = float(np.mean([r["mask"].count("1") for r in ref]))
    test_ref = [r for r in ref if r["split"] == "test"]
    data["reference_positive_rate"] = {t: sum(r["mask"][i] == "1" for r in test_ref) / len(test_ref) for i, t in enumerate(V1_TASKS)}
    for name in ("catalog", "upstream", "families", "topics", "pool"):
        data[name] = read(SEL / f"{name}.json")
    data["embeddings"] = read(SEL / "embeddings/embeddings.json")
    data["pool_manifest"] = read(SEL / "dataset/pool_manifest.json")

    # Quotas per topic in the first 300K.
    pool = pq.read_table(SEL / "pool.parquet", columns=["rank", "cluster_id"]).to_pandas()
    topics = pq.read_table(SEL / "topics.parquet", columns=["cluster_id", "unit_id"]).to_pandas().drop_duplicates("unit_id")
    capacity = topics.groupby("cluster_id").size()
    first = pool[pool["rank"] < 300_000].groupby("cluster_id").size().reindex(capacity.index, fill_value=0)
    data["quota"] = {"capacity": capacity.tolist(), "chosen": first.tolist()}

    # Muse labels on 1,000 random documents (standalone review_bench run): tasks per document and per-group rates.
    muse = [json.loads(line) for line in open(W / "muse-glimmer/predictions.jsonl")]
    bench = [r for r in muse if r["group"] == "review_bench" and r["status"] == "ok"]
    data["muse_tasks_per_doc"] = float(np.mean([r["mask"].count("1") for r in bench]))
    data["muse_task_rates"] = {t: sum(r["mask"][i] == "1" for r in bench) / len(bench) for i, t in enumerate(V1_TASKS)}
    data["muse_hist"] = dict(collections.Counter(r["mask"].count("1") for r in bench))

    # Example 1: one article in all nine rewrite styles.
    catalog = pq.read_table(SEL / "catalog.parquet", columns=["input_id", "shard_id", "row", "source", "style"]).to_pandas()
    links = pq.read_table(SEL / "upstream_links.parquet", columns=["input_id", "article_id"]).to_pandas()
    db = sqlite3.connect(f"file:{W / 'run.db'}?mode=ro", uri=True)
    shard_paths = {int(i): p for i, p in db.execute("SELECT shard_id, path FROM shards WHERE split = 'train'")}
    merged = links.merge(catalog, on="input_id")
    sizes = merged.groupby("article_id").size()
    candidates_articles = sizes[sizes == 9].index[:400]
    example = None
    for article in candidates_articles:
        members = merged[merged["article_id"] == article].sort_values("style")
        texts = texts_for([(shard_paths[int(s)], int(r)) for s, r in zip(members["shard_id"], members["row"])])
        first_text = texts[0]["text"]
        if "Brasil" in first_text[:600] and all(len(t["text"]) > 800 for t in texts):
            example = {"article_id": article, "versions": [{"style": s, "text": t["text"][:260]} for s, t in zip(members["style"], texts)]}
            break
    data["family_example"] = example

    # Example 2: a Wikipedia article and its Carolina copy merged as near-duplicates.
    topics_full = pq.read_table(SEL / "topics.parquet").to_pandas()
    families = pq.read_table(SEL / "families.parquet", columns=["input_id", "family_id"]).to_pandas()
    reps = pq.read_table(SEL / "embeddings/representatives.parquet", columns=["family_id", "input_id", "source", "shard_id", "row"]).to_pandas()
    units = reps.merge(topics_full, on="family_id")
    pairs = units[units["unit_size"] == 2].groupby("unit_id").filter(lambda g: set(g["source"]) == {"wikipedia", "carolina"})
    unit = pairs["unit_id"].iloc[1234] if len(pairs) > 1234 else pairs["unit_id"].iloc[0]
    members = pairs[pairs["unit_id"] == unit].sort_values("source", ascending=False)
    texts = texts_for([(shard_paths[int(s)], int(r)) for s, r in zip(members["shard_id"], members["row"])])
    data["neardup_example"] = [{"source": s, "title": t["title"], "text": t["text"][:240]} for s, t in zip(members["source"], texts)]

    # Example 3: a document labeled by Muse in the tool's own pilot run, against the GPT reference.
    pred_path = next(Path(p) for p in glob.glob(str(W / "pilot/predictions/*.jsonl")) if "muse" in p)
    official = load_predictions(pred_path)
    by_input = {r["input_id"]: r for r in ref}
    chosen = None
    for input_id, row in official.items():
        if input_id in by_input and row.get("status") == "ok" and 12 <= row["mask"].count("1") <= 17 and by_input[input_id]["mask"].count("1") >= 18:
            entry = by_input[input_id]
            chosen = (input_id, row["mask"], entry["mask"])
            break
    if chosen:
        sample = {json.loads(line)["input_id"]: json.loads(line) for line in open(W / "pilot/annotation/sample.jsonl")}
        doc = sample[chosen[0]]
        data["label_example"] = {
            "text": doc["document"][:600], "source": doc.get("stratum"),
            "muse": [t for t, d in zip(V1_TASKS, chosen[1]) if d == "1"],
            "gpt": [t for t, d in zip(V1_TASKS, chosen[2]) if d == "1"],
        }
    data["prompt_excerpt"] = system_prompt("named")[:1400]
    data["rubrics_v2"] = [{"number": r.number, "name": r.name, "criterion": r.criterion} for r in RUBRICS]
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float))
    print("ok", list(data))


if __name__ == "__main__":
    main()
