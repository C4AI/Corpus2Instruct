"""Zero-shot baseline: cosine similarity between each document and each v1 rubric.

Qwen3-Embedding-0.6B (already used for the pool's topic map) embeds every
rubric as an instructed query and every pilot reference document as a passage
(up to 8,192 tokens). No labels are used to build the scores. Reported:
* per-task ROC AUC on the test split (signal without any threshold);
* the LLM gate metrics (`reference_metrics`) with one threshold per task
  chosen on the calibration split (max F1), as for "BERTimbau calibrado".

Run from the repository root: .venv/bin/python docs/bertimbau-teste/zeroshot_similarity.py OUT_JSON
"""

import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from dataset_task_labeler.auto_evaluation import reference_metrics

HERE = Path(__file__).resolve().parent
PILOT = Path("runs/carolina-task-labels-v1/pilot")
MODEL = glob.glob(".cache/sft-dataset-creator/models/models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3")[0]
INSTRUCT = "Given a criterion describing what a document must contain for a task, retrieve documents that satisfy the criterion"
DISC = ("timeline", "concept_explanation", "taxonomy", "didactic_explanation", "multiple_choice_exact",
        "causal_multiple_choice", "brazilian_cultural_choice", "sentiment_exact", "intent_classification")

spec = importlib.util.spec_from_file_location("taxonomy_v1", HERE / "taxonomy_v1.py")
v1 = importlib.util.module_from_spec(spec)
sys.modules["taxonomy_v1"] = v1
spec.loader.exec_module(v1)
RUBRICS = v1.RUBRICS
NAMES = [r.name for r in RUBRICS]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def embed(model, tok, texts, max_length, batch):
    order = np.argsort([-len(t) for t in texts])
    out = [None] * len(texts)
    for start in range(0, len(texts), batch):
        idx = order[start : start + batch]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model(**enc).last_hidden_state
        vec = F.normalize(hidden[:, -1].float(), dim=1).cpu().numpy()  # left padding: last position is the last token
        for k, i in enumerate(idx):
            out[i] = vec[k]
    return np.stack(out)


def auc(scores, labels):
    pos, neg = scores[labels == 1], scores[labels == 0]
    if not len(pos) or not len(neg):
        return None
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    samples = read_jsonl(PILOT / "annotation" / "sample.jsonl")
    reference = {row["sample_id"]: row["mask"] for row in read_jsonl(PILOT / "auto_annotation" / "reference.jsonl")}
    keys = [e["sample_id"] for e in samples]
    split = {s: [e["sample_id"] for e in samples if e["split"] == s] for s in ("calibration", "test")}
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda").eval()
    queries = [f"Instruct: {INSTRUCT}\nQuery:{r.name}: {r.criterion}" for r in RUBRICS]
    q = embed(model, tok, queries, 512, 32)
    d = embed(model, tok, [e["document"] for e in samples], 8192, 4)
    sim = d @ q.T  # documents × 25 tasks
    score = dict(zip(keys, sim))

    test_auc = {}
    for j, name in enumerate(NAMES):
        ks = [k for k in split["test"] if reference[k][j] in "01"]
        test_auc[name] = auc(np.array([score[k][j] for k in ks]), np.array([int(reference[k][j]) for k in ks]))

    thresholds = []
    for j in range(25):
        values = sorted({float(score[k][j]) for k in split["calibration"]})
        best, best_t = -1.0, min(values)
        for t in values:
            tp = fp = fn = 0
            for k in split["calibration"]:
                truth = reference[k][j]
                if truth == "2":
                    continue
                guess = score[k][j] >= t
                tp += guess and truth == "1"; fp += guess and truth == "0"; fn += (not guess) and truth == "1"
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if f1 > best + 1e-12:
                best, best_t = f1, t
        thresholds.append(best_t)
    masks = {k: "".join("1" if score[k][j] >= thresholds[j] else "0" for j in range(25)) for k in keys}
    result = reference_metrics(reference, masks, split["test"])
    rows = [dict(row, task=NAMES[i]) for i, row in enumerate(result["tasks"])]
    disc = [r for r in rows if r["task"] in DISC]
    mean = lambda rs, f: float(np.mean([r[f] for r in rs if r[f] is not None]))
    marked = float(np.mean([masks[k].count("1") for k in split["test"]]))
    report = {
        "model": MODEL, "instruction": INSTRUCT, "document_max_tokens": 8192,
        "test": {
            "conservative_macro_precision": result["conservative_macro_precision"],
            "conservative_macro_recall": result["conservative_macro_recall"],
            "coverage": result["coverage"],
            "discriminative_precision": mean(disc, "conservative_precision"),
            "discriminative_recall": mean(disc, "conservative_recall"),
            "mean_tasks_marked": marked,
            "per_task": {r["task"]: {"precision": r["conservative_precision"], "recall": r["conservative_recall"], "auc": test_auc[r["task"]]} for r in rows},
        },
        "auc_mean_all": float(np.mean([v for v in test_auc.values() if v is not None])),
        "auc_mean_discriminative": float(np.mean([test_auc[t] for t in DISC if test_auc[t] is not None])),
        "thresholds": dict(zip(NAMES, thresholds)),
    }
    Path(sys.argv[1]).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    t = report["test"]
    print(f"zero-shot similaridade, limiares da calibração: P {t['conservative_macro_precision']:.4f} R {t['conservative_macro_recall']:.4f} "
          f"| 9 tarefas P {t['discriminative_precision']:.3f} R {t['discriminative_recall']:.3f} | tarefas marcadas {marked:.1f}")
    print(f"AUC média: todas {report['auc_mean_all']:.3f}, 9 tarefas {report['auc_mean_discriminative']:.3f}")
    for name in DISC:
        print(f"  {name}: AUC {test_auc[name]}  P {t['per_task'][name]['precision']}  R {t['per_task'][name]['recall']}")


if __name__ == "__main__":
    main()
