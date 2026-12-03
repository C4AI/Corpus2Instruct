"""Quick test: can BERTimbau-base imitate Muse's task labels?

Trains neuralmind/bert-base-portuguese-cased (25 sigmoid outputs) on the
Muse Glimmer v1 masks of the pilot benchmark (bench + warmup, about 10k
documents, the 410 reference documents excluded), then scores it on the GPT
reference with the same `reference_metrics` used for the LLM candidates.
Muse is rescored the same way as a sanity check of the evaluation.

Run from the repository root: .venv/bin/python docs/bertimbau-teste/bertimbau_probe.py OUT_DIR MODEL_DIR
"""

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dataset_task_labeler.auto_evaluation import reference_metrics
from dataset_task_labeler.config import load_config
from dataset_task_labeler.pilot import _documents_for
from dataset_task_labeler.state import RunState

WORK = Path("runs/carolina-task-labels-v1")
PILOT = WORK / "pilot"
OUT = Path(sys.argv[1])
MODEL = sys.argv[2]
MAX_LEN = 512
EPOCHS = 3
BATCH = 16
LR = 5e-5
SEED = 20261203
V1_TASKS = ("definition", "closed_qa", "summarization", "information_extraction", "comparison", "classification", "timeline",
            "rewrite", "concept_explanation", "structured_extraction", "fact_checking", "taxonomy", "short_answer",
            "didactic_explanation", "reasoning", "multiple_choice_exact", "binary_qa_exact", "textual_entailment",
            "semantic_similarity", "extractive_qa", "causal_multiple_choice", "brazilian_cultural_choice",
            "fact_verification_exact", "sentiment_exact", "intent_classification")
DISCRIMINATIVE = ("timeline", "concept_explanation", "taxonomy", "didactic_explanation", "multiple_choice_exact",
                  "causal_multiple_choice", "brazilian_cultural_choice", "sentiment_exact", "intent_classification")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def summarize(result):
    tasks = {row["task"]: row for row in result["tasks"]}
    named = [dict(row, task=V1_TASKS[i]) for i, row in enumerate(result["tasks"])]
    disc = [row for row in named if row["task"] in DISCRIMINATIVE]

    def mean(rows, field):
        values = [row[field] for row in rows if row[field] is not None]
        return sum(values) / len(values) if values else None

    return {
        "conservative_macro_precision": result["conservative_macro_precision"],
        "conservative_macro_recall": result["conservative_macro_recall"],
        "macro_precision": result["macro_precision"],
        "macro_recall": result["macro_recall"],
        "coverage": result["coverage"],
        "discriminative_conservative_precision": mean(disc, "conservative_precision"),
        "discriminative_conservative_recall": mean(disc, "conservative_recall"),
        "per_task": {row["task"]: {k: row[k] for k in ("conservative_precision", "conservative_recall", "support")} for row in named},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    config = load_config(WORK)
    samples = read_jsonl(PILOT / "annotation" / "sample.jsonl")
    reference = {row["sample_id"]: row["mask"] for row in read_jsonl(PILOT / "auto_annotation" / "reference.jsonl")}
    ref_inputs = {entry["input_id"] for entry in samples}
    muse = read_jsonl(PILOT / "predictions" / "candidate_muse-glimmer-30b-fp8_named.jsonl")
    muse_by_input = {row["input_id"]: row for row in muse if row["status"] == "ok"}
    train_rows = [row for row in muse if row["group"] in ("bench", "warmup") and row["status"] == "ok" and row["input_id"] not in ref_inputs]
    t0 = time.time()
    with RunState.open(WORK, read_only=True) as state:
        documents = _documents_for(WORK, config, state, [row["input_id"] for row in train_rows])
    print(f"train docs {len(train_rows)} read in {time.time() - t0:.0f}s", flush=True)

    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(MODEL)
    texts = [documents[row["input_id"]] for row in train_rows]
    masks = [row["mask"] for row in train_rows]
    order = list(range(len(texts)))
    random.shuffle(order)
    held = set(order[: max(300, len(order) // 20)])
    tr = [i for i in order if i not in held]
    va = sorted(held)

    def encode(batch_texts):
        return tok(batch_texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")

    def targets(batch_masks):
        y = torch.tensor([[1.0 if c == "1" else 0.0 for c in m] for m in batch_masks])
        w = torch.tensor([[0.0 if c == "2" else 1.0 for c in m] for m in batch_masks])
        return y, w

    device = "cuda:0"
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=25, problem_type="multi_label_classification").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(tr) / BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler()
    t0 = time.time(); seen = 0
    for epoch in range(EPOCHS):
        random.shuffle(tr)
        model.train()
        for start in range(0, len(tr), BATCH):
            idx = tr[start : start + BATCH]
            enc = encode([texts[i] for i in idx]).to(device)
            y, w = targets([masks[i] for i in idx])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**enc).logits
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y.to(device), reduction="none") * w.to(device)).sum() / w.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            seen += len(idx)
            if (start // BATCH) % 100 == 0:
                print(f"epoch {epoch} step {start // BATCH} loss {loss.item():.4f} {seen / (time.time() - t0):.1f} docs/s", flush=True)
    train_seconds = time.time() - t0

    @torch.no_grad()
    def predict(batch_texts, bs=64):
        model.eval(); out = []
        for start in range(0, len(batch_texts), bs):
            enc = encode(batch_texts[start : start + bs]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(torch.sigmoid(model(**enc).logits.float()).cpu().numpy())
        return np.concatenate(out)

    # Agreement with the teacher on held-out pilot documents.
    pv = predict([texts[i] for i in va])
    teacher = np.array([[c == "1" for c in masks[i]] for i in va])
    agree = {}
    for j, task in enumerate(V1_TASKS):
        pred = pv[:, j] >= 0.5; tp = int((pred & teacher[:, j]).sum())
        agree[task] = {"teacher_rate": float(teacher[:, j].mean()), "student_rate": float(pred.mean()),
                       "precision_vs_muse": tp / max(1, int(pred.sum())), "recall_vs_muse": tp / max(1, int(teacher[:, j].sum())),
                       "accuracy": float((pred == teacher[:, j]).mean())}

    # Score on the GPT reference exactly like the LLM candidates.
    keys = [entry["sample_id"] for entry in samples]
    split = {name: [entry["sample_id"] for entry in samples if entry["split"] == name] for name in ("calibration", "test")}
    ref_docs = [entry["document"] for entry in samples]
    torch.cuda.synchronize(); t1 = time.time()
    probs = predict(ref_docs)
    torch.cuda.synchronize(); infer_seconds = time.time() - t1
    prob = dict(zip(keys, probs))

    def masks_at(thresholds):
        return {k: "".join("1" if prob[k][j] >= thresholds[j] else "0" for j in range(25)) for k in keys}

    results = {}
    plain = masks_at([0.5] * 25)
    results["bertimbau_t0.5"] = {s: summarize(reference_metrics(reference, plain, split[s])) for s in split}
    # Per-task thresholds chosen on the calibration split (max F1 against the reference's known cells).
    grid = np.linspace(0.05, 0.95, 19); tuned = []
    for j in range(25):
        best, best_t = -1.0, 0.5
        for t in grid:
            tp = fp = fn = 0
            for k in split["calibration"]:
                truth = reference[k][j]
                if truth == "2":
                    continue
                guess = prob[k][j] >= t
                tp += guess and truth == "1"; fp += guess and truth == "0"; fn += (not guess) and truth == "1"
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if f1 > best + 1e-9:
                best, best_t = f1, float(t)
        tuned.append(best_t)
    cal = masks_at(tuned)
    results["bertimbau_calibrated"] = {s: summarize(reference_metrics(reference, cal, split[s])) for s in split}
    results["bertimbau_calibrated"]["thresholds"] = dict(zip(V1_TASKS, tuned))
    muse_masks = {e["sample_id"]: muse_by_input[e["input_id"]]["mask"].replace("2", "0") for e in samples if e["input_id"] in muse_by_input}
    missing = [k for k in keys if k not in muse_masks]
    for k in missing:
        muse_masks[k] = "0" * 25
    results["muse_rescored"] = {s: summarize(reference_metrics(reference, muse_masks, split[s])) for s in split}
    results["muse_rescored"]["missing_predictions"] = len(missing)

    # Inference throughput on more documents (one GPU, bf16, 512 tokens).
    sample_texts = [texts[i] for i in tr[:2000]]
    torch.cuda.synchronize(); t2 = time.time(); predict(sample_texts, bs=64); torch.cuda.synchronize()
    speed = len(sample_texts) / (time.time() - t2)
    report = {
        "model": MODEL, "max_len": MAX_LEN, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "seed": SEED,
        "train_documents": len(tr), "heldout_documents": len(va), "teacher": "muse-glimmer-30b-fp8/named (v1, pilot bench+warmup, reference docs excluded)",
        "train_seconds": round(train_seconds, 1), "inference_docs_per_second_one_gpu": round(speed, 1),
        "reference_inference_seconds": round(infer_seconds, 2),
        "agreement_with_muse_heldout": agree, "results": results,
    }
    (OUT / "bertimbau_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    for name, value in results.items():
        t = value["test"]
        print(f"{name}: test P_cons {t['conservative_macro_precision']:.4f} R_cons {t['conservative_macro_recall']:.4f} "
              f"cov {t['coverage']:.3f} | 9 tarefas P {t['discriminative_conservative_precision']:.4f} R {t['discriminative_conservative_recall']:.4f}")
    print(f"train {train_seconds:.0f}s, inference {speed:.1f} docs/s on one GPU", flush=True)


if __name__ == "__main__":
    main()
