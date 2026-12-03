"""Compare output formats for the 25-task labeler on the same documents (one GPU)."""
import json, os, re, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["HF_HUB_CACHE"] = "/home/matheuscm/sft-dataset-creator/.cache/sft-dataset-creator/models"
os.environ["HF_HUB_OFFLINE"] = "1"
from pathlib import Path


def main():
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    from dataset_task_labeler.config import load_config
    from dataset_task_labeler.prompts import PromptRenderer, document_block, _SYSTEM_HEADER, _USER_TEMPLATE
    from dataset_task_labeler.taxonomy import RUBRICS, TASK_NAMES, parse_mask, parse_ids, output_regex
    from dataset_task_labeler.pilot import _documents_for
    from dataset_task_labeler.state import RunState
    import dataset_task_labeler.prompts as P

    work_dir = Path("runs/carolina-task-labels-v1")
    config = load_config(work_dir)
    model = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-8B-FP8"
    rev = sys.argv[2] if len(sys.argv) > 2 else "220b46e3b2180893580a4454f21f22d3ebb187d3"
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    samples = json.loads((work_dir / "pilot/phases/samples.json").read_text())
    with RunState.open(work_dir, read_only=True) as state:
        ids = samples["benchmark"][:count]
        docs = _documents_for(work_dir, config, state, ids)
    documents = [docs[i] for i in ids if len(docs[i]) < 30000]
    llm = LLM(model=model, revision=rev, max_model_len=16384, max_num_seqs=32, gpu_memory_utilization=0.9,
              enable_prefix_caching=True, download_dir=os.environ["HF_HUB_CACHE"], seed=0)
    tok = llm.get_tokenizer()

    # Anchored formats: the grammar fixes the task label; the model only writes the digit.
    named_lines = "\n".join(f"{r.name}=[012]" for r in RUBRICS)
    formats = {
        "mask": (P._OUTPUT_RULES["mask"], P._REMINDERS["mask"], output_regex("mask")),
        "ids": (P._OUTPUT_RULES["ids"], P._REMINDERS["ids"], output_regex("ids")),
        "named": (
            "Formato da resposta: 25 linhas, uma por tarefa e na ordem das tarefas, no formato nome=dígito "
            "(0, 1 ou 2), sem espaços.",
            "Responda com as 25 linhas nome=dígito, na ordem das tarefas 1 a 25.",
            named_lines,
        ),
    }

    def rendered(rule, reminder):
        lines = [_SYSTEM_HEADER] + [f"{r.number}. {r.name}: {r.criterion}" for r in RUBRICS] + ["", rule]
        system = "\n".join(lines)
        out = []
        for d in documents:
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": _USER_TEMPLATE.format(document=d, reminder=reminder)}]
            out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        return out

    report = {}
    for name, (rule, reminder, regex) in formats.items():
        prompts = rendered(rule, reminder)
        params = SamplingParams(temperature=0.0, max_tokens=200, structured_outputs=StructuredOutputsParams(regex=regex))
        t0 = time.time()
        outs = llm.generate(prompts, params, use_tqdm=False)
        dt = time.time() - t0
        masks = []
        for o in outs:
            text = o.outputs[0].text
            if name == "mask":
                masks.append(parse_mask(text))
            elif name == "ids":
                masks.append(parse_ids(text))
            else:
                masks.append("".join(line.split("=")[1] for line in text.strip().splitlines()))
        rates = {t: sum(m[i] in "12" for m in masks) / len(masks) for i, t in enumerate(TASK_NAMES)}
        constant = sum(len(set(m)) == 1 for m in masks) / len(masks)
        gen = sum(len(o.outputs[0].token_ids) for o in outs) / len(outs)
        report[name] = {"docs_per_s": len(outs) / dt, "constant_masks": constant, "mean_out_tokens": gen,
                        "rates": {k: round(v, 2) for k, v in rates.items()},
                        "examples": [o.outputs[0].text.replace("\n", " ")[:160] for o in outs[:4]]}
        print(name, json.dumps(report[name], ensure_ascii=False), flush=True)
    Path(os.environ.get("PROBE_OUT", "/tmp/claude-1012/-home-matheuscm-sft-dataset-creator/e19dd852-f9db-4616-aa10-b841267d0770/scratchpad/format_probe.json")).write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
