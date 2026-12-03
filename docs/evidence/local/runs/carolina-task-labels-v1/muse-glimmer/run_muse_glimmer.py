"""Label the pilot's annotation sample (and the reviewer benchmark) with Muse Glimmer 30B.

Same classifier input, prompt, output grammar and greedy decoding as the
pilot's ``named`` candidates; the answer is written directly on the model's
final channel (no reasoning). Runs in .venv-muse-glimmer (vLLM 0.28, which is
the first validated release for this architecture), outside the pinned
vLLM 0.20 environment of the main pipeline.

Usage: .venv-muse-glimmer/bin/python runs/carolina-task-labels-v1/muse-glimmer/run_muse_glimmer.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/home/matheuscm/sft-dataset-creator")
WORK = ROOT / "runs" / "carolina-task-labels-v1"
OUT = WORK / "muse-glimmer"
MODEL = "RedHatAI/Muse-Glimmer-30B-FP8-block"
CACHE = ROOT / ".cache" / "sft-dataset-creator" / "models"
MAX_MODEL_LEN = 131_072
MAX_TOKENS = 192
OUTPUT_FORMAT = "named"
ANSWER_HEADER = " to=user<|message|>"  # final channel; skips the reasoning channel (to=self)

os.environ.update({
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "CUDA_VISIBLE_DEVICES": "0,1,2,3",
    "HF_HUB_CACHE": str(CACHE),
    "HF_HUB_OFFLINE": "1",
    "NCCL_P2P_DISABLE": "1",  # P2P between GPUs hangs on this host (see tool README)
    "TOKENIZERS_PARALLELISM": "true",
})


def main() -> None:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import StructuredOutputsParams

    from dataset_task_labeler.config import load_config
    from dataset_task_labeler.pilot import _documents_for
    from dataset_task_labeler.prompts import PromptRenderer, RenderedPrompt
    from dataset_task_labeler.state import RunState
    from dataset_task_labeler.taxonomy import InvalidLabelOutput, output_regex, parse_output

    config = load_config(WORK)
    sample = [json.loads(line) for line in (WORK / "pilot" / "annotation" / "sample.jsonl").open()]
    phases = WORK / "pilot" / "phases"
    review_bench = json.loads((phases / "samples.json").read_text())["review_benchmark"]
    groups = {"annotation": [entry["input_id"] for entry in sample], "review_bench": [int(value) for value in review_bench]}
    sample_ids = {entry["input_id"]: entry["sample_id"] for entry in sample}
    with RunState.open(WORK, read_only=True) as state:
        wanted = sorted({value for values in groups.values() for value in values})
        documents = _documents_for(WORK, config, state, wanted)
    missing = [value for value in wanted if value not in documents]
    if missing:
        raise SystemExit(f"documents not found for {len(missing)} inputs")

    llm = LLM(
        model=MODEL,
        tokenizer=MODEL,
        download_dir=str(CACHE),
        tensor_parallel_size=4,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=32,
        max_num_batched_tokens=16_384,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        language_model_only=True,
        disable_custom_all_reduce=True,
        seed=0,
    )
    tokenizer = llm.get_tokenizer()
    renderer = PromptRenderer(tokenizer, OUTPUT_FORMAT, chat_template_kwargs={"reasoning_strength": "low"})
    header = list(tokenizer.encode(ANSWER_HEADER, add_special_tokens=False))
    renderer.suffix_ids = [*renderer.suffix_ids, *header]
    renderer.overhead_tokens = len(renderer.prefix_ids) + len(renderer.suffix_ids)
    print("prompt suffix:", repr(renderer.suffix_text + ANSWER_HEADER), "header tokens:", tokenizer.convert_ids_to_tokens(header), flush=True)
    print("prefix tokens:", len(renderer.prefix_ids), flush=True)
    budget = MAX_MODEL_LEN - MAX_TOKENS
    params = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_TOKENS,
        structured_outputs=StructuredOutputsParams(regex=output_regex(OUTPUT_FORMAT)),
    )

    started = time.monotonic()
    llm.generate([TokensPrompt(prompt_token_ids=renderer.warmup_prompt())], params, use_tqdm=False)
    print(f"warmup {time.monotonic() - started:.1f} s", flush=True)

    summary = {"model": MODEL, "vllm": __import__("vllm").__version__, "output_format": OUTPUT_FORMAT, "max_model_len": MAX_MODEL_LEN, "groups": {}}
    with (OUT / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for group, input_ids in groups.items():
            prompts: list[RenderedPrompt] = renderer.render_many([documents[value] for value in input_ids])
            truncated = [prompt.total_tokens > budget for prompt in prompts]
            prompts = [renderer.truncate(prompt, budget) if cut else prompt for prompt, cut in zip(prompts, truncated, strict=True)]
            started = time.monotonic()
            outputs = llm.generate([TokensPrompt(prompt_token_ids=prompt.token_ids) for prompt in prompts], params, use_tqdm=True)
            seconds = time.monotonic() - started
            invalid = 0
            for input_id, prompt, cut, output in zip(input_ids, prompts, truncated, outputs, strict=True):
                text = output.outputs[0].text
                try:
                    mask, status, error = parse_output(text, OUTPUT_FORMAT), "ok", None
                except InvalidLabelOutput as exc:
                    mask, status, error = None, "error", str(exc)
                    invalid += 1
                handle.write(json.dumps({
                    "group": group, "input_id": input_id, "sample_id": sample_ids.get(input_id),
                    "status": status, "mask": mask, "raw": text, "error": error,
                    "prompt_tokens": prompt.total_tokens, "output_tokens": len(output.outputs[0].token_ids), "truncated": cut,
                }, ensure_ascii=False) + "\n")
            tokens = sum(prompt.total_tokens for prompt in prompts)
            summary["groups"][group] = {
                "docs": len(prompts), "seconds": seconds, "docs_per_second": len(prompts) / seconds,
                "prompt_tokens_per_second": tokens / seconds, "invalid_outputs": invalid, "truncated": sum(truncated),
            }
            print(group, json.dumps(summary["groups"][group]), flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
