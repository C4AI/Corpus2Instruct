"""Embed one representative document per family: the topic map for dedup, clustering and quotas.

Article families are represented by their most prose-like rewrite (an
``article_pt`` version when the family has one); every other family has a
single member. Representatives are embedded with ``Qwen3-Embedding-0.6B`` on
their leading 512 tokens, one replica per GPU, in chunks saved as they finish,
so an interrupted run resumes from the last complete chunk.

A calibration sample (a second rewrite of a few thousand articles) is embedded
too: pairs of versions of the same article are the known near-duplicates the
dedup threshold is calibrated on.

vLLM 0.20 stops returning outputs for last-token pooling once prompts are
split across scheduler steps (chunked prefill), so the engine runs with
chunked prefill off and a token budget that holds whole prompts.
"""

from __future__ import annotations

import hashlib
import itertools
import multiprocessing
import os
import queue as queue_module
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from dataset_task_labeler.config import LabelerConfig
from dataset_task_labeler.paths import resolve_path
from dataset_task_labeler.selection import SELECTION_DIR
from dataset_task_labeler.selection.catalog import catalog_path, write_json, write_table
from dataset_task_labeler.selection.grouping import families_path
from dataset_task_labeler.source import source_root


EMBED_DIR = "embeddings"
REPRESENTATIVES_FILE = "representatives.parquet"
CALIBRATION_FILE = "calibration.parquet"
EMBED_SUMMARY = "embeddings.json"
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMBED_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
EMBED_TOKENS = 512
CHUNK_DOCS = 40_000
CALIBRATION_CHUNK = -1
# Rewrite styles from the most to the least prose-like; the first one a family has represents it.
STYLE_PREFERENCE = ("article_pt", "explanation_pt", "narrative_pt", "tutorial_pt", "faq_pt", "commentary_pt", "discussion_pt", "table_pt", "math_pt")


@dataclass(frozen=True)
class EmbedSettings:
    model: str = EMBED_MODEL
    revision: str | None = EMBED_REVISION
    max_tokens: int = EMBED_TOKENS
    chunk_docs: int = CHUNK_DOCS
    batch_docs: int = 1000
    calibration_families: int = 5000
    gpus: tuple[int, ...] = (0, 1, 2, 3)
    gpu_memory_utilization: float = 0.85
    stall_seconds: float = 1800.0
    """A GPU that finishes no chunk for this long is stopped; a rerun resumes its chunks."""
    seed: int = 20261128
    backend: str = "vllm"
    """``vllm`` on GPUs, or ``hash`` (deterministic vectors from the text, for tests)."""
    dimension: int = 1024


def embed_dir(work_dir: Path) -> Path:
    return work_dir / SELECTION_DIR / EMBED_DIR


def representatives_path(work_dir: Path) -> Path:
    return embed_dir(work_dir) / REPRESENTATIVES_FILE


def calibration_path(work_dir: Path) -> Path:
    return embed_dir(work_dir) / CALIBRATION_FILE


def choose_representatives(work_dir: Path, *, chunk_docs: int = CHUNK_DOCS, calibration_families: int = 5000, seed: int = 0) -> tuple[pa.Table, pa.Table]:
    """One input per family (ordered by shard and row), and a second rewrite for a sample of articles."""

    catalog = pq.read_table(catalog_path(work_dir), columns=["input_id", "shard_id", "row", "source", "style", "chars"])
    families = pq.read_table(families_path(work_dir), columns=["input_id", "family_id", "family_size"])
    if catalog["input_id"].to_pylist() != families["input_id"].to_pylist():
        raise RuntimeError("families.parquet does not match catalog.parquet; redo the families phase")
    rank_of = {style: position for position, style in enumerate(STYLE_PREFERENCE)}
    styles = catalog["style"].to_pylist()
    ranks = np.fromiter((rank_of.get(style, -1) for style in styles), dtype=np.int32, count=catalog.num_rows)
    family_ids = families["family_id"].to_numpy()
    input_ids = catalog["input_id"].to_numpy()
    order = np.lexsort((input_ids, ranks, family_ids))
    first = np.ones(len(order), dtype=bool)
    first[1:] = family_ids[order][1:] != family_ids[order][:-1]
    chosen = order[first]
    reps = catalog.take(pa.array(chosen)).append_column("family_id", pa.array(family_ids[chosen]))
    reps = reps.sort_by([("shard_id", "ascending"), ("row", "ascending")])
    reps = reps.append_column("chunk", pa.array(np.arange(reps.num_rows, dtype=np.int32) // max(1, chunk_docs)))

    # Calibration: for sampled multi-version families, another member than the representative.
    rng = np.random.default_rng(seed)
    is_rep = np.zeros(catalog.num_rows, dtype=bool)
    is_rep[chosen] = True
    sizes = families["family_size"].to_numpy()
    eligible_families = np.unique(family_ids[(sizes >= 2) & ~is_rep])
    picked = rng.choice(eligible_families, size=min(calibration_families, len(eligible_families)), replace=False) if len(eligible_families) else np.array([], dtype=np.int64)
    picked_set = set(picked.tolist())
    candidates: dict[int, list[int]] = {}
    for position in np.flatnonzero(~is_rep & np.isin(family_ids, picked)):
        candidates.setdefault(int(family_ids[position]), []).append(int(position))
    others = [rng.choice(candidates[family]) for family in sorted(picked_set) if family in candidates]
    calibration = catalog.take(pa.array(others, pa.int64())).append_column("family_id", pa.array(family_ids[others] if others else [], pa.int64()))
    calibration = calibration.sort_by([("shard_id", "ascending"), ("row", "ascending")])
    return reps, calibration


def _part(work_dir: Path, chunk: int) -> tuple[Path, Path]:
    base = embed_dir(work_dir) / ("calibration" if chunk == CALIBRATION_CHUNK else f"part-{chunk:05d}")
    return base.with_suffix(".npy"), base.with_suffix(".family.npy")


def _hash_vectors(texts: Sequence[str], dimension: int) -> np.ndarray:
    """Deterministic unit vectors from the text (test backend)."""

    vectors = np.empty((len(texts), dimension), dtype=np.float32)
    for position, text in enumerate(texts):
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
        vectors[position] = np.random.default_rng(seed).standard_normal(dimension)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _read_texts(root: str, shard_paths: dict[int, str], shard_ids: Sequence[int], rows: Sequence[int], max_chars: int) -> list[str]:
    texts: list[str] = []
    for shard_id, group in itertools.groupby(zip(shard_ids, rows, strict=True), key=lambda pair: pair[0]):
        positions = [row for _shard, row in group]
        column = pq.read_table(Path(root) / shard_paths[shard_id], columns=["text"]).take(pa.array(positions, pa.int64()))["text"]
        texts.extend((text or "")[:max_chars] for text in column.to_pylist())
    return texts


def _save(path: Path, array: np.ndarray) -> None:
    partial = path.with_name(path.name + ".partial.npy")
    np.save(partial, array)
    os.replace(partial, path)


def _worker(gpu: int, settings: EmbedSettings, work_dir: str, root: str, shard_paths: dict[int, str], model_cache: str, tasks: Any, events: Any) -> None:
    # A process group of its own lets the parent stop the vLLM engine process with it.
    os.setpgrp()
    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_CACHE=model_cache, HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", VLLM_NO_USAGE_STATS="1",
    )
    try:
        work = Path(work_dir)
        reps = pq.read_table(representatives_path(work), columns=["shard_id", "row", "family_id", "chunk"])
        chunk_of = reps["chunk"].to_numpy()
        llm = None
        if settings.backend == "vllm":
            from vllm import LLM

            llm = LLM(
                model=settings.model, revision=settings.revision, runner="pooling", max_model_len=settings.max_tokens,
                gpu_memory_utilization=settings.gpu_memory_utilization, seed=0,
                enable_chunked_prefill=False, enable_prefix_caching=False,
                max_num_batched_tokens=max(32_768, settings.max_tokens), max_num_seqs=256,
            )
        events.put(("ready", gpu, None))
        while True:
            try:
                chunk = tasks.get(timeout=2)
            except queue_module.Empty:
                break
            vectors_path, families_file = _part(work, chunk)
            if vectors_path.exists() and families_file.exists():
                events.put(("done", gpu, (chunk, 0, 0.0)))
                continue
            if chunk == CALIBRATION_CHUNK:
                part = pq.read_table(calibration_path(work), columns=["shard_id", "row", "family_id"])
            else:
                part = reps.take(pa.array(np.flatnonzero(chunk_of == chunk)))
            started = time.monotonic()
            # Several characters per token in Portuguese; the tokenizer cuts at max_tokens exactly.
            texts = _read_texts(root, shard_paths, part["shard_id"].to_pylist(), part["row"].to_pylist(), settings.max_tokens * 8)
            if llm is not None:
                vectors = np.empty((len(texts), settings.dimension), dtype=np.float32)
                for start in range(0, len(texts), settings.batch_docs):
                    outputs = llm.embed(
                        texts[start : start + settings.batch_docs], use_tqdm=False,
                        tokenization_kwargs={"truncation": True, "max_length": settings.max_tokens},
                    )
                    vectors[start : start + len(outputs)] = np.asarray([output.outputs.embedding for output in outputs], dtype=np.float32)
            else:
                vectors = _hash_vectors(texts, settings.dimension)
            _save(vectors_path, vectors.astype(np.float16))
            _save(families_file, part["family_id"].to_numpy())
            events.put(("done", gpu, (chunk, len(texts), time.monotonic() - started)))
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        events.put(("error", gpu, f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        events.put(("exit", gpu, None))


def _complete(work_dir: Path, chunks: Sequence[int]) -> list[int]:
    return [chunk for chunk in chunks if not all(path.exists() for path in _part(work_dir, chunk))]


def embed_representatives(
    work_dir: Path,
    config: LabelerConfig,
    *,
    settings: EmbedSettings | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Embed every family representative and the calibration sample; record the run in ``embeddings.json``."""

    from dataset_task_labeler.engine import terminate_group
    from dataset_task_labeler.state import RunState

    settings = settings or EmbedSettings()
    if not representatives_path(work_dir).exists():
        reps_table, calibration = choose_representatives(
            work_dir, chunk_docs=settings.chunk_docs, calibration_families=settings.calibration_families, seed=settings.seed
        )
        write_table(calibration, calibration_path(work_dir))
        write_table(reps_table, representatives_path(work_dir))
    reps = pq.read_table(representatives_path(work_dir), columns=["chunk"])
    chunks = [CALIBRATION_CHUNK, *sorted(set(reps["chunk"].to_pylist()))]
    missing = _complete(work_dir, chunks)
    log(f"embeddings: {reps.num_rows:,} representantes em {len(chunks) - 1} blocos e uma amostra de calibração; {len(missing)} a calcular".replace(",", "."))
    with RunState.open(work_dir, read_only=True) as state:
        shard_paths = {shard.shard_id: shard.path for shard in state.shards("train")}
    root = str(source_root(config.dataset, work_dir))
    errors: list[str] = []
    if missing:
        context = multiprocessing.get_context("spawn")
        tasks, events = context.Queue(), context.Queue()
        for chunk in missing:
            tasks.put(chunk)
        gpus = settings.gpus[: max(1, min(len(settings.gpus), len(missing)))]
        processes = {
            gpu: context.Process(
                target=_worker,
                args=(gpu, settings, str(work_dir), root, shard_paths, str(resolve_path(config.model_cache_dir)), tasks, events),
                # Not a daemon: vLLM starts its engine as a child process; the group is stopped explicitly.
                daemon=False,
            )
            for gpu in gpus
        }
        for process in processes.values():
            process.start()
        started = time.monotonic()
        last_seen = {gpu: started for gpu in gpus}
        alive = set(gpus)
        done = docs = 0
        while alive:
            try:
                kind, gpu, payload = events.get(timeout=30)
            except queue_module.Empty:
                kind, gpu, payload = None, None, None
            now = time.monotonic()
            if gpu is not None:
                last_seen[gpu] = now
            if kind == "done":
                done += 1
                docs += payload[1]
                log(f"embeddings: bloco {payload[0]} na GPU {gpu} ({done}/{len(missing)}; {docs / max(now - started, 1e-9):.0f} docs/s no total)")
            elif kind == "error":
                errors.append(f"GPU {gpu}: {payload}")
                log(f"embeddings: erro na GPU {gpu}: {payload}")
            elif kind == "exit":
                alive.discard(gpu)
            for other in list(alive):
                process = processes[other]
                if not process.is_alive():
                    alive.discard(other)
                elif now - last_seen[other] > settings.stall_seconds:
                    errors.append(f"GPU {other}: no chunk finished in {settings.stall_seconds:.0f} s")
                    log(f"embeddings: GPU {other} parada há {settings.stall_seconds:.0f} s; encerrando")
                    terminate_group(process, grace=10)
                    alive.discard(other)
        for process in processes.values():
            process.join(timeout=60)
            terminate_group(process, grace=10)
    incomplete = _complete(work_dir, chunks)
    if incomplete:
        raise RuntimeError(f"{len(incomplete)} embedding chunks are missing ({'; '.join(errors) or 'workers stopped'}); run again to resume")
    summary = {
        "model": settings.model, "revision": settings.revision, "max_tokens": settings.max_tokens, "backend": settings.backend,
        "representatives": reps.num_rows, "chunks": len(chunks) - 1,
        "calibration_pairs": int(np.load(_part(work_dir, CALIBRATION_CHUNK)[1]).shape[0]),
        "dimension": int(np.load(_part(work_dir, 0)[0], mmap_mode="r").shape[1]),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(summary, embed_dir(work_dir) / EMBED_SUMMARY)
    return summary


def load_embeddings(work_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """All representative vectors (float16, unit norm) and the family id of each row."""

    reps = pq.read_table(representatives_path(work_dir), columns=["chunk"])
    chunks = sorted(set(reps["chunk"].to_pylist()))
    return (
        np.concatenate([np.load(_part(work_dir, chunk)[0]) for chunk in chunks]),
        np.concatenate([np.load(_part(work_dir, chunk)[1]) for chunk in chunks]),
    )


def load_calibration(work_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vectors of the second rewrites and the family id of each."""

    vectors_path, families_file = _part(work_dir, CALIBRATION_CHUNK)
    return np.load(vectors_path), np.load(families_file)
