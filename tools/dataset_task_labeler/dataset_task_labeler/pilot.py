"""Pilot: throughput sweep and benchmarks, annotation package, gold evaluation and decision.

Phases are resumable: each one writes ``pilot/phases/<phase>.json`` and is
skipped when that file exists. ``--gold`` evaluates the adjudicated sample and
records the configuration the full run must use.
"""

from __future__ import annotations

import csv
import itertools
import json
import random
import statistics
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataset_task_labeler.config import EngineConfig, LabelerConfig, save_config
from dataset_task_labeler.engine import Coordinator, Item, NullUI, RunUI, SignalGuard, StopFlag, ensure_models, prepare
from dataset_task_labeler.families import group_families, split_by_family
from dataset_task_labeler.paths import resolve_path
from dataset_task_labeler.metrics import empty_list_audit, macro, task_metrics
from dataset_task_labeler.prompts import CharTokenizer
from dataset_task_labeler.source import ShardInfo, read_documents, source_root
from dataset_task_labeler.state import PendingItem, ResultRecord, RunLock, RunState
from dataset_task_labeler.taxonomy import RUBRICS, TASK_NAMES, UNCERTAIN, merge_review


PILOT_DIR = "pilot"
DECISION_FILE = "decision.json"
ANNOTATION_DIR = "annotation"
PHASES = ("samples", "sweep", "candidates", "review", "annotation", "report")


# -- helpers -------------------------------------------------------------------


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _quantiles(values: Sequence[int]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)

    def pick(fraction: float) -> float:
        return float(ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))])

    return {"mean": float(statistics.fmean(ordered)), "p50": pick(0.5), "p90": pick(0.9), "p99": pick(0.99), "max": float(ordered[-1])}


class GpuSampler:
    """Poll ``nvidia-smi`` for memory, utilization and power while a run lasts."""

    def __init__(self, interval: float = 5.0) -> None:
        self.interval = interval
        self.samples: list[list[tuple[int, float, float, float]]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _poll(self) -> list[tuple[int, float, float, float]]:
        try:
            output = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        rows = []
        for line in output.strip().splitlines():
            parts = [part.strip() for part in line.split(",")]
            try:
                rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
            except (ValueError, IndexError):
                continue
        return rows

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            rows = self._poll()
            if rows:
                self.samples.append(rows)

    def __enter__(self) -> GpuSampler:
        self._thread.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self._stop.set()
        self._thread.join(timeout=15)

    def summary(self) -> dict[str, Any]:
        per_gpu: dict[int, dict[str, list[float]]] = {}
        for rows in self.samples:
            for index, memory, utilization, power in rows:
                entry = per_gpu.setdefault(index, {"memory": [], "utilization": [], "power": []})
                entry["memory"].append(memory)
                entry["utilization"].append(utilization)
                entry["power"].append(power)
        return {
            str(index): {
                "max_memory_mib": max(values["memory"]),
                "mean_utilization": statistics.fmean(values["utilization"]),
                "mean_power_w": statistics.fmean(values["power"]),
            }
            for index, values in sorted(per_gpu.items())
        }


@dataclass
class _Group:
    name: str
    items: list[PendingItem]


class _QuietUI:
    """Forward messages but not progress: parallel sweeps must not fight over one bar."""

    def __init__(self, ui: RunUI, prefix: str) -> None:
        self.ui = ui
        self.prefix = prefix

    def log(self, message: str) -> None:
        self.ui.log(f"{self.prefix}: {message}")

    def update(self, snapshot: dict[str, Any]) -> None:
        return None


def _ordered(groups: Sequence[_Group]) -> tuple[list[PendingItem], dict[int, str]]:
    ordered: list[PendingItem] = []
    owner: dict[int, str] = {}
    for group in groups:
        for item in sorted(group.items, key=lambda entry: (entry.shard_id, entry.row)):
            if item.input_id in owner:
                continue
            owner[item.input_id] = group.name
            ordered.append(item)
    return ordered, owner


def measure(
    *,
    work_dir: Path,
    config: LabelerConfig,
    engine: EngineConfig,
    groups: Sequence[_Group],
    shards: dict[int, ShardInfo],
    run_name: str,
    ui: RunUI,
    stop: StopFlag,
    sample_gpus: bool = True,
    truncate_overflow: bool = False,
) -> dict[str, Any]:
    """Label ordered groups with one engine and time each group.

    Results go to a run-local database under ``pilot/runs`` (so the writing
    cost is part of the measurement) and to ``pilot/predictions``.
    """

    items, owner = _ordered(groups)
    # Production blocks hold ~4,000 rows; a 10,000-row benchmark needs smaller
    # blocks or some replicas would sit idle. About eight blocks per replica.
    block_rows = max(32, min(config.block_rows, len(items) // (8 * len(engine.replicas)) or 32))
    config = config.model_copy(update={"block_rows": block_rows})
    database = work_dir / PILOT_DIR / "runs" / f"{run_name.replace('/', '_')}.db"
    if database.exists():
        database.unlink()
    database.parent.mkdir(parents=True, exist_ok=True)
    events: list[tuple[float, int, ResultRecord]] = []
    lock = threading.Lock()

    def on_result(item: Item, record: ResultRecord) -> None:
        with lock:
            events.append((time.monotonic(), item.input_id, record))

    sampler = GpuSampler() if sample_gpus else None
    with RunState(database) as pilot_state:
        fp_id = pilot_state.fingerprint_id("pilot", f"{run_name}:{engine.label_fingerprint(config.dataset.revision)}", engine.model_dump(mode="json"))
        coordinator = Coordinator(
            work_dir=work_dir,
            config=config,
            state=pilot_state,
            stage="pilot",
            engine=engine,
            fp_id=fp_id,
            items=items,
            shards=shards,
            ui=ui,
            stop=stop,
            on_result=on_result,
            truncate_overflow=truncate_overflow,
            log_name=f"pilot-{run_name}",
        )
        started = time.monotonic()
        if sampler is not None:
            with sampler:
                summary = coordinator.run()
        else:
            summary = coordinator.run()
        finished = time.monotonic()
    predictions = {
        input_id: {"status": record.status, "mask": record.mask, "prompt_tokens": record.prompt_tokens, "error": record.error}
        for _moment, input_id, record in events
    }
    prediction_path = work_dir / PILOT_DIR / "predictions" / f"{run_name.replace('/', '_')}.jsonl"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    with prediction_path.open("w", encoding="utf-8") as handle:
        for input_id, value in sorted(predictions.items()):
            handle.write(json.dumps({"input_id": input_id, "group": owner.get(input_id), **value}) + "\n")
    timing: dict[str, Any] = {}
    previous_end: float | None = None
    for group in groups:
        moments = sorted(moment for moment, input_id, _record in events if owner.get(input_id) == group.name)
        if not moments:
            continue
        start = previous_end if previous_end is not None else started
        end = moments[-1]
        count = len(moments)
        records = [record for _moment, input_id, record in events if owner.get(input_id) == group.name]
        tokens = [record.prompt_tokens for record in records if record.prompt_tokens]
        timing[group.name] = {
            "docs": count,
            "seconds": end - start,
            "docs_per_second": count / (end - start) if end > start else None,
            "prompt_tokens_per_second": (sum(tokens) / (end - start)) if end > start and tokens else None,
            "prompt_tokens": _quantiles(tokens),
            "statuses": dict(Counter(record.status for record in records)),
            "review_fraction": (
                sum(1 for record in records if record.status == "ok" and UNCERTAIN in (record.mask or "")) / count if count else None
            ),
            "long_fraction": sum(1 for record in records if record.status == "long") / count if count else None,
            "task_rates": {
                name: sum(1 for record in records if record.status == "ok" and record.mask and record.mask[index] in "12") / count
                for index, name in enumerate(TASK_NAMES)
            },
            "uncertain_rates": {
                name: sum(1 for record in records if record.status == "ok" and record.mask and record.mask[index] == "2") / count
                for index, name in enumerate(TASK_NAMES)
            },
        }
        previous_end = end
    worker_metrics = [worker.get("metrics", {}) for worker in summary.workers]
    queries = sum(metric.get("prefix_cache_queries", 0) for metric in worker_metrics)
    hits = sum(metric.get("prefix_cache_hits", 0) for metric in worker_metrics)
    return {
        "run": run_name,
        "engine": engine.model_dump(mode="json"),
        "label_fingerprint": engine.label_fingerprint(config.dataset.revision),
        "interrupted": summary.interrupted,
        "elapsed_seconds": finished - started,
        "groups": timing,
        "prefix_cache_hit_rate": hits / queries if queries else None,
        "preemptions": sum(metric.get("preemptions", 0) for metric in worker_metrics),
        "invalid_outputs": sum(1 for value in predictions.values() if value["status"] == "error"),
        "workers": summary.workers,
        "gpus": sampler.summary() if sampler is not None else {},
        "predictions": str(prediction_path),
    }


def load_predictions(path: str | Path) -> dict[int, dict[str, Any]]:
    """Read a predictions file; paths recorded by a renamed checkout go through the path map."""

    found: dict[int, dict[str, Any]] = {}
    with Path(resolve_path(path)).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                found[int(value["input_id"])] = value
    return found


# -- samples ---------------------------------------------------------------------


def _tokenizer(config: LabelerConfig) -> Any:
    if config.primary.backend == "fake":
        return CharTokenizer()
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        resolve_path(config.primary.tokenizer or config.primary.model),
        revision=config.primary.revision,
        cache_dir=str(resolve_path(Path(config.model_cache_dir).expanduser()).resolve()),
    )


def _documents_for(work_dir: Path, config: LabelerConfig, state: RunState, input_ids: Sequence[int]) -> dict[int, str]:
    root = source_root(config.dataset, work_dir)
    shards = {shard.shard_id: shard for shard in state.shards()}
    found: dict[int, str] = {}
    items = state.items_for(input_ids)
    for shard_id, group in itertools.groupby(items, key=lambda item: item.shard_id):
        rows = list(group)
        documents = read_documents(shards[shard_id].local_path(root), config.dataset, [item.row for item in rows])
        for item, document in zip(rows, documents, strict=True):
            found[item.input_id] = document
    return found


def _band(tokens: int, bands: Sequence[int]) -> int:
    for index, upper in enumerate(bands):
        if tokens <= upper:
            return index
    return len(bands)


def draw_samples(work_dir: Path, config: LabelerConfig, state: RunState, *, ui: RunUI) -> dict[str, Any]:
    pilot = config.pilot
    rng = random.Random(pilot.seed)
    total = state.max_input_id()
    wanted = pilot.warmup_rows + pilot.benchmark_rows
    if total < wanted:
        raise ValueError(f"corpus has {total} distinct inputs, fewer than the {wanted} the pilot needs")
    shard_list = state.shards(config.dataset.label_splits[0])
    seen: set[int] = set()

    def contiguous(count: int) -> list[int]:
        # Consecutive rows from random positions: real rows, read the way the
        # full run reads them (sequentially), so the benchmark is representative.
        picked: list[int] = []
        while len(picked) < count:
            shard = rng.choice(shard_list)
            size = min(pilot.benchmark_chunk_rows, count - len(picked), shard.num_rows)
            start = rng.randrange(0, shard.num_rows - size + 1)
            for input_id in state.inputs_in_rows(shard.shard_id, start, start + size):
                if input_id not in seen and len(picked) < count:
                    seen.add(input_id)
                    picked.append(input_id)
        return picked

    warmup = contiguous(pilot.warmup_rows)
    benchmark = contiguous(pilot.benchmark_rows)
    drawn = warmup + benchmark
    review = rng.sample(benchmark, min(pilot.review_benchmark_rows, len(benchmark)))
    sweep = benchmark[: pilot.sweep_rows]

    # Stratified core sample: equal share per stratum, then per length band.
    by_stratum = state.input_ids_by_stratum()
    names = state.strata()
    taken = set(drawn)
    pool: dict[int, list[int]] = {}
    for stratum_id, ids in sorted(by_stratum.items()):
        available = [value for value in ids if value not in taken]
        pool[stratum_id] = rng.sample(available, min(len(available), 1_500))
    tokenizer = _tokenizer(config)
    documents = _documents_for(work_dir, config, state, [value for ids in pool.values() for value in ids])
    keys = list(documents)
    counts = [len(ids) for ids in tokenizer([documents[key] for key in keys], add_special_tokens=False)["input_ids"]]
    tokens = dict(zip(keys, counts, strict=True))
    strata_ids = sorted(pool)
    shares = [pilot.annotation_docs // len(strata_ids)] * len(strata_ids)
    for index in range(pilot.annotation_docs - sum(shares)):
        shares[index] += 1
    core: list[dict[str, Any]] = []
    band_count = len(pilot.length_bands) + 1
    for stratum_id, share in zip(strata_ids, shares, strict=True):
        cells: dict[int, list[int]] = {band: [] for band in range(band_count)}
        for value in pool[stratum_id]:
            cells[_band(tokens[value], pilot.length_bands)].append(value)
        quota = {band: share // band_count for band in range(band_count)}
        for band in range(share - sum(quota.values())):
            quota[band] += 1
        chosen: dict[int, list[int]] = {}
        deficit = 0
        for band in range(band_count):
            chosen[band] = cells[band][: quota[band]]
            deficit += quota[band] - len(chosen[band])
        for band in sorted(range(band_count), key=lambda key: -len(cells[key])):
            if deficit <= 0:
                break
            extra = cells[band][len(chosen[band]) : len(chosen[band]) + deficit]
            chosen[band].extend(extra)
            deficit -= len(extra)
        for band, values in chosen.items():
            for value in values:
                core.append({"input_id": value, "stratum": names.get(stratum_id, ""), "tokens": tokens[value], "band": band, "origin": "core"})
    ui.log(f"amostras: {len(warmup)} aquecimento, {len(benchmark)} benchmark, {len(core)} anotação (núcleo)")
    return {
        "seed": pilot.seed,
        "warmup": warmup,
        "benchmark": benchmark,
        "sweep": sweep,
        "review_benchmark": review,
        "core": core,
        "length_bands": list(pilot.length_bands),
    }


# -- phases ----------------------------------------------------------------------


def _model_key(candidate: str) -> str:
    return candidate.split("/", 1)[0]


def _gpus(config: LabelerConfig) -> list[int]:
    return sorted({gpu for group in config.primary.replicas for gpu in group})


def run_sweep(work_dir: Path, config: LabelerConfig, state: RunState, samples: dict[str, Any], shards: dict[int, ShardInfo], *, ui: RunUI, stop: StopFlag) -> dict[str, Any]:
    pilot = config.pilot
    models = list(dict.fromkeys(_model_key(name) for name in pilot.candidates))
    jobs: list[tuple[str, EngineConfig]] = []
    for model in models:
        base = config.candidate_models[f"{model}/{pilot.sweep_format}"]
        for seqs, budget in itertools.product(pilot.sweep_max_num_seqs, pilot.sweep_max_num_batched_tokens):
            jobs.append((f"sweep/{model}/s{seqs}-b{budget}", base.model_copy(update={"max_num_seqs": seqs, "max_num_batched_tokens": budget})))
    ensure_models(config, [engine for _name, engine in jobs], ui=ui)
    sweep_items = state.items_for(samples["sweep"])
    warm_count = min(64, max(1, len(sweep_items) // 10))
    warm = sweep_items[:warm_count]
    bench = sweep_items[warm_count:]
    gpus = _gpus(config)
    results: dict[str, Any] = {}
    errors: list[str] = []
    pending = list(jobs)
    ui.log(f"varredura: {len(jobs)} configurações, {len(gpus)} em paralelo, {len(bench)} documentos cada")

    def work(gpu: int, name: str, engine: EngineConfig) -> None:
        try:
            single = engine.model_copy(update={"replicas": ((gpu,),), "name": name})
            results[name] = measure(
                work_dir=work_dir,
                config=config,
                engine=single,
                groups=[_Group("warmup", warm), _Group("bench", bench)],
                shards=shards,
                run_name=name,
                ui=_QuietUI(ui, name),
                stop=stop,
                sample_gpus=False,
            )
        except Exception as exc:  # noqa: BLE001 - one failed setting must not stop the sweep
            errors.append(f"{name}: {exc}")
            results[name] = {"run": name, "error": str(exc)}

    while pending and not stop.requested:
        wave = pending[: len(gpus)]
        pending = pending[len(gpus) :]
        threads = [threading.Thread(target=work, args=(gpu, name, engine), name=name) for gpu, (name, engine) in zip(gpus, wave)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    best: dict[str, Any] = {}
    for model in models:
        rows = []
        for name, result in results.items():
            if not name.startswith(f"sweep/{model}/") or "error" in result:
                continue
            rate = (result["groups"].get("bench") or {}).get("docs_per_second")
            if rate:
                rows.append((rate, result["engine"]["max_num_seqs"], result["engine"]["max_num_batched_tokens"], name))
        if rows:
            rate, seqs, budget, name = max(rows)
            best[model] = {"max_num_seqs": seqs, "max_num_batched_tokens": budget, "docs_per_second_per_replica": rate, "run": name}
    return {"results": results, "best": best, "errors": errors}


def _tuned(config: LabelerConfig, candidate: str, sweep: dict[str, Any] | None) -> EngineConfig:
    engine = config.candidate_models[candidate]
    best = (sweep or {}).get("best", {}).get(_model_key(candidate))
    if best:
        engine = engine.model_copy(update={"max_num_seqs": best["max_num_seqs"], "max_num_batched_tokens": best["max_num_batched_tokens"]})
    return engine


def run_candidates(work_dir: Path, config: LabelerConfig, state: RunState, samples: dict[str, Any], sweep: dict[str, Any] | None, shards: dict[int, ShardInfo], *, ui: RunUI, stop: StopFlag, done: dict[str, Any]) -> dict[str, Any]:
    warm = state.items_for(samples["warmup"])
    bench = state.items_for(samples["benchmark"])
    core = state.items_for([entry["input_id"] for entry in samples["core"]])
    results = dict(done)
    for candidate in config.pilot.candidates:
        if candidate in results or stop.requested:
            continue
        engine = _tuned(config, candidate, sweep)
        ensure_models(config, [engine], ui=ui)
        ui.log(f"benchmark {candidate}: {len(bench)} linhas após {len(warm)} de aquecimento")
        results[candidate] = measure(
            work_dir=work_dir,
            config=config,
            engine=engine,
            groups=[_Group("warmup", warm), _Group("bench", bench), _Group("annotation", core)],
            shards=shards,
            run_name=f"candidate/{candidate}",
            ui=ui,
            stop=stop,
        )
        _write_json(work_dir / PILOT_DIR / "phases" / "candidates.partial.json", results)
    return results


def rare_tasks(config: LabelerConfig, candidates: dict[str, Any]) -> list[str]:
    default = config.pilot.candidates[0]
    rates = candidates[default]["groups"]["bench"]["task_rates"]
    rare = sorted((rate, name) for name, rate in rates.items() if rate < config.pilot.rare_task_rate)
    return [name for _rate, name in rare[: config.pilot.rare_task_max_tasks]]


def enrichment_pool(config: LabelerConfig, candidates: dict[str, Any], samples: dict[str, Any], tasks: Sequence[str]) -> dict[str, list[int]]:
    default = config.pilot.candidates[0]
    predictions = load_predictions(candidates[default]["predictions"])
    benchmark = set(samples["benchmark"])
    rng = random.Random(config.pilot.seed + 1)
    pool: dict[str, list[int]] = {}
    for name in tasks:
        index = TASK_NAMES.index(name)
        hits = sorted(
            input_id
            for input_id, value in predictions.items()
            if input_id in benchmark and value["status"] == "ok" and value["mask"] and value["mask"][index] in "12"
        )
        pool[name] = rng.sample(hits, min(len(hits), 3 * config.pilot.rare_task_extra_docs))
    return pool


def run_review(work_dir: Path, config: LabelerConfig, state: RunState, samples: dict[str, Any], candidates: dict[str, Any], shards: dict[int, ShardInfo], *, ui: RunUI, stop: StopFlag, done: dict[str, Any]) -> dict[str, Any]:
    results = dict(done)
    warm = state.items_for(samples["warmup"][:32])
    review_bench = state.items_for(samples["review_benchmark"])
    default = config.pilot.candidates[0]
    default_predictions = load_predictions(candidates[default]["predictions"])
    long_ids = sorted(input_id for input_id, value in default_predictions.items() if value["status"] == "long")
    tasks = rare_tasks(config, candidates)
    pool = enrichment_pool(config, candidates, samples, tasks)
    core = state.items_for([entry["input_id"] for entry in samples["core"]])
    pool_items = state.items_for(sorted({value for values in pool.values() for value in values}))
    for position, name in enumerate(config.pilot.review_candidates):
        if name in results or stop.requested:
            continue
        engine = config.candidate_models[name]
        ensure_models(config, [engine], ui=ui)
        groups = [_Group("warmup", warm), _Group("review_bench", review_bench)]
        if position == 0:
            groups += [
                _Group("long", state.items_for(long_ids)),
                _Group("annotation", core),
                _Group("enrichment_pool", pool_items),
            ]
        ui.log(f"revisor {name}: {sum(len(group.items) for group in groups)} documentos")
        try:
            results[name] = measure(
                work_dir=work_dir,
                config=config,
                engine=engine,
                groups=groups,
                shards=shards,
                run_name=f"review/{name}",
                ui=ui,
                stop=stop,
                truncate_overflow=True,
            )
        except RuntimeError as exc:
            if position == 0:
                raise
            # Only the reference layout is required; another layout that does
            # not fit (e.g. two TP=2 replicas) is reported, not fatal.
            ui.log(f"revisor {name} falhou: {exc}")
            results[name] = {"run": name, "error": str(exc)}
        _write_json(work_dir / PILOT_DIR / "phases" / "review.partial.json", results)
    results["rare_tasks"] = tasks
    results["enrichment_pool"] = pool
    results["long_ids"] = long_ids
    return results


def _reference_run(config: LabelerConfig, review: dict[str, Any]) -> dict[str, Any]:
    return review[config.pilot.review_candidates[0]]


def build_annotation(work_dir: Path, config: LabelerConfig, state: RunState, samples: dict[str, Any], review: dict[str, Any], *, ui: RunUI) -> dict[str, Any]:
    pilot = config.pilot
    rng = random.Random(pilot.seed + 2)
    reference = load_predictions(_reference_run(config, review)["predictions"])
    core_ids = {entry["input_id"] for entry in samples["core"]}
    entries = [dict(entry) for entry in samples["core"]]
    chosen = set(core_ids)
    for task in review["rare_tasks"]:
        index = TASK_NAMES.index(task)
        pool = [value for value in review["enrichment_pool"].get(task, []) if value not in chosen]
        confirmed = [value for value in pool if (reference.get(value) or {}).get("mask") and reference[value]["mask"][index] == "1"]
        rest = [value for value in pool if value not in confirmed]
        half = pilot.rare_task_extra_docs // 2
        picked = rng.sample(confirmed, min(len(confirmed), half))
        picked += rng.sample(rest, min(len(rest), pilot.rare_task_extra_docs - len(picked)))
        for value in picked:
            chosen.add(value)
            entries.append({"input_id": value, "origin": f"enrichment:{task}"})
    documents = _documents_for(work_dir, config, state, [entry["input_id"] for entry in entries])
    tokenizer = _tokenizer(config)
    strata = state.strata_for([entry["input_id"] for entry in entries])
    for entry in entries:
        if "tokens" not in entry:
            entry["tokens"] = len(tokenizer([documents[entry["input_id"]]], add_special_tokens=False)["input_ids"][0])
            entry["band"] = _band(entry["tokens"], pilot.length_bands)
            entry["stratum"] = strata.get(entry["input_id"], "")
    rng.shuffle(entries)
    for number, entry in enumerate(entries, start=1):
        entry["sample_id"] = f"a{number:04d}"
    families = group_families({entry["sample_id"]: documents[entry["input_id"]] for entry in entries})
    splits = split_by_family(families, calibration_fraction=pilot.calibration_fraction, seed=pilot.seed)
    items = {item.input_id: item for item in state.items_for([entry["input_id"] for entry in entries])}
    shards = {shard.shard_id: shard for shard in state.shards()}
    for entry in entries:
        item = items[entry["input_id"]]
        shard = shards[item.shard_id]
        entry.update(
            {
                "family": families[entry["sample_id"]],
                "split": splits[entry["sample_id"]],
                "shard": shard.path,
                "row": item.row,
                "global_row": shard.row_offset + item.row,
            }
        )
    write_annotation_package(work_dir / PILOT_DIR / ANNOTATION_DIR, entries, documents)
    ui.log(f"pacote de anotação: {len(entries)} documentos em {work_dir / PILOT_DIR / ANNOTATION_DIR}")
    return {
        "entries": entries,
        "families": len(set(families.values())),
        "splits": dict(Counter(entry["split"] for entry in entries)),
        "origins": dict(Counter(entry["origin"] for entry in entries)),
    }


GUIDELINES = """\
# Diretrizes de anotação · taxonomia {version}

Cada documento da amostra deve ser anotado por duas pessoas, de forma independente.
Para cada uma das 25 tarefas, responda à pergunta:

> O documento sozinho oferece material suficiente para criar **um** exemplo de alta
> qualidade desta tarefa, sem conhecimento externo?

- `1`: sim, o critério é satisfeito por conteúdo explícito do documento.
- `0`: não.

Não há opção "incerta" na anotação humana: na dúvida, escolha a decisão mais
defensável e registre o motivo na coluna `notas`. As divergências entre as duas
anotações são resolvidas na adjudicação (`dataset-task-labeler adjudicate`).

Regras gerais:

- Julgue somente o que está escrito; não use conhecimento externo.
- Avalie cada tarefa de forma independente; várias podem ser aplicáveis.
- Texto truncado, corrompido, repetitivo ou sem conteúdo informativo recebe `0`
  na maioria das tarefas.
- A origem e o tamanho do documento não importam para a decisão.

## Arquivos

- `docs/<sample_id>.txt`: o documento, exatamente como o classificador o recebe.
- `annotator_A.csv` e `annotator_B.csv`: uma linha por documento e uma coluna
  por tarefa; preencha cada célula com `0` ou `1`.

## Tarefas

| # | Tarefa | Critério de aplicabilidade |
|---|---|---|
{rows}
"""


def write_annotation_package(directory: Path, entries: list[dict[str, Any]], documents: dict[int, str]) -> None:
    from dataset_task_labeler.taxonomy import TAXONOMY_VERSION

    docs = directory / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    with (directory / "sample.jsonl").open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps({**entry, "document": documents[entry["input_id"]]}, ensure_ascii=False) + "\n")
            (docs / f"{entry['sample_id']}.txt").write_text(documents[entry["input_id"]], encoding="utf-8")
    header = ["sample_id", *TASK_NAMES, "notas"]
    for annotator in ("A", "B"):
        path = directory / f"annotator_{annotator}.csv"
        if path.exists():
            continue
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for entry in sorted(entries, key=lambda value: value["sample_id"]):
                writer.writerow([entry["sample_id"], *([""] * len(TASK_NAMES)), ""])
    rows = "\n".join(f"| {rubric.number} | `{rubric.name}` | {rubric.criterion} |" for rubric in RUBRICS)
    (directory / "GUIDELINES.md").write_text(GUIDELINES.format(version=TAXONOMY_VERSION, rows=rows), encoding="utf-8")


# -- report ------------------------------------------------------------------------


def long_document_stats(state: RunState, config: LabelerConfig, candidate: dict[str, Any]) -> dict[str, Any]:
    """Size of the long-context queue over the whole corpus.

    Characters per token come from the benchmark (prompt tokens minus the fixed
    prompt overhead); the corpus scan already holds every input's length.
    """

    from dataset_task_labeler.prompts import PromptRenderer

    tokenizer = _tokenizer(config)
    overhead = PromptRenderer(tokenizer, config.primary.output_format, chat_template_kwargs={"enable_thinking": False}).overhead_tokens
    predictions = load_predictions(candidate["predictions"])
    bench = [input_id for input_id, value in predictions.items() if value.get("group") == "bench" and value["status"] == "ok" and value.get("prompt_tokens")]
    chars = {item.input_id: item.chars for item in state.items_for(bench)}
    tokens = sum(max(predictions[input_id]["prompt_tokens"] - overhead, 1) for input_id in bench)
    chars_per_token = sum(chars.values()) / tokens if tokens else 3.5
    primary_limit = int((config.primary.prompt_budget - overhead) * chars_per_token)
    review_limit = int((config.review.prompt_budget - overhead) * chars_per_token)
    row = state.connection.execute(
        "SELECT COUNT(*), COALESCE(SUM(MIN(chars, ?)), 0), COALESCE(SUM(chars > ?), 0) FROM inputs WHERE chars > ?",
        (review_limit, review_limit, primary_limit),
    ).fetchone()
    return {
        "chars_per_token": chars_per_token,
        "primary_limit_chars": primary_limit,
        "review_limit_chars": review_limit,
        "docs": int(row[0]),
        "tokens": float(row[1]) / chars_per_token,
        "truncated_docs": int(row[2]),
    }


def estimate(config: LabelerConfig, candidate: dict[str, Any], review: dict[str, Any], unique_inputs: int, long_stats: dict[str, Any]) -> dict[str, Any]:
    bench = candidate["groups"]["bench"]
    primary_rate = bench["docs_per_second"]
    review_rates = {
        name: (run["groups"].get("review_bench") or {}).get("docs_per_second")
        for name, run in review.items()
        if isinstance(run, dict) and "groups" in run
    }
    rated = sorted((rate, name) for name, rate in review_rates.items() if rate)
    review_rate, best_layout = rated[-1] if rated else (None, None)
    reference = _reference_run(config, review)
    long_group = reference["groups"].get("long") or {}
    long_tps = long_group.get("prompt_tokens_per_second") or (reference["groups"].get("review_bench") or {}).get("prompt_tokens_per_second")
    review_docs = unique_inputs * (bench["review_fraction"] or 0)
    long_docs = long_stats["docs"]
    if not primary_rate or not review_rate or not long_tps:
        return {"primary_docs_per_second": primary_rate, "complete": False}
    primary_seconds = (unique_inputs - long_docs) / primary_rate
    review_seconds = review_docs / review_rate
    long_seconds = long_stats["tokens"] / long_tps
    seconds = primary_seconds + review_seconds + long_seconds
    power = sum(gpu.get("mean_power_w", 0.0) for gpu in candidate.get("gpus", {}).values())
    gpu_count = len({gpu for group in candidate["engine"]["replicas"] for gpu in group})
    return {
        "complete": True,
        "primary_docs_per_second": primary_rate,
        "review_fraction": bench["review_fraction"],
        "review_layout": best_layout,
        "review_docs_per_second": review_rate,
        "long_prompt_tokens_per_second": long_tps,
        "review_docs": review_docs,
        "long_docs": long_docs,
        "long_tokens": long_stats["tokens"],
        "primary_seconds": primary_seconds,
        "review_seconds": review_seconds,
        "long_seconds": long_seconds,
        "total_seconds": seconds,
        "total_days": seconds / 86_400,
        "gpu_hours": seconds / 3_600 * gpu_count,
        "measured_gpu_power_w": power,
        "gpu_energy_kwh": power * seconds / 3_600 / 1_000 if power else None,
    }


def agreement_with_reference(candidate: dict[str, Any], reference: dict[str, Any], ids: Sequence[int]) -> dict[str, Any]:
    first = load_predictions(candidate["predictions"])
    second = load_predictions(reference["predictions"])
    keys = [value for value in ids if (first.get(value) or {}).get("status") == "ok" and (second.get(value) or {}).get("status") == "ok"]
    if not keys:
        return {}
    gold = {str(key): second[key]["mask"].replace("2", "0") for key in keys}
    predicted = {str(key): first[key]["mask"].replace("2", "0") for key in keys}
    metrics = task_metrics(gold, predicted, list(gold))
    return {
        "documents": len(keys),
        "macro_precision_vs_reference": macro(metrics, "precision"),
        "macro_recall_vs_reference": macro(metrics, "recall"),
        "exact_match": sum(1 for key in gold if gold[key] == predicted[key]) / len(gold),
    }


def build_report(work_dir: Path, config: LabelerConfig, state: RunState, phases: dict[str, Any]) -> dict[str, Any]:
    unique = int((state.get_meta("scan_summary", {}) or {}).get("inputs") or 0)
    candidates = phases["candidates"]
    review = phases["review"]
    reference = _reference_run(config, review)
    review_ids = phases["samples"]["review_benchmark"]
    rows = {}
    long_stats = long_document_stats(state, config, candidates[config.pilot.candidates[0]])
    for name in config.pilot.candidates:
        if name not in candidates:
            continue
        run = candidates[name]
        rows[name] = {
            "throughput": run["groups"].get("bench"),
            "prefix_cache_hit_rate": run.get("prefix_cache_hit_rate"),
            "preemptions": run.get("preemptions"),
            "invalid_outputs": run.get("invalid_outputs"),
            "gpus": run.get("gpus"),
            "estimate": estimate(config, run, review, unique, long_stats),
            "proxy_agreement": agreement_with_reference(run, reference, review_ids),
        }
    report = {
        "unique_inputs": unique,
        "long_queue": long_stats,
        "rare_tasks": review.get("rare_tasks"),
        "long_documents_in_benchmark": len(review.get("long_ids", [])),
        "sweep_best": (phases.get("sweep") or {}).get("best"),
        "candidates": rows,
        "review": {
            name: {
                "groups": run.get("groups"),
                "prefix_cache_hit_rate": run.get("prefix_cache_hit_rate"),
                "preemptions": run.get("preemptions"),
                "gpus": run.get("gpus"),
            }
            for name, run in review.items()
            if isinstance(run, dict) and "groups" in run
        },
        "annotation": {key: value for key, value in phases["annotation"].items() if key != "entries"},
    }
    (work_dir / PILOT_DIR / "report.md").write_text(render_report(report), encoding="utf-8")
    return report


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return f"{value:,}".replace(",", ".")


def render_report(report: dict[str, Any]) -> str:
    lines = [
        "# Relatório do piloto",
        "",
        f"Entradas distintas no train: {_fmt(report['unique_inputs'])}. Documentos longos no benchmark: "
        f"{_fmt(report['long_documents_in_benchmark'])}. Tarefas raras: {', '.join(report['rare_tasks'] or []) or 'nenhuma'}.",
        "",
        f"Fila de contexto longo no corpus inteiro: {_fmt(report['long_queue']['docs'])} documentos, "
        f"≈{_fmt(report['long_queue']['tokens'] / 1e6, 0)} milhões de tokens ({_fmt(report['long_queue']['chars_per_token'], 2)} "
        f"caracteres/token); {_fmt(report['long_queue']['truncated_docs'])} excedem a janela do revisor e são avaliados pelo trecho inicial.",
        "",
        "## Primeira passagem (10 mil linhas, quatro réplicas)",
        "",
        "| Candidato | docs/s | revisão | longos | cache prefixo | preempções | saídas inválidas | dias (total) | GPU-h | concordância c/ Gemma (P/R macro) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, row in report["candidates"].items():
        throughput = row["throughput"] or {}
        estimate = row["estimate"]
        proxy = row["proxy_agreement"] or {}
        lines.append(
            f"| `{name}` | {_fmt(throughput.get('docs_per_second'))} | {_fmt(100 * (throughput.get('review_fraction') or 0))}% | "
            f"{_fmt(100 * (throughput.get('long_fraction') or 0), 2)}% | {_fmt(100 * (row.get('prefix_cache_hit_rate') or 0))}% | "
            f"{_fmt(row.get('preemptions'), 0)} | {_fmt(row.get('invalid_outputs'))} | {_fmt(estimate.get('total_days'), 2)} | "
            f"{_fmt(estimate.get('gpu_hours'), 0)} | {_fmt(proxy.get('macro_precision_vs_reference'), 3)} / {_fmt(proxy.get('macro_recall_vs_reference'), 3)} |"
        )
    lines += ["", "## Revisor (Gemma 4 31B QAT)", "", "| Layout | grupo | docs | docs/s | tokens/s |", "|---|---|---:|---:|---:|"]
    for name, run in report["review"].items():
        for group, values in (run.get("groups") or {}).items():
            if group == "warmup":
                continue
            lines.append(
                f"| `{name}` | {group} | {_fmt(values.get('docs'))} | {_fmt(values.get('docs_per_second'), 2)} | "
                f"{_fmt(values.get('prompt_tokens_per_second'), 0)} |"
            )
    if report.get("sweep_best"):
        lines += ["", "## Melhor configuração da varredura (por réplica)", "", "| Modelo | max_num_seqs | max_num_batched_tokens | docs/s |", "|---|---:|---:|---:|"]
        for model, best in report["sweep_best"].items():
            lines.append(f"| `{model}` | {best['max_num_seqs']} | {best['max_num_batched_tokens']} | {_fmt(best['docs_per_second_per_replica'])} |")
    lines += [
        "",
        "A concordância com o Gemma é um indicador provisório. A escolha de produção depende da avaliação da amostra",
        "humana adjudicada (`pilot --gold`).",
        "",
    ]
    return "\n".join(lines)


# -- orchestration -------------------------------------------------------------


def run_pilot(
    work_dir: Path,
    config: LabelerConfig,
    *,
    ui: RunUI | None = None,
    stop: StopFlag | None = None,
    token: str | None = None,
    phases: Sequence[str] = PHASES,
    redo: Sequence[str] = (),
) -> dict[str, Any]:
    ui = ui or NullUI()
    stop = stop or StopFlag()
    phase_dir = work_dir / PILOT_DIR / "phases"
    with RunLock(work_dir), RunState.open(work_dir) as state, SignalGuard(stop):
        shards = {shard.shard_id: shard for shard in prepare(work_dir, config, state, ui=ui, token=token)}
        loaded: dict[str, Any] = {}

        def phase(name: str, build: Any) -> Any:
            path = phase_dir / f"{name}.json"
            if path.exists() and name not in redo:
                loaded[name] = _read_json(path)
                return loaded[name]
            if name not in phases or stop.requested:
                return None
            ui.log(f"piloto: fase {name}")
            value = build()
            if stop.requested:
                return None
            _write_json(path, value)
            loaded[name] = value
            return value

        samples = phase("samples", lambda: draw_samples(work_dir, config, state, ui=ui))
        if samples is None:
            return loaded
        sweep = phase("sweep", lambda: run_sweep(work_dir, config, state, samples, shards, ui=ui, stop=stop))
        partial_candidates = phase_dir / "candidates.partial.json"
        candidates = phase(
            "candidates",
            lambda: run_candidates(
                work_dir, config, state, samples, sweep, shards, ui=ui, stop=stop,
                done=_read_json(partial_candidates) if partial_candidates.exists() else {},
            ),
        )
        if candidates is None:
            return loaded
        partial_review = phase_dir / "review.partial.json"
        review = phase(
            "review",
            lambda: run_review(
                work_dir, config, state, samples, candidates, shards, ui=ui, stop=stop,
                done=_read_json(partial_review) if partial_review.exists() else {},
            ),
        )
        if review is None:
            return loaded
        annotation = phase("annotation", lambda: build_annotation(work_dir, config, state, samples, review, ui=ui))
        if annotation is None:
            return loaded
        phase("report", lambda: build_report(work_dir, config, state, loaded))
        return loaded


# -- gold evaluation and decision ----------------------------------------------


def read_label_csv(path: Path) -> dict[str, str]:
    """Read an annotation CSV (``sample_id`` + 25 task columns) into 0/1 masks."""

    labels: dict[str, str] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in TASK_NAMES if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        for line, row in enumerate(reader, start=2):
            values = []
            for name in TASK_NAMES:
                value = (row.get(name) or "").strip()
                if value not in {"0", "1"}:
                    raise ValueError(f"{path}:{line}: {name} must be 0 or 1, got {value!r}")
                values.append(value)
            key = (row.get("sample_id") or "").strip()
            if not key or key in labels:
                raise ValueError(f"{path}:{line}: empty or duplicate sample_id {key!r}")
            labels[key] = "".join(values)
    return labels


def pipeline_mask(primary: dict[str, Any] | None, reference: dict[str, Any] | None, *, review: bool = True) -> str | None:
    """Published decision for one document under ``primary`` + reviewer, as 0/1."""

    if primary is None or primary.get("status") == "error":
        return None
    reference_mask = (reference or {}).get("mask") if (reference or {}).get("status") == "ok" else None
    if primary["status"] == "long":
        if reference_mask is None:
            return None
        return reference_mask.replace(UNCERTAIN, "0")
    mask = primary["mask"]
    if review and UNCERTAIN in mask and reference_mask is not None:
        mask, _unresolved = merge_review(mask, reference_mask)
    return mask.replace(UNCERTAIN, "0")


def _evaluate(gold: dict[str, str], predicted: dict[str, str], keys: list[str], rare: Sequence[str], long_keys: list[str]) -> dict[str, Any]:
    metrics = task_metrics(gold, predicted, keys)
    result: dict[str, Any] = {
        "documents": len(keys),
        "macro_precision": macro(metrics, "precision"),
        "macro_recall": macro(metrics, "recall"),
        "tasks": [item.as_dict() for item in metrics],
        "empty_lists": empty_list_audit(gold, predicted, keys),
        "macro_npv": macro(metrics, "npv"),
    }
    rare_rows = [item for item in metrics if item.task in rare]
    result["rare_tasks"] = [item.as_dict() for item in rare_rows]
    if long_keys:
        long_metrics = task_metrics(gold, predicted, long_keys)
        result["long_texts"] = {
            "documents": len(long_keys),
            "macro_precision": macro(long_metrics, "precision"),
            "macro_recall": macro(long_metrics, "recall"),
        }
    return result


def evaluate_gold(work_dir: Path, config: LabelerConfig, gold_path: Path) -> dict[str, Any]:
    phase_dir = work_dir / PILOT_DIR / "phases"
    for name in ("candidates", "review", "annotation", "report"):
        if not (phase_dir / f"{name}.json").exists():
            raise RuntimeError(f"pilot phase {name} is not finished; run `pilot` first")
    candidates = _read_json(phase_dir / "candidates.json")
    review = _read_json(phase_dir / "review.json")
    annotation = _read_json(phase_dir / "annotation.json")
    report = _read_json(phase_dir / "report.json")
    entries = {entry["sample_id"]: entry for entry in annotation["entries"]}
    gold = read_label_csv(gold_path)
    missing = sorted(set(entries) - set(gold))
    extra = sorted(set(gold) - set(entries))
    if missing or extra:
        raise ValueError(f"gold file does not match the sample: missing={missing[:10]} extra={extra[:10]}")
    pilot = config.pilot
    rare = review.get("rare_tasks", [])
    reference = load_predictions(_reference_run(config, review)["predictions"])
    top_band = len(pilot.length_bands)
    splits = {"test": [], "calibration": []}
    for key, entry in entries.items():
        splits[entry["split"]].append(key)
    long_keys = {name: [key for key in keys if entries[key]["band"] == top_band] for name, keys in splits.items()}
    evaluations: dict[str, Any] = {}

    def score(name: str, predictions: dict[int, dict[str, Any]], *, with_review: bool, cost: dict[str, Any] | None) -> None:
        predicted: dict[str, str] = {}
        unavailable = 0
        for key, entry in entries.items():
            mask = pipeline_mask(predictions.get(entry["input_id"]), reference.get(entry["input_id"]), review=with_review)
            if mask is None:
                unavailable += 1
                mask = "0" * len(TASK_NAMES)
            predicted[key] = mask
        evaluation = {
            "unavailable_predictions": unavailable,
            "estimate": cost,
            **{split: _evaluate(gold, predicted, keys, rare, long_keys[split]) for split, keys in splits.items()},
        }
        test = evaluation["test"]
        checks = {
            "macro_precision": (test["macro_precision"] or 0) >= pilot.precision_target,
            "macro_recall": (test["macro_recall"] or 0) >= pilot.recall_target,
        }
        warnings = []
        for item in test["rare_tasks"]:
            if item["precision"] is not None and item["precision"] < pilot.rare_task_floor_precision:
                warnings.append(f"{item['task']}: precisão {item['precision']:.2f} < {pilot.rare_task_floor_precision}")
            if item["recall"] is not None and item["recall"] < pilot.rare_task_floor_recall:
                warnings.append(f"{item['task']}: recall {item['recall']:.2f} < {pilot.rare_task_floor_recall}")
        long_texts = test.get("long_texts")
        if long_texts:
            if (long_texts["macro_precision"] or 0) < pilot.precision_target - pilot.long_text_tolerance:
                warnings.append(f"textos longos: precisão macro {long_texts['macro_precision']:.2f}")
            if (long_texts["macro_recall"] or 0) < pilot.recall_target - pilot.long_text_tolerance:
                warnings.append(f"textos longos: recall macro {long_texts['macro_recall']:.2f}")
        evaluation["checks"] = checks
        evaluation["warnings"] = warnings
        evaluation["passes"] = all(checks.values())
        evaluations[name] = evaluation

    for name in pilot.candidates:
        if name not in candidates:
            continue
        predictions = load_predictions(candidates[name]["predictions"])
        cost = report["candidates"].get(name, {}).get("estimate")
        score(name, predictions, with_review=True, cost=cost)
        score(f"{name} (sem revisão)", predictions, with_review=False, cost=None)
    score(f"{pilot.review_candidates[0]} (referência)", reference, with_review=False, cost=None)
    eligible = [
        (evaluations[name]["estimate"]["total_seconds"], name)
        for name in pilot.candidates
        if name in evaluations and evaluations[name]["passes"] and (evaluations[name]["estimate"] or {}).get("complete")
    ]
    chosen = min(eligible)[1] if eligible else None
    decision: dict[str, Any] = {
        "validation_kind": "human",
        "human_validated": True,
        "gold": str(gold_path.resolve()),
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "targets": {"macro_precision": pilot.precision_target, "macro_recall": pilot.recall_target},
        "passed": chosen is not None,
        "chosen": chosen,
        "warnings": evaluations[chosen]["warnings"] if chosen else [],
        "evaluations": evaluations,
    }
    if chosen:
        sweep_path = phase_dir / "sweep.json"
        sweep = _read_json(sweep_path) if sweep_path.exists() else None
        layout = evaluations[chosen]["estimate"].get("review_layout") or pilot.review_candidates[0]
        primary = _tuned(config, chosen, sweep)
        review_engine = config.candidate_models.get(layout, config.review)
        decision["primary"] = primary.model_dump(mode="json")
        decision["review"] = review_engine.model_dump(mode="json")
        decision["primary_fingerprint"] = primary.label_fingerprint(config.dataset.revision)
        decision["review_fingerprint"] = review_engine.label_fingerprint(config.dataset.revision)
    _write_json(work_dir / PILOT_DIR / DECISION_FILE, decision)
    return decision


def apply_decision(work_dir: Path, config: LabelerConfig, decision: dict[str, Any]) -> LabelerConfig:
    updated = config.model_copy(
        update={
            "primary": EngineConfig.model_validate(decision["primary"]),
            "review": EngineConfig.model_validate(decision["review"]),
        }
    )
    save_config(updated, work_dir)
    return updated


def quality_gate(work_dir: Path, config: LabelerConfig) -> tuple[bool, str]:
    from dataset_task_labeler.auto_evaluation import AUTOMATIC_DECISION_FILE, validate_auto_decision

    path = work_dir / PILOT_DIR / DECISION_FILE
    reason = "o piloto ainda não foi avaliado com `pilot --gold` ou `pilot --auto-reference`"
    if path.exists():
        try:
            decision = _read_json(path)
            fingerprints = config.fingerprints()
            if decision.get("validation_kind", "human") != "human" or decision.get("human_validated", True) is not True:
                reason = "a decisão humana contém outro tipo de validação"
            elif not decision.get("passed"):
                reason = "nenhuma configuração atingiu as metas de precisão e recall do piloto"
            elif decision.get("primary_fingerprint") != fingerprints["primary"] or decision.get("review_fingerprint") != fingerprints["review"]:
                reason = "a configuração atual difere da escolhida no piloto"
            else:
                return True, f"configuração aprovada no piloto humano: {decision.get('chosen')}"
        except (OSError, ValueError, TypeError, AttributeError):
            reason = "a decisão do piloto humano está ausente ou inválida"
    automatic_path = work_dir / PILOT_DIR / AUTOMATIC_DECISION_FILE
    if automatic_path.exists():
        try:
            return validate_auto_decision(work_dir, config, _read_json(automatic_path))
        except (OSError, ValueError, TypeError):
            return False, "a decisão do piloto automático está ausente ou inválida"
    return False, reason


def adjudicate(work_dir: Path, first: Path, second: Path, *, resolved: Path | None = None) -> dict[str, Any]:
    """Compare two independent annotations and prepare (or finish) the gold file."""

    from dataset_task_labeler.metrics import agreement

    directory = work_dir / PILOT_DIR / ANNOTATION_DIR
    a = read_label_csv(first)
    b = read_label_csv(second)
    if set(a) != set(b):
        raise ValueError("the two annotation files cover different samples")
    report = agreement(a, b)
    _write_json(directory / "agreement.json", report)
    disagreements = [
        (key, name, a[key][index], b[key][index])
        for key in sorted(a)
        for index, name in enumerate(TASK_NAMES)
        if a[key][index] != b[key][index]
    ]
    adjudication = directory / "adjudication.csv"
    if resolved is None:
        with adjudication.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample_id", "task", "A", "B", "final"])
            writer.writerows([*row, ""] for row in disagreements)
        return {"samples": len(a), "disagreements": len(disagreements), "adjudication": str(adjudication), "agreement": report}
    finals: dict[tuple[str, str], str] = {}
    with resolved.open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), start=2):
            value = (row.get("final") or "").strip()
            if value not in {"0", "1"}:
                raise ValueError(f"{resolved}:{line}: final must be 0 or 1")
            finals[(row["sample_id"], row["task"])] = value
    unresolved = [(key, name) for key, name, _x, _y in disagreements if (key, name) not in finals]
    if unresolved:
        raise ValueError(f"{len(unresolved)} disagreements have no final decision, e.g. {unresolved[:5]}")
    gold_path = directory / "gold.csv"
    with gold_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", *TASK_NAMES])
        for key in sorted(a):
            values = [a[key][index] if a[key][index] == b[key][index] else finals[(key, name)] for index, name in enumerate(TASK_NAMES)]
            writer.writerow([key, *values])
    return {"samples": len(a), "disagreements": len(disagreements), "gold": str(gold_path), "agreement": report}
