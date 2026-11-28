"""Recover the source article of every Wikipedia rewrite from the upstream dataset.

The HIGH dataset keeps each rewrite's text but gives it a fresh id and no
title. The upstream ``br-llm-data/wikipedia_rephrase_pt`` stores every rewrite
under the id of its source article, an id shared by the nine rewrite styles,
with the same text byte for byte. Hashing the upstream texts therefore links
each HIGH rewrite to its article.

Each upstream file is downloaded and hashed in a child process with a time
limit (a stalled transfer is killed and resumed), then deleted; each file's
matches are saved, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import collections
import concurrent.futures
import multiprocessing
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dataset_task_labeler.selection import SELECTION_DIR
from dataset_task_labeler.selection.catalog import TEXT_HASH_BYTES, catalog_path, text_hash, write_json, write_table


UPSTREAM_REPO = "br-llm-data/wikipedia_rephrase_pt"
REWRITE_SOURCE = "wikipedia_rephrase_pt"
LINKS_FILE = "upstream_links.parquet"
LINKS_SUMMARY = "upstream.json"
PARTS_DIR = "upstream"
DOWNLOAD_DIR = "upstream-download"

LINK_SCHEMA = pa.schema(
    [
        ("input_id", pa.int64()),
        ("article_id", pa.string()),
        ("upstream_style", pa.string()),
        ("upstream_file", pa.string()),
    ]
)
HASH_SCHEMA = pa.schema([("text_sha", pa.binary(TEXT_HASH_BYTES)), ("article_id", pa.string())])


@dataclass(frozen=True)
class UpstreamFile:
    style: str
    path: str
    size: int | None = None


@dataclass(frozen=True)
class UpstreamSource:
    """Where the upstream rewrites come from.

    ``local_dir`` points at an existing copy laid out as ``<style>/*.parquet``
    and skips the Hub; otherwise files are downloaded at ``revision``.
    """

    repo: str = UPSTREAM_REPO
    revision: str | None = None
    local_dir: Path | None = None
    token: str | None = None


def list_upstream_files(source: UpstreamSource) -> tuple[str, list[UpstreamFile]]:
    """Revision and rewrite files of the upstream dataset (the ``original`` subset is not needed)."""

    if source.local_dir is not None:
        root = Path(source.local_dir)
        files = [
            UpstreamFile(style=path.parent.name, path=path.relative_to(root).as_posix(), size=path.stat().st_size)
            for path in sorted(root.glob("*/*.parquet"))
            if path.parent.name != "original"
        ]
        return f"local:{root.resolve()}", files
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(source.repo, revision=source.revision, token=source.token, files_metadata=True)
    files = [
        UpstreamFile(style=sibling.rfilename.split("/")[0], path=sibling.rfilename, size=sibling.size)
        for sibling in info.siblings
        if sibling.rfilename.endswith(".parquet") and sibling.rfilename.count("/") == 1 and not sibling.rfilename.startswith("original/")
    ]
    return str(info.sha), sorted(files, key=lambda file: file.path)


@dataclass(frozen=True)
class _Job:
    file: UpstreamFile
    local_dir: str | None
    repo: str
    revision: str
    token: str | None
    download_dir: str
    output: str
    use_xet: bool


def _download_and_hash(job: _Job) -> None:
    """Child process: fetch one upstream file, hash its texts and save ``(hash, article id)`` pairs."""

    if not job.use_xet:
        os.environ["HF_HUB_DISABLE_XET"] = "1"
    if job.local_dir is not None:
        path, downloaded = Path(job.local_dir) / job.file.path, False
    else:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(job.repo, job.file.path, repo_type="dataset", revision=job.revision, token=job.token, local_dir=job.download_dir)
        )
        downloaded = True
    try:
        hashes: list[bytes] = []
        ids: list[str] = []
        for batch in pq.ParquetFile(path).iter_batches(columns=["id", "text"], batch_size=8192):
            hashes.extend(text_hash(text or "") for text in batch.column("text").to_pylist())
            ids.extend(batch.column("id").to_pylist())
        write_table(pa.table({"text_sha": hashes, "article_id": ids}, schema=HASH_SCHEMA), Path(job.output))
    finally:
        if downloaded:
            path.unlink(missing_ok=True)


def _fetch(job: _Job, *, timeout: float, attempts: int, log: Callable[[str], None]) -> Path:
    """Run ``_download_and_hash`` in a child process, killing and retrying it on a stall or failure.

    A transfer that stops making progress never returns on its own (the Xet
    client was seen waiting forever on connections the server had closed), so
    each attempt has a time limit. The first attempt uses Xet; later ones use
    plain HTTP. A killed attempt leaves its partial file for the next to resume.
    """

    context = multiprocessing.get_context("spawn")
    output = Path(job.output)
    for attempt in range(1, attempts + 1):
        current = replace(job, use_xet=job.use_xet and attempt == 1)
        process = context.Process(target=_download_and_hash, args=(current,), daemon=True)
        process.start()
        process.join(timeout)
        if process.is_alive():
            process.kill()
            process.join(10)
            log(f"origem: {job.file.path} não terminou em {timeout:.0f} s (tentativa {attempt}/{attempts})")
            continue
        if process.exitcode == 0 and output.exists():
            return output
        log(f"origem: {job.file.path} falhou com código {process.exitcode} (tentativa {attempt}/{attempts})")
    raise RuntimeError(f"could not download and hash {job.file.path} after {attempts} attempts")


def _n(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _part_path(work_dir: Path, file: UpstreamFile) -> Path:
    return work_dir / SELECTION_DIR / PARTS_DIR / (file.path.replace("/", "__") + ".links.parquet")


def links_path(work_dir: Path) -> Path:
    return work_dir / SELECTION_DIR / LINKS_FILE


def link_upstream(
    work_dir: Path,
    *,
    source: UpstreamSource | None = None,
    workers: int = 4,
    file_timeout: float = 1200.0,
    attempts: int = 4,
    use_xet: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Link every HIGH rewrite to its upstream article and write ``upstream_links.parquet``."""

    source = source or UpstreamSource()
    catalog = pq.read_table(catalog_path(work_dir), columns=["input_id", "source", "style", "text_sha"])
    rewrites = catalog.filter(pc.equal(catalog["source"], REWRITE_SOURCE))
    index: dict[bytes, int] = dict(zip(rewrites["text_sha"].to_pylist(), rewrites["input_id"].to_pylist(), strict=True))
    revision, files = list_upstream_files(source)
    if not files:
        raise RuntimeError(f"no rewrite files found in {source.local_dir or source.repo}")
    parts = work_dir / SELECTION_DIR / PARTS_DIR
    marker = parts / "revision.txt"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() != revision:
        raise RuntimeError(f"{parts} holds links from upstream {marker.read_text().strip()}, not {revision}; use --redo")
    parts.mkdir(parents=True, exist_ok=True)
    marker.write_text(revision, encoding="utf-8")
    pending = [file for file in files if not _part_path(work_dir, file).exists()]
    log(f"origem {source.repo}@{revision[:12]}: {len(files)} arquivos de reescritas, {len(pending)} a processar; {_n(len(index))} reescritas no HIGH")
    download_dir = work_dir / SELECTION_DIR / DOWNLOAD_DIR
    jobs = [
        _Job(
            file=file,
            local_dir=str(source.local_dir) if source.local_dir is not None else None,
            repo=source.repo,
            revision=revision,
            token=source.token,
            download_dir=str(download_dir),
            output=str(download_dir / (file.path.replace("/", "__") + ".hashes.parquet")),
            use_xet=use_xet,
        )
        for file in pending
    ]
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs) or 1))) as executor:
        futures = {executor.submit(_fetch, job, timeout=file_timeout, attempts=attempts, log=log): job for job in jobs}
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            job = futures[future]
            hashed_path = future.result()
            hashed = pq.read_table(hashed_path)
            matched_ids, matched_articles = [], []
            for digest, article_id in zip(hashed["text_sha"].to_pylist(), hashed["article_id"].to_pylist(), strict=True):
                input_id = index.get(digest)
                if input_id is not None:
                    matched_ids.append(input_id)
                    matched_articles.append(article_id)
            table = pa.table(
                {
                    "input_id": matched_ids,
                    "article_id": matched_articles,
                    "upstream_style": [job.file.style] * len(matched_ids),
                    "upstream_file": [job.file.path] * len(matched_ids),
                },
                schema=LINK_SCHEMA,
            )
            write_table(table, _part_path(work_dir, job.file))
            hashed_path.unlink(missing_ok=True)
            log(
                f"origem: {done}/{len(jobs)} arquivos; {job.file.path}: {_n(len(matched_ids))} de {_n(hashed.num_rows)} "
                f"textos estão no HIGH ({time.monotonic() - started:.0f} s)"
            )
    links = pa.concat_tables([pq.read_table(_part_path(work_dir, file)) for file in files]).sort_by(
        [("input_id", "ascending"), ("upstream_file", "ascending")]
    )
    summary = _summarize(links, rewrites, revision, source)
    # An input whose exact text appears twice upstream keeps its first link.
    write_table(links.take(_first_per_input(links)), links_path(work_dir))
    write_json(summary, work_dir / SELECTION_DIR / LINKS_SUMMARY)
    return summary


def _first_per_input(links: pa.Table) -> pa.Array:
    ids = links["input_id"].to_pylist()
    keep = [position for position, input_id in enumerate(ids) if position == 0 or ids[position - 1] != input_id]
    return pa.array(keep, pa.int64())


def _summarize(links: pa.Table, rewrites: pa.Table, revision: str, source: UpstreamSource) -> dict[str, Any]:
    linked_ids = links["input_id"].to_pylist()
    distinct = set(linked_ids)
    styles = dict(zip(rewrites["input_id"].to_pylist(), rewrites["style"].to_pylist(), strict=True))
    mismatched = sum(styles.get(input_id) != style for input_id, style in zip(linked_ids, links["upstream_style"].to_pylist(), strict=True))
    articles_per_input: dict[int, set[str]] = collections.defaultdict(set)
    for input_id, article_id in zip(linked_ids, links["article_id"].to_pylist(), strict=True):
        articles_per_input[input_id].add(article_id)
    total = collections.Counter(styles.values())
    found = collections.Counter(styles[input_id] for input_id in distinct)
    per_style = {
        str(style): {"rewrites": total[style], "linked": found[style], "linked_fraction": found[style] / total[style]}
        for style in sorted(total, key=str)
    }
    return {
        "upstream_repo": source.repo if source.local_dir is None else None,
        "upstream_revision": revision,
        "rewrites": rewrites.num_rows,
        "linked": len(distinct),
        "unlinked": rewrites.num_rows - len(distinct),
        "linked_fraction": len(distinct) / rewrites.num_rows if rewrites.num_rows else 0.0,
        "inputs_with_several_upstream_copies": len(linked_ids) - len(distinct),
        "inputs_claimed_by_several_articles": sum(1 for values in articles_per_input.values() if len(values) > 1),
        "style_mismatches": mismatched,
        "articles": len(set(links["article_id"].to_pylist())),
        "per_style": per_style,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
