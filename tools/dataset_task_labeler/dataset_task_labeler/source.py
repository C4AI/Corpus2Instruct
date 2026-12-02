"""Dataset shards: listing at a pinned revision, download, checksums and scans."""

from __future__ import annotations

import fnmatch
import hashlib
import multiprocessing
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from dataset_task_labeler.config import DatasetConfig
from dataset_task_labeler.paths import resolve_path
from dataset_task_labeler.prompts import document_block


SOURCE_DIR = "source"
HASH_CHUNK = 8 * 1024 * 1024


@dataclass(frozen=True)
class ShardInfo:
    shard_id: int
    split: str
    path: str
    """Path inside the dataset repository, e.g. ``data/train-00000-of-00044.parquet``."""
    sha256: str | None
    size: int | None
    num_rows: int = 0
    row_offset: int = 0
    """Index of the shard's first row within its split."""

    def local_path(self, root: Path) -> Path:
        return root / self.path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _split_files(dataset: DatasetConfig, names: Iterable[str]) -> dict[str, list[str]]:
    ordered = sorted(names)
    files: dict[str, list[str]] = {}
    for split in dataset.splits:
        pattern = dataset.file_glob.format(split=split)
        matched = [name for name in ordered if fnmatch.fnmatch(name, pattern)]
        if not matched:
            raise FileNotFoundError(f"no files match {pattern!r} for split {split!r}")
        files[split] = matched
    return files


def _number(entries: dict[str, list[tuple[str, str | None, int | None]]]) -> list[ShardInfo]:
    shards: list[ShardInfo] = []
    for split, items in entries.items():
        for path, sha256, size in items:
            shards.append(ShardInfo(shard_id=len(shards), split=split, path=path, sha256=sha256, size=size))
    return shards


def list_remote_shards(dataset: DatasetConfig, token: str | None = None) -> list[ShardInfo]:
    from huggingface_hub import HfApi

    info = HfApi(token=token).dataset_info(dataset.repo_id, revision=dataset.revision, files_metadata=True)
    if info.sha != dataset.revision:
        raise RuntimeError(f"Hub resolved {dataset.revision} to {info.sha}; pin a full commit SHA")
    siblings = {item.rfilename: item for item in info.siblings or []}
    by_split = _split_files(dataset, siblings)
    entries: dict[str, list[tuple[str, str | None, int | None]]] = {}
    for split, names in by_split.items():
        entries[split] = []
        for name in names:
            item = siblings[name]
            lfs = getattr(item, "lfs", None)
            entries[split].append((name, getattr(lfs, "sha256", None), item.size))
    return _number(entries)


def list_local_shards(dataset: DatasetConfig) -> list[ShardInfo]:
    if dataset.local_path is None:
        raise ValueError("dataset.local_path is not set")
    root = resolve_path(dataset.local_path)
    names = [path.relative_to(root).as_posix() for path in root.rglob("*.parquet")]
    by_split = _split_files(dataset, names)
    entries = {
        split: [(name, None, (root / name).stat().st_size) for name in items]
        for split, items in by_split.items()
    }
    return _number(entries)


def source_root(dataset: DatasetConfig, work_dir: Path) -> Path:
    return resolve_path(dataset.local_path) if dataset.local_path is not None else work_dir / SOURCE_DIR


def _verify_one(args: tuple[str, str | None]) -> tuple[str, str]:
    path, expected = args
    actual = sha256_file(Path(path))
    if expected is not None and actual != expected:
        raise RuntimeError(f"checksum mismatch for {path}: expected {expected}, got {actual}")
    return path, actual


def _row_counts(shards: list[ShardInfo], root: Path) -> list[ShardInfo]:
    import pyarrow.parquet as pq

    counted: list[ShardInfo] = []
    offsets: dict[str, int] = {}
    for shard in shards:
        rows = pq.ParquetFile(shard.local_path(root)).metadata.num_rows
        offset = offsets.get(shard.split, 0)
        counted.append(replace(shard, num_rows=rows, row_offset=offset))
        offsets[shard.split] = offset + rows
    return counted


def ensure_source(
    dataset: DatasetConfig,
    work_dir: Path,
    *,
    token: str | None = None,
    workers: int = 8,
    log: Callable[[str], None] = lambda _message: None,
) -> list[ShardInfo]:
    """Make every shard available locally, verified, with row counts and offsets."""

    root = source_root(dataset, work_dir)
    if dataset.local_path is not None:
        shards = list_local_shards(dataset)
    else:
        shards = list_remote_shards(dataset, token=token)
        missing = [shard for shard in shards if not shard.local_path(root).exists()]
        if missing:
            from huggingface_hub import snapshot_download

            log(f"baixando {len(missing)} de {len(shards)} arquivos de {dataset.repo_id}@{dataset.revision[:12]}")
            patterns = sorted({dataset.file_glob.format(split=split) for split in dataset.splits} | {"README.md"})
            snapshot_download(
                dataset.repo_id,
                repo_type="dataset",
                revision=dataset.revision,
                local_dir=root,
                allow_patterns=patterns,
                token=token,
                max_workers=8,
            )
    jobs = [(str(shard.local_path(root)), shard.sha256) for shard in shards]
    log(f"conferindo sha256 de {len(jobs)} arquivos")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(jobs))), mp_context=context) as pool:
        actual = dict(pool.map(_verify_one, jobs))
    shards = [replace(shard, sha256=actual[str(shard.local_path(root))]) for shard in shards]
    shards = _row_counts(shards, root)
    for split, expected in dataset.expected_rows.items():
        found = sum(shard.num_rows for shard in shards if shard.split == split)
        if found != expected:
            raise RuntimeError(f"split {split} has {found} rows, expected {expected}")
    return shards


@dataclass
class ShardScan:
    shard_id: int
    num_rows: int
    hashes: bytes
    """Concatenated 32-byte sha256 digests of each row's classifier input."""
    chars: list[int]
    strata: list[str]


def classifier_documents(table: Any, dataset: DatasetConfig) -> list[str]:
    texts = table.column(dataset.text_column).to_pylist()
    if dataset.title_column and dataset.title_column in table.column_names:
        titles = table.column(dataset.title_column).to_pylist()
    else:
        titles = [None] * len(texts)
    return [document_block(title, text or "") for title, text in zip(titles, texts, strict=True)]


def input_hash(document: str) -> bytes:
    return hashlib.sha256(document.encode("utf-8")).digest()


def _columns(dataset: DatasetConfig, available: list[str]) -> list[str]:
    wanted = [dataset.text_column]
    for column in (dataset.title_column, dataset.stratum_column):
        if column and column in available and column not in wanted:
            wanted.append(column)
    return wanted


def scan_shard(path: str, shard_id: int, dataset_json: str) -> ShardScan:
    import pyarrow.parquet as pq

    dataset = DatasetConfig.model_validate_json(dataset_json)
    parquet = pq.ParquetFile(path)
    table = parquet.read(columns=_columns(dataset, parquet.schema_arrow.names))
    documents = classifier_documents(table, dataset)
    if dataset.stratum_column and dataset.stratum_column in table.column_names:
        strata = [str(value) if value is not None else "" for value in table.column(dataset.stratum_column).to_pylist()]
    else:
        strata = [""] * len(documents)
    return ShardScan(
        shard_id=shard_id,
        num_rows=len(documents),
        hashes=b"".join(input_hash(document) for document in documents),
        chars=[len(document) for document in documents],
        strata=strata,
    )


def scan_shards(
    shards: list[ShardInfo],
    root: Path,
    dataset: DatasetConfig,
    *,
    workers: int,
) -> Iterable[ShardScan]:
    """Yield scans in shard order; scanning itself runs in parallel."""

    if not shards:
        return
    context = multiprocessing.get_context("spawn")
    payload = dataset.model_dump_json()
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(shards))), mp_context=context) as pool:
        futures = [pool.submit(scan_shard, str(shard.local_path(root)), shard.shard_id, payload) for shard in shards]
        for future in futures:
            yield future.result()


def read_documents(path: Path, dataset: DatasetConfig, rows: list[int]) -> list[str]:
    """Classifier inputs for selected rows of one shard, in the order given."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    columns = [column for column in (dataset.title_column, dataset.text_column) if column and column in parquet.schema_arrow.names]
    table = parquet.read(columns=columns)
    if rows:
        table = table.take(pa.array(rows, type=pa.int64()))
    else:
        table = table.slice(0, 0)
    return classifier_documents(table, dataset)
