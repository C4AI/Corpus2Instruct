"""Convert a run's JSONL exports to Parquet shards and publish them to the HF Hub.

    python3 publish_hf.py convert RUN_DIR HUB_DIR [--rows-per-shard N]
    python3 publish_hf.py upload HUB_DIR REPO [--workers N]

convert: one process per format, streaming, so memory stays at one shard.
Rows are counted against generation_info.json; a mismatch aborts.

upload: the repository is created public and gated in manual mode, read back
from the Hub, and only then uploaded (upload_large_folder: resumable, so
resubmitting the job continues the upload).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

FORMATS = ("messages", "prompt_completion", "alpaca")


def _convert_format(run_dir: str, hub_dir: str, fmt: str, rows_per_shard: int, expected: int) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = Path(run_dir) / "exports" / fmt / "train.jsonl"
    target = Path(hub_dir) / "data" / fmt
    target.mkdir(parents=True, exist_ok=True)
    shards = math.ceil(expected / rows_per_shard)
    schema = None
    written = 0
    index = 0
    batch: list[dict] = []

    def flush() -> None:
        nonlocal schema, index, written
        table = pa.Table.from_pylist(batch, schema=schema)
        schema = table.schema
        name = target / f"train-{index:05d}-of-{shards:05d}.parquet"
        pq.write_table(table, name, compression="zstd", row_group_size=10_000)
        written += table.num_rows
        index += 1
        batch.clear()

    with source.open(encoding="utf-8") as handle:
        for line in handle:
            batch.append(json.loads(line))
            if len(batch) == rows_per_shard:
                flush()
    if batch:
        flush()
    if written != expected or index != shards:
        raise SystemExit(f"{fmt}: {written} rows in {index} shards, expected {expected} in {shards}")
    print(f"[CONVERT] {fmt}: {written} rows, {index} shards", flush=True)
    return written


def convert(args: argparse.Namespace) -> None:
    run_dir, hub_dir = Path(args.run_dir), Path(args.hub_dir)
    info = json.loads((run_dir / "exports" / "generation_info.json").read_text(encoding="utf-8"))
    expected = int(info["accepted_examples"])
    if (hub_dir / "data").exists():
        shutil.rmtree(hub_dir / "data")
    with ProcessPoolExecutor(max_workers=len(FORMATS)) as pool:
        futures = [
            pool.submit(_convert_format, str(run_dir), str(hub_dir), fmt, args.rows_per_shard, expected)
            for fmt in FORMATS
        ]
        for future in futures:
            future.result()
    for name in ("generation_info.json",):
        shutil.copy2(run_dir / "exports" / name, hub_dir / name)
    shutil.copy2(run_dir / "report.json", hub_dir / "report.json")
    print(f"[CONVERT] done: {expected} rows per format", flush=True)


def upload(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    user = api.whoami()
    namespace = args.repo.split("/")[0]
    orgs = {org.get("name") for org in user.get("orgs", [])}
    if namespace != user.get("name") and namespace not in orgs:
        raise SystemExit(f"token has no access to namespace {namespace}")
    api.create_repo(args.repo, repo_type="dataset", private=False, exist_ok=True)
    api.update_repo_settings(args.repo, repo_type="dataset", private=False, gated="manual")
    info = api.dataset_info(args.repo)
    if info.private or info.gated != "manual":
        raise SystemExit(f"gating did not verify: private={info.private} gated={info.gated}")
    print(f"[UPLOAD] {args.repo}: public, gated=manual (verified)", flush=True)
    api.upload_large_folder(
        repo_id=args.repo,
        repo_type="dataset",
        folder_path=args.hub_dir,
        num_workers=args.workers,
        print_report=False,
    )
    files = api.list_repo_files(args.repo, repo_type="dataset")
    local = sorted(
        str(path.relative_to(args.hub_dir))
        for path in Path(args.hub_dir).rglob("*")
        if path.is_file() and ".cache" not in path.parts
    )
    missing = [name for name in local if name not in files]
    if missing:
        raise SystemExit(f"missing on the Hub: {missing[:10]}")
    print(f"[UPLOAD] verified {len(local)} files; revision {api.dataset_info(args.repo).sha}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("convert")
    c.add_argument("run_dir")
    c.add_argument("hub_dir")
    c.add_argument("--rows-per-shard", type=int, default=250_000)
    u = sub.add_parser("upload")
    u.add_argument("hub_dir")
    u.add_argument("repo")
    u.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    {"convert": convert, "upload": upload}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
