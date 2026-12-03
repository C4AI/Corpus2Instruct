"""Download and verify the private cluster snapshot or the compact report supplement."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT / "tmp/cluster-backup")
    parser.add_argument("--report-supplement", action="store_true", help="Download only the compact historical report inputs.")
    args = parser.parse_args()
    manifest = "report-supplement.json" if args.report_supplement else "cluster-backup.json"
    record = json.loads((ROOT / "docs/evidence" / manifest).read_text(encoding="utf-8"))
    source = record["remote"] if args.report_supplement else record
    target = args.destination.absolute()
    # Read only the credential; .env can contain cache paths from the old host.
    from dotenv import dotenv_values

    token = os.environ.get("HF_ORG_TOKEN") or dotenv_values(ROOT / ".env").get("HF_ORG_TOKEN")
    if not token:
        parser.error("HF_ORG_TOKEN is required to read the private backup.")
    # Keep all caches local, even if the shell retains paths from the cluster.
    os.environ["HF_HOME"] = str(target / ".cache/huggingface")
    os.environ["HF_HUB_CACHE"] = str(target / ".cache/huggingface/hub")
    os.environ["HF_XET_CACHE"] = str(target / ".cache/xet")
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(
        repo_id=source["repo_id"], repo_type="dataset", revision=source["revision"],
        filename=source.get("path", record["archive"]["path"]), local_dir=target, token=token,
    ))
    if path.stat().st_size != record["archive"]["bytes"]:
        raise SystemExit("Backup size differs from the recorded size.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != record["archive"]["sha256"]:
        raise SystemExit("Backup SHA-256 differs from the recorded hash; do not extract it.")
    print(f"SHA-256 verificado: {path}")


if __name__ == "__main__":
    main()
