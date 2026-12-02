#!/usr/bin/env python3
"""Checks that a checkout migration preserved data, environments and run identities.

    python3 tools/migration_checks.py data-manifest --out before.json [--size-only .cache]
    python3 tools/migration_checks.py data-compare before.json after.json
    python3 tools/migration_checks.py env-compare OLD_VENV NEW_VENV
    <venv>/bin/python tools/migration_checks.py identities --out ids-before.json
    python3 tools/migration_checks.py identities-compare ids-before.json ids-after.json
    .venv/bin/python tools/migration_checks.py resume-copy runs/RUN /tmp/copy-of-RUN

data-manifest hashes every file Git does not track (runs, exports, caches,
local configs): those are the artifacts that must stay identical. Tracked
files change with the commit and are checked by Git instead. env-compare
hashes the bytes of every installed file, not only RECORD metadata.
identities works with either package (corpus2instruct or the older
sft_dataset_creator) so it can run before and after the migration.
resume-copy resumes a copy of a run with an in-process fake backend and
checks that finished work is neither redone nor duplicated.

The comparison commands exit 1 when they find a difference that is not
expected; data-manifest and identities only write their JSON. Standard
library only, except identities and resume-copy, which import the project.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import contextlib
import csv
import datetime as _dt
import glob
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set

SKIPPED_DIRECTORIES = {".git", "__pycache__", ".pytest_cache", ".corpus2instruct", ".python", "node_modules"}
SQLITE_MAGIC = b"SQLite format 3\x00"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Optional[str], payload: Any) -> None:
    text = json.dumps(payload, indent=1, ensure_ascii=False, sort_keys=True)
    if path:
        Path(path).write_text(text + "\n", encoding="utf-8")


def _skipped_directory(name: str, relative_parts: Sequence[str]) -> bool:
    if name in SKIPPED_DIRECTORIES or name.endswith(".egg-info") or name.startswith(".venv"):
        return True
    return len(relative_parts) == 0 and name == "build"


@contextlib.contextmanager
def readonly_sqlite(path: Path) -> Iterator[sqlite3.Connection]:
    """Open a database read-only and remove the empty WAL/SHM files the open created."""

    sidecars = [Path(f"{path}-wal"), Path(f"{path}-shm")]
    existed = [item.exists() for item in sidecars]
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        yield connection
    finally:
        connection.close()
        wal = sidecars[0]
        if not any(existed) and (not wal.exists() or wal.stat().st_size == 0):
            for item in sidecars:
                with contextlib.suppress(FileNotFoundError):
                    item.unlink()


# -- data manifest ---------------------------------------------------------------


def _tracked(checkout: Path) -> List[str]:
    try:
        output = subprocess.run(["git", "-C", str(checkout), "ls-files", "-z"], capture_output=True, check=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted(item for item in output.decode("utf-8", "replace").split("\0") if item)


def _git_head(checkout: Path) -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def data_manifest(checkout: Path, size_only: Sequence[str] = ()) -> Dict[str, Any]:
    """Every untracked file of the checkout, by logical path, with size, mtime and SHA-256.

    Symlinks are recorded with their target. Directory links are followed, and a
    directory reachable through several logical paths is inventoried under each
    of them; a walk stops only when a link leads back to one of its own ancestors
    (a cycle). A file link that leaves the checkout is hashed through the link.
    Each real file is hashed once, however many paths lead to it.
    """

    checkout = checkout.resolve()
    tracked = set(_tracked(checkout))
    files: Dict[str, List[Any]] = {}
    links: Dict[str, str] = {}
    pending: Dict[str, List[str]] = {}  # real path -> logical paths to hash

    def record_file(path: Path, relative: str) -> None:
        stat = path.stat()
        fast = any(relative == prefix or relative.startswith(prefix.rstrip("/") + "/") for prefix in size_only)
        fast = fast or path.name == ".env" or path.name.startswith(".env.")  # secrets: size and mtime only
        files[relative] = [stat.st_size, stat.st_mtime_ns, None]
        if not fast:
            pending.setdefault(os.path.realpath(path), []).append(relative)

    # Depth-first walk over logical paths; each entry carries the real paths of
    # its ancestors, so only a link back into its own ancestry is cut.
    stack: List[Any] = [(checkout, (), frozenset())]
    while stack:
        directory, parts, ancestors = stack.pop()
        real = os.path.realpath(directory)
        if real in ancestors:
            continue
        ancestors = ancestors | {real}
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError:
            continue
        children = []
        for entry in entries:
            path = Path(entry.path)
            relative = "/".join((*parts, entry.name))
            if entry.is_dir(follow_symlinks=True):
                if _skipped_directory(entry.name, parts):
                    continue
                if entry.is_symlink():
                    if relative in tracked:
                        continue
                    links[relative] = os.readlink(path)
                children.append((path, (*parts, entry.name), ancestors))
                continue
            if relative in tracked:
                continue
            if entry.is_symlink():
                links[relative] = os.readlink(path)
                target = Path(os.path.realpath(path))
                inside = target == checkout or checkout in target.parents
                if target.is_file() and not inside:
                    record_file(path, relative)
                continue
            if entry.is_file(follow_symlinks=False):
                record_file(path, relative)
        stack.extend(reversed(children))
    reals = sorted(pending)
    with cf.ThreadPoolExecutor(max_workers=12) as pool:
        for real, digest in zip(reals, pool.map(lambda item: _sha256(Path(item)), reals)):
            for relative in pending[real]:
                files[relative][2] = digest
    return {
        "format": "corpus2instruct/data-manifest-v1",
        "checkout": str(checkout),
        "git_head": _git_head(checkout),
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "size_only": list(size_only),
        "tracked": sorted(tracked),
        "files": files,
        "symlinks": links,
    }


def _inside_runs(key: str) -> bool:
    return key.split("/", 1)[0] in {"runs", "outputs"}


def data_compare(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    tracked = set(before.get("tracked", [])) | set(after.get("tracked", []))
    old = {key: value for key, value in before["files"].items() if key not in tracked}
    new = {key: value for key, value in after["files"].items() if key not in tracked}
    changed = []
    for key in sorted(set(old) & set(new)):
        (size_a, mtime_a, sha_a), (size_b, mtime_b, sha_b) = old[key], new[key]
        if sha_a and sha_b:
            if sha_a != sha_b:
                changed.append(key)
        elif size_a != size_b or mtime_a != mtime_b:
            changed.append(key)
    removed = sorted(set(old) - set(new))
    added = sorted(set(new) - set(old))
    sidecars = [key for key in added if key.endswith(("-wal", "-shm"))]
    inside_runs = [key for key in added if key not in sidecars and _inside_runs(key)]
    links_a = {key: value for key, value in before.get("symlinks", {}).items() if key not in tracked}
    links_b = {key: value for key, value in after.get("symlinks", {}).items() if key not in tracked}
    links_changed = sorted(key for key in set(links_a) & set(links_b) if links_a[key] != links_b[key])
    links_removed = sorted(set(links_a) - set(links_b))
    links_added = sorted(set(links_b) - set(links_a))
    links_added_inside = [key for key in links_added if _inside_runs(key)]
    return {
        "artifacts_before": len(old), "artifacts_after": len(new),
        "changed": changed, "removed": removed,
        "added_sqlite_sidecars": sidecars, "added_in_runs_or_outputs": inside_runs,
        "added_elsewhere": [key for key in added if key not in sidecars and key not in inside_runs],
        "symlinks_changed": links_changed, "symlinks_removed": links_removed,
        "symlinks_added_in_runs_or_outputs": links_added_inside,
        "symlinks_added_elsewhere": [key for key in links_added if key not in links_added_inside],
        "ok": (not changed and not removed and not sidecars and not inside_runs
               and not links_changed and not links_removed and not links_added_inside),
    }


# -- environments ----------------------------------------------------------------

_METADATA = re.compile(r"\.dist-info/(RECORD|INSTALLER|REQUESTED|direct_url\.json|uv_\w+\.json)$")
_GENERATED = re.compile(r"(^|/)__pycache__/|\.pyc$")


def _record_hex(value: str) -> Optional[str]:
    algorithm, _, encoded = value.partition("=")
    if algorithm != "sha256" or not encoded:
        return None
    return base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).hex()


def _site_packages(venv: Path, version: Optional[str] = None) -> Path:
    found = sorted(venv.glob(f"lib/{version or 'python3*'}/site-packages"))
    if len(found) != 1:
        raise SystemExit(f"{venv}: esperado um site-packages para {version or 'qualquer versão'}, encontrado {found}")
    return found[0]


def _environment(venv: Path, version: Optional[str] = None) -> Dict[str, Any]:
    site = _site_packages(venv, version)
    dists, owned = {}, set()
    for info in sorted(site.glob("*.dist-info")):
        meta = (info / "METADATA").read_text(encoding="utf-8", errors="replace")
        name = re.sub(r"[-_.]+", "-", re.search(r"^Name: (.+)$", meta, re.M)[1].strip()).lower()
        version_text = re.search(r"^Version: (.+)$", meta, re.M)[1].strip()
        direct = (info / "direct_url.json").read_text(encoding="utf-8") if (info / "direct_url.json").exists() else ""
        rows = []
        if (info / "RECORD").exists():
            for row in csv.reader(io.StringIO((info / "RECORD").read_text(encoding="utf-8"))):
                if row:
                    target = os.path.normpath(site / row[0])
                    owned.add(target)
                    rows.append((row[0], target, _record_hex(row[1]) if len(row) > 1 and row[1] else None))
        dists[name] = {"version": version_text, "editable": '"editable"' in direct, "rows": rows}
    unowned = []
    for directory, folders, names in os.walk(site):
        # A distribution's metadata directory belongs to it even when RECORD omits a file.
        folders[:] = [name for name in folders if name != "__pycache__" and not name.endswith(".dist-info")]
        for name in names:
            path = os.path.normpath(os.path.join(directory, name))
            if path not in owned and not _GENERATED.search(path):
                unowned.append(os.path.relpath(path, site))
    targets = [target for dist in dists.values() for rel, target, _ in dist["rows"]
               if not _METADATA.search(rel) and not _GENERATED.search(rel) and os.path.isfile(target)]
    targets += [str(site / rel) for rel in unowned]
    with cf.ThreadPoolExecutor(max_workers=12) as pool:
        hashes = dict(zip(targets, pool.map(lambda item: _sha256(Path(item)), targets)))
    return {"site": site, "dists": dists, "unowned": sorted(unowned), "hashes": hashes}


def _body(path: str) -> bytes:
    content = Path(path).read_bytes()
    return content.split(b"\n", 1)[1] if content.startswith(b"#!") and b"\n" in content else content


def env_compare(old_venv: Path, new_venv: Path) -> Dict[str, Any]:
    new = _environment(new_venv)
    version = new["site"].parent.name
    old = _environment(old_venv, version)
    report: Dict[str, Any] = {
        "python": version,
        "old_other_python_versions": sorted(str(p.relative_to(old_venv)) for p in old_venv.glob("lib/python3*/site-packages") if p.parent.name != version),
        "distributions_only_in_old": [], "distributions_only_in_new": [], "editable_old": [], "editable_new": [],
        "version_changes": {}, "byte_differences": {}, "missing_in_new": {},
        "old_files_differing_from_record": {}, "old_launchers_edited_after_install": {},
        "unowned_old_files_lost": [], "unowned_new_files": [],
        "launchers_regenerated": [], "files_compared": 0, "bytes_compared": 0,
    }
    for label, data in (("old", old), ("new", new)):
        for name, dist in data["dists"].items():
            if dist["editable"]:
                report[f"editable_{label}"].append(f"{name}=={dist['version']}")
    for name in sorted(set(old["dists"]) ^ set(new["dists"])):
        side, dist = ("old", old["dists"][name]) if name in old["dists"] else ("new", new["dists"][name])
        if not dist["editable"]:
            report[f"distributions_only_in_{side}"].append(f"{name}=={dist['version']}")
    for name, dist in old["dists"].items():
        changed = [rel for rel, target, expected in dist["rows"] if expected and old["hashes"].get(target, expected) != expected]
        if changed and not dist["editable"]:
            # Package files must keep these bytes (byte_differences says if not);
            # launchers edited after install are regenerated for the new location.
            files = [rel for rel in changed if not rel.startswith("../")]
            launchers = [rel for rel in changed if rel.startswith("../")]
            if files:
                report["old_files_differing_from_record"][name] = files[:10]
            if launchers:
                report["old_launchers_edited_after_install"][name] = launchers[:10]
    for name in sorted(set(old["dists"]) & set(new["dists"])):
        a, b = old["dists"][name], new["dists"][name]
        if a["editable"] or b["editable"]:
            continue
        if a["version"] != b["version"]:
            report["version_changes"][name] = [a["version"], b["version"]]
        targets = {rel: target for rel, target, _ in b["rows"]}
        for rel, target, _expected in a["rows"]:
            if _METADATA.search(rel) or _GENERATED.search(rel) or target not in old["hashes"]:
                continue
            other = targets.get(rel)
            if other is None or not os.path.isfile(other):
                report["missing_in_new"].setdefault(name, []).append(rel)
                continue
            report["files_compared"] += 1
            report["bytes_compared"] += os.path.getsize(target)
            if rel.startswith("../"):
                if _body(target) != _body(other):
                    report["launchers_regenerated"].append(rel)
            elif old["hashes"][target] != new["hashes"].get(other):
                report["byte_differences"].setdefault(name, []).append(rel)
    for rel in old["unowned"]:
        if old["hashes"].get(str(old["site"] / rel)) != new["hashes"].get(str(new["site"] / rel)):
            report["unowned_old_files_lost"].append(rel)
    report["unowned_new_files"] = [rel for rel in new["unowned"] if rel not in old["unowned"]]
    failures = ("distributions_only_in_old", "distributions_only_in_new", "version_changes", "byte_differences",
                "missing_in_new", "unowned_old_files_lost")
    report["ok"] = not any(report[key] for key in failures)
    return report


# -- identities (need the project packages) --------------------------------------


def _project_loaders():
    try:
        from corpus2instruct.config import load_config
        from corpus2instruct.planner import load_plan
        package = "corpus2instruct"
    except ImportError:
        from sft_dataset_creator.config import load_config  # type: ignore[no-redef]
        from sft_dataset_creator.planner import load_plan  # type: ignore[no-redef]
        package = "sft_dataset_creator"
    return package, load_config, load_plan


def identities(checkout: Path) -> Dict[str, Any]:
    """Identities of every config, plan, run database and labeler work directory.

    The project is imported from the running interpreter's environment, never
    from the working directory, so the same command measures a checkout before
    the migration (sft_dataset_creator) and after it (corpus2instruct).
    """

    checkout = checkout.resolve()
    package, load_config, load_plan = _project_loaders()
    patterns = ("runs/**/config*.json", "runs/**/plan.json", "configs/*.json", "smoke/*.json", "outputs/**/config*.json")
    files: Dict[str, Any] = {}
    names = {name for pattern in patterns for name in glob.glob(pattern, root_dir=checkout, recursive=True)}
    for name in sorted(names):
        path = checkout / name
        record: Dict[str, Any] = {"sha256": _sha256(path)}
        try:
            if name.endswith("plan.json"):
                plan = load_plan(path)
                record.update(config_hash=plan.config_hash, run_id=plan.run_id)
            else:
                record["config_hash"] = load_config(path).config_hash
        except Exception as exc:  # noqa: BLE001 - recorded for comparison
            record["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        files[name] = record
    databases: Dict[str, Any] = {}
    for name in sorted(glob.glob("runs/*/run.db", root_dir=checkout)):
        with readonly_sqlite(checkout / name) as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            entry: Dict[str, Any] = {}
            if "run_metadata" in tables:
                row = connection.execute("SELECT value FROM run_metadata WHERE key='plan'").fetchone()
                if row:
                    stored = json.loads(row[0])
                    entry.update(config_hash=stored.get("config_hash"), run_id=stored.get("run_id"))
            if "meta" in tables:
                row = connection.execute("SELECT value FROM meta WHERE key='fingerprints'").fetchone()
                if row:
                    entry["labeler_fingerprints"] = json.loads(row[0])
            databases[name] = entry
    labeler: Dict[str, Any] = {}
    try:
        from dataset_task_labeler.auto_evaluation import validate_auto_decision
        from dataset_task_labeler.config import load_config as load_labeler
    except ImportError:
        labeler["unavailable"] = "dataset_task_labeler not importable in this interpreter"
    else:
        for name in sorted(glob.glob("runs/*/labeler.json", root_dir=checkout)):
            work = checkout / Path(name).parent
            config = load_labeler(work)
            entry = {"fingerprints": config.fingerprints()}
            decision = work / "pilot" / "automatic_decision.json"
            if decision.exists():
                entry["gate"] = list(validate_auto_decision(work, config, json.loads(decision.read_text(encoding="utf-8"))))
            labeler[str(Path(name).parent)] = entry
    return {"format": "corpus2instruct/identities-v1", "package": package, "checkout": str(checkout),
            "files": files, "databases": databases, "labeler": labeler}


def identities_compare(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    files_a, files_b = before["files"], after["files"]
    differences = sorted(key for key in set(files_a) | set(files_b) if files_a.get(key) != files_b.get(key))
    errors = sorted(key for key, value in files_b.items() if "error" in value)
    inconsistent = []
    for name, value in files_b.items():
        if name.endswith("plan.json"):
            config = files_b.get(name[: -len("plan.json")] + "config.resolved.json")
            if config and config.get("config_hash") != value.get("config_hash"):
                inconsistent.append(name)
    databases = sorted(key for key in set(before["databases"]) | set(after["databases"])
                       if before["databases"].get(key) != after["databases"].get(key))
    labeler_a = {key: value for key, value in before.get("labeler", {}).items() if key != "unavailable"}
    labeler_b = {key: value for key, value in after.get("labeler", {}).items() if key != "unavailable"}
    # Without the labeler on one side there is nothing to compare; resumability is
    # still checked below against the fingerprints each run database stored.
    comparable = "unavailable" not in before.get("labeler", {}) and "unavailable" not in after.get("labeler", {})
    labeler = sorted(key for key in set(labeler_a) | set(labeler_b) if labeler_a.get(key) != labeler_b.get(key)) if comparable else []
    resumable = {}
    for database, entry in after["databases"].items():
        stored = entry.get("labeler_fingerprints")
        current = labeler_b.get(str(Path(database).parent), {}).get("fingerprints")
        if stored and current:
            resumable[database] = stored == current
    # A labeling run whose stored fingerprints differ from its configuration
    # would be relabeled on resume; one that cannot be checked is not approved.
    stored_runs = [name for name, entry in after["databases"].items() if entry.get("labeler_fingerprints")]
    unverifiable = sorted(name for name in stored_runs if name not in resumable)
    return {
        "files_compared": len(files_a), "file_differences": differences, "load_errors_after": errors,
        "plan_config_mismatches": sorted(inconsistent), "database_differences": databases,
        "labeler_differences": labeler, "labeler_meta_matches_current": resumable,
        "labeler_checked": comparable and bool(labeler_a) and bool(labeler_b),
        "labeler_unavailable": [side for side, data in (("before", before), ("after", after)) if "unavailable" in data.get("labeler", {})],
        "labeler_runs_unverifiable": unverifiable,
        "ok": (not differences and not inconsistent and not databases and not labeler
               and all(resumable.values()) and not unverifiable),
    }


# -- resume a copy ---------------------------------------------------------------


# Backends whose every model call goes through BackendProcess, which resume-copy
# replaces in process. openai_api is refused: Batch mode reconciles and submits
# remote batches outside BackendProcess, and both modes reach the network.
RESUMABLE_PLUGINS = frozenset({"fake", "vllm_local", "openai_compatible"})


def resume_copy(source: Path, copy: Path) -> Dict[str, Any]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from corpus2instruct import engine as engine_module
    from corpus2instruct.backends import FakeBackend
    from corpus2instruct.config import load_config
    from corpus2instruct.models import BatchGenerationResult
    from corpus2instruct.planner import load_plan

    source = source.resolve()
    recorded = load_config(source / "config.resolved.json")
    plugin = recorded.generation.plugin
    if plugin not in RESUMABLE_PLUGINS:
        mode = recorded.generation.params.get("api_mode")
        detail = f" (api_mode={mode})" if mode else ""
        raise SystemExit(
            f"resume-copy recusa {source.name}: o backend {plugin!r}{detail} não passa só pelo BackendProcess; "
            f"use uma run com {', '.join(sorted(RESUMABLE_PLUGINS))}"
        )

    class InProcessFake:
        """BackendProcess interface without a subprocess, model or GPU."""

        def __init__(self, config: Any) -> None:
            self.backend = FakeBackend(config)
            self.model = config.model
            self.startup_seconds = 0.0

        def __enter__(self) -> "InProcessFake":
            return self

        def __exit__(self, *_args: Any) -> bool:
            return False

        def count_tokens(self, text: str) -> int:
            return self.backend.count_tokens(text)

        def count_tokens_many(self, texts: Sequence[str]) -> List[int]:
            return self.backend.count_tokens_many(texts)

        def generate_json(self, request: Any) -> Any:
            return self.backend.generate_json(request)

        def generate_many(self, requests: Any) -> Iterator[Any]:
            for request in requests:
                try:
                    yield BatchGenerationResult(request_id=str(request.request_id), response=self.backend.generate_json(request))
                except Exception as exc:  # noqa: BLE001
                    yield BatchGenerationResult(request_id=str(request.request_id), error=f"{type(exc).__name__}: {exc}")

    def tree(root: Path) -> Dict[str, str]:
        return {str(path.relative_to(root)): _sha256(path) for path in sorted(root.rglob("*"))
                if path.is_file() and not path.name.endswith("-shm")}

    def snapshot(run: Path) -> Dict[str, Any]:
        connection = sqlite3.connect(run / "run.db")
        try:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            slots = {}
            for slot_id, status, accepted in connection.execute("SELECT id, status, accepted_candidate FROM slots"):
                slots[slot_id] = (status, json.loads(accepted)["id"] if accepted and accepted.startswith("{") else accepted)
            attempts = {row[0]: list(row[1:]) for row in connection.execute("SELECT candidate_id, slot_id, status, attempt_no FROM attempts")}
            items = connection.execute("SELECT candidate_id, format, split FROM checkpoint_items").fetchall() if "checkpoint_items" in tables else []
        finally:
            connection.close()
        shards = {str(part.relative_to(run)): part.read_bytes() for part in sorted((run / "checkpoints").rglob("*.jsonl"))} if (run / "checkpoints").is_dir() else {}
        return {"slots": slots, "attempts": attempts, "items": items, "shards": shards}

    if copy.exists():
        raise SystemExit(f"{copy} já existe")
    original = tree(source)
    shutil.copytree(source, copy, ignore=shutil.ignore_patterns("run.db", "run.db-wal", "run.db-shm"))
    with readonly_sqlite(source / "run.db") as src, contextlib.closing(sqlite3.connect(copy / "run.db")) as dst:
        src.backup(dst)
    frozen = {name: _sha256(copy / name) for name in ("plan.json", "config.resolved.json")}
    plan, config = load_plan(copy / "plan.json"), load_config(copy / "config.resolved.json")
    before = snapshot(copy)
    if config.generation.plugin != plugin:
        raise SystemExit("a cópia não tem a mesma configuração da run original")

    def remote_call_refused(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("resume-copy não acessa APIs remotas")

    # Defense in depth: a remote client the run might still build fails at once.
    patches: List[Any] = [(engine_module, "BackendProcess", InProcessFake)]
    with contextlib.suppress(ImportError):
        import corpus2instruct.openai_api as openai_module
        patches.append((openai_module, "OpenAIBatchCoordinator", remote_call_refused))
    with contextlib.suppress(ImportError):
        import openai
        patches.extend([(openai, "OpenAI", remote_call_refused), (openai, "AsyncOpenAI", remote_call_refused)])
    originals = [(owner, name, getattr(owner, name)) for owner, name, _value in patches]
    for owner, name, value in patches:
        setattr(owner, name, value)
    try:
        report = engine_module.execute_plan(plan, config, run_dir=copy)
    finally:
        for owner, name, value in originals:
            setattr(owner, name, value)
    after = snapshot(copy)
    finished = {slot: value for slot, value in before["slots"].items() if value[0] in {"accepted", "skipped"}}
    # Attempts in flight at the stop are recovered as transport errors and may be
    # retried; outputs already stored ("generated") must only receive a verdict.
    in_flight = {cid for cid, value in before["attempts"].items() if value[1] in {"reserved", "prepared", "inflight"}}
    stored = {cid: value for cid, value in before["attempts"].items() if value[1] == "generated"}
    regenerated = []
    for cid, (slot, _status, attempt_no) in stored.items():
        verdict = after["attempts"].get(cid)
        if verdict is None or verdict[0] != slot or verdict[2] != attempt_no or verdict[1] == "generated":
            regenerated.append(cid)
        elif verdict[1] == "accept" and (
            after["slots"].get(slot, (None, None))[1] != cid
            or any(other not in before["attempts"] and value[0] == slot for other, value in after["attempts"].items())
        ):
            regenerated.append(cid)
    rows: Dict[str, List[str]] = {}
    for name, content in after["shards"].items():
        for line in content.decode("utf-8").splitlines():
            row = json.loads(line)
            rows.setdefault(Path(name).parts[1], []).append(row.get("id") or row.get("candidate_id") or json.dumps(row, sort_keys=True))
    accepted = sum(1 for value in after["slots"].values() if value[0] == "accepted")
    result = {
        "source": str(source), "copy": str(copy), "status": report.status,
        "slots_before": _count(before["slots"]), "slots_after": _count(after["slots"]),
        "finished_slots_changed": sorted(slot for slot, value in finished.items() if after["slots"].get(slot) != value),
        "terminal_attempts_changed": sorted(cid for cid, value in before["attempts"].items()
                                            if cid not in in_flight and cid not in stored and after["attempts"].get(cid) != value),
        "stored_outputs_evaluated": len(stored), "stored_outputs_regenerated": sorted(regenerated),
        "in_flight_attempts_recovered": len(in_flight),
        "new_attempts_on_finished_slots": sorted(cid for cid, value in after["attempts"].items() if cid not in before["attempts"] and value[0] in finished),
        "checkpoint_items_before": len(before["items"]), "checkpoint_items_after": len(after["items"]),
        "duplicated_checkpoint_items": len(after["items"]) - len(set(map(tuple, after["items"]))),
        "duplicated_checkpoint_rows": {fmt: len(ids) - len(set(ids)) for fmt, ids in rows.items()},
        "checkpoint_rows": {fmt: len(ids) for fmt, ids in rows.items()},
        "accepted_after": accepted,
        "previous_shards_kept_as_prefix": all(after["shards"].get(name, b"").startswith(content) for name, content in before["shards"].items()),
        "recorded_files_unchanged": frozen == {name: _sha256(copy / name) for name in frozen},
        "original_run_unchanged": original == tree(source),
    }
    result["ok"] = (
        not result["finished_slots_changed"] and not result["terminal_attempts_changed"]
        and not result["stored_outputs_regenerated"]
        and not result["new_attempts_on_finished_slots"] and result["duplicated_checkpoint_items"] == 0
        and not any(result["duplicated_checkpoint_rows"].values()) and result["previous_shards_kept_as_prefix"]
        and result["recorded_files_unchanged"] and result["original_run_unchanged"]
        and all(count == accepted for count in result["checkpoint_rows"].values())
    )
    return result


def _count(slots: Dict[str, Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for status, _candidate in slots.values():
        counts[status] = counts.get(status, 0) + 1
    return counts


# -- command line ----------------------------------------------------------------


def _load(path: str) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("data-manifest", help="hash the files Git does not track")
    manifest.add_argument("--checkout", type=Path, default=Path.cwd())
    manifest.add_argument("--out", required=True)
    manifest.add_argument("--size-only", action="append", default=[], help="relative prefix recorded with size and mtime only")
    compare = commands.add_parser("data-compare", help="compare two data manifests")
    compare.add_argument("before")
    compare.add_argument("after")
    compare.add_argument("--json")
    environment = commands.add_parser("env-compare", help="compare two virtualenvs byte by byte")
    environment.add_argument("old_venv", type=Path)
    environment.add_argument("new_venv", type=Path)
    environment.add_argument("--json")
    ids = commands.add_parser("identities", help="record config/plan hashes, run and label identities")
    ids.add_argument("--checkout", type=Path, default=Path.cwd())
    ids.add_argument("--out", required=True)
    ids_compare = commands.add_parser("identities-compare", help="compare two identity records")
    ids_compare.add_argument("before")
    ids_compare.add_argument("after")
    ids_compare.add_argument("--json")
    resume = commands.add_parser("resume-copy", help="resume a copy of a run with a fake backend")
    resume.add_argument("run_dir", type=Path)
    resume.add_argument("copy_dir", type=Path)
    resume.add_argument("--json")
    args = parser.parse_args(argv)
    if args.command == "data-manifest":
        payload = data_manifest(args.checkout, args.size_only)
        _write_json(args.out, payload)
        print(f"{len(payload['files'])} artefatos registrados (não versionados) em {args.out}")
        return 0
    if args.command == "identities":
        payload = identities(args.checkout)
        _write_json(args.out, payload)
        print(f"{len(payload['files'])} configs/planos, {len(payload['databases'])} bancos e {len(payload['labeler'])} entradas do rotulador ({payload['package']}) em {args.out}")
        return 0
    if args.command == "data-compare":
        report = data_compare(_load(args.before), _load(args.after))
    elif args.command == "env-compare":
        report = env_compare(args.old_venv, args.new_venv)
    elif args.command == "identities-compare":
        report = identities_compare(_load(args.before), _load(args.after))
    else:
        report = resume_copy(args.run_dir, args.copy_dir)
    _write_json(getattr(args, "json", None), report)
    print(json.dumps(report, indent=1, ensure_ascii=False, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
