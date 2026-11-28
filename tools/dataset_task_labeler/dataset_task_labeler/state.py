"""SQLite state of a labeling run.

Rows are identified by shard and row position. Identical classifier inputs
share one ``inputs`` entry, so each distinct input is evaluated once. Results
are keyed by the stage fingerprint (dataset revision, model, prompt and
taxonomy), which is what lets a resumed run reuse them safely.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import sqlite3
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from dataset_task_labeler.source import ShardInfo, ShardScan
from dataset_task_labeler.taxonomy import TASK_NAMES, UNCERTAIN, merge_review, needs_review


DATABASE_NAME = "run.db"
SCHEMA_VERSION = 1


class RunLock:
    """Keep a single coordinator in control of a run directory."""

    def __init__(self, run_dir: str | Path) -> None:
        self.path = Path(run_dir) / "run.lock"
        self._file: BinaryIO | None = None

    def __enter__(self) -> RunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = self.path.open("a+b")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_file.close()
            raise RuntimeError(f"run is already locked: {self.path.parent}") from exc
        except BaseException:
            lock_file.close()
            raise
        self._file = lock_file
        return self

    def __exit__(self, *_args: object) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _open_database(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    if read_only:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
    else:
        connection = sqlite3.connect(path, timeout=30)
        try:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute("PRAGMA foreign_keys = ON")
        except BaseException:
            connection.close()
            raise
    connection.row_factory = sqlite3.Row
    return connection


_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shards (
    shard_id INTEGER PRIMARY KEY,
    split TEXT NOT NULL,
    path TEXT NOT NULL UNIQUE,
    sha256 TEXT NOT NULL,
    size INTEGER,
    num_rows INTEGER NOT NULL,
    row_offset INTEGER NOT NULL,
    scanned INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS strata (
    stratum_id INTEGER PRIMARY KEY,
    value TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS inputs (
    input_id INTEGER PRIMARY KEY,
    input_hash BLOB NOT NULL UNIQUE,
    first_shard INTEGER NOT NULL,
    first_row INTEGER NOT NULL,
    first_global INTEGER NOT NULL,
    n_rows INTEGER NOT NULL,
    chars INTEGER NOT NULL,
    stratum_id INTEGER
);
CREATE INDEX IF NOT EXISTS inputs_by_first_global ON inputs(first_global);
CREATE TABLE IF NOT EXISTS rows (
    shard_id INTEGER NOT NULL,
    row INTEGER NOT NULL,
    input_id INTEGER NOT NULL,
    PRIMARY KEY (shard_id, row)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS fingerprints (
    fp_id INTEGER PRIMARY KEY,
    stage TEXT NOT NULL,
    fingerprint TEXT NOT NULL UNIQUE,
    engine_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    fp_id INTEGER NOT NULL,
    input_id INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('ok', 'long', 'error')),
    mask TEXT,
    raw TEXT,
    prompt_tokens INTEGER,
    budget INTEGER,
    needs_review INTEGER NOT NULL DEFAULT 0,
    truncated INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 1,
    error TEXT,
    worker TEXT,
    updated_at REAL NOT NULL,
    PRIMARY KEY (fp_id, input_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS audit (
    review_fp_id INTEGER NOT NULL,
    input_id INTEGER NOT NULL,
    task TEXT NOT NULL,
    primary_fp_id INTEGER,
    primary_value TEXT NOT NULL,
    review_value TEXT NOT NULL,
    decision TEXT NOT NULL,
    PRIMARY KEY (review_fp_id, input_id, task)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS progress (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scope (
    input_id INTEGER PRIMARY KEY,
    rank INTEGER NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY,
    at REAL NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class PendingItem:
    input_id: int
    shard_id: int
    row: int
    chars: int
    n_rows: int = 1
    attempts: int = 0
    """Attempts already recorded for this stage (0 when there is no result yet)."""
    primary_status: str | None = None
    primary_mask: str | None = None


@dataclass(frozen=True)
class ResultRecord:
    input_id: int
    status: str
    mask: str | None = None
    raw: str | None = None
    prompt_tokens: int | None = None
    budget: int | None = None
    error: str | None = None
    worker: str | None = None
    truncated: bool = False
    """The document exceeded the context and was judged on its leading tokens."""

    def __post_init__(self) -> None:
        if self.status not in {"ok", "long", "error"}:
            raise ValueError(f"invalid result status: {self.status}")
        if self.status == "ok" and (self.mask is None or len(self.mask) != len(TASK_NAMES)):
            raise ValueError("ok results need a full mask")


@dataclass(frozen=True)
class FinalDecision:
    mask: str | None
    """Final mask with 0/1/2. ``None`` while the input has no final decision."""
    reason: str
    """``primary``, ``review``, ``long``, or why the decision is missing."""


class RunState:
    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self.path = path
        self.read_only = read_only
        self.connection = _open_database(path, read_only=read_only)
        if not read_only:
            self.connection.executescript(_SCHEMA)
            columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(results)")}
            if "truncated" not in columns:
                self.connection.execute("ALTER TABLE results ADD COLUMN truncated INTEGER NOT NULL DEFAULT 0")
            self.connection.commit()
            self._set_meta_if_missing("schema_version", SCHEMA_VERSION)

    @classmethod
    def open(cls, work_dir: Path, *, read_only: bool = False) -> RunState:
        path = work_dir / DATABASE_NAME
        if read_only and not path.exists():
            raise FileNotFoundError(f"{path} not found")
        return cls(path, read_only=read_only)

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> RunState:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    # -- meta and events -------------------------------------------------

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return default if row is None else json.loads(row["value"])

    def set_meta(self, key: str, value: Any) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, _canonical_json(value)),
            )

    def _set_meta_if_missing(self, key: str, value: Any) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)", (key, _canonical_json(value))
            )

    def add_event(self, kind: str, payload: dict[str, Any] | None = None) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO events(at, kind, payload) VALUES (?, ?, ?)",
                (time.time(), kind, _canonical_json(payload or {})),
            )

    def events(self, kind: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT at, kind, payload FROM events"
        params: tuple[Any, ...] = ()
        if kind:
            query += " WHERE kind = ?"
            params = (kind,)
        rows = self.connection.execute(query + " ORDER BY event_id", params).fetchall()
        return [{"at": row["at"], "kind": row["kind"], **json.loads(row["payload"])} for row in rows]

    # -- shards and scans ------------------------------------------------

    def register_shards(self, shards: Sequence[ShardInfo]) -> None:
        existing = {row["path"]: row for row in self.connection.execute("SELECT * FROM shards")}
        if existing:
            if set(existing) != {shard.path for shard in shards}:
                raise RuntimeError("the work directory was prepared with a different set of shards")
            for shard in shards:
                row = existing[shard.path]
                stored = (row["shard_id"], row["split"], row["sha256"], row["num_rows"], row["row_offset"])
                current = (shard.shard_id, shard.split, shard.sha256, shard.num_rows, shard.row_offset)
                if stored != current:
                    raise RuntimeError(f"shard {shard.path} changed since the work directory was prepared")
            return
        with self.connection:
            self.connection.executemany(
                "INSERT INTO shards(shard_id, split, path, sha256, size, num_rows, row_offset) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (shard.shard_id, shard.split, shard.path, shard.sha256, shard.size, shard.num_rows, shard.row_offset)
                    for shard in shards
                ],
            )

    def shards(self, split: str | None = None) -> list[ShardInfo]:
        query = "SELECT * FROM shards"
        params: tuple[Any, ...] = ()
        if split is not None:
            query += " WHERE split = ?"
            params = (split,)
        return [
            ShardInfo(
                shard_id=row["shard_id"],
                split=row["split"],
                path=row["path"],
                sha256=row["sha256"],
                size=row["size"],
                num_rows=row["num_rows"],
                row_offset=row["row_offset"],
            )
            for row in self.connection.execute(query + " ORDER BY shard_id", params)
        ]

    def unscanned(self, split: str) -> list[ShardInfo]:
        scanned = {
            row["shard_id"]
            for row in self.connection.execute("SELECT shard_id FROM shards WHERE scanned = 1 AND split = ?", (split,))
        }
        return [shard for shard in self.shards(split) if shard.shard_id not in scanned]

    def _hash_index(self) -> dict[bytes, int]:
        return {
            bytes(row["input_hash"]): row["input_id"]
            for row in self.connection.execute("SELECT input_hash, input_id FROM inputs")
        }

    def store_scans(self, shards: dict[int, ShardInfo], scans: Iterable[ShardScan]) -> dict[str, int]:
        """Insert row → input mappings shard by shard; each shard commits atomically."""

        index = self._hash_index()
        strata = {row["value"]: row["stratum_id"] for row in self.connection.execute("SELECT * FROM strata")}
        next_id = (self.connection.execute("SELECT COALESCE(MAX(input_id), 0) FROM inputs").fetchone()[0]) + 1
        stats = {"rows": 0, "new_inputs": 0, "duplicate_rows": 0}
        for scan in scans:
            shard = shards[scan.shard_id]
            if scan.num_rows != shard.num_rows:
                raise RuntimeError(f"scan of {shard.path} saw {scan.num_rows} rows, expected {shard.num_rows}")
            new_inputs: list[tuple[Any, ...]] = []
            duplicates: dict[int, int] = {}
            mapping: list[tuple[int, int, int]] = []
            for row in range(scan.num_rows):
                digest = scan.hashes[row * 32 : (row + 1) * 32]
                input_id = index.get(digest)
                if input_id is None:
                    stratum = scan.strata[row]
                    stratum_id = strata.get(stratum)
                    if stratum_id is None:
                        stratum_id = len(strata) + 1
                        strata[stratum] = stratum_id
                        self.connection.execute(
                            "INSERT INTO strata(stratum_id, value) VALUES (?, ?)", (stratum_id, stratum)
                        )
                    input_id = next_id
                    next_id += 1
                    index[digest] = input_id
                    new_inputs.append(
                        (input_id, digest, scan.shard_id, row, shard.row_offset + row, 1, scan.chars[row], stratum_id)
                    )
                else:
                    duplicates[input_id] = duplicates.get(input_id, 0) + 1
                mapping.append((scan.shard_id, row, input_id))
            with self.connection:
                self.connection.executemany(
                    "INSERT INTO inputs(input_id, input_hash, first_shard, first_row, first_global, n_rows, chars, stratum_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    new_inputs,
                )
                self.connection.executemany(
                    "UPDATE inputs SET n_rows = n_rows + ? WHERE input_id = ?",
                    [(count, input_id) for input_id, count in duplicates.items()],
                )
                self.connection.executemany("INSERT INTO rows(shard_id, row, input_id) VALUES (?, ?, ?)", mapping)
                self.connection.execute("UPDATE shards SET scanned = 1 WHERE shard_id = ?", (scan.shard_id,))
            stats["rows"] += scan.num_rows
            stats["new_inputs"] += len(new_inputs)
            stats["duplicate_rows"] += sum(duplicates.values())
        return stats

    def scan_summary(self, split: str = "train") -> dict[str, int]:
        rows = self.connection.execute(
            "SELECT COUNT(*) FROM rows JOIN shards USING (shard_id) WHERE shards.split = ?", (split,)
        ).fetchone()[0]
        inputs = self.connection.execute("SELECT COUNT(*) FROM inputs").fetchone()[0]
        return {"rows": rows, "inputs": inputs, "duplicate_rows": rows - inputs}

    def strata(self) -> dict[int, str]:
        return {row["stratum_id"]: row["value"] for row in self.connection.execute("SELECT * FROM strata")}

    def max_input_id(self) -> int:
        return int(self.connection.execute("SELECT COALESCE(MAX(input_id), 0) FROM inputs").fetchone()[0])

    def input_ids_by_stratum(self) -> dict[int, list[int]]:
        grouped: dict[int, list[int]] = {}
        for row in self.connection.execute("SELECT input_id, stratum_id FROM inputs ORDER BY input_id"):
            grouped.setdefault(int(row[1] or 0), []).append(int(row[0]))
        return grouped

    def inputs_in_rows(self, shard_id: int, start: int, stop: int) -> list[int]:
        return [
            int(row[0])
            for row in self.connection.execute(
                "SELECT input_id FROM rows WHERE shard_id = ? AND row >= ? AND row < ? ORDER BY row", (shard_id, start, stop)
            )
        ]

    def items_for(self, input_ids: Sequence[int]) -> list[PendingItem]:
        """Inputs by id, sorted by shard and row so documents are read shard by shard."""

        items: list[PendingItem] = []
        unique = list(dict.fromkeys(input_ids))
        for start in range(0, len(unique), 900):
            chunk = unique[start : start + 900]
            placeholders = ",".join("?" * len(chunk))
            for row in self.connection.execute(
                f"SELECT input_id, first_shard, first_row, chars, n_rows, stratum_id FROM inputs WHERE input_id IN ({placeholders})",
                chunk,
            ):
                items.append(PendingItem(input_id=row[0], shard_id=row[1], row=row[2], chars=row[3], n_rows=row[4]))
        items.sort(key=lambda item: (item.shard_id, item.row))
        return items

    def strata_for(self, input_ids: Sequence[int]) -> dict[int, str]:
        names = self.strata()
        found: dict[int, str] = {}
        unique = list(dict.fromkeys(input_ids))
        for start in range(0, len(unique), 900):
            chunk = unique[start : start + 900]
            placeholders = ",".join("?" * len(chunk))
            for row in self.connection.execute(
                f"SELECT input_id, stratum_id FROM inputs WHERE input_id IN ({placeholders})", chunk
            ):
                found[int(row[0])] = names.get(int(row[1] or 0), "")
        return found

    # -- fingerprints and results ---------------------------------------

    def fingerprint_id(self, stage: str, fingerprint: str, engine: dict[str, Any]) -> int:
        row = self.connection.execute(
            "SELECT fp_id, stage FROM fingerprints WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()
        if row is not None:
            if row["stage"] != stage:
                raise RuntimeError(f"fingerprint {fingerprint[:12]} belongs to stage {row['stage']}, not {stage}")
            return int(row["fp_id"])
        with self.connection:
            cursor = self.connection.execute(
                "INSERT INTO fingerprints(stage, fingerprint, engine_json, created_at) VALUES (?, ?, ?, ?)",
                (stage, fingerprint, _canonical_json(engine), time.time()),
            )
        return int(cursor.lastrowid)

    def find_fingerprint(self, fingerprint: str) -> int | None:
        row = self.connection.execute("SELECT fp_id FROM fingerprints WHERE fingerprint = ?", (fingerprint,)).fetchone()
        return None if row is None else int(row["fp_id"])

    def write_results(self, fp_id: int, records: Sequence[ResultRecord]) -> None:
        if not records:
            return
        now = time.time()
        with self.connection:
            self.connection.executemany(
                """
                INSERT INTO results(fp_id, input_id, status, mask, raw, prompt_tokens, budget, needs_review,
                                    truncated, attempts, error, worker, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                ON CONFLICT(fp_id, input_id) DO UPDATE SET
                    status = excluded.status,
                    mask = excluded.mask,
                    raw = excluded.raw,
                    prompt_tokens = excluded.prompt_tokens,
                    budget = excluded.budget,
                    needs_review = excluded.needs_review,
                    truncated = excluded.truncated,
                    attempts = results.attempts + 1,
                    error = excluded.error,
                    worker = excluded.worker,
                    updated_at = excluded.updated_at
                """,
                [
                    (
                        fp_id,
                        record.input_id,
                        record.status,
                        record.mask,
                        record.raw,
                        record.prompt_tokens,
                        record.budget,
                        int(record.status == "long" or (record.status == "ok" and needs_review(record.mask or ""))),
                        int(record.truncated),
                        record.error,
                        record.worker,
                        now,
                    )
                    for record in records
                ],
            )

    def result_map(self, fp_id: int, input_ids: Sequence[int]) -> dict[int, sqlite3.Row]:
        found: dict[int, sqlite3.Row] = {}
        for start in range(0, len(input_ids), 900):
            chunk = list(input_ids[start : start + 900])
            placeholders = ",".join("?" * len(chunk))
            for row in self.connection.execute(
                f"SELECT * FROM results WHERE fp_id = ? AND input_id IN ({placeholders})", (fp_id, *chunk)
            ):
                found[int(row["input_id"])] = row
        return found

    # -- scope -----------------------------------------------------------

    def _has_table(self, name: str) -> bool:
        return self.connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None

    def scope_size(self) -> int:
        """Inputs of a selected pool that restricts labeling; 0 when every train row is in scope."""

        if not self._has_table("scope"):
            return 0
        return int(self.connection.execute("SELECT COUNT(*) FROM scope").fetchone()[0])

    def scope_ids(self) -> set[int]:
        if not self._has_table("scope"):
            return set()
        return {int(row[0]) for row in self.connection.execute("SELECT input_id FROM scope")}

    def set_scope(self, entries: Sequence[tuple[int, int]], info: dict[str, Any]) -> None:
        """Restrict labeling to ``(input_id, rank)`` entries, replacing any previous scope."""

        with self.connection:
            self.connection.execute("DELETE FROM scope")
            self.connection.executemany("INSERT INTO scope(input_id, rank) VALUES (?, ?)", entries)
        self.set_meta("scope", info)

    def _in_scope(self, scoped: bool, limit_global: int) -> tuple[str, list[Any]]:
        if scoped:
            return "i.input_id IN (SELECT input_id FROM scope)", []
        return "i.first_global < ?", [limit_global]

    def pending_primary(
        self,
        fp_id: int,
        *,
        limit_global: int,
        max_attempts: int,
        budget: int,
        shard_id: int | None = None,
        scoped: bool = False,
        wave: int = 25_000,
    ) -> list[PendingItem]:
        """Inputs in scope without a usable primary result.

        Row order by default. A pool scope is labeled in waves of ``wave``
        inputs in pool order, each read in row order: an interrupted run has
        labeled a prefix of the pool, and blocks still read shards sequentially.
        """

        where, scope_params = self._in_scope(scoped, limit_global)
        query = f"""
            SELECT i.input_id, i.first_shard, i.first_row, i.chars, i.n_rows, COALESCE(r.attempts, 0)
            FROM inputs i
            LEFT JOIN results r ON r.fp_id = ? AND r.input_id = i.input_id
            {"JOIN scope s ON s.input_id = i.input_id" if scoped else ""}
            WHERE {where}
              AND (r.input_id IS NULL
                   OR (r.status = 'error' AND r.attempts < ?)
                   OR (r.status = 'long' AND COALESCE(r.budget, -1) != ?))
        """
        params: list[Any] = [fp_id, *scope_params, max_attempts, budget]
        if shard_id is not None:
            query += " AND i.first_shard = ?"
            params.append(shard_id)
        if scoped:
            query += " ORDER BY s.rank / ?, i.first_global"
            params.append(max(1, wave))
        else:
            query += " ORDER BY i.first_global"
        return [
            PendingItem(input_id=row[0], shard_id=row[1], row=row[2], chars=row[3], n_rows=row[4], attempts=row[5])
            for row in self.connection.execute(query, params)
        ]

    def pending_review(
        self,
        primary_fp_id: int,
        review_fp_id: int,
        *,
        limit_global: int,
        max_attempts: int,
        scoped: bool = False,
    ) -> list[PendingItem]:
        where, scope_params = self._in_scope(scoped, limit_global)
        query = f"""
            SELECT i.input_id, i.first_shard, i.first_row, i.chars, i.n_rows, COALESCE(r.attempts, 0), p.status, p.mask
            FROM results p
            JOIN inputs i ON i.input_id = p.input_id
            LEFT JOIN results r ON r.fp_id = ? AND r.input_id = p.input_id
            WHERE p.fp_id = ?
              AND p.needs_review = 1
              AND {where}
              AND (r.input_id IS NULL OR (r.status = 'error' AND r.attempts < ?))
            ORDER BY i.first_global
        """
        return [
            PendingItem(
                input_id=row[0],
                shard_id=row[1],
                row=row[2],
                chars=row[3],
                n_rows=row[4],
                attempts=row[5],
                primary_status=row[6],
                primary_mask=row[7],
            )
            for row in self.connection.execute(query, (review_fp_id, primary_fp_id, *scope_params, max_attempts))
        ]

    def reset_errors(self, fp_ids: Sequence[int]) -> int:
        """Make permanently failed inputs eligible again (``run --retry-errors``)."""

        with self.connection:
            cursor = self.connection.executemany(
                "UPDATE results SET attempts = 0 WHERE fp_id = ? AND status = 'error'", [(fp_id,) for fp_id in fp_ids]
            )
        return cursor.rowcount

    def truncated_inputs(self, fp_id: int) -> int:
        return int(
            self.connection.execute(
                "SELECT COUNT(*) FROM results WHERE fp_id = ? AND truncated = 1 AND status = 'ok'", (fp_id,)
            ).fetchone()[0]
        )

    def error_inputs(self, fp_id: int, *, limit_global: int, max_attempts: int, scoped: bool = False) -> int:
        where, scope_params = self._in_scope(scoped, limit_global)
        return int(
            self.connection.execute(
                f"""
                SELECT COUNT(*) FROM results r JOIN inputs i ON i.input_id = r.input_id
                WHERE r.fp_id = ? AND r.status = 'error' AND r.attempts >= ? AND {where}
                """,
                (fp_id, max_attempts, *scope_params),
            ).fetchone()[0]
        )

    # -- audit -------------------------------------------------------------

    def write_audit(
        self,
        review_fp_id: int,
        primary_fp_id: int | None,
        decisions: Sequence[tuple[int, str, str, str, str]],
    ) -> None:
        """Record ``(input_id, task, primary_value, review_value, decision)`` tuples."""

        if not decisions:
            return
        with self.connection:
            self.connection.executemany(
                """
                INSERT INTO audit(review_fp_id, input_id, task, primary_fp_id, primary_value, review_value, decision)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(review_fp_id, input_id, task) DO UPDATE SET
                    primary_fp_id = excluded.primary_fp_id,
                    primary_value = excluded.primary_value,
                    review_value = excluded.review_value,
                    decision = excluded.decision
                """,
                [(review_fp_id, input_id, task, primary_fp_id, first, second, decision) for input_id, task, first, second, decision in decisions],
            )

    def audit_summary(self, review_fp_id: int) -> dict[str, dict[str, int]]:
        summary: dict[str, dict[str, int]] = {}
        for row in self.connection.execute(
            "SELECT task, decision, COUNT(*) AS n FROM audit WHERE review_fp_id = ? GROUP BY task, decision",
            (review_fp_id,),
        ):
            summary.setdefault(row["task"], {})[row["decision"]] = int(row["n"])
        return summary

    # -- progress ----------------------------------------------------------

    def write_progress(self, snapshot: dict[str, Any]) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO progress(key, value) VALUES ('snapshot', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (_canonical_json(snapshot),),
            )

    def read_progress(self) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT value FROM progress WHERE key = 'snapshot'").fetchone()
        return None if row is None else json.loads(row["value"])

    def scope_counts(self, primary_fp_id: int, review_fp_id: int, *, limit_global: int, max_attempts: int, scoped: bool = False) -> dict[str, int]:
        """Row-weighted counts for the inputs in scope, used to (re)seed progress."""

        where = "i.input_id IN (SELECT input_id FROM scope)" if scoped else "i.first_global < :limit"
        row = self.connection.execute(
            f"""
            SELECT
                COALESCE(SUM(i.n_rows), 0) AS target_rows,
                COUNT(*) AS target_inputs,
                COALESCE(SUM(CASE WHEN p.status IN ('ok', 'long') THEN i.n_rows END), 0) AS primary_rows,
                COALESCE(SUM(CASE WHEN p.status = 'ok' AND p.needs_review = 0 THEN i.n_rows
                                  WHEN p.needs_review = 1 AND r.status = 'ok' THEN i.n_rows END), 0) AS finalized_rows,
                COALESCE(SUM(CASE WHEN p.needs_review = 1 AND (r.status IS NULL OR r.status = 'error') THEN i.n_rows END), 0)
                    AS review_rows,
                COALESCE(SUM(CASE WHEN p.status = 'long' AND (r.status IS NULL OR r.status = 'error') THEN i.n_rows END), 0)
                    AS long_rows,
                COALESCE(SUM(CASE WHEN (p.status = 'error' AND p.attempts >= :max_attempts)
                                    OR (r.status = 'error' AND r.attempts >= :max_attempts) THEN i.n_rows END), 0)
                    AS error_rows
            FROM inputs i
            LEFT JOIN results p ON p.fp_id = :primary AND p.input_id = i.input_id
            LEFT JOIN results r ON r.fp_id = :review AND r.input_id = i.input_id
            WHERE {where}
            """,
            {"primary": primary_fp_id, "review": review_fp_id, "limit": limit_global, "max_attempts": max_attempts},
        ).fetchone()
        return {key: int(row[key]) for key in row.keys()}

    # -- final decisions -------------------------------------------------

    def iter_rows(self, shard_id: int) -> Iterator[tuple[int, int]]:
        yield from (
            (int(row[0]), int(row[1]))
            for row in self.connection.execute(
                "SELECT row, input_id FROM rows WHERE shard_id = ? ORDER BY row", (shard_id,)
            )
        )

    def final_decisions(self, primary_fp_id: int, review_fp_id: int, input_ids: Sequence[int]) -> dict[int, FinalDecision]:
        unique = sorted(set(input_ids))
        primary = self.result_map(primary_fp_id, unique)
        review = self.result_map(review_fp_id, unique)
        decisions: dict[int, FinalDecision] = {}
        for input_id in unique:
            decisions[input_id] = decide(primary.get(input_id), review.get(input_id))
        return decisions


def decide(primary: sqlite3.Row | dict[str, Any] | None, review: sqlite3.Row | dict[str, Any] | None) -> FinalDecision:
    """Final decision for one input from its primary and review results."""

    if primary is None:
        return FinalDecision(None, "missing_primary")
    if primary["status"] == "error":
        return FinalDecision(None, "primary_error")
    if primary["status"] == "ok" and not needs_review(primary["mask"]):
        return FinalDecision(primary["mask"], "primary")
    if review is None:
        return FinalDecision(None, "missing_review")
    if review["status"] != "ok":
        return FinalDecision(None, "review_error")
    if primary["status"] == "long":
        return FinalDecision(review["mask"], "long")
    merged, _unresolved = merge_review(primary["mask"], review["mask"])
    return FinalDecision(merged, "review")


def audit_decisions(input_id: int, primary_mask: str | None, review_mask: str) -> list[tuple[int, str, str, str, str]]:
    """Audit entries for every position the reviewer was asked to resolve."""

    entries: list[tuple[int, str, str, str, str]] = []
    for index, name in enumerate(TASK_NAMES):
        first = primary_mask[index] if primary_mask is not None else "-"
        if primary_mask is not None and first != UNCERTAIN:
            continue
        second = review_mask[index]
        if second == UNCERTAIN:
            decision = "excluded_uncertain"
        elif primary_mask is None:
            continue
        else:
            decision = "resolved_applicable" if second == "1" else "resolved_inapplicable"
        entries.append((input_id, name, first, second, decision))
    return entries
