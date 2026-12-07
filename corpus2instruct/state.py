from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from corpus2instruct.models import DatasetPlan, EvaluationResult, PlannedSlot, SFTCandidate
from corpus2instruct.quality import candidate_fingerprint


def _friendly_attempt_reason(error: str | None, issues: list[str], status: str) -> str:
    if error:
        if "JSONDecodeError" in error:
            return "Resposta do modelo nao foi um JSON valido"
        if "ValidationError" in error or "Pydantic" in error:
            return "Resposta fora do schema esperado"
        if "backend returned no response" in error:
            return "Backend nao retornou resposta"
        return error.splitlines()[0]
    if issues:
        return ", ".join(issues)
    return status


# Retries for claiming a checkpoint file index while replicas compete for it.
_CHECKPOINT_INDEX_ATTEMPTS = 20
_CHECKPOINT_INDEX_BACKOFF = 0.05

SCHEMA = """
CREATE TABLE IF NOT EXISTS slots (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    task TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    chunk_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    attempt_count INTEGER NOT NULL DEFAULT 0,
    accepted_candidate TEXT,
    skip_reason TEXT,
    variant TEXT,
    metadata_json TEXT
);
CREATE TABLE IF NOT EXISTS attempts (
    candidate_id TEXT PRIMARY KEY,
    slot_id TEXT NOT NULL,
    attempt_no INTEGER NOT NULL,
    document_id TEXT NOT NULL,
    status TEXT NOT NULL,
    candidate_json TEXT,
    request_json TEXT,
    response_json TEXT,
    evaluation_json TEXT,
    error TEXT,
    request_id TEXT,
    input_tokens INTEGER,
    cached_input_tokens INTEGER,
    cache_write_tokens INTEGER,
    output_tokens INTEGER,
    reasoning_tokens INTEGER,
    estimated_cost_microusd INTEGER,
    actual_cost_microusd INTEGER,
    provider_request_id TEXT,
    billing_mode TEXT,
    remote_batch_id TEXT,
    latency_seconds REAL,
    backend TEXT,
    model TEXT,
    skip_reason TEXT,
    dispatched INTEGER NOT NULL DEFAULT 0,
    backend_result_received INTEGER NOT NULL DEFAULT 0,
    speculative INTEGER NOT NULL DEFAULT 0,
    failure_kind TEXT,
    failure_code TEXT,
    failure_field TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(slot_id) REFERENCES slots(id)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS document_shards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    document_count INTEGER NOT NULL DEFAULT 0,
    byte_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    title TEXT,
    estimated_tokens INTEGER NOT NULL,
    stratum_json TEXT NOT NULL DEFAULT '[]',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    role TEXT NOT NULL DEFAULT 'primary',
    shard_path TEXT NOT NULL,
    byte_offset INTEGER NOT NULL,
    byte_length INTEGER NOT NULL,
    ordinal INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS checkpoint_shards (
    format TEXT NOT NULL,
    split TEXT NOT NULL,
    shard_index INTEGER NOT NULL,
    path TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'closed',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    closed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(format, split, shard_index)
);
CREATE TABLE IF NOT EXISTS checkpoint_items (
    candidate_id TEXT NOT NULL,
    format TEXT NOT NULL,
    split TEXT NOT NULL,
    shard_path TEXT NOT NULL,
    row_index INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(candidate_id, format, split)
);
CREATE TABLE IF NOT EXISTS accepted_fingerprints (
    fingerprint TEXT PRIMARY KEY,
    candidate_id TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS run_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS remote_batches (
    batch_key TEXT PRIMARY KEY,
    remote_batch_id TEXT UNIQUE,
    input_file_id TEXT,
    output_file_id TEXT,
    error_file_id TEXT,
    status TEXT NOT NULL,
    request_count INTEGER NOT NULL DEFAULT 0,
    completed_count INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    estimated_cost_microusd INTEGER NOT NULL DEFAULT 0,
    actual_cost_microusd INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def slot_from_row(row: sqlite3.Row | dict) -> PlannedSlot:
    keys = row.keys()
    metadata = row["metadata_json"] if "metadata_json" in keys else None
    return PlannedSlot(
        id=row["id"],
        document_id=row["document_id"],
        task=row["task"],
        difficulty=row["difficulty"],
        ordinal=row["ordinal"],
        chunk_id=row["chunk_id"],
        variant=row["variant"] if "variant" in keys else None,
        metadata=json.loads(metadata) if metadata else {},
    )


# Attempt outcomes reported by ``attempt_outcomes``. Their sum equals the
# number of attempt rows, so rejections, duplicates and transport failures
# reconcile with the attempted total.
ATTEMPT_OUTCOMES = (
    "accepted",
    "skipped",
    "format_invalid",
    "format_rejected",
    "quality_rejected",
    "duplicate",
    "transport_error",
    "interrupted",
    "preparation_error",
    "other_error",
    "superseded",
    "in_progress",
)


def _shard_clause(table: str, shard_index: int, shard_count: int) -> tuple[str, str, list[int]]:
    """SQL fragments restricting a table to one shard's documents.

    Returns (join, predicate, params). Both are empty for an unsharded run so
    the single-worker query stays exactly what it was.
    """
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError(f"invalid shard {shard_index}/{shard_count}")
    if shard_count == 1:
        return "", "", []
    return (
        f" JOIN documents ON documents.id = {table}.document_id",
        " AND documents.ordinal % ? = ?",
        [shard_count, shard_index],
    )



class RunState:
    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        self.read_only = read_only
        if read_only:
            uri = f"file:{self.path.resolve()}?mode=ro"
            self.connection = sqlite3.connect(uri, uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA busy_timeout = 30000")
        if not read_only:
            self.connection.execute("PRAGMA journal_mode = WAL")
            self.connection.execute("PRAGMA synchronous = NORMAL")
            self.connection.executescript(SCHEMA)
            self._migrate()
            self._create_indexes()

    def _migrate(self) -> None:
        columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(attempts)")}
        additions = {
            "request_id": "TEXT",
            "input_tokens": "INTEGER",
            "cached_input_tokens": "INTEGER",
            "cache_write_tokens": "INTEGER",
            "output_tokens": "INTEGER",
            "reasoning_tokens": "INTEGER",
            "estimated_cost_microusd": "INTEGER",
            "actual_cost_microusd": "INTEGER",
            "provider_request_id": "TEXT",
            "billing_mode": "TEXT",
            "remote_batch_id": "TEXT",
            "latency_seconds": "REAL",
            "backend": "TEXT",
            "model": "TEXT",
            "skip_reason": "TEXT",
            "dispatched": "INTEGER NOT NULL DEFAULT 0",
            "backend_result_received": "INTEGER NOT NULL DEFAULT 0",
            "speculative": "INTEGER NOT NULL DEFAULT 0",
            "failure_kind": "TEXT",
            "failure_code": "TEXT",
            "failure_field": "TEXT",
        }
        with self.connection:
            for name, definition in additions.items():
                if name not in columns:
                    self.connection.execute(f"ALTER TABLE attempts ADD COLUMN {name} {definition}")
            slot_columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(slots)")}
            if "chunk_id" not in slot_columns:
                self.connection.execute("ALTER TABLE slots ADD COLUMN chunk_id TEXT")
            if "skip_reason" not in slot_columns:
                self.connection.execute("ALTER TABLE slots ADD COLUMN skip_reason TEXT")
            for name in ("variant", "metadata_json"):
                if name not in slot_columns:
                    self.connection.execute(f"ALTER TABLE slots ADD COLUMN {name} TEXT")
            document_columns = {row["name"] for row in self.connection.execute("PRAGMA table_info(documents)")}
            if document_columns and "role" not in document_columns:
                self.connection.execute("ALTER TABLE documents ADD COLUMN role TEXT NOT NULL DEFAULT 'primary'")

    def _create_indexes(self) -> None:
        with self.connection:
            self.connection.execute("CREATE INDEX IF NOT EXISTS idx_slots_status_ordinal ON slots(status, ordinal)")
            self.connection.execute("CREATE INDEX IF NOT EXISTS idx_slots_attempt_count ON slots(attempt_count)")
            self.connection.execute("CREATE INDEX IF NOT EXISTS idx_attempts_status ON attempts(status)")
            self.connection.execute("CREATE INDEX IF NOT EXISTS idx_attempts_slot_attempt ON attempts(slot_id, attempt_no)")
            # record_attempt and record_skip look the attempt up by request_id
            # once per backend result. Without this index each lookup scans
            # every attempt row with its JSON: 634 ms at 156k attempts in the
            # CutIA run, growing with the run, and the main thread fell behind
            # the GPUs. With it, 0.03 ms.
            self.connection.execute("CREATE INDEX IF NOT EXISTS idx_attempts_request_id ON attempts(request_id)")
            self.connection.execute("CREATE INDEX IF NOT EXISTS idx_documents_role_ordinal ON documents(role, ordinal)")
            self.connection.execute("CREATE INDEX IF NOT EXISTS idx_checkpoint_items_format ON checkpoint_items(format, split)")

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "RunState":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Group multiple writes into a single commit; joins an already-open transaction."""
        if self.connection.in_transaction:
            yield
        else:
            with self.connection:
                yield

    def initialize(self, plan: DatasetPlan) -> None:
        if not plan.slots:
            return
        self.insert_slots(plan.slots)

    def insert_slots(self, slots: list[PlannedSlot]) -> None:
        with self.connection:
            self.connection.executemany(
                "INSERT OR IGNORE INTO slots("
                "id, document_id, task, difficulty, ordinal, chunk_id, variant, metadata_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        slot.id,
                        slot.document_id,
                        slot.task,
                        slot.difficulty,
                        slot.ordinal,
                        slot.chunk_id,
                        slot.variant,
                        json.dumps(slot.metadata, ensure_ascii=False) if slot.metadata else None,
                    )
                    for slot in slots
                ],
            )

    def pending_slots(
        self,
        max_attempts: int,
        limit: int | None = None,
        shard_index: int = 0,
        shard_count: int = 1,
    ) -> list[tuple[PlannedSlot, int]]:
        """Pending slots in plan order, optionally restricted to one shard.

        Shards are cut on the document, never on the slot, so every task of a
        document lands on the same worker and keeps sharing its prompt prefix
        in the engine's cache.
        """
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError(f"invalid shard {shard_index}/{shard_count}")
        params: list[int] = [max_attempts]
        if shard_count > 1:
            query = (
                "SELECT slots.* FROM slots "
                "JOIN documents ON documents.id = slots.document_id "
                "WHERE slots.status = 'pending' AND slots.attempt_count < ? "
                "AND documents.ordinal % ? = ?"
            )
            params.extend([shard_count, shard_index])
            suffix = " ORDER BY slots.ordinal"
        else:
            query = "SELECT * FROM slots WHERE status = 'pending' AND attempt_count < ?"
            suffix = " ORDER BY ordinal"
        if limit is not None:
            suffix += " LIMIT ?"
            params.append(limit)
        rows = self.connection.execute(query + suffix, params).fetchall()
        return [(slot_from_row(row), int(row["attempt_count"]) + 1) for row in rows]

    def shard_progress(self, max_attempts: int, shard_index: int, shard_count: int) -> dict[str, int]:
        """Slot counts for one shard, so a worker can judge its own slice.

        Run-wide counts cannot answer this: a worker that finished its
        documents is done even while its siblings still have work.
        """
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError(f"invalid shard {shard_index}/{shard_count}")
        row = self.connection.execute(
            "SELECT "
            "SUM(CASE WHEN slots.status = 'pending' AND slots.attempt_count < ? THEN 1 ELSE 0 END) AS pending, "
            "SUM(CASE WHEN slots.status = 'pending' AND slots.attempt_count >= ? THEN 1 ELSE 0 END) AS exhausted, "
            "SUM(CASE WHEN slots.status IN ('accepted', 'skipped') THEN 1 ELSE 0 END) AS terminal, "
            "COUNT(*) AS total "
            "FROM slots JOIN documents ON documents.id = slots.document_id "
            "WHERE documents.ordinal % ? = ?",
            (max_attempts, max_attempts, shard_count, shard_index),
        ).fetchone()
        return {key: int(row[key] or 0) for key in ("pending", "exhausted", "terminal", "total")}

    def slots(self, limit: int | None = None) -> list[PlannedSlot]:
        suffix = " ORDER BY ordinal"
        params: list[int] = []
        if limit is not None:
            suffix += " LIMIT ?"
            params.append(limit)
        rows = self.connection.execute("SELECT * FROM slots" + suffix, params).fetchall()
        return [slot_from_row(row) for row in rows]

    def slot(self, slot_id: str) -> PlannedSlot | None:
        row = self.connection.execute("SELECT * FROM slots WHERE id = ?", (slot_id,)).fetchone()
        return slot_from_row(row) if row is not None else None

    def reserve_attempt(
        self,
        *,
        slot_id: str,
        attempt: int,
        document_id: str,
        request_id: str,
        backend: str,
        model: str,
    ) -> bool:
        """Atomically consume an attempt number before request preparation.

        Matrix execution uses this reservation as its durable attempt boundary.
        A repeated scheduler pass cannot reserve the same slot attempt twice;
        physical calls are counted separately only after dispatch.
        """

        with self.connection:
            slot = self.connection.execute(
                "SELECT status, attempt_count FROM slots WHERE id = ?",
                (slot_id,),
            ).fetchone()
            if (
                slot is None
                or slot["status"] != "pending"
                or int(slot["attempt_count"]) + 1 != attempt
            ):
                return False
            existing = self.connection.execute(
                "SELECT 1 FROM attempts WHERE candidate_id = ? "
                "OR (slot_id = ? AND attempt_no = ?) LIMIT 1",
                (request_id, slot_id, attempt),
            ).fetchone()
            if existing is not None:
                return False
            updated = self.connection.execute(
                "UPDATE slots SET attempt_count = ? "
                "WHERE id = ? AND status = 'pending' AND attempt_count = ?",
                (attempt, slot_id, attempt - 1),
            )
            if updated.rowcount != 1:
                return False
            self.connection.execute(
                "INSERT INTO attempts("
                "candidate_id, slot_id, attempt_no, document_id, status, request_id, backend, model"
                ") VALUES (?, ?, ?, ?, 'reserved', ?, ?, ?)",
                (
                    request_id,
                    slot_id,
                    attempt,
                    document_id,
                    request_id,
                    backend,
                    model,
                ),
            )
        return True

    def mark_attempt_prepared(
        self,
        request_id: str,
        *,
        request_json: str | None = None,
    ) -> bool:
        """Persist a fully prepared request without counting a backend call."""

        with self.connection:
            updated = self.connection.execute(
                "UPDATE attempts SET status = 'prepared', "
                "request_json = COALESCE(?, request_json) "
                "WHERE request_id = ? AND status = 'reserved'",
                (request_json, request_id),
            )
        return updated.rowcount == 1

    def mark_attempts_dispatched(self, request_ids: list[str]) -> set[str]:
        """Mark requests handed to the backend and return those durably marked."""

        if not request_ids:
            return set()
        dispatched: set[str] = set()
        with self.connection:
            for start in range(0, len(request_ids), 900):
                chunk = request_ids[start : start + 900]
                placeholders = ",".join("?" for _ in chunk)
                rows = self.connection.execute(
                    f"SELECT request_id FROM attempts "
                    f"WHERE status = 'prepared' AND request_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                newly_dispatched = {str(row["request_id"]) for row in rows}
                if not newly_dispatched:
                    continue
                self.connection.execute(
                    f"UPDATE attempts SET status = 'inflight', dispatched = 1 "
                    f"WHERE status = 'prepared' AND request_id IN ({placeholders})",
                    chunk,
                )
                dispatched.update(newly_dispatched)
        return dispatched

    def reserve_attempt_cost(
        self,
        request_id: str,
        *,
        estimated_cost_microusd: int,
        stop_microusd: int,
    ) -> bool:
        """Reserve estimated API spend before a prepared request is dispatched."""

        with self.connection:
            totals = self.connection.execute(
                "SELECT COALESCE(SUM(actual_cost_microusd), 0) actual, "
                "COALESCE(SUM(CASE WHEN status IN ('reserved', 'prepared', 'inflight') "
                "AND actual_cost_microusd IS NULL "
                "THEN estimated_cost_microusd ELSE 0 END), 0) reserved "
                "FROM attempts"
            ).fetchone()
            projected = (
                int(totals["actual"] or 0)
                + int(totals["reserved"] or 0)
                + int(estimated_cost_microusd)
            )
            if projected > stop_microusd:
                return False
            updated = self.connection.execute(
                "UPDATE attempts SET estimated_cost_microusd = ? "
                "WHERE request_id = ? AND status = 'prepared'",
                (estimated_cost_microusd, request_id),
            )
        return updated.rowcount == 1

    def release_prepared_attempt(self, request_id: str) -> bool:
        """Undo a reservation that was never dispatched, including its slot attempt."""

        with self.connection:
            row = self.connection.execute(
                "SELECT slot_id, attempt_no FROM attempts "
                "WHERE request_id = ? AND status IN ('reserved', 'prepared') AND dispatched = 0",
                (request_id,),
            ).fetchone()
            if row is None:
                return False
            self.connection.execute("DELETE FROM attempts WHERE request_id = ?", (request_id,))
            self.connection.execute(
                "UPDATE slots SET attempt_count = MAX(0, attempt_count - 1) "
                "WHERE id = ? AND status = 'pending' AND attempt_count = ?",
                (row["slot_id"], row["attempt_no"]),
            )
        return True

    def upsert_remote_batch(
        self,
        *,
        batch_key: str,
        status: str,
        remote_batch_id: str | None = None,
        input_file_id: str | None = None,
        output_file_id: str | None = None,
        error_file_id: str | None = None,
        request_count: int = 0,
        completed_count: int = 0,
        failed_count: int = 0,
        estimated_cost_microusd: int = 0,
        actual_cost_microusd: int = 0,
        metadata: dict | None = None,
    ) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO remote_batches("
                "batch_key, remote_batch_id, input_file_id, output_file_id, error_file_id, "
                "status, request_count, completed_count, failed_count, estimated_cost_microusd, "
                "actual_cost_microusd, metadata_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(batch_key) DO UPDATE SET "
                "remote_batch_id=COALESCE(excluded.remote_batch_id, remote_batches.remote_batch_id), "
                "input_file_id=COALESCE(excluded.input_file_id, remote_batches.input_file_id), "
                "output_file_id=COALESCE(excluded.output_file_id, remote_batches.output_file_id), "
                "error_file_id=COALESCE(excluded.error_file_id, remote_batches.error_file_id), "
                "status=excluded.status, request_count=MAX(remote_batches.request_count, excluded.request_count), "
                "completed_count=excluded.completed_count, failed_count=excluded.failed_count, "
                "estimated_cost_microusd=MAX(remote_batches.estimated_cost_microusd, excluded.estimated_cost_microusd), "
                "actual_cost_microusd=MAX(remote_batches.actual_cost_microusd, excluded.actual_cost_microusd), "
                "metadata_json=excluded.metadata_json, updated_at=CURRENT_TIMESTAMP",
                (
                    batch_key,
                    remote_batch_id,
                    input_file_id,
                    output_file_id,
                    error_file_id,
                    status,
                    request_count,
                    completed_count,
                    failed_count,
                    estimated_cost_microusd,
                    actual_cost_microusd,
                    json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )

    def remote_batches(self, *, terminal: bool | None = None) -> list[dict]:
        condition = ""
        if terminal is True:
            condition = " WHERE status IN ('completed', 'failed', 'expired', 'cancelled', 'processed')"
        elif terminal is False:
            condition = " WHERE status NOT IN ('completed', 'failed', 'expired', 'cancelled', 'processed')"
        rows = self.connection.execute(
            "SELECT * FROM remote_batches" + condition + " ORDER BY created_at, batch_key"
        ).fetchall()
        return [dict(row) for row in rows]

    def link_attempts_to_remote_batch(
        self,
        *,
        request_ids: list[str],
        remote_batch_id: str,
    ) -> None:
        if not request_ids:
            return
        with self.connection:
            for start in range(0, len(request_ids), 900):
                chunk = request_ids[start : start + 900]
                placeholders = ",".join("?" for _ in chunk)
                self.connection.execute(
                    f"UPDATE attempts SET remote_batch_id = ?, billing_mode = 'batch', "
                    f"status = 'inflight', dispatched = 1 "
                    f"WHERE request_id IN ({placeholders})",
                    [remote_batch_id, *chunk],
                )

    def inflight_batch_attempts(self, remote_batch_id: str) -> list[dict]:
        rows = self.connection.execute(
            "SELECT * FROM attempts WHERE remote_batch_id = ? "
            "AND status IN ('reserved', 'prepared', 'inflight') ORDER BY slot_id, attempt_no",
            (remote_batch_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def unlinked_inflight_request_ids(self) -> set[str]:
        return {
            str(row["request_id"])
            for row in self.connection.execute(
                "SELECT request_id FROM attempts "
                "WHERE status IN ('reserved', 'prepared', 'inflight') "
                "AND remote_batch_id IS NULL AND request_id IS NOT NULL"
            )
        }

    def mark_attempt_inflight(
        self,
        request_id: str,
        *,
        request_json: str | None = None,
    ) -> bool:
        """Compatibility helper for reserving one prepared backend dispatch."""

        if not self.mark_attempt_prepared(request_id, request_json=request_json):
            return False
        return request_id in self.mark_attempts_dispatched([request_id])

    def recover_inflight_attempts(
        self,
        *,
        error: str = "interrupted inflight request was not replayed",
        request_ids: set[str] | None = None,
        failure_kind: str = "interrupted",
    ) -> int:
        """Finalize unfinished reservations without replaying their request IDs."""

        if request_ids is None:
            rows = self.connection.execute(
                "SELECT candidate_id FROM attempts "
                "WHERE status IN ('reserved', 'prepared', 'inflight')"
            ).fetchall()
            candidate_ids = [str(row["candidate_id"]) for row in rows]
        else:
            candidate_ids = []
            values = sorted(request_ids)
            for start in range(0, len(values), 900):
                chunk = values[start : start + 900]
                placeholders = ",".join("?" for _ in chunk)
                rows = self.connection.execute(
                    f"SELECT candidate_id FROM attempts "
                    f"WHERE status IN ('reserved', 'prepared', 'inflight') "
                    f"AND request_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                candidate_ids.extend(str(row["candidate_id"]) for row in rows)
        if not candidate_ids:
            return 0
        recovered = 0
        with self.connection:
            for start in range(0, len(candidate_ids), 900):
                chunk = candidate_ids[start : start + 900]
                placeholders = ",".join("?" for _ in chunk)
                updated = self.connection.execute(
                    f"UPDATE attempts SET status = 'error', error = ?, failure_kind = ? "
                    f"WHERE status IN ('reserved', 'prepared', 'inflight') "
                    f"AND candidate_id IN ({placeholders})",
                    [error, failure_kind, *chunk],
                )
                recovered += int(updated.rowcount)
        return recovered

    def record_attempt(
        self,
        candidate: SFTCandidate | None,
        *,
        slot_id: str,
        attempt: int,
        document_id: str,
        request_json: str | None = None,
        response_json: str | None = None,
        error: str | None = None,
        request_id: str | None = None,
        input_tokens: int | None = None,
        cached_input_tokens: int | None = None,
        cache_write_tokens: int | None = None,
        output_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        estimated_cost_microusd: int | None = None,
        actual_cost_microusd: int | None = None,
        provider_request_id: str | None = None,
        billing_mode: str | None = None,
        remote_batch_id: str | None = None,
        latency_seconds: float | None = None,
        backend: str | None = None,
        model: str | None = None,
        dispatched: bool = False,
        backend_result_received: bool = False,
        failure_kind: str | None = None,
        failure_code: str | None = None,
        failure_field: str | None = None,
    ) -> None:
        candidate_id = candidate.id if candidate else f"{slot_id}-a{attempt}"
        status = "generated" if candidate else "error"
        if candidate is not None:
            failure_kind = failure_code = failure_field = None
        if estimated_cost_microusd is None and request_id is not None:
            existing = self.connection.execute(
                "SELECT estimated_cost_microusd FROM attempts WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if existing is not None:
                estimated_cost_microusd = existing["estimated_cost_microusd"]
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO attempts("
                "candidate_id, slot_id, attempt_no, document_id, status, candidate_json, request_json, "
                "response_json, error, request_id, input_tokens, cached_input_tokens, cache_write_tokens, "
                "output_tokens, reasoning_tokens, estimated_cost_microusd, actual_cost_microusd, "
                "provider_request_id, billing_mode, remote_batch_id, latency_seconds, backend, model, "
                "dispatched, backend_result_received, failure_kind, failure_code, failure_field"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    candidate_id,
                    slot_id,
                    attempt,
                    document_id,
                    status,
                    candidate.model_dump_json() if candidate else None,
                    request_json,
                    response_json,
                    error,
                    request_id,
                    input_tokens,
                    cached_input_tokens,
                    cache_write_tokens,
                    output_tokens,
                    reasoning_tokens,
                    estimated_cost_microusd,
                    actual_cost_microusd,
                    provider_request_id,
                    billing_mode,
                    remote_batch_id,
                    latency_seconds,
                    backend,
                    model,
                    int(dispatched),
                    int(backend_result_received),
                    failure_kind,
                    failure_code,
                    failure_field,
                ),
            )
            self.connection.execute(
                "UPDATE slots SET attempt_count = MAX(attempt_count, ?) WHERE id = ?",
                (attempt, slot_id),
            )

    def record_skip(
        self,
        *,
        slot_id: str,
        attempt: int,
        document_id: str,
        reason: str,
        request_json: str | None = None,
        response_json: str | None = None,
        request_id: str | None = None,
        input_tokens: int | None = None,
        cached_input_tokens: int | None = None,
        cache_write_tokens: int | None = None,
        output_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        estimated_cost_microusd: int | None = None,
        actual_cost_microusd: int | None = None,
        provider_request_id: str | None = None,
        billing_mode: str | None = None,
        remote_batch_id: str | None = None,
        latency_seconds: float | None = None,
        backend: str | None = None,
        model: str | None = None,
    ) -> None:
        candidate_id = f"{slot_id}-a{attempt}"
        if estimated_cost_microusd is None and request_id is not None:
            existing = self.connection.execute(
                "SELECT estimated_cost_microusd FROM attempts WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if existing is not None:
                estimated_cost_microusd = existing["estimated_cost_microusd"]
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO attempts("
                "candidate_id, slot_id, attempt_no, document_id, status, candidate_json, request_json, "
                "response_json, error, request_id, input_tokens, cached_input_tokens, cache_write_tokens, "
                "output_tokens, reasoning_tokens, estimated_cost_microusd, actual_cost_microusd, "
                "provider_request_id, billing_mode, remote_batch_id, latency_seconds, backend, model, "
                "skip_reason, dispatched, backend_result_received"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    candidate_id,
                    slot_id,
                    attempt,
                    document_id,
                    "skipped",
                    None,
                    request_json,
                    response_json,
                    None,
                    request_id,
                    input_tokens,
                    cached_input_tokens,
                    cache_write_tokens,
                    output_tokens,
                    reasoning_tokens,
                    estimated_cost_microusd,
                    actual_cost_microusd,
                    provider_request_id,
                    billing_mode,
                    remote_batch_id,
                    latency_seconds,
                    backend,
                    model,
                    reason,
                    1,
                    1,
                ),
            )
            self.connection.execute(
                "UPDATE slots SET status = 'skipped', attempt_count = MAX(attempt_count, ?), "
                "accepted_candidate = NULL, skip_reason = ? WHERE id = ? AND status = 'pending'",
                (attempt, reason, slot_id),
            )

    def attempt_keys(self) -> set[tuple[str, int]]:
        return {
            (str(row["slot_id"]), int(row["attempt_no"]))
            for row in self.connection.execute("SELECT slot_id, attempt_no FROM attempts")
        }

    def accepted_slot_ids(self) -> set[str]:
        return {
            str(row["id"])
            for row in self.connection.execute("SELECT id FROM slots WHERE status = 'accepted'")
        }

    def accepted_slot_ids_for(self, slot_ids: set[str]) -> set[str]:
        if not slot_ids:
            return set()
        accepted: set[str] = set()
        values = list(slot_ids)
        for start in range(0, len(values), 900):
            chunk = values[start : start + 900]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT id FROM slots WHERE status = 'accepted' AND id IN ({placeholders})",
                chunk,
            )
            accepted.update(str(row["id"]) for row in rows)
        return accepted

    def terminal_slot_ids_for(self, slot_ids: set[str]) -> set[str]:
        if not slot_ids:
            return set()
        terminal: set[str] = set()
        values = list(slot_ids)
        for start in range(0, len(values), 900):
            chunk = values[start : start + 900]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT id FROM slots WHERE status IN ('accepted', 'skipped') "
                f"AND id IN ({placeholders})",
                chunk,
            )
            terminal.update(str(row["id"]) for row in rows)
        return terminal

    def generated_candidates(self) -> Iterator[SFTCandidate]:
        rows = self.connection.execute(
            "SELECT candidate_json FROM attempts WHERE status = 'generated' AND candidate_json IS NOT NULL "
            "ORDER BY slot_id, attempt_no"
        )
        for row in rows:
            yield SFTCandidate.model_validate_json(row["candidate_json"])

    def generated_candidates_batch(
        self, limit: int, shard_index: int = 0, shard_count: int = 1
    ) -> Iterator[SFTCandidate]:
        """Candidates awaiting evaluation, restricted to this worker's documents.

        Without the shard filter a worker evaluates and checkpoints candidates
        another worker generated, and the same candidate reaches two checkpoint
        files.
        """
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError(f"invalid shard {shard_index}/{shard_count}")
        if shard_count > 1:
            rows = self.connection.execute(
                "SELECT a.candidate_json FROM attempts a "
                "JOIN slots s ON s.id = a.slot_id "
                "JOIN documents d ON d.id = s.document_id "
                "WHERE a.status = 'generated' AND a.candidate_json IS NOT NULL "
                "AND d.ordinal % ? = ? "
                "ORDER BY s.ordinal, a.attempt_no LIMIT ?",
                (shard_count, shard_index, limit),
            )
        else:
            rows = self.connection.execute(
                "SELECT a.candidate_json FROM attempts a JOIN slots s ON s.id = a.slot_id "
                "WHERE a.status = 'generated' AND a.candidate_json IS NOT NULL "
                "ORDER BY s.ordinal, a.attempt_no LIMIT ?",
                (limit,),
            )
        for row in rows:
            yield SFTCandidate.model_validate_json(row["candidate_json"])

    def attempted_document_counts(self) -> dict[str, int]:
        return {
            str(row["document_id"]): int(row["count"])
            for row in self.connection.execute(
                "SELECT document_id, COUNT(*) count FROM attempts GROUP BY document_id"
            )
        }

    def mark_superseded(self, candidate: SFTCandidate, reason: str = "slot_already_terminal") -> None:
        with self.transaction():
            self.connection.execute(
                "UPDATE attempts SET status = 'superseded', speculative = 1, error = ? WHERE candidate_id = ?",
                (reason, candidate.id),
            )

    def record_evaluation(self, candidate: SFTCandidate, evaluation: EvaluationResult) -> None:
        with self.transaction():
            failure_kind = None
            failure_code = None
            if evaluation.verdict != "accept":
                failure_kind = str(evaluation.metadata.get("failure_kind") or "quality")
                failure_code = evaluation.issues[0] if evaluation.issues else None
            self.connection.execute(
                "UPDATE attempts SET status = ?, evaluation_json = ?, failure_kind = ?, "
                "failure_code = ?, failure_field = ? WHERE candidate_id = ?",
                (
                    evaluation.verdict,
                    evaluation.model_dump_json(),
                    failure_kind,
                    failure_code,
                    evaluation.metadata.get("failure_field"),
                    candidate.id,
                ),
            )
            if evaluation.verdict == "accept":
                self.connection.execute(
                    "UPDATE slots SET status = 'accepted', accepted_candidate = ? WHERE id = ?",
                    (candidate.model_dump_json(), candidate.slot_id),
                )
                self.connection.execute(
                    "INSERT OR IGNORE INTO accepted_fingerprints(fingerprint, candidate_id) VALUES (?, ?)",
                    (candidate_fingerprint(candidate.instruction, candidate.input, candidate.output), candidate.id),
                )

    def accepted_candidates(self, shard_index: int = 0, shard_count: int = 1) -> Iterator[SFTCandidate]:
        join, where, params = _shard_clause("slots", shard_index, shard_count)
        rows = self.connection.execute(
            "SELECT slots.accepted_candidate FROM slots" + join
            + " WHERE slots.status = 'accepted'" + where + " ORDER BY slots.ordinal",
            params,
        )
        for row in rows:
            yield SFTCandidate.model_validate_json(row["accepted_candidate"])

    def accepted_document_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for candidate in self.accepted_candidates():
            counts[candidate.document_id] = counts.get(candidate.document_id, 0) + 1
        return counts

    def counts(self, shard_index: int = 0, shard_count: int = 1) -> dict[str, int]:
        """Slot and attempt totals, optionally for one shard only.

        A worker's report must describe its own slice; run-wide numbers make a
        replica look as if it did the whole run.
        """
        slot_join, slot_where, slot_params = _shard_clause("slots", shard_index, shard_count)
        attempt_join, attempt_where, attempt_params = _shard_clause("attempts", shard_index, shard_count)
        slots = self.connection.execute(
            "SELECT COUNT(*) total, SUM(slots.status = 'accepted') accepted, "
            "SUM(slots.status = 'skipped') skipped, SUM(slots.status = 'pending') pending "
            "FROM slots" + slot_join + " WHERE 1 = 1" + slot_where,
            slot_params,
        ).fetchone()
        attempts = self.connection.execute(
            "SELECT COUNT(*) total, SUM(attempts.status = 'reject') rejected, "
            "SUM(attempts.status = 'review') reviewed, SUM(attempts.status = 'error') errors, "
            "SUM(attempts.status = 'generated') generated, "
            "SUM(attempts.dispatched = 1) dispatched_calls, "
            "SUM(attempts.backend_result_received = 1) completed_calls, "
            "SUM(attempts.speculative = 1) speculative "
            "FROM attempts" + attempt_join + " WHERE 1 = 1" + attempt_where,
            attempt_params,
        ).fetchone()
        plan = self.get_metadata("plan", {})
        # Assigned runs never invoke a judge. Keep the historical JSON scan
        # only for legacy runs whose recorded evaluations may include one.
        llm_judged = 0
        if not isinstance(plan, dict) or plan.get("recipe") != "assigned-v1":
            llm_judged = self.connection.execute(
                "SELECT COUNT(*) FROM attempts" + attempt_join +
                " WHERE attempts.evaluation_json LIKE '%\"selected_for_llm\":true%'" + attempt_where,
                attempt_params,
            ).fetchone()[0]
        return {
            "target": int(slots["total"] or 0),
            "accepted": int(slots["accepted"] or 0),
            "skipped": int(slots["skipped"] or 0),
            "pending": int(slots["pending"] or 0),
            "attempted": int(attempts["total"] or 0),
            "rejected": int(attempts["rejected"] or 0),
            "reviewed": int(attempts["reviewed"] or 0),
            "errors": int(attempts["errors"] or 0),
            "generated": int(attempts["generated"] or 0),
            "attempted_calls": int(attempts["dispatched_calls"] or 0),
            "completed_calls": int(attempts["completed_calls"] or 0),
            "speculative": int(attempts["speculative"] or 0),
            "llm_judged": int(llm_judged or 0),
        }

    def progress_counts(
        self, max_attempts: int, shard_index: int = 0, shard_count: int = 1
    ) -> dict[str, int]:
        counts = self.counts(shard_index, shard_count)
        join, where, params = _shard_clause("slots", shard_index, shard_count)
        exhausted = self.connection.execute(
            "SELECT COUNT(*) FROM slots" + join +
            " WHERE slots.status = 'pending' AND slots.attempt_count >= ?" + where,
            [max_attempts, *params],
        ).fetchone()[0]
        pending = self.connection.execute(
            "SELECT COUNT(*) FROM slots" + join +
            " WHERE slots.status = 'pending' AND slots.attempt_count < ?" + where,
            [max_attempts, *params],
        ).fetchone()[0]
        counts["exhausted"] = int(exhausted or 0)
        counts["pending"] = int(pending or 0)
        counts["finalized"] = counts["accepted"] + counts["skipped"]
        return counts

    def token_totals(self, shard_index: int = 0, shard_count: int = 1) -> dict[str, int | float]:
        join, where, params = _shard_clause("attempts", shard_index, shard_count)
        row = self.connection.execute(
            "SELECT SUM(attempts.input_tokens) input_tokens, "
            "SUM(attempts.cached_input_tokens) cached_input_tokens, "
            "SUM(attempts.cache_write_tokens) cache_write_tokens, "
            "SUM(attempts.output_tokens) output_tokens, "
            "SUM(attempts.reasoning_tokens) reasoning_tokens "
            "FROM attempts" + join + " WHERE 1 = 1" + where,
            params,
        ).fetchone()
        input_tokens = int(row["input_tokens"] or 0)
        cached_tokens = int(row["cached_input_tokens"] or 0)
        cache_write_tokens = int(row["cache_write_tokens"] or 0)
        return {
            "input_tokens": input_tokens,
            "ordinary_input_tokens": max(0, input_tokens - cached_tokens - cache_write_tokens),
            "cached_input_tokens": cached_tokens,
            "cache_write_tokens": int(row["cache_write_tokens"] or 0),
            "output_tokens": int(row["output_tokens"] or 0),
            "reasoning_tokens": int(row["reasoning_tokens"] or 0),
            "cache_hit_rate": round(cached_tokens / input_tokens, 6) if input_tokens else 0.0,
        }

    def cost_totals(self, shard_index: int = 0, shard_count: int = 1) -> dict[str, int | float]:
        join, where, params = _shard_clause("attempts", shard_index, shard_count)
        row = self.connection.execute(
            "SELECT COALESCE(SUM(attempts.actual_cost_microusd), 0) actual, "
            "COALESCE(SUM(attempts.estimated_cost_microusd), 0) estimated, "
            "COALESCE(SUM(CASE WHEN attempts.status IN ('reserved', 'prepared', 'inflight') "
            "AND attempts.actual_cost_microusd IS NULL THEN attempts.estimated_cost_microusd "
            "ELSE 0 END), 0) reserved "
            "FROM attempts" + join + " WHERE 1 = 1" + where,
            params,
        ).fetchone()
        actual = int(row["actual"] or 0)
        estimated = int(row["estimated"] or 0)
        reserved = int(row["reserved"] or 0)
        slot_join, slot_where, slot_params = _shard_clause("slots", shard_index, shard_count)
        accepted = int(
            self.connection.execute(
                "SELECT COUNT(*) FROM slots" + slot_join + " WHERE slots.status = 'accepted'" + slot_where,
                slot_params,
            ).fetchone()[0]
        )
        return {
            "actual_cost_microusd": actual,
            "estimated_cost_microusd": estimated,
            "reserved_cost_microusd": reserved,
            "projected_cost_microusd": actual + reserved,
            "actual_cost_usd": round(actual / 1_000_000, 6),
            "estimated_cost_usd": round(estimated / 1_000_000, 6),
            "reserved_cost_usd": round(reserved / 1_000_000, 6),
            "projected_cost_usd": round((actual + reserved) / 1_000_000, 6),
            "cost_per_accepted_usd": (
                round(actual / accepted / 1_000_000, 6) if accepted else 0.0
            ),
        }

    def costs_by_task(
        self, shard_index: int = 0, shard_count: int = 1
    ) -> dict[str, dict[str, int | float]]:
        join, where, params = _shard_clause("a", shard_index, shard_count)
        rows = self.connection.execute(
            "SELECT s.task task, COUNT(*) calls, "
            "COALESCE(SUM(a.actual_cost_microusd), 0) actual, "
            "COALESCE(SUM(CASE WHEN a.status = 'accept' THEN 1 ELSE 0 END), 0) accepted "
            "FROM attempts a JOIN slots s ON s.id = a.slot_id" + join +
            " WHERE 1 = 1" + where + " GROUP BY s.task ORDER BY s.task",
            params,
        ).fetchall()
        return {
            str(row["task"]): {
                "calls": int(row["calls"]),
                "actual_cost_microusd": int(row["actual"]),
                "actual_cost_usd": round(int(row["actual"]) / 1_000_000, 6),
                "cost_per_accepted_usd": (
                    round(int(row["actual"]) / int(row["accepted"]) / 1_000_000, 6)
                    if int(row["accepted"])
                    else 0.0
                ),
            }
            for row in rows
        }

    def api_operational_metrics(self) -> dict[str, int | float | dict[str, int]]:
        rows = self.connection.execute(
            "SELECT latency_seconds FROM attempts "
            "WHERE backend = 'openai_api' AND backend_result_received = 1 "
            "AND latency_seconds IS NOT NULL ORDER BY latency_seconds"
        ).fetchall()
        latencies = [float(row["latency_seconds"]) for row in rows]

        def percentile(fraction: float) -> float:
            if not latencies:
                return 0.0
            index = round((len(latencies) - 1) * fraction)
            return round(latencies[index], 3)

        counts = self.connection.execute(
            "SELECT COUNT(*) calls, COUNT(DISTINCT slot_id) slots, "
            "COALESCE(SUM(CASE WHEN LOWER(COALESCE(error, '')) LIKE '%429%' "
            "OR LOWER(COALESCE(error, '')) LIKE '%rate_limit%' THEN 1 ELSE 0 END), 0) rate_limits, "
            "COALESCE(SUM(CASE WHEN LOWER(COALESCE(error, '')) LIKE '%timeout%' "
            "OR LOWER(COALESCE(error, '')) LIKE '%timed out%' THEN 1 ELSE 0 END), 0) timeouts, "
            "COALESCE(SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END), 0) errors "
            "FROM attempts WHERE backend = 'openai_api' AND backend_result_received = 1"
        ).fetchone()
        batch_rows = self.connection.execute(
            "SELECT MAX(0, (JULIANDAY(updated_at) - JULIANDAY(created_at)) * 86400.0) duration "
            "FROM remote_batches WHERE status = 'processed' ORDER BY duration"
        ).fetchall()
        batch_durations = [float(row["duration"]) for row in batch_rows]

        def batch_percentile(fraction: float) -> float:
            if not batch_durations:
                return 0.0
            index = round((len(batch_durations) - 1) * fraction)
            return round(batch_durations[index], 3)

        batches = {
            str(row["status"]): int(row["count"])
            for row in self.connection.execute(
                "SELECT status, COUNT(*) count FROM remote_batches GROUP BY status"
            )
        }
        calls = int(counts["calls"] or 0)
        slots = int(counts["slots"] or 0)
        return {
            "calls": calls,
            "retries": max(0, calls - slots),
            "rate_limit_errors": int(counts["rate_limits"] or 0),
            "timeout_errors": int(counts["timeouts"] or 0),
            "failed_attempts": int(counts["errors"] or 0),
            "latency_p50_seconds": percentile(0.50),
            "latency_p95_seconds": percentile(0.95),
            "batch_duration_p50_seconds": batch_percentile(0.50),
            "batch_duration_p95_seconds": batch_percentile(0.95),
            "remote_batches_by_status": batches,
        }

    def attempt_outcomes(self) -> dict[str, int]:
        outcomes = {name: 0 for name in ATTEMPT_OUTCOMES}
        rows = self.connection.execute(
            "SELECT status, failure_kind, COUNT(*) count FROM attempts GROUP BY status, failure_kind"
        ).fetchall()
        for row in rows:
            status = str(row["status"])
            kind = row["failure_kind"]
            count = int(row["count"])
            if status == "accept":
                key = "accepted"
            elif status == "skipped":
                key = "skipped"
            elif status in {"reject", "review"}:
                key = {"duplicate": "duplicate", "format": "format_rejected"}.get(
                    str(kind), "quality_rejected"
                )
            elif status == "error":
                key = {
                    "format": "format_invalid",
                    "contract": "format_invalid",
                    "transport": "transport_error",
                    "interrupted": "interrupted",
                    "preparation": "preparation_error",
                }.get(str(kind), "other_error")
            elif status == "superseded":
                key = "superseded"
            else:
                key = "in_progress"
            outcomes[key] += count
        return outcomes

    def failure_codes(self) -> dict[str, int]:
        rows = self.connection.execute(
            "SELECT failure_kind, failure_code, failure_field, COUNT(*) count FROM attempts "
            "WHERE failure_kind IN ('format', 'contract', 'duplicate') "
            "GROUP BY failure_kind, failure_code, failure_field ORDER BY count DESC"
        ).fetchall()
        result: dict[str, int] = {}
        for row in rows:
            code = str(row["failure_code"] or row["failure_kind"])
            field_name = row["failure_field"]
            key = f"{code}@{field_name}" if field_name else code
            result[key] = result.get(key, 0) + int(row["count"])
        return result

    def last_failure_hints(self, slot_ids: set[str]) -> dict[str, str]:
        """Short indication of the field that failed in each slot's latest attempt."""

        if not slot_ids:
            return {}
        hints: dict[str, str] = {}
        values = sorted(slot_ids)
        for start in range(0, len(values), 900):
            chunk = values[start : start + 900]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT a.slot_id, a.failure_kind, a.failure_code, a.failure_field FROM attempts a "
                f"JOIN (SELECT slot_id, MAX(attempt_no) attempt_no FROM attempts "
                f"WHERE slot_id IN ({placeholders}) GROUP BY slot_id) latest "
                f"ON latest.slot_id = a.slot_id AND latest.attempt_no = a.attempt_no",
                chunk,
            ).fetchall()
            for row in rows:
                if row["failure_kind"] not in {"format", "duplicate"}:
                    continue
                code = str(row["failure_code"] or row["failure_kind"])
                field_name = row["failure_field"]
                hints[str(row["slot_id"])] = f"{field_name}: {code}" if field_name else code
        return hints

    def deficits(self) -> dict[str, int]:
        rows = self.connection.execute(
            "SELECT task, difficulty, COUNT(*) count FROM slots WHERE status = 'pending' GROUP BY task, difficulty"
        ).fetchall()
        return {f"{row['task']}:{row['difficulty']}": int(row["count"]) for row in rows}

    def skip_counts(
        self, shard_index: int = 0, shard_count: int = 1
    ) -> tuple[dict[str, int], dict[str, int]]:
        join, where, params = _shard_clause("slots", shard_index, shard_count)
        by_task = {
            str(row["task"]): int(row["count"])
            for row in self.connection.execute(
                "SELECT slots.task task, COUNT(*) count FROM slots" + join +
                " WHERE slots.status = 'skipped'" + where + " GROUP BY slots.task ORDER BY slots.task",
                params,
            )
        }
        by_reason = {
            str(row["skip_reason"]): int(row["count"])
            for row in self.connection.execute(
                "SELECT slots.skip_reason skip_reason, COUNT(*) count FROM slots" + join +
                " WHERE slots.status = 'skipped'" + where +
                " GROUP BY slots.skip_reason ORDER BY slots.skip_reason",
                params,
            )
        }
        return by_task, by_reason

    def event(self, kind: str, payload: dict) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO events(kind, payload) VALUES (?, ?)",
                (kind, json.dumps(payload, ensure_ascii=False)),
            )

    def set_metadata(self, key: str, value: object) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO run_metadata(key, value, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = CURRENT_TIMESTAMP",
                (key, json.dumps(value, ensure_ascii=False)),
            )

    def get_metadata(self, key: str, default: object | None = None) -> object | None:
        row = self.connection.execute("SELECT value FROM run_metadata WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def record_document_shard(self, path: str, document_count: int, byte_count: int) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO document_shards(path, document_count, byte_count) VALUES (?, ?, ?)",
                (path, document_count, byte_count),
            )

    def record_document(
        self,
        *,
        document_id: str,
        source: str,
        title: str | None,
        estimated_tokens: int,
        stratum: list[str],
        metadata: dict,
        role: str,
        shard_path: str,
        byte_offset: int,
        byte_length: int,
        ordinal: int,
    ) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO documents("
                "id, source, title, estimated_tokens, stratum_json, metadata_json, role, "
                "shard_path, byte_offset, byte_length, ordinal"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    document_id,
                    source,
                    title,
                    estimated_tokens,
                    json.dumps(stratum, ensure_ascii=False),
                    json.dumps(metadata, ensure_ascii=False),
                    role,
                    shard_path,
                    byte_offset,
                    byte_length,
                    ordinal,
                ),
            )

    def record_documents(self, rows: list[dict]) -> None:
        if not rows:
            return
        with self.connection:
            self.connection.executemany(
                "INSERT OR REPLACE INTO documents("
                "id, source, title, estimated_tokens, stratum_json, metadata_json, role, "
                "shard_path, byte_offset, byte_length, ordinal"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        row["document_id"],
                        row["source"],
                        row["title"],
                        row["estimated_tokens"],
                        json.dumps(row["stratum"], ensure_ascii=False),
                        json.dumps(row["metadata"], ensure_ascii=False),
                        row["role"],
                        row["shard_path"],
                        row["byte_offset"],
                        row["byte_length"],
                        row["ordinal"],
                    )
                    for row in rows
                ],
            )

    def document_location(self, document_id: str) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM documents WHERE id = ?",
            (document_id,),
        ).fetchone()

    def document_count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] or 0)

    def reserve_document_ids(self) -> list[str]:
        return [
            str(row["id"])
            for row in self.connection.execute("SELECT id FROM documents WHERE role = 'reserve' ORDER BY ordinal")
        ]

    def slot_count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM slots").fetchone()[0] or 0)

    def accepted_fingerprint_exists(self, fingerprint: str) -> bool:
        row = self.connection.execute(
            "SELECT 1 FROM accepted_fingerprints WHERE fingerprint = ?",
            (fingerprint,),
        ).fetchone()
        return row is not None

    def next_checkpoint_index(self, format_name: str, split: str) -> int:
        row = self.connection.execute(
            "SELECT MAX(shard_index) value FROM checkpoint_shards WHERE format = ? AND split = ?",
            (format_name, split),
        ).fetchone()
        value = row["value"]
        return (int(value) if value is not None else -1) + 1

    def release_checkpoint_index(self, format_name: str, split: str, shard_index: int) -> None:
        """Give back an index whose shard closed empty."""
        with self.connection:
            self.connection.execute(
                "DELETE FROM checkpoint_shards WHERE format = ? AND split = ? AND shard_index = ? AND status = 'open'",
                (format_name, split, shard_index),
            )

    def reserve_checkpoint_index(self, format_name: str, split: str) -> int:
        """Claim the next checkpoint file index for this writer.

        Reading MAX+1 and inserting later is a race once replicas share a run:
        two writers pick the same index and one overwrites the other's shard.
        Claiming the row inside one transaction serialises them on SQLite's
        write lock, so every writer leaves with a distinct index.
        """
        # BEGIN IMMEDIATE, not the default deferred transaction: deferred takes
        # the write lock only at the INSERT, so two writers can both read the
        # same MAX and the loser hits a UNIQUE violation.
        for _attempt in range(_CHECKPOINT_INDEX_ATTEMPTS):
            try:
                self.connection.execute("BEGIN IMMEDIATE")
                row = self.connection.execute(
                    "SELECT MAX(shard_index) value FROM checkpoint_shards WHERE format = ? AND split = ?",
                    (format_name, split),
                ).fetchone()
                index = (int(row["value"]) if row["value"] is not None else -1) + 1
                self.connection.execute(
                    "INSERT INTO checkpoint_shards(format, split, shard_index, path, row_count, status) "
                    "VALUES (?, ?, ?, '', 0, 'open')",
                    (format_name, split, index),
                )
                self.connection.commit()
                return index
            except sqlite3.IntegrityError:
                self.connection.rollback()
            except sqlite3.OperationalError:
                self.connection.rollback()
                time.sleep(_CHECKPOINT_INDEX_BACKOFF)
        raise RuntimeError(
            f"could not reserve a checkpoint index for {format_name}/{split} after "
            f"{_CHECKPOINT_INDEX_ATTEMPTS} attempts"
        )

    def checkpoint_item_exists(self, candidate_id: str, format_name: str, split: str = "train") -> bool:
        row = self.connection.execute(
            "SELECT 1 FROM checkpoint_items WHERE candidate_id = ? AND format = ? AND split = ?",
            (candidate_id, format_name, split),
        ).fetchone()
        return row is not None

    def record_checkpoint_shard(
        self,
        *,
        format_name: str,
        split: str,
        shard_index: int,
        path: str,
        row_count: int,
        items: list[tuple[str, int]],
    ) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO checkpoint_shards(format, split, shard_index, path, row_count, status) "
                "VALUES (?, ?, ?, ?, ?, 'closed')",
                (format_name, split, shard_index, path, row_count),
            )
            self.connection.executemany(
                "INSERT OR IGNORE INTO checkpoint_items(candidate_id, format, split, shard_path, row_index) "
                "VALUES (?, ?, ?, ?, ?)",
                [(candidate_id, format_name, split, path, row_index) for candidate_id, row_index in items],
            )

    def checkpoint_shards(self) -> list[dict]:
        rows = self.connection.execute(
            "SELECT format, split, shard_index, path, row_count, status, closed_at "
            "FROM checkpoint_shards ORDER BY format, split, shard_index"
        ).fetchall()
        return [dict(row) for row in rows]

    def recent_attempts(self, limit: int = 20) -> list[dict]:
        rows = self.connection.execute(
            "SELECT candidate_id, slot_id, attempt_no, document_id, status, error, input_tokens, output_tokens, "
            "latency_seconds, backend, model, skip_reason, created_at "
            "FROM attempts ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def recent_errors(self, limit: int = 20) -> list[dict]:
        rows = self.connection.execute(
            "SELECT candidate_id, slot_id, attempt_no, document_id, status, error, created_at "
            "FROM attempts WHERE status = 'error' OR error IS NOT NULL ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def recent_skips(self, limit: int = 20) -> list[dict]:
        rows = self.connection.execute(
            "SELECT a.candidate_id, a.slot_id, a.attempt_no, a.document_id, a.status, "
            "a.backend, a.model, a.skip_reason, a.created_at, d.title, s.task, s.difficulty "
            "FROM attempts a "
            "LEFT JOIN documents d ON d.id = a.document_id "
            "LEFT JOIN slots s ON s.id = a.slot_id "
            "WHERE a.status = 'skipped' ORDER BY a.created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def recent_rejections(self, limit: int = 20) -> list[dict]:
        rows = self.connection.execute(
            "SELECT a.candidate_id, a.slot_id, a.attempt_no, a.document_id, a.status, a.error, "
            "a.evaluation_json, a.created_at, d.title, s.task, s.difficulty "
            "FROM attempts a "
            "LEFT JOIN documents d ON d.id = a.document_id "
            "LEFT JOIN slots s ON s.id = a.slot_id "
            "WHERE a.status IN ('reject', 'error') OR (a.error IS NOT NULL AND a.status != 'accept') "
            "ORDER BY a.created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        output: list[dict] = []
        for row in rows:
            issues: list[str] = []
            if row["evaluation_json"]:
                try:
                    issues = list(json.loads(row["evaluation_json"]).get("issues") or [])
                except (TypeError, json.JSONDecodeError):
                    issues = []
            reason = _friendly_attempt_reason(row["error"], issues, str(row["status"]))
            output.append(
                {
                    "candidate_id": row["candidate_id"],
                    "slot_id": row["slot_id"],
                    "attempt_no": row["attempt_no"],
                    "document_id": row["document_id"],
                    "title": row["title"] or row["document_id"],
                    "task": row["task"],
                    "difficulty": row["difficulty"],
                    "status": row["status"],
                    "reason": reason,
                    "issues": issues,
                    "created_at": row["created_at"],
                }
            )
        return output

    def recent_accepted(self, limit: int = 20) -> list[SFTCandidate]:
        rows = self.connection.execute(
            "SELECT accepted_candidate FROM slots WHERE status = 'accepted' "
            "ORDER BY ordinal DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [SFTCandidate.model_validate_json(row["accepted_candidate"]) for row in rows]

    def recent_successes(self, limit: int = 20) -> list[dict]:
        output: list[dict] = []
        for candidate in self.recent_accepted(limit):
            output.append(
                {
                    "candidate_id": candidate.id,
                    "slot_id": candidate.slot_id,
                    "attempt_no": candidate.attempt,
                    "document_id": candidate.document_id,
                    "title": candidate.source_title or candidate.document_id,
                    "task": candidate.task,
                    "difficulty": candidate.difficulty,
                    "question": candidate.instruction,
                    "answer": candidate.output,
                }
            )
        return output
