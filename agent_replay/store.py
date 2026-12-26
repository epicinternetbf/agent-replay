"""Append-only trace store for agent-replay (Milestone 1).

Deterministic Replay & Time-Travel Debugger for AI agents, designed to
pair with AgentGate. This module is the foundation every later milestone
(recorder, replay engine, dashboard) builds on: it records *what
happened* in a run, in order, in a form that can be replayed exactly.

Design rules (non-negotiable, see the Milestone 1 spec):

* Python 3.11+ standard library only -- zero external runtime
  dependencies, zero cost, local-first.
* SQLite in WAL mode. The database path comes from the
  ``AGENTREPLAY_TRACE_DB`` environment variable and defaults to
  ``data/traces.db`` (relative to the current working directory);
  the parent directory is created automatically.
* Events are append-only, enforced twice: this API exposes no
  ``update_event`` / ``delete_event``, and SQLite triggers abort any
  UPDATE or DELETE on the ``events`` table, even from raw SQL.
* Every payload is hashed with SHA-256 over canonical JSON
  (``json.dumps(payload, sort_keys=True, separators=(",", ":"))``),
  so the same logical payload always hashes identically regardless of
  key insertion order. Milestone 2 reuses :func:`hash_payload` to
  detect replay divergence.
* Every event stores a ``recorded_timestamp`` (ISO-8601 UTC) -- the
  clock the agent *saw* -- so time-dependent prompts can be replayed
  deterministically instead of against the wall clock.
* Parameterized queries only; values are never interpolated into SQL.

Usage:
    from agent_replay.store import TraceStore, hash_payload

    store = TraceStore()                      # env var or data/traces.db
    run_id = store.create_run(agent_id="my-agent")
    store.append_event(run_id, 0, "llm_call",
                       payload={"model": "m", "prompt": "hi"},
                       response={"text": "hello"}, latency_ms=42.0)
    store.finish_run(run_id, status="completed")
    events = store.get_events(run_id)         # ordered by step_index
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

__all__ = [
    "TraceStore",
    "hash_payload",
    "VALID_KINDS",
    "VALID_STATUSES",
    "ENV_DB_PATH",
    "DEFAULT_DB_PATH",
]

ENV_DB_PATH = "AGENTREPLAY_TRACE_DB"
DEFAULT_DB_PATH = "data/traces.db"

VALID_KINDS = ("llm_call", "tool_call", "agentgate_verdict", "clock",
               "breaker_decision", "verification_result")
VALID_STATUSES = ("running", "completed", "failed", "diverged")

_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        agent_id TEXT NOT NULL,
        parent_run_id TEXT REFERENCES runs(run_id),
        fork_from_step INTEGER,
        status TEXT NOT NULL DEFAULT 'running',
        started_at TEXT NOT NULL,
        ended_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
        event_id TEXT PRIMARY KEY,
        run_id TEXT NOT NULL REFERENCES runs(run_id),
        step_index INTEGER NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ('llm_call', 'tool_call', 'agentgate_verdict', 'clock', 'breaker_decision', 'verification_result')),
        payload_json TEXT NOT NULL,
        payload_sha256 TEXT NOT NULL,
        response_json TEXT,
        latency_ms REAL,
        recorded_timestamp TEXT NOT NULL,
        UNIQUE(run_id, step_index)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_events_run_step ON events(run_id, step_index)",
    """
    CREATE TRIGGER IF NOT EXISTS events_append_only_update
    BEFORE UPDATE ON events
    BEGIN
        SELECT RAISE(ABORT, 'events table is append-only');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS events_append_only_delete
    BEFORE DELETE ON events
    BEGIN
        SELECT RAISE(ABORT, 'events table is append-only');
    END
    """,
)


def _validate_json_value(value: object, path: str = "payload") -> None:
    """Reject values whose canonical JSON would not round-trip exactly.

    Non-string dict keys are coerced by json.dumps ({1: "a"} and
    {"1": "a"} would hash identically, hiding a real divergence), and
    NaN/Infinity serialize to tokens that are not valid JSON. Both are
    rejected so a stored hash always identifies one exact payload.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{path} keys must be strings, got {type(key).__name__}"
                )
            _validate_json_value(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must be a finite number, got {value!r}")


def _canonical_json(payload: dict) -> str:
    """Canonical JSON encoding: the one true byte form of a payload."""
    _validate_json_value(payload)
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def hash_payload(payload: dict) -> str:
    """Return the SHA-256 hex digest of ``payload``'s canonical JSON.

    Pure and deterministic: key order in the input dict does not affect
    the result. Milestone 2's replay engine calls this on a replayed
    step's payload and compares it with the stored ``payload_sha256``
    to detect exactly where a replay diverges from the original run.
    """
    if not isinstance(payload, dict):
        raise TypeError(
            f"payload must be a dict, got {type(payload).__name__}"
        )
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    """Current time as an ISO-8601 UTC string, e.g. 2026-12-25T18:30:00.123456+00:00."""
    return datetime.now(timezone.utc).isoformat()


def _validate_timestamp(value: str) -> str:
    """Return ``value`` unchanged if it parses as ISO-8601, else ValueError.

    The string is stored exactly as supplied (clock virtualization means
    replay must see the identical timestamp), so we validate but never
    rewrite it.
    """
    if not isinstance(value, str) or not value:
        raise ValueError("recorded_timestamp must be a non-empty ISO-8601 string")
    try:
        # datetime.fromisoformat handles a trailing "Z" on Python 3.11+.
        datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(
            f"recorded_timestamp is not a valid ISO-8601 timestamp: {value!r}"
        ) from None
    return value


class TraceStore:
    """SQLite WAL-mode append-only store for agent runs and their events.

    A fresh connection is opened per operation (with the required
    PRAGMAs applied in order), so one store instance is safe to share
    across threads and several processes can append to the same file
    under WAL. The one exception is ``":memory:"``, which keeps a
    single persistent connection so the database survives between
    calls; note WAL does not apply to in-memory databases.
    """

    def __init__(self, db_path: str | None = None) -> None:
        if db_path is None:
            db_path = os.environ.get(ENV_DB_PATH) or DEFAULT_DB_PATH
        # Accept pathlib.Path too (tests hand us tmp_path / "traces.db").
        db_path = os.fspath(db_path)
        if not isinstance(db_path, str) or not db_path:
            raise ValueError("db_path must be a non-empty string")
        if db_path != ":memory:":
            db_path = str(Path(db_path).expanduser())
        self.db_path = db_path
        self._memory_conn: sqlite3.Connection | None = None
        self._memory_lock = threading.RLock()
        if db_path != ":memory:":
            parent = Path(db_path).parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._restrict_permissions()

    def _restrict_permissions(self) -> None:
        """Best-effort 0600 on the DB and its WAL sidecars.

        Traces contain full agent payloads; they should not be
        group/world-readable just because of the process umask.
        No-op for :memory: and on platforms without POSIX modes.
        """
        if self.db_path == ":memory:":
            return
        for suffix in ("", "-wal", "-shm"):
            try:
                os.chmod(self.db_path + suffix, 0o600)
            except OSError:
                pass

    # -- connection handling -------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        if self.db_path == ":memory:":
            with self._memory_lock:
                if self._memory_conn is None:
                    self._memory_conn = self._new_connection()
                return self._memory_conn
        return self._new_connection()

    def _new_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            check_same_thread=self.db_path != ":memory:",
        )
        conn.row_factory = sqlite3.Row
        # Exact PRAGMA order required by the spec, on every connection.
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _release(self, conn: sqlite3.Connection) -> None:
        """Close a per-operation connection (never the :memory: one)."""
        if conn is not self._memory_conn:
            conn.close()

    def close(self) -> None:
        """Release the persistent :memory: connection, if any."""
        if self._memory_conn is not None:
            self._memory_conn.close()
            self._memory_conn = None

    def __enter__(self) -> "TraceStore":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
            self._migrate_event_kinds(conn)
            conn.commit()
        finally:
            self._release(conn)

    @staticmethod
    def _migrate_event_kinds(conn) -> None:
        """Widen the events.kind CHECK on pre-Milestone-4 databases.

        SQLite cannot alter a CHECK, so the table is rebuilt in place,
        preserving every row, then index/triggers are recreated. Runs
        inside the caller's transaction; a failure rolls back whole.
        """
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='events'").fetchone()
        if row is None or "breaker_decision" in (row[0] or ""):
            return
        conn.execute("DROP TRIGGER IF EXISTS events_append_only_update")
        conn.execute("DROP TRIGGER IF EXISTS events_append_only_delete")
        conn.execute("ALTER TABLE events RENAME TO events_pre_m4")
        for statement in _SCHEMA_STATEMENTS[1:]:
            conn.execute(statement)
        conn.execute(
            "INSERT INTO events (event_id, run_id, step_index, kind, "
            "payload_json, payload_sha256, response_json, latency_ms, "
            "recorded_timestamp) SELECT event_id, run_id, step_index, "
            "kind, payload_json, payload_sha256, response_json, "
            "latency_ms, recorded_timestamp FROM events_pre_m4")
        conn.execute("DROP TABLE events_pre_m4")

    # -- runs ------------------------------------------------------------------

    def create_run(
        self,
        agent_id: str,
        parent_run_id: str | None = None,
        fork_from_step: int | None = None,
        run_id: str | None = None,
    ) -> str:
        """Create a run in ``running`` status and return its run_id.

        For a time-travel fork, pass ``parent_run_id`` (the run being
        forked from) and ``fork_from_step`` (the step the replay
        diverges at); both are stored as metadata on the new run.
        A ``parent_run_id`` that does not exist, or a duplicate
        ``run_id``, raises ``sqlite3.IntegrityError``.
        """
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("agent_id must be a non-empty string")
        if fork_from_step is not None:
            if isinstance(fork_from_step, bool) or not isinstance(fork_from_step, int):
                raise ValueError("fork_from_step must be an integer or None")
            if fork_from_step < 0:
                raise ValueError("fork_from_step must be >= 0")
        new_run_id = run_id if run_id is not None else str(uuid.uuid4())
        conn = self._connect()
        try:
            conn.execute(
                "INSERT INTO runs "
                "(run_id, agent_id, parent_run_id, fork_from_step, status, started_at, ended_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (new_run_id, agent_id, parent_run_id, fork_from_step,
                 "running", _utc_now_iso(), None),
            )
            conn.commit()
        finally:
            self._release(conn)
        return new_run_id

    def finish_run(self, run_id: str, status: str = "completed") -> None:
        # Serialize :memory: writes: one shared connection cannot run
        # concurrent BEGIN IMMEDIATE transactions.
        if self.db_path == ":memory:":
            with self._memory_lock:
                return self._finish_run(run_id, status)
        return self._finish_run(run_id, status)

    def _finish_run(self, run_id: str, status: str = "completed") -> None:
        """Set a run's final status and stamp ``ended_at`` (UTC).

        Valid statuses: ``running``, ``completed``, ``failed``,
        ``diverged``. Anything else raises ``ValueError``, as does a
        ``run_id`` that does not exist. A finished run is locked:
        re-finishing with the same status is an idempotent no-op, but
        changing a finished run's status (including reopening it as
        ``running``) raises ``ValueError``.
        """
        if status not in VALID_STATUSES:
            raise ValueError(
                f"invalid status {status!r}; must be one of {VALID_STATUSES}"
            )
        ended_at = None if status == "running" else _utc_now_iso()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                conn.rollback()
                raise ValueError(f"run not found: {run_id!r}")
            current = row[0]
            if current != "running":
                conn.rollback()
                if current == status:
                    return
                raise ValueError(
                    f"run {run_id!r} is already finished with status "
                    f"{current!r}; finished runs are locked")
            conn.execute(
                "UPDATE runs SET status = ?, ended_at = ? WHERE run_id = ?",
                (status, ended_at, run_id),
            )
            conn.commit()
        finally:
            self._release(conn)

    def get_run(self, run_id: str) -> dict | None:
        """Return one run as a dict, or None if it does not exist."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT run_id, agent_id, parent_run_id, fork_from_step, "
                "status, started_at, ended_at FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        finally:
            self._release(conn)
        return dict(row) if row is not None else None

    def list_runs(
        self, limit: int = 50, agent_id: str | None = None,
        offset: int = 0,
    ) -> list[dict]:
        """Return runs newest-first, optionally filtered by agent_id."""
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        if limit < 0:
            raise ValueError("limit must be >= 0")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be an integer >= 0")
        conn = self._connect()
        try:
            if agent_id is None:
                rows = conn.execute(
                    "SELECT run_id, agent_id, parent_run_id, fork_from_step, "
                    "status, started_at, ended_at FROM runs "
                    "ORDER BY started_at DESC, rowid DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT run_id, agent_id, parent_run_id, fork_from_step, "
                    "status, started_at, ended_at FROM runs "
                    "WHERE agent_id = ? "
                    "ORDER BY started_at DESC, rowid DESC LIMIT ? OFFSET ?",
                    (agent_id, limit, offset),
                ).fetchall()
        finally:
            self._release(conn)
        return [dict(row) for row in rows]

    def list_children(self, parent_run_id: str) -> list[dict]:
        """Return direct forks of a run, newest first."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT run_id, agent_id, parent_run_id, fork_from_step, "
                "status, started_at, ended_at FROM runs "
                "WHERE parent_run_id = ? "
                "ORDER BY started_at DESC, rowid DESC",
                (parent_run_id,),
            ).fetchall()
        finally:
            self._release(conn)
        return [dict(row) for row in rows]

    # -- events (append-only: there is deliberately no update/delete) ---------

    def append_event(
        self,
        run_id: str,
        step_index: int,
        kind: str,
        payload: dict,
        response: dict | None = None,
        latency_ms: float | None = None,
        recorded_timestamp: str | None = None,
    ) -> str:
        if self.db_path == ":memory:":
            with self._memory_lock:
                return self._append_event(
                    run_id, step_index, kind, payload, response,
                    latency_ms, recorded_timestamp)
        return self._append_event(
            run_id, step_index, kind, payload, response,
            latency_ms, recorded_timestamp)

    def _append_event(
        self,
        run_id: str,
        step_index: int,
        kind: str,
        payload: dict,
        response: dict | None = None,
        latency_ms: float | None = None,
        recorded_timestamp: str | None = None,
    ) -> str:
        """Append one event to a run and return its event_id.

        ``kind`` must be one of ``llm_call``, ``tool_call``,
        ``agentgate_verdict``, ``clock``. The payload is stored as
        canonical JSON alongside its SHA-256 (see :func:`hash_payload`).
        ``recorded_timestamp`` defaults to now (ISO-8601 UTC); pass the
        timestamp the agent originally saw when recording a replay.

        Raises ``ValueError`` for an invalid kind/step/timestamp and
        propagates ``sqlite3.IntegrityError`` for a duplicate
        ``(run_id, step_index)`` or a ``run_id`` that does not exist.
        """
        if kind not in VALID_KINDS:
            raise ValueError(
                f"invalid kind {kind!r}; must be one of {VALID_KINDS}"
            )
        if isinstance(step_index, bool) or not isinstance(step_index, int):
            raise ValueError("step_index must be an integer")
        if step_index < 0:
            raise ValueError("step_index must be >= 0")
        if not isinstance(payload, dict):
            raise TypeError(
                f"payload must be a dict, got {type(payload).__name__}"
            )
        if response is not None and not isinstance(response, dict):
            raise TypeError(
                f"response must be a dict or None, got {type(response).__name__}"
            )
        if latency_ms is not None:
            if isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)):
                raise ValueError("latency_ms must be a number or None")
            if not math.isfinite(latency_ms):
                raise ValueError("latency_ms must be finite")
            if latency_ms < 0:
                raise ValueError("latency_ms must be >= 0")
        timestamp = (
            _utc_now_iso()
            if recorded_timestamp is None
            else _validate_timestamp(recorded_timestamp)
        )
        event_id = str(uuid.uuid4())
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                conn.rollback()
                raise sqlite3.IntegrityError(
                    f"run not found: {run_id!r}")
            if row[0] != "running":
                conn.rollback()
                raise ValueError(
                    f"run {run_id!r} is finished with status "
                    f"{row[0]!r}; finished runs are locked")
            conn.execute(
                "INSERT INTO events "
                "(event_id, run_id, step_index, kind, payload_json, "
                "payload_sha256, response_json, latency_ms, recorded_timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event_id,
                    run_id,
                    step_index,
                    kind,
                    _canonical_json(payload),
                    hash_payload(payload),
                    _canonical_json(response) if response is not None else None,
                    float(latency_ms) if latency_ms is not None else None,
                    timestamp,
                ),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            self._release(conn)
        return event_id

    def get_events(self, run_id: str) -> list[dict]:
        """Return a run's events ordered by step_index ASC.

        ``payload_json`` and ``response_json`` are parsed back into
        Python dicts (``response_json`` is None when no response was
        recorded). An unknown run_id raises ``ValueError``.
        """
        if self.get_run(run_id) is None:
            raise ValueError(f"run not found: {run_id!r}")
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT event_id, run_id, step_index, kind, payload_json, "
                "payload_sha256, response_json, latency_ms, recorded_timestamp "
                "FROM events WHERE run_id = ? ORDER BY step_index ASC",
                (run_id,),
            ).fetchall()
        finally:
            self._release(conn)
        return [self._event_row_to_dict(row) for row in rows]

    def get_event(self, run_id: str, step_index: int) -> dict | None:
        """Return the event at one step of a run, or None if absent."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT event_id, run_id, step_index, kind, payload_json, "
                "payload_sha256, response_json, latency_ms, recorded_timestamp "
                "FROM events WHERE run_id = ? AND step_index = ?",
                (run_id, step_index),
            ).fetchone()
        finally:
            self._release(conn)
        return self._event_row_to_dict(row) if row is not None else None

    @staticmethod
    def _event_row_to_dict(row: sqlite3.Row) -> dict:
        event = dict(row)
        event["payload_json"] = json.loads(event["payload_json"])
        event["response_json"] = (
            json.loads(event["response_json"])
            if event["response_json"] is not None
            else None
        )
        return event
