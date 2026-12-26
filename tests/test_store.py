"""Milestone 1 tests for src/store.py -- the append-only trace store.

Covers schema, WAL mode, append-only constraints, SHA-256 hashing,
run forking metadata, ordering, and error handling. Every test runs
against an isolated temp DB (see conftest.py); nothing here touches
data/traces.db.

    python -m pytest -q
"""
import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.store import TraceStore, hash_payload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def raw_connect(db_path):
    """A plain sqlite3 connection, bypassing TraceStore entirely."""
    return sqlite3.connect(str(db_path))


def canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------------------
# hash_payload: deterministic canonical-JSON SHA-256
# ---------------------------------------------------------------------------

class TestHashPayload:
    def test_matches_independent_canonical_sha256(self):
        payload = {"model": "m", "prompt": "hi", "temperature": 0}
        expected = hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()
        assert hash_payload(payload) == expected

    def test_flat_key_order_exact_example(self):
        assert hash_payload({"a": 1, "b": 2}) == hash_payload({"b": 2, "a": 1})

    def test_key_insertion_order_does_not_matter(self):
        a = {"tool": "run_sql", "args": {"sql": "SELECT 1", "limit": 5}}
        b = {"args": {"limit": 5, "sql": "SELECT 1"}, "tool": "run_sql"}
        assert hash_payload(a) == hash_payload(b)

    def test_different_payloads_hash_differently(self):
        assert hash_payload({"step": 1}) != hash_payload({"step": 2})
        assert hash_payload({"a": 1}) != hash_payload({"a": 1, "b": 2})

    def test_empty_dict_and_unicode(self):
        assert hash_payload({}) == hashlib.sha256(b"{}").hexdigest()
        payload = {"prompt": "héllo — ünïcode ✓"}
        expected = hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()
        assert hash_payload(payload) == expected

    def test_hex_digest_shape(self):
        digest = hash_payload({"x": [1, 2, 3]})
        assert len(digest) == 64
        int(digest, 16)  # parses as hex

    @pytest.mark.parametrize("bad", [[1, 2], "text", 42, None])
    def test_non_dict_payload_raises_type_error(self, bad):
        with pytest.raises(TypeError):
            hash_payload(bad)


# ---------------------------------------------------------------------------
# Schema, WAL, PRAGMAs
# ---------------------------------------------------------------------------

class TestSchema:
    def test_tables_exist(self, store, trace_db_path):
        conn = raw_connect(trace_db_path)
        names = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        conn.close()
        assert {"runs", "events"} <= names

    def test_runs_columns(self, store, trace_db_path):
        conn = raw_connect(trace_db_path)
        cols = conn.execute("PRAGMA table_info(runs)").fetchall()
        conn.close()
        # (name, type, notnull, pk)
        assert [(c[1], c[2], c[3], c[5]) for c in cols] == [
            ("run_id", "TEXT", 0, 1),
            ("agent_id", "TEXT", 1, 0),
            ("parent_run_id", "TEXT", 0, 0),
            ("fork_from_step", "INTEGER", 0, 0),
            ("status", "TEXT", 1, 0),
            ("started_at", "TEXT", 1, 0),
            ("ended_at", "TEXT", 0, 0),
        ]

    def test_events_columns(self, store, trace_db_path):
        conn = raw_connect(trace_db_path)
        cols = conn.execute("PRAGMA table_info(events)").fetchall()
        conn.close()
        assert [(c[1], c[2], c[3], c[5]) for c in cols] == [
            ("event_id", "TEXT", 0, 1),
            ("run_id", "TEXT", 1, 0),
            ("step_index", "INTEGER", 1, 0),
            ("kind", "TEXT", 1, 0),
            ("payload_json", "TEXT", 1, 0),
            ("payload_sha256", "TEXT", 1, 0),
            ("response_json", "TEXT", 0, 0),
            ("latency_ms", "REAL", 0, 0),
            ("recorded_timestamp", "TEXT", 1, 0),
        ]

    def test_runs_status_default_is_running(self, store, trace_db_path):
        conn = raw_connect(trace_db_path)
        cols = {c[1]: c for c in conn.execute("PRAGMA table_info(runs)")}
        conn.close()
        assert cols["status"][4] == "'running'"

    def test_events_kind_check_constraint_in_schema(self, store, trace_db_path):
        conn = raw_connect(trace_db_path)
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='events'"
        ).fetchone()[0]
        conn.close()
        for kind in ("llm_call", "tool_call", "agentgate_verdict", "clock"):
            assert f"'{kind}'" in sql
        assert "UNIQUE(run_id, step_index)" in sql

    def test_run_step_index_exists(self, store, trace_db_path):
        conn = raw_connect(trace_db_path)
        indexes = {row[1] for row in conn.execute("PRAGMA index_list(events)")}
        cols = [row[2] for row in conn.execute(
            "PRAGMA index_info(idx_events_run_step)")]
        conn.close()
        assert "idx_events_run_step" in indexes
        assert cols == ["run_id", "step_index"]

    def test_append_only_triggers_exist(self, store, trace_db_path):
        conn = raw_connect(trace_db_path)
        triggers = dict(conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='trigger'"))
        conn.close()
        assert set(triggers) == {
            "events_append_only_update", "events_append_only_delete"}
        for sql in triggers.values():
            assert "RAISE(ABORT, 'events table is append-only')" in sql

    def test_wal_mode_is_active(self, store, trace_db_path):
        conn = raw_connect(trace_db_path)
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        conn.close()
        assert mode.lower() == "wal"

    def test_pragma_order_in_source(self):
        source = (ROOT / "agent_replay" / "store.py").read_text(encoding="utf-8")
        positions = [
            source.index("PRAGMA busy_timeout = 5000;"),
            source.index("PRAGMA journal_mode = WAL;"),
            source.index("PRAGMA synchronous = NORMAL;"),
            source.index("PRAGMA foreign_keys = ON;"),
        ]
        assert positions == sorted(positions)

    def test_schema_init_is_idempotent_and_data_survives_reopen(
            self, store, trace_db_path, run_id):
        store.append_event(run_id, 0, "clock", {"now": "2026-12-25T00:00:00+00:00"})
        reopened = TraceStore(str(trace_db_path))
        assert reopened.get_run(run_id)["agent_id"] == "test-agent"
        assert len(reopened.get_events(run_id)) == 1


# ---------------------------------------------------------------------------
# DB path resolution
# ---------------------------------------------------------------------------

class TestDbPath:
    def test_env_var_selects_db(self, store, trace_db_path):
        assert store.db_path == str(trace_db_path)
        assert trace_db_path.exists()

    def test_explicit_path_overrides_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENTREPLAY_TRACE_DB", str(tmp_path / "env.db"))
        explicit = TraceStore(str(tmp_path / "explicit.db"))
        assert explicit.db_path == str(tmp_path / "explicit.db")
        assert (tmp_path / "explicit.db").exists()
        assert not (tmp_path / "env.db").exists()

    def test_default_path_is_data_traces_db(self, tmp_path, monkeypatch):
        monkeypatch.delenv("AGENTREPLAY_TRACE_DB", raising=False)
        monkeypatch.chdir(tmp_path)
        default_store = TraceStore()
        # Path separators differ by platform (data\traces.db on Windows).
        assert Path(default_store.db_path).parts == ("data", "traces.db")
        assert (tmp_path / "data" / "traces.db").exists()

    def test_parent_directory_auto_created(self, tmp_path):
        nested = tmp_path / "a" / "b" / "c" / "traces.db"
        TraceStore(str(nested))
        assert nested.exists()

    def test_pathlib_path_accepted(self, tmp_path):
        path = tmp_path / "traces.db"
        assert TraceStore(path).db_path == str(path)

    def test_empty_path_rejected(self):
        with pytest.raises(ValueError):
            TraceStore("")

    def test_stores_on_different_files_are_isolated(self, tmp_path):
        a = TraceStore(str(tmp_path / "a.db"))
        b = TraceStore(str(tmp_path / "b.db"))
        run = a.create_run(agent_id="only-in-a")
        assert b.get_run(run) is None
        assert b.list_runs() == []


# ---------------------------------------------------------------------------
# Runs: create / finish / get / list
# ---------------------------------------------------------------------------

class TestRuns:
    def test_create_and_get_run(self, store):
        run_id = store.create_run(agent_id="agent-1")
        run = store.get_run(run_id)
        assert run["run_id"] == run_id
        assert run["agent_id"] == "agent-1"
        assert run["parent_run_id"] is None
        assert run["fork_from_step"] is None
        assert run["status"] == "running"
        assert run["ended_at"] is None
        started = datetime.fromisoformat(run["started_at"])
        assert started.tzinfo is not None
        assert started.utcoffset() == timezone.utc.utcoffset(None)

    def test_supplied_run_id_is_preserved(self, store):
        assert store.create_run(agent_id="a", run_id="my-run") == "my-run"
        assert store.get_run("my-run")["agent_id"] == "a"

    def test_duplicate_run_id_raises_integrity_error(self, store):
        store.create_run(agent_id="a", run_id="dup")
        with pytest.raises(sqlite3.IntegrityError):
            store.create_run(agent_id="a", run_id="dup")

    @pytest.mark.parametrize("bad_agent", ["", None, 42])
    def test_invalid_agent_id_rejected(self, store, bad_agent):
        with pytest.raises(ValueError):
            store.create_run(agent_id=bad_agent)

    def test_get_missing_run_returns_none(self, store):
        assert store.get_run("no-such-run") is None

    @pytest.mark.parametrize(
        "status", ["running", "completed", "failed", "diverged"])
    def test_finish_run_each_valid_status(self, store, status):
        run_id = store.create_run(agent_id="a")
        store.finish_run(run_id, status=status)
        run = store.get_run(run_id)
        assert run["status"] == status
        if status == "running":
            assert run["ended_at"] is None
        else:
            assert datetime.fromisoformat(run["ended_at"]).tzinfo is not None

    def test_finish_run_defaults_to_completed(self, store, run_id):
        store.finish_run(run_id)
        assert store.get_run(run_id)["status"] == "completed"

    def test_finish_run_invalid_status(self, store, run_id):
        with pytest.raises(ValueError):
            store.finish_run(run_id, status="exploded")
        assert store.get_run(run_id)["status"] == "running"  # unchanged

    def test_finish_missing_run_raises_value_error(self, store):
        with pytest.raises(ValueError):
            store.finish_run("no-such-run")

    def test_list_runs_newest_first(self, store):
        ids = [store.create_run(agent_id="a") for _ in range(3)]
        assert [r["run_id"] for r in store.list_runs()] == ids[::-1]

    def test_list_runs_limit_and_agent_filter(self, store):
        store.create_run(agent_id="alpha")
        store.create_run(agent_id="beta")
        store.create_run(agent_id="alpha")
        assert len(store.list_runs(limit=2)) == 2
        alphas = store.list_runs(agent_id="alpha")
        assert len(alphas) == 2
        assert all(r["agent_id"] == "alpha" for r in alphas)
        assert store.list_runs(agent_id="nobody") == []

    def test_list_runs_limit_zero_and_negative(self, store):
        store.create_run(agent_id="a")
        assert store.list_runs(limit=0) == []
        with pytest.raises(ValueError):
            store.list_runs(limit=-1)


# ---------------------------------------------------------------------------
# Forking metadata (time-travel: replay from step N as a child run)
# ---------------------------------------------------------------------------

class TestForking:
    def test_fork_metadata_round_trips(self, store):
        parent = store.create_run(agent_id="agent-1")
        for step in range(3):
            store.append_event(parent, step, "tool_call", {"step": step})
        child = store.create_run(
            agent_id="agent-1", parent_run_id=parent, fork_from_step=1)
        run = store.get_run(child)
        assert run["parent_run_id"] == parent
        assert run["fork_from_step"] == 1
        assert run["status"] == "running"

    def test_fork_from_missing_parent_raises_integrity_error(self, store):
        with pytest.raises(sqlite3.IntegrityError):
            store.create_run(
                agent_id="a", parent_run_id="ghost", fork_from_step=0)

    def test_negative_fork_step_rejected(self, store, run_id):
        with pytest.raises(ValueError):
            store.create_run(
                agent_id="a", parent_run_id=run_id, fork_from_step=-1)

    def test_fork_child_events_do_not_touch_parent(self, store):
        parent = store.create_run(agent_id="agent-1")
        store.append_event(parent, 0, "llm_call", {"prompt": "original"})
        child = store.create_run(
            agent_id="agent-1", parent_run_id=parent, fork_from_step=0)
        # Same step_index in the child is fine -- uniqueness is per run.
        store.append_event(child, 0, "llm_call", {"prompt": "tweaked"})
        assert store.get_event(parent, 0)["payload_json"] == {"prompt": "original"}
        assert store.get_event(child, 0)["payload_json"] == {"prompt": "tweaked"}
        store.finish_run(child, status="diverged")
        assert store.get_run(parent)["status"] == "running"


# ---------------------------------------------------------------------------
# Events: append / get / ordering
# ---------------------------------------------------------------------------

class TestEvents:
    @pytest.mark.parametrize(
        "kind", ["llm_call", "tool_call", "agentgate_verdict", "clock"])
    def test_each_valid_kind(self, store, run_id, kind):
        event_id = store.append_event(run_id, 0, kind, {"k": kind})
        event = store.get_event(run_id, 0)
        assert event["event_id"] == event_id
        assert event["kind"] == kind

    def test_all_four_kinds_read_back_in_step_order(self, store, run_id):
        kinds = ["llm_call", "tool_call", "agentgate_verdict", "clock"]
        for step, kind in enumerate(kinds):
            store.append_event(run_id, step, kind, {"kind": kind})
        events = store.get_events(run_id)
        assert [e["step_index"] for e in events] == [0, 1, 2, 3]
        assert [e["kind"] for e in events] == kinds
        assert [e["payload_json"] for e in events] == [
            {"kind": kind} for kind in kinds]

    def test_payload_and_response_round_trip_as_dicts(self, store, run_id):
        payload = {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}}
        response = {"rows": [{"id": 1, "name": "Asha"}], "row_count": 1}
        store.append_event(run_id, 0, "tool_call", payload,
                           response=response, latency_ms=12.5)
        event = store.get_event(run_id, 0)
        assert event["payload_json"] == payload
        assert event["response_json"] == response
        assert event["latency_ms"] == 12.5
        assert event["run_id"] == run_id
        assert event["step_index"] == 0

    def test_response_and_latency_default_to_none(self, store, run_id):
        store.append_event(run_id, 0, "llm_call", {"prompt": "hi"})
        event = store.get_event(run_id, 0)
        assert event["response_json"] is None
        assert event["latency_ms"] is None

    def test_stored_hash_and_canonical_json(self, store, run_id, trace_db_path):
        payload = {"b": 2, "a": {"d": 4, "c": 3}}
        store.append_event(run_id, 0, "llm_call", payload)
        conn = raw_connect(trace_db_path)
        stored_json, stored_hash = conn.execute(
            "SELECT payload_json, payload_sha256 FROM events").fetchone()
        conn.close()
        assert stored_json == canonical(payload)
        assert stored_hash == hash_payload(payload)

    def test_recorded_timestamp_supplied_is_preserved_exactly(self, store, run_id):
        ts = "2026-12-25T23:54:30+00:00"
        store.append_event(run_id, 0, "clock", {"now": ts},
                           recorded_timestamp=ts)
        assert store.get_event(run_id, 0)["recorded_timestamp"] == ts

    def test_recorded_timestamp_z_suffix_accepted(self, store, run_id):
        store.append_event(run_id, 0, "clock", {},
                           recorded_timestamp="2026-12-25T23:54:30Z")
        assert store.get_event(run_id, 0)["recorded_timestamp"] == \
            "2026-12-25T23:54:30Z"

    def test_recorded_timestamp_defaults_to_utc_now(self, store, run_id):
        before = datetime.now(timezone.utc)
        store.append_event(run_id, 0, "llm_call", {"prompt": "hi"})
        after = datetime.now(timezone.utc)
        recorded = datetime.fromisoformat(
            store.get_event(run_id, 0)["recorded_timestamp"])
        assert recorded.tzinfo is not None
        assert before <= recorded <= after

    def test_get_events_ordered_by_step_index(self, store, run_id):
        for step in (2, 0, 1):  # appended out of order on purpose
            store.append_event(run_id, step, "tool_call", {"step": step})
        events = store.get_events(run_id)
        assert [e["step_index"] for e in events] == [0, 1, 2]
        assert [e["payload_json"]["step"] for e in events] == [0, 1, 2]

    def test_get_event_missing_returns_none(self, store, run_id):
        assert store.get_event(run_id, 99) is None
        assert store.get_event("no-such-run", 0) is None

    def test_get_events_unknown_run_raises(self, store):
        with pytest.raises(ValueError):
            store.get_events("no-such-run")

    def test_agentgate_verdict_event(self, store, run_id):
        # The pairing with AgentGate: its verdict is a first-class event.
        store.append_event(
            run_id, 0, "agentgate_verdict",
            {"tool": "run_sql", "sql": "DROP TABLE users"},
            response={"verdict": "BLOCK", "rule_id": "block-destructive-ddl"})
        event = store.get_event(run_id, 0)
        assert event["response_json"]["verdict"] == "BLOCK"


# ---------------------------------------------------------------------------
# Append-only enforcement
# ---------------------------------------------------------------------------

class TestAppendOnly:
    def test_no_update_or_delete_methods(self, store):
        assert not hasattr(store, "update_event")
        assert not hasattr(store, "delete_event")
        assert not hasattr(TraceStore, "update_event")
        assert not hasattr(TraceStore, "delete_event")

    def test_raw_update_is_aborted(self, store, run_id, trace_db_path):
        store.append_event(run_id, 0, "llm_call", {"prompt": "original"})
        conn = raw_connect(trace_db_path)
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute(
                "UPDATE events SET payload_json = ? WHERE run_id = ?",
                ('{"prompt": "tampered"}', run_id))
        conn.close()
        assert store.get_event(run_id, 0)["payload_json"] == {"prompt": "original"}

    def test_raw_delete_is_aborted(self, store, run_id, trace_db_path):
        store.append_event(run_id, 0, "llm_call", {"prompt": "keep me"})
        conn = raw_connect(trace_db_path)
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM events WHERE run_id = ?", (run_id,))
        conn.close()
        assert len(store.get_events(run_id)) == 1


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

class TestErrors:
    def test_invalid_kind_raises_value_error(self, store, run_id):
        with pytest.raises(ValueError):
            store.append_event(run_id, 0, "shell_command", {})
        assert store.get_events(run_id) == []

    def test_duplicate_step_raises_integrity_error(self, store, run_id):
        store.append_event(run_id, 0, "llm_call", {"n": 1})
        with pytest.raises(sqlite3.IntegrityError):
            store.append_event(run_id, 0, "llm_call", {"n": 2})
        # Original event is untouched.
        assert store.get_event(run_id, 0)["payload_json"] == {"n": 1}

    def test_append_to_missing_run_raises_integrity_error(self, store):
        with pytest.raises(sqlite3.IntegrityError):
            store.append_event("ghost-run", 0, "llm_call", {})

    @pytest.mark.parametrize("bad_step", [-1, 1.5, "0", True, None])
    def test_invalid_step_index_rejected(self, store, run_id, bad_step):
        with pytest.raises(ValueError):
            store.append_event(run_id, bad_step, "llm_call", {})

    @pytest.mark.parametrize("bad_payload", [[1], "x", None, 7])
    def test_non_dict_payload_rejected(self, store, run_id, bad_payload):
        with pytest.raises(TypeError):
            store.append_event(run_id, 0, "llm_call", bad_payload)

    def test_non_dict_response_rejected(self, store, run_id):
        with pytest.raises(TypeError):
            store.append_event(run_id, 0, "llm_call", {}, response="oops")

    def test_negative_latency_rejected(self, store, run_id):
        with pytest.raises(ValueError):
            store.append_event(run_id, 0, "llm_call", {}, latency_ms=-1)

    @pytest.mark.parametrize("bad_ts", ["not-a-time", "", "25/12/2026", 12345])
    def test_invalid_recorded_timestamp_rejected(self, store, run_id, bad_ts):
        with pytest.raises(ValueError):
            store.append_event(run_id, 0, "clock", {},
                               recorded_timestamp=bad_ts)

    def test_sql_injection_strings_are_stored_safely(self, store):
        evil_agent = "x'); DROP TABLE runs;--"
        run_id = store.create_run(agent_id=evil_agent)
        store.append_event(run_id, 0, "tool_call",
                           {"sql": "'; DELETE FROM events;--"})
        assert store.get_run(run_id)["agent_id"] == evil_agent
        assert len(store.get_events(run_id)) == 1
        assert len(store.list_runs()) == 1  # tables intact


# ---------------------------------------------------------------------------
# End-to-end: record a 12-step run, fork it, compare hashes
# ---------------------------------------------------------------------------

class TestRecordAndForkFlow:
    def test_twelve_step_run_fork_and_divergence_hash(self, store):
        parent = store.create_run(agent_id="research-agent")
        for step in range(12):
            kind = "llm_call" if step % 2 == 0 else "tool_call"
            store.append_event(
                parent, step, kind,
                {"step": step, "choice": f"tool-{step}"},
                response={"ok": True}, latency_ms=float(step))
        store.finish_run(parent, status="failed")

        events = store.get_events(parent)
        assert len(events) == 12
        assert [e["step_index"] for e in events] == list(range(12))

        # Time-travel: fork at step 5 with a tweaked choice. Steps
        # before the fork hash identically; the forked step diverges.
        child = store.create_run(
            agent_id="research-agent", parent_run_id=parent, fork_from_step=5)
        for step in range(5):
            original = events[step]
            store.append_event(child, step, original["kind"],
                               original["payload_json"],
                               recorded_timestamp=original["recorded_timestamp"])
            replayed = store.get_event(child, step)
            assert replayed["payload_sha256"] == original["payload_sha256"]
            assert hash_payload(replayed["payload_json"]) == \
                original["payload_sha256"]
        store.append_event(child, 5, "tool_call",
                           {"step": 5, "choice": "different-tool"})
        assert store.get_event(child, 5)["payload_sha256"] != \
            events[5]["payload_sha256"]
        store.finish_run(child, status="diverged")
        assert store.get_run(child)["status"] == "diverged"


# ---------------------------------------------------------------------------
# Audit hardening: canonical form must identify exactly one payload
# ---------------------------------------------------------------------------

class TestCanonicalStrictness:
    def test_int_key_does_not_collide_with_string_key(self):
        # {1: "a"} used to hash identically to {"1": "a"}, which would
        # hide a real replay divergence. Now it is rejected outright.
        with pytest.raises(TypeError):
            hash_payload({1: "a"})
        with pytest.raises(TypeError):
            hash_payload({"args": {1: "a"}})
        with pytest.raises(TypeError):
            hash_payload({"args": [{2: "b"}]})

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_non_finite_floats_rejected(self, bad):
        with pytest.raises(ValueError):
            hash_payload({"temperature": bad})

    def test_non_finite_latency_rejected(self, store, run_id):
        # NaN latency used to be stored silently as NULL by SQLite.
        with pytest.raises(ValueError):
            store.append_event(run_id, 0, "llm_call", {}, latency_ms=float("nan"))
        with pytest.raises(ValueError):
            store.append_event(run_id, 0, "llm_call", {}, latency_ms=float("inf"))

    def test_tilde_db_path_expands(self, tmp_path, monkeypatch):
        # expanduser reads HOME on POSIX, USERPROFILE on Windows.
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        store = TraceStore("~/traces.db")
        run_id = store.create_run("agent")
        assert store.get_run(run_id) is not None
        assert (tmp_path / "traces.db").exists()

    def test_memory_store_usable_from_another_thread(self):
        import threading

        store = TraceStore(":memory:")
        run_id = store.create_run("agent")
        errors = []

        def append():
            try:
                store.append_event(run_id, 0, "clock", {"t": 1})
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        thread = threading.Thread(target=append)
        thread.start()
        thread.join()
        assert errors == []
        assert len(store.get_events(run_id)) == 1

    def test_randomized_payloads_round_trip_and_hash_stably(self, store, run_id):
        import random
        import string

        rng = random.Random(20261226)

        def rand_value(depth=0):
            choices = ["str", "int", "float", "bool", "none"]
            if depth < 3:
                choices += ["dict", "list"]
            kind = rng.choice(choices)
            if kind == "str":
                return "".join(rng.choices(string.ascii_letters + " é✓", k=rng.randint(0, 12)))
            if kind == "int":
                return rng.randint(-10**6, 10**6)
            if kind == "float":
                return round(rng.uniform(-1000, 1000), rng.randint(0, 6))
            if kind == "bool":
                return rng.choice([True, False])
            if kind == "none":
                return None
            if kind == "list":
                return [rand_value(depth + 1) for _ in range(rng.randint(0, 4))]
            return {
                f"k{i}_{rng.randint(0, 999)}": rand_value(depth + 1)
                for i in range(rng.randint(0, 4))
            }

        for step in range(50):
            payload = {"step": step, "data": rand_value()}
            store.append_event(run_id, step, "tool_call", payload)
            event = store.get_event(run_id, step)
            assert event["payload_json"] == payload
            assert event["payload_sha256"] == hash_payload(payload)


class TestFinishedRunLocking:
    def test_append_to_finished_run_raises(self, store, run_id):
        store.finish_run(run_id)
        with pytest.raises(ValueError):
            store.append_event(run_id, 0, "clock", {"now": "x"})

    def test_refinish_same_status_idempotent(self, store, run_id):
        store.finish_run(run_id, status="completed")
        ended = store.get_run(run_id)["ended_at"]
        store.finish_run(run_id, status="completed")
        assert store.get_run(run_id)["ended_at"] == ended

    def test_refinish_different_status_and_reopen_raise(self, store, run_id):
        store.finish_run(run_id, status="completed")
        with pytest.raises(ValueError):
            store.finish_run(run_id, status="failed")
        with pytest.raises(ValueError):
            store.finish_run(run_id, status="running")
        assert store.get_run(run_id)["status"] == "completed"

    def test_db_file_owner_only(self, store, trace_db_path):
        import os
        import stat
        if os.name == "nt":
            pytest.skip("POSIX modes do not apply on Windows; "
                        "the DB inherits the folder ACL")
        mode = stat.S_IMODE(os.stat(trace_db_path).st_mode)
        assert mode & 0o077 == 0


class TestMemoryConcurrency:
    def test_memory_store_concurrent_appends(self):
        import threading
        mem = TraceStore(":memory:")
        run = mem.create_run("m")
        errors = []

        def worker(n):
            for i in range(25):
                try:
                    mem.append_event(run, n * 25 + i, "tool_call",
                                     {"n": n, "i": i})
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(n,))
                   for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        assert len(mem.get_events(run)) == 100
