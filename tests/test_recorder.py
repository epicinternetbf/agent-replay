"""Milestone 2 tests: Recorder middleware."""
import sqlite3
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.recorder import REDACTED, Recorder, json_safe, redact_payload  # noqa: E402
from src.store import hash_payload  # noqa: E402


def test_records_all_kinds_in_order(store):
    with Recorder(store, agent_id="a") as rec:
        rec.clock()
        rec.llm_call({"prompt": "hi"}, lambda: {"text": "hello"})
        rec.agentgate_verdict({"tool": "run_sql"}, {"verdict": "ALLOW"})
        rec.tool_call("run_sql", {"sql": "SELECT 1"}, lambda: {"rows": []})
    events = store.get_events(rec.run_id)
    assert [e["kind"] for e in events] == [
        "clock", "llm_call", "agentgate_verdict", "tool_call"]
    assert [e["step_index"] for e in events] == [0, 1, 2, 3]
    assert store.get_run(rec.run_id)["status"] == "completed"
    assert events[3]["payload_json"] == {
        "tool": "run_sql", "args": {"sql": "SELECT 1"}}
    assert events[1]["response_json"] == {"text": "hello"}
    assert events[1]["latency_ms"] is not None and events[1]["latency_ms"] >= 0
    assert events[1]["payload_sha256"] == hash_payload({"prompt": "hi"})


def test_returns_wrapped_result(store):
    with Recorder(store, agent_id="a") as rec:
        assert rec.tool_call("t", {}, lambda: {"ok": 1}) == {"ok": 1}
        assert rec.llm_call({"p": 1}) is None  # request-only


def test_exception_recorded_and_reraised(store):
    def boom():
        raise ValueError("tool exploded")

    with pytest.raises(ValueError, match="tool exploded"):
        with Recorder(store, agent_id="a") as rec:
            rec.tool_call("t", {}, boom)
    assert store.get_run(rec.run_id)["status"] == "failed"
    event = store.get_event(rec.run_id, 0)
    assert event["response_json"] == {
        "error": {"type": "ValueError", "message": "tool exploded"}}


def test_secrets_redacted_by_default(store, trace_db_path):
    payload = {"prompt": "hi", "api_key": "sk-live-123",
               "nested": {"Authorization": "Bearer abc", "keep": 1},
               "items": [{"password": "hunter2"}]}
    with Recorder(store, agent_id="a") as rec:
        rec.llm_call(payload, lambda: {"token": "xyz", "text": "ok"})
    event = store.get_event(rec.run_id, 0)
    assert event["payload_json"]["api_key"] == REDACTED
    assert event["payload_json"]["nested"] == {
        "Authorization": REDACTED, "keep": 1}
    assert event["payload_json"]["items"] == [{"password": REDACTED}]
    assert event["response_json"] == {"token": REDACTED, "text": "ok"}
    # The raw secret never reaches the database file.
    raw = Path(trace_db_path).read_bytes()
    assert b"sk-live-123" not in raw and b"hunter2" not in raw
    # Input not mutated.
    assert payload["api_key"] == "sk-live-123"


def test_redaction_can_be_disabled(store):
    with Recorder(store, agent_id="a", redact=False) as rec:
        rec.llm_call({"api_key": "k"}, lambda: {"ok": True})
    assert store.get_event(rec.run_id, 0)["payload_json"] == {"api_key": "k"}


def test_non_json_values_made_safe(store):
    with Recorder(store, agent_id="a") as rec:
        rec.tool_call("t", {"pair": (1, 2), "blob": b"\x01\x02",
                            "tags": {"b", "a"}, "ratio": float("nan")},
                      lambda: [1, "two", None])
    event = store.get_event(rec.run_id, 0)
    args = event["payload_json"]["args"]
    assert args["pair"] == [1, 2]
    assert args["blob"] == {"__bytes_hex__": "0102"}
    assert args["tags"] == ["a", "b"]
    assert args["ratio"] == {"__float__": "nan"}
    assert event["response_json"] == {"__result__": [1, "two", None]}


def test_json_safe_and_redact_helpers():
    assert json_safe({1: "a"}) == {"1": "a"}
    assert redact_payload({"a": [{"secret_key": 1}]}) == {
        "a": [{"secret_key": REDACTED}]}


def test_clock_records_timestamp(store):
    with Recorder(store, agent_id="a") as rec:
        now = rec.clock()
    event = store.get_event(rec.run_id, 0)
    assert event["payload_json"] == {"now": now.isoformat()}
    assert event["recorded_timestamp"] == now.isoformat()


def test_finish_idempotent_and_record_after_finish_raises(store):
    rec = Recorder(store, agent_id="a")
    rec.llm_call({"p": 1}, lambda: {"ok": True})
    rec.finish()
    rec.finish(status="failed")  # no-op, first finish wins
    assert store.get_run(rec.run_id)["status"] == "completed"
    with pytest.raises(RuntimeError):
        rec.llm_call({"p": 2}, lambda: {"ok": True})


def test_concurrent_recording_unique_gap_free_steps(store):
    rec = Recorder(store, agent_id="a")

    def worker(n):
        for i in range(25):
            rec.tool_call("t", {"worker": n, "i": i}, lambda: {"ok": True})

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rec.finish()
    events = store.get_events(rec.run_id)
    assert len(events) == 100
    assert [e["step_index"] for e in events] == list(range(100))


def test_verdict_callable_and_dict(store):
    with Recorder(store, agent_id="a") as rec:
        assert rec.agentgate_verdict({"tool": "x"}, {"verdict": "BLOCK"}) == {
            "verdict": "BLOCK"}
        assert rec.agentgate_verdict(
            {"tool": "y"}, lambda: {"verdict": "ALLOW"}) == {"verdict": "ALLOW"}
    kinds = [e["kind"] for e in store.get_events(rec.run_id)]
    assert kinds == ["agentgate_verdict", "agentgate_verdict"]


def test_record_primitive_returns_step(store):
    with Recorder(store, agent_id="a") as rec:
        assert rec.record("llm_call", {"p": 1}, {"r": 2}) == 0
        assert rec.record("clock", {"now": "2026-01-01T00:00:00+00:00"}) == 1
    # Append-only store still enforced underneath the recorder.
    conn = sqlite3.connect(store.db_path)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("DELETE FROM events")
    conn.close()


def test_usage_and_author_keys_not_redacted(store):
    with Recorder(store, agent_id="a") as rec:
        rec.llm_call(
            {"author": "asha", "auth_token": "sekret", "session_id": "s1"},
            lambda: {"tokens": 123, "token_count": 45, "text": "ok"})
    event = store.get_event(rec.run_id, 0)
    assert event["payload_json"] == {
        "author": "asha", "auth_token": REDACTED, "session_id": REDACTED}
    assert event["response_json"] == {
        "tokens": 123, "token_count": 45, "text": "ok"}


def test_payload_mutation_by_callable_not_recorded(store):
    payload = {"prompt": "original"}

    def mutating():
        payload["prompt"] = "mutated"
        return {"ok": True}

    with Recorder(store, agent_id="a") as rec:
        rec.llm_call(payload, mutating)
    assert store.get_event(rec.run_id, 0)["payload_json"] == {
        "prompt": "original"}
