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
    assert event["response_json"] == {"__result__": [1, "two", None],
                                      "__agentreplay_wrapped__": True}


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


@pytest.mark.parametrize("key", [
    "accessToken", "refreshToken", "authToken", "privateKey", "secretKey",
    "clientSecret", "x-api-key", "api key", "pwd", "bearer", "cookie",
    "set-cookie", "sessionId", "otp", "credit_card", "card_number", "ssn",
])
def test_camelcase_and_header_secret_keys_redacted(key):
    assert redact_payload({key: "SECRETVAL"})[key] == REDACTED


def test_secret_in_exception_message_and_prompt_scrubbed(store, trace_db_path):
    with Recorder(store, agent_id="a") as rec:
        rec.llm_call({"prompt": "use key sk-live-888 please"},
                     lambda: {"ok": True})
        with pytest.raises(RuntimeError):
            rec.tool_call("t", {}, lambda: (_ for _ in ()).throw(
                RuntimeError("auth failed for sk-live-999 Bearer abcdefgh123")))
    raw = Path(trace_db_path).read_bytes()
    assert b"sk-live-888" not in raw and b"sk-live-999" not in raw
    assert b"abcdefgh123" not in raw


def test_finish_waits_for_inflight_call(store):
    import threading
    rec = Recorder(store, agent_id="a")
    started, release = threading.Event(), threading.Event()

    def slow():
        started.set()
        release.wait(5)
        return {"ok": True}

    t = threading.Thread(target=lambda: rec.tool_call("t", {}, slow))
    t.start()
    started.wait(5)
    finisher = threading.Thread(target=rec.finish)
    finisher.start()
    finisher.join(timeout=0.3)
    assert finisher.is_alive()  # blocked until the step records
    release.set()
    t.join()
    finisher.join()
    assert len(store.get_events(rec.run_id)) == 1
    assert store.get_run(rec.run_id)["status"] == "completed"


def test_recording_failure_fail_open_by_default(store):
    rec = Recorder(store, agent_id="a")
    store.append_event(rec.run_id, 0, "clock", {"now": "x"})  # collide step 0
    assert rec.tool_call("t", {}, lambda: {"real": "result"}) == {"real": "result"}
    assert len(rec.record_errors) == 1
    rec.finish()


def test_recording_failure_strict_when_fail_open_false(store):
    rec = Recorder(store, agent_id="a", fail_open=False)
    store.append_event(rec.run_id, 0, "clock", {"now": "x"})
    with pytest.raises(Exception):
        rec.tool_call("t", {}, lambda: {"real": "result"})


def test_oversized_payload_truncated(store):
    with Recorder(store, agent_id="a", max_payload_bytes=200) as rec:
        rec.llm_call({"prompt": "x" * 5000}, lambda: {"ok": True})
    payload = store.get_event(rec.run_id, 0)["payload_json"]
    assert payload["__truncated__"] is True
    assert payload["original_bytes"] > 5000


@pytest.mark.parametrize("key", [
    "aPi_KeY", "password123", "mysecret", "token2", "auth2", "apikey2",
    "db_pass", "passphrase", "encryption_key", "signing_key", "master_key",
    "ssh_key", "gpg_key", "jwt",
])
def test_secret_key_neighbour_variants_redacted(key):
    assert redact_payload({key: "SECRETVAL"})[key] == REDACTED


def test_secret_formats_scrubbed_from_text(store, trace_db_path):
    samples = [
        "ghp_1234567890abcdefghijklmnopqrstuv",
        "AKIAIOSFODNN7EXAMPLE",
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.signaturepart",
        "-----BEGIN PRIVATE KEY----- MIIabc123",
        "Authorization: Basic dXNlcjpwYXNz",
    ]
    with Recorder(store, agent_id="sk-live-agentid123") as rec:
        for sample in samples:
            rec.llm_call({"prompt": sample}, lambda: {"ok": True})
    raw = Path(trace_db_path).read_bytes()
    for sample in samples:
        assert sample.split()[-1].encode()[:20] not in raw
    assert b"sk-live-agentid123" not in raw


def test_finish_inside_wrapped_callable_raises(store):
    rec = Recorder(store, agent_id="a")

    def bad():
        rec.finish()
        return {"ok": True}

    with pytest.raises(RuntimeError):
        rec.tool_call("t", {}, bad)
    rec.finish(status="failed")
    assert len(store.get_events(rec.run_id)) == 1  # error step recorded


def test_fail_open_loss_marks_run_failed(store):
    rec = Recorder(store, agent_id="a")
    store.append_event(rec.run_id, 0, "clock", {"now": "x"})
    rec.tool_call("t", {}, lambda: {"ok": True})  # collides, swallowed
    rec.finish()
    assert store.get_run(rec.run_id)["status"] == "failed"


def test_truncated_payload_hash_detects_divergence(store):
    from src.replay import replay_run
    with Recorder(store, agent_id="a", max_payload_bytes=200) as rec:
        rec.llm_call({"prompt": "x" * 5000 + "AAAA"}, lambda: {"ok": 1})
    result = replay_run(
        store, rec.run_id,
        lambda c: c.llm_call({"prompt": "x" * 5000 + "BBBB"}),
        max_payload_bytes=200)
    assert not result.identical
