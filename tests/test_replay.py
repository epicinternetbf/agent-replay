"""Milestone 2 tests: ReplayToolClient, replay_run, compare_runs.

Includes seeded randomized realistic agent runs: random step mixes,
prompts, SQL, and tool args are recorded, then replayed identically
(must match every hash, zero live executions) and with one tweaked
step (divergence must be flagged at exactly that step).
"""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.recorder import Recorder  # noqa: E402
from src.replay import (  # noqa: E402
    ReplayError,
    ReplayToolClient,
    compare_runs,
    replay_run,
)


def record_sample(store):
    live = {"count": 0}

    def agent(client):
        client.clock()
        client.llm_call({"model": "m", "prompt": "summarize users"},
                        lambda: {"text": "plan"})
        client.agentgate_verdict(
            {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
            {"verdict": "ALLOW"})
        client.tool_call("run_sql", {"sql": "SELECT * FROM users"},
                         lambda: {"row_count": 2})
        client.llm_call({"model": "m", "prompt": "write summary"},
                        lambda: {"text": "done"})
        client.clock()

    with Recorder(store, agent_id="sample") as rec:
        agent(rec)
    return rec.run_id, agent, live


def test_identical_replay_no_live_execution(store):
    parent_id, agent, _ = record_sample(store)
    calls = {"n": 0}

    def counting_agent(client):
        client.clock()
        client.llm_call({"model": "m", "prompt": "summarize users"},
                        lambda: calls.__setitem__("n", calls["n"] + 1))
        client.agentgate_verdict(
            {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
            {"verdict": "ALLOW"})
        result = client.tool_call(
            "run_sql", {"sql": "SELECT * FROM users"},
            lambda: calls.__setitem__("n", calls["n"] + 1))
        assert result == {"row_count": 2}  # recorded mock returned
        client.llm_call({"model": "m", "prompt": "write summary"},
                        lambda: calls.__setitem__("n", calls["n"] + 1))
        client.clock()

    result = replay_run(store, parent_id, counting_agent)
    assert result.identical and result.status == "completed"
    assert calls["n"] == 0
    child = store.get_run(result.run_id)
    assert child["parent_run_id"] == parent_id
    assert child["fork_from_step"] == 0
    assert all(row["match"] for row in result.comparison)


def test_fork_copies_prefix_verbatim(store):
    parent_id, _, _ = record_sample(store)
    client = ReplayToolClient(store, parent_id, fork_from_step=3)
    parent_events = store.get_events(parent_id)
    child_events = store.get_events(client.run_id)
    assert len(child_events) == 3
    for p, c in zip(parent_events[:3], child_events):
        assert c["payload_json"] == p["payload_json"]
        assert c["response_json"] == p["response_json"]
        assert c["payload_sha256"] == p["payload_sha256"]
        assert c["recorded_timestamp"] == p["recorded_timestamp"]
    assert client.next_step == 3
    client.finish(status="failed")


def test_tweaked_prompt_diverges_at_exact_step(store):
    parent_id, _, _ = record_sample(store)
    client = ReplayToolClient(
        store, parent_id, fork_from_step=1,
        prompt_overrides={1: {"model": "m", "prompt": "summarize ORDERS"}})
    with client:
        client.llm_call({"model": "m", "prompt": "summarize users"},
                        lambda: {"text": "new plan"})
        client.agentgate_verdict(
            {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
            {"verdict": "ALLOW"})
        client.tool_call("run_sql", {"sql": "SELECT * FROM users"},
                         lambda: {"row_count": 99})
        client.llm_call({"model": "m", "prompt": "write summary"},
                        lambda: {"text": "done"})
        client.clock()
    assert store.get_run(client.run_id)["status"] == "diverged"
    assert len(client.divergences) == 1
    d = client.divergences[0]
    assert (d.step_index, d.kind, d.reason) == (1, "llm_call", "payload_mismatch")
    assert d.expected_payload["prompt"] == "summarize users"
    assert d.actual_payload["prompt"] == "summarize ORDERS"
    rows = client.comparison()
    assert [r["match"] for r in rows] == [True, False, True, True, True, True]


def test_mock_tools_used_on_divergence(store):
    parent_id, _, _ = record_sample(store)
    client = ReplayToolClient(
        store, parent_id,
        mock_tools={"run_sql": lambda args: {"row_count": 7, "mocked": True}})
    with client:
        client.clock()
        client.llm_call({"model": "m", "prompt": "summarize users"},
                        lambda: {"text": "plan"})
        client.agentgate_verdict(
            {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
            {"verdict": "ALLOW"})
        # Different SQL than recorded -> divergence -> mock answers.
        result = client.tool_call("run_sql", {"sql": "SELECT * FROM orders"})
        assert result == {"row_count": 7, "mocked": True}
        client.llm_call({"model": "m", "prompt": "write summary"},
                        lambda: {"text": "done"})
        client.clock()
    assert [d.step_index for d in client.divergences] == [3]


def test_response_override_forces_response(store):
    parent_id, _, _ = record_sample(store)
    client = ReplayToolClient(
        store, parent_id, response_overrides={3: {"row_count": 1000}})
    with client:
        client.clock()
        client.llm_call({"model": "m", "prompt": "summarize users"})
        client.agentgate_verdict(
            {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
            {"verdict": "ALLOW"})
        assert client.tool_call(
            "run_sql", {"sql": "SELECT * FROM users"}) == {"row_count": 1000}
        client.llm_call({"model": "m", "prompt": "write summary"})
        client.clock()
    # Payload matched but the forced response differs: a divergence.
    assert [d.reason for d in client.divergences] == ["response_mismatch"]


def test_clock_is_virtualized(store):
    parent_id, _, _ = record_sample(store)
    original_clock = store.get_event(parent_id, 0)
    client = ReplayToolClient(store, parent_id)
    with client:
        seen = client.clock()
        client.llm_call({"model": "m", "prompt": "summarize users"})
        client.agentgate_verdict(
            {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
            {"verdict": "ALLOW"})
        client.tool_call("run_sql", {"sql": "SELECT * FROM users"})
        client.llm_call({"model": "m", "prompt": "write summary"})
        client.clock()
    assert seen.isoformat() == original_clock["payload_json"]["now"]
    assert client.identical


def test_ending_early_and_running_long_diverge(store):
    parent_id, _, _ = record_sample(store)
    short = ReplayToolClient(store, parent_id)
    with short:
        short.clock()
    assert store.get_run(short.run_id)["status"] == "diverged"
    assert short.divergences[-1].reason == "missing_steps"

    long_client = ReplayToolClient(store, parent_id)
    with long_client:
        long_client.clock()
        long_client.llm_call({"model": "m", "prompt": "summarize users"})
        long_client.agentgate_verdict(
            {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
            {"verdict": "ALLOW"})
        long_client.tool_call("run_sql", {"sql": "SELECT * FROM users"})
        long_client.llm_call({"model": "m", "prompt": "write summary"})
        long_client.clock()
        long_client.llm_call({"model": "m", "prompt": "one more"},
                             lambda: {"text": "extra"})
    assert long_client.divergences[-1].reason == "extra_step"
    assert store.get_run(long_client.run_id)["status"] == "diverged"


def test_kind_mismatch_detected(store):
    parent_id, _, _ = record_sample(store)
    client = ReplayToolClient(store, parent_id, fork_from_step=1)
    with client:
        client.tool_call("run_sql", {"sql": "SELECT 1"},
                         lambda: {"row_count": 1})
        client.finish(status="failed")
    assert client.divergences[0].reason == "kind_mismatch"


def test_strict_mode_raises_on_unmocked_divergence(store):
    parent_id, _, _ = record_sample(store)
    client = ReplayToolClient(store, parent_id, strict=True)
    with pytest.raises(ReplayError):
        with client:
            client.clock()
            client.llm_call({"model": "m", "prompt": "different prompt"})
    assert store.get_run(client.run_id)["status"] == "failed"


def test_missing_parent_and_bad_fork_raise(store):
    with pytest.raises(ReplayError):
        ReplayToolClient(store, "ghost-run")
    parent_id, _, _ = record_sample(store)
    with pytest.raises(ReplayError):
        ReplayToolClient(store, parent_id, fork_from_step=999)
    with pytest.raises(ReplayError):
        ReplayToolClient(store, parent_id, fork_from_step=-1)


def test_use_after_finish_raises(store):
    parent_id, _, _ = record_sample(store)
    client = ReplayToolClient(store, parent_id)
    client.finish(status="failed")
    with pytest.raises(ReplayError):
        client.llm_call({"prompt": "x"})
    assert client.finish() == "failed"  # idempotent


def test_agent_exception_marks_failed_and_propagates(store):
    parent_id, _, _ = record_sample(store)

    def bad_agent(client):
        client.clock()
        raise RuntimeError("agent crashed")

    with pytest.raises(RuntimeError, match="agent crashed"):
        replay_run(store, parent_id, bad_agent)
    children = [r for r in store.list_runs()
                if r["parent_run_id"] == parent_id]
    assert children and children[0]["status"] == "failed"


def test_compare_runs_missing_steps(store):
    a = store.create_run(agent_id="a")
    store.append_event(a, 0, "llm_call", {"p": 1}, response={"r": 1})
    store.append_event(a, 1, "tool_call", {"tool": "t", "args": {}})
    b = store.create_run(agent_id="a", parent_run_id=a, fork_from_step=0)
    store.append_event(b, 0, "llm_call", {"p": 1}, response={"r": 1})
    rows = compare_runs(store, a, b)
    assert [r["match"] for r in rows] == [True, False]
    assert rows[1]["replay_kind"] is None


# -- seeded randomized realistic runs -----------------------------------------

_TABLES = ["users", "orders", "payments", "inventory", "sessions"]
_TOOLS = ["run_sql", "http_get", "read_file", "search_docs", "send_email"]
_PROMPTS = ["summarize {t}", "find anomalies in {t}", "count rows in {t}",
            "explain the schema of {t}", "draft a report on {t}"]


def _random_steps(rng):
    steps = []
    for _ in range(rng.randint(4, 14)):
        kind = rng.choice(
            ["llm_call", "tool_call", "tool_call", "agentgate_verdict", "clock"])
        table = rng.choice(_TABLES)
        if kind == "llm_call":
            steps.append((kind, {"model": rng.choice(["m1", "m2"]),
                                 "prompt": rng.choice(_PROMPTS).format(t=table),
                                 "temperature": rng.choice([0, 0.2, 0.7])},
                          {"text": f"answer-{rng.randint(0, 9999)}",
                           "tokens": rng.randint(10, 500)}))
        elif kind == "tool_call":
            tool = rng.choice(_TOOLS)
            args = ({"sql": f"SELECT * FROM {table} LIMIT {rng.randint(1, 100)}"}
                    if tool == "run_sql"
                    else {"target": table, "n": rng.randint(1, 50)})
            steps.append((kind, (tool, args),
                          {"ok": True, "count": rng.randint(0, 100)}))
        elif kind == "agentgate_verdict":
            steps.append((kind, {"tool": "run_sql",
                                 "args": {"sql": f"DROP TABLE {table}"}},
                          {"verdict": rng.choice(["BLOCK", "REQUIRE_APPROVAL"])}))
        else:
            steps.append((kind, None, None))
    return steps


def _run_steps(client, steps, live_counter=None):
    for kind, payload, response in steps:
        def make_fn(resp=response):
            def fn():
                if live_counter is not None:
                    live_counter["n"] += 1
                return resp
            return fn
        if kind == "llm_call":
            client.llm_call(payload, make_fn())
        elif kind == "tool_call":
            tool, args = payload
            client.tool_call(tool, args, make_fn())
        elif kind == "agentgate_verdict":
            client.agentgate_verdict(payload, response)
        else:
            client.clock()


@pytest.mark.parametrize("seed", range(20))
def test_randomized_run_replays_identically(store, seed):
    rng = random.Random(seed)
    steps = _random_steps(rng)
    with Recorder(store, agent_id=f"rand-{seed}") as rec:
        _run_steps(rec, steps)
    live = {"n": 0}
    result = replay_run(store, rec.run_id,
                        lambda c: _run_steps(c, steps, live))
    assert result.identical, (seed, result.divergences)
    assert result.status == "completed"
    assert live["n"] == 0  # every response came from the recording
    assert all(row["match"] for row in result.comparison)


@pytest.mark.parametrize("seed", range(20))
def test_randomized_tweak_diverges_at_exact_step(store, seed):
    rng = random.Random(10_000 + seed)
    steps = _random_steps(rng)
    with Recorder(store, agent_id=f"rand-{seed}") as rec:
        _run_steps(rec, steps)
    # Tweak one llm/tool step's payload via prompt override.
    tweakable = [i for i, (k, _, _) in enumerate(steps)
                 if k in ("llm_call", "tool_call")]
    if not tweakable:
        pytest.skip("no tweakable step in this seed")
    step = rng.choice(tweakable)
    kind, payload, _ = steps[step]
    if kind == "llm_call":
        override = dict(payload, prompt=payload["prompt"] + " (tweaked)")
    else:
        tool, args = payload
        override = {"tool": tool, "args": dict(args, tweaked=True)}
    result = replay_run(store, rec.run_id,
                        lambda c: _run_steps(c, steps),
                        prompt_overrides={step: override})
    assert result.status == "diverged"
    assert [d.step_index for d in result.divergences] == [step]
    assert result.divergences[0].reason == "payload_mismatch"


def test_non_dict_response_shape_preserved_in_replay(store):
    with Recorder(store, agent_id="a") as rec:
        assert rec.tool_call("list_things", {}, lambda: [1, 2, 3]) == [1, 2, 3]
        assert rec.tool_call("nothing", {}, lambda: None) is None
    client = ReplayToolClient(store, rec.run_id)
    with client:
        assert client.tool_call("list_things", {}) == [1, 2, 3]
        assert client.tool_call("nothing", {}) is None
    assert client.identical


def test_mock_callable_error_recorded_and_reraised(store):
    parent_id, _, _ = record_sample(store)

    def bad_mock(args):
        raise KeyError("mock broke")

    client = ReplayToolClient(store, parent_id,
                              mock_tools={"run_sql": bad_mock})
    with pytest.raises(KeyError):
        with client:
            client.clock()
            client.llm_call({"model": "m", "prompt": "summarize users"})
            client.agentgate_verdict(
                {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
                {"verdict": "ALLOW"})
            client.tool_call("run_sql", {"sql": "SELECT * FROM orders"})
    assert store.get_run(client.run_id)["status"] == "failed"
    event = store.get_event(client.run_id, 3)
    assert event["response_json"]["error"]["type"] == "KeyError"


def test_genuine_result_marker_dict_not_unwrapped(store):
    with Recorder(store, agent_id="a") as rec:
        rec.tool_call("t", {}, lambda: {"__result__": "genuine"})
    client = ReplayToolClient(store, rec.run_id)
    with client:
        assert client.tool_call("t", {}) == {"__result__": "genuine"}
    assert client.identical


def test_response_override_is_a_divergence(store):
    parent_id, _, _ = record_sample(store)
    client = ReplayToolClient(
        store, parent_id, response_overrides={3: {"row_count": 1000}})
    with client:
        client.clock()
        client.llm_call({"model": "m", "prompt": "summarize users"})
        client.agentgate_verdict(
            {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
            {"verdict": "ALLOW"})
        client.tool_call("run_sql", {"sql": "SELECT * FROM users"})
        client.llm_call({"model": "m", "prompt": "write summary"})
        client.clock()
    assert [d.reason for d in client.divergences] == ["response_mismatch"]
    assert store.get_run(client.run_id)["status"] == "diverged"


def test_fork_at_gap_step_and_compare_unknown(store):
    gap = store.create_run(agent_id="gap")
    store.append_event(gap, 0, "llm_call", {"p": 0}, response={"r": 0})
    store.append_event(gap, 5, "llm_call", {"p": 5}, response={"r": 5})
    store.finish_run(gap)
    client = ReplayToolClient(store, gap, fork_from_step=5)
    with client:
        client.llm_call({"p": 5})
    assert client.identical
    with pytest.raises(ReplayError):
        compare_runs(store, "ghost1", "ghost2")


def test_replay_running_parent_rejected(store):
    parent = store.create_run(agent_id="running")
    store.append_event(parent, 0, "llm_call", {"p": 1}, response={"r": 1})
    with pytest.raises(ReplayError):
        ReplayToolClient(store, parent)
    client = ReplayToolClient(store, parent, allow_running_parent=True)
    client.finish(status="failed")


def test_strict_divergence_step_is_recorded(store):
    parent_id, _, _ = record_sample(store)
    client = ReplayToolClient(store, parent_id, strict=True)
    with pytest.raises(ReplayError):
        with client:
            client.clock()
            client.llm_call({"model": "m", "prompt": "different"})
    events = store.get_events(client.run_id)
    assert len(events) == 2
    assert events[1]["payload_json"]["prompt"] == "different"
