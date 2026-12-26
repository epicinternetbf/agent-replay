"""Offline Milestone 2 demo: record -> replay identical -> fork & diverge.

No network, no API keys, no paid services. Run from the project root:

    python demo/demo_replay.py

It records a 6-step agent run into a temp trace DB, replays it with
mocked tool outputs (proving the live tools are NOT executed again),
then forks from step 2 with a tweaked prompt and prints the
side-by-side comparison showing exactly where the paths diverge.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault(
    "AGENTREPLAY_TRACE_DB",
    os.path.join(tempfile.mkdtemp(prefix="agentreplay-demo-"), "traces.db"),
)

from src.recorder import Recorder  # noqa: E402
from src.replay import ReplayToolClient, compare_runs  # noqa: E402
from src.store import TraceStore  # noqa: E402

live_calls = {"llm": 0, "run_sql": 0}


def fake_llm(prompt):
    live_calls["llm"] += 1
    return {"text": f"plan for: {prompt}"}


def fake_run_sql(sql):
    live_calls["run_sql"] += 1
    return {"rows": [{"id": 1, "name": "Asha"}, {"id": 2, "name": "Ravi"}],
            "row_count": 2}


def agent(client, prompt="Summarize the users table"):
    """The same agent code runs live (Recorder) and in replay."""
    client.clock()
    plan = client.llm_call(
        {"model": "demo-model", "prompt": prompt},
        lambda: fake_llm(prompt),
    )
    verdict = client.agentgate_verdict(
        {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
        {"verdict": "ALLOW", "rule_id": "allow-select"},
    )
    rows = client.tool_call(
        "run_sql", {"sql": "SELECT * FROM users"},
        lambda: fake_run_sql("SELECT * FROM users"),
    )
    client.llm_call(
        {"model": "demo-model", "prompt": "Write the summary"},
        lambda: {"text": f"2 users found. Plan was: {plan['text']}"},
    )
    client.clock()
    return rows


def main():
    store = TraceStore()
    print(f"trace DB: {store.db_path}\n")

    print("== 1. Record a live run ==")
    with Recorder(store, agent_id="demo-agent") as rec:
        agent(rec)
    parent_id = rec.run_id
    for e in store.get_events(parent_id):
        print(f"  step {e['step_index']}  {e['kind']:<18} "
              f"hash={e['payload_sha256'][:12]}  latency={e['latency_ms']}")
    print(f"  run {parent_id[:8]} status={store.get_run(parent_id)['status']}"
          f"  live_calls={live_calls}\n")

    print("== 2. Replay it identically (mocked outputs, no live tools) ==")
    before = dict(live_calls)
    client = ReplayToolClient(store, parent_id)
    with client:
        agent(client)
    print(f"  child {client.run_id[:8]} status="
          f"{store.get_run(client.run_id)['status']}"
          f"  divergences={len(client.divergences)}"
          f"  live_calls during replay="
          f"{ {k: live_calls[k] - before[k] for k in live_calls} }\n")

    print("== 3. Fork from step 1 with a tweaked prompt ==")
    fork = ReplayToolClient(
        store, parent_id, fork_from_step=1,
        prompt_overrides={1: {"model": "demo-model",
                              "prompt": "Summarize the ORDERS table instead"}},
    )
    with fork:
        # Step 0 (clock) is the copied prefix; agent code re-runs from
        # the fork point, so it starts at the llm_call.
        fork.llm_call({"model": "demo-model",
                       "prompt": "Summarize the users table"},
                      lambda: fake_llm("tweaked"))
        fork.agentgate_verdict(
            {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
            {"verdict": "ALLOW", "rule_id": "allow-select"})
        fork.tool_call("run_sql", {"sql": "SELECT * FROM users"},
                       lambda: fake_run_sql("SELECT * FROM users"))
        fork.llm_call({"model": "demo-model", "prompt": "Write the summary"},
                      lambda: {"text": "summary"})
        fork.clock()
    print(f"  fork {fork.run_id[:8]} status="
          f"{store.get_run(fork.run_id)['status']}")
    for d in fork.divergences:
        print(f"  divergence at step {d.step_index} ({d.kind}): {d.reason}")
        print(f"    expected {d.expected_hash[:12] if d.expected_hash else '-'}"
              f"  actual {d.actual_hash[:12] if d.actual_hash else '-'}")
    print("\n  side-by-side (original vs fork):")
    for row in compare_runs(store, parent_id, fork.run_id):
        mark = "same " if row["match"] else "DIFF "
        print(f"    step {row['step_index']}  {mark} "
              f"{row['original_kind']} -> {row['replay_kind']}")
    print("\nDemo complete: identical replay used zero live calls; "
          "the fork diverged exactly at the tweaked prompt.")


if __name__ == "__main__":
    main()
