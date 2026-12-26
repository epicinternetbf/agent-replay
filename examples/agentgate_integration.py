"""AgentGate + agent-replay integration example.

AgentGate decides whether a tool call may run; agent-replay records
the verdict and the outcome so the whole run replays deterministically.

Two modes:
  * Offline (default): a local stand-in policy, no server needed.
        python examples/agentgate_integration.py
  * Live AgentGate: set AGENTGATE_URL (e.g. http://127.0.0.1:8000)
    and AGENTGATE_TOKEN; verdicts come from POST /evaluate.
    The token is read from the environment only and is never recorded
    (recorder redaction would scrub it anyway).
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.recorder import Recorder  # noqa: E402
from src.replay import ReplayToolClient  # noqa: E402
from src.store import TraceStore  # noqa: E402


def offline_policy(payload: dict) -> dict:
    sql = payload["args"]["sql"].upper()
    if any(word in sql for word in ("DROP", "DELETE", "TRUNCATE")):
        return {"verdict": "BLOCK", "rule_id": "block-destructive"}
    return {"verdict": "ALLOW", "rule_id": "allow-read"}


def live_policy(payload: dict) -> dict:
    url = os.environ["AGENTGATE_URL"].rstrip("/") + "/evaluate"
    request = urllib.request.Request(
        url, method="POST",
        data=json.dumps({"tool": payload["tool"],
                         "args": payload["args"],
                         "agent_id": "example-agent"}).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {os.environ.get('AGENTGATE_TOKEN', '')}"})
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read())


def agent(client, evaluate, sql="SELECT * FROM users"):
    payload = {"tool": "run_sql", "args": {"sql": sql}}
    verdict = client.agentgate_verdict(payload, lambda: evaluate(payload))
    if verdict.get("verdict") != "ALLOW":
        return {"executed": False, "verdict": verdict}
    rows = client.tool_call("run_sql", {"sql": sql},
                            lambda: {"row_count": 2})
    return {"executed": True, "rows": rows}


def main() -> None:
    evaluate = live_policy if os.environ.get("AGENTGATE_URL") else offline_policy
    store = TraceStore()
    with Recorder(store, agent_id="example-agent") as rec:
        print("allowed query:", agent(rec, evaluate))
        print("blocked query:", agent(rec, evaluate, "DROP TABLE users"))
    # Replay: verdicts and tool results come from the recording;
    # evaluate() and the tool are never executed again.
    calls = {"n": 0}

    def counting(payload):
        calls["n"] += 1
        return evaluate(payload)

    with ReplayToolClient(store, rec.run_id) as client:
        print("replay allowed:", agent(client, counting))
        print("replay blocked:", agent(client, counting, "DROP TABLE users"))
    print(f"live evaluate calls during replay: {calls['n']} (expected 0)")
    print(f"identical replay: {client.result().identical}")


if __name__ == "__main__":
    main()
