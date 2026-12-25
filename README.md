# agent-replay

**Deterministic Replay & Time-Travel Debugger for AI agents.**

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Runtime dependencies: zero](https://img.shields.io/badge/runtime%20dependencies-zero-brightgreen)
![Tests: 86 passing](https://img.shields.io/badge/tests-86%20passing-brightgreen)
[![tests](https://github.com/epicinternetbf/agent-replay/actions/workflows/test.yml/badge.svg)](https://github.com/epicinternetbf/agent-replay/actions/workflows/test.yml)

Traditional software logs let you snapshot a crash and replay it reliably.
AI agents don't work that way: the same input can take a completely
different 12-step tool-calling path on every run. When an agent fails in
production, engineers can't tell why it chose Tool A over Tool B — or
replay the exact failure to test a fix.

**agent-replay** records every LLM call, tool request, tool response, and
clock reading in a run, then lets you replay that run from step *N* with
mocked tool outputs or a tweaked prompt, comparing the old path against
the new one side by side.

It is designed to pair with
[AgentGate](https://github.com/epicinternetbf/agentgate), a Policy-as-Code
firewall for AI agents: AgentGate decides whether a tool call may run,
agent-replay records what happened so the run can be reproduced. AgentGate
verdicts are a first-class event kind in the trace.

> **Status: Milestone 1 — append-only trace store.** The recorder
> middleware, replay engine, and dashboard are on the roadmap below. What
> exists today is the foundation they all build on, and it is complete and
> tested.

## Why

- **Agent observability is the gap.** Scaling agents to production needs
  more than logs: it needs exact reproduction of a failure.
- **Determinism is a data problem.** If every payload is stored in a
  canonical form with a content hash, and every clock reading the agent
  saw is recorded, a replay can prove step by step where it diverges from
  the original run.
- **Zero cost, local-first.** Python 3.11+ standard library only
  (`sqlite3`, `hashlib`, `json`, `uuid`, `datetime`, `os`, `pathlib`).
  No paid APIs, no external services, no runtime dependencies.

## How it works

Milestone 1 is `src/store.py`: a SQLite **WAL-mode, append-only** trace
store with two tables.

- **`runs`** — one row per agent run: `agent_id`, status
  (`running` / `completed` / `failed` / `diverged`), timestamps, and fork
  metadata (`parent_run_id`, `fork_from_step`) so a time-travel replay is
  a child run that points at the exact step it diverged from.
- **`events`** — one row per step, ordered by `step_index`, with
  `kind` restricted to `llm_call`, `tool_call`, `agentgate_verdict`, or
  `clock`. Each event stores the payload as canonical JSON, its SHA-256,
  the optional response, latency, and the `recorded_timestamp` — the
  clock the agent originally saw, so time-dependent prompts replay
  deterministically instead of against the wall clock.

Integrity is enforced by the database, not just the API:

- **Append-only:** there is no update/delete API, and SQLite
  `BEFORE UPDATE` / `BEFORE DELETE` triggers abort any modification of
  `events`, even from raw SQL.
- **No duplicate or overwritten steps:** `UNIQUE(run_id, step_index)`.
- **Valid fork chains:** `parent_run_id` and `events.run_id` are foreign
  keys into `runs`, with `PRAGMA foreign_keys = ON` on every connection.
- **Deterministic hashing:** `payload_sha256` is SHA-256 over canonical
  JSON (`json.dumps(payload, sort_keys=True, separators=(",", ":"))`), so
  identical payloads hash identically regardless of key order. The pure
  helper `hash_payload()` is exported for the replay engine's divergence
  checks.
- **Parameterized queries only** — values are never interpolated into SQL.

## Quick start

No installation needed for the library itself. Clone and use it:

```bash
git clone https://github.com/epicinternetbf/agent-replay.git
cd agent-replay
```

```python
from src.store import TraceStore, hash_payload

store = TraceStore()  # AGENTREPLAY_TRACE_DB env var, else data/traces.db

run_id = store.create_run(agent_id="my-agent")
store.append_event(
    run_id, 0, "llm_call",
    payload={"model": "m", "prompt": "Summarize the orders table"},
    response={"text": "I'll query the database."},
    latency_ms=412.0,
)
store.append_event(
    run_id, 1, "tool_call",
    payload={"tool": "run_sql", "sql": "SELECT * FROM orders"},
    response={"row_count": 3},
    latency_ms=18.5,
)
store.append_event(
    run_id, 2, "agentgate_verdict",
    payload={"tool": "run_sql", "sql": "DROP TABLE orders"},
    response={"verdict": "BLOCK", "rule_id": "block-destructive-ddl"},
)
store.finish_run(run_id, status="completed")

for event in store.get_events(run_id):   # ordered by step_index
    print(event["step_index"], event["kind"], event["payload_sha256"][:12])

# Time-travel: fork the run at step 1 to replay with a tweaked prompt.
child_id = store.create_run(
    agent_id="my-agent", parent_run_id=run_id, fork_from_step=1)
```

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `AGENTREPLAY_TRACE_DB` | `data/traces.db` | Path to the SQLite trace database. The parent directory is created automatically. |

> Trace databases contain full LLM/tool payloads. Treat the file as
> sensitive: `data/` and `*.db*` are gitignored, and the database should
> never be committed or shared. See [SECURITY.md](SECURITY.md).

## API

```python
from src.store import TraceStore, hash_payload

store = TraceStore(db_path=None)          # env var or data/traces.db
run_id = store.create_run(agent_id, parent_run_id=None,
                          fork_from_step=None, run_id=None)
event_id = store.append_event(run_id, step_index, kind, payload,
                              response=None, latency_ms=None,
                              recorded_timestamp=None)
store.finish_run(run_id, status="completed")   # running|completed|failed|diverged
store.get_run(run_id)                     # dict | None
store.list_runs(limit=50, agent_id=None)  # newest first
store.get_events(run_id)                  # step order; payload/response parsed to dicts
store.get_event(run_id, step_index)       # dict | None
hash_payload(payload)                     # canonical-JSON SHA-256 hex digest
```

Invalid `kind`/`status` raises `ValueError`; a duplicate
`(run_id, step_index)` or an event for a non-existent run raises
`sqlite3.IntegrityError`.

## Tests

```bash
python -m pip install pytest
python -m pytest -q
```

86 tests cover schema, WAL mode, append-only triggers, hashing, fork
metadata, ordering, and error handling. Every test runs against an
isolated temp database (`tests/conftest.py` points
`AGENTREPLAY_TRACE_DB` at pytest's `tmp_path`), so the suite never touches
`data/traces.db`.

## Roadmap

- **Milestone 1 (done):** append-only trace store — runs, events, hashing,
  clock virtualization, fork metadata.
- **Milestone 2:** recorder middleware (wrap LLM/tool clients so runs are
  captured automatically) + `ReplayToolClient` that replays a run from
  step *N* with mocked tool outputs and flags the first divergent step by
  payload hash.
- **Milestone 3:** side-by-side path comparison (old vs. new) and a local
  web dashboard for inspecting runs and forks.
- **Later:** AgentGate integration examples, token/cost accounting per
  step, export/import of trace bundles.

## Known limitations

- Milestone 1 records only what you explicitly append; automatic capture
  arrives with the Milestone 2 recorder.
- SQLite is single-writer: WAL mode plus `busy_timeout` handles concurrent
  appenders on one machine, but this is a local-first tool, not a
  multi-host tracing backend.
- Payloads are stored verbatim. Redaction of secrets inside payloads is
  the recorder's job (Milestone 2); until then, don't record secrets.

## Contributing

Issues and pull requests are welcome. Please keep the core constraints:
Python standard library only in `src/`, zero paid/external runtime
dependencies, append-only events, parameterized SQL, and tests that never
touch `data/traces.db`.

## License

[MIT](LICENSE)
