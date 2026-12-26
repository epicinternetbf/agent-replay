# agent-replay

**Deterministic Replay & Time-Travel Debugger for AI agents.**

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Runtime dependencies: zero](https://img.shields.io/badge/runtime%20dependencies-zero-brightgreen)
![Tests: 229 passing](https://img.shields.io/badge/tests-232%20passing-brightgreen)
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

> **Status: v1.1 — Milestones 1–7 complete.**

![agent-replay demo: record, identical replay with zero live calls, fork with divergence](demo/demo.gif)

*10-second demo ([MP4](demo/demo.mp4)): record a run, replay it
identically with zero live LLM/tool executions, then fork it with a
tweaked prompt and watch the divergence flagged at the exact step.* Record a run with the
> `Recorder` middleware, replay it from any step with mocked tool
> outputs, fork it with a tweaked prompt, compare old vs new paths
> side by side, and inspect everything in the local web dashboard.

## Table of contents

- [Why](#why) · [How it works](#how-it-works) · [Quick start](#quick-start)
- [Record and replay](#record-and-replay-milestone-2) ·
  [Dashboard](#dashboard-milestone-3) ·
  [CLI and trace bundles](#cli-and-trace-bundles-milestone-4)
- [AgentGate integration and cost accounting](#agentgate-integration-and-cost-accounting-milestones-6-7)
- [API](#api) · [Tests](#tests) · [Roadmap](#roadmap) ·
  [Known limitations](#known-limitations) ·
  [Raising issues](#raising-issues) · [Contributing](#contributing) ·
  [License](#license)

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

The foundation is `src/store.py`: a SQLite **WAL-mode, append-only** trace
store with two tables.

- **`runs`** — one row per agent run: `agent_id`, status
  (`running` / `completed` / `failed` / `diverged`), timestamps, and fork
  metadata (`parent_run_id`, `fork_from_step`) so a time-travel replay is
  a child run that points at the exact step it diverged from.
- **`events`** — one row per step, ordered by `step_index`, with
  `kind` restricted to `llm_call`, `tool_call`, `agentgate_verdict`,
  `clock`, `breaker_decision`, or `verification_result` (the last two
  sync with the circuit-breaker and goal-harness projects in the suite). Each event stores the payload as canonical JSON, its SHA-256,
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
python -m pip install .   # optional; or run from the project root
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


## Record and replay (Milestone 2)

`src/recorder.py` wraps the calls your agent already makes;
`src/replay.py` re-runs the same agent code against the recording.
The two clients have the same shape, so agent code doesn't change
between live and replay:

```python
from src.store import TraceStore
from src.recorder import Recorder
from src.replay import ReplayToolClient, compare_runs

store = TraceStore()

def call_my_llm(prompt):      # stand-in for your real LLM call
    return {"text": f"plan for: {prompt}"}

def run_sql(sql):             # stand-in for your real tool
    return {"row_count": 2}

def agent(client, prompt="Summarize the users table"):
    client.clock()                       # recorded; virtual in replay
    plan = client.llm_call({"model": "m", "prompt": prompt},
                           lambda: call_my_llm(prompt))
    client.agentgate_verdict(
        {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
        {"verdict": "ALLOW"})
    rows = client.tool_call("run_sql", {"sql": "SELECT * FROM users"},
                            lambda: run_sql("SELECT * FROM users"))
    return rows

# Live: every call is recorded with latency + timestamp.
with Recorder(store, agent_id="my-agent") as rec:
    agent(rec)

# Replay: payload hashes match, so recorded responses are returned as
# mocks and the live callables are never executed.
client = ReplayToolClient(store, rec.run_id)
with client:
    agent(client)
assert client.divergences == []          # identical replay

# Time-travel: fork from step 1 with a tweaked prompt. The divergence
# is flagged at exactly that step; later matching steps still mock.
fork = ReplayToolClient(
    store, rec.run_id, fork_from_step=1,
    prompt_overrides={1: {"model": "m", "prompt": "Summarize ORDERS"}})
with fork:
    fork.llm_call({"model": "m", "prompt": "Summarize the users table"},
                  lambda: call_my_llm("Summarize ORDERS"))
    # ... continue the agent from the fork point ...
print(fork.divergences)                  # step 1, payload_mismatch
for row in compare_runs(store, rec.run_id, fork.run_id):
    print(row["step_index"], row["match"],
          row["original_kind"], "->", row["replay_kind"])
```

Replay rules:

- Steps before `fork_from_step` are copied verbatim into the child run.
- A step whose payload hash matches the original returns the recorded
  response; the live callable is not executed (no repeated side effects).
- A diverged step is recorded with expected vs actual payload/hash;
  its response comes from `response_overrides`, `mock_tools`, the live
  callable, or the recorded response as fallback (`strict=True` raises
  instead of falling back).
- `clock()` returns the originally recorded timestamp.
- The child run finishes `completed` if identical, `diverged` if any
  step differed, ended early, or ran past the original.
- Secret-looking keys (`api_key`, `auth_token`, `password`, ...) are
  redacted before storage by default; usage keys like `tokens` are not.

Offline demo (no network, no keys):

```bash
python demo/demo_replay.py
```

## Dashboard (Milestone 3)

```bash
python -m src.dashboard --demo   # seed sample runs, then serve
python -m src.dashboard          # serve your existing traces
# open http://127.0.0.1:8765
```

Runs list with status badges and fork lineage, per-run timeline
(kind, payload hash, latency, payload/response), and a side-by-side
compare view with first-divergence highlighting. Read-only by design:
loopback bind by default, Host-header allowlist against DNS
rebinding, GET/HEAD only (405 otherwise), trace data rendered via
`textContent` so payload HTML is inert, CSP/nosniff/frame-deny
headers. `--host`, `--port` (or `AGENTREPLAY_DASHBOARD_PORT`), and
`--db` are configurable; widening `--host` exposes sensitive traces,
so think first. JSON API: `/api/health`, `/api/runs`,
`/api/runs/<id>`, `/api/compare?a=<run>&b=<run>`.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `AGENTREPLAY_TRACE_DB` | `data/traces.db` | Path to the SQLite trace database. The parent directory is created automatically. |
| `AGENTREPLAY_DASHBOARD_PORT` | `8765` | Dashboard port (or `--port`). |

> Trace databases contain full LLM/tool payloads. Treat the file as
> sensitive: `data/` and `*.db*` are gitignored, and the database should
> never be committed or shared. See [SECURITY.md](SECURITY.md).

## CLI and trace bundles (Milestone 4)

```bash
python -m src.cli list --limit 20
python -m src.cli show RUN_ID
python -m src.cli compare RUN_A RUN_B
python -m src.cli --json list            # machine-readable output
python -m src.cli export RUN_ID bundle.json --children
python -m src.cli --db other.db import bundle.json          # verified first
python -m src.cli --db other.db import bundle.json --remap  # import as copies
python -m src.cli dashboard --demo
python -m src.cli cost RUN_ID --price-prompt 0.01 --price-completion 0.03
```

A bundle is a single JSON file sealed with SHA-256 over its canonical
body. Import verifies the seal and every event's payload hash before
writing anything, prechecks ID conflicts so a bundle never
half-imports, and export refuses to overwrite an existing file without
`--force`. Bundles contain trace payloads — treat them as sensitive.

## AgentGate integration and cost accounting (Milestones 6-7)

```bash
python examples/agentgate_integration.py   # offline policy stand-in
AGENTGATE_URL=http://127.0.0.1:8000 AGENTGATE_TOKEN=... \
  python examples/agentgate_integration.py # live AgentGate /evaluate
python -m src.cli cost RUN_ID --price-prompt 0.01 --price-completion 0.03
```

The example records every AgentGate verdict, executes only `ALLOW`
calls, and replays the run with zero live policy/tool executions.
Cost accounting reads token usage from recorded LLM responses;
prices are caller-supplied so they never go stale in code. The
canonical import package is `agent_replay` (`src/` is a compatibility
shim): `from agent_replay import TraceStore, Recorder`.

## The agent suite

agent-replay is one of four synced, zero-cost, local-first projects
for safe AI agents, sharing `run_id`/`agent_id` and a common event
envelope (`breaker_decision` and `verification_result` kinds are
reserved for Projects 3/4):

1. **agent-replay** (this repo) — deterministic replay debugger.
2. [AgentGate](https://github.com/epicinternetbf/agentgate) —
   Policy-as-Code firewall.
3. Runaway Token & Retry Circuit Breaker — planned.
4. Verifiable Goal-Completion Harness with Auto-Rollback — planned.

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
store.list_runs(limit=50, agent_id=None, offset=0)  # newest first
store.list_children(run_id)               # direct forks, newest first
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

232 tests cover schema, WAL mode, append-only triggers, hashing, fork
metadata, ordering, recorder redaction/concurrency, replay divergence,
and seeded randomized realistic agent runs (record -> identical replay
with zero live executions; one tweaked step -> divergence flagged at
exactly that step). Every test runs against an
isolated temp database (`tests/conftest.py` points
`AGENTREPLAY_TRACE_DB` at pytest's `tmp_path`), so the suite never touches
`data/traces.db`.

## Roadmap

- **Milestone 1 (done):** append-only trace store — runs, events, hashing,
  clock virtualization, fork metadata.
- **Milestone 2 (done):** recorder middleware + `ReplayToolClient` —
  replay from step *N* with mocked tool outputs, prompt overrides,
  divergence detection by payload hash, virtual clock, secret redaction,
  and `compare_runs` side-by-side path comparison.
- **Milestone 3 (done):** local read-only web dashboard for inspecting
  runs, forks, timelines, and side-by-side divergences.
- **Milestone 4 (done):** suite-sync event kinds (`breaker_decision`,
  `verification_result`, with automatic migration of older DBs), CLI
  (`list/show/compare/export/import/dashboard`), and sealed portable
  trace bundles (SHA-256 seal + per-event hash verification, atomic
  import, no silent overwrite).
- **Milestone 5 (done):** v1.0 release readiness — professional README
  with verified tutorials, CHANGELOG, CONTRIBUTING, issue templates.
- **Milestone 6 (done):** AgentGate integration example
  (`examples/agentgate_integration.py`, offline + live `/evaluate`)
  and token/cost accounting (`src/cost.py`, CLI `cost` command;
  caller-supplied prices, usage read from recorded responses).
- **Milestone 7 (done):** canonical package renamed `src` ->
  `agent_replay` (installable without colliding with other projects'
  `src` packages); `src/` remains as a compatibility shim.
- **Later:** nothing planned — suite projects 3/4 build on this.

## Known limitations

- Recording is explicit middleware: calls that bypass the `Recorder`
  (or `ReplayToolClient` in replay) are not captured.
- SQLite is single-writer: WAL mode plus `busy_timeout` handles concurrent
  appenders on one machine, but this is a local-first tool, not a
  multi-host tracing backend.
- Redaction is key-based (`api_key`, `accessToken`, `x-api-key`,
  `password`, ...) plus secret-shaped substrings in free text
  (`sk-...`, `Bearer ...`, `api_key=...`), including exception
  messages. It is not a guarantee: a secret in an unrecognized shape
  can still be stored. Because redacted values hash identically,
  replay cannot detect a credential change — a deliberate privacy
  trade-off. Payloads over 1 MB (configurable) are stored truncated
  with a size/preview marker, with the same blind spot.
- Finished runs are locked: appends and status changes after
  `finish_run` raise; re-finishing with the same status is a no-op.
- Recording is fail-open by default: a storage failure is collected in
  `Recorder.record_errors` instead of breaking the agent
  (`fail_open=False` for strict recording). Cost is roughly 0.75 ms
  per recorded/replayed step on a typical laptop.

## Raising issues

- **Bugs / feature requests:** open a GitHub issue using the templates —
  include your Python version, OS, the exact command or code, and the
  full error. Never paste a trace database or bundle; they contain
  payloads. A minimal reproduction with fake payloads is ideal.
- **Security problems:** do not open a public issue with exploit
  details. Follow [SECURITY.md](SECURITY.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Core constraints: Python
standard library only in `src/`, zero paid/external runtime
dependencies, append-only events, parameterized SQL, and tests that
never touch `data/traces.db`.

## License

[MIT](LICENSE)
