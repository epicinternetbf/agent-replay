# Security

agent-replay records what an AI agent did. That makes its trace database
sensitive by design.

## Trace data is sensitive

- Events store LLM prompts, tool arguments, tool responses, and AgentGate
  verdicts **verbatim**. If an agent saw a secret, the trace contains it.
- `data/` and `*.db*` are gitignored. Never commit a trace database, and
  never share one outside the team that owns the agent.
- Keep `AGENTREPLAY_TRACE_DB` on storage you control. There is no
  encryption at rest beyond what your filesystem provides.
- The recorder redacts secret-looking keys (`api_key`, `auth_token`,
  `password`, `authorization`, ...) recursively before storage, by
  default. Redaction is key-based only: a secret inside a free-text
  prompt string is stored verbatim, so do not put credentials in prompts.

## Integrity guarantees

- Events are append-only, enforced by SQLite triggers that abort UPDATE
  and DELETE, so a recorded run cannot be quietly rewritten through the
  database. (Anyone with write access to the file can still replace the
  file itself — protect it like any other local data.)
- Every payload carries a SHA-256 over canonical JSON, so tampering with a
  stored payload is detectable by recomputing `hash_payload()`.

## Reporting

Please open a GitHub issue for security concerns that do not involve
private trace data. Never paste real trace payloads into an issue; a
minimal synthetic reproduction is enough.
