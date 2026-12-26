# Changelog

## 1.1.0 — 2026-12-27
- Milestone 6: AgentGate integration example + token/cost accounting.
- Milestone 7: canonical package `agent_replay` (`src` compat shim).

## 1.0.0 — 2026-12-26
- Milestone 5: release readiness (README tutorials verified against the
  code, CONTRIBUTING, issue templates).

## 0.4.0 — 2026-12-26
- Milestone 4: suite-sync event kinds (`breaker_decision`,
  `verification_result`) with automatic migration of older databases,
  CLI (`list/show/compare/export/import/dashboard`), sealed portable
  trace bundles with atomic import.

## 0.3.0 — 2026-12-26
- Milestone 3: local read-only web dashboard (runs, forks, timeline,
  side-by-side compare), loopback + Host allowlist + nonce CSP.

## 0.2.0 — 2026-12-26
- Milestone 2: Recorder middleware + ReplayToolClient (fork-from-step,
  hash-match mocking, divergence detection, virtual clock, secret
  redaction, compare_runs), offline demo. Two adversarial audit rounds
  hardened redaction, finished-run locking, fail-open recording, and
  payload caps.

## 0.1.0 — 2026-12-26
- Milestone 1: append-only SQLite WAL trace store, canonical-JSON
  SHA-256 payload hashing, clock virtualization, fork metadata.
