"""Recorder middleware for agent-replay (Milestone 2).

Wraps the calls an agent already makes -- LLM calls, tool calls,
AgentGate verdicts, clock reads -- and appends each one to a
:class:`~src.store.TraceStore` run, in order, with latency and the
timestamp the agent saw. That recorded run is what
:mod:`src.replay` later replays deterministically.

Standard library only, zero external dependencies, like the store.

Usage:
    from src.store import TraceStore
    from src.recorder import Recorder

    store = TraceStore()
    with Recorder(store, agent_id="my-agent") as rec:
        reply = rec.llm_call(
            {"model": "m", "prompt": "Summarize orders"},
            lambda: call_my_llm(...),          # returns a dict
        )
        rows = rec.tool_call(
            "run_sql", {"sql": "SELECT * FROM orders"},
            lambda: run_sql(...),              # returns a dict
        )
        now = rec.clock()                      # recorded, replayable
    # run is finished "completed", or "failed" if the block raised

Payload/response conventions (the replay client relies on these):
  * ``llm_call`` payload is the request dict you pass; response is the
    callable's return value.
  * ``tool_call`` payload is ``{"tool": name, "args": {...}}``.
  * ``agentgate_verdict`` payload is ``{"tool": name, "args": {...}}``
    (or any dict you pass) and response is the verdict dict.
  * ``clock`` payload/response are ``{"now": <iso-8601 utc>}``.

Safety defaults:
  * Secret-looking keys (password, token, secret, api_key,
    authorization, ...) are redacted recursively before anything is
    stored, so traces do not become a credential leak. Pass
    ``redact=False`` only if you are sure payloads contain no secrets.
  * Non-JSON values are converted deterministically (tuple -> list,
    set -> sorted list, bytes -> hex marker, anything else -> repr
    marker) instead of crashing the agent being recorded.
  * If the wrapped callable raises, the failure is recorded as
    ``{"error": {"type": ..., "message": ...}}`` and the exception is
    re-raised unchanged. Recording never swallows agent errors.
"""
from __future__ import annotations

import math
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable

from src.store import TraceStore

__all__ = ["Recorder", "redact_payload", "json_safe", "REDACTED"]

REDACTED = "[REDACTED]"

_SECRET_SEGMENTS = {
    "password", "passwd", "secret", "token", "auth", "authorization",
    "credential", "credentials", "session", "apikey",
}
# Usage counters that contain a secret-looking segment but are not secrets.
_SAFE_KEYS = {"token_count", "tokens", "token_usage", "author", "authority"}


def _is_secret_key(key: object) -> bool:
    """True if a dict key names a secret, without false positives.

    Segment-based, so ``auth_token`` and ``api_key`` redact while
    ``author``, ``tokens``, and ``token_count`` (LLM usage accounting)
    do not.
    """
    name = str(key).lower()
    if name in _SAFE_KEYS:
        return False
    if any(marker in name for marker in
           ("api_key", "apikey", "private_key", "access_key", "secret_key")):
        return True
    segments = [s for s in re.split(r"[^a-z0-9]+", name) if s]
    return any(segment in _SECRET_SEGMENTS for segment in segments)


def json_safe(value: Any) -> Any:
    """Convert ``value`` to a deterministic JSON-safe structure.

    dict/list/str/int/float/bool/None pass through (dict keys are
    stringified, non-finite floats become string markers so the store's
    strict validation never rejects a recorded event); tuple -> list;
    set/frozenset -> list sorted by repr; bytes -> hex marker; anything
    else -> ``{"__repr__": repr(value)}``.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"__float__": repr(value)}
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [json_safe(v) for v in sorted(value, key=repr)]
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes_hex__": bytes(value).hex()}
    if isinstance(value, datetime):
        return value.isoformat()
    return {"__repr__": repr(value)}


def redact_payload(value: Any) -> Any:
    """Return a copy with secret-looking dict values replaced.

    Applied recursively to dicts and lists. A key is secret-looking if
    a name segment is password/token/secret/auth/authorization/etc.
    (case-insensitive); usage keys like ``tokens``/``token_count`` and
    words like ``author`` are not redacted. The input is not mutated.
    """
    if isinstance(value, dict):
        return {
            k: (REDACTED if _is_secret_key(k) else redact_payload(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_payload(v) for v in value]
    return value


def _prepare(value: Any, redact: bool) -> dict:
    """json_safe + optional redaction, always returning a dict.

    Non-dict values are wrapped as ``{"__result__": value}`` so the
    replay client can unwrap them and hand the agent back the same
    shape it received live (a list stays a list, None stays None).
    """
    safe = json_safe(value)
    if not isinstance(safe, dict):
        safe = {"__result__": safe}
    return redact_payload(safe) if redact else safe


def _unwrap(value: Any) -> Any:
    """Inverse of _prepare's wrapping for recorded responses."""
    if isinstance(value, dict) and set(value) == {"__result__"}:
        return value["__result__"]
    return value


class Recorder:
    """Records one agent run into a TraceStore, step by step.

    Thread-safe: concurrent calls from multiple threads get unique,
    gap-free step indexes (the wrapped callables themselves run
    outside the lock, so recording does not serialize the agent).
    """

    def __init__(
        self,
        store: TraceStore,
        agent_id: str,
        *,
        run_id: str | None = None,
        parent_run_id: str | None = None,
        fork_from_step: int | None = None,
        redact: bool = True,
    ) -> None:
        self.store = store
        self.agent_id = agent_id
        self.redact = redact
        self.run_id = store.create_run(
            agent_id=agent_id,
            parent_run_id=parent_run_id,
            fork_from_step=fork_from_step,
            run_id=run_id,
        )
        self._step = 0
        self._lock = threading.Lock()
        self._finished = False

    # -- lifecycle -----------------------------------------------------------

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish(status="failed" if exc_type is not None else "completed")

    def finish(self, status: str = "completed") -> None:
        """Finish the run. Idempotent: later calls are no-ops."""
        with self._lock:
            if self._finished:
                return
            self._finished = True
        self.store.finish_run(self.run_id, status=status)

    @property
    def next_step(self) -> int:
        with self._lock:
            return self._step

    # -- recording primitives --------------------------------------------------

    def _claim_step(self) -> int:
        with self._lock:
            if self._finished:
                raise RuntimeError(
                    f"recorder for run {self.run_id} is already finished")
            step = self._step
            self._step += 1
            return step

    def _record(self, step: int, kind: str, payload: Any,
                response: Any, latency_ms: float | None,
                payload_prepared: bool = False) -> None:
        self.store.append_event(
            self.run_id, step, kind,
            payload=payload if payload_prepared else _prepare(payload, self.redact),
            response=None if response is None else _prepare(response, self.redact),
            latency_ms=latency_ms,
        )

    def record(self, kind: str, payload: dict,
               response: dict | None = None,
               latency_ms: float | None = None) -> int:
        """Record one already-completed event; returns its step_index."""
        step = self._claim_step()
        self._record(step, kind, payload, response, latency_ms)
        return step

    def _wrap(self, kind: str, payload: dict,
              fn: Callable[[], Any] | None) -> Any:
        step = self._claim_step()
        # Snapshot the payload before running fn, so a callable that
        # mutates its arguments cannot rewrite what was recorded.
        prepared = _prepare(payload, self.redact)
        if fn is None:
            self._record(step, kind, prepared, None, None,
                         payload_prepared=True)
            return None
        started = time.perf_counter()
        try:
            result = fn()
        except BaseException as exc:  # record, then re-raise unchanged
            latency = (time.perf_counter() - started) * 1000.0
            self._record(step, kind, prepared,
                         {"error": {"type": type(exc).__name__,
                                    "message": str(exc)}},
                         latency, payload_prepared=True)
            raise
        latency = (time.perf_counter() - started) * 1000.0
        self._record(step, kind, prepared, result, latency,
                     payload_prepared=True)
        return result

    # -- agent-facing API ------------------------------------------------------

    def llm_call(self, payload: dict,
                 fn: Callable[[], Any] | None = None) -> Any:
        """Record an LLM call. With ``fn``, runs it and records its
        return value as the response (and returns it). Without ``fn``,
        records the request only and returns None."""
        return self._wrap("llm_call", payload, fn)

    def tool_call(self, tool_name: str, args: dict | None = None,
                  fn: Callable[[], Any] | None = None) -> Any:
        """Record a tool call as payload ``{"tool": name, "args": args}``."""
        return self._wrap(
            "tool_call", {"tool": tool_name, "args": args or {}}, fn)

    def agentgate_verdict(self, payload: dict,
                          verdict: dict | Callable[[], Any]) -> Any:
        """Record an AgentGate verdict.

        ``verdict`` may be the verdict dict itself, or a callable that
        produces it (e.g. a call to AgentGate's /evaluate). Returns the
        verdict.
        """
        if callable(verdict):
            return self._wrap("agentgate_verdict", payload, verdict)
        step = self._claim_step()
        self._record(step, "agentgate_verdict", payload, verdict, None)
        return verdict

    def clock(self) -> datetime:
        """Record and return the current UTC time.

        The recorded value is what a replay will see, so time-dependent
        agent logic reproduces deterministically.
        """
        now = datetime.now(timezone.utc)
        step = self._claim_step()
        stamp = {"now": now.isoformat()}
        self.store.append_event(
            self.run_id, step, "clock",
            payload=stamp, response=dict(stamp),
            recorded_timestamp=now.isoformat(),
        )
        return now
