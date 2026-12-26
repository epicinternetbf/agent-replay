"""Recorder middleware for agent-replay (Milestone 2).

Wraps the calls an agent already makes -- LLM calls, tool calls,
AgentGate verdicts, clock reads -- and appends each one to a
:class:`~src.store.TraceStore` run, in order, with latency and the
timestamp the agent saw. That recorded run is what
:mod:`src.replay` later replays deterministically.

Standard library only, zero external dependencies, like the store.

Usage:
    from agent_replay.store import TraceStore
    from agent_replay.recorder import Recorder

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

import hashlib
import json
import math
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable

from agent_replay.store import TraceStore

__all__ = ["Recorder", "redact_payload", "json_safe", "REDACTED"]

REDACTED = "[REDACTED]"

_SECRET_SEGMENTS = {
    "password", "passwd", "pwd", "secret", "token", "auth", "authorization",
    "credential", "credentials", "session", "apikey", "bearer", "cookie",
    "otp", "pin", "ssn", "card", "pass", "passphrase", "jwt",
}
# Usage counters that contain a secret-looking segment but are not secrets.
_SAFE_KEYS = {"token_count", "tokens", "token_usage", "author", "authority",
              "prompt_tokens", "completion_tokens", "total_tokens",
              "input_tokens", "output_tokens"}


def _is_secret_key(key: object) -> bool:
    """True if a dict key names a secret, without false positives.

    Segment-based, so ``auth_token`` and ``api_key`` redact while
    ``author``, ``tokens``, and ``token_count`` (LLM usage accounting)
    do not.
    """
    raw = str(key)
    # Split camelCase (accessToken -> access Token) before segmenting,
    # and normalize header style (x-api-key, "api key") the same way.
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", raw)
    spaced = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", spaced)
    name = spaced.lower()
    if name in _SAFE_KEYS or raw.lower() in _SAFE_KEYS:
        return False
    segments = [seg for seg in re.split(r"[^a-z0-9]+", name) if seg]
    # Substring core: suffix/prefix variants (password123, mysecret,
    # token2, apikey2) must not bypass. Safe keys were allowlisted above.
    compact = re.sub(r"[^a-z0-9]", "", name)
    if any(core in compact for core in
           ("password", "passwd", "passphrase", "secret", "token",
            "apikey", "privatekey", "credential", "auth")):
        return True
    if "key" in segments and any(marker in segments for marker in
            ("api", "private", "access", "secret", "auth", "csrf",
             "refresh", "client", "encryption", "signing", "master",
             "ssh", "gpg")):
        return True
    if "id" in segments and any(marker in segments for marker in
            ("session", "csrf", "api", "access", "refresh", "private",
             "auth", "client")):
        return True
    if "csrf" in segments:
        return True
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


_SECRET_TEXT_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
               re.DOTALL),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----\s*\S+"),
    re.compile(r"\bBasic\s+[A-Za-z0-9+/=]{8,}", re.IGNORECASE),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{6,}", re.IGNORECASE),
    re.compile(r"\b(api[_\- ]?key|password|passwd|secret|token)"
               r"(\s*[:=]\s*)\S+", re.IGNORECASE),
]


def _scrub_text(text: str) -> str:
    """Redact secret-shaped substrings inside free text.

    Covers exception messages and prompts that embed a credential
    (``sk-...``, ``Bearer ...``, ``api_key=...``) even though the
    surrounding key name is innocuous.
    """
    for pattern in _SECRET_TEXT_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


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
    if isinstance(value, str):
        return _scrub_text(value)
    return value


def _prepare(value: Any, redact: bool) -> dict:
    """json_safe + optional redaction, always returning a dict.

    Non-dict values are wrapped as
    ``{"__result__": value, "__agentreplay_wrapped__": True}`` so the
    replay client can unwrap them and hand the agent back the same
    shape it received live (a list stays a list, None stays None),
    without colliding with a genuine ``{"__result__": ...}`` dict.
    A genuine dict carrying both marker keys is itself wrapped.
    """
    safe = json_safe(value)
    if not isinstance(safe, dict) or set(safe) == {
            "__result__", "__agentreplay_wrapped__"}:
        safe = {"__result__": safe, "__agentreplay_wrapped__": True}
    return redact_payload(safe) if redact else safe


def _unwrap(value: Any) -> Any:
    """Inverse of _prepare's wrapping for recorded responses."""
    if isinstance(value, dict) and set(value) == {
            "__result__", "__agentreplay_wrapped__"}:
        return value["__result__"]
    return value


def _cap(prepared: dict, max_bytes: int | None) -> dict:
    """Truncate an oversized prepared payload/response deterministically.

    Over ``max_bytes`` of canonical JSON, the stored form is a marker
    with the original size and a preview, so a looping agent cannot
    fill the disk with multi-megabyte prompts. Two different oversized
    payloads with the same size and preview hash identically -- a
    documented divergence blind spot for content, though the
    full-payload SHA-256 in the marker still detects divergence.
    """
    if max_bytes is None:
        return prepared
    encoded = json.dumps(prepared, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    if len(encoded) <= max_bytes:
        return prepared
    return {"__truncated__": True, "original_bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "preview": encoded[:1000].decode("utf-8", "replace")}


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
        fail_open: bool = True,
        max_payload_bytes: int | None = 1_000_000,
    ) -> None:
        self.store = store
        self.agent_id = _scrub_text(agent_id) if redact else agent_id
        self.redact = redact
        # Fail-open by default: a recording failure (disk full, locked
        # DB) must not break the agent being observed. Failures land in
        # record_errors; pass fail_open=False for strict recording.
        self.fail_open = fail_open
        self.max_payload_bytes = max_payload_bytes
        self.record_errors: list[Exception] = []
        self.run_id = store.create_run(
            agent_id=self.agent_id,
            parent_run_id=parent_run_id,
            fork_from_step=fork_from_step,
            run_id=run_id,
        )
        self._step = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._inflight: dict[int, int] = {}
        self._finished = False

    # -- lifecycle -----------------------------------------------------------

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish(status="failed" if exc_type is not None else "completed")

    def finish(self, status: str = "completed") -> None:
        """Finish the run. Idempotent: later calls are no-ops.

        Blocks new steps, then waits for in-flight wrapped calls from
        other threads to record before stamping the run finished, so
        no event lands after ``ended_at``.
        """
        me = threading.get_ident()
        with self._cond:
            if self._finished:
                return
            if self._inflight.get(me, 0) > 0:
                raise RuntimeError(
                    "cannot finish a Recorder from inside its own "
                    "wrapped callable; finish after the call returns")
            self._finished = True
            while any(tid != me and n > 0
                      for tid, n in self._inflight.items()):
                self._cond.wait()
        if self.record_errors and status == "completed":
            # Fail-open loss must be visible in the trace, not only in
            # process memory: a run with dropped steps is not completed.
            status = "failed"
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
            tid = threading.get_ident()
            self._inflight[tid] = self._inflight.get(tid, 0) + 1
            return step

    def _release_step(self) -> None:
        with self._cond:
            tid = threading.get_ident()
            if self._inflight.get(tid, 0) > 0:
                self._inflight[tid] -= 1
            self._cond.notify_all()

    def _prep(self, value: Any) -> dict:
        return _cap(_prepare(value, self.redact), self.max_payload_bytes)

    def _record(self, step: int, kind: str, payload: Any,
                response: Any, latency_ms: float | None,
                payload_prepared: bool = False,
                recorded_timestamp: str | None = None) -> None:
        try:
            self.store.append_event(
                self.run_id, step, kind,
                payload=payload if payload_prepared else self._prep(payload),
                response=None if response is None else self._prep(response),
                latency_ms=latency_ms,
                recorded_timestamp=recorded_timestamp,
            )
        except Exception as exc:
            self.record_errors.append(exc)
            if not self.fail_open:
                raise

    def record(self, kind: str, payload: dict,
               response: dict | None = None,
               latency_ms: float | None = None) -> int:
        """Record one already-completed event; returns its step_index."""
        step = self._claim_step()
        try:
            self._record(step, kind, payload, response, latency_ms)
        finally:
            self._release_step()
        return step

    def _wrap(self, kind: str, payload: dict,
              fn: Callable[[], Any] | None) -> Any:
        step = self._claim_step()
        try:
            # Snapshot the payload before running fn, so a callable that
            # mutates its arguments cannot rewrite what was recorded.
            prepared = self._prep(payload)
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
        finally:
            self._release_step()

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
        try:
            self._record(step, "agentgate_verdict", payload, verdict, None)
        finally:
            self._release_step()
        return verdict

    def _suite_event(self, kind: str, payload: dict, value_or_callable):
        if callable(value_or_callable):
            return self._wrap(kind, payload, value_or_callable)
        step = self._claim_step()
        try:
            self._record(step, kind, payload, value_or_callable, None)
        finally:
            self._release_step()
        return value_or_callable

    def breaker_decision(self, payload: dict, decision_or_callable=None):
        """Record/replay a circuit-breaker decision (suite sync kind)."""
        return self._suite_event("breaker_decision", payload,
                                 decision_or_callable)

    def verification_result(self, payload: dict, result_or_callable=None):
        """Record/replay a goal-verification result (suite sync kind)."""
        return self._suite_event("verification_result", payload,
                                 result_or_callable)

    def clock(self) -> datetime:
        """Record and return the current UTC time.

        The recorded value is what a replay will see, so time-dependent
        agent logic reproduces deterministically.
        """
        now = datetime.now(timezone.utc)
        step = self._claim_step()
        try:
            stamp = {"now": now.isoformat()}
            self._record(step, "clock", stamp, dict(stamp), None,
                         recorded_timestamp=now.isoformat())
        finally:
            self._release_step()
        return now
