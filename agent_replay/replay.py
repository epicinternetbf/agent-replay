"""Replay engine for agent-replay (Milestone 2).

Replays a recorded run from step N as a forked child run:

* Steps before the fork point are copied verbatim (payload, response,
  recorded timestamp), so the child shares the parent's exact prefix.
* From the fork point, the agent code runs again against
  :class:`ReplayToolClient`, which has the same shape as
  :class:`~src.recorder.Recorder`. For each step it compares the new
  payload's canonical-JSON SHA-256 (``hash_payload`` from Milestone 1)
  with the original event's stored hash:
    - **Match** -> the recorded response is returned as a mock; the
      live callable is *not* executed. Tool side effects do not
      happen twice, and the replay is deterministic.
    - **Mismatch** (tweaked prompt, different tool choice, ...) ->
      the divergence is recorded with expected vs actual payload and
      hash, and the response comes from, in order: an explicit mock,
      the live callable if you supplied one, or the recorded response
      as a fallback so the replay can continue past the divergence.
* ``clock()`` returns the originally recorded timestamp for that
  step, so time-dependent logic sees the same time it saw live.
* Finishing marks the child run ``completed`` if every step matched,
  or ``diverged`` if anything differed (including the replay ending
  early or running past the original's last step).

``compare_runs`` produces the side-by-side old-vs-new path view.

Standard library only, zero external dependencies.

Usage:
    from agent_replay.store import TraceStore
    from agent_replay.replay import ReplayToolClient, compare_runs

    store = TraceStore()
    client = ReplayToolClient(store, parent_run_id, fork_from_step=5,
                              prompt_overrides={5: {"model": "m",
                                                    "prompt": "tweaked"}})
    with client:
        reply = client.llm_call({"model": "m", "prompt": "original"},
                                lambda: call_my_llm(...))
        rows = client.tool_call("run_sql", {"sql": "SELECT ..."},
                                lambda: run_sql(...))  # not executed on match
    print(client.divergences)          # [] means identical replay
    for row in compare_runs(store, parent_run_id, client.run_id):
        print(row["step_index"], row["match"], row["original_kind"],
              "->", row["replay_kind"])
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from agent_replay.recorder import _cap, _prepare, _unwrap
from agent_replay.store import TraceStore, hash_payload

__all__ = [
    "ReplayToolClient",
    "ReplayError",
    "Divergence",
    "ReplayResult",
    "replay_run",
    "compare_runs",
]


class ReplayError(RuntimeError):
    """Raised when a replay cannot proceed (missing run, no mock/live
    response for a diverged step in strict mode, use after finish)."""


@dataclass
class Divergence:
    """One step where the replay differed from the original run."""

    step_index: int
    kind: str
    reason: str  # payload_mismatch | kind_mismatch | extra_step | missing_steps
    expected_hash: str | None = None
    actual_hash: str | None = None
    expected_payload: dict | None = None
    actual_payload: dict | None = None


@dataclass
class ReplayResult:
    run_id: str
    parent_run_id: str
    fork_from_step: int
    status: str
    divergences: list[Divergence] = field(default_factory=list)
    comparison: list[dict] = field(default_factory=list)

    @property
    def identical(self) -> bool:
        return not self.divergences


def compare_runs(store: TraceStore, original_run_id: str,
                 replay_run_id: str) -> list[dict]:
    """Side-by-side comparison of two runs, one row per step.

    Each row: step_index, match (same kind and payload hash),
    original_kind/replay_kind, original_payload/replay_payload,
    original_response/replay_response, original_hash/replay_hash.
    Steps present in only one run have None on the other side and
    ``match=False``.
    """
    for run_id in (original_run_id, replay_run_id):
        if store.get_run(run_id) is None:
            raise ReplayError(f"run not found: {run_id!r}")
    original = {e["step_index"]: e for e in store.get_events(original_run_id)}
    replay = {e["step_index"]: e for e in store.get_events(replay_run_id)}
    rows = []
    for step in sorted(set(original) | set(replay)):
        o, r = original.get(step), replay.get(step)
        rows.append({
            "step_index": step,
            "match": bool(o and r and o["kind"] == r["kind"]
                          and o["payload_sha256"] == r["payload_sha256"]),
            "original_kind": o["kind"] if o else None,
            "replay_kind": r["kind"] if r else None,
            "original_payload": o["payload_json"] if o else None,
            "replay_payload": r["payload_json"] if r else None,
            "original_response": o["response_json"] if o else None,
            "replay_response": r["response_json"] if r else None,
            "original_hash": o["payload_sha256"] if o else None,
            "replay_hash": r["payload_sha256"] if r else None,
        })
    return rows


class ReplayToolClient:
    """Drop-in replay counterpart of :class:`~src.recorder.Recorder`.

    Parameters:
        store: the TraceStore holding the parent run.
        parent_run_id: run to replay.
        fork_from_step: first step re-executed; earlier steps are
            copied verbatim into the child run.
        agent_id: defaults to the parent run's agent_id.
        mock_tools: ``{tool_name: response_dict_or_callable}`` used
            when a tool step diverges (or has no recorded response).
            A callable receives the args dict.
        prompt_overrides: ``{step_index: payload_dict}`` replacing the
            payload the agent passes at that step -- the "tweaked
            prompt" time-travel knob. The override is what gets
            hashed, recorded, and compared.
        response_overrides: ``{step_index: response_dict}`` forced
            response for a step, matched or not.
        strict: if True, a diverged step with no mock and no live
            callable raises ReplayError instead of falling back to the
            recorded response.
        redact: must match the recorder setting used for the parent
            run (default True) so hashes compare like with like.
    """

    def __init__(
        self,
        store: TraceStore,
        parent_run_id: str,
        *,
        fork_from_step: int = 0,
        agent_id: str | None = None,
        mock_tools: dict[str, Any] | None = None,
        prompt_overrides: dict[int, dict] | None = None,
        response_overrides: dict[int, dict] | None = None,
        strict: bool = False,
        redact: bool = True,
        allow_running_parent: bool = False,
        max_payload_bytes: int | None = 1_000_000,
    ) -> None:
        parent = store.get_run(parent_run_id)
        if parent is None:
            raise ReplayError(f"parent run not found: {parent_run_id!r}")
        if parent["status"] == "running" and not allow_running_parent:
            raise ReplayError(
                f"parent run {parent_run_id!r} is still running; finish "
                f"it before replaying, or pass allow_running_parent=True")
        if isinstance(fork_from_step, bool) or not isinstance(fork_from_step, int):
            raise ReplayError("fork_from_step must be an integer")
        if fork_from_step < 0:
            raise ReplayError("fork_from_step must be >= 0")
        self.store = store
        self.parent_run_id = parent_run_id
        self.fork_from_step = fork_from_step
        self.mock_tools = mock_tools or {}
        self.prompt_overrides = prompt_overrides or {}
        self.response_overrides = response_overrides or {}
        self.strict = strict
        self.redact = redact
        self.max_payload_bytes = max_payload_bytes
        self._original = store.get_events(parent_run_id)
        self._max_original_step = max(
            (e["step_index"] for e in self._original), default=-1)
        if fork_from_step > self._max_original_step + 1:
            raise ReplayError(
                f"fork_from_step {fork_from_step} is past the parent "
                f"run's last recorded step {self._max_original_step}")
        self.run_id = store.create_run(
            agent_id=agent_id or parent["agent_id"],
            parent_run_id=parent_run_id,
            fork_from_step=fork_from_step,
        )
        # Copy the shared prefix verbatim: same payload, response,
        # latency, and recorded timestamp as the parent.
        for event in self._original:
            if event["step_index"] >= fork_from_step:
                break
            store.append_event(
                self.run_id, event["step_index"], event["kind"],
                payload=event["payload_json"],
                response=event["response_json"],
                latency_ms=event["latency_ms"],
                recorded_timestamp=event["recorded_timestamp"],
            )
        self._step = fork_from_step
        self._finished = False
        self._lock = threading.RLock()
        self.divergences: list[Divergence] = []

    # -- lifecycle -----------------------------------------------------------

    def __enter__(self) -> "ReplayToolClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.finish(status="failed" if exc_type is not None else None)

    @property
    def next_step(self) -> int:
        return self._step

    @property
    def identical(self) -> bool:
        return not self.divergences

    def finish(self, status: str | None = None) -> str:
        """Finish the child run; returns the final status.

        With no explicit status: ``diverged`` if any step diverged,
        the replay ended before the parent's last step, or it ran
        past it; otherwise ``completed``. Idempotent.
        """
        if self._finished:
            run = self.store.get_run(self.run_id)
            return run["status"] if run else "completed"
        self._finished = True
        if status is None:
            if self._step <= self._max_original_step:
                self.divergences.append(Divergence(
                    step_index=self._step, kind="*",
                    reason="missing_steps",
                    expected_payload={
                        "original_last_step": self._max_original_step,
                        "replay_steps": self._step,
                    },
                ))
            status = "diverged" if self.divergences else "completed"
        self.store.finish_run(self.run_id, status=status)
        return status

    def comparison(self) -> list[dict]:
        """Side-by-side original vs this replay (see compare_runs)."""
        return compare_runs(self.store, self.parent_run_id, self.run_id)

    def result(self) -> ReplayResult:
        run = self.store.get_run(self.run_id)
        return ReplayResult(
            run_id=self.run_id,
            parent_run_id=self.parent_run_id,
            fork_from_step=self.fork_from_step,
            status=run["status"] if run else "running",
            divergences=list(self.divergences),
            comparison=self.comparison(),
        )

    # -- core step handling ----------------------------------------------------

    def _original_at(self, step: int) -> dict | None:
        if 0 <= step < len(self._original):
            event = self._original[step]
            if event["step_index"] == step:
                return event
        for event in self._original:  # gaps in step indexes
            if event["step_index"] == step:
                return event
        return None

    def _step_call(self, kind: str, payload: dict,
                   fn: Callable[[], Any] | None,
                   tool_name: str | None = None) -> Any:
        # Serialized so concurrent agent threads cannot claim the
        # same step or interleave divergence bookkeeping.
        with self._lock:
            return self._step_call_locked(kind, payload, fn, tool_name)

    def _step_call_locked(self, kind: str, payload: dict,
                          fn: Callable[[], Any] | None,
                          tool_name: str | None = None) -> Any:
        if self._finished:
            raise ReplayError(
                f"replay run {self.run_id} is already finished")
        step = self._step
        if step in self.prompt_overrides:
            payload = self.prompt_overrides[step]
        prepared = _cap(_prepare(payload, self.redact),
                        self.max_payload_bytes)
        actual_hash = hash_payload(prepared)
        original = self._original_at(step)

        matched = bool(
            original is not None
            and original["kind"] == kind
            and original["payload_sha256"] == actual_hash
        )
        if not matched:
            if original is None:
                reason = "extra_step"
            elif original["kind"] != kind:
                reason = "kind_mismatch"
            else:
                reason = "payload_mismatch"
            self.divergences.append(Divergence(
                step_index=step, kind=kind, reason=reason,
                expected_hash=original["payload_sha256"] if original else None,
                actual_hash=actual_hash,
                expected_payload=original["payload_json"] if original else None,
                actual_payload=prepared,
            ))

        # Decide the response: override > recorded mock on match >
        # explicit tool mock > live callable > recorded fallback.
        latency_ms: float | None = None if kind == "clock" else 0.0
        if step in self.response_overrides:
            response = self.response_overrides[step]
        elif matched and original["response_json"] is not None:
            response = original["response_json"]
        elif tool_name is not None and tool_name in self.mock_tools:
            mock = self.mock_tools[tool_name]
            if callable(mock):
                started = time.perf_counter()
                try:
                    response = mock(prepared.get("args", {}))
                except BaseException as exc:
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    self._append(step, kind, prepared,
                                 {"error": {"type": type(exc).__name__,
                                            "message": str(exc)}},
                                 latency_ms, original)
                    self._step += 1
                    raise
                latency_ms = (time.perf_counter() - started) * 1000.0
            else:
                response = mock
        elif fn is not None:
            started = time.perf_counter()
            try:
                response = fn()
            except BaseException as exc:
                latency_ms = (time.perf_counter() - started) * 1000.0
                self._append(step, kind, prepared,
                             {"error": {"type": type(exc).__name__,
                                        "message": str(exc)}},
                             latency_ms, original)
                self._step += 1
                raise
            latency_ms = (time.perf_counter() - started) * 1000.0
        elif original is not None and original["response_json"] is not None:
            if self.strict and not matched:
                # Record the offending step before aborting, so the
                # child run shows exactly where strict replay stopped.
                self._append(step, kind, prepared,
                             original["response_json"], latency_ms, original)
                self._step += 1
                raise ReplayError(
                    f"step {step} diverged and strict mode has no mock "
                    f"or live callable for kind {kind!r}")
            response = original["response_json"]
        elif matched:
            response = None
        else:
            raise ReplayError(
                f"step {step} ({kind}) has no recorded response, mock, "
                f"or live callable to replay with")

        if matched and original is not None and (
                step in self.response_overrides
                or (tool_name is not None and tool_name in self.mock_tools)):
            # Payload matched but an override/mock replaced the
            # response: that is a divergence too, not an identical run.
            prepared_response = None if response is None else _cap(
                _prepare(response, self.redact), self.max_payload_bytes)
            if prepared_response != original["response_json"]:
                self.divergences.append(Divergence(
                    step_index=step, kind=kind, reason="response_mismatch",
                    expected_hash=original["payload_sha256"],
                    actual_hash=actual_hash,
                    expected_payload=original["response_json"],
                    actual_payload=prepared_response,
                ))
        self._append(step, kind, prepared, response, latency_ms, original)
        self._step += 1
        # Hand back the same shape the agent received live: a recorded
        # list/None response was stored wrapped as {"__result__": ...}.
        return _unwrap(response)

    def _append(self, step: int, kind: str, prepared_payload: dict,
                response: Any, latency_ms: float | None,
                original: dict | None) -> None:
        self.store.append_event(
            self.run_id, step, kind,
            payload=prepared_payload,
            response=None if response is None else _cap(
                _prepare(response, self.redact), self.max_payload_bytes),
            latency_ms=latency_ms,
            # Clock virtualization: the replayed step carries the
            # timestamp the original step saw.
            recorded_timestamp=(
                original["recorded_timestamp"] if original else None),
        )

    # -- agent-facing API (mirrors Recorder) -----------------------------------

    def llm_call(self, payload: dict,
                 fn: Callable[[], Any] | None = None) -> Any:
        return self._step_call("llm_call", payload, fn)

    def tool_call(self, tool_name: str, args: dict | None = None,
                  fn: Callable[[], Any] | None = None) -> Any:
        return self._step_call(
            "tool_call", {"tool": tool_name, "args": args or {}}, fn,
            tool_name=tool_name)

    def agentgate_verdict(self, payload: dict,
                          verdict: dict | Callable[[], Any] | None = None) -> Any:
        if callable(verdict):
            return self._step_call("agentgate_verdict", payload, verdict)
        if verdict is not None:
            return self._step_call(
                "agentgate_verdict", payload, lambda: verdict)
        return self._step_call("agentgate_verdict", payload, None)

    def _suite_event(self, kind: str, payload: dict, value_or_callable):
        if callable(value_or_callable):
            return self._step_call(kind, payload, value_or_callable)
        if value_or_callable is not None:
            return self._step_call(kind, payload, lambda: value_or_callable)
        return self._step_call(kind, payload, None)

    def breaker_decision(self, payload: dict, decision_or_callable=None):
        """Record/replay a circuit-breaker decision (suite sync kind)."""
        return self._suite_event("breaker_decision", payload,
                                 decision_or_callable)

    def verification_result(self, payload: dict, result_or_callable=None):
        """Record/replay a goal-verification result (suite sync kind)."""
        return self._suite_event("verification_result", payload,
                                 result_or_callable)

    def clock(self) -> datetime:
        """Return the recorded time for this step (virtual clock).

        Falls back to the original event's recorded_timestamp, then to
        the real current time for steps past the original run.
        """
        if self._finished:
            raise ReplayError(
                f"replay run {self.run_id} is already finished")
        step = self._step
        original = self._original_at(step)
        stamp = None
        if original is not None and original["kind"] == "clock":
            payload = original["payload_json"]
            stamp = payload.get("now") or original["recorded_timestamp"]
        elif original is not None:
            stamp = original["recorded_timestamp"]
        if stamp is None:
            from datetime import timezone
            stamp = datetime.now(timezone.utc).isoformat()
        result = self._step_call(
            "clock", {"now": stamp}, lambda: {"now": stamp})
        now_value = result.get("now", stamp) if isinstance(result, dict) else stamp
        return datetime.fromisoformat(now_value)


def replay_run(
    store: TraceStore,
    parent_run_id: str,
    agent_fn: Callable[[ReplayToolClient], Any],
    *,
    fork_from_step: int = 0,
    **client_kwargs: Any,
) -> ReplayResult:
    """Replay ``parent_run_id`` by running ``agent_fn(client)``.

    The agent function receives a ReplayToolClient and should make the
    same llm_call/tool_call/clock calls it made live. Returns a
    ReplayResult with divergences and the side-by-side comparison.
    If the agent raises, the child run is marked failed and the
    exception propagates.
    """
    client = ReplayToolClient(
        store, parent_run_id, fork_from_step=fork_from_step, **client_kwargs)
    with client:
        agent_fn(client)
    return client.result()
