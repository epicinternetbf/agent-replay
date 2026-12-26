"""Token/cost accounting over recorded runs (Milestone 6).

Reads usage data already present in recorded LLM responses
(``usage: {prompt_tokens, completion_tokens, total_tokens}`` or flat
token fields) and aggregates per run/step. Pricing is caller-supplied
(USD per 1k tokens) — no hardcoded vendor prices that go stale, and
no paid API involved. Missing usage counts as zero and is reported,
never invented.
"""
from __future__ import annotations

from typing import Any

from agent_replay.store import TraceStore

__all__ = ["run_cost", "extract_usage"]


def _num(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) \
        and not isinstance(value, bool) and value >= 0 else 0.0


def extract_usage(response: Any) -> dict | None:
    if not isinstance(response, dict):
        return None
    usage = response.get("usage") if isinstance(
        response.get("usage"), dict) else response
    prompt = _num(usage.get("prompt_tokens", usage.get("input_tokens")))
    completion = _num(usage.get("completion_tokens",
                                usage.get("output_tokens")))
    total = _num(usage.get("total_tokens")) or (prompt + completion)
    if total == 0 and prompt == 0 and completion == 0:
        return None
    return {"prompt_tokens": int(prompt),
            "completion_tokens": int(completion),
            "total_tokens": int(total)}


def run_cost(store: TraceStore, run_id: str,
             price_per_1k_prompt: float = 0.0,
             price_per_1k_completion: float = 0.0) -> dict:
    if price_per_1k_prompt < 0 or price_per_1k_completion < 0:
        raise ValueError("prices must be >= 0")
    if store.get_run(run_id) is None:
        raise ValueError(f"run {run_id} not found")
    steps, totals = [], {"prompt_tokens": 0, "completion_tokens": 0,
                         "total_tokens": 0, "cost_usd": 0.0,
                         "llm_steps": 0, "llm_steps_without_usage": 0}
    for event in store.get_events(run_id):
        if event["kind"] != "llm_call":
            continue
        totals["llm_steps"] += 1
        usage = extract_usage(event["response_json"])
        if usage is None:
            totals["llm_steps_without_usage"] += 1
            continue
        cost = (usage["prompt_tokens"] / 1000 * price_per_1k_prompt
                + usage["completion_tokens"] / 1000
                * price_per_1k_completion)
        steps.append({"step_index": event["step_index"], **usage,
                      "cost_usd": round(cost, 6)})
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            totals[key] += usage[key]
        totals["cost_usd"] += cost
    totals["cost_usd"] = round(totals["cost_usd"], 6)
    return {"run_id": run_id, "steps": steps, "totals": totals}
