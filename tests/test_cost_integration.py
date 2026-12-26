import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cost import extract_usage, run_cost  # noqa: E402
from src.recorder import Recorder  # noqa: E402


def test_cost_accounting(store):
    with Recorder(store, agent_id="costly") as rec:
        rec.llm_call({"prompt": "a"}, lambda: {
            "text": "x", "usage": {"prompt_tokens": 1000,
                                   "completion_tokens": 500,
                                   "total_tokens": 1500}})
        rec.llm_call({"prompt": "b"}, lambda: {"text": "no usage"})
        rec.tool_call("t", {}, lambda: {"ok": True})
    result = run_cost(store, rec.run_id, 0.01, 0.03)
    t = result["totals"]
    assert t["total_tokens"] == 1500 and t["llm_steps"] == 2
    assert t["llm_steps_without_usage"] == 1
    assert t["cost_usd"] == pytest.approx(0.01 + 0.015)
    with pytest.raises(ValueError):
        run_cost(store, "ghost")
    with pytest.raises(ValueError):
        run_cost(store, rec.run_id, -1)


def test_extract_usage_shapes():
    assert extract_usage({"usage": {"input_tokens": 3,
                                    "output_tokens": 4}})["total_tokens"] == 7
    assert extract_usage({"text": "x"}) is None
    assert extract_usage(None) is None
    assert extract_usage({"usage": {"prompt_tokens": -5}}) is None


def test_canonical_package_and_shim(store):
    import agent_replay
    import src.store as shim
    assert agent_replay.TraceStore is shim.TraceStore
    assert agent_replay.hash_payload({"a": 1}) == shim.hash_payload({"a": 1})
