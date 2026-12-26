"""Milestone 3 tests: local read-only dashboard."""
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dashboard import make_server, seed_demo  # noqa: E402
from src.recorder import Recorder  # noqa: E402


@pytest.fixture()
def dashboard(store):
    server = make_server(store, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield base, store
    server.shutdown()
    server.server_close()


def get(base, path, headers=None):
    req = urllib.request.Request(base + path, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def get_json(base, path):
    status, _, body = get(base, path)
    return status, json.loads(body)


def test_health_and_page(dashboard):
    base, _ = dashboard
    status, data = get_json(base, "/api/health")
    assert status == 200 and data["ok"] is True
    status, headers, body = get(base, "/")
    assert status == 200
    assert b"agent-replay" in body
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in headers["Content-Security-Policy"]


def test_runs_detail_and_compare(dashboard):
    base, store = dashboard
    parent_id = seed_demo(store)
    status, data = get_json(base, "/api/runs")
    assert status == 200 and len(data["runs"]) == 3
    statuses = sorted(r["status"] for r in data["runs"])
    assert statuses == ["completed", "completed", "diverged"]

    status, detail = get_json(base, f"/api/runs/{parent_id}")
    assert status == 200
    assert len(detail["events"]) == 6
    assert len(detail["children"]) == 2
    assert detail["events"][1]["kind"] == "llm_call"

    fork = [r for r in data["runs"] if r["status"] == "diverged"][0]
    status, cmp_data = get_json(
        base, f"/api/compare?a={parent_id}&b={fork['run_id']}")
    assert status == 200
    assert cmp_data["summary"]["first_divergence_step"] == 1
    assert cmp_data["summary"]["diverged"] == 1
    assert cmp_data["summary"]["matched"] == 5


def test_errors(dashboard):
    base, _ = dashboard
    assert get_json(base, "/api/runs/ghost")[0] == 404
    assert get_json(base, "/nope")[0] == 404
    assert get_json(base, "/api/compare")[0] == 400
    assert get_json(base, "/api/compare?a=ghost&b=ghost2")[0] == 400
    assert get_json(base, "/api/runs?limit=abc")[0] == 400
    assert get_json(base, "/api/runs?limit=9999")[0] == 400
    assert get_json(base, "/api/runs/../etc")[0] in (400, 404)


def test_read_only_methods(dashboard):
    base, _ = dashboard
    for method in ("POST", "PUT", "DELETE", "PATCH"):
        req = urllib.request.Request(base + "/api/runs", method=method,
                                     data=b"{}")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                status = resp.status
        except urllib.error.HTTPError as e:
            status = e.code
        assert status == 405, method


def test_host_header_allowlist(dashboard):
    base, _ = dashboard
    status, _, _ = get(base, "/api/health",
                       headers={"Host": "evil.example.com"})
    assert status == 403


def test_xss_payload_inert(dashboard):
    base, store = dashboard
    payload = "<script>alert(1)</script>"
    with Recorder(store, agent_id=payload) as rec:
        rec.llm_call({"prompt": payload}, lambda: {"text": payload})
    # Page itself never embeds trace data.
    _, _, body = get(base, "/")
    assert payload.encode() not in body
    # API returns it as JSON data; the page renders via textContent.
    status, detail = get_json(base, f"/api/runs/{rec.run_id}")
    assert status == 200
    assert detail["events"][0]["payload_json"]["prompt"] == payload
    assert b"textContent" in body and b"innerHTML" not in body


def test_agent_filter_and_limit(dashboard):
    base, store = dashboard
    seed_demo(store)
    status, data = get_json(base, "/api/runs?agent_id=demo-agent&limit=2")
    assert status == 200 and len(data["runs"]) == 2
    status, data = get_json(base, "/api/runs?agent_id=nobody")
    assert status == 200 and data["runs"] == []


def test_children_beyond_500_runs(dashboard):
    base, store = dashboard
    parent_id = seed_demo(store)
    for i in range(510):
        store.create_run(agent_id=f"filler{i}")
    status, detail = get_json(base, f"/api/runs/{parent_id}")
    assert status == 200 and len(detail["children"]) == 2


def test_pagination_and_event_cap(dashboard):
    base, store = dashboard
    parent_id = seed_demo(store)
    status, page1 = get_json(base, "/api/runs?limit=2&offset=0")
    status2, page2 = get_json(base, "/api/runs?limit=2&offset=2")
    assert status == status2 == 200
    ids = [r["run_id"] for r in page1["runs"] + page2["runs"]]
    assert len(set(ids)) == 3
    status, detail = get_json(base, f"/api/runs/{parent_id}?event_limit=2")
    assert status == 200
    assert len(detail["events"]) == 2
    assert detail["events_total"] == 6 and detail["events_truncated"] is True
    assert get_json(base, "/api/runs?offset=-1")[0] == 400


def test_demo_seed_idempotent(store):
    first = seed_demo(store)
    second = seed_demo(store)
    assert first == second
    assert len(store.list_runs(limit=500, agent_id="demo-agent")) == 3


def test_csp_nonce_no_unsafe_inline(dashboard):
    base, _ = dashboard
    _, headers, _ = get(base, "/")
    csp = headers["Content-Security-Policy"]
    assert "unsafe-inline" not in csp and "nonce-" in csp
