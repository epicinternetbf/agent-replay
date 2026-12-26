"""Milestone 4 tests: suite event kinds, bundles, CLI."""
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.bundle import BundleError, export_bundle, import_bundle  # noqa: E402
from src.cli import main  # noqa: E402
from src.dashboard import seed_demo  # noqa: E402
from src.recorder import Recorder  # noqa: E402
from src.replay import ReplayToolClient  # noqa: E402
from src.store import TraceStore  # noqa: E402


def test_suite_kinds_record_and_replay(store):
    with Recorder(store, agent_id="suite") as rec:
        rec.breaker_decision({"budget": 100}, {"decision": "ALLOW"})
        rec.verification_result({"goal": "tests pass"}, {"passed": True})
    kinds = [e["kind"] for e in store.get_events(rec.run_id)]
    assert kinds == ["breaker_decision", "verification_result"]
    with ReplayToolClient(store, rec.run_id) as client:
        assert client.breaker_decision(
            {"budget": 100}, {"decision": "ALLOW"}) == {"decision": "ALLOW"}
        assert client.verification_result(
            {"goal": "tests pass"}, {"passed": True}) == {"passed": True}
    assert client.result().identical


def test_old_db_migrates_event_kinds(tmp_path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript("""
        CREATE TABLE runs (run_id TEXT PRIMARY KEY, agent_id TEXT NOT NULL,
            parent_run_id TEXT REFERENCES runs(run_id),
            fork_from_step INTEGER, status TEXT NOT NULL DEFAULT 'running',
            started_at TEXT NOT NULL, ended_at TEXT);
        CREATE TABLE events (event_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES runs(run_id),
            step_index INTEGER NOT NULL,
            kind TEXT NOT NULL CHECK(kind IN
                ('llm_call','tool_call','agentgate_verdict','clock')),
            payload_json TEXT NOT NULL, payload_sha256 TEXT NOT NULL,
            response_json TEXT, latency_ms REAL,
            recorded_timestamp TEXT NOT NULL,
            UNIQUE(run_id, step_index));
    """)
    conn.commit(); conn.close()
    store = TraceStore(db)
    with Recorder(store, agent_id="migrated") as rec:
        rec.breaker_decision({"x": 1}, {"decision": "TRIP"})
    assert store.get_events(rec.run_id)[0]["kind"] == "breaker_decision"
    # append-only triggers survive migration
    with pytest.raises(sqlite3.IntegrityError):
        conn = sqlite3.connect(db)
        conn.execute("DELETE FROM events")
        conn.commit()


def test_bundle_roundtrip_and_tamper(store, tmp_path):
    parent = seed_demo(store)
    bundle = tmp_path / "b.json"
    result = export_bundle(store, parent, bundle, include_children=True)
    assert result["runs"] == 3
    fresh = TraceStore(tmp_path / "fresh.db")
    imported = import_bundle(fresh, bundle)
    assert len(imported) == 3
    assert fresh.get_run(parent)["status"] == "completed"
    assert len(fresh.get_events(parent)) == 6
    # re-import conflicts, remap copies
    with pytest.raises(BundleError):
        import_bundle(fresh, bundle)
    assert len(import_bundle(fresh, bundle, remap_ids=True)) == 3
    # tamper: seal catches it, nothing imported
    data = json.loads(bundle.read_text())
    data["runs"][0]["events"][0]["payload_json"]["now"] = "evil"
    bundle.write_text(json.dumps(data))
    target = TraceStore(tmp_path / "target.db")
    with pytest.raises(BundleError):
        import_bundle(target, bundle)
    assert target.list_runs() == []


def test_cli(store, tmp_path, capsys):
    parent = seed_demo(store)
    db = str(store.db_path)
    assert main(["--db", db, "list"]) == 0
    assert "demo-agent" in capsys.readouterr().out
    assert main(["--db", db, "--json", "show", parent]) == 0
    assert json.loads(capsys.readouterr().out)["run"]["run_id"] == parent
    assert main(["--db", db, "show", "ghost"]) == 1
    bundle = str(tmp_path / "cli.json")
    assert main(["--db", db, "export", parent, bundle,
                 "--children"]) == 0
    capsys.readouterr()
    other = str(tmp_path / "other.db")
    assert main(["--db", other, "import", bundle]) == 0
    assert "imported" in capsys.readouterr().out
    assert main(["--db", other, "compare", parent, parent]) == 0
    assert "0 diverged" in capsys.readouterr().out


def test_import_atomic_and_export_no_overwrite(store, tmp_path):
    parent = seed_demo(store)
    bundle = tmp_path / "b.json"
    export_bundle(store, parent, bundle, include_children=True)
    with pytest.raises(BundleError):
        export_bundle(store, parent, bundle)  # exists, no force
    data = json.loads(bundle.read_text())
    fork = [r for r in data["runs"] if r["status"] == "diverged"][0]
    target = TraceStore(tmp_path / "t.db")
    target.create_run(agent_id="x", run_id=fork["run_id"])
    with pytest.raises(BundleError):
        import_bundle(target, bundle)
    assert len(target.list_runs(limit=10)) == 1  # nothing half-imported
