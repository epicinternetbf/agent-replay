"""Isolated temp-DB fixtures for agent-replay tests.

Every test gets its own throwaway SQLite file under pytest's
``tmp_path``, and ``AGENTREPLAY_TRACE_DB`` is pointed at it via
``monkeypatch`` -- so the suite can never touch the real
``data/traces.db``, no matter how it is invoked:

    python -m pytest -q
"""
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Make `from src.store import ...` work from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Belt and braces: even code that constructs TraceStore() outside the
# fixtures below (e.g. at import time) lands in a temp directory,
# never in data/traces.db. Fixtures override this per test.
os.environ.setdefault(
    "AGENTREPLAY_TRACE_DB",
    os.path.join(tempfile.mkdtemp(prefix="agentreplay-test-"), "traces.db"),
)

from src.store import TraceStore  # noqa: E402


@pytest.fixture()
def trace_db_path(tmp_path, monkeypatch):
    """Path to this test's isolated trace DB, wired into the env var."""
    path = tmp_path / "traces.db"
    monkeypatch.setenv("AGENTREPLAY_TRACE_DB", str(path))
    return path


@pytest.fixture()
def store(trace_db_path):
    """A TraceStore on the isolated temp DB.

    Constructed with no argument on purpose: this proves the
    AGENTREPLAY_TRACE_DB env var (set by ``trace_db_path``) is what
    selects the database file.
    """
    return TraceStore()


@pytest.fixture()
def run_id(store):
    """A fresh run (agent_id='test-agent') in the isolated store."""
    return store.create_run(agent_id="test-agent")
