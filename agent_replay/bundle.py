"""Portable trace bundles: export/import runs with tamper evidence.

A bundle is one JSON file carrying a run (optionally its ancestors
and fork children) plus every event, sealed with a SHA-256 over the
canonical bundle body. Import verifies the seal and every event's
payload hash before writing anything, so a tampered or truncated
bundle imports nothing. Bundles contain trace payloads — treat them
as sensitive, exactly like the trace DB.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from agent_replay.store import VALID_KINDS, VALID_STATUSES, TraceStore, hash_payload

__all__ = ["export_bundle", "import_bundle", "BundleError", "BUNDLE_FORMAT"]

BUNDLE_FORMAT = "agent-replay-bundle/1"
MAX_BUNDLE_BYTES = 50_000_000


class BundleError(ValueError):
    pass


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _collect(store: TraceStore, run_id: str, include_children: bool):
    run = store.get_run(run_id)
    if run is None:
        raise BundleError(f"run {run_id} not found")
    runs, seen = [], set()
    # Ancestors first so parent FKs resolve on import.
    chain, cursor = [], run
    while cursor is not None:
        chain.append(cursor)
        parent = cursor["parent_run_id"]
        cursor = store.get_run(parent) if parent else None
    for item in reversed(chain):
        if item["run_id"] not in seen:
            seen.add(item["run_id"])
            runs.append(item)
    if include_children:
        queue = [run_id]
        while queue:
            for child in store.list_children(queue.pop()):
                if child["run_id"] not in seen:
                    seen.add(child["run_id"])
                    runs.append(child)
                    queue.append(child["run_id"])
    return runs


def export_bundle(store: TraceStore, run_id: str, path: str | Path,
                  include_children: bool = False,
                  force: bool = False) -> dict:
    runs = _collect(store, run_id, include_children)
    body = {
        "format": BUNDLE_FORMAT,
        "runs": [{**run, "events": store.get_events(run["run_id"])}
                 for run in runs],
    }
    sealed = {**body, "sha256": hashlib.sha256(_canonical(body)).hexdigest()}
    target = Path(path).expanduser()
    if target.exists() and not force:
        raise BundleError(
            f"{target} already exists (use force to overwrite)")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(sealed, indent=2), encoding="utf-8")
    return {"path": str(target), "runs": len(runs),
            "events": sum(len(r["events"]) for r in body["runs"]),
            "sha256": sealed["sha256"]}


def _verify(bundle: Any) -> list[dict]:
    if not isinstance(bundle, dict) or bundle.get("format") != BUNDLE_FORMAT:
        raise BundleError("not an agent-replay bundle")
    seal = bundle.get("sha256")
    body = {"format": bundle["format"], "runs": bundle.get("runs")}
    if not isinstance(body["runs"], list) or not body["runs"]:
        raise BundleError("bundle has no runs")
    if hashlib.sha256(_canonical(body)).hexdigest() != seal:
        raise BundleError("bundle seal mismatch: file was modified")
    for run in body["runs"]:
        if run.get("status") not in VALID_STATUSES:
            raise BundleError(f"invalid run status {run.get('status')!r}")
        steps = set()
        for event in run.get("events", []):
            if event.get("kind") not in VALID_KINDS:
                raise BundleError(f"invalid event kind {event.get('kind')!r}")
            if event["step_index"] in steps:
                raise BundleError("duplicate step_index in bundle")
            steps.add(event["step_index"])
            if hash_payload(event["payload_json"]) != event["payload_sha256"]:
                raise BundleError(
                    f"payload hash mismatch at step {event['step_index']}")
    return body["runs"]


def import_bundle(store: TraceStore, path: str | Path,
                  remap_ids: bool = False) -> list[str]:
    source = Path(path).expanduser()
    if source.stat().st_size > MAX_BUNDLE_BYTES:
        raise BundleError("bundle exceeds 50 MB import cap")
    try:
        bundle = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise BundleError(f"bundle is not valid JSON: {exc}") from exc
    runs = _verify(bundle)  # nothing written before this passes
    # Precheck everything so a conflict cannot half-import a bundle.
    ids = [r["run_id"] for r in runs]
    if len(set(ids)) != len(ids):
        raise BundleError("bundle contains duplicate run ids")
    known = set(ids)
    for run in runs:
        parent = run["parent_run_id"]
        if parent is not None and parent not in known \
                and store.get_run(parent) is None:
            raise BundleError(f"parent run {parent} missing")
        if not remap_ids and store.get_run(run["run_id"]) is not None:
            raise BundleError(
                f"run {run['run_id']} already exists "
                f"(use remap to import a copy)")
    id_map: dict[str, str] = {}
    imported: list[str] = []
    for run in runs:
        parent = run["parent_run_id"]
        if parent is not None:
            parent = id_map.get(parent, parent)
            if store.get_run(parent) is None:
                raise BundleError(f"parent run {parent} missing")
        existing = store.get_run(run["run_id"])
        if existing is not None and not remap_ids:
            raise BundleError(
                f"run {run['run_id']} already exists "
                f"(use remap to import a copy)")
        new_id = store.create_run(
            agent_id=run["agent_id"], parent_run_id=parent,
            fork_from_step=run["fork_from_step"],
            run_id=None if remap_ids else run["run_id"])
        id_map[run["run_id"]] = new_id
        for event in sorted(run["events"], key=lambda e: e["step_index"]):
            store.append_event(
                new_id, event["step_index"], event["kind"],
                event["payload_json"], response=event["response_json"],
                latency_ms=event["latency_ms"],
                recorded_timestamp=event["recorded_timestamp"])
        if run["status"] != "running":
            store.finish_run(new_id, status=run["status"])
        imported.append(new_id)
    return imported
