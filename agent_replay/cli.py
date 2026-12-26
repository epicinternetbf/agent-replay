"""Command-line interface for agent-replay (Milestone 4).

    python -m src.cli list [--limit N] [--agent ID]
    python -m src.cli show RUN_ID
    python -m src.cli compare RUN_A RUN_B
    python -m src.cli export RUN_ID bundle.json [--children]
    python -m src.cli import bundle.json [--remap]
    python -m src.cli dashboard [--demo] [--port N]

Global ``--db PATH`` selects the trace DB (default:
AGENTREPLAY_TRACE_DB or data/traces.db). Add ``--json`` to list /
show / compare for machine-readable output.
"""
from __future__ import annotations

import argparse
import json
import sys

from agent_replay.bundle import BundleError, export_bundle, import_bundle
from agent_replay.replay import ReplayError, compare_runs
from agent_replay.store import TraceStore


def _print(obj, as_json: bool, text: str) -> None:
    print(json.dumps(obj, indent=2) if as_json else text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-replay")
    parser.add_argument("--db", default=None)
    parser.add_argument("--json", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--agent", default=None)

    p = sub.add_parser("show")
    p.add_argument("run_id")

    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")

    p = sub.add_parser("export")
    p.add_argument("run_id")
    p.add_argument("path")
    p.add_argument("--children", action="store_true")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("import")
    p.add_argument("path")
    p.add_argument("--remap", action="store_true",
                   help="import as copies with fresh run IDs")

    p = sub.add_parser("cost")
    p.add_argument("run_id")
    p.add_argument("--price-prompt", type=float, default=0.0,
                   help="USD per 1k prompt tokens")
    p.add_argument("--price-completion", type=float, default=0.0,
                   help="USD per 1k completion tokens")

    p = sub.add_parser("dashboard")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")

    args = parser.parse_args(argv)
    store = TraceStore(args.db)
    try:
        if args.command == "list":
            runs = store.list_runs(limit=args.limit, agent_id=args.agent)
            text = "\n".join(
                f"{r['run_id'][:8]}  {r['status']:<10} {r['agent_id']}  "
                f"{r['started_at']}"
                + (f"  fork of {r['parent_run_id'][:8]} "
                   f"@ {r['fork_from_step']}" if r["parent_run_id"] else "")
                for r in runs) or "(no runs)"
            _print({"runs": runs}, args.json, text)
        elif args.command == "show":
            run = store.get_run(args.run_id)
            if run is None:
                print(f"error: run {args.run_id} not found", file=sys.stderr)
                return 1
            events = store.get_events(args.run_id)
            lines = [f"{run['run_id']}  {run['agent_id']}  {run['status']}"]
            lines += [
                f"  step {e['step_index']:<3} {e['kind']:<20} "
                f"{e['payload_sha256'][:12]}"
                for e in events]
            _print({"run": run, "events": events,
                    "children": store.list_children(args.run_id)},
                   args.json, "\n".join(lines))
        elif args.command == "compare":
            rows = compare_runs(store, args.a, args.b)
            diverged = [r for r in rows if not r["match"]]
            text = "\n".join(
                [f"{len(rows) - len(diverged)} matched, "
                 f"{len(diverged)} diverged"
                 + (f", first at step {diverged[0]['step_index']}"
                    if diverged else "")]
                + [f"  step {r['step_index']:<3} "
                   f"{'same' if r['match'] else 'DIFF'}  "
                   f"{r['original_kind']} -> {r['replay_kind']}"
                   for r in rows])
            _print({"rows": rows}, args.json, text)
        elif args.command == "export":
            result = export_bundle(store, args.run_id, args.path,
                                   include_children=args.children, force=args.force)
            _print(result, args.json,
                   f"exported {result['runs']} run(s), "
                   f"{result['events']} events -> {result['path']}\n"
                   f"sha256 {result['sha256']}\n"
                   f"warning: bundle contains trace payloads; "
                   f"treat it as sensitive")
        elif args.command == "import":
            ids = import_bundle(store, args.path, remap_ids=args.remap)
            _print({"imported": ids}, args.json,
                   "imported: " + ", ".join(i[:8] for i in ids))
        elif args.command == "cost":
            from agent_replay.cost import run_cost
            result = run_cost(store, args.run_id, args.price_prompt,
                              args.price_completion)
            t = result["totals"]
            _print(result, args.json,
                   f"{t['total_tokens']} tokens "
                   f"({t['prompt_tokens']} prompt + "
                   f"{t['completion_tokens']} completion) across "
                   f"{t['llm_steps']} LLM steps, "
                   f"${t['cost_usd']:.6f}"
                   + (f", {t['llm_steps_without_usage']} steps "
                      f"without usage data"
                      if t["llm_steps_without_usage"] else ""))
        elif args.command == "dashboard":
            from agent_replay.dashboard import seed_demo, serve
            if args.demo:
                seed_demo(store)
            serve(store, args.host, args.port)
    except (BundleError, ReplayError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
