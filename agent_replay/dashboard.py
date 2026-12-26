"""Local web dashboard for agent-replay (Milestone 3).

Read-only inspection of runs, forks, timelines, and side-by-side
comparisons over the trace store. Standard library only
(``http.server``), zero dependencies, binds to 127.0.0.1 by default.

    python -m src.dashboard                 # http://127.0.0.1:8765
    python -m src.dashboard --demo          # seed sample runs first
    python -m src.dashboard --port 9000 --db data/traces.db

Security posture (traces are sensitive):
  * Loopback bind by default; ``--host`` is an explicit opt-in.
  * Host-header allowlist (localhost / 127.0.0.1 / [::1]) to blunt
    DNS-rebinding against the local server.
  * Read-only: only GET/HEAD; every other method is 405. There is no
    endpoint that writes, deletes, or replays.
  * The page renders all trace data via ``textContent`` (never
    ``innerHTML``), so a payload containing ``<script nonce="__NONCE__">`` is inert.
  * CSP ``default-src 'self'``, ``X-Content-Type-Options: nosniff``,
    ``X-Frame-Options: DENY``, ``Referrer-Policy: no-referrer``.

API:
    GET /api/health
    GET /api/runs?limit=50&agent_id=...
    GET /api/runs/<run_id>            run + events + children
    GET /api/compare?a=<run>&b=<run>  side-by-side rows + summary
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from agent_replay.replay import ReplayError, compare_runs
from agent_replay.store import TraceStore

__all__ = ["make_server", "serve", "seed_demo", "main", "DEFAULT_PORT"]

DEFAULT_PORT = 8765
_ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}

_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>agent-replay dashboard</title>
<style nonce="__NONCE__">
 body{font-family:system-ui,sans-serif;margin:0;background:#0f1115;color:#e6e6e6}
 header{padding:14px 20px;background:#171a21;border-bottom:1px solid #2a2f3a;
        display:flex;gap:16px;align-items:baseline;flex-wrap:wrap}
 h1{font-size:18px;margin:0} .sub{color:#9aa3b2;font-size:13px}
 main{display:grid;grid-template-columns:380px 1fr;gap:0;min-height:90vh}
 #runs{border-right:1px solid #2a2f3a;padding:12px;overflow:auto}
 #detail{padding:16px 20px;overflow:auto}
 .run{padding:10px;border:1px solid #2a2f3a;border-radius:8px;margin-bottom:8px;
      cursor:pointer;background:#171a21}
 .run:hover{border-color:#4a5568} .run.sel{border-color:#7aa2f7}
 .badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:11px;
        background:#2a2f3a;margin-left:6px}
 .completed{background:#14532d}.failed{background:#7f1d1d}
 .diverged{background:#713f12}.running{background:#1e3a5f}
 .meta{color:#9aa3b2;font-size:12px;margin-top:4px;word-break:break-all}
 table{border-collapse:collapse;width:100%;font-size:13px}
 td,th{border-bottom:1px solid #2a2f3a;padding:6px 8px;text-align:left;
       vertical-align:top}
 pre{background:#171a21;border:1px solid #2a2f3a;border-radius:8px;padding:10px;
     overflow:auto;font-size:12px;max-height:300px}
 .diff{background:#3a2a12}.same{color:#9aa3b2}
 button,select{background:#232833;color:#e6e6e6;border:1px solid #4a5568;
   border-radius:6px;padding:6px 10px}
 @media(max-width:800px){main{grid-template-columns:1fr}}
</style></head><body>
<header><h1>agent-replay</h1><span class="sub">runs, forks &amp; divergences
 (read-only, local)</span><span class="sub" id="health"></span></header>
<main>
 <section id="runs"><h3>Runs</h3><div id="runlist"></div></section>
 <section id="detail">
  <h3 id="dtitle">Select a run</h3>
  <div id="dmeta" class="meta"></div>
  <div style="margin:12px 0;display:flex;gap:8px;flex-wrap:wrap">
    <select id="cmpA"></select><select id="cmpB"></select>
    <button id="cmpBtn">Compare side by side</button>
  </div>
  <div id="compare"></div>
  <h4>Timeline</h4><div id="timeline"></div>
 </section>
</main>
<script nonce="__NONCE__">
"use strict";
const el=(tag,text,cls)=>{const e=document.createElement(tag);
  if(text!==undefined)e.textContent=text; if(cls)e.className=cls; return e;};
const pretty=v=>JSON.stringify(v,null,2);
let runs=[];
async function getJSON(url){const r=await fetch(url);
  if(!r.ok)throw new Error(url+" -> "+r.status); return r.json();}
async function loadRuns(){
  const data=await getJSON("/api/runs?limit=100"); runs=data.runs;
  const list=document.getElementById("runlist"); list.replaceChildren();
  const a=document.getElementById("cmpA"),b=document.getElementById("cmpB");
  a.replaceChildren(); b.replaceChildren();
  for(const run of runs){
    const d=el("div",undefined,"run"); d.dataset.id=run.run_id;
    const head=el("div"); head.append(el("strong",run.agent_id));
    head.append(el("span",run.status,"badge "+run.status)); d.append(head);
    d.append(el("div",run.run_id.slice(0,8)+" · "+run.started_at+
      (run.parent_run_id?" · fork of "+run.parent_run_id.slice(0,8)+
       " @ step "+run.fork_from_step:""),"meta"));
    d.onclick=()=>loadRun(run.run_id); list.append(d);
    for(const sel of [a,b]){const o=el("option",
      run.agent_id+" "+run.run_id.slice(0,8)+" ("+run.status+")");
      o.value=run.run_id; sel.append(o);}
  }
  if(runs.length>1)b.selectedIndex=1;
  document.getElementById("health").textContent=runs.length+" runs";
}
async function loadRun(id){
  document.querySelectorAll(".run").forEach(r=>
    r.classList.toggle("sel",r.dataset.id===id));
  const data=await getJSON("/api/runs/"+encodeURIComponent(id));
  document.getElementById("dtitle").textContent=
    data.run.agent_id+" — "+data.run.status;
  document.getElementById("dmeta").textContent=
    data.run.run_id+" · started "+data.run.started_at+
    (data.run.parent_run_id?" · fork of "+data.run.parent_run_id+
     " @ step "+data.run.fork_from_step:"")+
    " · children: "+data.children.length;
  const tl=document.getElementById("timeline"); tl.replaceChildren();
  const table=el("table"); const hr=el("tr");
  for(const h of ["step","kind","hash","latency","payload / response"])
    hr.append(el("th",h));
  table.append(hr);
  for(const e of data.events){
    const tr=el("tr");
    tr.append(el("td",String(e.step_index)),el("td",e.kind),
      el("td",e.payload_sha256.slice(0,12)),
      el("td",e.latency_ms===null?"—":e.latency_ms.toFixed(2)+" ms"));
    const cell=el("td");
    cell.append(el("pre",pretty(e.payload_json)));
    if(e.response_json!==null)cell.append(el("pre",pretty(e.response_json)));
    tr.append(cell); table.append(tr);
  }
  tl.append(table);
}
async function compare(){
  const a=document.getElementById("cmpA").value,
        b=document.getElementById("cmpB").value;
  const data=await getJSON("/api/compare?a="+encodeURIComponent(a)+
                           "&b="+encodeURIComponent(b));
  const box=document.getElementById("compare"); box.replaceChildren();
  box.append(el("p",data.summary.matched+" matched, "+
    data.summary.diverged+" diverged"+
    (data.summary.first_divergence_step===null?"":
     ", first divergence at step "+data.summary.first_divergence_step)));
  const table=el("table"); const hr=el("tr");
  for(const h of ["step","match","original","replay"])hr.append(el("th",h));
  table.append(hr);
  for(const row of data.rows){
    const tr=el("tr",undefined,row.match?"same":"diff");
    tr.append(el("td",String(row.step_index)),
      el("td",row.match?"same":"DIFF"),
      el("td",(row.original_kind||"—")+" "+
        (row.original_hash?row.original_hash.slice(0,12):"")),
      el("td",(row.replay_kind||"—")+" "+
        (row.replay_hash?row.replay_hash.slice(0,12):"")));
    table.append(tr);
  }
  box.append(table);
}
document.getElementById("cmpBtn").onclick=compare;
loadRuns().then(()=>{if(runs.length)loadRun(runs[0].run_id);});
</script></body></html>
"""


def _run_summary(store: TraceStore, run: dict) -> dict:
    return run


def make_handler(store: TraceStore):
    nonce = secrets.token_urlsafe(16)
    page = _PAGE.replace("__NONCE__", nonce).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        server_version = "agent-replay-dashboard"
        protocol_version = "HTTP/1.1"
        timeout = 30  # drop slow/stalled local connections

        def log_message(self, *args):  # keep stdout clean
            pass

        # -- helpers ------------------------------------------------------
        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host.lower() in _ALLOWED_HOSTS

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Security-Policy",
                             f"default-src 'self'; style-src 'nonce-{nonce}'; "
                             f"script-src 'nonce-{nonce}'")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, payload: Any) -> None:
            self._send(code, json.dumps(payload).encode("utf-8"),
                       "application/json")

        def _error(self, code: int, message: str) -> None:
            self._json(code, {"error": message})

        # -- routing --------------------------------------------------------
        def do_GET(self):
            if not self._host_ok():
                return self._error(403, "host not allowed")
            parsed = urlparse(self.path)
            path, query = parsed.path, parse_qs(parsed.query)
            try:
                if path == "/":
                    return self._send(200, page,
                                      "text/html; charset=utf-8")
                if path == "/api/health":
                    return self._json(200, {"ok": True,
                                            "service": "agent-replay"})
                if path == "/api/runs":
                    return self._runs(query)
                if path.startswith("/api/runs/"):
                    return self._run_detail(unquote(path[len("/api/runs/"):]), query)
                if path == "/api/compare":
                    return self._compare(query)
                return self._error(404, "not found")
            except (ValueError, ReplayError) as exc:
                return self._error(400, str(exc))
            except BrokenPipeError:
                pass

        do_HEAD = do_GET

        def _reject(self):
            self._error(405, "dashboard is read-only")

        do_POST = do_PUT = do_PATCH = do_DELETE = _reject

        def _runs(self, query):
            try:
                limit = int(query.get("limit", ["50"])[0])
            except ValueError:
                return self._error(400, "limit must be an integer")
            if limit < 0 or limit > 500:
                return self._error(400, "limit must be between 0 and 500")
            try:
                offset = int(query.get("offset", ["0"])[0])
            except ValueError:
                return self._error(400, "offset must be an integer")
            if offset < 0:
                return self._error(400, "offset must be >= 0")
            agent_id = query.get("agent_id", [None])[0]
            runs = store.list_runs(limit=limit, agent_id=agent_id,
                                   offset=offset)
            return self._json(200, {"runs": [_run_summary(store, r)
                                             for r in runs]})

        def _run_detail(self, run_id: str, query=None):
            if not run_id or "/" in run_id:
                return self._error(404, "run not found")
            run = store.get_run(run_id)
            if run is None:
                return self._error(404, "run not found")
            try:
                event_limit = int((query or {}).get(
                    "event_limit", ["1000"])[0])
            except ValueError:
                return self._error(400, "event_limit must be an integer")
            if event_limit < 0 or event_limit > 10000:
                return self._error(
                    400, "event_limit must be between 0 and 10000")
            events = store.get_events(run_id)
            return self._json(200, {
                "run": run,
                "events": events[:event_limit],
                "events_total": len(events),
                "events_truncated": len(events) > event_limit,
                "children": store.list_children(run_id),
            })

        def _compare(self, query):
            a = query.get("a", [None])[0]
            b = query.get("b", [None])[0]
            if not a or not b:
                return self._error(400, "query params a and b are required")
            rows = compare_runs(store, a, b)  # ReplayError -> 400
            diverged = [r for r in rows if not r["match"]]
            return self._json(200, {
                "a": a, "b": b, "rows": rows,
                "summary": {
                    "steps": len(rows),
                    "matched": len(rows) - len(diverged),
                    "diverged": len(diverged),
                    "first_divergence_step": (
                        diverged[0]["step_index"] if diverged else None),
                },
            })

    return Handler


def make_server(store: TraceStore, host: str = "127.0.0.1",
                port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(store))


def seed_demo(store: TraceStore) -> str:
    """Record a sample run + identical replay + diverged fork.

    Idempotent: if demo runs already exist, returns the existing
    parent instead of seeding duplicates on every start.
    """
    existing = store.list_runs(limit=1, agent_id="demo-agent")
    if existing:
        roots = [r for r in store.list_runs(limit=500, agent_id="demo-agent")
                 if r["parent_run_id"] is None]
        return roots[0]["run_id"] if roots else existing[0]["run_id"]
    from agent_replay.recorder import Recorder
    from agent_replay.replay import ReplayToolClient

    def agent(client, prompt="Summarize the users table"):
        client.clock()
        client.llm_call({"model": "demo-model", "prompt": prompt},
                        lambda: {"text": "plan"})
        client.agentgate_verdict(
            {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
            {"verdict": "ALLOW", "rule_id": "allow-select"})
        client.tool_call("run_sql", {"sql": "SELECT * FROM users"},
                         lambda: {"row_count": 2})
        client.llm_call({"model": "demo-model", "prompt": "Write summary"},
                        lambda: {"text": "2 users found"})
        client.clock()

    with Recorder(store, agent_id="demo-agent") as rec:
        agent(rec)
    with ReplayToolClient(store, rec.run_id) as client:
        agent(client)
    fork = ReplayToolClient(
        store, rec.run_id, fork_from_step=1,
        prompt_overrides={1: {"model": "demo-model",
                              "prompt": "Summarize the ORDERS table"}})
    with fork:
        fork.llm_call({"model": "demo-model",
                       "prompt": "Summarize the users table"},
                      lambda: {"text": "new plan"})
        fork.agentgate_verdict(
            {"tool": "run_sql", "args": {"sql": "SELECT * FROM users"}},
            {"verdict": "ALLOW", "rule_id": "allow-select"})
        fork.tool_call("run_sql", {"sql": "SELECT * FROM users"},
                       lambda: {"row_count": 2})
        fork.llm_call({"model": "demo-model", "prompt": "Write summary"},
                      lambda: {"text": "2 users found"})
        fork.clock()
    return rec.run_id


def serve(store: TraceStore, host: str = "127.0.0.1",
          port: int = DEFAULT_PORT) -> None:
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(f"WARNING: binding {host} exposes trace payloads to the "
              f"network with NO authentication. Anyone who can reach "
              f"this port can read every recorded run.",
              file=sys.stderr)
    server = make_server(store, host, port)
    print(f"agent-replay dashboard: http://{host}:{server.server_address[1]}"
          f"  (db: {store.db_path}, read-only, Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="agent-replay-dashboard",
        description="Local read-only dashboard for agent-replay traces")
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind host (default 127.0.0.1; traces are "
                             "sensitive, think before widening)")
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get(
                            "AGENTREPLAY_DASHBOARD_PORT", DEFAULT_PORT)))
    parser.add_argument("--db", default=None,
                        help="trace DB path (default: AGENTREPLAY_TRACE_DB "
                             "or data/traces.db)")
    parser.add_argument("--demo", action="store_true",
                        help="seed sample runs (record/replay/fork) first")
    args = parser.parse_args(argv)
    store = TraceStore(args.db)
    if args.demo:
        seed_demo(store)
    try:
        serve(store, args.host, args.port)
    except OSError as exc:
        print(f"error: cannot bind {args.host}:{args.port} ({exc}). "
              f"Is the dashboard already running? Try --port 8766.",
              file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
