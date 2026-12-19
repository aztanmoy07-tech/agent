from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading
from typing import Any
import urllib.parse

from agent.audit import AuditLogger
from agent.config import Config
from agent.llm import LLMBackend
from agent.loop import run_task
from agent.memory import MemoryStore
from agent.orchestrator import SPECIALIZED_AGENTS
from agent.tools.device import get_system_info


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Universal AI Agent Dashboard</title>
  <style>
    :root {
      --bg: #0b1020; --card: #121a2e; --border: #23304f;
      --text: #e6ecff; --muted: #8fa1c7; --accent: #5b8cff; --ok: #34d399;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }
    header h1 { margin: 0; font-size: 18px; }
    .badge { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: #192642; color: var(--ok); border: 1px solid var(--border); }
    main { max-width: 1200px; margin: 20px auto; padding: 0 16px; display: grid; grid-template-columns: 1.3fr 1fr; gap: 16px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
    .card h2 { margin: 0 0 12px; font-size: 15px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    #chat-log { height: 340px; overflow-y: auto; background: #090d1a; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-family: ui-monospace, monospace; font-size: 13px; white-space: pre-wrap; }
    .row { display: flex; gap: 8px; margin-top: 10px; }
    input, select, button { font: inherit; border-radius: 8px; border: 1px solid var(--border); background: #0d1426; color: var(--text); padding: 8px 12px; }
    input { flex: 1; }
    button { background: var(--accent); border-color: var(--accent); color: #fff; cursor: pointer; font-weight: 600; }
    button.secondary { background: #1a2440; border-color: var(--border); }
    pre { margin: 0; font-family: ui-monospace, monospace; font-size: 12px; white-space: pre-wrap; color: #cbd5f5; }
    .list { max-height: 220px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; }
    .item { padding: 8px 10px; border-radius: 8px; background: #0d1426; border: 1px solid var(--border); font-size: 13px; }
    .item small { color: var(--muted); display: block; margin-top: 2px; }
    @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>Universal AI Agent — Control Centre</h1>
    <span class="badge" id="health-badge">Connecting...</span>
  </header>
  <main>
    <section class="card">
      <h2>Master Agent Chat</h2>
      <div id="chat-log">Ready. Ask the Master Agent to inspect, edit, test, research, or delegate.</div>
      <form class="row" id="chat-form">
        <input id="chat-input" placeholder="Ask the Universal Agent..." autocomplete="off" />
        <button type="submit">Send</button>
      </form>
    </section>

    <section class="card">
      <h2>System &amp; GPU Monitor</h2>
      <pre id="sys-info">Loading...</pre>
      <h2 style="margin-top:16px;">Specialized Agents</h2>
      <div class="list" id="agents-list"></div>
    </section>

    <section class="card">
      <h2>Memory Centre</h2>
      <form class="row" id="mem-form" style="margin-top:0; margin-bottom:10px;">
        <input id="mem-key" placeholder="Key" style="max-width:140px;" />
        <input id="mem-val" placeholder="Fact or preference..." />
        <select id="mem-scope">
          <option value="project">project</option>
          <option value="preferences">preferences</option>
          <option value="lessons">lessons</option>
          <option value="knowledge">knowledge</option>
        </select>
        <button type="submit">Save</button>
      </form>
      <div class="list" id="mem-list"></div>
    </section>

    <section class="card">
      <h2>Security Audit Log</h2>
      <div class="list" id="audit-list"></div>
    </section>
  </main>
  <script>
    async function refreshAll() {
      const status = await (await fetch('/api/status')).json();
      document.getElementById('health-badge').textContent = status.provider + ' · ' + status.model;
      document.getElementById('sys-info').textContent = status.system_info + '\\n' + status.health_message;
      document.getElementById('agents-list').innerHTML = status.agents.map(a =>
        `<div class="item"><strong>${a.role}</strong><small>${a.description}</small></div>`
      ).join('');

      const mems = await (await fetch('/api/memories')).json();
      document.getElementById('mem-list').innerHTML = mems.length ? mems.map(m =>
        `<div class="item"><strong>[${m.scope}] ${m.key}</strong>: ${m.content}</div>`
      ).join('') : '<div class="item"><small>No memories saved yet.</small></div>';

      const audits = await (await fetch('/api/audit')).json();
      document.getElementById('audit-list').innerHTML = audits.length ? audits.map(e =>
        `<div class="item"><strong>${e.action}</strong> (${e.risk} · ${e.status})<small>${e.timestamp}</small></div>`
      ).join('') : '<div class="item"><small>No audit events yet.</small></div>';
    }

    document.getElementById('chat-form').addEventListener('submit', async (ev) => {
      ev.preventDefault();
      const input = document.getElementById('chat-input');
      const task = input.value.trim();
      if (!task) return;
      input.value = '';
      const log = document.getElementById('chat-log');
      log.textContent += '\\n\\nyou> ' + task + '\\n';
      const resp = await fetch('/api/chat', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({task})
      });
      const data = await resp.json();
      log.textContent += (data.output || data.error || '') + '\\n';
      log.scrollTop = log.scrollHeight;
      refreshAll();
    });

    document.getElementById('mem-form').addEventListener('submit', async (ev) => {
      ev.preventDefault();
      const key = document.getElementById('mem-key').value.trim();
      const content = document.getElementById('mem-val').value.trim();
      const scope = document.getElementById('mem-scope').value;
      if (!key || !content) return;
      await fetch('/api/memories', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({key, content, scope})
      });
      document.getElementById('mem-key').value = '';
      document.getElementById('mem-val').value = '';
      refreshAll();
    });

    refreshAll();
  </script>
</body>
</html>
"""


def create_dashboard_server(
    backend: LLMBackend,
    config: Config,
    host: str = "127.0.0.1",
    port: int = 8765,
    auto_approve: bool = False,
) -> ThreadingHTTPServer:
    memory_store = MemoryStore(config.workspace / "agent_memory.db")
    audit_logger = AuditLogger(config.workspace / "agent_audit.jsonl")
    messages: list[dict[str, Any]] = []
    chat_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/status":
                ok, health_msg = backend.health_check()
                self._send_json(
                    {
                        "provider": config.provider,
                        "model": config.model,
                        "health_ok": ok,
                        "health_message": health_msg,
                        "system_info": get_system_info(config.workspace),
                        "agents": [
                            {
                                "role": p.role,
                                "description": p.description,
                                "tools": list(p.allowed_tools),
                            }
                            for p in SPECIALIZED_AGENTS.values()
                        ],
                    }
                )
                return

            if parsed.path == "/api/memories":
                qs = urllib.parse.parse_qs(parsed.query)
                query = (qs.get("q") or [""])[0]
                entries = [asdict(e) for e in memory_store.search(query=query)]
                self._send_json(entries)
                return

            if parsed.path == "/api/audit":
                self._send_json(audit_logger.recent(limit=40))
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/memories":
                try:
                    data = self._read_json()
                    entry = memory_store.save(
                        key=str(data.get("key", "")),
                        content=str(data.get("content", "")),
                        scope=str(data.get("scope", "project")),
                    )
                    self._send_json(asdict(entry), status=HTTPStatus.CREATED)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/chat":
                try:
                    data = self._read_json()
                    task = str(data.get("task", "")).strip()
                    if not task:
                        self._send_json({"error": "task is required"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    buf = io.StringIO()
                    with chat_lock:
                        run_task(
                            backend,
                            config,
                            messages,
                            task,
                            output=buf,
                            auto_approve=auto_approve,
                            memory_store=memory_store,
                            audit_logger=audit_logger,
                        )
                    self._send_json({"output": buf.getvalue().strip()})
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)
