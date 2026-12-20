from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import urllib.request

from agent.audit import AuditLogger, classify_command_risk
from agent.config import Config
from agent.dashboard import _parse_run_output, create_dashboard_server
from agent.llm import LLMResponse, LocalGPUBackend, ToolCall
from agent.loop import TOOLS, _dispatch_tool
from agent.memory import MemoryStore
from agent.orchestrator import delegate_to_agent
from agent.tools.device import get_system_info
from agent.tools.web import web_fetch


class _FakeWebResponse:
    def __init__(self, body: bytes, content_type: str = "text/html") -> None:
        self._body = body
        self.headers = {"Content-Type": content_type}

    def __enter__(self) -> _FakeWebResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def read(self, _limit: int = -1) -> bytes:
        return self._body


class UniversalAgentTests(unittest.TestCase):
    def test_memory_store_save_search_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "mem.db")
            entry = store.save("framework", "Python + unittest", scope="project")
            self.assertEqual(entry.scope, "project")
            store.save("framework", "Python + pytest", scope="project")

            results = store.search("pytest", scope="project")
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].content, "Python + pytest")

            deleted = store.delete("framework", scope="project")
            self.assertEqual(deleted, 1)
            self.assertEqual(store.search("pytest"), [])

    def test_audit_logger_and_risk_classification(self) -> None:
        self.assertEqual(classify_command_risk("git status"), "low")
        self.assertEqual(classify_command_risk("python script.py"), "medium")
        self.assertEqual(classify_command_risk("pip install foo"), "high")

        with tempfile.TemporaryDirectory() as tmp:
            logger = AuditLogger(Path(tmp) / "audit.jsonl")
            logger.record("agent", "read_file", "ok", risk="low", details={"path": "a.py"})
            recent = logger.recent(limit=10)
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["action"], "read_file")

    def test_web_fetch_strips_html_and_blocks_localhost(self) -> None:
        with self.assertRaises(PermissionError):
            web_fetch("http://127.0.0.1:8080/secret")

        html = b"<html><script>bad()</script><body><h1>Hello</h1><p>World</p></body></html>"
        with patch("urllib.request.urlopen", return_value=_FakeWebResponse(html)):
            out = web_fetch("https://example.com/docs")
        self.assertIn("UNTRUSTED WEB CONTENT", out)
        self.assertIn("Hello", out)
        self.assertIn("World", out)
        self.assertNotIn("bad()", out)

    def test_system_info_returns_os_and_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            info = get_system_info(Path(tmp))
            self.assertIn("OS:", info)
            self.assertIn("Python:", info)

    def test_delegate_to_agent_enforces_tool_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            cfg = Config(workspace=workspace, model="qwen2.5-coder:3b", max_steps=5, allow_secrets=False)
            backend = LocalGPUBackend(base_url="http://127.0.0.1:11434/v1", model=cfg.model)

            # Security agent tries to call write_file (disallowed for security role)
            calls = [
                LLMResponse(
                    text="",
                    tool_calls=[ToolCall(id="c1", name="write_file", arguments={"path": "x.txt", "content": "1"})],
                ),
                LLMResponse(text="Blocked as expected.", tool_calls=[]),
            ]
            with patch.object(backend, "generate", side_effect=calls):
                result = delegate_to_agent(
                    backend=backend,
                    config=cfg,
                    role="security",
                    task="Audit workspace",
                    tools_catalog=TOOLS,
                    dispatch_fn=lambda n, a: _dispatch_tool(n, a, cfg),
                )
            self.assertEqual(result, "Blocked as expected.")
            self.assertFalse((workspace / "x.txt").exists())

    def test_dashboard_server_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace=Path(tmp), model="qwen2.5-coder:3b", max_steps=5, allow_secrets=False)
            backend = LocalGPUBackend(base_url="http://127.0.0.1:11434/v1", model=cfg.model)
            server = create_dashboard_server(backend, cfg, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.object(backend, "health_check", return_value=(True, "ok")):
                    status = json.loads(
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status").read().decode("utf-8")
                    )
                self.assertEqual(status["model"], "qwen2.5-coder:3b")
                self.assertTrue(len(status["agents"]) >= 5)

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/memories",
                    data=json.dumps({"key": "k1", "content": "v1", "scope": "project"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                created = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
                self.assertEqual(created["key"], "k1")

                mems = json.loads(
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/memories").read().decode("utf-8")
                )
                self.assertEqual(len(mems), 1)

                # Test /api/models and /api/model hot-switching
                with patch.object(backend, "list_models", return_value=["qwen2.5-coder:3b", "llama3.2:1b"]):
                    models_resp = json.loads(
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/api/models").read().decode("utf-8")
                    )
                self.assertIn("qwen2.5-coder:3b", models_resp["models"])

                switch_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/model",
                    data=json.dumps({"model": "llama3.2:1b"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                switched = json.loads(urllib.request.urlopen(switch_req).read().decode("utf-8"))
                self.assertEqual(switched["model"], "llama3.2:1b")

                # Test /api/memories/delete
                del_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/memories/delete",
                    data=json.dumps({"key": "k1", "scope": "project"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                deleted = json.loads(urllib.request.urlopen(del_req).read().decode("utf-8"))
                self.assertEqual(deleted["deleted"], 1)

                # Test /api/chat/clear
                clr_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/chat/clear",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                cleared = json.loads(urllib.request.urlopen(clr_req).read().decode("utf-8"))
                self.assertTrue(cleared["cleared"])

                # Test tool/reply parser
                tools, reply = _parse_run_output("[tool] system_info()\n\nagent> GPU is healthy.")
                self.assertEqual(tools, ["[tool] system_info()"])
                self.assertEqual(reply, "GPU is healthy.")
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
