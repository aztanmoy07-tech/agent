from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from agent.config import Config
from agent.mcp_server import handle_mcp_request, serve_mcp_stdio


class MCPServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temp.name)
        (self.workspace / "note.txt").write_text("mcp-ok", encoding="utf-8")
        self.config = Config(
            workspace=self.workspace,
            model="qwen2.5-coder:3b",
            max_steps=5,
            allow_secrets=False,
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_initialize_and_tools_list(self) -> None:
        init_resp = handle_mcp_request(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            self.config,
        )
        self.assertIsNotNone(init_resp)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "universal-ai-agent")

        # Notification returns None
        notif = handle_mcp_request(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            self.config,
        )
        self.assertIsNone(notif)

        tools_resp = handle_mcp_request(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            self.config,
        )
        names = [t["name"] for t in tools_resp["result"]["tools"]]
        self.assertIn("read_file", names)
        self.assertIn("write_spreadsheet", names)
        self.assertIn("write_word_doc", names)
        self.assertNotIn("delegate_task", names)

    def test_tools_call_reads_file_and_handles_unknown_method(self) -> None:
        call_resp = handle_mcp_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "read_file", "arguments": {"path": "note.txt"}},
            },
            self.config,
        )
        self.assertFalse(call_resp["result"]["isError"])
        self.assertEqual(call_resp["result"]["content"][0]["text"], "mcp-ok")

        err_resp = handle_mcp_request(
            {"jsonrpc": "2.0", "id": 4, "method": "unknown/method"},
            self.config,
        )
        self.assertEqual(err_resp["error"]["code"], -32601)

    def test_serve_mcp_stdio_roundtrip(self) -> None:
        stdin = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
        )
        stdout = io.StringIO()
        code = serve_mcp_stdio(self.config, stdin=stdin, stdout=stdout)
        self.assertEqual(code, 0)
        lines = [line for line in stdout.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["id"], 1)


if __name__ == "__main__":
    unittest.main()
