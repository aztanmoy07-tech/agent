from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import urllib.request

from agent.config import Config
from agent.dashboard import create_dashboard_server
from agent.llm import LLMResponse, LocalGPUBackend
from agent.main import _handle_slash_command
from agent.sessions import SessionStore


class SessionStoreAndPersistenceTests(unittest.TestCase):
    def test_session_store_crud_and_cli_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            store = SessionStore(workspace / "agent_sessions.db")
            created = store.create_session(title="Build calc app", model="qwen2.5-coder:3b")
            store.append_display_message(
                created.id,
                role="user",
                display_text="Create calc.py",
                model="qwen2.5-coder:3b",
            )
            store.append_display_message(
                created.id,
                role="assistant",
                display_text="Done creating calc.py.",
                tools=["[tool] write_file(path='calc.py')"],
                elapsed_ms=1200,
                model="qwen2.5-coder:3b",
            )

            sessions = store.list_sessions()
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0].message_count, 2)

            loaded = store.get_session(created.id)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["messages"][1]["tools"], ["[tool] write_file(path='calc.py')"])

            # Verify CLI /history and /load
            cfg = Config(workspace=workspace, model="qwen2.5-coder:3b", max_steps=5, allow_secrets=False)
            backend = LocalGPUBackend(base_url="http://127.0.0.1:11434/v1", model=cfg.model)
            messages: list[dict] = []
            session_state: dict[str, str | None] = {"id": None}

            handled, cfg, backend = _handle_slash_command(
                f"/load {created.id}", cfg, backend, messages,
                session_store=store, session_state=session_state,
            )
            self.assertTrue(handled)
            self.assertEqual(session_state["id"], created.id)
            self.assertEqual(len(messages), 2)

            self.assertEqual(store.delete_session(created.id), 1)
            self.assertIsNone(store.get_session(created.id))

    def test_dashboard_persists_chat_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(workspace=Path(tmp), model="qwen2.5-coder:3b", max_steps=5, allow_secrets=False)
            backend = LocalGPUBackend(base_url="http://127.0.0.1:11434/v1", model=cfg.model)
            server = create_dashboard_server(backend, cfg, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                fake_reply = LLMResponse(text="Stored reply!", tool_calls=[])
                def fake_gen(system, messages, tools, on_text_chunk=None):
                    if on_text_chunk:
                        on_text_chunk(fake_reply.text)
                    return fake_reply

                with patch.object(backend, "generate", side_effect=fake_gen):
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/chat",
                        data=json.dumps({"task": "Hello persistent chat"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    chat_resp = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))

                sid = chat_resp["session_id"]
                self.assertTrue(bool(sid))
                self.assertIn("Stored reply!", chat_resp["reply"])

                sessions = json.loads(
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/sessions").read().decode("utf-8")
                )
                self.assertEqual(len(sessions), 1)
                self.assertEqual(sessions[0]["id"], sid)

                loaded = json.loads(
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/sessions/{sid}").read().decode("utf-8")
                )
                self.assertEqual(len(loaded["messages"]), 2)

                del_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/sessions/delete",
                    data=json.dumps({"id": sid}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                deleted = json.loads(urllib.request.urlopen(del_req).read().decode("utf-8"))
                self.assertEqual(deleted["deleted"], 1)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
