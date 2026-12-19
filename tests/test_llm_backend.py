from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.config import Config, load_config
from agent.llm import LLMResponse, LocalGPUBackend, ToolCall
from agent.loop import run_task, trim_messages_for_context
from agent.main import _handle_slash_command


class _FakeHTTPResponse:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def __iter__(self):
        return iter(self._lines)

    def read(self) -> bytes:
        return b"".join(self._lines)


class ConfigAndGPUBackendTests(unittest.TestCase):
    def test_load_config_local_gpu_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            toml_path = root / "agent.toml"
            toml_path.write_text(
                f"""
[agent]
workspace = "{root.as_posix()}"
provider = "local_gpu"
base_url = "http://127.0.0.1:11434/v1/"
model = "qwen2.5-coder:3b"
max_steps = 15
context_window = 4096
temperature = 0.1
stream = true
allow_secrets = false
""",
                encoding="utf-8",
            )
            cfg = load_config(toml_path)
            self.assertEqual(cfg.provider, "local_gpu")
            self.assertEqual(cfg.base_url, "http://127.0.0.1:11434/v1")
            self.assertEqual(cfg.model, "qwen2.5-coder:3b")
            self.assertEqual(cfg.context_window, 4096)
            self.assertTrue(cfg.stream)

    def test_load_config_rejects_invalid_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            toml_path = root / "agent.toml"
            toml_path.write_text(
                f"""
[agent]
workspace = "{root.as_posix()}"
provider = "unknown"
model = "qwen2.5-coder:3b"
""",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_config(toml_path)

    def test_streaming_sse_parses_text_and_tool_call(self) -> None:
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"Checking "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"files."}}]}\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}\n',
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"hello.txt\\"}"}}]}}]}\n',
            b"data: [DONE]\n",
        ]
        backend = LocalGPUBackend(
            base_url="http://127.0.0.1:11434/v1",
            model="qwen2.5-coder:3b",
            stream=True,
        )
        chunks: list[str] = []

        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(sse_lines),
        ):
            resp = backend.generate(
                system="sys",
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"name": "read_file", "description": "Read", "input_schema": {}}],
                on_text_chunk=chunks.append,
            )

        self.assertEqual("".join(chunks), "Checking files.")
        self.assertEqual(resp.text, "Checking files.")
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].id, "call_1")
        self.assertEqual(resp.tool_calls[0].name, "read_file")
        self.assertEqual(resp.tool_calls[0].arguments, {"path": "hello.txt"})

    def test_health_check_detects_available_and_missing_model(self) -> None:
        backend = LocalGPUBackend(
            base_url="http://127.0.0.1:11434/v1",
            model="qwen2.5-coder:3b",
        )
        payload_ok = json.dumps({"data": [{"id": "qwen2.5-coder:3b"}]}).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse([payload_ok])):
            ok, msg = backend.health_check()
            self.assertTrue(ok)
            self.assertIn("ready", msg)

        payload_missing = json.dumps({"data": [{"id": "llama3.2:1b"}]}).encode("utf-8")
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse([payload_missing]),
        ):
            ok, msg = backend.health_check()
            self.assertFalse(ok)
            self.assertIn("not found", msg)

    def test_run_task_executes_tool_loop_with_local_gpu_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / "note.txt").write_text("gpu-ready", encoding="utf-8")
            cfg = Config(
                workspace=workspace,
                model="qwen2.5-coder:3b",
                max_steps=5,
                allow_secrets=False,
                provider="local_gpu",
            )
            backend = LocalGPUBackend(
                base_url="http://127.0.0.1:11434/v1",
                model="qwen2.5-coder:3b",
            )

            step1 = LLMResponse(
                text="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="read_file",
                        arguments={"path": "note.txt"},
                    )
                ],
            )
            step2 = LLMResponse(text="The file contains gpu-ready.", tool_calls=[])

            def fake_generate(system, messages, tools, on_text_chunk=None):
                if len(messages) == 1:
                    return step1
                if on_text_chunk:
                    on_text_chunk(step2.text)
                return step2

            output = io.StringIO()
            messages: list[dict] = []
            with patch.object(backend, "generate", side_effect=fake_generate):
                run_task(backend, cfg, messages, "Read note.txt", output=output)

            self.assertIn("agent> The file contains gpu-ready.", output.getvalue())
            self.assertEqual(messages[-2]["role"], "tool")
            self.assertEqual(messages[-2]["content"], "gpu-ready")

    def test_text_fallback_parses_json_tool_call_from_small_model(self) -> None:
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"{\\"name\\": \\"list_dir\\", \\"arguments\\": {\\"path\\": \\".\\"}}"}}]}\n',
            b"data: [DONE]\n",
        ]
        backend = LocalGPUBackend(
            base_url="http://127.0.0.1:11434/v1",
            model="qwen2.5-coder:3b",
            stream=True,
        )
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(sse_lines),
        ):
            resp = backend.generate(
                system="sys",
                messages=[{"role": "user", "content": "list"}],
                tools=[{"name": "list_dir", "description": "List", "input_schema": {}}],
            )
        self.assertEqual(resp.text, "")
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].name, "list_dir")
        self.assertEqual(resp.tool_calls[0].arguments, {"path": "."})

    def test_run_task_hides_raw_tool_json_echo_when_streaming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / "hello.txt").write_text("hi", encoding="utf-8")
            cfg = Config(
                workspace=workspace,
                model="qwen2.5-coder:3b",
                max_steps=5,
                allow_secrets=False,
                provider="local_gpu",
            )
            backend = LocalGPUBackend(
                base_url="http://127.0.0.1:11434/v1",
                model="qwen2.5-coder:3b",
            )

            call_count = 0

            def fake_generate(system, messages, tools, on_text_chunk=None):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    if on_text_chunk:
                        on_text_chunk('{"name": "read_file", ')
                        on_text_chunk('"arguments": {"path": "hello.txt"}}')
                    return LLMResponse(
                        text="",
                        tool_calls=[
                            ToolCall(
                                id="call_text_0",
                                name="read_file",
                                arguments={"path": "hello.txt"},
                            )
                        ],
                    )
                if on_text_chunk:
                    on_text_chunk("The file says hi.")
                return LLMResponse(text="The file says hi.", tool_calls=[])

            output = io.StringIO()
            messages: list[dict] = []
            with patch.object(backend, "generate", side_effect=fake_generate):
                run_task(backend, cfg, messages, "Read hello.txt", output=output)

            rendered = output.getvalue()
            self.assertNotIn('"name": "read_file"', rendered)
            self.assertIn("agent> The file says hi.", rendered)

    def test_trim_messages_for_context_drops_oldest_turns(self) -> None:
        big = "x" * 1200
        messages = [
            {"role": "user", "content": f"old-1 {big}"},
            {"role": "assistant", "content": f"old-2 {big}"},
            {"role": "user", "content": "latest task"},
            {"role": "assistant", "content": "latest reply"},
        ]
        trimmed = trim_messages_for_context(messages, context_window=512)
        self.assertLess(len(trimmed), len(messages))
        self.assertEqual(trimmed[-1]["content"], "latest reply")
        self.assertEqual(trimmed[-2]["content"], "latest task")

    def test_text_fallback_supports_parameters_key(self) -> None:
        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"{\\"name\\": \\"read_file\\", \\"parameters\\": {\\"path\\": \\"a.py\\"}}"}}]}\n',
            b"data: [DONE]\n",
        ]
        backend = LocalGPUBackend(
            base_url="http://127.0.0.1:11434/v1",
            model="qwen2.5-coder:3b",
            stream=True,
        )
        with patch(
            "urllib.request.urlopen",
            return_value=_FakeHTTPResponse(sse_lines),
        ):
            resp = backend.generate(
                system="sys",
                messages=[{"role": "user", "content": "read"}],
                tools=[{"name": "read_file", "description": "Read", "input_schema": {}}],
            )
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0].arguments, {"path": "a.py"})

    def test_slash_commands_clear_and_switch_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                workspace=Path(tmp),
                model="qwen2.5-coder:3b",
                max_steps=5,
                allow_secrets=False,
                provider="local_gpu",
            )
            backend = LocalGPUBackend(
                base_url="http://127.0.0.1:11434/v1",
                model=cfg.model,
            )
            messages = [{"role": "user", "content": "hi"}]

            handled, cfg, backend = _handle_slash_command(
                "/clear", cfg, backend, messages
            )
            self.assertTrue(handled)
            self.assertEqual(messages, [])

            handled, cfg, backend = _handle_slash_command(
                "/model qwen2.5-coder:1.5b", cfg, backend, messages
            )
            self.assertTrue(handled)
            self.assertEqual(cfg.model, "qwen2.5-coder:1.5b")


if __name__ == "__main__":
    unittest.main()
