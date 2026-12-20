from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any, Callable, Protocol
import urllib.error
import urllib.request

from anthropic import Anthropic

from agent.config import Config


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]


class LLMBackend(Protocol):
    def generate(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text_chunk: Callable[[str], None] | None = None,
    ) -> LLMResponse: ...

    def format_assistant_message(self, response: LLMResponse) -> dict[str, Any]: ...

    def format_tool_results(
        self, results: list[tuple[str, str]]
    ) -> list[dict[str, Any]]: ...

    def health_check(self) -> tuple[bool, str]: ...

    def list_models(self) -> list[str]: ...


def _to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool["input_schema"],
                },
            }
        )
    return converted


def _parse_tool_arguments(raw_args: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if not raw_args or not raw_args.strip():
        return {}
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _extract_text_tool_calls(
    text: str,
    allowed_names: set[str],
) -> tuple[str, list[ToolCall]]:
    """Fallback parser for small local models that emit tool JSON in content."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()

    if not stripped.startswith("{"):
        return text, []

    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return text, []

    if not isinstance(obj, dict):
        return text, []

    name = obj.get("name")
    if not isinstance(name, str) or name not in allowed_names:
        return text, []

    raw_args = obj.get("arguments")
    if raw_args is None:
        raw_args = obj.get("parameters", {})
    args = _parse_tool_arguments(raw_args)
    return "", [ToolCall(id="call_text_0", name=name, arguments=args)]


class LocalGPUBackend:
    """OpenAI-compatible backend for local GPU runtimes (Ollama / llama.cpp)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        max_tokens: int = 2048,
        temperature: float = 0.2,
        stream: bool = True,
        context_window: int = 4096,
        api_key: str = "local-gpu",
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.stream = stream
        self.context_window = context_window
        self.api_key = api_key
        self.timeout = timeout

    def list_models(self) -> list[str]:
        req = urllib.request.Request(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return []
        return [
            item.get("id", "")
            for item in payload.get("data", [])
            if isinstance(item, dict) and item.get("id")
        ]

    def health_check(self) -> tuple[bool, str]:
        req = urllib.request.Request(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            return (
                False,
                f"Local GPU server unreachable at {self.base_url} ({exc.reason}).",
            )
        except Exception as exc:
            return False, f"Failed to query {self.base_url}/models: {exc}"

        models = [
            item.get("id", "")
            for item in payload.get("data", [])
            if isinstance(item, dict)
        ]
        if self.model in models:
            return True, f"Connected to {self.base_url}; model '{self.model}' is ready."
        if models:
            return (
                False,
                f"Connected to {self.base_url}, but model '{self.model}' was not "
                f"found. Available: {', '.join(models)}",
            )
        return (
            False,
            f"Connected to {self.base_url}, but no models are currently loaded.",
        )

    def generate(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text_chunk: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        full_messages = [{"role": "system", "content": system}, *messages]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": full_messages,
            "tools": _to_openai_tools(tools),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": self.stream,
            # Ollama respects options.num_ctx; other OpenAI servers ignore unknown fields.
            "options": {"num_ctx": self.context_window},
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        if self.stream:
            response = self._read_stream(req, on_text_chunk)
        else:
            response = self._read_non_stream(req, on_text_chunk)

        if not response.tool_calls and response.text:
            allowed = {t["name"] for t in tools}
            cleaned_text, parsed_calls = _extract_text_tool_calls(
                response.text,
                allowed,
            )
            if parsed_calls:
                return LLMResponse(text=cleaned_text, tool_calls=parsed_calls)
        return response

    def _read_non_stream(
        self,
        req: urllib.request.Request,
        on_text_chunk: Callable[[str], None] | None,
    ) -> LLMResponse:
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        message = body["choices"][0]["message"]
        text = message.get("content") or ""
        if text and on_text_chunk is not None:
            on_text_chunk(text)

        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(message.get("tool_calls") or []):
            func = tc.get("function") or {}
            tool_calls.append(
                ToolCall(
                    id=tc.get("id") or f"call_{idx}",
                    name=func.get("name", ""),
                    arguments=_parse_tool_arguments(func.get("arguments", "{}")),
                )
            )
        return LLMResponse(text=text, tool_calls=tool_calls)

    def _read_stream(
        self,
        req: urllib.request.Request,
        on_text_chunk: Callable[[str], None] | None,
    ) -> LLMResponse:
        text_parts: list[str] = []
        pending_calls: dict[int, dict[str, Any]] = {}

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break

                chunk = json.loads(data_str)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                content = delta.get("content")
                if content:
                    text_parts.append(content)
                    if on_text_chunk is not None:
                        on_text_chunk(content)

                for tc_delta in delta.get("tool_calls") or []:
                    idx = int(tc_delta.get("index", 0))
                    entry = pending_calls.setdefault(
                        idx,
                        {"id": "", "name": "", "arguments": []},
                    )
                    if tc_delta.get("id"):
                        entry["id"] = tc_delta["id"]
                    func = tc_delta.get("function") or {}
                    if func.get("name"):
                        entry["name"] += func["name"]
                    if func.get("arguments"):
                        entry["arguments"].append(func["arguments"])

        tool_calls: list[ToolCall] = []
        for idx in sorted(pending_calls):
            entry = pending_calls[idx]
            raw_args = "".join(entry["arguments"])
            tool_calls.append(
                ToolCall(
                    id=entry["id"] or f"call_{idx}",
                    name=entry["name"],
                    arguments=_parse_tool_arguments(raw_args),
                )
            )

        return LLMResponse(text="".join(text_parts), tool_calls=tool_calls)

    def format_assistant_message(self, response: LLMResponse) -> dict[str, Any]:
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": response.text if response.text else None,
        }
        if response.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in response.tool_calls
            ]
        return msg

    def format_tool_results(
        self, results: list[tuple[str, str]]
    ) -> list[dict[str, Any]]:
        return [
            {
                "role": "tool",
                "tool_call_id": tool_use_id,
                "content": content,
            }
            for tool_use_id, content in results
        ]


class AnthropicBackend:
    """Anthropic Messages API backend."""

    def __init__(self, client: Anthropic, config: Config) -> None:
        self.client = client
        self.config = config
        self._last_raw_content: Any = None

    def health_check(self) -> tuple[bool, str]:
        return True, f"Anthropic backend configured with model '{self.config.model}'."

    def list_models(self) -> list[str]:
        return [self.config.model]

    def generate(
        self,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_text_chunk: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=system,
            tools=tools,
            messages=messages,
        )
        self._last_raw_content = response.content

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text" and block.text:
                text_parts.append(block.text)
                if on_text_chunk is not None:
                    on_text_chunk(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=block.input,
                    )
                )

        return LLMResponse(text="".join(text_parts), tool_calls=tool_calls)

    def format_assistant_message(self, response: LLMResponse) -> dict[str, Any]:
        return {
            "role": "assistant",
            "content": self._last_raw_content,
        }

    def format_tool_results(
        self, results: list[tuple[str, str]]
    ) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": content,
                    }
                    for tool_use_id, content in results
                ],
            }
        ]


def create_backend(config: Config) -> LLMBackend:
    if config.provider == "local_gpu":
        api_key = os.environ.get("LOCAL_LLM_API_KEY", "local-gpu")
        return LocalGPUBackend(
            base_url=config.base_url,
            model=config.model,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            stream=config.stream,
            context_window=config.context_window,
            api_key=api_key,
        )

    if config.provider == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. Set it in your environment "
                "or switch [agent].provider to 'local_gpu' in agent.toml."
            )
        return AnthropicBackend(Anthropic(api_key=api_key), config)

    raise ValueError(f"Unsupported provider: {config.provider}")
