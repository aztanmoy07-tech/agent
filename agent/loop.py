from __future__ import annotations

import json
import sys
from typing import Any, Callable, TextIO

from agent.config import Config
from agent.llm import LLMBackend
from agent.tools.filesystem import (
    edit_file,
    list_dir,
    read_file,
    search_files,
    write_file,
)
from agent.tools.shell import run_command


SYSTEM_PROMPT = """You are a local coding assistant working in a project workspace.

You may inspect, search, create, and edit files, and run terminal commands
inside the workspace using the tools provided.

Tool usage rules:
- Use `read_file` when given a file path (for example `agent/config.py` or `pyproject.toml`).
- Use `list_dir` only when given a directory path (for example `.` or `agent`).
- Use `search_files` to find text or symbols across files in a directory.
- Use `write_file` to create a new file or replace a file's full content.
- Use `edit_file` to replace an exact existing snippet (`old_text` -> `new_text`) in a file; always read the file first so `old_text` matches exactly.
- Use `run_command` to run tests, linters, or scripts inside the workspace.
- If a tool returns an error (for example `NotADirectoryError`), immediately call the appropriate tool to complete the task.

Stay within the configured workspace. Do not ask to read or write secrets.
Never claim that you changed files or ran checks unless the tool succeeded.
Finish with a concise summary of what you inspected, changed, or verified.
"""

TOOLS = [
    {
        "name": "list_dir",
        "description": "List non-sensitive entries in a workspace directory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory path relative to the workspace.",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file inside the workspace (optionally by line range).",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to the workspace.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Optional 1-based start line.",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Optional 1-based inclusive end line.",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_files",
        "description": "Search for a case-insensitive text query across UTF-8 files in a workspace directory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Text to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "Directory path relative to the workspace (defaults to '.').",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a UTF-8 text file inside the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to the workspace.",
                },
                "content": {
                    "type": "string",
                    "description": "Full UTF-8 file content to write.",
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "edit_file",
        "description": "Replace a unique exact text snippet in an existing workspace file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to the workspace.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact existing text to replace (must match once).",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text.",
                },
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_command",
        "description": "Run a shell command inside the workspace directory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute inside the workspace.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Optional timeout in seconds (1-120).",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
]


def _estimate_message_chars(message: dict[str, Any]) -> int:
    try:
        return len(json.dumps(message, default=str))
    except TypeError:
        return len(str(message))


def trim_messages_for_context(
    messages: list[dict[str, Any]],
    context_window: int,
) -> list[dict[str, Any]]:
    """Keep recent conversation within ~75% of the model's context budget."""
    # ~4 chars per token; reserve 25% for system prompt, tool schemas, and reply.
    char_budget = max(1500, int(context_window * 4 * 0.75))
    if sum(_estimate_message_chars(m) for m in messages) <= char_budget:
        return list(messages)

    trimmed = [dict(m) for m in messages]
    # Drop oldest messages while keeping at least the most recent user/tool turn.
    while len(trimmed) > 2 and sum(_estimate_message_chars(m) for m in trimmed) > char_budget:
        trimmed.pop(0)
        # Avoid leaving an orphaned tool message at index 0.
        while len(trimmed) > 1 and trimmed[0].get("role") == "tool":
            trimmed.pop(0)
    return trimmed


def _dispatch_tool(
    name: str,
    arguments: dict[str, Any],
    config: Config,
    confirm_fn: Callable[[str], bool] | None = None,
    auto_approve: bool = False,
) -> str:
    path = arguments.get("path")
    if name in {"list_dir", "read_file", "write_file", "edit_file"}:
        if not isinstance(path, str):
            return "ERROR: 'path' must be a string."

    try:
        if name == "list_dir":
            return list_dir(config.workspace, path, config.allow_secrets)
        if name == "read_file":
            start_line = arguments.get("start_line")
            end_line = arguments.get("end_line")
            if start_line is not None and (
                not isinstance(start_line, int) or isinstance(start_line, bool)
            ):
                return "ERROR: 'start_line' must be an integer."
            if end_line is not None and (
                not isinstance(end_line, int) or isinstance(end_line, bool)
            ):
                return "ERROR: 'end_line' must be an integer."
            return read_file(
                config.workspace,
                path,
                config.allow_secrets,
                start_line=start_line,
                end_line=end_line,
            )
        if name == "search_files":
            query = arguments.get("query")
            if not isinstance(query, str):
                return "ERROR: 'query' must be a string."
            search_path = path if isinstance(path, str) else "."
            return search_files(
                config.workspace,
                query,
                search_path,
                config.allow_secrets,
            )
        if name == "write_file":
            content = arguments.get("content")
            if not isinstance(content, str):
                return "ERROR: 'content' must be a string."
            return write_file(
                config.workspace,
                path,
                content,
                config.allow_secrets,
            )
        if name == "edit_file":
            old_text = arguments.get("old_text")
            new_text = arguments.get("new_text")
            if not isinstance(old_text, str) or not isinstance(new_text, str):
                return "ERROR: 'old_text' and 'new_text' must be strings."
            return edit_file(
                config.workspace,
                path,
                old_text,
                new_text,
                config.allow_secrets,
            )
        if name == "run_command":
            command = arguments.get("command")
            if not isinstance(command, str):
                return "ERROR: 'command' must be a string."
            timeout = arguments.get("timeout", config.command_timeout)
            if not isinstance(timeout, int) or isinstance(timeout, bool):
                timeout = config.command_timeout
            return run_command(
                config.workspace,
                command,
                timeout=timeout,
                confirm=(config.confirm_commands and not auto_approve),
                confirm_fn=confirm_fn,
            )
        return f"ERROR: Unknown tool: {name}"
    except NotADirectoryError as exc:
        return (
            f"ERROR (NotADirectoryError): {exc} "
            f"'{path}' may be a file; try calling read_file instead."
        )
    except FileNotFoundError as exc:
        return (
            f"ERROR (FileNotFoundError): {exc} "
            "Check the path with list_dir if needed."
        )
    except Exception as exc:
        # Return a useful tool error without exposing file contents or secrets.
        return f"ERROR ({type(exc).__name__}): {exc}"


def _format_tool_preview(name: str, arguments: dict[str, Any]) -> str:
    if not arguments:
        return f"{name}()"
    parts: list[str] = []
    for key, value in arguments.items():
        rendered = repr(value)
        if len(rendered) > 48:
            rendered = rendered[:45] + "..."
        parts.append(f"{key}={rendered}")
    return f"{name}({', '.join(parts)})"


def run_task(
    backend: LLMBackend,
    config: Config,
    messages: list[dict[str, Any]],
    task: str,
    output: TextIO = sys.stdout,
    confirm_fn: Callable[[str], bool] | None = None,
    auto_approve: bool = False,
    show_tools: bool = True,
) -> None:
    messages.append({"role": "user", "content": task})

    for _step in range(config.max_steps):
        started_text = False
        suppress_check = True
        buffered: list[str] = []

        def _flush_buffer() -> None:
            nonlocal started_text
            if not buffered:
                return
            if not started_text:
                print("\nagent> ", end="", file=output, flush=True)
                started_text = True
            print("".join(buffered), end="", file=output, flush=True)
            buffered.clear()

        def on_chunk(chunk: str) -> None:
            nonlocal started_text, suppress_check
            if not chunk:
                return
            if suppress_check:
                buffered.append(chunk)
                preview = "".join(buffered).lstrip()
                if not preview:
                    return
                # Small local models sometimes emit tool calls as JSON or fenced JSON.
                # Hold off printing until we know whether this turn is prose or a tool call.
                if preview.startswith(("{", "```")):
                    return
                suppress_check = False
                _flush_buffer()
                return

            if not started_text:
                print("\nagent> ", end="", file=output, flush=True)
                started_text = True
            print(chunk, end="", file=output, flush=True)

        bounded_messages = trim_messages_for_context(
            messages,
            config.context_window,
        )
        response = backend.generate(
            system=SYSTEM_PROMPT,
            messages=bounded_messages,
            tools=TOOLS,
            on_text_chunk=on_chunk,
        )

        # If the turn wasn't a text-emitted tool call, flush any buffered text.
        if response.text and buffered:
            _flush_buffer()
        elif not response.tool_calls and buffered:
            _flush_buffer()
        else:
            buffered.clear()

        if started_text:
            print(file=output, flush=True)

        messages.append(backend.format_assistant_message(response))

        if not response.tool_calls:
            return

        results: list[tuple[str, str]] = []
        for tool_call in response.tool_calls:
            if show_tools:
                print(
                    f"\n[tool] {_format_tool_preview(tool_call.name, tool_call.arguments)}",
                    file=output,
                    flush=True,
                )
            result = _dispatch_tool(
                tool_call.name,
                tool_call.arguments,
                config,
                confirm_fn=confirm_fn,
                auto_approve=auto_approve,
            )
            results.append((tool_call.id, result))

        messages.extend(backend.format_tool_results(results))

    print(
        f"\nAgent stopped after reaching the {config.max_steps}-step limit.",
        file=output,
        flush=True,
    )
