from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from agent.audit import AuditLogger
from agent.config import Config
from agent.loop import TOOLS, _dispatch_tool
from agent.memory import MemoryStore


MCP_PROTOCOL_VERSION = "2024-11-05"


def _to_mcp_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "inputSchema": tool["input_schema"],
        }
        for tool in tools
    ]


def handle_mcp_request(
    message: dict[str, Any],
    config: Config,
    memory_store: MemoryStore | None = None,
    audit_logger: AuditLogger | None = None,
    auto_approve: bool = False,
) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 MCP message and return a response or None for notifications."""
    msg_id = message.get("id")
    method = message.get("method", "")
    params = message.get("params") or {}

    # Notifications carry no id and expect no reply.
    if msg_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": "universal-ai-agent",
                    "version": "0.1.0",
                },
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "tools/list":
        # Exclude delegate_task over MCP since external IDE clients orchestrate directly.
        exposed = [t for t in TOOLS if t["name"] != "delegate_task"]
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"tools": _to_mcp_tools(exposed)},
        }

    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {
                    "code": -32602,
                    "message": "Invalid params: 'name' must be a string and 'arguments' an object.",
                },
            }

        result_text = _dispatch_tool(
            name=name,
            arguments=arguments,
            config=config,
            confirm_fn=None,
            auto_approve=auto_approve,
            memory_store=memory_store,
            audit_logger=audit_logger,
        )
        is_error = result_text.startswith("ERROR")
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": result_text}],
                "isError": is_error,
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {
            "code": -32601,
            "message": f"Method not found: {method}",
        },
    }


def serve_mcp_stdio(
    config: Config,
    auto_approve: bool = False,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> int:
    """Run the MCP server over newline-delimited JSON-RPC 2.0 on stdio."""
    memory_store = MemoryStore(config.workspace / "agent_memory.db")
    audit_logger = AuditLogger(config.workspace / "agent_audit.jsonl")

    for line in stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            message = json.loads(raw)
        except json.JSONDecodeError:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error"},
            }
            stdout.write(json.dumps(err) + "\n")
            stdout.flush()
            continue

        if not isinstance(message, dict):
            continue

        response = handle_mcp_request(
            message,
            config=config,
            memory_store=memory_store,
            audit_logger=audit_logger,
            auto_approve=auto_approve,
        )
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()

    return 0
