from __future__ import annotations

from dataclasses import replace
import argparse
import sys

from agent.config import Config, load_config
from agent.dashboard import create_dashboard_server
from agent.llm import LLMBackend, create_backend
from agent.loop import run_task
from agent.mcp_server import serve_mcp_stdio
from agent.sessions import SessionStore


def _handle_slash_command(
    command: str,
    config: Config,
    backend: LLMBackend,
    messages: list[dict],
    session_store: SessionStore | None = None,
    session_state: dict[str, str | None] | None = None,
) -> tuple[bool, Config, LLMBackend]:
    """Handle interactive slash commands. Returns (handled, config, backend)."""
    parts = command.split(maxsplit=1)
    cmd = parts[0].casefold()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "/help":
        print(
            "Commands: /help, /status, /history, /load <id>, /clear, /model <name>, /quit",
        )
        return True, config, backend

    if cmd == "/history":
        store = session_store or SessionStore(config.workspace / "agent_sessions.db")
        sessions = store.list_sessions(limit=15)
        if not sessions:
            print("No saved chats yet.")
        else:
            print("Saved chats:")
            for s in sessions:
                print(f"  {s.id}  ({s.message_count} msgs)  {s.title}")
        return True, config, backend

    if cmd == "/load":
        if not arg:
            print("Usage: /load <session_id>  (run /history to see IDs)")
            return True, config, backend
        store = session_store or SessionStore(config.workspace / "agent_sessions.db")
        loaded = store.get_session(arg)
        if loaded is None:
            print(f"Chat session '{arg}' not found.")
            return True, config, backend
        messages.clear()
        messages.extend(
            m for m in loaded["raw_messages"]
            if isinstance(m, dict) and m.get("role") in {"user", "assistant", "tool"}
        )
        if session_state is not None:
            session_state["id"] = loaded["id"]
        print(f"Loaded chat '{loaded['title']}' ({len(messages)} messages).")
        return True, config, backend

    if cmd == "/clear":
        messages.clear()
        if session_state is not None:
            session_state["id"] = None
        print("Conversation history cleared.")
        return True, config, backend

    if cmd == "/status":
        ok, msg = backend.health_check()
        print(
            f"Provider: {config.provider} | Model: {config.model} | "
            f"Context: {config.context_window} | Messages: {len(messages)}"
        )
        print(f"Health: {msg}" if ok else f"Health (warning): {msg}")
        return True, config, backend

    if cmd == "/model":
        if not arg:
            print(f"Current model: {config.model}. Usage: /model <name>")
            return True, config, backend
        new_config = replace(config, model=arg)
        new_backend = create_backend(new_config)
        print(f"Switched model to: {new_config.model}")
        return True, new_config, new_backend

    return False, config, backend


def _print_gpu_help(model: str) -> None:
    print(
        "\nTo run on your NVIDIA GPU with Ollama:\n"
        "  1. Install Ollama: winget install Ollama.Ollama\n"
        f"  2. Pull the 4GB-VRAM coding model: ollama pull {model}\n"
        "  3. Re-run: agent --check-gpu",
        file=sys.stderr,
    )


def _confirm_command(command: str) -> bool:
    if not sys.stdin.isatty():
        return False
    try:
        answer = input(f"\n[confirm] Run command `{command}`? [y/N]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer.casefold() in {"y", "yes"}


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="A local AI coding assistant (GPU or Anthropic).",
    )
    parser.add_argument(
        "--config",
        default="agent.toml",
        help="Path to the TOML configuration file.",
    )
    parser.add_argument(
        "--check-gpu",
        action="store_true",
        help="Verify the configured LLM backend and model availability, then exit.",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Auto-approve shell commands without prompting.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Hide [tool] progress lines.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch the Universal AI Agent web dashboard.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for --dashboard (default: 8765).",
    )
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Run as a stdio MCP (Model Context Protocol) server for IDEs.",
    )
    parser.add_argument(
        "task",
        nargs="*",
        help='Task to run once, for example: agent "inspect the project"',
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except Exception as exc:
        print(
            f"Configuration error ({type(exc).__name__}): {exc}",
            file=sys.stderr,
        )
        return 2

    if args.mcp:
        return serve_mcp_stdio(config=config, auto_approve=args.yes)

    try:
        backend = create_backend(config)
    except Exception as exc:
        print(
            f"Configuration error ({type(exc).__name__}): {exc}",
            file=sys.stderr,
        )
        return 2

    if args.check_gpu:
        ok, message = backend.health_check()
        print(message, file=sys.stdout if ok else sys.stderr)
        if not ok and config.provider == "local_gpu":
            _print_gpu_help(config.model)
        return 0 if ok else 1

    if args.dashboard:
        server = create_dashboard_server(
            backend=backend,
            config=config,
            port=args.port,
            auto_approve=args.yes,
        )
        print(f"Universal AI Agent Dashboard running at http://127.0.0.1:{args.port}")
        print("Press Ctrl+C to stop.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nDashboard stopped.")
        finally:
            server.server_close()
        return 0

    messages: list[dict] = []
    session_store = SessionStore(config.workspace / "agent_sessions.db")
    session_state: dict[str, str | None] = {"id": None}

    task = " ".join(args.task).strip()
    if task:
        try:
            active_sid = session_store.ensure_session(None, first_prompt=task, model=config.model)
            run_task(
                backend,
                config,
                messages,
                task,
                confirm_fn=_confirm_command,
                auto_approve=args.yes,
                show_tools=not args.quiet,
            )
            session_store.save_llm_messages(active_sid, messages, model=config.model)
        except Exception as exc:
            print(
                f"Agent stopped ({type(exc).__name__}): {exc}",
                file=sys.stderr,
            )
            if config.provider == "local_gpu":
                _print_gpu_help(config.model)
            return 1
        return 0

    print(
        f"Local coding agent ({config.provider}: {config.model}). "
        "Type /help or /quit."
    )
    while True:
        try:
            task = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if task.casefold() in {"/quit", "/exit"}:
            break
        if not task:
            continue

        if task.startswith("/"):
            handled, config, backend = _handle_slash_command(
                task,
                config,
                backend,
                messages,
                session_store=session_store,
                session_state=session_state,
            )
            if handled:
                continue

        try:
            session_state["id"] = session_store.ensure_session(
                session_state["id"],
                first_prompt=task,
                model=config.model,
            )
            run_task(
                backend,
                config,
                messages,
                task,
                confirm_fn=_confirm_command,
                auto_approve=args.yes,
                show_tools=not args.quiet,
            )
            session_store.save_llm_messages(
                session_state["id"],
                messages,
                model=config.model,
            )
        except Exception as exc:
            print(
                f"Agent stopped ({type(exc).__name__}): {exc}",
                file=sys.stderr,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
