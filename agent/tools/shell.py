from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Callable


MAX_COMMAND_CHARS = 8_000
DEFAULT_COMMAND_TIMEOUT = 30
MAX_COMMAND_TIMEOUT = 120

BLOCKED_PATTERNS = (
    "rm -rf /",
    "format ",
    "shutdown",
    "restart-computer",
    "stop-computer",
    "diskpart",
)


def _is_blocked_command(command: str) -> bool:
    lowered = f" {command.casefold().strip()} "
    return any(pattern in lowered for pattern in BLOCKED_PATTERNS)


def run_command(
    workspace: Path,
    command: str,
    timeout: int = DEFAULT_COMMAND_TIMEOUT,
    confirm: bool = True,
    confirm_fn: Callable[[str], bool] | None = None,
) -> str:
    """Execute a shell command inside the workspace with timeout and output bounds."""
    if not isinstance(command, str) or not command.strip():
        raise ValueError("Command must be a non-empty string.")

    if _is_blocked_command(command):
        raise PermissionError("Command matched a blocked destructive pattern.")

    root = workspace.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError("Configured workspace is not a directory.")

    bounded_timeout = max(1, min(int(timeout), MAX_COMMAND_TIMEOUT))

    if confirm:
        if confirm_fn is None:
            raise PermissionError(
                "Command execution requires confirmation, but no interactive "
                "prompt is available. Re-run with --yes or set "
                "confirm_commands = false in agent.toml if you authorize it."
            )
        if not confirm_fn(command):
            raise PermissionError("Command execution declined by user.")

    try:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=bounded_timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(
            f"Command timed out after {bounded_timeout} seconds."
        ) from exc

    parts = [f"Exit code: {completed.returncode}"]
    if completed.stdout.strip():
        parts.append(f"STDOUT:\n{completed.stdout.rstrip()}")
    if completed.stderr.strip():
        parts.append(f"STDERR:\n{completed.stderr.rstrip()}")

    output = "\n\n".join(parts)
    if len(output) > MAX_COMMAND_CHARS:
        output = output[:MAX_COMMAND_CHARS] + "\n\n[Command output truncated by agent.]"
    return output
