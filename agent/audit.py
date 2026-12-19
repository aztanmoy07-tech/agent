from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


READ_ONLY_COMMAND_PREFIXES = (
    "git status",
    "git log",
    "git diff",
    "python -m unittest",
    "pytest",
    "dir",
    "ls",
    "nvidia-smi",
)

HIGH_RISK_PATTERNS = (
    "rm ",
    "del ",
    "erase ",
    "rmdir",
    "remove-item",
    "git push",
    "git reset --hard",
    "pip install",
    "winget ",
)


def classify_command_risk(command: str) -> str:
    lowered = command.strip().casefold()
    if any(pattern in lowered for pattern in HIGH_RISK_PATTERNS):
        return "high"
    if any(lowered.startswith(prefix) for prefix in READ_ONLY_COMMAND_PREFIXES):
        return "low"
    return "medium"


class AuditLogger:
    """Append-only JSONL audit log for tool calls and agent delegations."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        actor: str,
        action: str,
        status: str,
        risk: str = "low",
        details: dict[str, Any] | None = None,
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "actor": actor,
            "action": action,
            "risk": risk,
            "status": status,
            "details": details or {},
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        lines = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        items: list[dict[str, Any]] = []
        for line in lines[-max(1, min(limit, 200)) :]:
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        items.reverse()
        return items
