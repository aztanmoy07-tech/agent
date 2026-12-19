from __future__ import annotations

from pathlib import Path

from agent.safety import (
    ensure_not_sensitive,
    is_sensitive_path,
    is_within,
    resolve_in_workspace,
)


MAX_FILE_CHARS = 12_000
MAX_DIRECTORY_ENTRIES = 200
MAX_SEARCH_RESULTS = 50
SKIP_SEARCH_DIRS = {".git", ".venv", "__pycache__", "node_modules"}


def read_file(
    workspace: Path,
    path: str,
    allow_secrets: bool = False,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)

    if not target.is_file():
        raise FileNotFoundError("The requested path is not a file.")

    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("The requested file is not UTF-8 text.") from exc

    if start_line is not None or end_line is not None:
        lines = content.splitlines()
        total = len(lines)
        start = 1 if start_line is None else start_line
        end = total if end_line is None else end_line
        if start < 1 or end < start:
            raise ValueError(
                "start_line must be >= 1 and end_line must be >= start_line."
            )
        sliced = lines[start - 1 : end]
        actual_end = min(end, total)
        header = f"[Lines {start}-{actual_end} of {total}]"
        content = header + ("\n" + "\n".join(sliced) if sliced else "\n[Empty range]")

    if len(content) > MAX_FILE_CHARS:
        content = (
            content[:MAX_FILE_CHARS]
            + "\n\n[Output truncated by agent.]"
        )

    return content


def list_dir(
    workspace: Path,
    path: str,
    allow_secrets: bool = False,
) -> str:
    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)

    if not target.is_dir():
        raise NotADirectoryError("The requested path is not a directory.")

    entries: list[str] = []

    for entry in sorted(target.iterdir(), key=lambda item: item.name.casefold()):
        # Do not follow links that resolve outside the workspace.
        resolved_entry = entry.resolve(strict=False)
        if not is_within(resolved_entry, workspace.resolve(strict=True)):
            continue

        if not allow_secrets and is_sensitive_path(resolved_entry):
            continue

        if entry.is_symlink():
            kind = "LINK"
        elif entry.is_dir():
            kind = "DIR "
        else:
            kind = "FILE"

        entries.append(f"{kind} {entry.name}")

    total = len(entries)
    shown = entries[:MAX_DIRECTORY_ENTRIES]
    result = [f"Directory: {target}"]
    result.extend(shown)

    if total > MAX_DIRECTORY_ENTRIES:
        result.append(
            f"[Directory listing truncated: showing "
            f"{MAX_DIRECTORY_ENTRIES} of {total} entries.]"
        )

    if not shown:
        result.append("[Empty directory]")

    return "\n".join(result)


def write_file(
    workspace: Path,
    path: str,
    content: str,
    allow_secrets: bool = False,
) -> str:
    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)

    if target.exists() and target.is_dir():
        raise IsADirectoryError("The requested path is a directory.")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {path}."


def edit_file(
    workspace: Path,
    path: str,
    old_text: str,
    new_text: str,
    allow_secrets: bool = False,
) -> str:
    if not old_text:
        raise ValueError("old_text must be a non-empty string.")

    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)

    if not target.is_file():
        raise FileNotFoundError("The requested path is not a file.")

    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("The requested file is not UTF-8 text.") from exc

    count = content.count(old_text)
    if count == 0:
        raise ValueError("old_text was not found in the file.")
    if count > 1:
        raise ValueError(
            f"old_text matched {count} times; provide more surrounding context "
            "to make the match unique."
        )

    updated = content.replace(old_text, new_text, 1)
    target.write_text(updated, encoding="utf-8")
    return f"Updated {path} (1 replacement)."


def search_files(
    workspace: Path,
    query: str,
    path: str = ".",
    allow_secrets: bool = False,
) -> str:
    if not query:
        raise ValueError("Search query must be non-empty.")

    target = resolve_in_workspace(workspace, path)
    ensure_not_sensitive(target, allow_secrets)

    if not target.is_dir():
        raise NotADirectoryError("The requested search path is not a directory.")

    root = workspace.resolve(strict=True)
    needle = query.casefold()
    matches: list[str] = []

    def _walk(directory: Path) -> None:
        if len(matches) >= MAX_SEARCH_RESULTS:
            return
        for entry in sorted(directory.iterdir(), key=lambda item: item.name.casefold()):
            if len(matches) >= MAX_SEARCH_RESULTS:
                return
            resolved = entry.resolve(strict=False)
            if not is_within(resolved, root):
                continue
            if not allow_secrets and is_sensitive_path(resolved):
                continue
            if entry.is_dir():
                if entry.name in SKIP_SEARCH_DIRS:
                    continue
                _walk(entry)
            elif entry.is_file():
                try:
                    text = entry.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                rel = entry.relative_to(root).as_posix()
                for line_no, line in enumerate(text.splitlines(), start=1):
                    if needle in line.casefold():
                        snippet = line.strip()
                        if len(snippet) > 160:
                            snippet = snippet[:157] + "..."
                        matches.append(f"{rel}:{line_no}: {snippet}")
                        if len(matches) >= MAX_SEARCH_RESULTS:
                            return

    _walk(target)
    if not matches:
        return f"No matches found for '{query}'."
    if len(matches) >= MAX_SEARCH_RESULTS:
        matches.append(f"[Search results truncated at {MAX_SEARCH_RESULTS} matches.]")
    return "\n".join(matches)
