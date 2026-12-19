from __future__ import annotations

from pathlib import Path


SENSITIVE_DIRECTORIES = {
    ".ssh",
    ".aws",
    ".azure",
    ".gnupg",
}

SENSITIVE_NAMES = {
    ".git-credentials",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "credentials",
    "credentials.json",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "id_rsa",
    "token",
    "token.txt",
}


def is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def is_sensitive_path(path: Path) -> bool:
    parts = [part.casefold() for part in path.parts]
    if any(part in SENSITIVE_DIRECTORIES for part in parts):
        return True

    name = path.name.casefold()
    if name in SENSITIVE_NAMES or name in {"secrets", "secret"}:
        return True
    if name.startswith((".env.", ".env_", "secrets.", "secret.")):
        return True
    if name == ".env":
        return True
    if name.endswith((".pem", ".p12", ".pfx", ".key")):
        return True

    return False


def resolve_in_workspace(workspace: Path, user_path: str | Path) -> Path:
    """Resolve a user-supplied path and reject traversal or escaping symlinks."""
    root = workspace.resolve(strict=True)
    supplied = Path(user_path)

    if ".." in supplied.parts:
        raise PermissionError("Paths containing '..' are not allowed.")

    # Reject drive-relative paths such as C:folder on Windows.
    if supplied.drive and not supplied.is_absolute():
        raise PermissionError("Drive-relative paths are not allowed.")

    candidate = supplied if supplied.is_absolute() else root / supplied
    resolved = candidate.resolve(strict=False)

    if not is_within(resolved, root):
        raise PermissionError("Path is outside the configured workspace.")

    return resolved


def ensure_not_sensitive(path: Path, allow_secrets: bool = False) -> None:
    if not allow_secrets and is_sensitive_path(path):
        raise PermissionError(
            "Access to this potentially sensitive file or directory is blocked. "
            "Set allow_secrets = true in agent.toml only if you explicitly "
            "authorize access."
        )
