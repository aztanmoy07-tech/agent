from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib


VALID_PROVIDERS = {"local_gpu", "anthropic"}


@dataclass(frozen=True)
class Config:
    workspace: Path
    model: str
    max_steps: int
    allow_secrets: bool
    provider: str = "local_gpu"
    base_url: str = "http://127.0.0.1:11434/v1"
    max_tokens: int = 2048
    temperature: float = 0.2
    stream: bool = True
    context_window: int = 4096
    confirm_commands: bool = True
    command_timeout: int = 30


def load_config(config_file: str | Path = "agent.toml") -> Config:
    path = Path(config_file).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path

    path = path.resolve(strict=True)
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    settings = data.get("agent", {})

    workspace_value = settings.get("workspace", ".")
    workspace = Path(workspace_value).expanduser()
    if not workspace.is_absolute():
        workspace = path.parent / workspace

    workspace = workspace.resolve(strict=True)
    if not workspace.is_dir():
        raise ValueError("The configured workspace must be a directory.")

    provider = settings.get("provider", "local_gpu")
    if not isinstance(provider, str) or provider not in VALID_PROVIDERS:
        raise ValueError(
            f"[agent].provider must be one of: {', '.join(sorted(VALID_PROVIDERS))}."
        )

    base_url = settings.get("base_url", "http://127.0.0.1:11434/v1")
    if (
        not isinstance(base_url, str)
        or not base_url.strip().startswith(("http://", "https://"))
    ):
        raise ValueError("[agent].base_url must be an http:// or https:// URL.")
    base_url = base_url.strip().rstrip("/")

    model = settings.get("model", "")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Set a non-empty [agent].model in agent.toml.")

    max_steps = settings.get("max_steps", 30)
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 1:
        raise ValueError("[agent].max_steps must be a positive integer.")

    allow_secrets = settings.get("allow_secrets", False)
    if not isinstance(allow_secrets, bool):
        raise ValueError("[agent].allow_secrets must be true or false.")

    max_tokens = settings.get("max_tokens", 2048)
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError("[agent].max_tokens must be a positive integer.")

    temperature = settings.get("temperature", 0.2)
    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not (0.0 <= float(temperature) <= 2.0)
    ):
        raise ValueError("[agent].temperature must be between 0.0 and 2.0.")

    stream = settings.get("stream", True)
    if not isinstance(stream, bool):
        raise ValueError("[agent].stream must be true or false.")

    context_window = settings.get("context_window", 4096)
    if (
        not isinstance(context_window, int)
        or isinstance(context_window, bool)
        or context_window < 512
    ):
        raise ValueError("[agent].context_window must be an integer >= 512.")

    confirm_commands = settings.get("confirm_commands", True)
    if not isinstance(confirm_commands, bool):
        raise ValueError("[agent].confirm_commands must be true or false.")

    command_timeout = settings.get("command_timeout", 30)
    if (
        not isinstance(command_timeout, int)
        or isinstance(command_timeout, bool)
        or not (1 <= command_timeout <= 120)
    ):
        raise ValueError("[agent].command_timeout must be between 1 and 120.")

    return Config(
        workspace=workspace,
        model=model.strip(),
        max_steps=max_steps,
        allow_secrets=allow_secrets,
        provider=provider,
        base_url=base_url,
        max_tokens=max_tokens,
        temperature=float(temperature),
        stream=stream,
        context_window=context_window,
        confirm_commands=confirm_commands,
        command_timeout=command_timeout,
    )
