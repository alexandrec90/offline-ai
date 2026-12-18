"""Client configs for Claude Code, OpenCode, Aider and Continue, built from models.toml.

Every client points at one endpoint of the local router (`http://127.0.0.1:8090/chat`,
`/autocomplete`, `/embed`) and names the endpoint as its model. No config here holds a
server address or a model name, so switching the model behind an endpoint, or adding a
cloud provider to its chain, changes nothing a client reads.

The rendered files are committed under `clients/` (a test fails when they drift from
this module), and `scripts/clients.py install` puts them on each client PC.

**Claude Code is a profile, never a change to `~/.claude`:** run
`claude --settings C:\\offline-ai\\clients\\claude-code\\settings.json`, and plain
`claude` keeps working against Anthropic as before.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from offline_ai import remote
from offline_ai.manifest import CHAT, Manifest

API_KEY = "offline"  # pragma: allowlist secret - llama-server has no key; clients need one
MAX_OUTPUT = 8192
CLOUD_CONTEXT = 128_000  # a chat chain of cloud providers only
AUTOCOMPLETE = "autocomplete"
EMBED = "embed"


@dataclass(frozen=True)
class ClientFile:
    tool: str
    repo_path: str  # under clients/, also its path under <store>\clients
    home_path: str = ""  # where the tool reads it, under %USERPROFILE%; "" = profile only


FILES = (
    ClientFile("claude-code", "claude-code/settings.json"),
    ClientFile("opencode", "opencode/opencode.json", ".config/opencode/opencode.json"),
    ClientFile("aider", "aider/.aider.conf.yml", ".aider.conf.yml"),
    ClientFile("aider", "aider/.aider.model.metadata.json", ".aider.model.metadata.json"),
    ClientFile("continue", "continue/config.yaml", ".continue/config.yaml"),
)


def router_base(m: Manifest) -> str:
    return f"http://127.0.0.1:{m.router_port}"


def endpoint_url(m: Manifest, endpoint: str) -> str:
    """The one URL a client uses for `endpoint`, whatever model or server is behind it."""
    return f"{router_base(m)}/{endpoint}"


def chat_context(m: Manifest) -> int:
    """The window every server in the chat chain can hold. A cloud API holds more."""
    local = [m.ctx_of(r) for r in m.local_chain(CHAT)]
    return min(local) if local else CLOUD_CONTEXT


def role_url(m: Manifest, role: str) -> str:
    """A server's own address: for health checks, never for a client config."""
    r = m.roles[role]
    return f"http://{m.hosts[r.host].tailscale_ip}:{r.port}"


def claude_settings(m: Manifest) -> dict[str, Any]:
    """Claude Code does not know the ID `chat`, so it would assume a 1M window and
    overrun the chain instead of compacting. `CLAUDE_CODE_MAX_CONTEXT_TOKENS` is the
    documented way to declare the window of an unrecognized ID with no `[1m]` suffix
    (code.claude.com/docs/en/model-config, "Correct the window for a gateway or custom
    model ID")."""
    model = CHAT
    return {
        "env": {
            "ANTHROPIC_BASE_URL": endpoint_url(m, CHAT),
            "ANTHROPIC_AUTH_TOKEN": API_KEY,
            "ANTHROPIC_MODEL": model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
            "ANTHROPIC_SMALL_FAST_MODEL": model,
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(MAX_OUTPUT),
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(chat_context(m)),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_ERROR_REPORTING": "1",
            "API_TIMEOUT_MS": "900000",
        }
    }


def opencode_config(m: Manifest) -> dict[str, Any]:
    model = CHAT
    return {
        "$schema": "https://opencode.ai/config.json",
        "autoupdate": False,
        "share": "disabled",
        "provider": {
            "offline": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Offline (local router)",
                "options": {"baseURL": endpoint_url(m, CHAT) + "/v1", "apiKey": API_KEY},
                "models": {
                    model: {
                        "name": "Coder (the chat endpoint's first healthy server)",
                        "tool_call": True,
                        "limit": {"context": chat_context(m), "output": MAX_OUTPUT},
                    }
                },
            }
        },
        "model": f"offline/{model}",
        "small_model": f"offline/{model}",
    }


def aider_conf(m: Manifest) -> dict[str, Any]:
    model = f"openai/{CHAT}"
    return {
        "model": model,
        "weak-model": model,
        "openai-api-base": endpoint_url(m, CHAT) + "/v1",
        "openai-api-key": API_KEY,
        "check-update": False,
        "analytics-disable": True,
        "show-release-notes": False,
        "show-model-warnings": False,
    }


def aider_metadata(m: Manifest) -> dict[str, Any]:
    return {
        f"openai/{CHAT}": {
            "max_input_tokens": chat_context(m),
            "max_output_tokens": MAX_OUTPUT,
            "input_cost_per_token": 0,
            "output_cost_per_token": 0,
            "litellm_provider": "openai",
            "mode": "chat",
        }
    }


def continue_config(m: Manifest) -> dict[str, Any]:
    models: list[dict[str, Any]] = [
        {
            "name": "Coder (router)",
            "provider": "openai",
            "model": CHAT,
            "apiBase": endpoint_url(m, CHAT) + "/v1",
            "apiKey": API_KEY,
            "roles": ["chat", "edit", "apply"],
            "defaultCompletionOptions": {"contextLength": chat_context(m), "maxTokens": MAX_OUTPUT},
        }
    ]
    if AUTOCOMPLETE in m.endpoints:
        models.append(
            {
                "name": "Autocomplete",
                "provider": "llama.cpp",
                "model": AUTOCOMPLETE,
                "apiBase": endpoint_url(m, AUTOCOMPLETE),
                "roles": ["autocomplete"],
            }
        )
    if EMBED in m.endpoints:
        models.append(
            {
                "name": "Embeddings",
                "provider": "openai",
                "model": EMBED,
                "apiBase": endpoint_url(m, EMBED) + "/v1",
                "apiKey": API_KEY,
                "roles": ["embed"],
            }
        )
    return {"name": "offline-ai", "version": "1.0.0", "schema": "v1", "models": models}


def _scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    return json.dumps(str(value))  # a JSON string is a valid YAML double-quoted scalar


def to_yaml(value: Any, indent: int = 0) -> str:
    """Block-style YAML for dicts, lists and scalars: enough for these configs."""
    pad = "  " * indent
    lines: list[str] = []
    if isinstance(value, Mapping):
        for k, v in value.items():
            if isinstance(v, Mapping | list) and v:
                lines.append(f"{pad}{k}:")
                lines.append(to_yaml(v, indent + 1))
            else:
                empty = "{}" if isinstance(v, Mapping) else "[]"
                lines.append(f"{pad}{k}: {empty if isinstance(v, Mapping | list) else _scalar(v)}")
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, Mapping):
                body = to_yaml(item, indent + 1).splitlines()
                lines.append(f"{pad}- {body[0].lstrip()}")
                lines.extend(body[1:])
            else:
                lines.append(f"{pad}- {_scalar(item)}")
    return "\n".join(lines)


def _parse_block(lines: list[tuple[int, str]], i: int) -> tuple[Any, int]:
    """The mapping or list starting at line `i`, and the line after it."""
    indent, first = lines[i]
    if first.startswith("- "):
        items: list[Any] = []
        while i < len(lines) and lines[i][0] == indent and lines[i][1].startswith("- "):
            item = lines[i][1][2:]
            if ":" in item and not item.startswith('"'):
                lines[i] = (indent + 2, item)  # the item's first key, level with its others
                value, i = _parse_block(lines, i)
            else:
                value, i = json.loads(item), i + 1
            items.append(value)
        return items, i
    table: dict[str, Any] = {}
    while i < len(lines) and lines[i][0] == indent and not lines[i][1].startswith("- "):
        key, colon, rest = lines[i][1].partition(":")
        if not colon:
            raise ValueError(f"not `key: value`: {lines[i][1]!r}")
        i += 1
        if rest.strip():
            table[key] = json.loads(rest)
        elif i < len(lines) and lines[i][0] > indent:
            table[key], i = _parse_block(lines, i)
        else:
            raise ValueError(f"{key!r} has no value")
    return table, i


def parse_yaml(text: str) -> Any:
    """Read back what `to_yaml` writes (no YAML library offline). Raises ValueError."""
    lines = [
        (len(line) - len(line.lstrip()), line.strip())
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError("empty config")
    value, end = _parse_block(lines, 0)
    if end != len(lines):
        raise ValueError(f"unexpected indentation at {lines[end][1]!r}")
    return value


HEADER = "Generated from models.toml by scripts/clients.py: edit models.toml, then re-render."


def render(m: Manifest) -> dict[str, str]:
    """clients/-relative path -> file content."""

    def as_json(obj: Any) -> str:
        return json.dumps(obj, indent=2) + "\n"

    def as_yaml(obj: Any) -> str:
        return f"# {HEADER}\n" + to_yaml(obj) + "\n"

    return {
        "claude-code/settings.json": as_json(claude_settings(m)),
        "opencode/opencode.json": as_json(opencode_config(m)),
        "aider/.aider.conf.yml": as_yaml(aider_conf(m)),
        "aider/.aider.model.metadata.json": as_json(aider_metadata(m)),
        "continue/config.yaml": as_yaml(continue_config(m)),
    }


def store_dir(m: Manifest) -> str:
    return str(PureWindowsPath(m.store_root) / "clients")


def place_script(m: Manifest, files: Sequence[ClientFile]) -> str:
    """On the client: copy each config from the store to where its tool reads it, unless
    a file is already there; then that one is left alone and reported, never overwritten."""
    homed = [f for f in files if f.home_path]
    # Two parallel arrays, not an array of pairs: PowerShell flattens @(@('a','b')).
    sources = ",".join(
        remote.ps_quote(str(PureWindowsPath(store_dir(m)) / f.repo_path)) for f in homed
    )
    targets = ",".join(remote.ps_quote(f.home_path.replace("/", "\\")) for f in homed)
    return (
        f"$src=@({sources});$rel=@({targets});$placed=@();$kept=@();"
        "for ($i=0; $i -lt $src.Count; $i++) {"
        "$dst=Join-Path $env:USERPROFILE $rel[$i];"
        "if (Test-Path -LiteralPath $dst) { $kept+=$dst; continue };"
        "New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null;"
        "Copy-Item -LiteralPath $src[$i] -Destination $dst; $placed+=$dst };"
        + remote.emit("@{placed=$placed;kept=$kept}")
    )


def place_local(files: Sequence[ClientFile], store: Path, home: Path) -> dict[str, list[str]]:
    """This PC: the same rule as `place_script`, done directly."""
    placed: list[str] = []
    kept: list[str] = []
    for f in files:
        if not f.home_path:
            continue
        dst = home / f.home_path
        if dst.exists():
            kept.append(str(dst))
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(store / f.repo_path, dst)
        placed.append(str(dst))
    return {"placed": placed, "kept": kept}
