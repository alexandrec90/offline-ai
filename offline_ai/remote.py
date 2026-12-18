"""Run PowerShell on any PC of the mesh, and copy files to it, over SSH.

Every remote action goes through here, so it needs nothing on the far side but sshd
and Windows PowerShell: no Python, no checkout. A script is sent base64-encoded
(`-EncodedCommand`), so no shell between here and there can mangle its quoting, and
reports back one marker line of JSON among whatever noise SSH prints.

Admin on *this* PC: the GPU desktop refuses SSH from itself and its own token is not
elevated, so a host with `admin_hop` is reached by SSHing to the hop and back. An SSH
login gets a full admin token. Hosts are named by alias; the SSH target of each, and of
its hop, comes from the local identity file (`Host.ssh_target`).
"""

from __future__ import annotations

import base64
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

from offline_ai.manifest import Manifest

MARKER = "OFFLINE_AI_JSON:"
SSH_OPTS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=10")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# The far side's command line is capped at 32 767 characters, and base64 of UTF-16
# is 2.7x the script: keep a script well under 10 KB.
MAX_ENCODED = 30_000

Runner = Callable[[list[str], float], tuple[int, str]]


class RemoteError(RuntimeError):
    pass


def ps_quote(text: str) -> str:
    """A PowerShell single-quoted literal."""
    return "'" + text.replace("'", "''") + "'"


def encode_ps(script: str) -> str:
    return base64.b64encode(script.encode("utf-16-le")).decode("ascii")


def ps_command(script: str) -> str:
    encoded = encode_ps("$ProgressPreference='SilentlyContinue';" + script)
    if len(encoded) > MAX_ENCODED:
        raise RemoteError(f"script too long for one command line ({len(encoded)} chars)")
    return f"powershell -NoProfile -NonInteractive -EncodedCommand {encoded}"


def emit(expr: str) -> str:
    """PowerShell that prints `expr` (a PowerShell value) as the marker line."""
    return f"'{MARKER}' + (({expr}) | ConvertTo-Json -Compress -Depth 5)"


def parse_marker(output: str) -> object:
    for line in output.splitlines():
        line = line.strip()
        if line.startswith(MARKER):
            return json.loads(line[len(MARKER) :])
    raise ValueError("no result line in the remote output")


@dataclass(frozen=True)
class Route:
    """How to reach one host: an SSH target, maybe through a hop."""

    target: str
    hop: str = ""

    def argv(self, command: str) -> list[str]:
        if self.hop:
            inner = " ".join(["ssh", *SSH_OPTS, self.target, command])
            return ["ssh", *SSH_OPTS, self.hop, inner]
        return ["ssh", *SSH_OPTS, self.target, command]

    def scp_argv(self, local: str, remote: str) -> list[str]:
        if self.hop:
            raise RemoteError("copying to this PC through a hop is never needed: it is local")
        return ["scp", "-q", *SSH_OPTS, local, f"{self.target}:{remote}"]


class Here(Route):
    """This PC with no SSH, for a script that needs no admin token: the hop may be off."""

    def __init__(self) -> None:
        super().__init__("this PC")

    def argv(self, command: str) -> list[str]:
        return command.split()  # `ps_command`'s words hold no spaces: the script is base64


def route(manifest: Manifest, host: str, here: str | None) -> Route:
    """The way to `host` from `here`, with an admin token either way."""
    h = manifest.hosts[host]
    if host != here:
        return Route(h.ssh_target)
    if not h.admin_hop:
        raise RemoteError(f"{host} is this PC and has no admin_hop in models.toml")
    return Route(h.ssh_target, manifest.hosts[h.admin_hop].ssh_target)


def run_cmd(argv: list[str], timeout: float) -> tuple[int, str]:
    try:
        proc = subprocess.run(  # noqa: S603 - argv is built here from manifest hosts and our own scripts
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            creationflags=NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 255, str(exc)
    return proc.returncode, proc.stdout + proc.stderr


def run_ps(rt: Route, script: str, timeout: float, runner: Runner = run_cmd) -> object:
    """Run `script` on the host and return what it `emit`ted. Raises RemoteError."""
    code, output = runner(rt.argv(ps_command(script)), timeout)
    try:
        return parse_marker(output)
    except ValueError:
        tail = " ".join(output.strip().splitlines()[-2:])[:300]
        raise RemoteError(f"ssh {rt.target} exit {code}: {tail}") from None
