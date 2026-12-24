"""Run PowerShell on any PC of the mesh, and copy files to it, over SSH.

Every remote action goes through here, so it needs nothing on the far side but sshd
and Windows PowerShell: no Python, no checkout. A script is sent base64-encoded
(`-EncodedCommand`), so no shell between here and there can mangle its quoting, and
reports back one marker line of JSON among whatever noise SSH prints.

*This* PC is never reached over SSH, nor by way of another PC, which may be off: a script
runs here directly (`Here`), and one that needs an administrator asks for one at the
Windows prompt (`Elevated`). An SSH login on another PC already has a full admin token.
Hosts are named by alias; the SSH target of each comes from the local identity file
(`Host.ssh_target`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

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
    """How to reach one host: an SSH target."""

    target: str

    @property
    def label(self) -> str:
        return f"ssh {self.target}"

    def argv(self, command: str) -> list[str]:
        return ["ssh", *SSH_OPTS, self.target, command]

    def scp_argv(self, local: str, remote: str) -> list[str]:
        return ["scp", "-q", *SSH_OPTS, local, f"{self.target}:{remote}"]


class Here(Route):
    """This PC, with this account's ordinary rights."""

    def __init__(self) -> None:
        super().__init__("this PC")

    @property
    def label(self) -> str:
        return self.target

    def argv(self, command: str) -> list[str]:
        return command.split()  # `ps_command`'s words hold no spaces: the script is base64

    def scp_argv(self, local: str, remote: str) -> list[str]:
        raise RemoteError("copying to this PC needs no scp: it is local")


class Elevated(Here):
    """This PC, as administrator: Windows asks the person, and a refusal is an error.

    An elevated process cannot hand its output back through a pipe, so it writes a file.
    The script goes in through one too, which any program of this account could rewrite
    while the prompt is up: the elevated side runs it only if its hash still matches.
    """

    def argv(self, command: str) -> list[str]:
        encoded = command.split()[-1]
        folder = Path(tempfile.gettempdir()) / f"offline-ai-{uuid.uuid4().hex}"
        script, out = ps_quote(str(folder / "script.txt")), ps_quote(str(folder / "out.txt"))
        digest = hashlib.sha256(encoded.encode("ascii")).hexdigest()
        inner = (
            f"$t=[IO.File]::ReadAllText({script});"
            "$h=[BitConverter]::ToString([Security.Cryptography.SHA256]::Create()"
            ".ComputeHash([Text.Encoding]::ASCII.GetBytes($t))).Replace('-','');"
            f"if ($h -ne '{digest}') {{exit 3}};"
            "$s=[Text.Encoding]::Unicode.GetString([Convert]::FromBase64String($t));"
            "$r=try {& ([scriptblock]::Create($s))} catch {$_.Exception.Message};"
            f"[IO.File]::WriteAllLines({out},[string[]]@($r))"
        )
        outer = (
            "$ErrorActionPreference='Stop';"
            f"New-Item -ItemType Directory -Path {ps_quote(str(folder))} | Out-Null;"
            f"try {{[IO.File]::WriteAllText({script},'{encoded}');"
            "Start-Process powershell -Verb RunAs -Wait -WindowStyle Hidden -ArgumentList "
            f"'-NoProfile -NonInteractive -EncodedCommand {encode_ps(inner)}';"
            f"Get-Content -LiteralPath {out}}}"
            " catch {" + emit("@{error='not run as administrator: ' + $_.Exception.Message}") + "}"
            f" finally {{Remove-Item -LiteralPath {ps_quote(str(folder))} -Recurse -Force}}"
        )
        return ["powershell", "-NoProfile", "-NonInteractive", "-Command", outer]


def route(manifest: Manifest, host: str, here: str | None, admin: bool = False) -> Route:
    """The way to `host` from `here`. `admin`: the script needs an administrator, which
    an SSH login is anyway and this PC has to ask for."""
    if host != here:
        return Route(manifest.hosts[host].ssh_target)
    return Elevated() if admin else Here()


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
        raise RemoteError(f"{rt.label} exit {code}: {tail}") from None
