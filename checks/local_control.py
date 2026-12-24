#!/usr/bin/env python3
"""Can this PC check and start its own model with no other PC and no admin rights?

The measurement behind `checks/local-control-without-relay.toml`. It runs the real
`serve.py status` path for each model on this PC that a person starts, and reads who may
start its task. Read-only: it starts and stops nothing. Stdlib only.

    python checks/local_control.py
"""

from __future__ import annotations

import importlib.util
import socket
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import manifest, remote, serve  # noqa: E402 - needs the repo root on sys.path first

OVER_THE_NETWORK = {"ssh", "scp"}


def load_cli() -> ModuleType:
    spec = importlib.util.spec_from_file_location("serve_cli", REPO_ROOT / "scripts" / "serve.py")
    if spec is None or spec.loader is None:
        raise ImportError("scripts/serve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def may_start_script(role: manifest.Role) -> str:
    """Whether the task's permissions let this account run it (FILE_EXECUTE, 0x20)."""
    name = remote.ps_quote(serve.task_name(role))
    return (
        "$ErrorActionPreference='Stop';$may=$false;try {"
        "$me=[Security.Principal.WindowsIdentity]::GetCurrent().User;"
        "$sv=New-Object -ComObject Schedule.Service;$sv.Connect();"
        f"$sddl=$sv.GetFolder('\\').GetTask({name}).GetSecurityDescriptor(4);"
        "$sd=New-Object Security.AccessControl.RawSecurityDescriptor($sddl);"
        "foreach ($ace in $sd.DiscretionaryAcl) {"
        "if ($ace.SecurityIdentifier -eq $me -and ($ace.AccessMask -band 0x20)) {$may=$true}}"
        "} catch {};" + remote.emit("@{may=$may}")
    )


def measure(
    m: manifest.Manifest, here: str | None, runner: remote.Runner = remote.run_cmd
) -> dict[str, int]:
    roles = [r for r in m.roles_on(here) if serve.launched(r) and not r.autostart] if here else []
    used: list[str] = []

    def recording(argv: list[str], timeout: float) -> tuple[int, str]:
        used.append(argv[0])
        return runner(argv, timeout)

    cli = load_cli()
    results = cli.act(m, "status", roles, here, recording)
    denied = 0
    for role in roles:
        found = remote.run_ps(remote.Here(), may_start_script(role), 60, runner)
        denied += not (isinstance(found, dict) and found.get("may"))
    return {
        "other_pcs_used": sum(name in OVER_THE_NETWORK for name in used),
        "status_failures": len(cli.failed(results)),
        "models_the_owner_cannot_start": denied,
        "models_checked": len(roles),
    }


def main() -> int:
    m = manifest.load()
    for name, value in measure(m, manifest.this_host(m, socket.gethostname())).items():
        print(f"{name} = {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
