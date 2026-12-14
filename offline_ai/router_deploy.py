"""Put the failover router on each client PC and keep it running at logon.

`router.py` is one stdlib-only file, so a client needs Python and nothing from this
repo. Per client this copies `router.py` and its `router.json` (backends in
`fallback_order`) to `<store>\\run`, then registers `offline-ai-router`: a logon task in
the user's own session that runs it with `pythonw` (no window), with the battery flags
so a laptop on battery still starts it.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path, PureWindowsPath
from typing import Any

from offline_ai import remote
from offline_ai.manifest import Manifest

ROUTER_SOURCE = Path(__file__).with_name("router.py")
TASK = "offline-ai-router"


def router_config(manifest: Manifest) -> dict[str, Any]:
    backends: list[dict[str, str]] = []
    for name in manifest.fallback_order:
        role = manifest.roles[name]
        ip = manifest.hosts[role.host].tailscale_ip
        backends.append({"name": name, "url": f"http://{ip}:{role.port}"})
    return {"listen": "127.0.0.1", "port": manifest.router_port, "backends": backends}


def run_dir(manifest: Manifest) -> str:
    return str(PureWindowsPath(manifest.store_root) / "run")


def router_url(manifest: Manifest) -> str:
    return f"http://127.0.0.1:{manifest.router_port}"


def copy_local(manifest: Manifest, target_dir: Path) -> list[Path]:
    """This PC: write router.py and router.json straight into the store."""
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROUTER_SOURCE, target_dir / "router.py")
    (target_dir / "router.json").write_text(
        json.dumps(router_config(manifest), indent=2), encoding="utf-8"
    )
    return [target_dir / "router.py", target_dir / "router.json"]


def mkdir_script(path: str) -> str:
    return (
        f"New-Item -ItemType Directory -Force -Path {remote.ps_quote(path)} | Out-Null;"
        + remote.emit("@{ok=$true}")
    )


def register_script(manifest: Manifest) -> str:
    """Find pythonw beside the user's Python, register the logon task, start it now."""
    folder = run_dir(manifest)
    script = str(PureWindowsPath(folder) / "router.py")
    config = str(PureWindowsPath(folder) / "router.json")
    return (
        "$ErrorActionPreference='Stop';try {"
        "$py=(Get-Command python).Source;"
        "$base=(& $py -c 'import sys; print(sys.base_prefix)').Trim();"
        "$pyw=Join-Path $base 'pythonw.exe';"
        "if (-not (Test-Path -LiteralPath $pyw)) { throw ('no pythonw.exe at ' + $pyw) };"
        f"$name={remote.ps_quote(TASK)};"
        f"Stop-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue;"
        f"$arg='\"' + {remote.ps_quote(script)} + '\" --config \"' + {remote.ps_quote(config)} + '\"';"
        f"$a=New-ScheduledTaskAction -Execute $pyw -Argument $arg -WorkingDirectory {remote.ps_quote(folder)};"
        "$t=New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME;"
        "$pr=New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive;"
        "$s=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries"
        " -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)"
        " -MultipleInstances IgnoreNew;"
        "Register-ScheduledTask -TaskName $name -Action $a -Trigger $t -Principal $pr -Settings $s -Force | Out-Null;"
        "Start-ScheduledTask -TaskName $name;"
        + remote.emit("@{registered=$name;pythonw=$pyw}")
        + "} catch {"
        + remote.emit("@{error=$_.Exception.Message}")
        + "}"
    )


def status_script(manifest: Manifest) -> str:
    url = router_url(manifest) + "/router/status"
    return (
        "try {"
        f"$r=Invoke-RestMethod -Uri {remote.ps_quote(url)} -TimeoutSec 5;"
        + remote.emit("@{running=$true;backends=$r.backends}")
        + "} catch {"
        + remote.emit("@{running=$false;error=$_.Exception.Message}")
        + "}"
    )
