"""Put the failover router on each client PC and keep it running at logon.

`router.py` is one stdlib-only file, so a client needs Python and nothing from this
repo. Per client this copies `router.py` and its `router.json` (each endpoint's chain
from `[endpoints]`) to `<store>\\run`, then registers `offline-ai-router`: a logon task in
the user's own session that runs it with `pythonw` (no window), with the battery flags
so a laptop on battery still starts it.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path, PureWindowsPath
from typing import Any

from offline_ai import remote
from offline_ai.manifest import CHAT, EXTERNAL, PLACEHOLDER, Manifest

ROUTER_SOURCE = Path(__file__).with_name("router.py")
TASK = "offline-ai-router"


def backend(manifest: Manifest, name: str) -> dict[str, Any]:
    """One chain member as the router sees it: a server of ours, or a cloud API."""
    if name in manifest.roles:
        role = manifest.roles[name]
        ip = manifest.hosts[role.host].tailscale_ip
        local = {"name": name, "url": f"http://{ip}:{role.port}", "provider": "local"}
        if role.engine == EXTERNAL:
            local["model"] = role.model  # that app's own name for it
        return local
    p = manifest.providers[name]
    if p.kind == PLACEHOLDER:
        return {"name": name, "url": "", "provider": PLACEHOLDER}  # the router answers it
    return {
        "name": name,
        "url": p.url,
        "provider": p.kind,
        "model": p.model,
        "key_env": p.key_env,  # the variable's name only: the key stays in the environment
        "drop_fields": list(p.drop_fields),
    }


def router_config(manifest: Manifest) -> dict[str, Any]:
    endpoints = {
        name: [backend(manifest, member) for member in chain]
        for name, chain in manifest.endpoints.items()
    }
    return {
        "listen": "127.0.0.1",
        "port": manifest.router_port,
        "default": CHAT,
        "endpoints": endpoints,
    }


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


def find_pythonw_script() -> str:
    """PowerShell that sets `$pyw` to the pythonw.exe the logon task should run, or throws.

    An SSH login cannot follow uv's `cpython-3.14-...` junctions (Windows refuses it
    junctions a plain user made), so uv's `python.exe` on PATH fails there. The task runs
    in the user's own session, which can, and the junction survives a patch upgrade that
    deletes the versioned folder. So check the junction's target and register the junction.
    Without uv, ask the Python on PATH.
    """
    return (
        "$u=@(Get-ChildItem ($env:APPDATA+'\\uv\\python') -Directory -ErrorAction SilentlyContinue|"
        "Where-Object {$_.LinkType -eq 'Junction' -and $_.Name -match '^cpython-(3\\.\\d+)-' -and "
        "[version]$Matches[1] -ge [version]'3.12' -and "
        "(Test-Path -LiteralPath (Join-Path @($_.Target)[0] 'pythonw.exe'))}|"
        "Sort-Object {[version]($_.Name -split '-')[1]});"
        "if ($u) {$pyw=Join-Path $u[-1].FullName 'pythonw.exe'} else {"
        "$py=Get-Command python -ErrorAction SilentlyContinue;"
        "$base=if ($py) {& $py.Source -c 'import sys; print(sys.base_prefix)'};"
        "if (-not $base) {throw 'no uv Python 3.12+ and no working python on PATH'};"
        "$pyw=Join-Path \"$base\".Trim() 'pythonw.exe';"
        "if (-not (Test-Path -LiteralPath $pyw)) {throw ('no pythonw.exe at ' + $pyw)}};"
    )


def wait_script(manifest: Manifest) -> str:
    """PowerShell that throws unless the started router answers within about 20 s.

    With nobody logged on the task cannot start yet, which is not a failed install.
    """
    url = remote.ps_quote(router_url(manifest) + "/router/status")
    return (
        "$up=$false;$on=[bool](Get-Process explorer -ErrorAction SilentlyContinue);"
        "for ($i=0;$on -and -not $up -and $i -lt 20;$i++) {Start-Sleep 1;"
        f"try {{$null=Invoke-RestMethod -Uri {url} -TimeoutSec 5;$up=$true}} catch {{}}}};"
        "if ($on -and -not $up) {throw ('registered, but the router does not answer; ran ' + $pyw)};"
    )


def register_script(manifest: Manifest) -> str:
    """Register the logon task, start it now and wait for the router to answer."""
    folder = run_dir(manifest)
    script = str(PureWindowsPath(folder) / "router.py")
    config = str(PureWindowsPath(folder) / "router.json")
    return (
        "$ErrorActionPreference='Stop';try {"
        + find_pythonw_script()
        + f"$name={remote.ps_quote(TASK)};"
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
        + wait_script(manifest)
        + remote.emit("@{registered=$name;pythonw=$pyw;answering=$up}")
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
