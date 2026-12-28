"""Install llama.cpp from the cached zip and run one llama-server per role, per host.

The engine is a role's `engine`. `llama.cpp` is the one this module launches; another
runtime is added as another engine value with its own `server_args`-style builder and a
branch in `launched`. `external` covers a server some other app already runs.

Everything here builds PowerShell that `offline_ai.remote` runs on the host over SSH,
so a host needs no Python. Per role it installs:

- a **launcher** (`<store>\\run\\<role>.ps1`) that waits for the host's Tailscale IP,
  starts `llama-server` bound to that IP alone, stops it while a `yield_to` program
  runs (a game on the GPU desktop), restarts it after a crash with a back-off, and keeps the
  last two stderr logs under `<store>\\logs`;
- a **scheduled task** `offline-ai-<role>` that runs the launcher, survives a laptop on
  battery, and has no time limit. It starts at boot as SYSTEM. A role with
  `autostart = false` has no trigger and runs as the person's own account with ordinary
  rights, so that person can start and stop it with no administrator prompt. It must not
  be SYSTEM: the launcher is a file any program of that account may edit;
- a **firewall rule** opening the port to the Tailscale range (100.64.0.0/10) only.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import PureWindowsPath

from offline_ai import remote
from offline_ai.manifest import LLAMA_CPP, Artifact, Manifest, Role, remote_path

TASK_PREFIX = "offline-ai-"
TAILSCALE_RANGE = "100.64.0.0/10"
ACTIONS = ("start", "stop", "status", "remove")
ADMIN_ACTIONS = ("install", "register", "remove")  # they change tasks and firewall rules


def install_dir(manifest: Manifest, host: str) -> str:
    zips = manifest.llama_zips(host)
    version = zips[0].version
    build = manifest.hosts[host].build
    return str(PureWindowsPath(manifest.store_root) / "llama.cpp" / f"{version}-{build}")


def server_exe(manifest: Manifest, host: str) -> str:
    return str(PureWindowsPath(install_dir(manifest, host)) / "llama-server.exe")


def launched(role: Role) -> bool:
    """Whether this module installs and runs the role's server. An `external` role is
    served by an app that keeps its own (Ollama, LM Studio, vLLM...): the router and the
    health check still reach it, but nothing here touches it."""
    return role.engine == LLAMA_CPP


def placement_args(model: Artifact, role: Role, build: str) -> list[str]:
    """Where the layers go. The model's own placement wins; else `--fit`, by default on,
    fills the GPU up to the role's margin."""
    if build != "cuda":
        return ["--n-gpu-layers", "0"]
    args: list[str] = []
    if model.gpu_layers:
        args += ["--n-gpu-layers", model.gpu_layers]
    if model.n_cpu_moe:
        args += ["--n-cpu-moe", str(model.n_cpu_moe)]
    if role.fit_target_mib and not args:
        args += ["--fit-target", str(role.fit_target_mib)]
    return args


def server_args(manifest: Manifest, role: Role) -> list[str]:
    """llama-server's flags: the role's placement and job, the model's own settings.
    The role's `args` come last, so a job flag overrides the model's on that one server."""
    if not launched(role):
        raise ValueError(f"roles.{role.name}: engine {role.engine!r} is not launched here")
    host = manifest.hosts[role.host]
    model = manifest.artifact(role.model)
    args = [
        "--model",
        remote_path(manifest, model),
        "--alias",
        role.name,
        "--host",
        host.tailscale_ip,
        "--port",
        str(role.port),
        "--ctx-size",
        str(manifest.ctx_of(role)),
        "--threads",
        str(role.threads or host.threads),
    ]
    args += placement_args(model, role, host.build)
    if model.chat_template:
        args += ["--chat-template", model.chat_template]
    return args + list(model.args) + list(role.args)


def command_line(args: Sequence[str]) -> str:
    """Join for Start-Process -ArgumentList: quote what has spaces or is empty."""
    out = []
    for a in args:
        if '"' in a:
            raise ValueError(f"argument with a double quote cannot be passed safely: {a!r}")
        out.append(f'"{a}"' if (" " in a or not a) else a)
    return " ".join(out)


def task_name(role: Role) -> str:
    return TASK_PREFIX + role.name


def _wrap(body: str) -> str:
    """Run `body`, turning any terminating error into an emitted {error: ...}."""
    return (
        "$ErrorActionPreference='Stop';try {"
        + body
        + "} catch {"
        + remote.emit("@{error=$_.Exception.Message}")
        + "}"
    )


def install_script(manifest: Manifest, host: str) -> str:
    """Unpack this host's llama.cpp zips into a versioned folder, once."""
    zips = manifest.llama_zips(host)
    target = install_dir(manifest, host)
    want = ",".join(z.sha256 or z.file for z in zips)
    listed = ",".join(remote.ps_quote(remote_path(manifest, z)) for z in zips)
    return _wrap(
        f"$dir={remote.ps_quote(target)};$marker=Join-Path $dir '.installed';"
        f"$want={remote.ps_quote(want)};"
        "if ((Test-Path -LiteralPath $marker) -and ((Get-Content -LiteralPath $marker -Raw).Trim() -eq $want)) {"
        + remote.emit("@{changed=$false;dir=$dir}")
        + ";return};"
        # Only what runs now is started again: a role that is off stays off.
        f"$tasks=@(Get-ScheduledTask -TaskName '{TASK_PREFIX}*' -ErrorAction SilentlyContinue"
        " | Where-Object State -eq 'Running');"
        "$tasks | Stop-ScheduledTask -ErrorAction SilentlyContinue;"
        "Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like ($dir + '*') }"
        " | Stop-Process -Force;"
        "$tmp=Join-Path $env:TEMP ('offline-ai-' + [guid]::NewGuid());"
        f"foreach ($z in @({listed})) {{"
        " if (-not (Test-Path -LiteralPath $z)) { throw ('missing ' + $z + ': run scripts/distribute.py') };"
        " Expand-Archive -LiteralPath $z -DestinationPath $tmp -Force };"
        "New-Item -ItemType Directory -Force -Path $dir | Out-Null;"
        "Get-ChildItem -LiteralPath $tmp -Recurse -File | Copy-Item -Destination $dir -Force;"
        "Remove-Item -LiteralPath $tmp -Recurse -Force;"
        "if (-not (Test-Path -LiteralPath (Join-Path $dir 'llama-server.exe'))) { throw 'no llama-server.exe in the zips' };"
        "Set-Content -LiteralPath $marker -Value $want;"
        "$tasks | Start-ScheduledTask -ErrorAction SilentlyContinue;"
        + remote.emit("@{changed=$true;dir=$dir}")
    )


LAUNCHER = r"""# offline-ai launcher for role {role}. Generated by offline_ai/serve.py: edit models.toml, not this.
$ErrorActionPreference = 'Continue'
$exe = {exe}
$argline = {argline}
$ip = {ip}
$yield = @({yield_names})
$priority = {priority}
$logdir = {logdir}
$log = Join-Path $logdir '{role}.log'
$events = Join-Path $logdir '{role}.events.log'
New-Item -ItemType Directory -Force -Path $logdir | Out-Null
function Note($m) {{ Add-Content -LiteralPath $events -Value ((Get-Date -Format s) + ' ' + $m) }}
function Busy {{ if ($yield.Count -eq 0) {{ return $null }}; Get-Process -Name $yield -ErrorAction SilentlyContinue | Select-Object -First 1 }}
$ask = {askfile}
Remove-Item -LiteralPath $ask -ErrorAction SilentlyContinue
Note 'launcher up'
while ($true) {{
  $game = Busy
  if ($game) {{ Start-Sleep -Seconds 15; continue }}
  if (-not (Get-NetIPAddress -IPAddress $ip -ErrorAction SilentlyContinue)) {{ Start-Sleep -Seconds 10; continue }}
  if (Test-Path -LiteralPath $log) {{ Move-Item -LiteralPath $log -Destination ($log + '.1') -Force }}
  $started = Get-Date
  $p = Start-Process -FilePath $exe -ArgumentList $argline -NoNewWindow -PassThru -RedirectStandardError $log -RedirectStandardOutput ($log + '.out')
  Set-Content -LiteralPath {pidfile} -Value $p.Id
  try {{ $p.PriorityClass = $priority }} catch {{}}
  Note ('started pid ' + $p.Id)
  while (-not $p.HasExited) {{
    $game = Busy
    if ($game) {{ Note ('yielding to ' + $game.Name); Stop-Process -Id $p.Id -Force; break }}
    if (Test-Path -LiteralPath $ask) {{ Stop-Process -Id $p.Id -Force; $p.WaitForExit(); Remove-Item -LiteralPath $ask; Note 'stopped on request'; exit 0 }}
    Start-Sleep -Seconds 2
  }}
  $p.WaitForExit()
  Note ('exited with ' + $p.ExitCode)
  if (((Get-Date) - $started).TotalSeconds -lt 60) {{ Start-Sleep -Seconds 60 }} else {{ Start-Sleep -Seconds 5 }}
}}
"""


def launcher_script(manifest: Manifest, role: Role) -> str:
    q = remote.ps_quote
    store = PureWindowsPath(manifest.store_root)
    names = ",".join(q(PureWindowsPath(y).stem) for y in role.yield_to)
    return LAUNCHER.format(
        role=role.name,
        exe=q(server_exe(manifest, role.host)),
        argline=q(command_line(server_args(manifest, role))),
        ip=q(manifest.hosts[role.host].tailscale_ip),
        yield_names=names,
        priority=q(role.priority),
        logdir=q(str(store / "logs")),
        pidfile=q(pid_path(manifest, role)),
        askfile=q(ask_path(manifest, role)),
    )


def launcher_path(manifest: Manifest, role: Role) -> str:
    return str(PureWindowsPath(manifest.store_root) / "run" / f"{role.name}.ps1")


def pid_path(manifest: Manifest, role: Role) -> str:
    """Where the launcher writes its server's process id."""
    return str(PureWindowsPath(manifest.store_root) / "logs" / f"{role.name}.pid")


def ask_path(manifest: Manifest, role: Role) -> str:
    """The file whose appearance asks the role's launcher to stop its server and end."""
    return str(PureWindowsPath(manifest.store_root) / "logs" / f"{role.name}.stop")


def alive_script(manifest: Manifest, role: Role) -> str:
    """`$pidf`, and `Alive`: whether the process the launcher last started still runs."""
    return (
        f"$pidf={remote.ps_quote(pid_path(manifest, role))};"
        "function Alive {if (-not (Test-Path -LiteralPath $pidf)) {return $false};"
        "$i=[int](Get-Content -LiteralPath $pidf -TotalCount 1);"
        "(Get-Process -Id $i -ErrorAction SilentlyContinue).Name -eq 'llama-server'};"
    )


def ask_script(manifest: Manifest, role: Role) -> str:
    """Have the launcher end its server, before its task is stopped. Windows refuses a
    person without an administrator token to end it, even one running as themselves;
    its own parent may. A SYSTEM role is stopped by an administrator, who needs no help."""
    if role.autostart:
        return ""
    return (
        alive_script(manifest, role) + f"$ask={remote.ps_quote(ask_path(manifest, role))};"
        "if (Alive) {Set-Content -LiteralPath $ask -Value 1;"
        "for ($n=0;$n -lt 60 -and (Alive);$n++) {Start-Sleep -Milliseconds 250};"
        "Remove-Item -LiteralPath $ask -ErrorAction SilentlyContinue};"
    )


def memory_script(role: Role) -> str:
    """Throw when the PC this runs on has less free memory than the role needs. The free
    figure is rounded down, so it never reads as the amount that was asked for."""
    if not role.min_free_gb:
        return ""
    need = f"{role.min_free_gb:g}"
    return (
        "$free=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB;"  # KB to GB
        f"if ($free -lt {need}) {{throw ('Only ' + [math]::Floor($free*10)/10 +"
        f" ' GB of memory is free on {role.host} and the {role.name} model needs {need} GB,"
        " so it was not started; closing programs on that PC makes room.')};"
    )


def start_script(manifest: Manifest, role: Role) -> str:
    """Start the task, but never a second copy beside a server that outlived its launcher
    (two of them fill this PC's memory), nor a first one where there is no room for it.

    A role already up, or whose launcher is, skips the memory check: its own memory is what
    is missing from the free figure, and starting it again changes nothing.
    `register_script` has no such check: it starts only what it has just stopped, whose
    memory that gave back, and refusing there would turn off a model that was working.
    """
    name = remote.ps_quote(task_name(role))
    start = f"Start-ScheduledTask -TaskName {name};"
    memory = memory_script(role)
    if role.autostart and not memory:
        return start
    script = alive_script(manifest, role) + (
        f"$up=Alive;$on=(Get-ScheduledTask -TaskName {name}).State -eq 'Running';"
    )
    if not role.autostart:
        script += (
            "if ($up -and -not $on) {throw 'a server from before still runs with nothing in charge of it;"
            f" python scripts/serve.py register --role {role.name} clears it'}};"
        )
    if memory:
        script += f"if (-not $up -and -not $on) {{{memory}}};"
    return script + start


def kill_script(manifest: Manifest, role: Role) -> str:
    """End the role's server, or throw: stopping its task leaves the server running.

    Without an administrator Windows shows no command line for it, so the port in that
    alone finds nothing; the launcher's pid file does, checked to be a llama-server still.
    """
    port = role.port
    return (
        "$k=@(Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" -ErrorAction SilentlyContinue"
        f" | Where-Object {{ $_.CommandLine -like '*--port {port} *' -or $_.CommandLine -like '*--port {port}' }}"
        " | ForEach-Object { $_.ProcessId });"
        f"$f={remote.ps_quote(pid_path(manifest, role))};"
        "if (Test-Path -LiteralPath $f) {$k+=[int](Get-Content -LiteralPath $f -TotalCount 1)};"
        "$k=@($k | Where-Object { (Get-Process -Id $_ -ErrorAction SilentlyContinue).Name -eq 'llama-server' }"
        " | Select-Object -Unique);"
        "foreach ($i in $k) {Stop-Process -Id $i -Force;"
        "Wait-Process -Id $i -Timeout 20 -ErrorAction SilentlyContinue;"
        "if (Get-Process -Id $i -ErrorAction SilentlyContinue) {throw ('llama-server ' + $i + ' did not stop')}};"
    )


def needs_admin(role: Role, action: str) -> bool:
    """Whether `action` needs an administrator: always for a SYSTEM task, which nobody
    else can even see, and for a person's own task only to change what is installed."""
    return role.autostart or action in ADMIN_ACTIONS


def principal_args(role: Role) -> str:
    """Who the role's task runs as. S4U: no stored password, no window, no logon needed."""
    if role.autostart:
        return "-UserId 'SYSTEM' -LogonType ServiceAccount -RunLevel Highest"
    return "-UserId $env:USERNAME -LogonType S4U -RunLevel Limited"


def grant_script(role: Role) -> str:
    """Let the person's account read and run (and so stop) its own role's task."""
    if role.autostart:
        return ""
    return (
        "$sid=[Security.Principal.WindowsIdentity]::GetCurrent().User.Value;"
        "$sv=New-Object -ComObject Schedule.Service;$sv.Connect();"
        "$sv.GetFolder('\\').GetTask($name).SetSecurityDescriptor("
        "'D:(A;;FA;;;BA)(A;;FA;;;SY)(A;;GRGX;;;' + $sid + ')',0);"
    )


def register_script(manifest: Manifest, role: Role) -> str:
    launcher = launcher_script(manifest, role)
    if "\n'@" in launcher:
        raise ValueError("launcher text would end the here-string early")
    path = launcher_path(manifest, role)
    name = task_name(role)
    # Without autostart: no trigger, and started again only if it was running.
    trigger = " -Trigger (New-ScheduledTaskTrigger -AtStartup)" if role.autostart else ""
    wanted = (
        "$true"
        if role.autostart
        else "((Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue).State -eq 'Running')"
    )
    return _wrap(
        f"$launcher={remote.ps_quote(path)};$name={remote.ps_quote(name)};$run={wanted};"
        "New-Item -ItemType Directory -Force -Path (Split-Path -Parent $launcher) | Out-Null;"
        # A here-string must open at the end of a line and close at the start of one; the
        # newline after its close ends the statement.
        "Set-Content -LiteralPath $launcher -Encoding UTF8 -Value @'\n" + launcher + "\n'@\n"
        "Stop-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue;"
        + kill_script(manifest, role)
        + "Remove-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue;"
        f"New-NetFirewallRule -DisplayName $name -Direction Inbound -Protocol TCP -LocalPort {role.port}"
        f" -RemoteAddress {TAILSCALE_RANGE} -Action Allow -Profile Any | Out-Null;"
        "$a=New-ScheduledTaskAction -Execute 'powershell.exe' -Argument"
        " ('-NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File \"' + $launcher + '\"');"
        f"$pr=New-ScheduledTaskPrincipal {principal_args(role)};"
        "$s=New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries"
        " -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1)"
        " -StartWhenAvailable -MultipleInstances IgnoreNew;"
        f"Register-ScheduledTask -TaskName $name -Action $a{trigger} -Principal $pr -Settings $s -Force | Out-Null;"
        + grant_script(role)
        + "if ($run) { Start-ScheduledTask -TaskName $name };"
        + remote.emit("@{registered=$name;launcher=$launcher;started=[bool]$run}")
    )


def control_script(manifest: Manifest, role: Role, action: str) -> str:
    """start, stop, status or remove one role's task on its host."""
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r}")
    name = remote.ps_quote(task_name(role))
    status = (
        f"$t=Get-ScheduledTask -TaskName {name} -ErrorAction SilentlyContinue;"
        f"$l=@(Get-NetTCPConnection -LocalPort {role.port} -State Listen -ErrorAction SilentlyContinue).Count -gt 0;"
        + remote.emit("@{task=[bool]$t;state=[string]$t.State;listening=$l}")
    )
    body = {
        "start": start_script(manifest, role),
        "stop": ask_script(manifest, role)
        + f"Stop-ScheduledTask -TaskName {name} -ErrorAction SilentlyContinue;"
        + kill_script(manifest, role)
        # Its port outlives it by a moment; still open after that, something else has it.
        + f"for ($n=0;$n -lt 20 -and (Get-NetTCPConnection -LocalPort {role.port} -State Listen"
        " -ErrorAction SilentlyContinue);$n++) {Start-Sleep -Milliseconds 250};"
        f"if ($n -eq 20) {{throw 'stopped the task, but port {role.port} still answers'}};",
        "remove": f"Stop-ScheduledTask -TaskName {name} -ErrorAction SilentlyContinue;"
        + kill_script(manifest, role)
        + f"Unregister-ScheduledTask -TaskName {name} -Confirm:$false -ErrorAction SilentlyContinue;"
        f"Remove-NetFirewallRule -DisplayName {name} -ErrorAction SilentlyContinue;",
        "status": "",
    }[action]
    return _wrap(body + status)
