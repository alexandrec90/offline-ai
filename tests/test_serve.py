"""`offline_ai.serve` and `scripts/serve.py`: llama-server flags, the scripts, the CLI."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import load_script, manifest_data

from offline_ai import healthcheck, manifest, remote, serve


@pytest.fixture(scope="module")
def real():
    return manifest.load()


def _decode(argv: list[str]) -> str:
    return base64.b64decode(argv[-1].rsplit(" ", 1)[1]).decode("utf-16-le")


def test_main_binds_tailscale_and_lets_fit_place_layers(real):
    role = real.roles["main"]
    model = real.artifact(role.model)  # read, not spelled: which model it is may change
    args = serve.server_args(real, role)
    joined = " ".join(args)
    assert "--host 100.64.0.1 --port 8082" in joined
    assert "--fit-target 1536" in joined and "--n-gpu-layers" not in joined
    assert f"--ctx-size {role.ctx or model.ctx}" in joined and "--threads 6" in joined
    assert "--temp" in model.args and " ".join(model.args) in joined  # the model's sampling
    assert args[args.index("--model") + 1] == rf"C:\offline-ai\models\{model.file}"


def test_cpu_roles_keep_layers_off_any_gpu_and_inherit_host_threads(real):
    fb = serve.server_args(real, real.roles["fallback"])
    assert fb[fb.index("--n-gpu-layers") + 1] == "0"
    emb = replace(real.roles["embed"], threads=0)
    e = serve.server_args(real, emb)
    assert e[e.index("--threads") + 1] == str(real.hosts["cpu-desktop"].threads)
    assert "--embedding" in e


def test_install_dir_is_versioned_per_build(real):
    assert serve.install_dir(real, "gpu-desktop") == r"C:\offline-ai\llama.cpp\b13269-cuda"
    assert serve.install_dir(real, "cpu-desktop").endswith("b13269-cpu")
    assert serve.server_exe(real, "laptop").endswith(r"b13269-cpu\llama-server.exe")


def test_every_script_fits_one_command_line_even_elevated(real):
    here = "gpu-desktop"
    for role in real.roles.values():
        rt = remote.route(real, role.host, here, admin=True)
        for script in (serve.register_script(real, role), serve.control_script(real, role, "stop")):
            argv = rt.argv(remote.ps_command(script))
            assert len(argv[-1]) < 32_000, role.name
    for host in {r.host for r in real.roles.values()}:
        remote.ps_command(serve.install_script(real, host))


def test_command_line_quotes_spaces_and_refuses_double_quotes():
    assert serve.command_line(["-m", r"C:\a b\m.gguf", "", "x"]) == r'-m "C:\a b\m.gguf" "" x'
    with pytest.raises(ValueError):
        serve.command_line(['a"b'])


def test_no_program_unloads_main(real):
    """The owner starts and stops it, and wants no exception for a game (2026-12-24)."""
    assert "$yield = @()" in serve.launcher_script(real, real.roles["main"])


def test_a_persons_own_task_runs_as_them_with_ordinary_rights(real):
    """As SYSTEM, a launcher any program can edit plus a start needing no prompt would
    hand every program administrator rights."""
    script = serve.register_script(real, real.roles["main"])
    who = serve.principal_args(real.roles["main"])
    assert who == "-UserId $env:USERNAME -LogonType S4U -RunLevel Limited" and who in script
    assert "SYSTEM" not in script and "Highest" not in script
    assert "(A;;GRGX;;;' + $sid + ')" in serve.grant_script(real.roles["main"])
    assert serve.grant_script(real.roles["main"]) in script
    assert "'SYSTEM'" in serve.principal_args(real.roles["embed"])
    assert serve.grant_script(real.roles["embed"]) == ""


def test_needs_admin_only_to_change_what_is_installed_or_touch_a_system_task(real):
    main, embed = real.roles["main"], real.roles["embed"]
    assert not any(serve.needs_admin(main, a) for a in ("start", "stop", "status"))
    assert all(serve.needs_admin(main, a) for a in ("install", "register", "remove"))
    assert serve.needs_admin(embed, "status")


def test_launcher_yields_to_a_named_program_and_waits_for_the_ip(real):
    text = serve.launcher_script(real, replace(real.roles["main"], yield_to=("Game.exe",)))
    assert "$yield = @('Game')" in text
    assert "$ip = '100.64.0.1'" in text and "Get-NetIPAddress" in text
    assert "$priority = 'BelowNormal'" in text
    assert r"C:\offline-ai\llama.cpp\b13269-cuda\llama-server.exe" in text
    assert "{" in text and "{{" not in text  # format() escapes resolved
    fb = serve.launcher_script(real, real.roles["fallback"])
    assert "$yield = @()" in fb


def test_register_script_installs_launcher_firewall_and_system_task(real):
    role = real.roles["autocomplete"]
    script = serve.register_script(real, role)
    assert r"C:\offline-ai\run\autocomplete.ps1" in script
    assert "-LocalPort 8012" in script and "-RemoteAddress 100.64.0.0/10" in script
    assert "-UserId 'SYSTEM'" in script and "-AtStartup" in script
    assert "-AllowStartIfOnBatteries -DontStopIfGoingOnBatteries" in script
    assert "@'\n# offline-ai launcher for role autocomplete" in script
    assert "\n'@\nStop-ScheduledTask" in script


def test_a_role_without_autostart_has_no_trigger_and_is_not_started(real):
    """The owner wants `main` off by default (2026-12-24): registering it must not undo that."""
    main = real.roles["main"]
    assert main.autostart is False
    script = serve.register_script(real, main)
    assert "-AtStartup" not in script and "-Trigger" not in script
    assert ".State -eq 'Running');" in script  # one running now is started again
    assert "if ($run) { Start-ScheduledTask -TaskName $name }" in script
    on = serve.register_script(real, replace(main, autostart=True))
    assert "-Trigger (New-ScheduledTaskTrigger -AtStartup)" in on and "$run=$true;" in on


def test_installing_llama_cpp_starts_again_only_what_was_running(real):
    script = serve.install_script(real, "gpu-desktop")
    assert "| Where-Object State -eq 'Running');$tasks | Stop-ScheduledTask" in script


def test_quoted_values_cannot_close_the_here_string(real):
    """Every value enters the launcher through ps_quote, which doubles `'`: safe."""
    role = replace(real.roles["fallback"], args=("\n'@",))
    script = serve.register_script(real, role)
    assert "\n''@" in script and script.count("\n'@\n") == 1


def test_register_script_refuses_a_template_that_would_close_the_here_string(real, monkeypatch):
    monkeypatch.setattr(serve, "LAUNCHER", serve.LAUNCHER + "\n'@ oops\n")
    with pytest.raises(ValueError, match="here-string"):
        serve.register_script(real, real.roles["fallback"])


def test_install_script_is_idempotent_and_names_the_zips(real):
    script = serve.install_script(real, "gpu-desktop")
    assert r"C:\offline-ai\cache\llama-b13269-bin-win-cuda-13.5-x64.zip" in script
    assert r"C:\offline-ai\cache\cudart-llama-bin-win-cuda-13.5-x64.zip" in script
    assert ".installed" in script and "changed=$false" in script
    assert "run scripts/distribute.py" in script
    assert script.startswith("$ErrorActionPreference='Stop';try {")


@pytest.mark.parametrize(
    ("action", "needle"),
    [
        ("start", "Start-ScheduledTask"),
        ("stop", "Stop-Process"),
        ("remove", "Unregister-ScheduledTask"),
        ("status", "Get-NetTCPConnection -LocalPort 8082"),
    ],
)
def test_control_script(real, action, needle):
    script = serve.control_script(real, real.roles["main"], action)
    assert needle in script and "'offline-ai-main'" in script and remote.MARKER in script


def test_stop_finds_the_server_by_the_pid_its_launcher_wrote(real):
    """Seen 2026-12-24: with no administrator the command line is hidden, so stop matched
    nothing, said ok, and left 7 GB in use."""
    main = real.roles["main"]
    path = serve.pid_path(real, main)
    assert path == r"C:\offline-ai\logs\main.pid"
    assert f"Set-Content -LiteralPath '{path}' -Value $p.Id" in serve.launcher_script(real, main)
    assert f"$f='{path}'" in serve.kill_script(real, main)
    stop = serve.control_script(real, main, "stop")
    assert serve.kill_script(real, main) in stop
    assert "did not stop" in stop and "still answers" in stop


def test_a_persons_stop_asks_the_launcher_before_it_ends_the_task(real):
    """Windows refused the person's own account to end the server (2026-12-24)."""
    main, embed = real.roles["main"], real.roles["embed"]
    ask = serve.ask_script(real, main)
    path = serve.ask_path(real, main)
    assert f"$ask='{path}'" in ask and f"$ask = '{path}'" in serve.launcher_script(real, main)
    stop = serve.control_script(real, main, "stop")
    assert stop.index(ask) < stop.index("Stop-ScheduledTask") < stop.index("$k=@(")
    assert serve.ask_script(real, embed) == "", "an administrator stops a SYSTEM role directly"


def test_start_refuses_a_second_copy_beside_a_leftover_server(real):
    start = serve.start_script(real, real.roles["main"])
    assert serve.alive_script(real, real.roles["main"]) in start
    assert "register --role main clears it" in start
    assert serve.start_script(real, real.roles["embed"]).startswith("Start-ScheduledTask")


def test_start_checks_memory_only_for_a_role_that_says_what_it_needs(real):
    main, embed = real.roles["main"], real.roles["embed"]
    assert 7 < main.min_free_gb < 8, "above the 7 GB it holds, within reach on a 16 GB PC"
    start = serve.start_script(real, main)
    assert start.index("Alive;") < start.index("FreePhysicalMemory") < start.index("Start-Sched")
    assert "$free -lt 7.5" in start and "free on gpu-desktop and the main model needs 7.5" in start
    without = replace(main, min_free_gb=0)
    assert serve.memory_script(without) == serve.memory_script(embed) == ""
    assert "FreePhysicalMemory" not in serve.start_script(real, without)
    assert "FreePhysicalMemory" in serve.start_script(real, replace(embed, min_free_gb=1))


def test_only_start_checks_memory(real):
    """`register` restarts what it has just stopped, so there is room for it."""
    main = real.roles["main"]
    for action in ("stop", "status", "remove"):
        assert "FreePhysicalMemory" not in serve.control_script(real, main, action)
    assert "FreePhysicalMemory" not in serve.register_script(real, main)


def _stand_ins(free_kb: int, state: str, started: Path) -> str:
    """PowerShell functions, which win over the cmdlets they are named after: no real task
    is read or started, and the free memory is the test's."""
    return (
        f"function Get-CimInstance {{[pscustomobject]@{{FreePhysicalMemory=[uint64]{free_kb}}}}};"
        f"function Get-ScheduledTask {{[pscustomobject]@{{State='{state}'}}}};"
        f"function Start-ScheduledTask {{Set-Content -LiteralPath {remote.ps_quote(str(started))} 1}};"
        "function Get-NetTCPConnection {};"
    )


GB = 1024 * 1024  # in KB, as Windows reports free memory


@pytest.mark.local  # Windows PowerShell, which the CI runner has not got
@pytest.mark.parametrize(
    ("free_kb", "state", "need", "starts"),
    [
        (8 * GB, "Ready", 7.5, True),
        (int(7.5 * GB), "Ready", 7.5, True),
        (int(7.5 * GB) - 1, "Ready", 7.5, False),
        (1 * GB, "Running", 7.5, True),  # its launcher is up: its own memory is what is missing
        (1 * GB, "Ready", 0, True),  # a role without the field
    ],
)
def test_start_runs_the_memory_check(real, tmp_path, free_kb, state, need, starts):
    started = tmp_path / "started"
    m = replace(real, store_root=str(tmp_path))
    role = replace(real.roles["main"], min_free_gb=need)
    script = _stand_ins(free_kb, state, started) + serve.control_script(m, role, "start")
    out = remote.run_ps(remote.Here(), script, 60)
    assert started.exists() is starts
    assert ("error" not in out) is starts, out


@pytest.mark.local  # Windows PowerShell, which the CI runner has not got
def test_a_running_server_is_never_refused_for_its_own_memory(real, tmp_path):
    """A role at boot has no leftover check, so its server alone must skip the refusal."""
    fake = tmp_path / "llama-server.exe"
    shutil.copy(Path(os.environ["SystemRoot"]) / "System32" / "PING.EXE", fake)
    m = replace(real, store_root=str(tmp_path))
    role = replace(real.roles["main"], autostart=True)
    started = tmp_path / "started"
    script = _stand_ins(GB, "Ready", started) + serve.control_script(m, role, "start")
    (tmp_path / "logs").mkdir()
    with subprocess.Popen([str(fake), "-n", "60", "127.0.0.1"], stdout=subprocess.DEVNULL) as proc:  # noqa: S603 - this test's copy of ping
        try:
            Path(serve.pid_path(m, role)).write_text(f"{proc.pid}\n", encoding="utf-8")
            assert "error" not in remote.run_ps(remote.Here(), script, 60)
            assert started.exists()
        finally:
            proc.kill()


@pytest.mark.local  # Windows PowerShell, which the CI runner has not got
def test_the_command_prints_the_refusal_and_exits_1(cli, tmp_path, monkeypatch, capsys):
    started = tmp_path / "started"
    act = cli.act

    def runner(argv, timeout):
        script = base64.b64decode(argv[-1]).decode("utf-16-le")
        script = _stand_ins(int(5.19 * GB), "Ready", started) + script
        return remote.run_cmd([*argv[:-1], remote.encode_ps(script)], timeout)

    monkeypatch.setattr(cli.socket, "gethostname", lambda: "GPU-DESKTOP")
    monkeypatch.setattr(cli, "act", lambda m, a, roles, here: act(m, a, roles, here, runner))
    # The real store's pid file must not decide this: point the script at an empty one.
    m = replace(manifest.load(), store_root=str(tmp_path))
    monkeypatch.setattr(cli.manifest, "load", lambda path: m)
    assert cli.main(["start", "--role", "main"]) == 1
    row = capsys.readouterr().out.splitlines()[0]
    assert json.loads(row[row.index("{") :]) == {
        "error": "Only 5.1 GB of memory is free on gpu-desktop and the main model needs 7.5 GB, "
        "so it was not started; closing programs on that PC makes room."
    }
    assert not started.exists()


@pytest.mark.local  # Windows PowerShell, which the CI runner has not got
def test_the_launcher_ends_its_server_and_itself_when_asked(real, tmp_path):
    """The real launcher around a harmless program named llama-server.exe."""
    fake = tmp_path / "llama-server.exe"
    shutil.copy(Path(os.environ["SystemRoot"]) / "System32" / "PING.EXE", fake)
    m = replace(real, store_root=str(tmp_path))
    role = real.roles["main"]
    text = serve.launcher_script(m, role)
    text = text.replace(serve.server_exe(m, role.host), str(fake))
    text = re.sub(r"\$argline = .*", "$argline = '-n 60 127.0.0.1'", text)
    launcher = tmp_path / "main.ps1"
    launcher.write_text(text.replace("$ip = '100.64.0.1'", "$ip = '127.0.0.1'"), encoding="utf-8")
    argv = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(launcher)]
    with subprocess.Popen(argv, stdout=subprocess.DEVNULL) as proc:  # noqa: S603 - the launcher this test wrote
        try:
            pid_file, deadline = Path(serve.pid_path(m, role)), time.monotonic() + 30
            while not pid_file.exists() and time.monotonic() < deadline:
                time.sleep(0.2)
            script = serve.ask_script(m, role) + remote.emit("@{alive=[bool](Alive)}")
            assert remote.run_ps(remote.Here(), script, 60) == {"alive": False}
            assert proc.wait(10) == 0
            assert not Path(serve.ask_path(m, role)).exists()
        finally:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)  # noqa: S603, S607 - taskkill from PATH, on this test's own process


@pytest.mark.local  # Windows PowerShell, which the CI runner has not got
def test_kill_script_ends_only_a_llama_server_named_in_the_pid_file(real, tmp_path):
    """A stale pid that Windows has since given to another program is left alone."""
    m = replace(real, store_root=str(tmp_path))
    role = replace(real.roles["main"], port=65001)
    (tmp_path / "logs").mkdir()
    fake = tmp_path / "llama-server.exe"
    shutil.copy(Path(os.environ["SystemRoot"]) / "System32" / "PING.EXE", fake)
    script = serve.kill_script(m, role) + remote.emit("@{ok=$true}")
    for exe, killed in ((str(fake), True), ("ping", False)):
        with subprocess.Popen([exe, "-n", "60", "127.0.0.1"], stdout=subprocess.DEVNULL) as proc:  # noqa: S603 - ping, or this test's copy of it
            Path(serve.pid_path(m, role)).write_text(f"{proc.pid}\n", encoding="utf-8")
            try:
                assert remote.run_ps(remote.Here(), script, 60) == {"ok": True}
                assert (proc.poll() is not None) is killed
            finally:
                proc.kill()


def test_control_script_refuses_unknown_actions(real):
    with pytest.raises(ValueError):
        serve.control_script(real, real.roles["main"], "explode")


def test_task_name_and_launcher_path(real):
    assert serve.task_name(real.roles["embed"]) == "offline-ai-embed"
    assert serve.launcher_path(real, real.roles["embed"]) == r"C:\offline-ai\run\embed.ps1"


# --- manifest validation of the serving fields ----------------------------------------


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["roles"]["main"].update(priority="Realtime"), "priority 'Realtime'"),
        (lambda d: d["roles"]["main"].update(port=80), "outside 1024-65535"),
        (lambda d: d["roles"]["main"].update(autostart="no"), "autostart must be true or false"),
        *(
            (
                lambda d, bad=bad: d["roles"]["main"].update(min_free_gb=bad),
                "min_free_gb must be a number above 0",
            )
            for bad in ("7", True, 0, -1, float("inf"), float("nan"))
        ),
        (lambda d: d["roles"]["main"].update(min_free_gb=16), "can never be free on 'hub-pc'"),
        (lambda d: d["artifact"][3].pop("version"), "needs build cuda|cpu and a version"),
        (lambda d: d["artifact"][3].update(build="cpu", hosts=["far-pc"]), "no cpu llama.cpp zip"),
    ],
)
def test_manifest_refuses_bad_serving_fields(mutate, message):
    data = manifest_data()
    mutate(data)
    with pytest.raises(manifest.ManifestError, match=message):
        manifest.parse(data)


@pytest.mark.parametrize("good", [7, 7.5])
def test_a_role_may_say_how_much_memory_it_needs(good):
    data = manifest_data()
    assert manifest.parse(data).roles["main"].min_free_gb == 0
    data["roles"]["main"]["min_free_gb"] = good
    assert manifest.parse(data).roles["main"].min_free_gb == good


def test_manifest_refuses_mixed_llama_versions():
    data = manifest_data()
    extra = dict(data["artifact"][3], id="zip2", file="llama2.zip", version="b2")
    data["artifact"].append(extra)
    with pytest.raises(manifest.ManifestError, match="more than one version"):
        manifest.parse(data)


def test_role_defaults_and_llama_zips(small_manifest):
    role = small_manifest.roles["main"]
    assert (role.ctx, role.threads, role.priority, role.yield_to) == (0, 0, "Normal", ())
    assert role.engine == manifest.LLAMA_CPP and serve.launched(role)
    assert small_manifest.ctx_of(role) == manifest.DEFAULT_CTX
    assert [z.id for z in small_manifest.llama_zips("hub-pc")] == ["zip"]


def test_the_model_brings_its_own_window_template_and_sampling_and_the_role_has_the_last_word():
    data = manifest_data()
    data["artifact"][0].update(ctx=16384, chat_template="chatml", args=["--temp", "0.2"])
    data["roles"]["main"]["args"] = ["--temp", "0.9"]
    m = manifest.parse(data)
    args = serve.server_args(m, m.roles["main"])
    assert args[args.index("--ctx-size") + 1] == "16384"
    assert args[args.index("--chat-template") + 1] == "chatml"
    assert args[-4:] == ["--temp", "0.2", "--temp", "0.9"]  # llama.cpp keeps the last
    data["roles"]["main"]["ctx"] = 4096
    m = manifest.parse(data)
    assert "4096" in serve.server_args(m, m.roles["main"])


def test_switching_a_role_to_another_model_is_one_line():
    data = manifest_data()
    m = manifest.parse(data)
    data["roles"]["main"]["model"] = "alt"
    switched = manifest.parse(data)
    args = serve.server_args(switched, switched.roles["main"])
    assert args[args.index("--model") + 1].endswith("alt.gguf")
    assert switched.is_optional(switched.artifact("alt")) is False  # now it gets fetched
    assert m.is_optional(m.artifact("alt")) is True


@pytest.mark.parametrize(
    ("layers", "moe", "fit", "want"),
    [
        ("", 0, 1536, ["--fit-target", "1536"]),
        ("", 0, 0, []),
        ("all", 0, 1536, ["--n-gpu-layers", "all"]),
        ("", 30, 1536, ["--n-cpu-moe", "30"]),
        ("99", 12, 0, ["--n-gpu-layers", "99", "--n-cpu-moe", "12"]),
    ],
)
def test_placement_on_a_gpu_is_the_models_else_fit_fills_it(layers, moe, fit, want):
    model = manifest.Artifact(
        "m", "model", "m.gguf", 1, "", "https://x", ("h",), gpu_layers=layers, n_cpu_moe=moe
    )
    role = manifest.Role("r", "h", "m", 8000, fit_target_mib=fit)
    assert serve.placement_args(model, role, "cuda") == want


def test_placement_on_a_cpu_host_is_always_no_layers():
    model = manifest.Artifact(
        "m", "model", "m.gguf", 1, "", "https://x", ("h",), gpu_layers="all", n_cpu_moe=4
    )
    role = manifest.Role("r", "h", "m", 8000, fit_target_mib=1536)
    assert serve.placement_args(model, role, "cpu") == ["--n-gpu-layers", "0"]


def _with_external() -> manifest.Manifest:
    data = manifest_data()
    data["roles"]["ollama"] = {
        "engine": "external",
        "host": "far-pc",
        "model": "qwen2.5-coder:7b",
        "port": 11434,
    }
    data["endpoints"]["chat"] = ["main", "ollama"]
    return manifest.parse(data)


def test_an_external_engine_is_never_launched_here(cli):
    m = _with_external()
    role = m.roles["ollama"]
    assert not serve.launched(role)
    with pytest.raises(ValueError, match="not launched here"):
        serve.server_args(m, role)
    assert [r.name for r in cli.pick_roles(m, [], [])] == ["main"]
    assert cli.pick_roles(m, [], ["far-pc"]) == []
    with pytest.raises(manifest.ManifestError, match="own app"):
        cli.pick_roles(m, ["ollama"], [])


# --- scripts/serve.py ---------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, monkeypatch):
    mod = load_script("serve")
    monkeypatch.setattr(mod, "LOG", tmp_path / "serve.json")
    return mod


def test_build_parser_defaults_to_plan_and_knows_every_action(cli):
    assert cli.build_parser().parse_args([]).action == "plan"
    for action in ("install", "register", "wait", *serve.ACTIONS):
        assert cli.build_parser().parse_args([action]).action == action
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["explode"])


def test_pick_roles(cli, real):
    assert {r.name for r in cli.pick_roles(real, [], ["cpu-desktop"])} == {
        "autocomplete",
        "embed",
    }
    assert [r.name for r in cli.pick_roles(real, ["main"], [])] == ["main"]
    with pytest.raises(manifest.ManifestError, match="ghost"):
        cli.pick_roles(real, ["ghost"], [])


def test_plan_rows(cli, real):
    rows = cli.plan_rows(real, [real.roles["fallback"]])
    assert rows[0]["url"] == "http://100.64.0.3:8081"
    assert rows[0]["command"].startswith(
        r"C:\offline-ai\llama.cpp\b13269-cpu\llama-server.exe --model"
    )


def test_act_starts_this_pcs_model_with_no_ssh_and_no_prompt(cli, real):
    calls = []

    def runner(argv, timeout):
        calls.append(argv)
        return 0, remote.MARKER + json.dumps({"task": True})

    for action in ("start", "stop", "status", "register"):
        cli.act(real, action, [real.roles["main"]], "gpu-desktop", runner)
    assert [c[0] for c in calls] == ["powershell"] * 4
    assert ["-Verb RunAs" in " ".join(c) for c in calls] == [False, False, False, True]


def test_act_installs_once_per_host_and_reaches_only_other_pcs_over_ssh(cli, real):
    calls = []

    def runner(argv, timeout):
        calls.append((argv, timeout))
        return 0, remote.MARKER + json.dumps({"changed": True})

    roles = cli.pick_roles(real, [], [])
    results = cli.act(real, "install", roles, "gpu-desktop", runner)
    assert sorted(r["target"] for r in results) == [
        "cpu-desktop",
        "gpu-desktop",
        "laptop",
    ]
    assert sorted(a[0] for a, _ in calls) == ["powershell", "ssh", "ssh"]
    assert all(t == cli.TIMEOUTS["install"] for _, t in calls)
    assert cli.failed(results) == []


def test_act_collects_errors_without_stopping(cli, real):
    def runner(argv, timeout):
        if argv[0] == "ssh" and "offline-ai-embed" in _decode(argv):
            return 255, "ssh: connect timed out"
        return 0, remote.MARKER + json.dumps({"task": True, "state": "Running", "listening": True})

    results = cli.act(real, "status", list(real.roles.values()), "gpu-desktop", runner)
    assert len(results) == 4
    assert [r["target"] for r in cli.failed(results)] == ["embed"]
    assert cli.failed([{"target": "x", "host": "h", "result": [1]}])


def test_main_plan_and_errors(cli, capsys, monkeypatch):
    assert cli.main([]) == 0
    assert "plan only" in capsys.readouterr().out
    assert json.loads(cli.LOG.read_text(encoding="utf-8"))["action"] == "plan"
    assert cli.main(["status", "--role", "ghost"]) == 2
    assert "ghost" in json.loads(cli.LOG.read_text(encoding="utf-8"))["error"]


def test_main_action_reports_failures(cli, monkeypatch):
    monkeypatch.setattr(cli.socket, "gethostname", lambda: "GPU-DESKTOP")
    monkeypatch.setattr(
        cli,
        "act",
        lambda m, a, roles, here: [{"target": "main", "host": "h", "result": {"error": "x"}}],
    )
    assert cli.main(["start", "--role", "main"]) == 1
    log = json.loads(cli.LOG.read_text(encoding="utf-8"))
    assert log["ok"] is False and log["action"] == "start"


LOADING = healthcheck.Reply(503, b'{"error": {"message": "Loading model"}}')
LOADED = healthcheck.Reply(200, b'{"status": "ok"}')


class Clock:
    """`time`, as `scripts/serve.py` uses it, passing only while something sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(cli, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(cli, "time", clock)
    return clock


def _never_ssh(argv, timeout):
    raise AssertionError(f"asked over SSH: {argv}")


def _probe(**facts):
    return lambda argv, timeout: (0, remote.MARKER + json.dumps(facts))


def test_is_ready_only_when_llama_server_says_so(cli, real):
    main = real.roles["main"]
    asked = []

    def answers(reply):
        def http(url, payload, timeout):
            asked.append(url)
            return reply

        return http

    def refused(url, payload, timeout):
        raise OSError("refused")

    assert cli.is_ready(real, main, answers(LOADED))
    assert asked == ["http://100.64.0.1:8082/health"]
    assert not cli.is_ready(real, main, answers(LOADING))
    assert not cli.is_ready(real, main, answers(healthcheck.Reply(200, b"<html>")))
    assert not cli.is_ready(real, main, refused)


def test_wait_returns_once_the_model_has_loaded(cli, real, clock):
    def http(url, payload, timeout):
        return LOADED if clock.now >= 195 else LOADING

    results = cli.wait_ready(real, [real.roles["main"]], None, http, _never_ssh)
    assert results == [{"target": "main", "host": "gpu-desktop", "result": {"ready": True}}]
    assert clock.now == 195


def test_wait_keeps_waiting_for_a_role_just_started_by_hand(cli, real, clock):
    """Until llama-server opens its port, a role without autostart reads as off."""

    def http(url, payload, timeout):
        if clock.now < 20:
            raise OSError("refused")
        return LOADED

    probe = _probe(missing=[], yielding=False)
    results = cli.wait_ready(real, [real.roles["main"]], None, http, probe)
    assert results[0]["result"] == {"ready": True} and clock.now == 20


def test_loading_is_false_only_when_nothing_was_started(cli):
    on, off = {"result": {"started": True}}, {"result": {"started": False}}
    assert cli.loading([off, on]) and cli.loading([{"result": {"task": True}}])
    assert not cli.loading([off])


def test_wait_gives_up_at_its_limit_and_says_why(cli, real, clock):
    results = cli.wait_ready(real, [real.roles["main"]], None, lambda *a: LOADING, _never_ssh)
    assert clock.now == cli.WAIT_LIMIT
    assert "still loading" in cli.failed(results)[0]["result"]["error"]


def test_wait_does_not_wait_for_a_server_never_installed(cli, real, clock):
    def refused(url, payload, timeout):
        raise OSError("refused")

    probe = _probe(missing=[r"C:\offline-ai\run\main.ps1"], yielding=False)
    results = cli.wait_ready(real, [real.roles["main"]], None, refused, probe)
    assert clock.now == 0
    assert "lacks main.ps1" in results[0]["result"]["error"]


def test_only_an_action_that_leaves_a_model_loading_names_the_wait(cli):
    hint = cli.wait_hint("register", ["main"], ["gpu-desktop"])
    assert hint.endswith("python scripts/serve.py wait --role main --host gpu-desktop")
    assert cli.wait_hint("start", [], []).endswith("serve.py wait")
    assert cli.wait_hint("stop", ["main"], []) == cli.wait_hint("wait", ["main"], []) == ""


@pytest.mark.parametrize(
    ("result", "hinted"),
    [
        ({"registered": "x", "started": True}, True),
        ({"registered": "x", "started": False}, False),
        ({"error": "x"}, False),
    ],
)
def test_main_names_the_wait_after_a_register_that_worked(cli, monkeypatch, capsys, result, hinted):
    row = {"target": "main", "host": "h", "result": result}
    monkeypatch.setattr(cli, "act", lambda m, a, roles, here: [row])
    cli.main(["register", "--role", "main"])
    assert ("serve.py wait --role main" in capsys.readouterr().out) is hinted


def test_main_wait_asks_the_servers_and_runs_nothing_on_them(cli, monkeypatch):
    waited = []

    def wait_ready(m, roles, here):
        waited.extend(r.name for r in roles)
        return [{"target": "main", "host": "h", "result": {"ready": True}}]

    monkeypatch.setattr(cli, "wait_ready", wait_ready)
    monkeypatch.setattr(cli, "act", _never_ssh)
    assert cli.main(["wait", "--role", "main"]) == 0
    assert waited == ["main"]


def test_write_log_overwrites(cli):
    cli.write_log({"a": 1})
    cli.write_log({"b": 2})
    assert json.loads(cli.LOG.read_text(encoding="utf-8")) == {"b": 2}
