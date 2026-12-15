"""`offline_ai.serve` and `scripts/serve.py`: llama-server flags, the scripts, the CLI."""

from __future__ import annotations

import base64
import json
from dataclasses import replace

import pytest
from conftest import load_script, manifest_data

from offline_ai import manifest, remote, serve


@pytest.fixture(scope="module")
def real():
    return manifest.load()


def _decode(argv: list[str]) -> str:
    return base64.b64decode(argv[-1].rsplit(" ", 1)[1]).decode("utf-16-le")


def test_main_binds_tailscale_and_lets_fit_place_layers(real):
    args = serve.server_args(real, real.roles["main"])
    joined = " ".join(args)
    assert "--host 100.100.229.119 --port 8082" in joined
    assert "--fit-target 1536" in joined and "--n-gpu-layers" not in joined
    assert "--ctx-size 32768" in joined and "--threads 6" in joined
    assert args[args.index("--model") + 1] == (
        r"C:\offline-ai\models\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf"
    )


def test_cpu_roles_keep_layers_off_any_gpu_and_inherit_host_threads(real):
    fb = serve.server_args(real, real.roles["fallback"])
    assert fb[fb.index("--n-gpu-layers") + 1] == "0"
    emb = replace(real.roles["embed"], threads=0)
    e = serve.server_args(real, emb)
    assert e[e.index("--threads") + 1] == str(real.hosts["desktop-b9fc8vp"].threads)
    assert "--embedding" in e


def test_install_dir_is_versioned_per_build(real):
    assert serve.install_dir(real, "desktop-ml5f3pj") == r"C:\offline-ai\llama.cpp\b13269-cuda"
    assert serve.install_dir(real, "desktop-b9fc8vp").endswith("b13269-cpu")
    assert serve.server_exe(real, "desktop-900mt6f").endswith(r"b13269-cpu\llama-server.exe")


def test_every_script_fits_one_command_line_even_through_the_hop(real):
    here = "desktop-ml5f3pj"
    for role in real.roles.values():
        rt = remote.route(real, role.host, here)
        for script in (serve.register_script(real, role), serve.control_script(role, "status")):
            argv = rt.argv(remote.ps_command(script))
            assert len(argv[-1]) < 32_000, role.name
    for host in {r.host for r in real.roles.values()}:
        remote.ps_command(serve.install_script(real, host))


def test_command_line_quotes_spaces_and_refuses_double_quotes():
    assert serve.command_line(["-m", r"C:\a b\m.gguf", "", "x"]) == r'-m "C:\a b\m.gguf" "" x'
    with pytest.raises(ValueError):
        serve.command_line(['a"b'])


def test_launcher_yields_to_d2r_and_waits_for_the_ip(real):
    text = serve.launcher_script(real, real.roles["main"])
    assert "$yield = @('D2R')" in text
    assert "$ip = '100.100.229.119'" in text and "Get-NetIPAddress" in text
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
    script = serve.install_script(real, "desktop-ml5f3pj")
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
    script = serve.control_script(real.roles["main"], action)
    assert needle in script and "'offline-ai-main'" in script and remote.MARKER in script


def test_control_script_refuses_unknown_actions(real):
    with pytest.raises(ValueError):
        serve.control_script(real.roles["main"], "explode")


def test_task_name_and_launcher_path(real):
    assert serve.task_name(real.roles["embed"]) == "offline-ai-embed"
    assert serve.launcher_path(real, real.roles["embed"]) == r"C:\offline-ai\run\embed.ps1"


# --- manifest validation of the serving fields ----------------------------------------


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["roles"]["main"].update(priority="Realtime"), "priority 'Realtime'"),
        (lambda d: d["roles"]["main"].update(port=80), "outside 1024-65535"),
        (lambda d: d["artifact"][3].pop("version"), "needs build cuda|cpu and a version"),
        (lambda d: d["artifact"][3].update(build="cpu", hosts=["far-pc"]), "no cpu llama.cpp zip"),
    ],
)
def test_manifest_refuses_bad_serving_fields(mutate, message):
    data = manifest_data()
    mutate(data)
    with pytest.raises(manifest.ManifestError, match=message):
        manifest.parse(data)


def test_manifest_refuses_mixed_llama_versions():
    data = manifest_data()
    extra = dict(data["artifact"][3], id="zip2", file="llama2.zip", version="b2")
    data["artifact"].append(extra)
    with pytest.raises(manifest.ManifestError, match="more than one version"):
        manifest.parse(data)


def test_role_defaults_and_llama_zips(small_manifest):
    role = small_manifest.roles["main"]
    assert (role.ctx, role.threads, role.priority, role.yield_to) == (8192, 0, "Normal", ())
    assert [z.id for z in small_manifest.llama_zips("hub-pc")] == ["zip"]


# --- scripts/serve.py ---------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, monkeypatch):
    mod = load_script("serve")
    monkeypatch.setattr(mod, "LOG", tmp_path / "serve.json")
    return mod


def test_build_parser_defaults_to_plan_and_knows_every_action(cli):
    assert cli.build_parser().parse_args([]).action == "plan"
    for action in ("install", "register", *serve.ACTIONS):
        assert cli.build_parser().parse_args([action]).action == action
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["explode"])


def test_pick_roles(cli, real):
    assert {r.name for r in cli.pick_roles(real, [], ["desktop-b9fc8vp"])} == {
        "autocomplete",
        "embed",
    }
    assert [r.name for r in cli.pick_roles(real, ["main"], [])] == ["main"]
    with pytest.raises(manifest.ManifestError, match="ghost"):
        cli.pick_roles(real, ["ghost"], [])


def test_plan_rows(cli, real):
    rows = cli.plan_rows(real, [real.roles["fallback"]])
    assert rows[0]["url"] == "http://100.85.216.78:8081"
    assert rows[0]["command"].startswith(
        r"C:\offline-ai\llama.cpp\b13269-cpu\llama-server.exe --model"
    )


def test_act_routes_this_pc_through_its_hop_and_installs_once_per_host(cli, real):
    calls = []

    def runner(argv, timeout):
        calls.append((argv, timeout))
        return 0, remote.MARKER + json.dumps({"changed": True})

    roles = cli.pick_roles(real, [], [])
    results = cli.act(real, "install", roles, "desktop-ml5f3pj", runner)
    assert sorted(r["target"] for r in results) == [
        "desktop-900mt6f",
        "desktop-b9fc8vp",
        "desktop-ml5f3pj",
    ]
    hub_call = next(a for a, _ in calls if "alexa@100.100.229.119" in a[-1])
    assert hub_call[len(remote.SSH_OPTS) + 1] == "alex-pc"
    assert all(t == cli.TIMEOUTS["install"] for _, t in calls)
    assert cli.failed(results) == []


def test_act_collects_errors_without_stopping(cli, real):
    def runner(argv, timeout):
        script = _decode(argv) if "alexa@" not in argv[-1] else ""
        if "offline-ai-embed" in script:
            return 255, "ssh: connect timed out"
        return 0, remote.MARKER + json.dumps({"task": True, "state": "Running", "listening": True})

    results = cli.act(real, "status", list(real.roles.values()), "desktop-ml5f3pj", runner)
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
    monkeypatch.setattr(cli.socket, "gethostname", lambda: "desktop-ml5f3pj")
    monkeypatch.setattr(
        cli,
        "act",
        lambda m, a, roles, here: [{"target": "main", "host": "h", "result": {"error": "x"}}],
    )
    assert cli.main(["start", "--role", "main"]) == 1
    log = json.loads(cli.LOG.read_text(encoding="utf-8"))
    assert log["ok"] is False and log["action"] == "start"


def test_write_log_overwrites(cli):
    cli.write_log({"a": 1})
    cli.write_log({"b": 2})
    assert json.loads(cli.LOG.read_text(encoding="utf-8")) == {"b": 2}
