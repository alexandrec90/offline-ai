"""`offline_ai.router_deploy`: the router's config and the logon-task scripts."""

from __future__ import annotations

import socket
import tomllib
from pathlib import Path

import pytest

from offline_ai import manifest, remote, router, router_deploy


@pytest.fixture(scope="module")
def real():
    return manifest.load()


def test_router_config_has_each_endpoints_chain_in_order(real):
    cfg = router_deploy.router_config(real)
    assert cfg["listen"] == "127.0.0.1" and cfg["port"] == 8090 and cfg["default"] == "chat"
    assert cfg["endpoints"]["chat"] == [
        {"name": "main", "url": "http://100.64.0.1:8082", "provider": "local"},
        {"name": "fallback", "url": "http://100.64.0.3:8081", "provider": "local"},
        {"name": "placeholder", "url": "", "provider": "placeholder"},
    ]
    assert [b["name"] for b in cfg["endpoints"]["autocomplete"]] == ["autocomplete", "placeholder"]
    assert [b["name"] for b in cfg["endpoints"]["embed"]] == ["embed", "placeholder"]


def test_a_cloud_backend_carries_the_name_of_its_key_never_a_key(real, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-must-not-leak")
    b = router_deploy.backend(real, "claude")
    assert b == {
        "name": "claude",
        "url": "https://api.anthropic.com",
        "provider": "anthropic",
        "model": "claude-sonnet-5-5",
        "key_env": "ANTHROPIC_API_KEY",
        "drop_fields": ["temperature", "top_p", "top_k"],
    }
    assert "sk-must-not-leak" not in str(router_deploy.router_config(real))


def test_an_external_engine_backend_names_its_apps_model():
    from conftest import manifest_data

    data = manifest_data()
    data["roles"]["ollama"] = {
        "engine": "external",
        "host": "far-pc",
        "model": "qwen2.5-coder:7b",
        "port": 11434,
    }
    data["endpoints"]["chat"] = ["main", "ollama"]
    m = manifest.parse(data)
    assert router_deploy.backend(m, "ollama") == {
        "name": "ollama",
        "url": "http://100.1.1.2:11434",
        "provider": "local",
        "model": "qwen2.5-coder:7b",
    }
    assert "model" not in router_deploy.backend(m, "main")


def test_copy_local_writes_a_config_the_router_loads(real, tmp_path):
    written = router_deploy.copy_local(real, tmp_path / "run")
    assert [p.name for p in written] == ["router.py", "router.json"]
    listen, port, routes = router.load_config(tmp_path / "run" / "router.json")
    chat = [b.name for b in routes.pools["chat"].backends]
    assert (listen, port, chat, routes.default) == (
        "127.0.0.1",
        8090,
        ["main", "fallback", "placeholder"],
        "chat",
    )
    assert "Self-contained on purpose" in (tmp_path / "run" / "router.py").read_text(
        encoding="utf-8"
    )


def test_the_task_it_registers_is_claimed_for_devkits_schedule_check():
    """Unclaimed, the task ran a program under this checkout's name that devkit could not
    tie to any project, and was filed as nobody's (3b99a12a)."""
    root = Path(__file__).resolve().parent.parent
    config = tomllib.loads((root / ".devkit.toml").read_text(encoding="utf-8"))
    assert router_deploy.TASK in config["schedule"]["tasks"]


def test_the_router_imports_nothing_from_this_repo():
    source = router_deploy.ROUTER_SOURCE.read_text(encoding="utf-8")
    assert "offline_ai" not in source.split('"""', 2)[2], "router.py must stay one portable file"


def test_register_script_uses_pythonw_at_logon_with_battery_flags(real):
    script = router_deploy.register_script(real)
    assert "pythonw.exe" in script and "-AtLogOn -User $env:USERNAME" in script
    assert "-LogonType Interactive" in script
    assert "-AllowStartIfOnBatteries -DontStopIfGoingOnBatteries" in script
    assert r"C:\offline-ai\run\router.py" in script and "offline-ai-router" in script
    rt = remote.route(real, "gpu-desktop", "gpu-desktop")
    assert len(rt.argv(remote.ps_command(script))[-1]) < 32_000


def test_find_pythonw_prefers_uvs_junction_and_never_trims_a_null():
    script = router_deploy.find_pythonw_script()
    assert script in router_deploy.register_script(manifest.load())
    assert script.index("'Junction'") < script.index("Get-Command python")
    assert "@($_.Target)[0]" in script, "SSH cannot look through the junction, only at its target"
    assert script.index("if (-not $base) {throw") < script.index(".Trim()")


def test_register_script_fails_when_the_started_router_does_not_answer(real):
    script = router_deploy.register_script(real)
    wait = router_deploy.wait_script(real)
    assert "http://127.0.0.1:8090/router/status" in wait and "does not answer" in wait
    assert script.index("Start-ScheduledTask") < script.index(wait) < script.index("registered=")


@pytest.mark.local
def test_an_ssh_login_finds_a_pythonw_that_the_users_session_can_run():
    """The install runs over SSH, where uv's junctions do not resolve; the task does not."""
    ident = manifest.real_identity()
    assert ident != manifest.EXAMPLE_PATH, f"no {manifest.LOCAL_NAME}: this PC has no identity"
    real = manifest.load(identity=ident)
    here = manifest.this_host(real, socket.gethostname())
    assert here, f"this PC's hostname is in no hosts.*.hostname of {ident}"
    script = (
        "try {"
        + router_deploy.find_pythonw_script()
        + remote.emit("@{pythonw=$pyw}")
        + "} catch {"
        + remote.emit("@{error=$_.Exception.Message}")
        + "}"
    )
    found = remote.run_ps(remote.route(real, here, here), script, 60)
    assert isinstance(found, dict) and "pythonw" in found, found
    code, out = remote.run_cmd(
        [str(Path(found["pythonw"]).with_name("python.exe")), "-c", "print('runs')"], 30
    )
    assert (code, out.strip()) == (0, "runs")


def test_status_and_mkdir_scripts(real):
    assert "http://127.0.0.1:8090/router/status" in router_deploy.status_script(real)
    assert "running=$false" in router_deploy.status_script(real)
    assert "New-Item -ItemType Directory" in router_deploy.mkdir_script(r"C:\x")
    assert router_deploy.run_dir(real) == r"C:\offline-ai\run"
    assert router_deploy.router_url(real) == "http://127.0.0.1:8090"


def test_manifest_refuses_an_unknown_client():
    from conftest import manifest_data

    data = manifest_data()
    data["clients"] = {"hosts": ["ghost"]}
    with pytest.raises(manifest.ManifestError, match=r"clients\.hosts"):
        manifest.parse(data)
    data["clients"] = {"hosts": ["far-pc"], "router_port": 9000}
    m = manifest.parse(data)
    assert m.clients == ("far-pc",) and m.router_port == 9000
