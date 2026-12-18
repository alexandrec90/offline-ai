"""`offline_ai.clients` and `scripts/clients.py`: rendered configs and their install."""

from __future__ import annotations

import base64
import json
import re

import pytest
from conftest import REPO_ROOT, load_script

from offline_ai import clients, manifest, remote


@pytest.fixture(scope="module")
def real():
    return manifest.load()


def test_the_committed_clients_folder_matches_models_toml(real):
    """Edit models.toml, then `python scripts/clients.py render`: never the files."""
    for rel, text in clients.render(real).items():
        path = REPO_ROOT / "clients" / rel
        assert path.read_text(encoding="utf-8") == text, f"clients/{rel} is stale"


def test_claude_code_profile_points_every_model_at_the_chat_endpoint(real):
    env = clients.claude_settings(real)["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8090/chat"
    models = {k: v for k, v in env.items() if k.endswith("_MODEL")}
    assert set(models.values()) == {"chat"} and len(models) == 5
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"


def test_no_client_config_names_a_model_a_server_or_a_host(real):
    """Swapping the model, or the PC it runs on, must never mean editing a client."""
    rendered = "\n".join(clients.render(real).values())
    names = {a.id for a in real.artifacts} | {a.file for a in real.artifacts} | set(real.hosts)
    ips = {h.tailscale_ip for h in real.hosts.values()}
    assert not [n for n in names | ips if n in rendered]
    assert set(re.findall(r"http://([^/\"]+)", rendered)) == {"127.0.0.1:8090"}


def test_claude_code_profile_declares_the_chat_window(real):
    """`chat` is an ID Claude Code does not know: without this it assumes a 1M window."""
    env = clients.claude_settings(real)["env"]
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == str(clients.chat_context(real)) == "32768"
    m = manifest.parse(_tweaked(lambda d: d["roles"]["fallback"].update(ctx=4096)))
    assert clients.claude_settings(m)["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "4096"
    rendered = json.loads(clients.render(m)["claude-code/settings.json"])
    assert rendered["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "4096"
    assert "[1m]" not in json.dumps(rendered), "a [1m] suffix would override the declared window"


def test_chat_context_is_the_smallest_local_window_in_the_chat_chain(real):
    assert clients.chat_context(real) == 32768
    m = manifest.parse(_tweaked(lambda d: d["roles"]["fallback"].update(ctx=4096)))
    assert clients.chat_context(m) == 4096
    m = manifest.parse(_tweaked(lambda d: d["endpoints"].update(chat=["main", "claude"])))
    assert clients.chat_context(m) == 32768, "a cloud provider never narrows the window"
    m = manifest.parse(_tweaked(lambda d: d["endpoints"].update(chat=["claude"])))
    assert clients.chat_context(m) == clients.CLOUD_CONTEXT


def _tweaked(change):
    """models.toml joined with the committed example identity, as `manifest.load` joins
    it: models.toml alone carries no host addresses, so it never parses on its own."""
    import tomllib

    public = tomllib.loads((REPO_ROOT / "models.toml").read_text(encoding="utf-8"))
    local = tomllib.loads(manifest.EXAMPLE_PATH.read_text(encoding="utf-8"))
    data = manifest.merge_identity(public, local, manifest.EXAMPLE_PATH.name)
    change(data)
    return data


def test_opencode_and_aider_use_the_chat_endpoint_and_the_window(real):
    oc = clients.opencode_config(real)
    provider = oc["provider"]["offline"]
    assert provider["options"]["baseURL"] == "http://127.0.0.1:8090/chat/v1"
    assert provider["models"]["chat"]["limit"] == {"context": 32768, "output": 8192}
    assert oc["model"] == "offline/chat" and oc["autoupdate"] is False
    assert clients.aider_conf(real)["openai-api-base"] == "http://127.0.0.1:8090/chat/v1"
    assert clients.aider_metadata(real)["openai/chat"]["max_input_tokens"] == 32768


def test_continue_reaches_autocomplete_and_embeddings_through_their_endpoints(real):
    models = {mdl["roles"][0]: mdl for mdl in clients.continue_config(real)["models"]}
    assert models["chat"]["apiBase"] == "http://127.0.0.1:8090/chat/v1"
    assert models["autocomplete"]["apiBase"] == "http://127.0.0.1:8090/autocomplete"
    assert models["autocomplete"]["model"] == "autocomplete"
    assert models["embed"]["apiBase"] == "http://127.0.0.1:8090/embed/v1"
    assert clients.endpoint_url(real, "embed") == "http://127.0.0.1:8090/embed"
    assert clients.role_url(real, "embed") == "http://100.64.0.2:8013"


def test_continue_without_those_endpoints_has_chat_only(small_manifest):
    assert [mdl["roles"] for mdl in clients.continue_config(small_manifest)["models"]] == [
        ["chat", "edit", "apply"]
    ]


def test_to_yaml_shapes():
    text = clients.to_yaml(
        {
            "a": "x",
            "b": True,
            "c": 3,
            "d": [],
            "e": {},
            "f": ["p", "q"],
            "g": [{"k": 1, "l": ["z"]}],
            "h": {"i": False},
        }
    )
    assert text.splitlines() == [
        'a: "x"',
        "b: true",
        "c: 3",
        "d: []",
        "e: {}",
        "f:",
        '  - "p"',
        '  - "q"',
        "g:",
        "  - k: 1",
        "    l:",
        '      - "z"',
        "h:",
        "  i: false",
    ]


def test_parse_yaml_reads_back_what_to_yaml_writes(real):
    shapes = {
        "a": "x: y",
        "b": True,
        "d": [],
        "e": {},
        "f": ["p:1", 2],
        "g": [{"k": 1, "l": ["z"]}],
    }
    for data in (shapes, clients.continue_config(real), clients.aider_conf(real)):
        assert clients.parse_yaml("# a comment\n" + clients.to_yaml(data) + "\n") == data


@pytest.mark.parametrize("text", ["", "# only\n", "a", "a:\n", "a: x", "a: 1\n    b: 2"])
def test_parse_yaml_refuses_what_it_cannot_read(text):
    with pytest.raises(ValueError):
        clients.parse_yaml(text)


def test_router_base_and_store_dir(real):
    assert clients.router_base(real) == "http://127.0.0.1:8090"
    assert clients.store_dir(real) == r"C:\offline-ai\clients"


def test_place_script_never_overwrites(real):
    script = clients.place_script(real, clients.FILES)
    assert "if (Test-Path -LiteralPath $dst) { $kept+=$dst; continue }" in script
    assert r"'.config\opencode\opencode.json'" in script
    assert "claude-code" not in script, "Claude Code is a profile, never placed in ~/.claude"
    remote.ps_command(script)


def test_place_local_keeps_existing_configs(tmp_path):
    store, home = tmp_path / "store", tmp_path / "home"
    files = [
        clients.ClientFile("t", "t/a.json", ".t/a.json"),
        clients.ClientFile("t", "t/b.json", ".t/b.json"),
        clients.ClientFile("p", "p/profile.json"),
    ]
    for f in files:
        (store / f.repo_path).parent.mkdir(parents=True, exist_ok=True)
        (store / f.repo_path).write_text("new", encoding="utf-8")
    (home / ".t").mkdir(parents=True)
    (home / ".t" / "b.json").write_text("mine", encoding="utf-8")
    out = clients.place_local(files, store, home)
    assert out == {"placed": [str(home / ".t" / "a.json")], "kept": [str(home / ".t" / "b.json")]}
    assert (home / ".t" / "b.json").read_text(encoding="utf-8") == "mine"


# --- scripts/clients.py -------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, monkeypatch):
    mod = load_script("clients")
    monkeypatch.setattr(mod, "LOG", tmp_path / "logs" / "clients.json")
    monkeypatch.setattr(mod, "CLIENTS_DIR", tmp_path / "clients")
    return mod


def test_check_then_render_then_check(cli, capsys):
    assert cli.build_parser().parse_args([]).action == "check"
    assert cli.main(["check"]) == 1
    assert "stale" in capsys.readouterr().out
    assert cli.main(["render"]) == 0
    assert cli.main(["check"]) == 0
    assert json.loads(cli.LOG.read_text(encoding="utf-8"))["ok"] is True


def test_stale_and_write_all(cli, tmp_path):
    rendered = {"x/a.txt": "one\n", "b.txt": "two\n"}
    assert cli.stale(rendered, tmp_path / "f") == ["x/a.txt", "b.txt"]
    cli.write_all(rendered, tmp_path / "f")
    assert cli.stale(rendered, tmp_path / "f") == []
    (tmp_path / "f" / "b.txt").write_text("changed", encoding="utf-8")
    assert cli.stale(rendered, tmp_path / "f") == ["b.txt"]


class FakeClient:
    def __init__(self, scp_code: int = 0):
        self.scp_code = scp_code
        self.calls: list[list[str]] = []

    def __call__(self, argv, timeout):
        self.calls.append(argv)
        if argv[0] == "scp":
            return self.scp_code, "" if self.scp_code == 0 else "denied"
        return 0, remote.MARKER + json.dumps({"placed": ["a"], "kept": [], "ok": True})


def test_install_on_another_pc_copies_every_file_then_places(cli, real):
    fake = FakeClient()
    out = cli.install_one(real, "thin-laptop", "gpu-desktop", clients.render(real), fake)
    assert out["placed"] == ["a"]
    scps = [c[-1] for c in fake.calls if c[0] == "scp"]
    assert "thin-laptop:C:/offline-ai/clients/claude-code/settings.json" in scps and len(scps) == 5
    place = base64.b64decode(fake.calls[-1][-1].rsplit(" ", 1)[1]).decode("utf-16-le")
    assert "$env:USERPROFILE" in place


def test_install_here_writes_the_store_and_places_locally(cli, real, tmp_path, monkeypatch):
    monkeypatch.setattr(clients, "store_dir", lambda m: str(tmp_path / "store"))
    monkeypatch.setattr(cli.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    out = cli.install_one(real, "gpu-desktop", "gpu-desktop", clients.render(real))
    assert (tmp_path / "store" / "claude-code" / "settings.json").exists()
    assert len(out["placed"]) == 4 and out["kept"] == []


def test_install_all_reports_failures_and_unknown_clients(cli, real, monkeypatch):
    def boom(m, host, here, rendered):
        raise remote.RemoteError("ssh thin-laptop exit 255")

    monkeypatch.setattr(cli, "install_one", boom)
    results = cli.install_all(real, ["thin-laptop"], {})
    assert cli.failed(results) == results
    with pytest.raises(manifest.ManifestError, match="not a client"):
        cli.install_all(real, ["cpu-desktop"], {})
    assert cli.failed([{"host": "h", "result": {"placed": []}}]) == []


def test_main_install_and_error_paths(cli, monkeypatch):
    monkeypatch.setattr(
        cli, "install_all", lambda m, hosts, r: [{"host": "thin-laptop", "result": {"error": "x"}}]
    )
    assert cli.main(["install"]) == 1
    assert json.loads(cli.LOG.read_text(encoding="utf-8"))["ok"] is False
    monkeypatch.setattr(
        cli, "install_all", lambda m, hosts, r: (_ for _ in ()).throw(OSError("disk"))
    )
    assert cli.main(["install"]) == 2


def test_check_and_write_log(cli):
    cli.write_log({"a": 1})
    assert json.loads(cli.LOG.read_text(encoding="utf-8")) == {"a": 1}
    assert cli.check({}) == 0
