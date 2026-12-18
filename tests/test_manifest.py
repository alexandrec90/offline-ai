"""`offline_ai.manifest`: the real `models.toml` loads, and bad manifests are refused."""

from __future__ import annotations

import copy
import os
import subprocess
import tomllib
from pathlib import Path, PureWindowsPath

import pytest
from conftest import REPO_ROOT, manifest_data

from offline_ai import manifest
from offline_ai.manifest import ManifestError


def test_the_committed_models_toml_is_valid():
    m = manifest.load()
    assert m.roles["main"].host == "gpu-desktop"
    assert m.chain("chat") == ("main", "fallback", "placeholder")
    assert [r.name for r in m.local_chain("autocomplete")] == ["autocomplete"]
    assert m.providers["placeholder"].kind == manifest.PLACEHOLDER
    for endpoint, chain in m.endpoints.items():
        assert chain[-1] == "placeholder", (
            f"{endpoint}: anything after the placeholder is never reached"
        )
    assert m.providers["claude"].url == "https://api.anthropic.com"
    assert m.providers["claude"].key_env == "ANTHROPIC_API_KEY"
    assert "claude" not in m.chain("chat"), "local is the default: a cloud provider is opt-in"
    assert {r.name for r in m.roles_on("cpu-desktop")} == {"autocomplete", "embed"}
    assert not m.roles_on("thin-laptop"), "the thin laptop is client only"
    assert m.hosts["gpu-desktop"].admin_hop == "thin-laptop"
    assert m.hosts["cpu-desktop"].admin_hop == ""
    assert m.identity == str(manifest.EXAMPLE_PATH), "conftest pins the example identity"
    assert m.hosts["gpu-desktop"].ssh_target == "me@100.64.0.1"


def test_the_public_files_name_no_pc_address_or_account():
    """The repository is public: who each alias is lives in the gitignored identity file."""
    raw = tomllib.loads(manifest.MANIFEST_PATH.read_text(encoding="utf-8"))
    leaked = {a: sorted(set(h) & manifest.IDENTITY_KEYS) for a, h in raw["hosts"].items()}
    assert not any(leaked.values()), leaked
    assert "pool" not in raw["store"]
    local_path = manifest.real_identity()
    local = (
        {}
        if local_path == manifest.EXAMPLE_PATH
        else tomllib.loads(local_path.read_text(encoding="utf-8"))
    )
    secrets = {str(v) for h in local.get("hosts", {}).values() for v in h.values()}
    secrets |= {str(v) for v in local.get("store", {}).values()}
    user = Path.home().name
    secrets |= {f"users\\{user}\\", f"users/{user}/"}  # the account, as a path segment
    tracked = (
        subprocess.run(
            ["git", "ls-files", "-z"],  # noqa: S607 - git from PATH, as every CI job runs it
            cwd=REPO_ROOT,
            capture_output=True,
            check=True,
        )
        .stdout.decode()
        .split("\0")
    )
    for rel in filter(None, tracked):
        path = REPO_ROOT / rel
        if (
            rel.startswith("scripts/hooks/")
            or not path.is_file()
            or path.suffix in {".png", ".ico"}
        ):
            continue  # the vendored harness is devkit's, gated against drift there
        text = path.read_text(encoding="utf-8", errors="replace").lower()
        found = [s for s in secrets if len(s) > 3 and s.lower() in text]
        assert not found, f"{rel} names {found}"


def test_the_example_identity_covers_every_host_and_reaches_nothing_real():
    example = tomllib.loads(manifest.EXAMPLE_PATH.read_text(encoding="utf-8"))
    assert set(example["hosts"]) == set(manifest.load().hosts)
    for alias, ident in example["hosts"].items():
        assert ident["tailscale_ip"].startswith("100.64.0."), alias


def test_identity_path_lookup_order(tmp_path):
    env_file = tmp_path / "mine.toml"
    assert manifest.identity_path({"OFFLINE_AI_HOSTS": str(env_file)}) == env_file
    store = tmp_path / "store"
    store.mkdir()
    found = manifest.identity_path({"OFFLINE_AI_HOME": str(store)})
    assert found in {REPO_ROOT / "hosts.local.toml", manifest.EXAMPLE_PATH}
    if found == manifest.EXAMPLE_PATH:
        (store / "hosts.local.toml").write_text("", encoding="utf-8")
        assert manifest.identity_path({"OFFLINE_AI_HOME": str(store)}) == store / "hosts.local.toml"
    assert manifest.real_identity() == manifest.identity_path(
        {k: v for k, v in os.environ.items() if k != "OFFLINE_AI_HOSTS"}
    )


def test_merge_identity_lays_the_local_file_over_models_toml():
    public = {
        "store": {"root": "C:/s"},
        "hosts": {"a": {"ram_gb": 8, "build": "cpu"}},
        "endpoints": {"chat": ["x"], "embed": ["e"]},
    }
    local = {
        "store": {"pool": "http://p"},
        "hosts": {"a": {"tailscale_ip": "100.64.0.9", "hostname": "A-PC"}},
        "endpoints": {"chat": ["x", "cloud"]},
        "providers": {"cloud": {"kind": "openai", "model": "m"}},
    }
    merged = manifest.merge_identity(public, local, "here.toml")
    assert merged["store"] == {"root": "C:/s", "pool": "http://p"}
    assert merged["hosts"]["a"] == {
        "ram_gb": 8,
        "build": "cpu",
        "tailscale_ip": "100.64.0.9",
        "hostname": "A-PC",
    }
    assert merged["endpoints"] == {"chat": ["x", "cloud"], "embed": ["e"]}
    assert "tailscale_ip" not in public["hosts"]["a"], "the public data is not modified"


@pytest.mark.parametrize(
    ("local", "message"),
    [
        ({"secrets": {}}, r"unknown table\(s\) \['secrets'\]"),
        ({"hosts": {"ghost": {"tailscale_ip": "1"}}}, "hosts.ghost is no host"),
        ({"hosts": {"a": "1.2.3.4"}}, "expected a table"),
        ({"hosts": {"a": {"tailscale_ip": "1", "ram_gb": 64}}}, r"not \['ram_gb'\]"),
        ({}, r"no tailscale_ip for \['a'\]"),
    ],
)
def test_merge_identity_refuses(local, message):
    public = {"hosts": {"a": {"ram_gb": 8}}}
    with pytest.raises(ManifestError, match=message):
        manifest.merge_identity(public, local, "here.toml")


def test_load_joins_models_toml_with_a_given_identity(tmp_path):
    ident = tmp_path / "ident.toml"
    text = manifest.EXAMPLE_PATH.read_text(encoding="utf-8").replace("100.64.0.3", "100.64.9.9")
    ident.write_text(text, encoding="utf-8")
    m = manifest.load(identity=ident)
    assert m.hosts["laptop"].tailscale_ip == "100.64.9.9" and m.identity == str(ident)


def test_hosts_resolve_ssh_and_hostnames(small_manifest):
    data = manifest_data()
    data["hosts"]["far-pc"]["hostname"] = "FAR-PC-7"
    data["hosts"]["hub-pc"]["admin_hop"] = "far-pc"
    m = manifest.parse(data)
    assert manifest.this_host(m, "far-pc-7") == "far-pc"
    assert manifest.this_host(m, "far-pc") is None, "a hostname, once known, is the match"
    assert m.hosts["far-pc"].ssh_target == "far-pc"
    assert manifest.Host("a", "1", 1, 1, 0, "cpu", "", hostname="H").ssh_target == "H"
    assert manifest.Host("a", "1", 1, 1, 0, "cpu", "").ssh_target == "a"
    data["hosts"]["hub-pc"]["admin_hop"] = "ghost"
    with pytest.raises(ManifestError, match="admin_hop 'ghost' is no host"):
        manifest.parse(data)


def test_no_server_takes_a_port_seaweedfs_holds():
    """Every PC may be a storage node: volume server, its gRPC port, and the S3 gateway."""
    taken = {8080, 18080, 8333}
    assert not {r.name: r.port for r in manifest.load().roles.values() if r.port in taken}


def test_every_committed_artifact_is_pinned_to_a_hash_and_a_revision():
    for art in manifest.load().artifacts:
        assert len(art.sha256) == 64, art.id
        assert "/resolve/main/" not in art.url, f"{art.id}: pin a commit, not main"


def test_no_role_model_exceeds_its_hosts_memory():
    """A model larger than RAM + VRAM cannot run there at all."""
    m = manifest.load()
    for role in m.roles.values():
        host = m.hosts[role.host]
        size_gb = m.artifact(role.model).size / 1e9
        assert size_gb < host.ram_gb + host.vram_gb - 2, (role.name, size_gb)


def test_parse_builds_hosts_roles_and_artifacts(small_manifest):
    assert small_manifest.hosts["far-pc"].build == "cpu"
    assert small_manifest.roles["main"].port == 8080
    assert small_manifest.artifact("zip").subdir == "cache"
    assert small_manifest.artifact("m1").subdir == "models"
    with pytest.raises(KeyError):
        small_manifest.artifact("nope")


def test_for_host_leaves_out_optional_unless_asked(small_manifest):
    assert [a.id for a in small_manifest.for_host("hub-pc")] == ["m1", "zip"]
    assert [a.id for a in small_manifest.for_host("hub-pc", include_optional=True)] == [
        "m1",
        "alt",
        "zip",
    ]


def test_a_model_carries_its_run_settings_and_a_role_only_its_placement():
    data = manifest_data()
    data["artifact"][0].update(
        ctx=32768, gpu_layers="AUTO", n_cpu_moe=24, chat_template="llama3", args=["--temp", "0.7"]
    )
    m = manifest.parse(data)
    art = m.artifact("m1")
    assert (art.ctx, art.gpu_layers, art.n_cpu_moe, art.chat_template, art.args) == (
        32768,
        "",  # auto: --fit places the layers
        24,
        "llama3",
        ("--temp", "0.7"),
    )
    assert m.model_of(m.roles["main"]) == art
    assert m.ctx_of(m.roles["main"]) == 32768
    data["roles"]["main"]["ctx"] = 8192
    assert manifest.parse(data).ctx_of(manifest.parse(data).roles["main"]) == 8192


def test_run_settings_are_read_for_models_only():
    zip_entry = dict(manifest_data()["artifact"][3], ctx=99, args=["--x"])
    art = manifest.parse_artifact(zip_entry, 0)
    assert (art.ctx, art.args) == (0, ())


def test_an_external_role_needs_no_artifact_and_names_that_apps_model():
    data = manifest_data()
    data["roles"]["ollama"] = {
        "engine": "external",
        "host": "far-pc",
        "model": "qwen2.5-coder:7b",
        "port": 11434,
    }
    m = manifest.parse(data)
    role = m.roles["ollama"]
    assert role.engine == manifest.EXTERNAL
    assert m.model_of(role) is None
    assert m.ctx_of(role) == manifest.DEFAULT_CTX


def test_an_optional_model_a_role_runs_is_required():
    data = manifest_data()
    assert manifest.parse(data).is_optional(manifest.parse(data).artifact("alt"))
    data["roles"]["main"]["model"] = "alt"
    m = manifest.parse(data)
    assert not m.is_optional(m.artifact("alt"))
    assert [a.id for a in m.for_host("hub-pc")] == ["m1", "alt", "zip"]


def test_a_placeholder_provider_needs_no_url_key_or_model():
    data = manifest_data()
    data["providers"] = {"stub": {"kind": "placeholder"}}
    data["endpoints"]["chat"] = ["main", "stub"]
    p = manifest.parse(data).providers["stub"]
    assert (p.kind, p.url, p.key_env, p.model) == (manifest.PLACEHOLDER, "", "", "")


def _mutated(path: list, value: object) -> dict:
    data = copy.deepcopy(manifest_data())
    target = data
    for key in path[:-1]:
        target = target[key]
    if value is _DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return data


_DELETE = object()


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (["schema"], 2, "unsupported schema"),
        (["store", "root"], _DELETE, "missing `root`"),
        (["hosts", "far-pc", "build"], "rocm", "build 'rocm'"),
        (["artifact", 0, "kind"], "dataset", "kind 'dataset'"),
        (["artifact", 0, "sha256"], "abc", "64 hex"),
        (["artifact", 0, "size"], 0, "size must be positive"),
        (["artifact", 0, "file"], "../evil.gguf", "bare file name"),
        (["artifact", 0, "url"], "http://example.invalid/x", "must be https"),
        (["artifact", 0, "hosts"], [], "hosts is empty"),
        (["artifact", 0, "hosts"], ["ghost"], "unknown host 'ghost'"),
        (["artifact", 1, "id"], "m1", "duplicate artifact ids"),
        (["roles", "main", "host"], "ghost", "unknown host 'ghost'"),
        (["roles", "main", "model"], "zip", "not a model artifact"),
        (["roles", "main", "host"], "far-pc", "not stored on 'far-pc'"),
        (["endpoints", "chat"], ["main", "nope"], "'nope' is no role or provider"),
        (["endpoints", "chat"], [], "non-empty list"),
        (["endpoints"], {"embed": ["main"]}, "endpoints.chat: every client needs it"),
        (["endpoints", "v1"], ["main"], "not a usable URL path segment"),
        (["endpoints", "Big Chat"], ["main"], "not a usable URL path segment"),
        (["roles", "fallback_order"], ["main"], "moved: list the chain as endpoints.chat"),
        (["roles", "main"], "hub-pc", r"roles\.main: expected a table"),
        (["providers"], {"c": {"kind": "gemini", "model": "x"}}, "kind 'gemini'"),
        (["providers"], {"c": {"kind": "anthropic"}}, "missing `model`"),
        (["providers"], {"c": {"kind": "openai-compatible", "model": "x"}}, "must be https"),
        (
            ["providers"],
            {"c": {"kind": "openai-compatible", "model": "x", "url": "https://h"}},
            "key_env names no environment variable",
        ),
        (["providers"], {"main": {"kind": "openai", "model": "x"}}, "both a role and a provider"),
        (["artifact", 0, "gpu_layers"], "most", "gpu_layers 'most'"),
        (["artifact", 0, "chat_template"], "{{ messages }}", "built-in name"),
        (["artifact", 0, "ctx"], -1, "cannot be negative"),
        (["artifact", 0, "n_cpu_moe"], -2, "cannot be negative"),
        (["roles", "main", "engine"], "ollama", "engine 'ollama'"),
        (["roles", "main", "chat_template"], "chatml", "belongs to the model"),
        (["roles", "main", "n_cpu_moe"], 20, "belongs to the model"),
    ],
)
def test_parse_refuses_what_nothing_downstream_could_act_on(path, value, message):
    with pytest.raises(ManifestError, match=message):
        manifest.parse(_mutated(path, value))


def test_a_provider_takes_its_presets_and_joins_a_chain():
    data = manifest_data()
    data["providers"] = {
        "cloud": {"kind": "openrouter", "model": "qwen/qwen3-coder", "drop_fields": ["top_k"]},
        "mine": {
            "kind": "openai-compatible",
            "model": "m",
            "url": "https://llm.example.invalid/",
            "key_env": "MY_KEY",
        },
    }
    data["endpoints"]["chat"] = ["main", "cloud", "mine"]
    m = manifest.parse(data)
    assert m.providers["cloud"] == manifest.Provider(
        "cloud",
        "openrouter",
        "https://openrouter.ai/api",
        "qwen/qwen3-coder",
        "OPENROUTER_API_KEY",
        ("top_k",),
    )
    assert m.providers["mine"].url == "https://llm.example.invalid"
    assert [r.name for r in m.local_chain("chat")] == ["main"]
    assert m.chain("nothing") == ()


def test_two_roles_cannot_share_a_port_on_one_host():
    data = manifest_data()
    data["artifact"][2]["optional"] = False
    data["roles"]["second"] = {"host": "hub-pc", "model": "alt", "port": 8080}
    with pytest.raises(ManifestError, match="port 8080 on hub-pc is taken"):
        manifest.parse(data)


def test_a_client_only_host_serves_nothing():
    data = manifest_data()
    data["hosts"]["hub-pc"]["build"] = "none"
    with pytest.raises(ManifestError, match="serves nothing"):
        manifest.parse(data)


def test_store_root_prefers_the_environment(small_manifest):
    assert manifest.store_root(small_manifest, {}) == Path(r"C:\offline-ai")
    assert manifest.store_root(small_manifest, {"OFFLINE_AI_HOME": "D:/x"}) == Path("D:/x")


def test_paths_put_models_and_zips_in_their_subdirs(small_manifest, tmp_path):
    m1 = small_manifest.artifact("m1")
    assert manifest.local_path(tmp_path, m1) == tmp_path / "models" / "m1.gguf"
    remote = manifest.remote_path(small_manifest, small_manifest.artifact("zip"))
    assert PureWindowsPath(remote) == PureWindowsPath(r"C:\offline-ai\cache\llama.zip")


def test_the_dataclasses_build_directly_and_answer_queries():
    host = manifest.Host("pc", "100.0.0.1", 4, 16, 0, "cpu", "pc")
    model = manifest.Artifact("a", "model", "a.gguf", 1, "", "https://x/a", ("pc",))
    zip_ = manifest.Artifact(
        "z", "llama-cpp", "z.zip", 1, "", "https://x/z", ("pc",), build="cpu", version="b1"
    )
    role = manifest.Role("r", "pc", "a", 8080)
    m = manifest.Manifest(r"C:\s", "", {"pc": host}, {"r": role}, {"chat": ("r",)}, (model, zip_))
    assert host.admin_hop == "" and model.subdir == "models" and zip_.subdir == "cache"
    assert m.for_host("pc") == [model, zip_]
    assert m.roles_on("pc") == [role] and m.llama_zips("pc") == [zip_]
    assert m.artifact("z") is zip_


def test_this_host_matches_hostnames_case_insensitively(small_manifest):
    assert manifest.this_host(small_manifest, "HUB-PC") == "hub-pc"
    assert manifest.this_host(small_manifest, "stranger") is None
