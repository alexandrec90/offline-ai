"""`offline_ai.manifest`: the real `models.toml` loads, and bad manifests are refused."""

from __future__ import annotations

import copy
from pathlib import Path, PureWindowsPath

import pytest
from conftest import manifest_data

from offline_ai import manifest
from offline_ai.manifest import ManifestError


def test_the_committed_models_toml_is_valid():
    m = manifest.load()
    assert m.roles["main"].host == "desktop-ml5f3pj"
    assert m.chain("chat") == ("main", "fallback")
    assert [r.name for r in m.local_chain("autocomplete")] == ["autocomplete"]
    assert m.providers["claude"].url == "https://api.anthropic.com"
    assert m.providers["claude"].key_env == "ANTHROPIC_API_KEY"
    assert "claude" not in m.chain("chat"), "local is the default: a cloud provider is opt-in"
    assert {r.name for r in m.roles_on("desktop-b9fc8vp")} == {"autocomplete", "embed"}
    assert not m.roles_on("alex-pc"), "alex-pc is client only"
    assert m.hosts["desktop-ml5f3pj"].admin_hop == "alex-pc"
    assert m.hosts["desktop-b9fc8vp"].admin_hop == ""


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
