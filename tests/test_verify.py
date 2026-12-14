"""`offline_ai.verify` and `scripts/verify.py`: local and SSH checks, and the report."""

from __future__ import annotations

import base64
import json

import pytest
from conftest import PAYLOAD, PAYLOAD_SHA, load_script, manifest_data

from offline_ai import integrity, manifest, verify
from offline_ai.manifest import local_path, remote_path


def test_remote_script_lists_paths_quoted_and_hashes_unless_quick():
    script = verify.remote_script([r"C:\o\it's.gguf"], quick=False)
    assert "'C:\\o\\it''s.gguf'" in script
    assert "Get-FileHash" in script and verify.MARKER in script
    assert "Get-FileHash" not in verify.remote_script(["x"], quick=True)


def test_encode_ps_is_base64_utf16le():
    assert base64.b64decode(verify.encode_ps("é")).decode("utf-16-le") == "é"


def test_ssh_argv_encodes_the_script_as_utf16():
    argv = verify.ssh_argv("far-pc", "Write-Output 1")
    assert argv[:2] == ["ssh", "-o"] and "far-pc" in argv
    encoded = argv[-1].rsplit(" ", 1)[1]
    assert base64.b64decode(encoded).decode("utf-16-le") == "Write-Output 1"


def test_parse_remote_finds_the_marker_line_among_noise():
    out = "** WARNING: post-quantum\n#< CLIXML\n" + verify.MARKER + '{"a":{"size":1}}\n'
    assert verify.parse_remote(out) == {"a": {"size": 1}}
    with pytest.raises(ValueError):
        verify.parse_remote("nothing here")


def test_as_int_accepts_only_json_numbers():
    assert verify.as_int(5) == 5 and verify.as_int(5.0) == 5
    assert verify.as_int("5") == -1 and verify.as_int(None) == -1 and verify.as_int(True) == -1


@pytest.mark.parametrize(
    ("entry", "quick", "state"),
    [
        (None, False, integrity.MISSING),
        ({"size": -1, "part": 10}, False, integrity.PARTIAL),
        ({"size": 7}, False, integrity.WRONG_SIZE),
        ({"size": len(PAYLOAD), "sha256": "0" * 64}, False, integrity.BAD_HASH),
        ({"size": len(PAYLOAD), "sha256": PAYLOAD_SHA}, False, integrity.OK),
        ({"size": len(PAYLOAD), "sha256": ""}, True, integrity.OK),
    ],
)
def test_judge_remote(small_manifest, entry, quick, state):
    art = small_manifest.artifact("m1")
    assert verify.judge_remote(art, "p", entry, quick).state == state


def test_judge_remote_unpinned(small_manifest):
    art = small_manifest.artifact("m2")
    assert verify.judge_remote(art, "p", {"size": 10}, False).state == integrity.UNPINNED


def test_check_remote_runs_one_ssh_per_host(small_manifest):
    arts = small_manifest.for_host("far-pc")
    calls = []

    def runner(argv, timeout):
        calls.append(argv)
        data = {remote_path(small_manifest, arts[0]): {"size": 10, "sha256": "", "part": -1}}
        return 0, verify.MARKER + json.dumps(data)

    checks = verify.check_remote(small_manifest, "far-pc", arts, runner=runner)
    assert len(calls) == 1 and calls[0][5] == "far-pc"
    assert [c.state for c in checks] == [integrity.UNPINNED, integrity.MISSING]


def test_check_remote_reports_an_unreachable_host(small_manifest):
    arts = small_manifest.for_host("far-pc")
    checks = verify.check_remote(
        small_manifest, "far-pc", arts, runner=lambda a, t: (255, "ssh: connect timed out")
    )
    assert {c.state for c in checks} == {verify.UNREACHABLE}
    assert "timed out" in checks[0].detail
    assert verify.check_remote(small_manifest, "far-pc", [], runner=lambda a, t: (0, "")) == []


def test_run_ssh_turns_a_missing_binary_into_exit_255(monkeypatch):
    def boom(*a, **k):
        raise OSError("no ssh")

    monkeypatch.setattr(verify.subprocess, "run", boom)
    assert verify.run_ssh(["ssh"], 1) == (255, "no ssh")


def test_check_local_saves_the_hash_cache(small_manifest, tmp_path):
    art = small_manifest.artifact("m1")
    path = local_path(tmp_path, art)
    path.parent.mkdir(parents=True)
    path.write_bytes(PAYLOAD)
    assert [c.state for c in verify.check_local([art], tmp_path)] == [integrity.OK]
    assert str(path) in integrity.load_cache(tmp_path)


def test_format_and_summary(small_manifest):
    good = integrity.Check("m1", "p", integrity.OK, 1, 1)
    bad = integrity.Check("m2", "q", integrity.MISSING, 0, 10, "")
    rows = [("hub-pc", good), ("far-pc", bad)]
    text = verify.format_checks(rows)
    assert text.splitlines()[0].startswith("host") and "missing" in text
    result = verify.summary(rows)
    assert result["ok"] is False and result["checked"] == 2
    assert result["problems"] == [
        {"host": "far-pc", "artifact": "m2", "state": "missing", "path": "q", "detail": ""}
    ]
    assert verify.summary([("hub-pc", good)])["ok"] is True


# --- scripts/verify.py --------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, monkeypatch):
    mod = load_script("verify")
    monkeypatch.setattr(mod, "LOG", tmp_path / "logs" / "verify.json")
    monkeypatch.setenv(manifest.HOME_ENV, str(tmp_path / "store"))
    monkeypatch.setattr(mod.manifest, "load", lambda path: manifest.parse(manifest_data()))
    return mod


def _store_m1(tmp_path):
    path = tmp_path / "store" / "models" / "m1.gguf"
    path.parent.mkdir(parents=True)
    path.write_bytes(PAYLOAD)
    (tmp_path / "store" / "cache").mkdir()
    (tmp_path / "store" / "cache" / "llama.zip").write_bytes(b"zip")


def test_cli_checks_this_pc_by_default(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(cli.socket, "gethostname", lambda: "HUB-PC")
    _store_m1(tmp_path)
    assert cli.main([]) == 0
    log = json.loads(cli.LOG.read_text(encoding="utf-8"))
    assert log["ok"] and log["checked"] == 2


def test_cli_all_hosts_goes_over_ssh_for_the_others(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(cli.socket, "gethostname", lambda: "hub-pc")
    _store_m1(tmp_path)
    seen = []

    def fake_remote(m, host, arts, quick=False):
        seen.append((host, quick))
        return [integrity.Check(a.id, "p", integrity.MISSING, 0, a.size) for a in arts]

    monkeypatch.setattr(cli.verify, "check_remote", fake_remote)
    assert cli.main(["--all-hosts", "--quick"]) == 1
    assert seen == [("far-pc", True)]
    problems = json.loads(cli.LOG.read_text(encoding="utf-8"))["problems"]
    assert {p["host"] for p in problems} == {"far-pc"}


def test_cli_hub_checks_every_hosts_files_here(cli, tmp_path, monkeypatch):
    _store_m1(tmp_path)
    assert cli.main(["--hub"]) == 1  # m2 is far-pc's and not in this store
    log = json.loads(cli.LOG.read_text(encoding="utf-8"))
    assert [p["artifact"] for p in log["problems"]] == ["m2"]


def test_targets_and_collect(cli, tmp_path):
    m = manifest.parse(manifest_data())
    parse = cli.build_parser().parse_args
    assert cli.targets(m, parse([]), "hub-pc") == ["hub-pc"]
    assert cli.targets(m, parse(["--all-hosts"]), None) == ["hub-pc", "far-pc"]
    assert cli.targets(m, parse(["--host", "far-pc"]), "hub-pc") == ["far-pc"]
    with pytest.raises(manifest.ManifestError, match="unknown host"):
        cli.targets(m, parse(["--host", "ghost"]), "hub-pc")
    rows = cli.collect(m, parse(["--hub", "--include-optional"]), None)
    assert [c.artifact_id for _, c in rows] == ["m1", "m2", "alt", "zip"]


def test_cli_unknown_pc_or_host_exits_2_with_a_log(cli, monkeypatch):
    monkeypatch.setattr(cli.socket, "gethostname", lambda: "stranger")
    assert cli.main([]) == 2
    assert "not in the manifest" in json.loads(cli.LOG.read_text(encoding="utf-8"))["error"]
    assert cli.main(["--host", "ghost"]) == 2
