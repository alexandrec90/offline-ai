"""`offline_ai.remote`: encoding, routing (with the admin hop) and the marker line."""

from __future__ import annotations

import base64

import pytest
from conftest import manifest_data

from offline_ai import manifest, remote


def _decode(command: str) -> str:
    return base64.b64decode(command.rsplit(" ", 1)[1]).decode("utf-16-le")


def test_ps_quote_doubles_single_quotes():
    assert remote.ps_quote("it's") == "'it''s'"


def test_encode_ps_is_base64_utf16le():
    assert base64.b64decode(remote.encode_ps("é")).decode("utf-16-le") == "é"


def test_ps_command_silences_progress_and_refuses_oversized_scripts():
    cmd = remote.ps_command("Write-Output 1")
    assert cmd.startswith("powershell -NoProfile -NonInteractive -EncodedCommand ")
    assert _decode(cmd) == "$ProgressPreference='SilentlyContinue';Write-Output 1"
    with pytest.raises(remote.RemoteError, match="too long"):
        remote.ps_command("x" * 20_000)


def test_here_runs_powershell_with_no_ssh():
    seen = []

    def runner(argv, timeout):
        seen.append(argv)
        return 0, remote.MARKER + '{"ok":true}'

    assert remote.run_ps(remote.Here(), "$x = 1", 5, runner) == {"ok": True}
    assert seen[0][0] == "powershell" and "ssh" not in seen[0]
    assert _decode(seen[0][-2] + " " + seen[0][-1]).endswith("$x = 1")


def test_emit_and_parse_marker_among_ssh_noise():
    assert remote.MARKER in remote.emit("$out") and "ConvertTo-Json" in remote.emit("$out")
    out = "** WARNING: post-quantum\n#< CLIXML\n" + remote.MARKER + '{"a":{"size":1}}\n'
    assert remote.parse_marker(out) == {"a": {"size": 1}}
    with pytest.raises(ValueError):
        remote.parse_marker("nothing here")


def _manifest():
    data = manifest_data()
    data["hosts"]["hub-pc"]["ssh"] = "me@100.1.1.1"
    data["hosts"]["hub-pc"]["admin_hop"] = "far-pc"
    return manifest.parse(data)


def test_route_to_another_pc_is_direct():
    rt = remote.route(_manifest(), "far-pc", "hub-pc")
    assert rt == remote.Route("far-pc")
    assert rt.argv("cmd") == ["ssh", *remote.SSH_OPTS, "far-pc", "cmd"]
    assert rt.scp_argv("C:/a", "C:/b") == ["scp", "-q", *remote.SSH_OPTS, "C:/a", "far-pc:C:/b"]


def test_route_to_this_pc_hops_out_and_back_for_an_admin_token():
    rt = remote.route(_manifest(), "hub-pc", "hub-pc")
    assert rt == remote.Route("me@100.1.1.1", "far-pc")
    argv = rt.argv("powershell -EncodedCommand X")
    assert argv[:-1] == ["ssh", *remote.SSH_OPTS, "far-pc"]
    assert argv[-1] == " ".join(
        ["ssh", *remote.SSH_OPTS, "me@100.1.1.1", "powershell -EncodedCommand X"]
    )
    with pytest.raises(remote.RemoteError):
        rt.scp_argv("a", "b")


def test_the_hop_is_reached_by_its_own_ssh_target_not_its_alias():
    """Aliases (`thin-laptop`) resolve nowhere: SSH needs the identity file's target."""
    data = manifest_data()
    data["hosts"]["hub-pc"]["admin_hop"] = "far-pc"
    data["hosts"]["far-pc"]["ssh"] = "me@100.1.1.2"
    rt = remote.route(manifest.parse(data), "hub-pc", "hub-pc")
    assert rt.hop == "me@100.1.1.2"
    data["hosts"]["far-pc"] |= {"ssh": "", "hostname": "FAR-7"}
    assert remote.route(manifest.parse(data), "far-pc", "hub-pc").target == "FAR-7"


def test_route_to_this_pc_without_a_hop_is_refused():
    with pytest.raises(remote.RemoteError, match="no admin_hop"):
        remote.route(manifest.parse(manifest_data()), "hub-pc", "hub-pc")


def test_run_cmd_turns_a_missing_binary_into_exit_255(monkeypatch):
    def boom(*a, **k):
        raise OSError("no ssh")

    monkeypatch.setattr(remote.subprocess, "run", boom)
    assert remote.run_cmd(["ssh"], 1) == (255, "no ssh")

    class Proc:
        returncode = 0
        stdout = "out"
        stderr = "err"

    monkeypatch.setattr(remote.subprocess, "run", lambda *a, **k: Proc())
    assert remote.run_cmd(["ssh"], 1) == (0, "outerr")


def test_run_ps_returns_the_emitted_value_or_raises():
    rt = remote.Route("far-pc")
    sent = []

    def runner(argv, timeout):
        sent.append(argv)
        return 0, remote.MARKER + '{"ok": true}'

    assert remote.run_ps(rt, "1", 5, runner) == {"ok": True}
    assert _decode(sent[0][-1]).endswith(";1")
    with pytest.raises(remote.RemoteError, match="exit 255: refused"):
        remote.run_ps(rt, "1", 5, lambda a, t: (255, "refused"))
