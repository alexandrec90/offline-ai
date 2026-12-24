"""`offline_ai.remote`: encoding, routing (this PC included) and the marker line."""

from __future__ import annotations

import base64
import hashlib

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
    return manifest.parse(data)


def test_route_to_another_pc_is_direct():
    rt = remote.route(_manifest(), "far-pc", "hub-pc")
    assert rt == remote.Route("far-pc")
    assert rt.argv("cmd") == ["ssh", *remote.SSH_OPTS, "far-pc", "cmd"]
    assert rt.scp_argv("C:/a", "C:/b") == ["scp", "-q", *remote.SSH_OPTS, "C:/a", "far-pc:C:/b"]


@pytest.mark.parametrize("admin", [False, True])
def test_route_to_this_pc_never_leaves_it(admin):
    """It went out to the travel laptop and back, so with that off nothing here worked."""
    rt = remote.route(_manifest(), "hub-pc", "hub-pc", admin)
    assert isinstance(rt, remote.Elevated) is admin
    argv = rt.argv(remote.ps_command("1"))
    assert argv[0] == "powershell" and "ssh" not in " ".join(argv)
    with pytest.raises(remote.RemoteError, match="local"):
        rt.scp_argv("a", "b")


def test_another_pc_is_reached_by_its_ssh_target_not_its_alias():
    """Aliases (`thin-laptop`) resolve nowhere: SSH needs the identity file's target."""
    data = manifest_data()
    data["hosts"]["far-pc"] |= {"ssh": "", "hostname": "FAR-7"}
    assert remote.route(manifest.parse(data), "far-pc", "hub-pc", True).target == "FAR-7"


def test_elevated_asks_windows_and_checks_the_script_it_is_handed():
    encoded = remote.ps_command("Write-Output 1").split()[-1]
    outer = remote.Elevated().argv(remote.ps_command("Write-Output 1"))[-1]
    assert "-Verb RunAs -Wait" in outer and f"'{encoded}'" in outer
    inner = _decode("x " + outer.split("-EncodedCommand ")[1].split("'")[0])
    assert hashlib.sha256(encoded.encode()).hexdigest() in inner and "exit 3" in inner
    assert '"' not in outer  # it is one argument on a command line


@pytest.mark.local  # Windows PowerShell, which the CI runner has not got
def test_elevated_brings_the_result_back(monkeypatch):
    """The real round trip, minus the prompt: `-Verb RunAs` is all that is taken out."""

    def unprompted(argv, timeout):
        return remote.run_cmd([a.replace("-Verb RunAs ", "") for a in argv], timeout)

    script = "try {throw 'it''s \N{LATIN SMALL LETTER E WITH ACUTE}'} catch {"
    script += remote.emit("@{error=$_.Exception.Message}") + "}"
    out = remote.run_ps(remote.Elevated(), script, 60, unprompted)
    assert isinstance(out, dict) and str(out["error"]).startswith("it's ")


@pytest.mark.local  # Windows PowerShell, which the CI runner has not got
def test_a_prompt_nobody_approved_says_so():
    """PowerShell's own error ends in two lines that name no reason."""

    def refused(argv, timeout):
        broken = [a.replace("Start-Process powershell", "throw 'canceled';") for a in argv]
        return remote.run_cmd(broken, timeout)

    out = remote.run_ps(remote.Elevated(), "1", 60, refused)
    assert out == {"error": "not run as administrator: canceled"}


def test_a_failure_names_where_it_happened():
    with pytest.raises(remote.RemoteError, match=r"^this PC exit 1: canceled"):
        remote.run_ps(remote.Elevated(), "1", 5, lambda a, t: (1, "canceled by the user"))
    with pytest.raises(remote.RemoteError, match=r"^ssh far-pc exit 255"):
        remote.run_ps(remote.Route("far-pc"), "1", 5, lambda a, t: (255, "refused"))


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
