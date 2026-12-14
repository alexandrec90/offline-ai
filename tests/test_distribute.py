"""`offline_ai.distribute` and `scripts/distribute.py`, against a fake far PC."""

from __future__ import annotations

import base64
import json

import pytest
from conftest import PAYLOAD, PAYLOAD_SHA, load_script, manifest_data

from offline_ai import distribute, integrity, manifest, remote
from offline_ai.manifest import local_path, remote_path


def _script(argv: list[str]) -> str:
    return base64.b64decode(argv[-1].rsplit(" ", 1)[1]).decode("utf-16-le")


class FarPC:
    """Answers the three PowerShell scripts and scp the way a Windows host would."""

    def __init__(
        self,
        have: dict[str, int] | None = None,
        free: int = 10**12,
        arrives_sha: str = PAYLOAD_SHA,
        scp_code: int = 0,
        reachable: bool = True,
    ):
        self.have = have or {}
        self.free = free
        self.arrives_sha = arrives_sha
        self.scp_code = scp_code
        self.reachable = reachable
        self.calls: list[list[str]] = []

    def __call__(self, argv, timeout):
        self.calls.append(argv)
        if not self.reachable:
            return 255, "ssh: connect to host far-pc port 22: Connection timed out"
        if argv[0] == "scp":
            return self.scp_code, "" if self.scp_code == 0 else "lost connection"
        script = _script(argv)
        if "foreach" in script:  # verify.remote_script, quick
            data = {}
            for path, size in self.have.items():
                data[path] = {"size": size, "sha256": "", "part": -1}
            return 0, remote.MARKER + json.dumps(data)
        if "Get-PSDrive" in script:
            return 0, remote.MARKER + json.dumps({"free": self.free})
        if "Move-Item" in script:
            ok = self.arrives_sha == PAYLOAD_SHA
            return 0, remote.MARKER + json.dumps({"ok": ok, "sha256": self.arrives_sha})
        raise AssertionError(f"unexpected script {script[:80]}")


@pytest.fixture
def hub(tmp_path):
    """A hub store holding m1 (whole) and llama.zip; far-pc needs m2 and zip."""
    m = manifest.parse(manifest_data())
    for art_id, data in (("m1", PAYLOAD), ("zip", b"zip")):
        path = local_path(tmp_path, m.artifact(art_id))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return m, tmp_path


def test_plan_sends_what_the_host_lacks_and_flags_what_the_hub_lacks(hub):
    m, root = hub
    far = FarPC()
    transfers = distribute.plan(m, ["far-pc"], root, runner=far)
    actions = {t.artifact.id: t.action for t in transfers}
    assert actions == {"m2": distribute.HUB_MISSING, "zip": distribute.SEND}
    assert "far-pc" in distribute.format_plan(transfers)


def test_plan_skips_what_the_host_already_has(hub):
    m, root = hub
    zip_path = remote_path(m, m.artifact("zip"))
    transfers = distribute.plan(m, ["far-pc"], root, runner=FarPC(have={zip_path: 3}))
    assert {t.artifact.id: t.action for t in transfers}["zip"] == distribute.HAVE


def test_plan_marks_an_unreachable_host(hub):
    m, root = hub
    transfers = distribute.plan(m, ["far-pc"], root, runner=FarPC(reachable=False))
    assert {t.action for t in transfers} == {distribute.UNREACHABLE}


def _send_m1(hub, far: FarPC):
    m, root = hub
    data = manifest_data()
    data["artifact"][0]["hosts"] = ["hub-pc", "far-pc"]
    m = manifest.parse(data)
    t = next(t for t in distribute.plan(m, ["far-pc"], root, runner=far) if t.artifact.id == "m1")
    assert t.action == distribute.SEND
    return distribute.send(t, m, root, runner=far), m


def test_send_copies_to_part_then_renames_after_the_hash(hub):
    far = FarPC()
    result, _m = _send_m1(hub, far)
    assert result.state == distribute.SENT
    scp = next(c for c in far.calls if c[0] == "scp")
    assert scp[-1] == "far-pc:C:/offline-ai/models/m1.gguf.part"
    finish = _script(far.calls[-1])
    assert PAYLOAD_SHA in finish and "Move-Item" in finish


def test_send_skips_a_host_short_of_disk(hub):
    far = FarPC(free=len(PAYLOAD))
    result, _ = _send_m1(hub, far)
    assert result.state == distribute.SKIPPED and "free" in result.detail
    assert not any(c[0] == "scp" for c in far.calls)


def test_send_reports_scp_failure_and_a_corrupt_arrival(hub):
    result, _ = _send_m1(hub, FarPC(scp_code=1))
    assert result.state == distribute.FAILED and "scp exit 1" in result.detail
    result, _ = _send_m1(hub, FarPC(arrives_sha="0" * 64))
    assert result.state == distribute.FAILED and "removed" in result.detail


def test_send_turns_a_dropped_ssh_into_a_failure(hub):
    m, root = hub
    t = distribute.Transfer(
        "far-pc",
        m.artifact("zip"),
        integrity.Check("zip", "p", integrity.MISSING, 0, 3),
        integrity.Check("zip", "p", integrity.OK, 3, 3),
    )
    result = distribute.send(t, m, root, runner=FarPC(reachable=False))
    assert result.state == distribute.FAILED and "timed out" in result.detail


def test_to_scp_path_and_the_scripts():
    assert distribute.to_scp_path(r"C:\offline-ai\models\a.gguf") == "C:/offline-ai/models/a.gguf"
    prep = distribute.prepare_script(r"C:\o\a.gguf", 5)
    assert "New-Item -ItemType Directory" in prep and ".part" in prep
    fin = distribute.finish_script(r"C:\o\a.gguf", "ab")
    assert "Get-FileHash" in fin and "'ab'" in fin


# --- scripts/distribute.py ----------------------------------------------------------


@pytest.fixture
def cli(hub, monkeypatch):
    m, root = hub
    mod = load_script("distribute")
    monkeypatch.setattr(mod, "LOG", root / "logs" / "distribute.json")
    monkeypatch.setenv(manifest.HOME_ENV, str(root))
    monkeypatch.setattr(mod.manifest, "load", lambda path: m)
    monkeypatch.setattr(mod.socket, "gethostname", lambda: "hub-pc")
    return mod


def test_build_parser_defaults_to_a_dry_run(cli):
    args = cli.build_parser().parse_args([])
    assert (args.go, args.host, args.include_optional) == (False, [], False)
    args = cli.build_parser().parse_args(["--go", "--host", "far-pc"])
    assert args.go and args.host == ["far-pc"]


def test_target_hosts_excludes_the_hub_and_needs_one(cli):
    m = manifest.parse(manifest_data())
    assert cli.target_hosts(m, [], "hub-pc") == ["far-pc"]
    with pytest.raises(manifest.ManifestError, match="not the hub"):
        cli.target_hosts(m, [], None)
    with pytest.raises(manifest.ManifestError, match="unknown host"):
        cli.target_hosts(m, ["ghost"], "hub-pc")


def test_cli_dry_run_sends_nothing(cli, monkeypatch, capsys):
    real_plan = distribute.plan
    monkeypatch.setattr(
        distribute, "plan", lambda mm, hosts, r, opt: real_plan(mm, hosts, r, opt, FarPC())
    )
    monkeypatch.setattr(distribute, "send", lambda *a, **k: pytest.fail("dry run sent"))
    assert cli.main([]) == 0
    assert "dry run" in capsys.readouterr().out
    assert json.loads(cli.LOG.read_text(encoding="utf-8"))["action"] == "plan"


def test_cli_go_sends_and_reports(cli, monkeypatch):
    real_plan = distribute.plan
    monkeypatch.setattr(
        distribute, "plan", lambda mm, hosts, r, opt: real_plan(mm, hosts, r, opt, FarPC())
    )
    sent = []

    def fake_send(t, mm, r):
        sent.append(t.artifact.id)
        return distribute.Result(t.host, t.artifact.id, distribute.SENT)

    monkeypatch.setattr(distribute, "send", fake_send)
    assert cli.main(["--go"]) == 1  # m2 is missing on the hub: reported, not hidden
    assert sent == ["zip"]
    log = json.loads(cli.LOG.read_text(encoding="utf-8"))
    assert log["ok"] is False and log["results"][0]["state"] == "sent"


def test_cli_error_is_logged(cli, monkeypatch):
    monkeypatch.setattr(cli.socket, "gethostname", lambda: "stranger")
    assert cli.main([]) == 2
    assert "not the hub" in json.loads(cli.LOG.read_text(encoding="utf-8"))["error"]


def test_write_log_overwrites(cli):
    cli.write_log({"a": 1})
    cli.write_log({"b": 2})
    assert json.loads(cli.LOG.read_text(encoding="utf-8")) == {"b": 2}
