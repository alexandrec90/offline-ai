"""`offline_ai.mirror_check`: pip and npm through a stand-in runner, git for real."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import pytest

from offline_ai import mirror_check, remote
from offline_ai.healthcheck import FAIL, NOT_YET, OK


class Runner:
    """Records each command; `fail` names one whose argv should exit 1."""

    def __init__(self, fail: str = "", on_call=None):
        self.calls: list[list[str]] = []
        self.fail, self.on_call = fail, on_call

    def __call__(self, argv, timeout):
        self.calls.append(argv)
        if self.on_call:
            self.on_call(argv)
        return (1, "it broke") if self.fail and self.fail in argv else (0, "")


def put(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_run_reports_only_a_failure():
    assert mirror_check.run(Runner(), ["git", "x"]) == ""
    assert mirror_check.run(Runner("x"), ["git", "x"]) == "git exit 1: it broke"


def test_venv_python_is_inside_the_venv(tmp_path):
    folder = "Scripts" if sys.platform == "win32" else "bin"
    assert mirror_check.venv_python(tmp_path).parent == tmp_path / folder


def test_pip_installs_from_the_mirror_alone(tmp_path):
    runner = Runner()
    assert mirror_check.check_pip(tmp_path, tmp_path, runner).state == NOT_YET
    assert runner.calls == []
    wheel = put(tmp_path / "mirror/pip/simple/iniconfig/iniconfig-2.0.0-py3-none-any.whl")
    assert mirror_check.check_pip(tmp_path, tmp_path, runner).state == OK
    venv, install = runner.calls
    assert venv[1:3] == ["-m", "venv"]
    assert install[install.index("--index-url") + 1] == wheel.parent.parent.as_uri()
    assert {"--isolated", "--no-cache-dir"} <= set(install)
    assert mirror_check.check_pip(tmp_path, tmp_path, Runner("install")).state == FAIL


def test_static_server_serves_the_folder_and_records_requests(tmp_path):
    put(tmp_path / "a" / "f.tgz")
    with mirror_check.static_server(tmp_path) as (url, asked):
        with urllib.request.urlopen(f"{url}/a/f.tgz", timeout=5) as resp:  # noqa: S310 - our own localhost server
            assert resp.read() == b"x"
        assert asked == ["/a/f.tgz"]


def test_npm_project_locks_the_registrys_url(tmp_path):
    mirror_check.write_npm_project(tmp_path / "p", "0.4.0")
    lock = json.loads((tmp_path / "p" / "package-lock.json").read_text(encoding="utf-8"))
    entry = lock["packages"]["node_modules/json-schema"]
    assert entry["resolved"].endswith("registry.npmjs.org/json-schema/-/json-schema-0.4.0.tgz")


def test_npm_must_take_the_tarball_from_the_mirror(tmp_path, monkeypatch):
    monkeypatch.setattr(mirror_check.shutil, "which", lambda name: name)
    assert mirror_check.check_npm(tmp_path, tmp_path / "0", Runner()).state == NOT_YET
    put(tmp_path / "mirror/npm/json-schema/-/json-schema-0.4.0.tgz")

    def download(argv):
        base = argv[argv.index("--registry") + 1]
        url = f"{base}/json-schema/-/json-schema-0.4.0.tgz"
        urllib.request.urlopen(url, timeout=5).close()  # noqa: S310 - our own localhost server

    good = mirror_check.check_npm(tmp_path, tmp_path / "1", Runner(on_call=download))
    assert good.state == OK and "json-schema@0.4.0" in good.detail
    elsewhere = mirror_check.check_npm(tmp_path, tmp_path / "2", Runner())
    assert elsewhere.state == FAIL and "without asking the mirror" in elsewhere.detail
    assert mirror_check.check_npm(tmp_path, tmp_path / "3", Runner("ci")).state == FAIL
    monkeypatch.setattr(mirror_check.shutil, "which", lambda name: None)
    assert "install Node" in mirror_check.check_npm(tmp_path, tmp_path / "4", Runner()).detail


def test_pick_mirror_prefers_this_repository(tmp_path):
    assert mirror_check.pick_mirror(tmp_path) is None
    put(tmp_path / "aaa.git" / "HEAD")
    assert mirror_check.pick_mirror(tmp_path) == tmp_path / "aaa.git"
    put(tmp_path / "offline-ai.git" / "HEAD")
    assert mirror_check.pick_mirror(tmp_path) == tmp_path / "offline-ai.git"


def git(*args: object) -> None:
    code, out = remote.run_cmd(["git", *map(str, args)], 60)
    assert code == 0, out


@pytest.fixture
def store(tmp_path):
    """A store whose git mirror holds one commit."""
    work, bare = tmp_path / "work", tmp_path / "store" / "git" / "one.git"
    git("init", "--quiet", "-b", "main", work)
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
    git("-C", work, *identity, "commit", "--quiet", "--allow-empty", "--no-verify", "-m", "one")
    git("clone", "--quiet", "--bare", work, bare)
    return tmp_path / "store"


def test_git_clones_the_mirror_and_needs_its_head(store, tmp_path, monkeypatch):
    (tmp_path / "t1").mkdir()
    (tmp_path / "t2").mkdir()
    good = mirror_check.check_git(store, tmp_path / "t1", remote.run_cmd)
    assert good.state == OK and good.detail == "cloned one.git"
    (store / "git" / "one.git" / "HEAD").write_text("ref: refs/heads/gone\n", encoding="utf-8")
    assert mirror_check.check_git(store, tmp_path / "t2", remote.run_cmd).state == FAIL
    assert mirror_check.check_git(tmp_path, tmp_path, remote.run_cmd).state == NOT_YET
    monkeypatch.setattr(mirror_check.shutil, "which", lambda name: None)
    assert "install Git" in mirror_check.check_git(store, tmp_path, remote.run_cmd).detail


def test_check_mirrors_on_an_empty_store_is_not_yet_thrice(tmp_path):
    results = mirror_check.check_mirrors(tmp_path, Runner())
    assert [r.name for r in results] == ["pip mirror", "npm mirror", "git mirror"]
    assert {r.state for r in results} == {NOT_YET}
