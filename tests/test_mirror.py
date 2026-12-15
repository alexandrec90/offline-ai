"""`offline_ai.mirror` and the five `scripts/mirror_*.py`: a dry run unless told `--go`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from conftest import load_script

from offline_ai import fetch, git_mirror, manifest, mirror, npm_mirror, pip_mirror, supplies
from offline_ai.lookup import Lookup
from offline_ai.manifest import Artifact

SUPPLIES = """
schema = 1
hub = "desktop-ml5f3pj"
[projects]
root = 'unused'
[pip]
pythons = ["3.12"]
extra = ["pip"]
[npm]
extra = ["n@1.0.0"]
[[supply]]
id = "doc"
kind = "docs"
file = "doc.zim"
size = 1000
url = "https://x.invalid/doc.zim"
[[supply]]
id = "huge"
kind = "docs"
file = "huge.zim"
size = 9000
url = "https://x.invalid/huge.zim"
optional = true
[[supply]]
id = "setup"
kind = "installer"
file = "setup.exe"
size = 500
url = "https://x.invalid/setup.exe"
"""


def nothing(ctx: mirror.Context) -> mirror.Plan:
    return mirror.FilePlan([])


EMPTY = mirror.Mirror("pip", Path("C:/r/scripts/mirror_pip.py"), "x", nothing)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A store, one project, no game, no network: what a script's `main` needs."""
    monkeypatch.setenv(manifest.HOME_ENV, str(tmp_path / "store"))
    monkeypatch.setattr(fetch, "open_url", lambda *a, **k: pytest.fail("touched the network"))
    monkeypatch.setattr(mirror.fetch.Gate, "game_running", lambda self, force=False: None)
    path = tmp_path / "supplies.toml"
    path.write_text(SUPPLIES, encoding="utf-8")
    (tmp_path / "projects" / "p").mkdir(parents=True)
    return tmp_path


def run(name: str, env: Path, *argv: str) -> tuple[int, dict]:
    script = load_script(f"mirror_{name}")
    logs = env / "logs"
    flags = ["--supplies", str(env / "supplies.toml"), "--projects", str(env / "projects")]
    code = mirror.main(script.MIRROR, [*flags, *argv], logs)
    return code, json.loads((logs / f"mirror-{name}.json").read_text(encoding="utf-8"))


def no_fetch(monkeypatch):
    monkeypatch.setattr(fetch, "run", lambda *a, **k: pytest.fail("a dry run downloaded"))


@pytest.mark.parametrize(
    ("name", "argv", "total"),
    [("docs", [], 1000), ("docs", ["--include-optional"], 10000), ("installers", [], 500)],
)
def test_listed_supplies_print_a_dry_run_with_a_total(env, capsys, monkeypatch, name, argv, total):
    no_fetch(monkeypatch)
    code, log = run(name, env, *argv)
    assert code == 0 and log["action"] == "plan"
    assert log["total_bytes"] == log["to_fetch_bytes"] == total
    out = capsys.readouterr().out
    assert "TOTAL" in out and "dry run: nothing fetched" in out


def test_pip_and_npm_plan_the_projects_files(env, monkeypatch):
    no_fetch(monkeypatch)
    project = env / "projects" / "p"
    wheel = "https://x.invalid/a-1-py3-none-any.whl"
    (project / "uv.lock").write_text(
        '[[package]]\nname = "a"\nversion = "1"\nsource = { registry = "r" }\n'
        f'wheels = [{{ url = "{wheel}", hash = "sha256:aa", size = 40 }}]\n',
        encoding="utf-8",
    )
    tarball = "https://x.invalid/b-1.0.0.tgz"
    lock = {"packages": {"node_modules/b": {"version": "1.0.0", "resolved": tarball}}}
    (project / "package-lock.json").write_text(json.dumps(lock), encoding="utf-8")
    cache = {f"size:{tarball}": 60}
    (env / "logs").mkdir()
    (env / "logs" / "mirror-lookup.json").write_text(json.dumps(cache), encoding="utf-8")

    code, log = run("pip", env, "--offline")
    assert (code, log["total_bytes"]) == (0, 40)
    assert log["unresolved"] == ["pip==latest: no answer from PyPI"]
    code, log = run("npm", env, "--offline")
    assert (code, log["total_bytes"]) == (0, 60)
    assert log["unresolved"] == ["n@1.0.0: no answer from the npm registry"]


def test_git_script_plans_from_this_checkouts_owner(env, monkeypatch):
    seen = {}

    def build(ctx, checkout, here, runner):
        seen["checkout"] = checkout
        return git_mirror.GitPlan([], "", runner)

    monkeypatch.setattr(git_mirror, "build", build)
    code, log = run("git", env)
    assert code == 0 and log["total_bytes"] == 0
    assert seen["checkout"] == manifest.REPO_ROOT


def test_go_downloads_then_finishes_and_fails_loudly(env, monkeypatch):
    monkeypatch.setattr(
        fetch,
        "run",
        lambda items, root, gate, cache: [fetch.Outcome("doc", fetch.FAILED, 0, "boom")],
    )
    code, log = run("docs", env, "--go")
    assert code == 1 and log["ok"] is False
    assert log["outcomes"][0]["detail"] == "boom"


def context(env: Path) -> mirror.Context:
    return mirror.Context(
        args=mirror.build_parser(EMPTY).parse_args([]),
        supplies=supplies.load(env / "supplies.toml"),
        manifest=manifest.load(),
        root=env / "store",
        projects=env / "projects",
        lookup=Lookup(env / "c.json", online=False),
        gate=fetch.Gate(yield_to=()),
    )


def test_file_plan_passes_what_was_downloaded_to_its_finish(env, monkeypatch):
    ctx = context(env)
    monkeypatch.setattr(
        fetch, "run", lambda items, root, gate, cache: [fetch.Outcome("doc", fetch.DONE, 1)]
    )
    docs = ctx.supplies.of_kind("docs")
    plan = mirror.file_plan(ctx, docs, finish=lambda root, arts, outs: [f"bad {arts[0].id}"])
    assert isinstance(plan, mirror.FilePlan)
    ok, result = plan.go(ctx)
    assert not ok and result["problems"] == ["bad doc"]
    assert mirror.file_plan(ctx, docs).go(ctx)[0] is True
    assert mirror.file_plan(ctx, docs, unresolved=["y"]).go(ctx)[0] is False
    assert mirror.no_finish(env, docs, []) == []


def test_a_long_plan_prints_its_largest_files_but_totals_them_all(env):
    arts = [
        Artifact(f"a{i}", "docs", f"a{i}", i + 1, "", "https://x.invalid", ("h",))
        for i in range(mirror.MAX_ROWS + 5)
    ]
    text = mirror.file_plan(context(env), arts, ["lost: why"], ["a note"]).text(8)
    assert "... and 5 smaller" in text and "a0 " not in text
    assert f"{len(arts)} files, {sum(a.size for a in arts)} B in all" in text
    assert "note: a note" in text and "lost: why" in text


def test_go_outside_the_window_plans_nothing(env, monkeypatch):
    monkeypatch.setattr(mirror, "may_start", lambda gate: "outside the download window")
    no_fetch(monkeypatch)
    code, log = run("docs", env, "--go", "--window", "01:00-07:00")
    assert code == 0 and log["paused"] == "outside the download window"


def test_may_start_waits_for_the_game_after_the_window():
    class Gate(fetch.Gate):
        def __init__(self, stop: str | None, game: str | None):
            super().__init__()
            self.stop, self.game = stop, game

        def stop_reason(self) -> str | None:
            return self.stop

        def wait_while_game(self) -> str | None:
            return self.game

    assert mirror.may_start(Gate("closed", None)) == "closed"
    assert mirror.may_start(Gate(None, "closed while yielding")) == "closed while yielding"
    assert mirror.may_start(Gate(None, None)) is None


def test_a_dry_run_during_a_game_stays_off_the_network(env, monkeypatch, capsys):
    monkeypatch.setattr(mirror.fetch.Gate, "game_running", lambda self, force=False: "D2R.exe")
    seen = []
    thing = mirror.Mirror(
        "t", Path("t.py"), "t", lambda ctx: seen.append(ctx.lookup.online) or mirror.FilePlan([])
    )
    assert mirror.main(thing, ["--supplies", str(env / "supplies.toml")], env / "logs") == 0
    assert seen == [False] and "D2R.exe is running" in capsys.readouterr().out


def test_errors_are_logged_and_exit_2(env):
    code, log = run("pip", env, "--projects", str(env / "nowhere"))
    assert code == 2 and "does not exist" in log["error"]
    bad = (env / "supplies.toml").read_text(encoding="utf-8").replace("desktop-ml5f3pj", "who")
    (env / "supplies.toml").write_text(bad, encoding="utf-8")
    code, log = run("docs", env)
    assert code == 2 and "hub 'who'" in log["error"]


def test_gate_from_yields_to_d2r_unless_told_not_to():
    parser = mirror.build_parser(EMPTY)
    default = mirror.gate_from(parser.parse_args([]))
    assert (default.yield_to, default.window) == (fetch.DEFAULT_YIELD_TO, None)
    other = mirror.gate_from(
        parser.parse_args(["--no-yield", "--max-mbps", "4", "--window", "01:00-07:00"])
    )
    assert (other.yield_to, other.max_mbps) == ((), 4.0) and other.window


def test_each_mirror_schedules_its_own_task(env, monkeypatch):
    flags = ["--schedule", "01:00", "--max-mbps", "4", "--projects", "C:/p q", "--no-yield"]
    argv = mirror.schedule_argv(EMPTY, mirror.build_parser(EMPTY).parse_args(flags))
    assert argv[argv.index("/TN") + 1] == "offline-ai-mirror-pip"
    command = argv[argv.index("/TR") + 1]
    assert f"--go --window {mirror.DEFAULT_WINDOW} --max-mbps 4" in command
    assert "--no-yield" in command and "p q" in command

    ran = []

    def fake(args, **kw):
        ran.append(args)
        return subprocess.CompletedProcess(args, 1, "", "denied")

    monkeypatch.setattr(mirror.subprocess, "run", fake)
    code, log = run("docs", env, "--schedule", "01:00")
    assert code == 1 and log["output"] == "denied" and len(ran) == 1


def test_write_log_makes_its_folder(tmp_path):
    mirror.write_log(tmp_path / "logs" / "x.json", {"path": tmp_path})
    assert json.loads((tmp_path / "logs" / "x.json").read_text(encoding="utf-8"))


def test_each_script_plans_its_own_supplies(env, monkeypatch):
    """`mirror_pip.py` and `mirror_npm.py` also finish what they downloaded."""
    ctx = context(env)
    mirror_pip, mirror_npm = load_script("mirror_pip"), load_script("mirror_npm")
    assert mirror_pip.plan(ctx).finish is pip_mirror.write_index
    assert mirror_npm.plan(ctx).finish is npm_mirror.verify_downloads
    mirror_docs, mirror_installers = load_script("mirror_docs"), load_script("mirror_installers")
    assert [i.artifact.id for i in mirror_docs.plan(ctx).items] == ["doc"]
    assert [i.artifact.id for i in mirror_installers.plan(ctx).items] == ["setup"]
    monkeypatch.setattr(git_mirror, "build", lambda ctx, checkout, here, runner: checkout)
    mirror_git = load_script("mirror_git")
    assert mirror_git.plan(ctx) == manifest.REPO_ROOT
