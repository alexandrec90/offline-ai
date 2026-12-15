"""`offline_ai.git_mirror`: sources, host states, and a real mirror made from a clone."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from types import SimpleNamespace

import pytest

from offline_ai import fetch, git_mirror, remote
from offline_ai.git_mirror import CURRENT, DISK, EMPTY, GITHUB, SEND, SENT, UNREACHABLE, Item, Repo
from offline_ai.manifest import ManifestError

REPO = Repo("me", "app", 5000, "main")


def gate(**kw) -> fetch.Gate:
    return fetch.Gate(yield_to=(), clock=lambda: datetime(2026, 12, 15, 2, 0), **kw)


def context(manifest, root):
    return SimpleNamespace(manifest=manifest, root=root, projects=root / "projects", gate=gate())


def test_parse_remote_reads_https_and_ssh():
    assert git_mirror.parse_remote("https://github.com/me/app.git\n") == ("me", "app")
    assert git_mirror.parse_remote("git@github.com:me/a.b") == ("me", "a.b")
    assert git_mirror.parse_remote("https://example.invalid/me/app") is None


def test_list_repos_sorts_sizes_in_bytes_and_accepts_an_empty_repository():
    rows = [
        {"name": "z", "owner": {"login": "me"}, "diskUsage": 2, "defaultBranchRef": {"name": "m"}},
        {"name": "A", "owner": {"login": "me"}, "diskUsage": 0, "defaultBranchRef": None},
    ]
    repos = git_mirror.list_repos("me", lambda argv, t: (0, json.dumps(rows)))
    assert repos == [Repo("me", "A", 0, ""), Repo("me", "z", 2000, "m")]
    assert repos == git_mirror.parse_repo_list(json.dumps(rows))
    with pytest.raises(ManifestError, match="not logged in"):
        git_mirror.list_repos("me", lambda argv, t: (1, "not logged in"))


def test_local_clones_takes_full_clones_of_the_owner(tmp_path):
    for name in ("app", "shallow", "theirs", "notgit"):
        (tmp_path / name).mkdir()
        if name != "notgit":
            (tmp_path / name / ".git").mkdir()

    def runner(argv, timeout):
        name = argv[2].replace("\\", "/").rsplit("/", 1)[-1]
        if "get-url" in argv:
            return 0, f"https://github.com/{'them' if name == 'theirs' else 'Me'}/{name}.git\n"
        return 0, "true\n" if name == "shallow" else "false\n"

    assert git_mirror.local_clones(tmp_path, "me", runner) == {"app": tmp_path / "app"}
    assert git_mirror.origin_of(tmp_path / "app", runner) == ("Me", "app")
    assert git_mirror.local_clones(tmp_path / "none", "me", runner) == {}


def test_make_items_prefers_disk_and_only_counts_first_clones_from_github(tmp_path):
    repos = [
        REPO,
        Repo("me", "far", 7000, "main"),
        Repo("me", "kept", 9, "main"),
        Repo("me", "e", 0, ""),
    ]
    items = git_mirror.make_items(
        repos, {"app": tmp_path}, {"kept": "d1"}, {"pc1": {"kept": "d1"}, "pc2": None}
    )
    assert [i.source for i in items] == [DISK, GITHUB, GITHUB, EMPTY]
    assert [i.internet_bytes for i in items] == [0, 7000, 0, 0]
    assert items[2].hosts == {"pc1": CURRENT, "pc2": UNREACHABLE}
    assert items[0].hosts["pc1"] == SEND and items[3].hosts == {}


def test_plan_row_says_create_refresh_or_nothing():
    row = git_mirror.plan_row(Item(REPO, DISK, "", "", {"pc1": SEND}), ["pc1", "pc2"])
    assert row == ["app", DISK, "5.0 KB", "0 B", "create", SEND, "-"]
    assert git_mirror.plan_row(Item(REPO, GITHUB, "", "d"), [])[4] == "refresh"
    assert git_mirror.plan_row(Item(REPO, EMPTY, "", ""), [])[4] == "-"


def test_host_state_sends_when_the_refs_differ():
    assert git_mirror.host_state({"app": "d"}, REPO, "d") == CURRENT
    assert git_mirror.host_state({"app": "old"}, REPO, "d") == SEND
    assert git_mirror.host_state({}, REPO, "") == SEND
    assert git_mirror.host_state(None, REPO, "d") == UNREACHABLE


def test_probe_reads_digests_and_survives_a_dead_host(small_manifest):
    def answer(value):
        return lambda argv, t: (0, remote.MARKER + json.dumps({"refs": value}))

    assert git_mirror.probe(small_manifest, "far-pc", answer(["a=1", "b.c=2"])) == {
        "a": "1",
        "b.c": "2",
    }
    assert git_mirror.probe(small_manifest, "far-pc", answer("a=1")) == {"a": "1"}
    assert git_mirror.probe(small_manifest, "far-pc", answer(None)) == {}
    assert git_mirror.probe(small_manifest, "far-pc", lambda a, t: (255, "timeout")) is None
    assert "*.refs" in git_mirror.probe_script(git_mirror.remote_folder(small_manifest))


def test_fallback_commands_cover_the_checkouts_only():
    items = [Item(REPO, DISK, r"C:\p\app", ""), Item(Repo("me", "far", 1, "main"), GITHUB, "", "")]
    assert git_mirror.fallback_commands(items, r"C:\offline-ai\git") == [
        r'git -C "C:\p\app" remote add offline "C:/offline-ai/git/app.git"'
    ]


def test_unpack_script_records_the_refs_only_after_a_good_fetch():
    script = git_mirror.unpack_script(r"C:\s\git", REPO, "digest1")
    fetched, recorded = script.index("fetch --quiet"), script.index("$n.refs")
    assert fetched < script.index("if ($code -eq 0)") < recorded
    assert "'refs/heads/main'" in script and "'digest1'" in script
    assert len(remote.ps_command(script)) < remote.MAX_ENCODED


def test_send_reports_each_way_it_can_fail(small_manifest, tmp_path):
    def runner(scp=0, code=0):
        def run(argv, timeout):
            if argv[0] == "scp":
                assert argv[-1].endswith("/git/app.bundle")
                return scp, "disk full"
            return 0, remote.MARKER + json.dumps({"code": code})

        return run

    args = (small_manifest, "far-pc", REPO, tmp_path / "b", "d")
    assert git_mirror.send(*args, runner()) == ""
    assert "disk full" in git_mirror.send(*args, runner(scp=1))
    assert "exit 128" in git_mirror.send(*args, runner(code=128))
    assert "exit 255" in git_mirror.send(*args, lambda a, t: (255, "no route"))


# --- with real git -------------------------------------------------------------------


def git(*args: str, cwd) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    argv = ["git", *identity, *args]
    proc = subprocess.run(argv, cwd=cwd, check=True, capture_output=True, text=True)  # noqa: S603 - git on this test's own folders
    return proc.stdout


@pytest.fixture
def clone(tmp_path):
    """A checkout whose origin has `main`, `dev` and a tag, with a local-only branch."""
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    git("init", "-q", "-b", "main", cwd=upstream)
    git("commit", "-q", "--allow-empty", "-m", "one", cwd=upstream)
    git("branch", "dev", cwd=upstream)
    git("tag", "v1", cwd=upstream)
    projects = tmp_path / "projects"
    projects.mkdir()
    git("clone", "-q", str(upstream), "app", cwd=projects)
    git("branch", "unpushed", cwd=projects / "app")
    return projects / "app"


def test_refresh_mirrors_origins_branches_from_a_clone_without_the_internet(tmp_path, clone):
    item = Item(REPO, DISK, str(clone), "")
    assert git_mirror.refs_digest(git_mirror.mirror_path(tmp_path, REPO), remote.run_cmd) == ""
    out = git_mirror.refresh(item, tmp_path, remote.run_cmd)
    assert out.state == fetch.DONE, out.detail
    mirror = git_mirror.mirror_path(tmp_path, REPO)
    refs = git("for-each-ref", "--format=%(refname)", cwd=mirror).split()
    assert refs == ["refs/heads/dev", "refs/heads/main", "refs/tags/v1"]
    assert git("symbolic-ref", "HEAD", cwd=mirror).strip() == "refs/heads/main"
    digest = git_mirror.refs_digest(mirror, remote.run_cmd)
    assert digest
    # Again, with nothing new: the same refs, so nothing would be sent.
    assert git_mirror.refresh(item, tmp_path, remote.run_cmd).state == fetch.DONE
    assert git_mirror.refs_digest(mirror, remote.run_cmd) == digest


def test_refresh_reports_git_failing(tmp_path):
    out = git_mirror.refresh(Item(REPO, DISK, "x", ""), tmp_path, lambda a, t: (128, "boom"))
    assert out.state == fetch.FAILED and "boom" in out.detail


def test_go_sends_a_bundle_that_git_can_read_then_removes_it(small_manifest, tmp_path, clone):
    heads = []

    def runner(argv, timeout):
        if argv[0] == "scp":
            heads.append(git("bundle", "list-heads", argv[-2], cwd=tmp_path / "git/app.git"))
            return 0, ""
        if argv[0] == "ssh":
            return 0, remote.MARKER + json.dumps({"code": 0})
        return remote.run_cmd(argv, timeout)

    items = [
        Item(REPO, DISK, str(clone), "", {"far-pc": SEND, "off-pc": UNREACHABLE}),
        Item(Repo("me", "empty", 0, ""), EMPTY, "", ""),
    ]
    plan = git_mirror.GitPlan(items, r"C:\s\git", runner)
    ok, result = plan.go(context(small_manifest, tmp_path))
    assert not ok and result["unreachable"] == ["off-pc"]
    assert [(o["artifact_id"], o["state"]) for o in result["outcomes"]] == [
        ("app", fetch.DONE),
        ("app -> far-pc", SENT),
    ]
    assert "refs/heads/dev" in heads[0] and "refs/tags/v1" in heads[0]
    assert not (tmp_path / "git" / "app.bundle").exists()


def test_send_all_skips_a_current_host_unless_the_refresh_moved_the_refs(small_manifest, tmp_path):
    calls = []

    def runner(argv, timeout):
        calls.append(argv[0])
        return 0, remote.MARKER + json.dumps({"code": 0})

    ctx = context(small_manifest, tmp_path)
    item = Item(REPO, DISK, "", "d1", {"far-pc": CURRENT})
    assert git_mirror.send_all(ctx, item, "d1", runner) == [] and calls == []
    (out,) = git_mirror.send_all(ctx, item, "d2", runner)
    assert out.state == SENT
    (out,) = git_mirror.send_all(ctx, item, "d2", lambda a, t: (1, "no refs"))
    assert out.state == fetch.FAILED and "no refs" in out.detail


def test_go_stops_at_the_window(small_manifest, tmp_path):
    ctx = context(small_manifest, tmp_path)
    ctx.gate = gate(window=fetch.parse_window("03:00-04:00"))
    plan = git_mirror.GitPlan([Item(REPO, DISK, "", "")] * 2, "", lambda a, t: pytest.fail("ran"))
    ok, result = plan.go(ctx)
    assert ok and [o["state"] for o in result["outcomes"]] == [fetch.PAUSED]


def test_text_and_payload_total_the_internet_bytes():
    items = [
        Item(REPO, DISK, r"C:\p\app", "", {"far-pc": SEND}),
        Item(Repo("me", "far", 7000, "main"), GITHUB, "", "", {"far-pc": SEND}),
    ]
    plan = git_mirror.GitPlan(items, r"C:\s\git")
    total = next(line for line in plan.text(8).splitlines() if line.startswith("TOTAL"))
    assert total.split() == ["TOTAL", "12.0", "KB", "7.0", "KB"]
    payload = plan.payload()
    assert (payload["total_bytes"], payload["to_fetch_bytes"]) == (12000, 7000)
    assert len(payload["fallback_remotes"]) == 1


def test_build_asks_every_other_pc_and_needs_a_github_origin(small_manifest, tmp_path):
    rows = [{"name": "app", "owner": {"login": "me"}, "diskUsage": 5, "defaultBranchRef": None}]

    def runner(argv, timeout):
        if argv[0] == "gh":
            return 0, json.dumps(rows)
        if argv[0] == "ssh":
            return 255, "off"
        return 0, "https://github.com/me/app.git"

    ctx = context(small_manifest, tmp_path)
    plan = git_mirror.build(ctx, tmp_path, "hub-pc", runner)
    assert [i.repo.name for i in plan.items] == ["app"]
    with pytest.raises(ManifestError, match="no GitHub origin"):
        git_mirror.build(ctx, tmp_path, "hub-pc", lambda a, t: (2, "no such remote"))
