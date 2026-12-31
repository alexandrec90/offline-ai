"""`offline_ai.repo_trees`: checkouts and hidden-test grading, on a small real repository.

`uv sync` is replaced: the trees grade with this test run's own Python and pytest."""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import pytest

from offline_ai import repo_trees
from offline_ai.evals import EvalError
from offline_ai.repo_tasks import Project, RepoTask

BROKEN = "def double(x):\n    return x\n"
FIXED = "def double(x):\n    return x * 2\n"
OLD_TEST = "from app import double\n\n\ndef test_zero():\n    assert double(0) == 0\n"
NEW_TEST = OLD_TEST + "\n\ndef test_two():\n    assert double(2) == 4\n"
PYPROJECT = "[tool.pytest.ini_options]\npythonpath = ['.']\n"


def commit(repo: Path, message: str, files: dict[str, str]) -> str:
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    repo_trees.git(repo, "add", "--all")
    repo_trees.git(repo, "commit", "--quiet", "--no-verify", "-m", message)
    return repo_trees.git(repo, "rev-parse", "HEAD").strip()


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    """A project with a bug and the commit that fixed it, made once: git is slow to start."""
    origin = tmp_path_factory.mktemp("history") / "origin"
    origin.mkdir()
    repo_trees.git(origin, "init", "--quiet", "--initial-branch=main")
    base = {"app.py": BROKEN, "tests/test_app.py": OLD_TEST, "pyproject.toml": PYPROJECT}
    commit(origin, "Start", base)
    return origin, commit(origin, "Fix", {"app.py": FIXED, "tests/test_app.py": NEW_TEST})


@pytest.fixture
def world(history, tmp_path, monkeypatch):
    """A copy of that project, and a `Trees` over it."""
    source, fix = history
    origin = tmp_path / "origin"
    shutil.copytree(source, origin)
    project = Project("app", str(origin), (), r"^app\.py$", {})
    installs = []
    monkeypatch.setattr(
        repo_trees.Trees, "_install", lambda self, tree, project: installs.append(tree)
    )
    monkeypatch.setattr(repo_trees, "venv_python", lambda tree: Path(sys.executable))
    trees = repo_trees.Trees(tmp_path / "ws", {"app": project})
    trees.home.mkdir(parents=True)
    trees.installs = installs
    trees.origin = origin
    return trees, RepoTask("double", "app", fix, "Fix double.", ("tests/test_app.py",))


def test_a_tree_is_the_parent_commit_with_no_history_or_remote(world):
    trees, task = world
    tree = trees.prepare(task)
    assert (tree / "app.py").read_text(encoding="utf-8") == BROKEN
    assert repo_trees.git(tree, "rev-list", "--all", "--count").strip() == "1"
    assert repo_trees.git(tree, "remote").strip() == ""


def test_prepare_builds_once_then_only_resets(world):
    trees, task = world
    tree = trees.prepare(task)
    (tree / "app.py").write_text("ruined", encoding="utf-8")
    (tree / "stray.txt").write_text("x", encoding="utf-8")
    (tree / ".venv").mkdir()
    (tree / ".venv" / "kept").write_text("x", encoding="utf-8")
    trees.prepare(task)
    assert (tree / "app.py").read_text(encoding="utf-8") == BROKEN
    assert not (tree / "stray.txt").exists()
    assert (tree / ".venv" / "kept").exists()
    assert trees.installs == [tree]


def test_reset_undoes_a_commit_the_model_made(world):
    trees, task = world
    tree = trees.prepare(task)
    commit(tree, "The model's", {"app.py": FIXED})
    trees.reset(task)
    assert (tree / "app.py").read_text(encoding="utf-8") == BROKEN


def test_patch_shows_edits_and_new_files_but_not_the_venv(world):
    trees, task = world
    tree = trees.prepare(task)
    assert trees.patch(task) == ""
    (tree / "app.py").write_text(FIXED, encoding="utf-8")
    (tree / "new.py").write_text("y = 1\n", encoding="utf-8")
    (tree / ".venv").mkdir()
    (tree / ".venv" / "junk").write_text("x", encoding="utf-8")
    patch = trees.patch(task)
    assert "return x * 2" in patch and "new.py" in patch and "junk" not in patch


def test_grade_fails_the_bug_and_passes_the_fix(world):
    trees, task = world
    tree = trees.prepare(task)
    before = trees.grade(task)
    assert not before.passed and "test_two" in before.detail
    (tree / "app.py").write_text(FIXED, encoding="utf-8")
    assert trees.grade(task).passed


def test_grade_ignores_tests_and_test_settings_the_model_changed(world):
    """Otherwise a model passes by disarming the tests rather than fixing the code."""
    trees, task = world
    tree = trees.prepare(task)
    disarm = "def pytest_pyfunc_call(pyfuncitem):\n    return True\n"
    for name in ("tests/conftest.py", "conftest.py"):
        (tree / name).write_text(disarm, encoding="utf-8")
    (tree / "pyproject.toml").write_text(
        "[tool.pytest.ini_options]\naddopts='--collect-only'\n", encoding="utf-8"
    )
    assert not trees.grade(task).passed
    assert not (tree / "conftest.py").exists()


def test_grade_stops_tests_that_hang(world, monkeypatch):
    trees, task = world
    tree = trees.prepare(task)
    monkeypatch.setattr(repo_trees, "GRADE_TIMEOUT", 2.0)
    (tree / "app.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    verdict = trees.grade(task)
    assert not verdict.passed and "did not finish in 2s" in verdict.detail


def test_check_accepts_a_sound_task_and_leaves_the_tree_clean(world):
    trees, task = world
    assert trees.check(task).passed
    assert trees.patch(task) == ""


def test_check_refuses_a_task_whose_tests_pass_already(world):
    trees, _ = world
    sha = commit(trees.origin, "Reword", {"app.py": FIXED + "# doubled\n"})
    verdict = trees.check(RepoTask("noop", "app", sha, "p", ("tests/test_app.py",)))
    assert not verdict.passed and "already pass" in verdict.detail


def test_check_refuses_a_task_whose_real_change_fails_its_tests(world):
    trees, _ = world
    bad = "def test_no():\n    assert False\n"
    sha = commit(trees.origin, "Bad", {"app.py": BROKEN, "tests/test_app.py": bad})
    verdict = trees.check(RepoTask("bad", "app", sha, "p", ("tests/test_app.py",)))
    assert not verdict.passed and "fail with the real change" in verdict.detail


def test_mirror_fetches_a_commit_made_after_the_clone_and_names_a_missing_one(world):
    trees, task = world
    trees.mirror_of(task)
    later = commit(trees.origin, "Later", {"b.py": "z = 1\n"})
    url = str(trees.origin)
    assert trees.mirror("app", url, later).is_dir()
    with pytest.raises(EvalError, match="commit ffffffffff is not in"):
        trees.mirror("app", url, "f" * 40)


def test_a_sibling_is_checked_out_as_of_the_commit(world, tmp_path, monkeypatch):
    trees, task = world
    lake = tmp_path / "lake"
    lake.mkdir()
    repo_trees.git(lake, "init", "--quiet", "--initial-branch=main")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2020-01-01T00:00:00Z")
    commit(lake, "Then", {"v.txt": "then"})
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2099-01-01T00:00:00Z")
    commit(lake, "Later", {"v.txt": "later"})
    project = trees.projects["app"]
    trees.projects = {"app": Project("app", project.url, (), project.source, {"lake": str(lake)})}
    tree = trees.prepare(task)
    assert (tree.parent / "lake" / "v.txt").read_text(encoding="utf-8") == "then"


def test_install_runs_uv_sync_and_reports_its_failure(tmp_path, monkeypatch):
    seen = {}

    def fake(cmd, cwd, timeout, env=None, stdin=""):
        seen.update(cmd=cmd, env=env)
        return repo_trees.Done(1, "", "no such package")

    monkeypatch.setenv("VIRTUAL_ENV", "elsewhere")
    monkeypatch.setattr(repo_trees, "run", fake)
    project = Project("app", "u", ("--extra", "dev"), "s", {})
    with pytest.raises(EvalError, match="app: uv sync failed: no such package"):
        repo_trees.Trees(tmp_path, {})._install(tmp_path, project)
    assert seen["cmd"][:3] == ["uv", "sync", "--frozen"] and seen["cmd"][-2:] == ["--extra", "dev"]
    assert "VIRTUAL_ENV" not in seen["env"]


# --- processes ---------------------------------------------------------------------------


def test_run_passes_stdin_and_reads_both_streams(tmp_path):
    code = "import sys; print(sys.stdin.read().upper()); print('e', file=sys.stderr); sys.exit(3)"
    done = repo_trees.run([sys.executable, "-c", code], tmp_path, 60, stdin="hé")
    assert done.code == 3 and done.err == "e\n"


def test_run_kills_children_past_the_timeout(tmp_path):
    child = "import time, pathlib; time.sleep(4); pathlib.Path('late').write_text('x')"
    code = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
    started = time.monotonic()
    done = repo_trees.run([sys.executable, "-c", code], tmp_path, 1.5)
    assert done.code == repo_trees.TIMED_OUT
    if sys.platform == "win32":  # elsewhere only the process itself is ended
        time.sleep(max(0, 5.5 - (time.monotonic() - started)))
        assert not (tmp_path / "late").exists()


def test_git_errors_name_the_command(tmp_path):
    with pytest.raises(EvalError, match="git rev-parse in"):
        repo_trees.git(tmp_path, "rev-parse", "HEAD")
    with pytest.raises(EvalError, match="git show in"):
        repo_trees.git_bytes(tmp_path, "show", "HEAD")


def test_remove_tree_deletes_read_only_files_and_accepts_a_missing_folder(tmp_path):
    folder = tmp_path / "gone"
    repo_trees.remove_tree(folder)
    folder.mkdir()
    (folder / "f").write_text("x", encoding="utf-8")
    os.chmod(folder / "f", 0o400)
    repo_trees.remove_tree(folder)
    assert not folder.exists()


def test_model_env_puts_the_tree_first_and_holds_no_key(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "secret")
    env = repo_trees.model_env(tmp_path / "tree", tmp_path / "home")
    first = env["PATH"].split(os.pathsep)[0]
    assert first == str(repo_trees.venv_python(tmp_path / "tree").parent)
    assert "SOME_API_KEY" not in env and env["HOME"] == str(tmp_path / "home")


def test_kill_tree_ends_a_process(tmp_path):
    import subprocess

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], cwd=tmp_path)
    repo_trees.kill_tree(proc)
    assert proc.wait(timeout=20) != 0
