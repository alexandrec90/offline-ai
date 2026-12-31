"""The checkouts the repo eval works in, and the hidden tests that grade them.

Under the workspace (`<store>/repo-eval`):

    mirrors/<project>.git          a bare clone, the only place the real history is
    trees/<task>/<project>/        the tree just before the task's commit, with its .venv

A tree is a fresh one-commit repository with no remote: a model working in it can neither
find the answer in the history nor push anything. The commit's own tests are written into it
only after the model has stopped.

Stdlib only, like the rest of `offline_ai/`.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from offline_ai.evals import EvalError, Verdict, check_env
from offline_ai.repo_tasks import Project, RepoTask

BASE = "eval-base"
READY = "ready.json"
# What grading puts back as it was before the hidden tests go in, so a model cannot pass by
# changing the tests or how they are run.
PROTECTED = ("tests", "scripts/pytest-plugins", "pyproject.toml", "conftest.py")
GIT_ID = ("-c", "user.name=repo-eval", "-c", "user.email=repo-eval@localhost")
GIT_PLAIN = ("-c", "core.autocrlf=false", "-c", "core.longpaths=true", "-c", "core.hooksPath=")
GRADE_TIMEOUT = 300.0
SYNC_TIMEOUT = 1200.0
TAIL = 4000
TIMED_OUT = -1


@dataclass(frozen=True)
class Done:
    code: int  # TIMED_OUT when it was killed
    out: str
    err: str


def kill_tree(proc: subprocess.Popen) -> None:
    """End a process and all it started: killing the parent alone leaves its children, which
    hold the output pipes and the tree's files open."""
    if sys.platform == "win32":
        subprocess.run(  # noqa: S603 - Windows' own taskkill, on a process started here
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],  # noqa: S607 - on PATH, as fetch.py's tasklist
            capture_output=True,
            check=False,
        )
    proc.kill()


def run(
    cmd: Sequence[str],
    cwd: Path,
    timeout: float,
    env: Mapping[str, str] | None = None,
    stdin: str = "",
) -> Done:
    """Run to the end or to `timeout` seconds, whichever is first.

    Its input and output are files, not pipes: OpenCode 1.19.6 on Windows finishes its work
    and then never exits when its output is a pipe (2026-12-30), and a child that outlives
    a killed parent would hold a pipe open."""
    with (
        tempfile.TemporaryFile() as given,
        tempfile.TemporaryFile() as out,
        tempfile.TemporaryFile() as err,
    ):
        given.write(stdin.encode("utf-8"))
        given.seek(0)
        proc = subprocess.Popen(  # noqa: S603 - git, uv, pytest, OpenCode or claude, argv built here
            list(cmd),
            cwd=cwd,
            env=None if env is None else dict(env),
            stdin=given,
            stdout=out,
            stderr=err,
        )
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_tree(proc)
            proc.wait()
            code = TIMED_OUT
        texts = []
        for stream in (out, err):
            stream.seek(0)
            texts.append(stream.read().decode("utf-8", errors="replace").replace("\r\n", "\n"))
    return Done(code, *texts)


def git(cwd: Path, *args: str, timeout: float = 600.0) -> str:
    done = run(["git", *GIT_PLAIN, *GIT_ID, *args], cwd, timeout)
    if done.code != 0:
        raise EvalError(f"git {args[0]} in {cwd}: {done.err.strip()[-400:] or done.code}")
    return done.out


def git_bytes(cwd: Path, *args: str) -> bytes:
    """Output exactly as git wrote it, for archives, patches and file contents."""
    proc = subprocess.run(  # noqa: S603 - git, with arguments built from committed tasks
        ["git", *GIT_PLAIN, *args],  # noqa: S607 - git is found on PATH, as everywhere
        cwd=cwd,
        capture_output=True,
        check=False,
        timeout=600,
    )
    if proc.returncode != 0:
        raise EvalError(f"git {args[0]} in {cwd}: {proc.stderr.decode(errors='replace')[-400:]}")
    return proc.stdout


def remove_tree(path: Path) -> None:
    """Delete a folder of ours; git marks its objects read-only, which stops Windows."""

    def writable(func: Callable[[str], object], name: str, _exc: BaseException) -> None:
        os.chmod(name, stat.S_IWRITE)
        func(name)

    if path.exists():
        shutil.rmtree(path, onexc=writable)


def model_env(tree: Path, home: Path) -> dict[str, str]:
    """What the model's tools and the hidden tests run with: no key or token of this
    account, a home of their own, and the tree's own Python first on the PATH."""
    env = check_env(os.environ, str(home))
    env["PATH"] = os.pathsep.join([str(venv_python(tree).parent), env.get("PATH", "")])
    return env


def venv_python(tree: Path) -> Path:
    if sys.platform == "win32":
        return tree / ".venv" / "Scripts" / "python.exe"
    return tree / ".venv" / "bin" / "python"


class Trees:
    """The workspace's mirrors and task trees."""

    def __init__(self, root: Path, projects: Mapping[str, Project]) -> None:
        self.root = root
        self.projects = projects
        self.home = root / "home"

    # --- mirrors ---

    def mirror(self, name: str, url: str, commit: str = "") -> Path:
        """The bare clone of `url`, fetched again only when `commit` is not in it."""
        path = self.root / "mirrors" / f"{name}.git"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            git(path.parent, "clone", "--quiet", "--bare", url, path.name)
        elif not commit or not self._has(path, commit):
            git(path, "fetch", "--quiet", "origin", "+refs/heads/*:refs/heads/*")
        if commit and not self._has(path, commit):
            raise EvalError(f"{name}: commit {commit[:10]} is not in {url}")
        return path

    @staticmethod
    def _has(mirror: Path, commit: str) -> bool:
        return run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], mirror, 60).code == 0

    def mirror_of(self, task: RepoTask) -> Path:
        return self.mirror(task.project, self.projects[task.project].url, task.commit)

    # --- trees ---

    def tree(self, task: RepoTask) -> Path:
        return self.root / "trees" / task.id / task.project

    def _export(self, mirror: Path, commit: str, dest: Path) -> None:
        dest.mkdir(parents=True)
        data = git_bytes(mirror, "archive", "--format=tar", commit)
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(dest, filter="data")

    def prepare(self, task: RepoTask) -> Path:
        """The task's tree, installed and clean; built the first time it is asked for."""
        project = self.projects[task.project]
        tree = self.tree(task)
        marker = tree.parent / READY
        want = {"commit": task.commit, "sync": list(project.sync)}
        if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) == want:
            self.reset(task)
            return tree
        mirror = self.mirror_of(task)
        remove_tree(tree.parent)
        self._export(mirror, f"{task.commit}^", tree)
        when = git(mirror, "show", "-s", "--format=%cI", task.commit).strip()
        for name, url in project.siblings.items():
            beside = self.mirror(name, url)
            then = git(beside, "rev-list", "-1", f"--before={when}", "HEAD").strip()
            self._export(beside, then or "HEAD", tree.parent / name)
        git(tree, "init", "--quiet")
        (tree / ".git" / "info" / "exclude").write_text(".venv/\n", encoding="utf-8")
        git(tree, "add", "--all", "--force")
        git(tree, "commit", "--quiet", "--no-verify", "-m", "The project as it is today")
        git(tree, "tag", BASE)
        self._install(tree, project)
        marker.write_text(json.dumps(want), encoding="utf-8")
        return tree

    def _install(self, tree: Path, project: Project) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
        done = run(["uv", "sync", "--frozen", "--quiet", *project.sync], tree, SYNC_TIMEOUT, env)
        if done.code != 0:
            raise EvalError(f"{project.name}: uv sync failed: {done.err.strip()[-600:]}")

    def reset(self, task: RepoTask) -> None:
        """Back to the base commit, whatever the last attempt left, keeping the .venv."""
        tree = self.tree(task)
        git(tree, "reset", "--quiet", "--hard", BASE)
        git(tree, "clean", "--quiet", "-ffdx", "-e", ".venv")

    def patch(self, task: RepoTask) -> str:
        """Everything changed in the tree since the base commit, new files included."""
        tree = self.tree(task)
        git(tree, "add", "--all")
        return git(tree, "diff", "--cached", BASE)

    # --- grading ---

    def reference_patch(self, task: RepoTask) -> bytes:
        """The commit's own change, tests left out."""
        skip = [f":(exclude){path}" for path in task.tests]
        return git_bytes(
            self.mirror_of(task),
            *("diff", "--binary", f"{task.commit}^", task.commit, "--", ".", *skip),
        )

    def apply_reference(self, task: RepoTask) -> None:
        patch = self.tree(task).parent / "reference.patch"
        patch.write_bytes(self.reference_patch(task))
        try:
            git(self.tree(task), "apply", "--whitespace=nowarn", str(patch))
        finally:
            patch.unlink()

    def _restore_protected(self, tree: Path) -> None:
        held = set(git(tree, "ls-tree", "-r", "--name-only", BASE).splitlines())
        for name in PROTECTED:
            path = tree / name
            if path.is_dir():
                remove_tree(path)
            else:
                path.unlink(missing_ok=True)
            if name in held or any(h.startswith(f"{name}/") for h in held):
                git(tree, "checkout", "--quiet", BASE, "--", name)

    def grade(self, task: RepoTask) -> Verdict:
        """Run the commit's own tests against the tree as the model left it."""
        tree, mirror = self.tree(task), self.mirror_of(task)
        self._restore_protected(tree)
        for name in task.tests:
            target = tree / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(git_bytes(mirror, "show", f"{task.commit}:{name}"))
        done = run(
            [str(venv_python(tree)), "-m", "pytest", "-q", "--no-header", "--tb=short"]
            + ["-p", "no:cacheprovider", *task.tests],
            tree,
            GRADE_TIMEOUT,
            model_env(tree, self.home),
        )
        if done.code == TIMED_OUT:
            return Verdict(False, f"the tests did not finish in {GRADE_TIMEOUT:g}s")
        return Verdict(done.code == 0, (done.out.strip() or done.err.strip())[-TAIL:])

    def check(self, task: RepoTask) -> Verdict:
        """Whether the task is sound: its tests fail on the untouched tree, and pass with the
        commit's own change."""
        self.prepare(task)
        before = self.grade(task)
        if before.passed:
            return Verdict(False, "the tests already pass on the untouched tree")
        self.reset(task)
        self.apply_reference(task)
        after = self.grade(task)
        self.reset(task)
        if not after.passed:
            return Verdict(False, f"the tests fail with the real change:\n{after.detail}")
        return Verdict(True, before.detail.splitlines()[-1] if before.detail else "")
