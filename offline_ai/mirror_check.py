"""Does each offline mirror in this PC's store really install something?

One small package from the pip mirror into a throwaway venv, one from the npm mirror into
a throwaway folder, one clone of a bare git mirror. Each tool is pointed at the mirror
alone and kept from its own cache and settings, so a pass cannot come from the internet or
from an earlier install. A mirror that was never fetched is `not-yet-installed`.
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from offline_ai import git_mirror, npm_mirror, pip_mirror, remote
from offline_ai.healthcheck import FAIL, NOT_YET, OK, Result, guarded
from offline_ai.lookup import NPM_REGISTRY
from offline_ai.remote import Runner

# Both are tiny, need nothing else, and are always planned: iniconfig is in this project's
# own uv.lock (pytest needs it), json-schema in supplies.toml's `extra`.
PIP_PACKAGE = "iniconfig"
NPM_PACKAGE = "json-schema"
GIT_FIRST = "offline-ai.git"
SLOW = 300.0


def run(runner: Runner, argv: list[str]) -> str:
    """Empty when the command worked, else its exit code and last words."""
    code, out = runner(argv, SLOW)
    return "" if code == 0 else f"{Path(argv[0]).stem} exit {code}: {out.strip()[-300:]}"


def venv_python(venv: Path) -> Path:
    windows = venv / "Scripts" / "python.exe"
    return windows if sys.platform == "win32" else venv / "bin" / "python"


def check_pip(root: Path, tmp: Path, runner: Runner) -> Result:
    name = "pip mirror"
    simple = root / pip_mirror.SIMPLE
    if not list((simple / PIP_PACKAGE).glob("*.whl")):
        return Result(name, NOT_YET, f"no {PIP_PACKAGE} in {simple}: scripts/mirror_pip.py --go")
    venv = tmp / "venv"
    install = [str(venv_python(venv)), "-m", "pip", "--isolated", "install", "--no-cache-dir"]
    install += ["--disable-pip-version-check", "--no-deps", "--index-url", simple.as_uri()]
    problem = run(runner, [sys.executable, "-m", "venv", str(venv)]) or run(
        runner, [*install, PIP_PACKAGE]
    )
    return Result(name, FAIL, problem) if problem else Result(name, OK, f"installed {PIP_PACKAGE}")


@contextmanager
def static_server(folder: Path) -> Iterator[tuple[str, list[str]]]:
    """Serve `folder` on this PC alone; yields its URL and the paths asked for so far."""
    asked: list[str] = []

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, directory=str(folder), **kwargs)

        def log_message(self, format: str, *args: object) -> None:
            asked.append(self.path)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", asked
    finally:
        server.shutdown()
        server.server_close()


def write_npm_project(folder: Path, version: str) -> None:
    """A project locking `NPM_PACKAGE`, with the registry URL a real lockfile carries."""
    root = {"name": "healthcheck", "version": "1.0.0", "dependencies": {NPM_PACKAGE: version}}
    url = npm_mirror.registry_url(NPM_PACKAGE, version)
    lock = {
        "name": "healthcheck",
        "version": "1.0.0",
        "lockfileVersion": 3,
        "requires": True,
        "packages": {
            "": root,
            f"node_modules/{NPM_PACKAGE}": {"version": version, "resolved": url},
        },
    }
    folder.mkdir(parents=True)
    (folder / "package.json").write_text(json.dumps(root), encoding="utf-8")
    (folder / "package-lock.json").write_text(json.dumps(lock), encoding="utf-8")


def check_npm(root: Path, tmp: Path, runner: Runner) -> Result:
    """`npm ci` from the mirror: what works today, since no version lists are mirrored."""
    name = "npm mirror"
    mirror = root / npm_mirror.FOLDER
    tarballs = sorted((mirror / NPM_PACKAGE / "-").glob(f"{NPM_PACKAGE}-*.tgz"))
    if not tarballs:
        return Result(name, NOT_YET, f"no {NPM_PACKAGE} in {mirror}: scripts/mirror_npm.py --go")
    npm = shutil.which("npm")
    if npm is None:
        return Result(name, NOT_YET, "npm is not on PATH: install Node")
    version = tarballs[-1].stem.removeprefix(f"{NPM_PACKAGE}-")
    project = tmp / "npm"
    write_npm_project(project, version)
    with static_server(mirror) as (url, asked):
        argv = [npm, "ci", "--prefix", str(project), "--registry", url]
        argv += ["--cache", str(tmp / "npm-cache"), "--userconfig", str(tmp / "npmrc")]
        problem = run(runner, [*argv, "--ignore-scripts", "--no-audit", "--no-fund"])
    if problem:
        return Result(name, FAIL, problem)
    if not any(path.endswith(tarballs[-1].name) for path in asked):
        return Result(name, FAIL, f"npm passed without asking the mirror for {NPM_REGISTRY}'s file")
    return Result(name, OK, f"installed {NPM_PACKAGE}@{version}")


def pick_mirror(folder: Path) -> Path | None:
    """This repository's own mirror, else the first one there."""
    found = sorted(p.parent for p in folder.glob("*.git/HEAD"))
    return next((p for p in found if p.name == GIT_FIRST), found[0] if found else None)


def check_git(root: Path, tmp: Path, runner: Runner) -> Result:
    name = "git mirror"
    mirror = pick_mirror(root / git_mirror.FOLDER)
    if mirror is None:
        where = root / git_mirror.FOLDER
        return Result(name, NOT_YET, f"no mirror in {where}: scripts/mirror_git.py --go")
    if shutil.which("git") is None:
        return Result(name, NOT_YET, "git is not on PATH: install Git")
    clone = str(tmp / "clone")
    # --no-local reads the objects through git's own protocol; a plain local clone only
    # hard-links the files and would pass over a corrupt pack.
    problem = run(runner, ["git", "clone", "--quiet", "--no-local", str(mirror), clone]) or run(
        runner, ["git", "-C", clone, "rev-parse", "--verify", "--quiet", "HEAD"]
    )
    return Result(name, FAIL, problem) if problem else Result(name, OK, f"cloned {mirror.name}")


def check_mirrors(root: Path, runner: Runner = remote.run_cmd) -> list[Result]:
    checks = (("pip mirror", check_pip), ("npm mirror", check_npm), ("git mirror", check_git))
    with TemporaryDirectory(prefix="offline-ai-check-", ignore_cleanup_errors=True) as tmp:
        return [guarded(name, partial(check, root, Path(tmp), runner)) for name, check in checks]
