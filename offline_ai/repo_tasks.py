"""Tasks for the repo eval: real merged changes, replayed by a local model.

A task names a commit of one of the owner's projects. The model gets the tree as it was
just before that commit and a request in plain words; the commit's own tests, which it
never sees, say whether it did the job. Only the commit's hash and the request are kept
here: the code stays in its own repository.

`evals/repos/projects.toml` says where each project comes from and how it installs;
`evals/repos/tasks/*.toml` are the tasks. A task's `split` is `train`, which the tuning
loop shows to Claude, or `holdout`, which it never does.

`candidates` finds more: small commits that changed source and tests together.

Stdlib only, like the rest of `offline_ai/`.
"""

from __future__ import annotations

import hashlib
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from offline_ai.evals import EvalError

REPO_ROOT = Path(__file__).resolve().parent.parent
REPOS_DIR = REPO_ROOT / "evals" / "repos"
PROJECTS_FILE = REPOS_DIR / "projects.toml"
TASKS_DIR = REPOS_DIR / "tasks"
TRAIN = "train"
HOLDOUT = "holdout"
SPLITS = (TRAIN, HOLDOUT)
SHA_RE = re.compile(r"[0-9a-f]{40}")
TEST_RE = re.compile(r"(^|/)test_\w+\.py$")
# Commits a machine wrote, or that undo or adopt others' work.
SKIP_SUBJECT = re.compile(r"^(adopt devkit|tidy|build\(deps|bump|revert|merge|sweep)", re.I)


@dataclass(frozen=True)
class Project:
    name: str
    url: str
    sync: tuple[str, ...]  # `uv sync` arguments that install what its tests need
    source: str  # a regex: the paths that count as its source, for `candidates`
    siblings: Mapping[str, str]  # checkouts its lock file expects beside it: folder -> URL


@dataclass(frozen=True)
class RepoTask:
    id: str
    project: str
    commit: str
    prompt: str
    tests: tuple[str, ...]
    split: str = TRAIN

    def fingerprint(self) -> str:
        """Changes when anything a finished run depended on does, so no stale run is reused."""
        parts = "\n".join([self.project, self.commit, self.prompt, *self.tests])
        return hashlib.sha256(parts.encode("utf-8")).hexdigest()[:10]


@dataclass(frozen=True)
class Candidate:
    commit: str
    date: str
    subject: str
    source: tuple[str, ...]
    tests: tuple[str, ...]
    lines: int


def _text(raw: Mapping[str, Any], key: str, where: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise EvalError(f"{where}: `{key}` is required")
    return value.strip()


def _words(raw: Mapping[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise EvalError(f"{where}: `{key}` is a list of strings")
    return tuple(value)


def _read(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise EvalError(f"{path.name}: {exc}") from exc


def load_projects(path: Path = PROJECTS_FILE) -> dict[str, Project]:
    found = {}
    for name, raw in _read(path).items():
        where = f"{path.name} [{name}]"
        siblings = raw.get("siblings", {})
        if not isinstance(siblings, dict):
            raise EvalError(f"{where}: `siblings` is a table of folder = URL")
        found[name] = Project(
            name=name,
            url=_text(raw, "url", where),
            sync=_words(raw, "sync", where),
            source=_text(raw, "source", where),
            siblings=dict(siblings),
        )
    return found


def parse_task(raw: Mapping[str, Any], where: str, projects: Mapping[str, Project]) -> RepoTask:
    project = _text(raw, "project", where)
    if project not in projects:
        raise EvalError(f"{where}: no project {project!r}; known: {', '.join(projects)}")
    commit = _text(raw, "commit", where)
    if not SHA_RE.fullmatch(commit):
        raise EvalError(f"{where}: `commit` is a full 40-character hash")
    tests = _words(raw, "tests", where)
    if not tests:
        raise EvalError(f"{where}: `tests` names the commit's test files")
    split = raw.get("split", TRAIN)
    if split not in SPLITS:
        raise EvalError(f"{where}: split {split!r} is not one of {', '.join(SPLITS)}")
    return RepoTask(
        id=_text(raw, "id", where),
        project=project,
        commit=commit,
        prompt=_text(raw, "prompt", where),
        tests=tests,
        split=split,
    )


def load_tasks(
    directory: Path = TASKS_DIR,
    projects: Mapping[str, Project] | None = None,
    only: Sequence[str] = (),
) -> list[RepoTask]:
    """Every task in `directory`, by file name. `only` keeps those ids or projects."""
    known = load_projects() if projects is None else projects
    tasks: dict[str, RepoTask] = {}
    for path in sorted(directory.glob("*.toml")):
        task = parse_task(_read(path), path.name, known)
        if task.id in tasks:
            raise EvalError(f"{path.name}: task id {task.id!r} is used twice")
        tasks[task.id] = task
    for wanted in only:
        if not any(wanted in (t.id, t.project) for t in tasks.values()):
            raise EvalError(f"no task or project {wanted!r}; known: {', '.join(tasks)}")
    return [t for t in tasks.values() if not only or t.id in only or t.project in only]


# --- finding more tasks ------------------------------------------------------------------

# What `git log` must be asked for so `candidates` can read it.
LOG_ARGS = ("--no-merges", "--format=\x1e%H\x1f%ad\x1f%s", "--date=short", "--numstat")


def _split_paths(stats: Sequence[str], source: str) -> tuple[dict[str, int], list[str], bool]:
    """A commit's source files with lines changed, its test files, and whether it touched
    anything else that is not prose."""
    changed: dict[str, int] = {}
    tests: list[str] = []
    other = False
    for line in stats:
        added, _, rest = line.partition("\t")
        removed, _, path = rest.partition("\t")
        if TEST_RE.search(path):
            tests.append(path)
        elif added.isdigit() and re.search(source, path):
            changed[path] = int(added) + int(removed)
        elif not path.endswith((".md", ".txt")):
            other = True
    return changed, tests, other


def candidates(
    log: str, source: str, max_lines: int = 70, max_files: int = 2, known: Sequence[str] = ()
) -> list[Candidate]:
    """The commits in `log` (`git log` with `LOG_ARGS`) small enough for a local model:
    a little source, at least one test file, nothing else. `known` commits are left out."""
    found = []
    for block in log.split("\x1e")[1:]:
        head, *stats = [line for line in block.splitlines() if line]
        commit, date, subject = head.split("\x1f", 2)
        if commit in known or SKIP_SUBJECT.match(subject):
            continue
        changed, tests, other = _split_paths(stats, source)
        lines = sum(changed.values())
        if tests and not other and 1 <= len(changed) <= max_files and 4 <= lines <= max_lines:
            found.append(Candidate(commit, date, subject, tuple(changed), tuple(tests), lines))
    return found
