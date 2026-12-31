"""One attempt at a repo-eval task: OpenCode driving a model in the task's tree.

OpenCode runs headless with a home, config and session store of its own under the
workspace, so nothing of this account's setup reaches the model and nothing it does lands
in this account's. It may read and edit inside the tree and run pytest and read-only git;
other commands, the web and paths outside the tree are refused.

That is a fence against a confused model, not a sandbox: pytest runs whatever code the
model wrote, as this user, like `offline_ai.evals` does with its answers.

Stdlib only, like the rest of `offline_ai/`.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from offline_ai.evals import EvalError, Target
from offline_ai.repo_tasks import RepoTask
from offline_ai.repo_trees import TIMED_OUT, Trees, model_env
from offline_ai.repo_trees import run as run_process

OPENCODE_VERSION = "1.19.6"
KEY_VAR = "REPO_EVAL_KEY"
MAX_OUTPUT = 8192
MAX_STEPS = 40
TIMEOUT = 1500.0
CLIP = 600
ASK = (
    "{prompt}\n\nMake the change in this repository by editing its files, then stop. "
    "Nobody is there to answer a question. Add or update tests for it, and run only the "
    "test files you need, with `python -m pytest <file>`."
)
# What ended an attempt. ERROR is the server's or the harness's fault: never scored.
PASSED, FAILED, NO_CHANGE, TIMEOUT_END, ERROR = "passed", "failed", "no-change", "timeout", "error"
PERMISSION = {
    "*": "deny",
    "read": "allow",
    "edit": "allow",
    "glob": "allow",
    "grep": "allow",
    "list": "allow",
    "todowrite": "allow",
    "bash": {
        "*": "deny",
        "python -m pytest*": "allow",
        "pytest*": "allow",
        "git status*": "allow",
        "git diff*": "allow",
        "ls*": "allow",
    },
    "external_directory": "deny",
}


@dataclass(frozen=True)
class Setup:
    """What is being measured: a model, and the instructions it works under."""

    target: Target
    model: str  # the model behind the target, whose results these are
    context: int
    notes: str = ""  # the markdown under calibration
    project_md: bool = True  # whether the project's own CLAUDE.md is shown
    steps: int = MAX_STEPS
    timeout: float = TIMEOUT

    def label(self) -> str:
        """A folder name that changes with anything that could change a result."""
        parts = [self.model, self.target.url, self.context, self.notes.strip()]
        parts += [self.project_md, self.steps, self.timeout, OPENCODE_VERSION, ASK]
        digest = hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:10]
        name = "".join(c if c.isalnum() or c in ".-" else "-" for c in self.model)
        return f"{name}-{digest}"


@dataclass
class Attempt:
    task: str
    number: int
    end: str
    seconds: float = 0.0
    steps: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    output_tokens: int = 0
    tests: str = ""
    patch: str = ""
    transcript: str = field(default="", repr=False)
    error: str = ""

    @property
    def passed(self) -> bool:
        return self.end == PASSED


# --- OpenCode ----------------------------------------------------------------------------


def opencode_exe(workspace: Path) -> Path:
    name = "opencode.exe" if sys.platform == "win32" else "opencode"
    modules = workspace / "opencode" / "node_modules"
    # The platform's own package: `opencode-ai` holds a launcher, and the `-baseline` build
    # is for CPUs without AVX2, so it comes last.
    builds = [p for p in modules.glob(f"opencode-*/bin/{name}") if "opencode-ai" not in p.parts]
    found = sorted(builds, key=lambda p: len(str(p)))
    if not found:
        raise EvalError(
            "OpenCode is not in the workspace. Install it with: npm install --prefix "
            f'"{workspace / "opencode"}" opencode-ai@{OPENCODE_VERSION}'
        )
    return found[0]


def opencode_config(setup: Setup, notes_file: Path) -> dict[str, Any]:
    model = {
        "name": setup.model,
        "tool_call": True,
        "limit": {"context": setup.context, "output": MAX_OUTPUT},
    }
    config: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "autoupdate": False,
        "share": "disabled",
        "snapshot": False,
        "provider": {
            "eval": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "eval",
                "options": {"baseURL": setup.target.url, "apiKey": f"{{env:{KEY_VAR}}}"},
                "models": {setup.target.model: model},
            }
        },
        "model": f"eval/{setup.target.model}",
        "small_model": f"eval/{setup.target.model}",
        "agent": {"build": {"steps": setup.steps}},
        "permission": PERMISSION,
    }
    if setup.notes.strip():
        config["instructions"] = [notes_file.as_posix()]
    return config


def write_home(home: Path, setup: Setup) -> None:
    folder = home / "config" / "opencode"
    folder.mkdir(parents=True, exist_ok=True)
    notes_file = home / "notes.md"
    notes_file.write_text(setup.notes, encoding="utf-8")
    config = json.dumps(opencode_config(setup, notes_file), indent=2)
    (folder / "opencode.json").write_text(config, encoding="utf-8")


def agent_env(tree: Path, home: Path, setup: Setup, key: str) -> dict[str, str]:
    env = model_env(tree, home)
    for name in ("config", "data", "cache", "state"):
        env[f"XDG_{name.upper()}_HOME"] = str(home / name)
    env[KEY_VAR] = key or "offline"
    if not setup.project_md:
        env["OPENCODE_DISABLE_CLAUDE_CODE_PROMPT"] = "1"
    return env


# --- reading what it did -----------------------------------------------------------------


def clip(text: str, limit: int = CLIP) -> str:
    text = text.strip()
    half = limit // 2
    return text if len(text) <= limit else f"{text[:half]}\n[...]\n{text[-half:]}"


def _tool_line(part: Mapping[str, Any]) -> tuple[str, bool]:
    state = part.get("state") or {}
    failed = state.get("status") == "error"
    said = str(state.get("error") if failed else state.get("output") or "")
    given = json.dumps(state.get("input") or {}, ensure_ascii=False)
    mark = "FAILED" if failed else "ok"
    return f"> {part.get('tool')} {clip(given)}\n{mark}: {clip(said)}", failed


def _events(stream: str) -> Iterator[dict[str, Any]]:
    for raw in stream.splitlines():
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


def read_events(stream: str, attempt: Attempt) -> None:
    """Fill `attempt` from `opencode run --format json`: one JSON event a line."""
    lines = []
    for event in _events(stream):
        kind, part = event.get("type"), event.get("part") or {}
        if kind == "step_finish":
            attempt.steps += 1
            attempt.output_tokens += int((part.get("tokens") or {}).get("output") or 0)
        if kind == "tool_use":
            line, failed = _tool_line(part)
            attempt.tool_calls += 1
            attempt.tool_errors += failed
            lines.append(line)
        if kind == "text":
            lines.append(f"SAID: {clip(str(part.get('text') or ''))}")
        if kind == "error":
            attempt.error = clip(json.dumps(event.get("error") or event, ensure_ascii=False))
    attempt.transcript = "\n".join(lines)


# --- one attempt -------------------------------------------------------------------------


def server_answers(target: Target, key: str = "", timeout: float = 20.0) -> bool:
    """Whether the model server is up. Any HTTP answer but a 5xx counts: llama-server says
    503 while it loads its model."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    req = urllib.request.Request(f"{target.url}/models", headers=headers)  # noqa: S310 - evals.url_target checked the scheme
    try:
        with urllib.request.urlopen(req, timeout=timeout):  # noqa: S310 - as above
            return True
    except urllib.error.HTTPError as exc:
        return exc.code < 500
    except OSError:
        return False


def attempt_task(trees: Trees, task: RepoTask, setup: Setup, number: int, key: str = "") -> Attempt:
    """Reset the tree, let the model work in it, then grade what it left."""
    tree = trees.prepare(task)
    write_home(trees.home, setup)
    cmd = [str(opencode_exe(trees.root)), "run", "--format", "json"]
    cmd += ["--model", f"eval/{setup.target.model}", "--dir", str(tree)]
    started = time.monotonic()
    done = run_process(
        cmd,
        tree,
        setup.timeout,
        agent_env(tree, trees.home, setup, key),
        ASK.format(prompt=task.prompt),
    )
    attempt = Attempt(task.id, number, FAILED, round(time.monotonic() - started, 1))
    read_events(done.out, attempt)
    attempt.patch = trees.patch(task)
    if not server_answers(setup.target, key):
        attempt.end, attempt.error = ERROR, "the model server stopped answering"
    elif not attempt.steps and (attempt.error or done.code not in (0, TIMED_OUT)):
        # It never got going. An error after that, such as an overrun context window, is a
        # result: the attempt is graded on what it left, and `error` says what happened.
        attempt.end = ERROR
        attempt.error = attempt.error or clip(done.err) or f"OpenCode exited {done.code}"
    elif not attempt.patch.strip():
        attempt.end = TIMEOUT_END if done.code == TIMED_OUT else NO_CHANGE
    else:
        verdict = trees.grade(task)
        attempt.tests = verdict.detail
        # Work finished in time counts even when the model then ran on until it was stopped.
        late = TIMEOUT_END if done.code == TIMED_OUT else FAILED
        attempt.end = PASSED if verdict.passed else late
    trees.reset(task)
    return attempt


class Results:
    """Finished attempts on disk, so a stopped run goes on where it was."""

    def __init__(self, root: Path) -> None:
        self.root = root / "results"

    def path(self, setup: Setup, task: RepoTask, number: int) -> Path:
        name = f"{task.id}-{task.fingerprint()}-{number}.json"
        return self.root / setup.label() / name

    def load(self, setup: Setup, task: RepoTask, number: int) -> Attempt | None:
        path = self.path(setup, task, number)
        if not path.exists():
            return None
        return Attempt(**json.loads(path.read_text(encoding="utf-8")))

    def save(self, setup: Setup, task: RepoTask, attempt: Attempt) -> None:
        path = self.path(setup, task, attempt.number)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(attempt), indent=2), encoding="utf-8")


def totals(attempts: Sequence[Attempt]) -> dict[str, dict[str, int]]:
    """Per task: how many attempts passed, of how many."""
    table: dict[str, dict[str, int]] = {}
    for a in attempts:
        row = table.setdefault(a.task, {"passed": 0, "runs": 0})
        row["passed"] += a.passed
        row["runs"] += 1
    return table


@contextlib.contextmanager
def keep_awake() -> Iterator[None]:
    """Stop Windows sleeping for as long as this lasts; the screen may still turn off. A
    laptop slept for three hours in the middle of a trial run (2026-12-30)."""
    if sys.platform != "win32":
        yield
        return
    continuous, system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(continuous | system_required)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(continuous)
