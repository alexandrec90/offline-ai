"""A quick coding eval: a few small tasks sent to any OpenAI-compatible server.

Each task is a TOML file under `evals/tasks/` (committed) or `evals/local/` (gitignored,
for private tasks). A `code` task's answer is the fenced code block in the reply, run
against the task's `check` -- plain Python with asserts -- in a subprocess, in a fresh
temporary directory, with a timeout and a stripped environment. A `rubric` task's answer
is prose, scored by keyword groups: every group needs one of its words.

A target is a base URL ending in `/v1` plus the model name to send: the router's `chat`
endpoint (today's model), a role's own server, or anything else that speaks the API.
Every request is temperature 0, so two runs of one model should agree.

Stdlib only, like the rest of `offline_ai/`.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from offline_ai import clients
from offline_ai.manifest import EXTERNAL, Manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = REPO_ROOT / "evals" / "tasks"
LOCAL_DIR = REPO_ROOT / "evals" / "local"
CODE = "code"
RUBRIC = "rubric"
KINDS = {CODE, RUBRIC}
DEFAULT_CHECK_TIMEOUT = 20.0
SYSTEM_PROMPT = (
    "You are a careful Python 3.12 programmer. When asked for code, answer with exactly "
    "one fenced ```python block holding the complete code, and keep any explanation short."
)
# What a check's subprocess keeps of this environment: enough for Python to start on
# Windows and Linux, and no API key or token a cloud target's run has in scope.
KEEP_ENV = ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "LANG")
FENCE_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
PYTHON_TAGS = {"python", "py", "python3", ""}


class EvalError(ValueError):
    """A task file or a target that cannot be used."""


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    kind: str
    prompt: str
    check: str = ""
    keywords: tuple[tuple[str, ...], ...] = ()
    max_words: int = 0
    timeout: float = DEFAULT_CHECK_TIMEOUT
    source: str = ""
    reference: str = ""  # a reply that passes: the tests hold every check to it


@dataclass(frozen=True)
class Target:
    name: str
    url: str  # an OpenAI-compatible base, ending in /v1
    model: str
    key_env: str = ""


@dataclass(frozen=True)
class Reply:
    text: str = ""
    seconds: float = 0.0
    completion_tokens: int = 0
    tokens_per_second: float = 0.0
    error: str = ""


@dataclass(frozen=True)
class Verdict:
    passed: bool
    detail: str


@dataclass
class TaskResult:
    task: str
    target: str
    passed: bool
    detail: str
    seconds: float
    completion_tokens: int
    tokens_per_second: float
    error: str = ""
    answer: str = field(default="", repr=False)


# --- tasks -----------------------------------------------------------------------------


def _keywords(raw: object, where: str) -> tuple[tuple[str, ...], ...]:
    if not isinstance(raw, list) or not raw:
        raise EvalError(f"{where}: a rubric task needs `keywords`, a list of word lists")
    groups = []
    for group in raw:
        words = [group] if isinstance(group, str) else group
        if not isinstance(words, list) or not all(isinstance(w, str) and w for w in words):
            raise EvalError(f"{where}: each keyword group is a word or a list of words")
        groups.append(tuple(w.lower() for w in words))
    return tuple(groups)


def parse_task(raw: Mapping[str, Any], where: str) -> Task:
    """A task from parsed TOML; `where` names the file in every error."""
    for key in ("id", "prompt"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise EvalError(f"{where}: `{key}` is required")
    kind = raw.get("kind", CODE)
    if kind not in KINDS:
        raise EvalError(f"{where}: kind {kind!r} is not one of {sorted(KINDS)}")
    check = raw.get("check", "")
    if kind == CODE and (not isinstance(check, str) or not check.strip()):
        raise EvalError(f"{where}: a code task needs `check`, Python run against the answer")
    keywords = _keywords(raw.get("keywords"), where) if kind == RUBRIC else ()
    timeout = raw.get("timeout", DEFAULT_CHECK_TIMEOUT)
    if not isinstance(timeout, int | float) or timeout <= 0:
        raise EvalError(f"{where}: `timeout` is a positive number of seconds")
    return Task(
        id=raw["id"],
        title=str(raw.get("title", raw["id"])),
        kind=kind,
        prompt=raw["prompt"].strip(),
        check=check,
        keywords=keywords,
        max_words=int(raw.get("max_words", 0)),
        timeout=float(timeout),
        source=where,
        reference=str(raw.get("reference", "")),
    )


def load_task(path: Path) -> Task:
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise EvalError(f"{path.name}: {exc}") from exc
    return parse_task(raw, path.name)


def load_tasks(
    dirs: Sequence[Path] = (TASKS_DIR, LOCAL_DIR), only: Sequence[str] = ()
) -> list[Task]:
    """Every `*.toml` task in `dirs`, in name order; a missing directory is skipped.

    `only` keeps those ids, and names any it did not find."""
    tasks: list[Task] = []
    seen: dict[str, str] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        for path in sorted(d.glob("*.toml")):
            task = load_task(path)
            if task.id in seen:
                raise EvalError(f"task id {task.id!r} is in both {seen[task.id]} and {path.name}")
            seen[task.id] = path.name
            tasks.append(task)
    if only:
        missing = [t for t in only if t not in seen]
        if missing:
            raise EvalError(f"no task {missing[0]!r}; known: {', '.join(seen)}")
        tasks = [t for t in tasks if t.id in only]
    return tasks


# --- scoring ---------------------------------------------------------------------------


def extract_code(text: str) -> str | None:
    """The Python in a reply: its longest fenced python (or untagged) block.

    A reasoning model's `<think>` section is dropped first, so a draft in it never wins.
    None when the reply holds no such block."""
    text = THINK_RE.sub("", text)
    blocks = [body for tag, body in FENCE_RE.findall(text) if tag.lower() in PYTHON_TAGS]
    if not blocks:
        return None
    return max(blocks, key=len).strip("\n") + "\n"


def check_env(environ: Mapping[str, str], home: str) -> dict[str, str]:
    """The environment a check runs in: the few variables Python needs, nothing else."""
    env = {k: environ[k] for k in KEEP_ENV if k in environ}
    env.update(
        {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1", "HOME": home, "USERPROFILE": home}
    )
    return env


def _tail(text: str, limit: int = 1500) -> str:
    text = text.strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def run_check(code: str, check: str, timeout: float, python: str = sys.executable) -> Verdict:
    """Run `check` against `code`, saved as `solution.py`, in a fresh temp directory.

    The check imports from `solution` and asserts; exit 0 is a pass. A run past
    `timeout` seconds is killed and fails."""
    with tempfile.TemporaryDirectory(prefix="offline-ai-eval-") as tmp:
        Path(tmp, "solution.py").write_text(code, encoding="utf-8")
        Path(tmp, "check.py").write_text(check, encoding="utf-8")
        try:
            proc = subprocess.run(  # noqa: S603 - this interpreter on a file written just above
                [python, "-E", "-s", "check.py"],
                cwd=tmp,
                env=check_env(os.environ, tmp),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Verdict(False, f"timeout after {timeout:g}s")
    if proc.returncode == 0:
        return Verdict(True, "check passed")
    return Verdict(False, _tail(proc.stderr or proc.stdout) or f"exit {proc.returncode}")


def score_rubric(text: str, keywords: Sequence[Sequence[str]], max_words: int = 0) -> Verdict:
    """Prose scored by keyword groups: each group needs one of its words, any case."""
    text = THINK_RE.sub("", text).strip()
    lowered = text.lower()
    missing = [group for group in keywords if not any(w.lower() in lowered for w in group)]
    words = len(text.split())
    if max_words and words > max_words:
        return Verdict(False, f"{words} words, over the {max_words} asked for")
    if missing:
        return Verdict(False, "missing: " + "; ".join(" | ".join(g) for g in missing))
    return Verdict(True, f"all {len(keywords)} keyword groups present")


def score(task: Task, answer: str, python: str = sys.executable) -> Verdict:
    """Pass or fail for one reply to one task."""
    if task.kind == RUBRIC:
        return score_rubric(answer, task.keywords, task.max_words)
    code = extract_code(answer)
    if code is None:
        return Verdict(False, "no fenced python block in the reply")
    return run_check(code, task.check, task.timeout, python)


# --- targets ---------------------------------------------------------------------------


def router_target(m: Manifest, endpoint: str = clients.CHAT) -> Target:
    """The router's endpoint on this PC: whatever model the role behind it runs today."""
    return Target("router", f"{clients.endpoint_url(m, endpoint)}/v1", endpoint)


def role_target(m: Manifest, role: str) -> Target:
    """One role's own server, bypassing the router and its failover."""
    if role not in m.roles:
        raise EvalError(f"no role {role!r}; known: {', '.join(m.roles)}")
    r = m.roles[role]
    # llama-server serves one model whatever the request names; an external engine
    # needs its own name for the model, which is the role's `model`.
    model = r.model if r.engine == EXTERNAL else role
    return Target(f"role:{role}", f"{clients.role_url(m, role)}/v1", model)


def url_target(url: str, model: str, key_env: str = "", name: str = "") -> Target:
    if not url.startswith(("http://", "https://")):
        raise EvalError(f"--url {url!r} is not an http(s) URL")
    if not model:
        raise EvalError("--url needs --model, the name that server knows the model by")
    return Target(name or f"{model}@{url}", url.rstrip("/"), model, key_env)


def resolve_target(m: Manifest, spec: str, model: str = "", key_env: str = "") -> Target:
    """`router`, a role name, or a URL (with `model`), as `--against` takes them."""
    if spec == "router":
        return router_target(m)
    if spec.startswith(("http://", "https://")):
        return url_target(spec, model, key_env)
    return role_target(m, spec)


def api_key(target: Target, env: Mapping[str, str]) -> str:
    """The target's key from `env`; "" when it needs none. Only the name is ever logged."""
    if not target.key_env:
        return ""
    key = env.get(target.key_env, "")
    if not key:
        raise EvalError(f"{target.name}: ${target.key_env} is not set")
    return key


# --- sending ---------------------------------------------------------------------------

Post = Callable[[str, bytes, Mapping[str, str], float], dict]


def http_post(url: str, body: bytes, headers: Mapping[str, str], timeout: float) -> dict:
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"not an http(s) URL: {url!r}")
    req = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")  # noqa: S310 - scheme checked above
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - scheme checked above
        return json.loads(resp.read().decode("utf-8"))


def request_body(target: Target, task: Task, max_tokens: int) -> bytes:
    return json.dumps(
        {
            "model": target.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task.prompt},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode("utf-8")


def parse_reply(data: Mapping[str, Any], seconds: float) -> Reply:
    """Text, token count and speed from an OpenAI-style chat completion.

    llama-server's own `timings.predicted_per_second` is used when present: it leaves out
    prompt processing, which the wall clock does not."""
    choices = data.get("choices") or [{}]
    text = (choices[0].get("message") or {}).get("content") or ""
    tokens = int((data.get("usage") or {}).get("completion_tokens") or 0)
    tps = float((data.get("timings") or {}).get("predicted_per_second") or 0.0)
    if not tps and tokens and seconds > 0:
        tps = tokens / seconds
    return Reply(text, seconds, tokens, round(tps, 2))


def ask(
    target: Target,
    task: Task,
    key: str,
    post: Post = http_post,
    max_tokens: int = 2048,
    timeout: float = 600.0,
) -> Reply:
    """Send one task at temperature 0; a failed request is a Reply with `error`."""
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    started = time.monotonic()
    try:
        data = post(
            f"{target.url}/chat/completions",
            request_body(target, task, max_tokens),
            headers,
            timeout,
        )
    except (OSError, urllib.error.URLError, ValueError) as exc:
        return Reply(seconds=time.monotonic() - started, error=f"{type(exc).__name__}: {exc}")
    return parse_reply(data, round(time.monotonic() - started, 3))


def run_target(
    target: Target,
    tasks: Sequence[Task],
    key: str,
    post: Post = http_post,
    max_tokens: int = 2048,
    progress: Callable[[TaskResult], None] | None = None,
) -> list[TaskResult]:
    """Every task against one target, scored."""
    results = []
    for task in tasks:
        reply = ask(target, task, key, post, max_tokens)
        verdict = Verdict(False, "request failed") if reply.error else score(task, reply.text)
        result = TaskResult(
            task=task.id,
            target=target.name,
            passed=verdict.passed,
            detail=verdict.detail,
            seconds=round(reply.seconds, 3),
            completion_tokens=reply.completion_tokens,
            tokens_per_second=reply.tokens_per_second,
            error=reply.error,
            answer=reply.text,
        )
        results.append(result)
        if progress:
            progress(result)
    return results


# --- reporting -------------------------------------------------------------------------


def target_summary(results: Sequence[TaskResult]) -> dict[str, Any]:
    speeds = [r.tokens_per_second for r in results if r.tokens_per_second]
    return {
        "passed": sum(r.passed for r in results),
        "total": len(results),
        "errors": sum(bool(r.error) for r in results),
        "median_seconds": round(statistics.median([r.seconds for r in results]), 2)
        if results
        else 0,
        "mean_tokens_per_second": round(statistics.fmean(speeds), 1) if speeds else 0,
    }


def summarize(runs: Mapping[str, Sequence[TaskResult]]) -> dict[str, Any]:
    """Per target totals, and one row per task with each target's outcome side by side."""
    names = list(runs)
    order: list[str] = []
    for results in runs.values():
        order += [r.task for r in results if r.task not in order]
    by_task = {name: {r.task: r for r in results} for name, results in runs.items()}
    rows = []
    for task in order:
        row: dict[str, Any] = {"task": task}
        for name in names:
            r = by_task[name].get(task)
            row[name] = None if r is None else {"passed": r.passed, "seconds": r.seconds}
        rows.append(row)
    return {"targets": {n: target_summary(runs[n]) for n in names}, "tasks": rows}


def _cell(outcome: Mapping[str, Any] | None) -> str:
    if outcome is None:
        return "-"
    return f"{'pass' if outcome['passed'] else 'FAIL'} {outcome['seconds']:.1f}s"


def format_summary(summary: Mapping[str, Any]) -> str:
    """The side-by-side table a terminal shows after a run."""
    names = list(summary["targets"])
    width = max([len("task"), *(len(r["task"]) for r in summary["tasks"])])
    col = max(14, *(len(n) for n in names))
    lines = ["  ".join(["task".ljust(width), *(n.ljust(col) for n in names)])]
    for row in summary["tasks"]:
        lines.append(
            "  ".join([row["task"].ljust(width), *(_cell(row[n]).ljust(col) for n in names)])
        )
    totals = []
    for n in names:
        t = summary["targets"][n]
        totals.append(f"{t['passed']}/{t['total']}, {t['mean_tokens_per_second']} tok/s".ljust(col))
    lines.append("  ".join(["passed".ljust(width), *totals]))
    return "\n".join(lines)


def format_plan(tasks: Sequence[Task], targets: Sequence[Target]) -> str:
    """The dry run: what would be sent, and where."""
    lines = [f"{len(tasks)} tasks:"]
    lines += [f"  {t.id:24} {t.kind:6} {t.title}  ({t.source})" for t in tasks]
    lines.append("targets:")
    for t in targets:
        key = f", key from ${t.key_env}" if t.key_env else ""
        lines.append(f"  {t.name:24} {t.url}  model {t.model}{key}")
    return "\n".join(lines)
