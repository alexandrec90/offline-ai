#!/usr/bin/env python3
"""Score a local model on real changes from the owner's projects, and tune its notes.

    python scripts/repo-eval.py find devkit             # small past commits worth a task
    python scripts/repo-eval.py check                   # is every task sound? needs no model
    python scripts/repo-eval.py run                     # dry run: the tasks and the target
    python scripts/repo-eval.py run --go                # `main`, every task 3 times
    python scripts/repo-eval.py run --go --task devkit --repeats 1
    python scripts/repo-eval.py judge                   # Claude says why attempts failed
    python scripts/repo-eval.py tune --go --rounds 2    # Claude rewrites the notes, keeps gains

The model works through OpenCode in a throwaway copy of the project as it was before a real
commit; that commit's own tests, which it never sees, decide. `--role` (default `main`) goes
straight to that role's server, never through the router, whose failover would score another
model. `--url`/`--model` names any other server.

The notes are the markdown the model reads first: `evals/repos/notes.md` when it exists, or
`--notes FILE`. `tune` writes a rewrite there only when it passes more `train` tasks and no
fewer `holdout` ones. `--no-project-md` hides each project's own CLAUDE.md, to measure it.

Finished attempts are kept in the workspace (`C:\\offline-ai\\repo-eval`) and never repeated,
so a run that was stopped, or reached `--max-hours`, goes on where it was. This PC is kept
awake meanwhile. Results go to `logs/repo-eval.json`, overwritten each run.

Stdlib only: the dispatcher and the scheduler start it with the machine's Python.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import (  # noqa: E402 - needs the repo root on sys.path first
    evals,
    manifest,
    repo_agent,
    repo_tasks,
    repo_trees,
    repo_tuning,
)

LOG = REPO_ROOT / "logs" / "repo-eval.json"
NOTES = repo_tasks.REPOS_DIR / "notes.md"
DEFAULT_CONTEXT = 32768


@dataclass
class Session:
    """What every action works with."""

    trees: repo_trees.Trees
    results: repo_agent.Results
    key: str = ""
    deadline: float = float("inf")
    log: dict[str, Any] = field(default_factory=dict)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--workspace", type=Path, help="default: repo-eval in this PC's store")
    sub = p.add_subparsers(dest="action", required=True)
    find = sub.add_parser("find", help="list small past commits that could become tasks")
    find.add_argument("project")
    find.add_argument("--max-lines", type=int, default=70)
    find.add_argument("--max-files", type=int, default=2)
    check = sub.add_parser("check", help="prove each task's tests fail before and pass after")
    check.add_argument("--task", action="append", default=[], help="a task id or a project")
    for name in ("run", "judge", "tune"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--task", action="append", default=[], help="a task id or a project")
        who = cmd.add_mutually_exclusive_group()
        who.add_argument("--role", default="main", help="a role's own server (default main)")
        who.add_argument("--url", help="an OpenAI-compatible base URL, ending in /v1")
        cmd.add_argument("--model", default="", help="the model name to send with --url")
        cmd.add_argument("--key-env", default="", help="the variable holding --url's API key")
        cmd.add_argument("--context", type=int, default=0, help="the window, in tokens")
        cmd.add_argument("--notes", type=Path, default=NOTES)
        cmd.add_argument("--no-project-md", action="store_true")
        cmd.add_argument("--repeats", type=int, default=3)
        cmd.add_argument("--judge-model", default=repo_tuning.DEFAULT_MODEL)
        if name != "judge":
            cmd.add_argument("--go", action="store_true", help="run it (default: dry run)")
            cmd.add_argument("--max-hours", type=float, default=0.0, help="stop after this")
        if name == "tune":
            cmd.add_argument("--rounds", type=int, default=1)
    return p


def setup_of(args: argparse.Namespace, m: manifest.Manifest) -> repo_agent.Setup:
    if args.url:
        target = evals.url_target(args.url, args.model, args.key_env)
        model, context = args.model, args.context or DEFAULT_CONTEXT
    else:
        target = evals.role_target(m, args.role)
        role = m.roles[args.role]
        model, context = role.model, args.context or m.ctx_of(role)
    if args.notes != NOTES and not args.notes.exists():
        raise evals.EvalError(f"--notes {args.notes} does not exist")
    notes = args.notes.read_text(encoding="utf-8") if args.notes.exists() else ""
    return repo_agent.Setup(target, model, context, notes, not args.no_project_md)


def write_log(payload: dict[str, Any]) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# --- find and check ----------------------------------------------------------------------


def find(session: Session, args: argparse.Namespace) -> bool:
    projects = session.trees.projects
    if args.project not in projects:
        raise evals.EvalError(f"no project {args.project!r}; known: {', '.join(projects)}")
    project = projects[args.project]
    mirror = session.trees.mirror(project.name, project.url)
    log = repo_trees.git(mirror, "log", "HEAD", "-1500", *repo_tasks.LOG_ARGS)
    known = [t.commit for t in repo_tasks.load_tasks(projects=projects)]
    found = repo_tasks.candidates(log, project.source, args.max_lines, args.max_files, known)
    for c in found:
        print(f"{c.date} {c.commit} {c.lines:3} lines  {c.subject[:90]}")
    print(f"{len(found)} candidates. Read the diff before writing a task: its prompt must")
    print("name every function, option and message the commit's tests look for.")
    session.log["candidates"] = [vars(c) for c in found]
    return True


def check(session: Session, tasks: Sequence[repo_tasks.RepoTask]) -> bool:
    rows = session.log.setdefault("tasks", {})
    for task in tasks:
        started = time.monotonic()
        try:
            verdict = session.trees.check(task)
        except evals.EvalError as exc:
            verdict = evals.Verdict(False, str(exc))
        rows[task.id] = {"sound": verdict.passed, "detail": verdict.detail}
        state = "sound" if verdict.passed else "BAD  "
        why = "" if verdict.passed else f"  {verdict.detail.splitlines()[0][:100]}"
        print(f"{state} {task.id:24} {time.monotonic() - started:5.0f}s{why}", flush=True)
    return all(r["sound"] for r in rows.values())


# --- run ---------------------------------------------------------------------------------


def run_all(
    session: Session, setup: repo_agent.Setup, tasks: Sequence[repo_tasks.RepoTask], repeats: int
) -> list[repo_agent.Attempt]:
    """Every task `repeats` times, a whole pass at a time, so a run cut short still covers
    every task. Attempts already on disk are not run again."""
    done = []
    for number in range(1, repeats + 1):
        for task in tasks:
            attempt = session.results.load(setup, task, number)
            if attempt is None:
                if time.monotonic() > session.deadline:
                    raise evals.EvalError("--max-hours is up; run it again to go on from here")
                attempt = repo_agent.attempt_task(session.trees, task, setup, number, session.key)
                if attempt.end == repo_agent.ERROR:
                    raise evals.EvalError(f"{task.id}: {attempt.error}")
                session.results.save(setup, task, attempt)
                print(
                    f"{attempt.end:9} {task.id:24} #{number} {attempt.seconds:5.0f}s "
                    f"{attempt.steps} steps, {attempt.tool_errors}/{attempt.tool_calls} "
                    "tool calls failed",
                    flush=True,
                )
            done.append(attempt)
    return done


def require_server(setup: repo_agent.Setup, key: str) -> None:
    if not repo_agent.server_answers(setup.target, key):
        name = setup.target.name.removeprefix("role:")
        start = f"python scripts/serve.py start --role {name}"
        hint = f" Start it with: {start}" if setup.target.name.startswith("role:") else ""
        raise evals.EvalError(f"no model server answers at {setup.target.url}.{hint}")


def print_plan(
    setup: repo_agent.Setup, tasks: Sequence[repo_tasks.RepoTask], repeats: int
) -> None:
    for task in tasks:
        print(f"  {task.id:24} {task.split:8} {task.commit[:10]}")
    words = len(setup.notes.split())
    print(f"{len(tasks)} tasks x {repeats}, {setup.model} at {setup.target.url},")
    print(f"{setup.context} tokens of context, {words} words of notes. Add --go to run it.")


def print_scores(session: Session, attempts: Sequence[repo_agent.Attempt]) -> None:
    table = repo_agent.totals(attempts)
    session.log["scores"] = table
    for task, row in table.items():
        print(f"  {task:24} {row['passed']}/{row['runs']}")
    print(f"passed {repo_tuning.rate(attempts)}")


# --- judge and tune ----------------------------------------------------------------------


def judged(
    session: Session,
    setup: repo_agent.Setup,
    ask: repo_tuning.Ask,
    task: repo_tasks.RepoTask,
    attempt: repo_agent.Attempt,
) -> dict[str, Any]:
    """Claude's verdict on one attempt, asked for once and then kept beside it."""
    path = session.results.path(setup, task, attempt.number).with_suffix(".judge")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    reference = session.trees.reference_patch(task).decode("utf-8", errors="replace")
    verdict = repo_tuning.judge(ask, task, attempt, reference)
    path.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict


def judge_all(
    session: Session,
    setup: repo_agent.Setup,
    ask: repo_tuning.Ask,
    tasks: Sequence[repo_tasks.RepoTask],
    repeats: int,
) -> bool:
    rows = session.log.setdefault("verdicts", [])
    for task in tasks:
        for number in range(1, repeats + 1):
            attempt = session.results.load(setup, task, number)
            if attempt is None:
                continue
            verdict = judged(session, setup, ask, task, attempt)
            rows.append({"task": task.id, "number": number, "end": attempt.end, **verdict})
            print(f"{attempt.end:9} {task.id:24} #{number} {verdict['quality']}/5 ", end="")
            print(f"{verdict['cause']}: {verdict['why']}", flush=True)
    if not rows:
        raise evals.EvalError("no finished attempts for this model and these notes: run it first")
    return True


def first_failures(
    tasks: Sequence[repo_tasks.RepoTask], attempts: Sequence[repo_agent.Attempt]
) -> list[tuple[repo_tasks.RepoTask, repo_agent.Attempt]]:
    """One failed attempt of each task that has one: enough to say what goes wrong."""
    found = []
    for task in tasks:
        failed = [a for a in attempts if a.task == task.id and not a.passed]
        found += [(task, a) for a in failed[:1]]
    return found


def tune(
    session: Session,
    setup: repo_agent.Setup,
    ask: repo_tuning.Ask,
    tasks: Sequence[repo_tasks.RepoTask],
    args: argparse.Namespace,
) -> bool:
    train = [t for t in tasks if t.split == repo_tasks.TRAIN]
    holdout = [t for t in tasks if t.split == repo_tasks.HOLDOUT]
    if not train or not holdout:
        raise evals.EvalError("tuning needs both train and holdout tasks")
    rounds = session.log.setdefault("rounds", [])
    rejected: list[str] = []
    before = run_all(session, setup, train, args.repeats)
    for number in range(1, args.rounds + 1):
        failures = first_failures(train, before)
        if not failures:
            print("every train attempt passed: there is nothing to tune on")
            break
        seen = [(a, judged(session, setup, ask, t, a)) for t, a in failures]
        notes, reason = repo_tuning.propose(ask, setup.notes, seen, rejected)
        print(f"round {number}: {reason}", flush=True)
        new = replace(setup, notes=notes)
        given_away = repo_tuning.leaks(notes, tasks)
        if given_away:
            decision = repo_tuning.Decision(False, f"it names task details: {given_away}")
        elif notes == setup.notes.strip():
            decision = repo_tuning.Decision(False, "Claude proposed no change")
        else:
            after = run_all(session, new, train, args.repeats)
            old_held: list[repo_agent.Attempt] = []
            new_held: list[repo_agent.Attempt] = []
            if repo_tuning.improved(before, after):
                old_held = run_all(session, setup, holdout, args.repeats)
                new_held = run_all(session, new, holdout, args.repeats)
            decision = repo_tuning.decide((before, after), (old_held, new_held))
        verdict = "kept" if decision.keep else "dropped"
        print(f"round {number}: {verdict}. {decision.why}", flush=True)
        rounds.append({"notes": notes, "reason": reason, "result": verdict, "why": decision.why})
        if decision.keep:
            args.notes.write_text(notes + "\n", encoding="utf-8")
            # Read back as the next run will read it, so its results are found again.
            setup = replace(new, notes=args.notes.read_text(encoding="utf-8"))
            before, rejected = after, []
        else:
            rejected.append(notes)
    return True


# --- the command -------------------------------------------------------------------------


def act(session: Session, args: argparse.Namespace, m: manifest.Manifest) -> bool:
    if args.action == "find":
        return find(session, args)
    tasks = repo_tasks.load_tasks(projects=session.trees.projects, only=args.task)
    if args.action == "check":
        return check(session, tasks)
    setup = setup_of(args, m)
    session.log |= {"model": setup.model, "url": setup.target.url, "label": setup.label()}
    ask = repo_tuning.Claude(session.trees.root / "claude", args.judge_model)
    if args.action == "judge":
        return judge_all(session, setup, ask, tasks, args.repeats)
    if not args.go:
        print_plan(setup, tasks, args.repeats)
        return True
    session.key = evals.api_key(setup.target, os.environ)
    if args.max_hours:
        session.deadline = time.monotonic() + args.max_hours * 3600
    repo_agent.opencode_exe(session.trees.root)
    require_server(setup, session.key)
    if args.action == "tune":
        return tune(session, setup, ask, tasks, args)
    print_scores(session, run_all(session, setup, tasks, args.repeats))
    return True


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log: dict[str, Any] = {"action": args.action, "ok": False}
    try:
        m = manifest.load()
        workspace = args.workspace or manifest.store_root(m) / "repo-eval"
        trees = repo_trees.Trees(workspace, repo_tasks.load_projects())
        trees.home.mkdir(parents=True, exist_ok=True)
        session = Session(trees, repo_agent.Results(workspace), log=log)
        with repo_agent.keep_awake():
            log["ok"] = act(session, args, m)
    except (evals.EvalError, manifest.ManifestError) as exc:
        log["error"] = str(exc)
        print(f"error: {exc}", file=sys.stderr)
    write_log(log)
    print(f"{'ok' if log['ok'] else 'FAILED'}: {args.action}; see {LOG}")
    return 0 if log["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
