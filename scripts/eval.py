#!/usr/bin/env python3
"""Run the quick coding eval against a model, or two side by side.

The default is a dry run: the tasks (`evals/tasks/`, plus `evals/local/` when present)
and the targets. Nothing is sent until `--go`.

    python scripts/eval.py                                 # dry run against the router's chat
    python scripts/eval.py --go                            # today's model, via the router
    python scripts/eval.py --go --role fallback            # one role's own server
    python scripts/eval.py --go --url http://127.0.0.1:8099/v1 --model cand --against router
    python scripts/eval.py --go --url https://openrouter.ai/api/v1 --model qwen/qwen3-coder \
        --key-env OPENROUTER_API_KEY --against router

The candidate is `--url`/`--model` (with `--key-env` naming the variable its key is in),
or `--role`, else the router's `chat` endpoint. `--against` adds a second target to
compare with: `router`, a role name, or a URL with `--against-model`.

A `--go` run is skipped while D2R.exe runs (`--no-yield` overrides): `main` is stopped
then, so the router would be measuring the fallback. Results, every answer included, go
to `logs/eval.json`, overwritten each run. Nothing is downloaded.

Stdlib only: the dispatcher and the scheduler start it with the machine's Python.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import evals, fetch, manifest  # noqa: E402 - needs the repo root on sys.path first

LOG = REPO_ROOT / "logs" / "eval.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--go", action="store_true", help="send the tasks (default: dry run)")
    who = p.add_mutually_exclusive_group()
    who.add_argument("--role", help="a role's own server, from models.toml")
    who.add_argument("--url", help="an OpenAI-compatible base URL, ending in /v1")
    p.add_argument("--model", default="", help="the model name to send with --url")
    p.add_argument("--key-env", default="", help="the variable holding --url's API key")
    p.add_argument("--name", default="", help="what to call the --url target in the summary")
    p.add_argument("--against", help="compare with: router, a role name, or a URL")
    p.add_argument("--against-model", default="", help="the model name for an --against URL")
    p.add_argument("--against-key-env", default="", help="the variable holding its key")
    p.add_argument("--task", action="append", default=[], help="only this task id")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--no-yield", action="store_true", help="run even while D2R.exe does")
    p.add_argument("--manifest", type=Path, default=manifest.MANIFEST_PATH)
    p.add_argument(
        "--tasks-dir",
        type=Path,
        action="append",
        default=None,
        help="read tasks here instead of evals/tasks and evals/local",
    )
    return p


def targets(args: argparse.Namespace, m: manifest.Manifest) -> list[evals.Target]:
    """The candidate first, then what it is compared against."""
    if args.url:
        first = evals.url_target(args.url, args.model, args.key_env, args.name)
    elif args.role:
        first = evals.role_target(m, args.role)
    else:
        first = evals.router_target(m)
    chosen = [first]
    if args.against:
        second = evals.resolve_target(m, args.against, args.against_model, args.against_key_env)
        if second == first:
            raise evals.EvalError("--against names the same target as the candidate")
        chosen.append(second)
    return chosen


def write_log(payload: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def game_running(args: argparse.Namespace) -> str | None:
    if args.no_yield:
        return None
    return fetch.busy_with(fetch.DEFAULT_YIELD_TO, fetch.windows_tasklist)


def progress(result: evals.TaskResult) -> None:
    state = "pass" if result.passed else "FAIL"
    print(
        f"{state} {result.target:20} {result.task:24} {result.seconds:6.1f}s  {result.detail[:80]}"
    )


def go(
    tasks: list[evals.Task],
    chosen: list[evals.Target],
    keys: dict[str, str],
    args: argparse.Namespace,
) -> int:
    runs = {
        t.name: evals.run_target(
            t, tasks, keys[t.name], max_tokens=args.max_tokens, progress=progress
        )
        for t in chosen
    }
    summary = evals.summarize(runs)
    errors = sum(s["errors"] for s in summary["targets"].values())
    write_log(
        {
            "action": "eval",
            "ok": not errors,
            "targets": [asdict(t) for t in chosen],
            "summary": summary,
            "results": {name: [asdict(r) for r in results] for name, results in runs.items()},
        }
    )
    print()
    print(evals.format_summary(summary))
    print(f"{'request errors: ' + str(errors) if errors else 'ok'}; see {LOG}")
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        m = manifest.load(args.manifest)
        dirs = args.tasks_dir or [evals.TASKS_DIR, evals.LOCAL_DIR]
        tasks = evals.load_tasks(dirs, args.task)
        chosen = targets(args, m)
        keys = {t.name: evals.api_key(t, os.environ) for t in chosen} if args.go else {}
    except (manifest.ManifestError, evals.EvalError, OSError) as exc:
        write_log({"action": "error", "error": str(exc)})
        print(f"eval: {exc}; see {LOG}", file=sys.stderr)
        return 2
    print(evals.format_plan(tasks, chosen))
    if not args.go:
        write_log(
            {
                "action": "plan",
                "tasks": [t.id for t in tasks],
                "targets": [asdict(t) for t in chosen],
            }
        )
        print(f"\ndry run: nothing sent. Add --go to run. Plan in {LOG}")
        return 0
    game = game_running(args)
    if game:
        write_log({"action": "skipped", "reason": f"{game} is running"})
        print(
            f"skipped: {game} is running, so `main` is stopped. --no-yield runs anyway; see {LOG}"
        )
        return 0
    return go(tasks, chosen, keys, args)


if __name__ == "__main__":
    sys.exit(main())
