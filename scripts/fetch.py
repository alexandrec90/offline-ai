#!/usr/bin/env python3
"""Plan, and only on request perform, the downloads `models.toml` lists.

The default is a dry run: what is missing, how big, and how long it takes at the
link's speed. Nothing touches the network until `--go`.

This PC is the hub: it fetches what *any* host needs into its own store, and the other
PCs are filled from it over the LAN, never from the internet. Narrow with `--host`.

    python scripts/fetch.py                              # dry run, every host's needs
    python scripts/fetch.py --host desktop-900mt6f       # dry run, one host
    python scripts/fetch.py --go --max-mbps 4 --window 01:00-07:00
    python scripts/fetch.py --schedule 01:00 --window 01:00-07:00 --max-mbps 6

A run that downloads pauses while D2R.exe runs (`--yield-to`, `--no-yield`) and stops
when its window closes; the next run resumes the `.part` file. Results go to
`logs/fetch.json`, overwritten each run.

Stdlib only: the dispatcher and the scheduler start it with the machine's Python.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import fetch, integrity, manifest  # noqa: E402 - needs the repo root on sys.path first

LOG = REPO_ROOT / "logs" / "fetch.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", action="append", default=[], help="only what this host needs")
    p.add_argument("--id", action="append", default=[], help="only this artifact id")
    p.add_argument("--include-optional", action="store_true", help="alternates too")
    p.add_argument("--assume-mbps", type=float, default=8.0, help="link speed for the ETA")
    p.add_argument("--go", action="store_true", help="download (default: dry run)")
    p.add_argument("--max-mbps", type=float, default=0.0, help="cap the download rate")
    p.add_argument("--window", default="", help="only download inside HH:MM-HH:MM")
    p.add_argument(
        "--yield-to",
        action="append",
        default=None,
        help="pause while this process runs (default: D2R.exe)",
    )
    p.add_argument("--no-yield", action="store_true", help="never pause for a game")
    p.add_argument("--schedule", metavar="HH:MM", help="register a daily task instead")
    p.add_argument("--manifest", type=Path, default=manifest.MANIFEST_PATH)
    return p


def yield_list(args: argparse.Namespace) -> tuple[str, ...]:
    if args.no_yield:
        return ()
    return tuple(args.yield_to) if args.yield_to else fetch.DEFAULT_YIELD_TO


def schedule_extra(args: argparse.Namespace) -> list[str]:
    """The flags a scheduled run repeats, so the task fetches what this call planned."""
    extra: list[str] = []
    for host in args.host:
        extra += ["--host", host]
    for art_id in args.id:
        extra += ["--id", art_id]
    if args.include_optional:
        extra.append("--include-optional")
    if args.no_yield:
        extra.append("--no-yield")
    for image in args.yield_to or ():
        extra += ["--yield-to", image]
    return extra


def write_log(payload: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def check_hosts(m: manifest.Manifest, hosts: list[str]) -> None:
    unknown = [h for h in hosts if h not in m.hosts]
    if unknown:
        raise fetch.FetchError(f"unknown host {unknown[0]!r}; known: {', '.join(m.hosts)}")


def schedule(args: argparse.Namespace) -> int:
    """Register the nightly task that repeats this call with --go."""
    argv_task = fetch.schtasks_argv(
        sys.executable,
        str(Path(__file__).resolve()),
        args.schedule,
        args.window or "01:00-07:00",
        args.max_mbps,
        schedule_extra(args),
    )
    proc = subprocess.run(argv_task, capture_output=True, text=True, check=False)
    write_log(
        {
            "action": "schedule",
            "argv": argv_task,
            "exit": proc.returncode,
            "output": proc.stdout + proc.stderr,
        }
    )
    print(f"schedule {fetch.TASK_NAME}: exit {proc.returncode}; see {LOG}")
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        m = manifest.load(args.manifest)
        hosts = args.host or list(m.hosts)
        check_hosts(m, hosts)
        window = fetch.parse_window(args.window) if args.window else None
        if args.schedule:
            return schedule(args)
        root = manifest.store_root(m)
        selected = fetch.select(m, hosts, args.id, args.include_optional)
        cache = integrity.load_cache(root)
        items = fetch.plan(selected, root, cache)
    except (manifest.ManifestError, fetch.FetchError, OSError, ValueError) as exc:
        write_log({"action": "error", "error": str(exc)})
        print(f"fetch: {exc}; see {LOG}", file=sys.stderr)
        return 2
    print(f"store: {root}  (this PC: {socket.gethostname()})")
    print(fetch.format_plan(items, args.assume_mbps))
    if not args.go:
        write_log(
            {"action": "plan", "root": str(root), "items": [asdict(it.check) for it in items]}
        )
        print(f"\ndry run: nothing downloaded. Add --go to fetch. Plan in {LOG}")
        return 0
    gate = fetch.Gate(max_mbps=args.max_mbps, window=window, yield_to=yield_list(args))
    outcomes = fetch.run(items, root, gate, cache=cache)
    integrity.save_cache(root, cache)
    failed = [o for o in outcomes if o.state == fetch.FAILED]
    write_log(
        {
            "action": "fetch",
            "root": str(root),
            "ok": not failed,
            "outcomes": [asdict(o) for o in outcomes],
        }
    )
    for o in outcomes:
        print(f"{o.state:8} {o.artifact_id}  {o.detail}")
    print(f"{'FAILED' if failed else 'ok'}: see {LOG}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
