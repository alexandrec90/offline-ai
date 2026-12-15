"""What every `scripts/mirror_*.py` shares: the flags, the dry run, `--go`, `--schedule`.

A mirror is a function from a `Context` to a `Plan`. `main` prints the plan and stops,
unless `--go`: then it waits out a running game and the time window before anything moves,
and downloads through `offline_ai.fetch`. Every run overwrites `logs/mirror-<name>.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from offline_ai import fetch, integrity, manifest, supplies
from offline_ai.lookup import Lookup
from offline_ai.manifest import REPO_ROOT, Artifact, Manifest
from offline_ai.supplies import Supplies

LOGS = REPO_ROOT / "logs"
DEFAULT_WINDOW = "01:00-07:00"
MAX_ROWS = 25  # a plan of 1500 tarballs prints its largest; the log has them all


@dataclass(frozen=True)
class Context:
    args: argparse.Namespace
    supplies: Supplies
    manifest: Manifest
    root: Path  # this PC's store
    projects: Path
    lookup: Lookup
    gate: fetch.Gate


class Plan(Protocol):
    def text(self, mbps: float) -> str: ...

    def payload(self) -> dict: ...

    def go(self, ctx: Context) -> tuple[bool, dict]:
        """Perform the plan: whether all of it worked, and what to log."""
        ...


@dataclass(frozen=True)
class Mirror:
    name: str
    script: Path
    summary: str
    plan: Callable[[Context], Plan]


# Runs after the downloads, over the store: an index to write, a hash npm alone knows.
Finish = Callable[[Path, Sequence[Artifact], Sequence[fetch.Outcome]], list[str]]


def no_finish(root: Path, artifacts: Sequence[Artifact], outcomes: object) -> list[str]:
    return []


@dataclass
class FilePlan:
    """A plan that is a list of files: every mirror but git."""

    items: list[fetch.PlanItem]
    unresolved: list[str] = field(default_factory=list)  # wanted, but not fetchable as known
    notes: list[str] = field(default_factory=list)
    finish: Finish = no_finish

    def text(self, mbps: float) -> str:
        lines = [fetch.format_plan(self.items, mbps, MAX_ROWS)]
        size = fetch.human_bytes(sum(it.artifact.size for it in self.items))
        lines.append(f"\n{len(self.items)} files, {size} in all")
        lines += [f"note: {n}" for n in self.notes]
        if self.unresolved:
            lines.append(f"UNRESOLVED ({len(self.unresolved)}), not in the total:")
            lines += [f"  {u}" for u in self.unresolved[:MAX_ROWS]]
        return "\n".join(lines)

    def payload(self) -> dict:
        return {
            "total_bytes": sum(it.artifact.size for it in self.items),
            "to_fetch_bytes": sum(it.need_bytes for it in self.items),
            "unresolved": self.unresolved,
            "notes": self.notes,
            "items": [{**asdict(it.check), "url": it.artifact.url} for it in self.items],
        }

    def go(self, ctx: Context) -> tuple[bool, dict]:
        cache = integrity.load_cache(ctx.root)
        outcomes = fetch.run(self.items, ctx.root, ctx.gate, cache=cache)
        problems = self.finish(ctx.root, [it.artifact for it in self.items], outcomes)
        integrity.save_cache(ctx.root, cache)
        failed = [o for o in outcomes if o.state == fetch.FAILED]
        ok = not (failed or problems or self.unresolved)
        for o in [*failed, *(o for o in outcomes if o.state == fetch.PAUSED)]:
            print(f"{o.state:8} {o.artifact_id}  {o.detail}")
        return ok, {
            "outcomes": [asdict(o) for o in outcomes],
            "problems": problems,
            "unresolved": self.unresolved,
        }


def file_plan(
    ctx: Context,
    artifacts: Sequence[Artifact],
    unresolved: Sequence[str] = (),
    notes: Sequence[str] = (),
    finish: Finish = no_finish,
) -> FilePlan:
    cache = integrity.load_cache(ctx.root)
    return FilePlan(fetch.plan(artifacts, ctx.root, cache), list(unresolved), list(notes), finish)


def build_parser(mirror: Mirror) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=mirror.summary)
    p.add_argument("--go", action="store_true", help="fetch (default: dry run)")
    p.add_argument("--projects", type=Path, default=None, help="folder of projects to scan")
    p.add_argument("--include-optional", action="store_true", help="optional files too")
    p.add_argument("--offline", action="store_true", help="plan from cached metadata only")
    p.add_argument("--assume-mbps", type=float, default=8.0, help="link speed for the ETA")
    p.add_argument("--max-mbps", type=float, default=0.0, help="cap the download rate")
    p.add_argument("--window", default="", help="only fetch inside HH:MM-HH:MM")
    p.add_argument(
        "--yield-to",
        action="append",
        default=None,
        help="pause while this process runs (default: D2R.exe)",
    )
    p.add_argument("--no-yield", action="store_true", help="never pause for a game")
    p.add_argument("--schedule", metavar="HH:MM", help="register a nightly task instead")
    p.add_argument("--supplies", type=Path, default=supplies.SUPPLIES_PATH)
    p.add_argument("--manifest", type=Path, default=manifest.MANIFEST_PATH)
    return p


def gate_from(args: argparse.Namespace) -> fetch.Gate:
    yield_to: tuple[str, ...] = tuple(args.yield_to or fetch.DEFAULT_YIELD_TO)
    return fetch.Gate(
        max_mbps=args.max_mbps,
        window=fetch.parse_window(args.window) if args.window else None,
        yield_to=() if args.no_yield else yield_to,
    )


def schedule_argv(mirror: Mirror, args: argparse.Namespace) -> list[str]:
    """The `schtasks` call for a nightly run repeating this one's flags, one task a mirror."""
    extra: list[str] = []
    if args.projects:
        extra += ["--projects", f'"{args.projects}"']
    if args.include_optional:
        extra.append("--include-optional")
    if args.no_yield:
        extra.append("--no-yield")
    for image in args.yield_to or ():
        extra += ["--yield-to", image]
    window = args.window or DEFAULT_WINDOW
    argv = fetch.schtasks_argv(
        sys.executable, str(mirror.script), args.schedule, window, args.max_mbps, extra
    )
    argv[argv.index(fetch.TASK_NAME)] = f"offline-ai-mirror-{mirror.name}"
    return argv


def write_log(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _schedule(mirror: Mirror, args: argparse.Namespace, log: Path) -> int:
    argv = schedule_argv(mirror, args)
    proc = subprocess.run(  # noqa: S603 - schtasks, with arguments built above
        argv, capture_output=True, text=True, check=False
    )
    output = proc.stdout + proc.stderr
    write_log(log, {"action": "schedule", "argv": argv, "exit": proc.returncode, "output": output})
    print(f"schedule {mirror.name}: exit {proc.returncode}; see {log}")
    return proc.returncode


def may_start(gate: fetch.Gate) -> str | None:
    """Wait out a running game. A reason not to start at all, or None."""
    return gate.stop_reason() or gate.wait_while_game()


def _context(args: argparse.Namespace, logs: Path) -> Context:
    m = manifest.load(args.manifest)
    s = supplies.load(args.supplies)
    if s.hub not in m.hosts:
        raise manifest.ManifestError(f"supplies.toml: hub {s.hub!r} is not in models.toml")
    gate = gate_from(args)
    online = not args.offline
    if online and not args.go and (game := gate.game_running(force=True)):
        print(f"{game} is running: planning from cached metadata only")
        online = False
    return Context(
        args=args,
        supplies=s,
        manifest=m,
        root=manifest.store_root(m),
        projects=args.projects or s.projects,
        lookup=Lookup(logs / "mirror-lookup.json", online=online),
        gate=gate,
    )


def main(mirror: Mirror, argv: Sequence[str] | None = None, logs: Path = LOGS) -> int:
    args = build_parser(mirror).parse_args(argv)
    log = logs / f"mirror-{mirror.name}.json"
    try:
        if args.schedule:
            return _schedule(mirror, args, log)
        ctx = _context(args, logs)
        reason = may_start(ctx.gate) if args.go else None
        if reason:
            write_log(log, {"action": "fetch", "ok": True, "paused": reason})
            print(f"paused: {reason}; see {log}")
            return 0
        plan = mirror.plan(ctx)
        ctx.lookup.save()
    except (manifest.ManifestError, fetch.FetchError, OSError, ValueError) as exc:
        write_log(log, {"action": "error", "ok": False, "error": str(exc)})
        print(f"mirror {mirror.name}: {exc}; see {log}", file=sys.stderr)
        return 2
    print(f"store: {ctx.root}")
    print(plan.text(args.assume_mbps))
    if not args.go:
        write_log(log, {"action": "plan", "root": str(ctx.root), **plan.payload()})
        print(f"\ndry run: nothing fetched. Add --go to fetch. Plan in {log}")
        return 0
    ok, result = plan.go(ctx)
    write_log(log, {"action": "fetch", "ok": ok, "root": str(ctx.root), **result})
    print(f"{'ok' if ok else 'FAILED'}: see {log}")
    return 0 if ok else 1
