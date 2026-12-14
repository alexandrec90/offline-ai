#!/usr/bin/env python3
"""Copy each PC's artifacts from this PC's store over the LAN; a dry run by default.

    python scripts/distribute.py                       # plan: what every other PC lacks
    python scripts/distribute.py --go                  # send it, hash-checked on arrival
    python scripts/distribute.py --go --host desktop-900mt6f

Run it on the hub (the PC `scripts/fetch.py` downloaded to). Nothing here touches the
internet. Results go to `logs/distribute.json`, overwritten each run.

Stdlib only: the dispatcher and the scheduler start it with the machine's Python.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import distribute, manifest  # noqa: E402 - needs the repo root on sys.path first

LOG = REPO_ROOT / "logs" / "distribute.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", action="append", default=[], help="only this host")
    p.add_argument("--include-optional", action="store_true", help="alternates too")
    p.add_argument("--go", action="store_true", help="copy (default: dry run)")
    p.add_argument("--manifest", type=Path, default=manifest.MANIFEST_PATH)
    return p


def target_hosts(m: manifest.Manifest, requested: list[str], here: str | None) -> list[str]:
    if here is None:
        raise manifest.ManifestError(
            f"this PC ({socket.gethostname()}) is not in the manifest, so it is not the hub"
        )
    unknown = [h for h in requested if h not in m.hosts]
    if unknown:
        raise manifest.ManifestError(f"unknown host(s): {', '.join(unknown)}")
    chosen = requested or list(m.hosts)
    return [h for h in chosen if h != here]


def write_log(payload: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        m = manifest.load(args.manifest)
        here = manifest.this_host(m, socket.gethostname())
        hosts = target_hosts(m, args.host, here)
        root = manifest.store_root(m)
        transfers = distribute.plan(m, hosts, root, args.include_optional)
    except (manifest.ManifestError, OSError) as exc:
        write_log({"action": "error", "error": str(exc)})
        print(f"distribute: {exc}; see {LOG}", file=sys.stderr)
        return 2
    print(distribute.format_plan(transfers))
    planned = [
        {
            "host": t.host,
            "artifact": t.artifact.id,
            "there": t.remote.state,
            "hub": t.hub.state,
            "action": t.action,
            "detail": t.remote.detail,
        }
        for t in transfers
    ]
    blocked = [
        p for p in planned if p["action"] in (distribute.HUB_MISSING, distribute.UNREACHABLE)
    ]
    if not args.go:
        write_log({"action": "plan", "ok": not blocked, "transfers": planned})
        print(f"\ndry run: nothing copied. Add --go to send. Plan in {LOG}")
        return 0
    results = [distribute.send(t, m, root) for t in transfers if t.action == distribute.SEND]
    failed = [r for r in results if r.state != distribute.SENT]
    ok = not failed and not blocked
    write_log(
        {"action": "send", "ok": ok, "transfers": planned, "results": [asdict(r) for r in results]}
    )
    for r in results:
        print(f"{r.state:8} {r.host:18} {r.artifact_id}  {r.detail}")
    print(f"{'ok' if ok else 'PROBLEMS'}: {len(results)} sent or tried; see {LOG}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
