#!/usr/bin/env python3
"""Check that each host holds its artifacts from `models.toml`, whole and unaltered.

    python scripts/verify.py                    # this PC
    python scripts/verify.py --all-hosts        # every PC, the others over SSH
    python scripts/verify.py --host cpu-desktop --quick   # size only, no hashing
    python scripts/verify.py --hub              # this PC's store holds what every host needs

Exit 0 when everything checked is present with the pinned sha256, 1 otherwise. The
full result goes to `logs/verify.json`, overwritten each run, failures included.

Stdlib only: the dispatcher and the scheduler start it with the machine's Python.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import manifest, verify  # noqa: E402 - needs the repo root on sys.path first
from offline_ai.integrity import Check  # noqa: E402 - same

LOG = REPO_ROOT / "logs" / "verify.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", action="append", default=[], help="check this host")
    p.add_argument("--all-hosts", action="store_true", help="check every host")
    p.add_argument("--hub", action="store_true", help="this PC holds every host's files")
    p.add_argument("--include-optional", action="store_true", help="alternates too")
    p.add_argument("--quick", action="store_true", help="remote: size only, no hashing")
    p.add_argument("--rehash", action="store_true", help="local: ignore the hash cache")
    p.add_argument("--manifest", type=Path, default=manifest.MANIFEST_PATH)
    return p


def targets(m: manifest.Manifest, args: argparse.Namespace, here: str | None) -> list[str]:
    if args.all_hosts:
        return list(m.hosts)
    if args.host:
        unknown = [h for h in args.host if h not in m.hosts]
        if unknown:
            raise manifest.ManifestError(f"unknown host(s): {', '.join(unknown)}")
        return list(args.host)
    if here is None:
        raise manifest.ManifestError(
            f"this PC ({socket.gethostname()}) is not in the manifest; pass --host"
        )
    return [here]


def collect(
    m: manifest.Manifest, args: argparse.Namespace, here: str | None
) -> list[tuple[str, Check]]:
    rows: list[tuple[str, Check]] = []
    root = manifest.store_root(m)
    if args.hub:
        arts = [a for a in m.artifacts if args.include_optional or not m.is_optional(a)]
        rows += [("hub", c) for c in verify.check_local(arts, root, args.rehash)]
        return rows
    for host in targets(m, args, here):
        arts = m.for_host(host, args.include_optional)
        if host == here:
            checks = verify.check_local(arts, root, args.rehash)
        else:
            checks = verify.check_remote(m, host, arts, args.quick)
        rows += [(host, c) for c in checks]
    return rows


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    try:
        m = manifest.load(args.manifest)
        here = manifest.this_host(m, socket.gethostname())
        rows = collect(m, args, here)
    except (manifest.ManifestError, OSError) as exc:
        LOG.write_text(json.dumps({"ok": False, "error": str(exc)}, indent=2), encoding="utf-8")
        print(f"verify: {exc}; see {LOG}", file=sys.stderr)
        return 2
    result = verify.summary(rows)
    LOG.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(verify.format_checks(rows))
    print(f"{'ok' if result['ok'] else 'PROBLEMS'}: {len(rows)} checked; see {LOG}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
