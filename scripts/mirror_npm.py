#!/usr/bin/env python3
"""Plan, and only with `--go` fetch, the tarball of every npm package the projects lock.

    python scripts/mirror_npm.py                       # dry run: tarballs and total size
    python scripts/mirror_npm.py --go --max-mbps 4 --window 01:00-07:00
    python scripts/mirror_npm.py --schedule 01:00 --max-mbps 4      # nightly, resumes

`supplies.toml` adds what no lockfile names: the packages OpenCode installs on first run.
The plan, and after `--go` the outcome, is in `logs/mirror-npm.json`.

Stdlib only: the dispatcher and the scheduler start it with the machine's Python.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import mirror, npm_mirror  # noqa: E402 - needs the repo root on sys.path first


def plan(ctx: mirror.Context) -> mirror.FilePlan:
    s = ctx.supplies
    packages, notes = npm_mirror.collect(ctx.projects, s.npm_os, s.npm_cpu)
    unanswered = npm_mirror.add_extra(packages, s.npm_extra, ctx.lookup)
    artifacts, unsized = npm_mirror.plan(packages.values(), s.hub, ctx.lookup)
    return mirror.file_plan(
        ctx, artifacts, unanswered + unsized, notes, npm_mirror.verify_downloads
    )


MIRROR = mirror.Mirror("npm", Path(__file__).resolve(), __doc__.split("\n\n")[0], plan)

if __name__ == "__main__":
    sys.exit(mirror.main(MIRROR))
