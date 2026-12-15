#!/usr/bin/env python3
"""Plan, and only with `--go` fetch, a wheelhouse of every package the projects pin.

    python scripts/mirror_pip.py                       # dry run: files, total size, gaps
    python scripts/mirror_pip.py --go --max-mbps 4 --window 01:00-07:00
    python scripts/mirror_pip.py --schedule 01:00 --max-mbps 4      # nightly, resumes

Use it with `pip install --index-url file:///C:/offline-ai/mirror/pip/simple <package>`.
The plan, and after `--go` the outcome, is in `logs/mirror-pip.json`.

Stdlib only: the dispatcher and the scheduler start it with the machine's Python.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import mirror, pip_mirror  # noqa: E402 - needs the repo root on sys.path first


def plan(ctx: mirror.Context) -> mirror.FilePlan:
    s = ctx.supplies
    wanted = pip_mirror.collect(ctx.projects, s.pip_extra)
    releases, unanswered = pip_mirror.resolve(wanted, ctx.lookup)
    artifacts, unsized, gaps = pip_mirror.plan(
        releases, s.python_minors, s.wheel_platform, s.hub, ctx.lookup
    )
    return mirror.file_plan(
        ctx, artifacts, unanswered + unsized, wanted.notes + gaps, pip_mirror.write_index
    )


MIRROR = mirror.Mirror("pip", Path(__file__).resolve(), __doc__.split("\n\n")[0], plan)

if __name__ == "__main__":
    sys.exit(mirror.main(MIRROR))
