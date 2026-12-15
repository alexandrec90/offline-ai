#!/usr/bin/env python3
"""Plan, and only with `--go` fetch, the Windows installers `supplies.toml` lists.

    python scripts/mirror_installers.py                # dry run: sizes
    python scripts/mirror_installers.py --go --max-mbps 4 --window 01:00-07:00

They land in `C:\\offline-ai\\cache\\installers`. The plan, and after `--go` the outcome, is
in `logs/mirror-installers.json`.

Stdlib only: the dispatcher and the scheduler start it with the machine's Python.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import mirror  # noqa: E402 - needs the repo root on sys.path first


def plan(ctx: mirror.Context) -> mirror.FilePlan:
    return mirror.file_plan(ctx, ctx.supplies.of_kind("installer", ctx.args.include_optional))


MIRROR = mirror.Mirror("installers", Path(__file__).resolve(), __doc__.split("\n\n")[0], plan)

if __name__ == "__main__":
    sys.exit(mirror.main(MIRROR))
