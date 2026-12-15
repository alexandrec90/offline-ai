#!/usr/bin/env python3
"""Plan, and only with `--go` make, a bare mirror of every repository on every PC.

    python scripts/mirror_git.py                       # dry run: source, size, who is behind
    python scripts/mirror_git.py --go --window 01:00-07:00
    python scripts/mirror_git.py --schedule 01:00      # nightly refresh

The repositories are those of the GitHub owner of this checkout's origin, listed with `gh`
(metadata only). One already cloned in the projects folder is read from disk; the rest
come from GitHub; the other PCs are filled over the LAN. `--max-mbps` does not apply: git
has no rate cap. The plan, and after `--go` the outcome, is in `logs/mirror-git.json`,
with the `git remote` commands that make each checkout fall back to its mirror.

Stdlib only: the dispatcher and the scheduler start it with the machine's Python.
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import (  # noqa: E402 - needs the repo root on sys.path first
    git_mirror,
    manifest,
    mirror,
    remote,
)


def plan(ctx: mirror.Context) -> git_mirror.GitPlan:
    here = manifest.this_host(ctx.manifest, socket.gethostname())
    return git_mirror.build(ctx, REPO_ROOT, here, remote.run_cmd)


MIRROR = mirror.Mirror("git", Path(__file__).resolve(), __doc__.split("\n\n")[0], plan)

if __name__ == "__main__":
    sys.exit(mirror.main(MIRROR))
