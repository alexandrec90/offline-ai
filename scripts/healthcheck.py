#!/usr/bin/env python3
"""Check that every installed piece works, with or without the internet.

    python scripts/healthcheck.py

Run it on a client PC, best on the hub, where the mirrors are. One line per check, each
`ok`, `fail` or `not-yet-installed`:

- every llama-server answers `/health`; the chat ones answer a one-line prompt through
  `/v1/chat/completions` and `/v1/messages`;
- this PC's router answers `/router/status` and passes a prompt on;
- each config in `clients/` parses and points at something that answers;
- the pip, npm and git mirrors each install or clone one small thing, in a temporary
  folder, from the mirror alone.

Exit 0 when nothing installed fails, 1 when something does. `not-yet-installed` (weights
or mirrors never fetched) is not a failure. The full result goes to
`logs/healthcheck.json`, overwritten each run, failures included.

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

from offline_ai import healthcheck, manifest, mirror_check, router_deploy  # noqa: E402 - needs the repo root on sys.path first

LOG = REPO_ROOT / "logs" / "healthcheck.json"
CLIENTS_DIR = REPO_ROOT / "clients"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--manifest", type=Path, default=manifest.MANIFEST_PATH)
    return p


def collect(m: manifest.Manifest, here: str | None) -> list[healthcheck.Result]:
    """Every check in order: later ones read what the earlier ones found."""
    results, states = healthcheck.check_servers(m, here)
    run_dir = Path(router_deploy.run_dir(m))
    router = healthcheck.guarded(
        "router /router/status", lambda: healthcheck.check_router(m, run_dir)
    )
    results.append(router)
    if router.state == healthcheck.OK:
        results.append(
            healthcheck.guarded(
                f"router {healthcheck.CHAT_PATH}", lambda: healthcheck.check_routing(m, states)
            )
        )
    known = healthcheck.endpoints(m, states, router.state)
    results += healthcheck.check_clients(CLIENTS_DIR, known)
    return results + mirror_check.check_mirrors(manifest.store_root(m))


def write_log(payload: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        m = manifest.load(args.manifest)
        results = collect(m, manifest.this_host(m, socket.gethostname()))
    except (manifest.ManifestError, OSError) as exc:
        write_log({"ok": False, "error": str(exc)})
        print(f"healthcheck: {exc}; see {LOG}", file=sys.stderr)
        return 2
    result = healthcheck.summary(results)
    write_log(result)
    for r in results:
        print(healthcheck.format_result(r))
    tally = ", ".join(f"{n} {state}" for state, n in result["counts"].items())
    print(f"{'ok' if result['ok'] else 'PROBLEMS'}: {tally}; see {LOG}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
