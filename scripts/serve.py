#!/usr/bin/env python3
"""Install llama.cpp and run each role's llama-server on its host, all over SSH.

    python scripts/serve.py                    # plan: every role's host and command line
    python scripts/serve.py install            # unzip the cached llama.cpp on each serving host
    python scripts/serve.py register           # write launchers, firewall rules, SYSTEM tasks; start
    python scripts/serve.py status             # task state and whether the port listens
    python scripts/serve.py stop --role main   # also: start, remove

`--role` and `--host` narrow any action. This PC is reached through its `admin_hop`
(an SSH login is the only admin token it gets). Nothing here downloads anything:
install reads the zips `scripts/distribute.py` put in each store. Results go to
`logs/serve.json`, overwritten each run.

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

from offline_ai import manifest, remote, serve  # noqa: E402 - needs the repo root on sys.path first

LOG = REPO_ROOT / "logs" / "serve.json"
TIMEOUTS = {"install": 900.0, "register": 180.0}
DEFAULT_TIMEOUT = 120.0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "action",
        nargs="?",
        default="plan",
        choices=["plan", "install", "register", *serve.ACTIONS],
    )
    p.add_argument("--role", action="append", default=[], help="only this role")
    p.add_argument("--host", action="append", default=[], help="only roles on this host")
    p.add_argument("--manifest", type=Path, default=manifest.MANIFEST_PATH)
    return p


def pick_roles(m: manifest.Manifest, roles: list[str], hosts: list[str]) -> list[manifest.Role]:
    unknown = [r for r in roles if r not in m.roles] + [h for h in hosts if h not in m.hosts]
    if unknown:
        raise manifest.ManifestError(f"unknown role or host: {', '.join(unknown)}")
    if external := [r for r in roles if not serve.launched(m.roles[r])]:
        raise manifest.ManifestError(
            f"run by their own app, not by serve.py: {', '.join(external)}"
        )
    return [
        r
        for r in m.roles.values()
        if serve.launched(r) and (not roles or r.name in roles) and (not hosts or r.host in hosts)
    ]


def plan_rows(m: manifest.Manifest, roles: list[manifest.Role]) -> list[dict[str, str]]:
    return [
        {
            "role": r.name,
            "host": r.host,
            "url": f"http://{m.hosts[r.host].tailscale_ip}:{r.port}",
            "command": serve.server_exe(m, r.host)
            + " "
            + serve.command_line(serve.server_args(m, r)),
        }
        for r in roles
    ]


def act(
    m: manifest.Manifest,
    action: str,
    roles: list[manifest.Role],
    here: str | None,
    runner: remote.Runner = remote.run_cmd,
) -> list[dict[str, object]]:
    """Run `action` remotely; one result per host (install) or per role (the rest)."""
    timeout = TIMEOUTS.get(action, DEFAULT_TIMEOUT)
    jobs: list[tuple[str, str, str]] = []  # (label, host, script)
    if action == "install":
        for host in dict.fromkeys(r.host for r in roles):
            jobs.append((host, host, serve.install_script(m, host)))
    else:
        for r in roles:
            script = (
                serve.register_script(m, r)
                if action == "register"
                else serve.control_script(r, action)
            )
            jobs.append((r.name, r.host, script))
    results: list[dict[str, object]] = []
    for label, host, script in jobs:
        try:
            out = remote.run_ps(remote.route(m, host, here), script, timeout, runner)
        except remote.RemoteError as exc:
            out = {"error": str(exc)}
        results.append({"target": label, "host": host, "result": out})
    return results


def failed(results: list[dict[str, object]]) -> list[dict[str, object]]:
    return [r for r in results if not isinstance(r["result"], dict) or "error" in r["result"]]


def write_log(payload: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        m = manifest.load(args.manifest)
        roles = pick_roles(m, args.role, args.host)
        here = manifest.this_host(m, socket.gethostname())
        if args.action == "plan":
            rows = plan_rows(m, roles)
            write_log({"action": "plan", "roles": rows})
            for row in rows:
                print(f"{row['role']:13} {row['host']:16} {row['url']}\n    {row['command']}")
            print(
                f"\nplan only. Actions: install, register, start, stop, status, remove. See {LOG}"
            )
            return 0
        results = act(m, args.action, roles, here)
    except (manifest.ManifestError, remote.RemoteError, ValueError, OSError) as exc:
        write_log({"action": args.action, "error": str(exc)})
        print(f"serve: {exc}; see {LOG}", file=sys.stderr)
        return 2
    bad = failed(results)
    write_log({"action": args.action, "ok": not bad, "results": results})
    for r in results:
        print(f"{r['target']:16} {r['host']:16} {json.dumps(r['result'])}")
    print(f"{'ok' if not bad else 'PROBLEMS'}: {args.action}; see {LOG}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
