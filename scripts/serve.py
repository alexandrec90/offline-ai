#!/usr/bin/env python3
"""Install llama.cpp and run each role's llama-server on its host, other PCs over SSH.

    python scripts/serve.py                    # plan: every role's host and command line
    python scripts/serve.py install            # unzip the cached llama.cpp on each serving host
    python scripts/serve.py register           # write launchers, firewall rules, tasks; start
    python scripts/serve.py wait --role main   # return once its model has loaded, or say why not
    python scripts/serve.py status             # task state and whether the port listens
    python scripts/serve.py stop --role main   # also: start, remove

`register` and `start` return before the model has loaded, which takes minutes; `wait` is
the one call that ends when it has. An agent runs it in the background. `start` refuses a
role whose PC has less memory free than its `min_free_gb`. `--role` and
`--host` narrow any action. On this PC nothing goes over SSH: `start`, `stop` and `status`
of a role with `autostart = false` need no administrator, and the rest shows the Windows
administrator prompt. Nothing here downloads anything:
install reads the zips `scripts/distribute.py` put in each store. Results go to
`logs/serve.json`, overwritten each run.

Stdlib only: the dispatcher and the scheduler start it with the machine's Python.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import (  # noqa: E402 - needs the repo root on sys.path first
    clients,
    healthcheck,
    manifest,
    remote,
    serve,
)

LOG = REPO_ROOT / "logs" / "serve.json"
TIMEOUTS = {"install": 900.0, "register": 180.0}
DEFAULT_TIMEOUT = 120.0
WAIT = "wait"
WAIT_LIMIT = 15 * 60.0  # for all the roles together; main's 15 GB took over three minutes
WAIT_EVERY = 5.0
LOADS_AFTER = ("register", "start")  # actions that return while the model still loads


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "action",
        nargs="?",
        default="plan",
        choices=["plan", "install", "register", WAIT, *serve.ACTIONS],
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
    jobs: list[tuple[str, str, bool, str]] = []  # (label, host, needs an admin, script)
    if action == "install":
        for host in dict.fromkeys(r.host for r in roles):
            jobs.append((host, host, True, serve.install_script(m, host)))
    else:
        for r in roles:
            script = (
                serve.register_script(m, r)
                if action == "register"
                else serve.control_script(m, r, action)
            )
            jobs.append((r.name, r.host, serve.needs_admin(r, action), script))
    results: list[dict[str, object]] = []
    for label, host, admin, script in jobs:
        try:
            out = remote.run_ps(remote.route(m, host, here, admin), script, timeout, runner)
        except remote.RemoteError as exc:
            out = {"error": str(exc)}
        results.append({"target": label, "host": host, "result": out})
    return results


def is_ready(m: manifest.Manifest, role: manifest.Role, http_call: healthcheck.Http) -> bool:
    """The role's llama-server says its model is loaded. Asks its port only, never SSH."""
    try:
        reply = http_call(f"{clients.role_url(m, role.name)}/health", None, healthcheck.QUICK)
    except OSError:
        return False
    return reply.status == 200 and healthcheck.is_llama_health(reply.body)


def wait_ready(
    m: manifest.Manifest,
    roles: list[manifest.Role],
    here: str | None,
    http_call: healthcheck.Http = healthcheck.request,
    runner: remote.Runner = remote.run_cmd,
) -> list[dict[str, object]]:
    """One result per role, once its model answers or `WAIT_LIMIT` is up. A role whose
    files are not on its PC fails at once: no wait brings them."""
    deadline = time.monotonic() + WAIT_LIMIT
    results: list[dict[str, object]] = []
    for role in roles:
        found = healthcheck.check_role(m, role, here, http_call, runner)
        if found.state in (healthcheck.FAIL, healthcheck.OFF):  # OFF: perhaps just started
            while not (ready := is_ready(m, role, http_call)) and time.monotonic() < deadline:
                time.sleep(WAIT_EVERY)
            if ready:
                found = healthcheck.Result(found.name, healthcheck.OK)
            else:
                found = healthcheck.check_role(m, role, here, http_call, runner)
        ok = found.state == healthcheck.OK
        out = {"ready": True} if ok else {"error": f"{found.state}: {found.detail}"}
        results.append({"target": role.name, "host": role.host, "result": out})
    return results


def wait_hint(action: str, roles: list[str], hosts: list[str]) -> str:
    """The line telling whoever ran `action` what waits for the model; "" when none loads."""
    if action not in LOADS_AFTER:
        return ""
    flags = [f"--role {r}" for r in roles] + [f"--host {h}" for h in hosts]
    command = " ".join(["python scripts/serve.py", WAIT, *flags])
    return f"the model is still loading; this returns once it answers: {command}"


def failed(results: list[dict[str, object]]) -> list[dict[str, object]]:
    return [r for r in results if not isinstance(r["result"], dict) or "error" in r["result"]]


def loading(results: list[dict[str, object]]) -> bool:
    """Whether the action left any server starting: `register` leaves an off one off."""
    return any(
        not isinstance(r["result"], dict) or r["result"].get("started", True) for r in results
    )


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
                "\nplan only. Actions: install, register, wait, start, stop, status, remove. "
                f"See {LOG}"
            )
            return 0
        if args.action == WAIT:
            results = wait_ready(m, roles, here)
        else:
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
    if not bad and loading(results) and (hint := wait_hint(args.action, args.role, args.host)):
        print(hint)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
