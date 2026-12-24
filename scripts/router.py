#!/usr/bin/env python3
"""Deploy, check or run the local failover router on the client PCs.

    python scripts/router.py              # plan: each endpoint's chain, and the clients
    python scripts/router.py install      # copy router.py + router.json, register the logon task
    python scripts/router.py status       # ask each client's router which backends are up

`--host` narrows install and status. Results go to `logs/router.json`. To run the
router in a terminal while debugging: `python offline_ai/router.py --config <json>`.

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

from offline_ai import manifest, remote, router_deploy  # noqa: E402 - needs the repo root on sys.path first

LOG = REPO_ROOT / "logs" / "router.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("action", nargs="?", default="plan", choices=["plan", "install", "status"])
    p.add_argument("--host", action="append", default=[], help="only this client")
    p.add_argument("--manifest", type=Path, default=manifest.MANIFEST_PATH)
    return p


def plan_lines(config: dict) -> list[str]:
    """Each endpoint's URL and its chain, a cloud backend with the variable its key is in."""
    base = f"http://{config['listen']}:{config['port']}"
    lines = []
    for name, chain in config["endpoints"].items():
        default = "  (also the default)" if name == config.get("default") else ""
        lines.append(f"  {base}/{name}{default}")
        for b in chain:
            where = {
                "local": b["url"],
                "placeholder": "answered by the router: no model",
            }.get(b["provider"]) or f"{b['url']}  key ${b['key_env']}"
            lines.append(f"    -> {b['name']:12} {b['provider']:10} {where}")
    return lines


def pick_clients(m: manifest.Manifest, requested: list[str]) -> list[str]:
    unknown = [h for h in requested if h not in m.clients]
    if unknown:
        raise manifest.ManifestError(f"not a client in models.toml: {', '.join(unknown)}")
    return requested or list(m.clients)


def install_one(
    m: manifest.Manifest, host: str, here: str | None, runner: remote.Runner = remote.run_cmd
) -> dict[str, object]:
    folder = router_deploy.run_dir(m)
    if host == here:
        router_deploy.copy_local(m, Path(folder))
    else:
        rt = remote.route(m, host, here)
        remote.run_ps(rt, router_deploy.mkdir_script(folder), 60, runner)
        config = LOG.parent / "router.config.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps(router_deploy.router_config(m), indent=2), encoding="utf-8")
        dest = folder.replace("\\", "/")
        for local, name in ((router_deploy.ROUTER_SOURCE, "router.py"), (config, "router.json")):
            code, out = runner(rt.scp_argv(str(local), f"{dest}/{name}"), 120)
            if code != 0:
                raise remote.RemoteError(f"scp {name} to {host}: exit {code}: {out.strip()[-200:]}")
    # Registering a logon task needs an administrator; asking the router anything does not.
    result = remote.run_ps(
        remote.route(m, host, here, admin=True), router_deploy.register_script(m), 120, runner
    )
    return result if isinstance(result, dict) else {"error": f"unexpected reply {result!r}"}


def act(
    m: manifest.Manifest,
    action: str,
    hosts: list[str],
    here: str | None,
    runner: remote.Runner = remote.run_cmd,
) -> list[dict[str, object]]:
    results = []
    for host in hosts:
        try:
            if action == "install":
                out: object = install_one(m, host, here, runner)
            else:
                out = remote.run_ps(
                    remote.route(m, host, here), router_deploy.status_script(m), 60, runner
                )
        except remote.RemoteError as exc:
            out = {"error": str(exc)}
        results.append({"host": host, "result": out})
    return results


def failed(results: list[dict[str, object]]) -> list[dict[str, object]]:
    bad = []
    for r in results:
        out = r["result"]
        if not isinstance(out, dict) or "error" in out or out.get("running") is False:
            bad.append(r)
    return bad


def write_log(payload: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        m = manifest.load(args.manifest)
        hosts = pick_clients(m, args.host)
        config = router_deploy.router_config(m)
        if args.action == "plan":
            write_log({"action": "plan", "config": config, "clients": hosts})
            print(f"router on {router_deploy.router_url(m)} for: {', '.join(hosts)}")
            for line in plan_lines(config):
                print(line)
            print(f"\nplan only. Actions: install, status. See {LOG}")
            return 0
        results = act(m, args.action, hosts, manifest.this_host(m, socket.gethostname()))
    except (manifest.ManifestError, remote.RemoteError, OSError) as exc:
        write_log({"action": args.action, "error": str(exc)})
        print(f"router: {exc}; see {LOG}", file=sys.stderr)
        return 2
    bad = failed(results)
    write_log({"action": args.action, "ok": not bad, "results": results})
    for r in results:
        print(f"{r['host']:16} {json.dumps(r['result'])}")
    print(f"{'ok' if not bad else 'PROBLEMS'}: {args.action}; see {LOG}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
