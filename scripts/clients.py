#!/usr/bin/env python3
"""Render the client configs from models.toml, check them, or put them on the client PCs.

    python scripts/clients.py              # check: are the committed clients/ files current?
    python scripts/clients.py render       # rewrite clients/ from models.toml
    python scripts/clients.py install      # copy to <store>\\clients on each client PC, and to
                                           # each tool's own config path where none exists yet

Install never overwrites a config a tool already has: it reports it as kept, and the
offline one stays in `C:\\offline-ai\\clients` to switch to by hand. Claude Code is only
ever a profile: `claude --settings C:\\offline-ai\\clients\\claude-code\\settings.json`.
Results go to `logs/clients.json`.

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

from offline_ai import clients, manifest, remote  # noqa: E402 - needs the repo root on sys.path first

LOG = REPO_ROOT / "logs" / "clients.json"
CLIENTS_DIR = REPO_ROOT / "clients"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("action", nargs="?", default="check", choices=["check", "render", "install"])
    p.add_argument("--host", action="append", default=[], help="install: only this client")
    p.add_argument("--manifest", type=Path, default=manifest.MANIFEST_PATH)
    return p


def stale(rendered: dict[str, str], folder: Path) -> list[str]:
    """Paths under `folder` whose content differs from what models.toml renders."""
    out = []
    for rel, text in rendered.items():
        path = folder / rel
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            out.append(rel)
    return out


def write_all(rendered: dict[str, str], folder: Path) -> None:
    for rel, text in rendered.items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


def install_one(
    m: manifest.Manifest,
    host: str,
    here: str | None,
    rendered: dict[str, str],
    runner: remote.Runner = remote.run_cmd,
) -> dict[str, object]:
    store = clients.store_dir(m)
    if host == here:
        write_all(rendered, Path(store))
        return clients.place_local(clients.FILES, Path(store), Path.home())
    rt = remote.route(m, host, here)
    staging = LOG.parent / "clients-staging"
    write_all(rendered, staging)
    dirs = sorted({str(Path(store) / Path(rel).parent) for rel in rendered})
    mkdirs = ";".join(
        f"New-Item -ItemType Directory -Force -Path {remote.ps_quote(d)} | Out-Null" for d in dirs
    )
    remote.run_ps(rt, mkdirs + ";" + remote.emit("@{ok=$true}"), 60, runner)
    dest = store.replace("\\", "/")
    for rel in rendered:
        code, out = runner(rt.scp_argv(str(staging / rel), f"{dest}/{rel}"), 120)
        if code != 0:
            raise remote.RemoteError(f"scp {rel} to {host}: exit {code}: {out.strip()[-200:]}")
    result = remote.run_ps(rt, clients.place_script(m, clients.FILES), 60, runner)
    return result if isinstance(result, dict) else {"error": f"unexpected reply {result!r}"}


def write_log(payload: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def check(rendered: dict[str, str]) -> int:
    out_of_date = stale(rendered, CLIENTS_DIR)
    write_log({"action": "check", "ok": not out_of_date, "stale": out_of_date})
    if out_of_date:
        print(f"stale: {', '.join(out_of_date)}; run: python scripts/clients.py render")
        return 1
    print("clients/ is current")
    return 0


def install_all(
    m: manifest.Manifest, hosts: list[str], rendered: dict[str, str]
) -> list[dict[str, object]]:
    unknown = [h for h in hosts if h not in m.clients]
    if unknown:
        raise manifest.ManifestError(f"not a client in models.toml: {', '.join(unknown)}")
    here = manifest.this_host(m, socket.gethostname())
    results: list[dict[str, object]] = []
    for host in hosts or list(m.clients):
        try:
            out: object = install_one(m, host, here, rendered)
        except remote.RemoteError as exc:
            out = {"error": str(exc)}
        results.append({"host": host, "result": out})
    return results


def failed(results: list[dict[str, object]]) -> list[dict[str, object]]:
    return [r for r in results if not isinstance(r["result"], dict) or "error" in r["result"]]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        m = manifest.load(args.manifest)
        rendered = clients.render(m)
        if args.action == "check":
            return check(rendered)
        if args.action == "render":
            write_all(rendered, CLIENTS_DIR)
            write_log({"action": "render", "files": sorted(rendered)})
            print(f"rendered {len(rendered)} files into {CLIENTS_DIR}")
            return 0
        results = install_all(m, args.host, rendered)
    except (manifest.ManifestError, OSError) as exc:
        write_log({"action": args.action, "error": str(exc)})
        print(f"clients: {exc}; see {LOG}", file=sys.stderr)
        return 2
    bad = failed(results)
    write_log({"action": "install", "ok": not bad, "results": results})
    for r in results:
        print(f"{r['host']:16} {json.dumps(r['result'])}")
    print(f"{'ok' if not bad else 'PROBLEMS'}: install; see {LOG}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
