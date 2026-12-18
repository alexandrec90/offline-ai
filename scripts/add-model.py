#!/usr/bin/env python3
"""Add a Hugging Face GGUF to models.toml: the entry, a fit estimate per host, the fetch.

Reads only metadata from the Hub (the commit a revision points at, the file's size and
LFS sha256, the card's license), never the weights. Dry run by default: it prints the
`[[artifact]]` entry and the fit table, and writes `logs/add-model.json`.

    python scripts/add-model.py unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF --quant UD-Q4_K_XL
    python scripts/add-model.py <repo> --file <name>.gguf --host laptop --ctx 16384
    python scripts/add-model.py https://huggingface.co/<repo>/resolve/main/<name>.gguf
    python scripts/add-model.py <repo> --quant Q4_K_M --args="--temp 0.7 --top-p 0.8" --write
    python scripts/add-model.py <repo> --quant Q4_K_M --role fallback --write --queue

`--write` appends the entry to models.toml as text, comments kept; `--role` also points
that role's `model =` line at it, which makes it required. The scheduled
`scripts/fetch.py` then downloads it; `--queue` adds a `.devkit-queue` task that does.

Stdlib only: the dispatcher starts it with the machine's Python.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
import urllib.error
from dataclasses import asdict, dataclass, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from offline_ai import add_model, manifest  # noqa: E402 - needs the repo root on sys.path first

LOG = REPO_ROOT / "logs" / "add-model.json"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("source", help="a repo id (owner/name) or a full https resolve URL")
    p.add_argument("--file", default="", help="the GGUF's file name or path in the repo")
    p.add_argument("--quant", default="", help="the quant, e.g. UD-Q4_K_XL or Q4_K_M")
    p.add_argument("--revision", default="main", help="branch, tag or commit to pin")
    p.add_argument("--id", default="", help="artifact id (default: from the file name)")
    p.add_argument("--model", default="", help="model name (default: from the file name)")
    p.add_argument("--license", default="", help="license (default: the repo card's)")
    p.add_argument("--host", action="append", default=[], help="a host alias to store it on")
    p.add_argument("--role", default="", help="point this role's model at the new entry")
    p.add_argument("--ctx", type=int, default=0, help="context window (default 32768, capped)")
    p.add_argument("--gpu-layers", default="", help="auto, all or a count")
    p.add_argument("--n-cpu-moe", type=int, default=0, help="MoE layers kept in RAM")
    p.add_argument("--chat-template", default="", help="a llama.cpp built-in template name")
    p.add_argument("--args", default="", help='the model\'s flags, e.g. --args="--temp 0.7"')
    p.add_argument(
        "--kv-kib-per-token",
        type=float,
        default=add_model.DEFAULT_KV_KIB_PER_TOKEN,
        help="KV cache size a token, for the fit estimate",
    )
    p.add_argument("--write", action="store_true", help="append the entry to models.toml")
    p.add_argument("--queue", action="store_true", help="queue its download as a task")
    p.add_argument("--manifest", type=Path, default=manifest.MANIFEST_PATH)
    return p


@dataclass(frozen=True)
class Plan:
    entry: add_model.Entry
    fits: list[add_model.Fit]
    new_text: str
    sha: str


def write_log(payload: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_settings(args: argparse.Namespace) -> add_model.RunSettings:
    return add_model.RunSettings(
        ctx=args.ctx,
        gpu_layers=args.gpu_layers,
        n_cpu_moe=args.n_cpu_moe,
        chat_template=args.chat_template,
        args=add_model.split_args(args.args),
    )


def role_host(data: dict, role: str) -> str:
    """The host `role` runs on; refuses an unknown role or another app's server."""
    table = data.get("roles", {}).get(role)
    if not isinstance(table, dict):
        raise add_model.AddModelError(f"models.toml has no role {role!r}")
    if table.get("engine") == manifest.EXTERNAL:
        raise add_model.AddModelError(f"roles.{role} is an external engine's: it serves no GGUF")
    return str(table.get("host", ""))


def choose_hosts(args: argparse.Namespace, data: dict, fits: list[add_model.Fit]) -> list[str]:
    hosts = list(args.host) or add_model.suggested_hosts(fits)
    if unknown := [h for h in hosts if h not in data.get("hosts", {})]:
        raise add_model.AddModelError(
            f"unknown host {unknown[0]!r}; known: {', '.join(data['hosts'])}"
        )
    if args.role and (host := role_host(data, args.role)) not in hosts:
        hosts.append(host)
    if not hosts:
        raise add_model.AddModelError("it fits no host with room to spare: name one with --host")
    return hosts


def plan(args: argparse.Namespace, opener: add_model.Opener) -> Plan:
    source = add_model.parse_source(args.source, args.file, args.quant, args.revision)
    rev, files = add_model.pin(source, opener)
    chosen = add_model.choose_file(files, source)
    text = args.manifest.read_text(encoding="utf-8")
    data = tomllib.loads(text)
    entry = add_model.build_entry(
        source,
        rev,
        chosen,
        (),
        id=args.id,
        model=args.model,
        license=args.license,
        optional=not args.role,
        run=run_settings(args),
    )
    fits = add_model.fit_table(data.get("hosts", {}), entry, args.kv_kib_per_token)
    entry = replace(entry, hosts=tuple(choose_hosts(args, data, fits)))
    new_text = add_model.edit_manifest(text, entry, args.role)
    with manifest.EXAMPLE_PATH.open("rb") as fh:
        add_model.validate(new_text, tomllib.load(fh))
    return Plan(entry, fits, new_text, rev.sha)


def report(p: Plan, args: argparse.Namespace, queued: Path | None) -> None:
    print(add_model.entry_text(p.entry))
    print(add_model.format_fits(p.fits, p.entry.hosts))
    print(f"\nKV cache estimate: {args.kv_kib_per_token:g} KiB a token, ctx {p.entry.run.ctx}")
    if args.write:
        state = "required (role " + args.role + ")" if args.role else "optional"
        print(f"\nwritten to {args.manifest} as {state}; the scheduled fetch picks it up")
    else:
        print("\ndry run: models.toml unchanged. Add --write to append the entry.")
    print(f"download now: {add_model.fetch_command(p.entry.id, go=True)}")
    print(f"plan it:      {add_model.fetch_command(p.entry.id)}")
    if queued:
        print(f"queued:       {queued}")
    elif args.write:
        print("or add --queue to leave the download to the task queue")
    print(f"see {LOG}")


def apply(p: Plan, args: argparse.Namespace) -> Path | None:
    """Write models.toml and the queue task when asked; the queue path, if one was written."""
    if args.write:
        args.manifest.write_text(p.new_text, encoding="utf-8")
    if not args.queue:
        return None
    path = add_model.queue_path(args.manifest.resolve().parent, p.entry.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(add_model.queue_text(p.entry), encoding="utf-8")
    return path


def main(argv: list[str] | None = None, opener: add_model.Opener = add_model.open_json) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.queue and not args.write:
            raise add_model.AddModelError("--queue needs --write: fetch.py reads models.toml")
        p = plan(args, opener)
        queued = apply(p, args)
    except (
        add_model.AddModelError,
        OSError,
        urllib.error.URLError,
        tomllib.TOMLDecodeError,
    ) as exc:
        write_log({"action": "error", "source": args.source, "error": str(exc)})
        print(f"add-model: {exc}; see {LOG}", file=sys.stderr)
        return 2
    write_log(
        {
            "action": "write" if args.write else "plan",
            "source": args.source,
            "revision": p.sha,
            "entry": asdict(p.entry),
            "entry_text": add_model.entry_text(p.entry),
            "fits": [asdict(f) for f in p.fits],
            "fetch": add_model.fetch_command(p.entry.id, go=True),
            "queued": str(queued) if queued else "",
        }
    )
    report(p, args, queued)
    return 0


if __name__ == "__main__":
    sys.exit(main())
