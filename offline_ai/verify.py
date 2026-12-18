"""Check that every host holds its artifacts, whole and with the pinned sha256.

This PC is checked directly (with the hash cache). Another PC is checked over the SSH
mesh with a PowerShell script (`offline_ai.remote`), so it needs no Python and no
checkout of this repo: the CPU desktop's `python` is the Microsoft Store stub, for one.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from offline_ai import integrity, remote
from offline_ai.integrity import BAD_HASH, MISSING, OK, PARTIAL, UNPINNED, WRONG_SIZE, Check
from offline_ai.manifest import Artifact, Manifest, remote_path

UNREACHABLE = "unreachable"
SSH_TIMEOUT = 15 * 60  # hashing ~20 GB over a slow disk


def check_local(artifacts: Sequence[Artifact], root: Path, rehash: bool = False) -> list[Check]:
    cache = integrity.load_cache(root)
    results = [integrity.check(a, root, cache, rehash) for a in artifacts]
    if root.exists():
        integrity.save_cache(root, cache)
    return results


def remote_script(paths: Sequence[str], quick: bool) -> str:
    """PowerShell emitting path -> {size, sha256, part} for each path."""
    listed = ",".join(remote.ps_quote(p) for p in paths)
    hash_line = (
        ""
        if quick
        else "$e.sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $p).Hash.ToLower();"
    )
    return (
        "$out=@{};"
        f"foreach ($p in @({listed})) {{"
        "$e=@{size=-1;sha256='';part=-1};"
        "if (Test-Path -LiteralPath $p) { $e.size=(Get-Item -LiteralPath $p).Length;"
        f"{hash_line}"
        "} elseif (Test-Path -LiteralPath ($p + '.part')) {"
        " $e.part=(Get-Item -LiteralPath ($p + '.part')).Length };"
        "$out[$p]=$e };" + remote.emit("$out")
    )


def as_int(value: object, default: int = -1) -> int:
    """A JSON number from the remote side, or `default` for anything else."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int | float):
        return int(value)
    return default


def judge_remote(art: Artifact, path: str, entry: object, quick: bool) -> Check:
    def result(state: str, have: int, detail: str = "") -> Check:
        return Check(art.id, path, state, have, art.size, detail)

    entry = entry if isinstance(entry, dict) else {}
    size = as_int(entry.get("size"))
    if size < 0:
        part = as_int(entry.get("part"))
        return result(PARTIAL, part) if part >= 0 else result(MISSING, 0)
    if size != art.size:
        return result(WRONG_SIZE, size, f"{size} bytes, manifest says {art.size}")
    if quick or not art.sha256:
        return result(UNPINNED if not art.sha256 else OK, size, "size only" if quick else "")
    sha = str(entry.get("sha256", ""))
    if sha != art.sha256:
        return result(BAD_HASH, size, f"sha256 {sha}")
    return result(OK, size)


def check_remote(
    manifest: Manifest,
    host: str,
    artifacts: Sequence[Artifact],
    quick: bool = False,
    runner: remote.Runner = remote.run_cmd,
) -> list[Check]:
    if not artifacts:
        return []
    rt = remote.Route(manifest.hosts[host].ssh or host)
    paths = [remote_path(manifest, a) for a in artifacts]
    try:
        data = remote.run_ps(rt, remote_script(paths, quick), SSH_TIMEOUT, runner)
    except remote.RemoteError as exc:
        return [
            Check(a.id, p, UNREACHABLE, 0, a.size, str(exc))
            for a, p in zip(artifacts, paths, strict=True)
        ]
    found = data if isinstance(data, dict) else {}
    return [judge_remote(a, p, found.get(p), quick) for a, p in zip(artifacts, paths, strict=True)]


def format_checks(rows: Sequence[tuple[str, Check]]) -> str:
    table = [("host", "artifact", "state", "detail")]
    table += [(h, c.artifact_id, c.state, c.detail) for h, c in rows]
    widths = [max(len(r[i]) for r in table) for i in range(3)]
    return "\n".join(
        "  ".join(cell.ljust(w) for cell, w in zip(r[:3], widths, strict=True)) + "  " + r[3]
        for r in table
    )


def summary(rows: Sequence[tuple[str, Check]]) -> dict[str, object]:
    bad = [(h, c) for h, c in rows if not c.good]
    return {
        "ok": not bad,
        "checked": len(rows),
        "problems": [
            {
                "host": h,
                "artifact": c.artifact_id,
                "state": c.state,
                "path": c.path,
                "detail": c.detail,
            }
            for h, c in bad
        ],
        "all": [
            {"host": h, "artifact": c.artifact_id, "state": c.state, "have": c.have_bytes}
            for h, c in rows
        ],
    }
