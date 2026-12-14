"""Fill each PC's store from the hub (this PC) over the LAN: never from the internet.

For every other host: ask it, over SSH, which of its artifacts it holds at the right
size; send what is missing with `scp` into `<file>.part`; hash the `.part` *there*; and
only on a sha256 match rename it into place. A host that is short of disk is skipped
before a byte is sent.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from offline_ai import integrity, remote, verify
from offline_ai.integrity import Check
from offline_ai.manifest import Artifact, Manifest, local_path, remote_path

SEND = "send"
HAVE = "have"
HUB_MISSING = "hub-missing"
UNREACHABLE = verify.UNREACHABLE

SENT = "sent"
FAILED = "failed"
SKIPPED = "skipped"

DISK_MARGIN = 2 * 1000**3
LAN_BYTES_PER_SECOND = 20 * 1000**2  # floor for the timeout: Wi-Fi at its worst


@dataclass(frozen=True)
class Transfer:
    host: str
    artifact: Artifact
    remote: Check
    hub: Check

    @property
    def action(self) -> str:
        if self.remote.state == UNREACHABLE:
            return UNREACHABLE
        if self.remote.good:
            return HAVE
        if not self.hub.good:
            return HUB_MISSING
        return SEND


@dataclass(frozen=True)
class Result:
    host: str
    artifact_id: str
    state: str
    detail: str = ""


def plan(
    manifest: Manifest,
    hosts: Sequence[str],
    root: Path,
    include_optional: bool = False,
    runner: remote.Runner = remote.run_cmd,
) -> list[Transfer]:
    """What each of `hosts` lacks (by size), against what the hub holds (by hash)."""
    cache = integrity.load_cache(root)
    transfers: list[Transfer] = []
    for host in hosts:
        arts = manifest.for_host(host, include_optional)
        remote_checks = verify.check_remote(manifest, host, arts, quick=True, runner=runner)
        for art, rc in zip(arts, remote_checks, strict=True):
            transfers.append(Transfer(host, art, rc, integrity.check(art, root, cache)))
    if root.exists():
        integrity.save_cache(root, cache)
    return transfers


def to_scp_path(windows_path: str) -> str:
    """`C:\\offline-ai\\x` -> `C:/offline-ai/x`, which Windows OpenSSH's scp accepts."""
    return PureWindowsPath(windows_path).as_posix()


def prepare_script(path: str, size: int) -> str:
    """Make the folder, drop a stale `.part`, and report free space on that drive."""
    q = remote.ps_quote(path)
    return (
        f"$p={q};$d=Split-Path -Parent $p;"
        "New-Item -ItemType Directory -Force -Path $d | Out-Null;"
        "Remove-Item -LiteralPath ($p + '.part') -Force -ErrorAction SilentlyContinue;"
        "$free=(Get-PSDrive -Name $p.Substring(0,1)).Free;" + remote.emit("@{free=$free}")
    )


def finish_script(path: str, sha256: str) -> str:
    """Hash the `.part` on the host; rename it into place only if it matches."""
    q = remote.ps_quote(path)
    want = remote.ps_quote(sha256)
    return (
        f"$p={q};$t=$p + '.part';"
        "$h=(Get-FileHash -Algorithm SHA256 -LiteralPath $t).Hash.ToLower();"
        f"if (-not {want} -or $h -eq {want}) {{ Move-Item -LiteralPath $t -Destination $p -Force; $ok=$true }}"
        " else { Remove-Item -LiteralPath $t -Force; $ok=$false };"
        + remote.emit("@{ok=$ok;sha256=$h}")
    )


def send(
    t: Transfer,
    manifest: Manifest,
    root: Path,
    runner: remote.Runner = remote.run_cmd,
) -> Result:
    """Copy one artifact to one host and prove it arrived intact."""
    art = t.artifact
    rt = remote.Route(manifest.hosts[t.host].ssh or t.host)
    dest = remote_path(manifest, art)
    try:
        info = remote.run_ps(rt, prepare_script(dest, art.size), 120, runner)
        free = verify.as_int(info.get("free") if isinstance(info, dict) else None)
        if 0 <= free < art.size + DISK_MARGIN:
            return Result(t.host, art.id, SKIPPED, f"only {free // 1000**3} GB free")
        timeout = 300 + art.size / LAN_BYTES_PER_SECOND
        code, out = runner(
            rt.scp_argv(str(local_path(root, art)), to_scp_path(dest) + ".part"), timeout
        )
        if code != 0:
            return Result(t.host, art.id, FAILED, f"scp exit {code}: {out.strip()[-300:]}")
        done = remote.run_ps(rt, finish_script(dest, art.sha256), 1800, runner)
    except remote.RemoteError as exc:
        return Result(t.host, art.id, FAILED, str(exc))
    if not isinstance(done, dict) or not done.get("ok"):
        sha = done.get("sha256") if isinstance(done, dict) else done
        return Result(t.host, art.id, FAILED, f"arrived with sha256 {sha}; removed")
    return Result(t.host, art.id, SENT)


def format_plan(transfers: Sequence[Transfer]) -> str:
    rows = [("host", "artifact", "size", "there", "action")]
    rows += [
        (t.host, t.artifact.id, f"{t.artifact.size / 1e9:.2f} GB", t.remote.state, t.action)
        for t in transfers
    ]
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows)
