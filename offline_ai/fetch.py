"""Download manifest artifacts: planned by default, resumable, polite to a thin link.

The home link is ~8 Mbps cellular with a data cap, so a download here:

- is a plan unless the caller passes `go` (`scripts/fetch.py --go`);
- resumes from `<file>.part` with an HTTP Range request, never restarting a 14 GB file;
- can be capped (`max_mbps`), confined to a time window (`01:00-07:00`), and pauses
  while a named game runs, since a download under D2R is lag;
- is promoted from `.part` to its name only once size and sha256 both match.
"""

from __future__ import annotations

import hashlib
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from datetime import time as dtime
from pathlib import Path
from typing import Any

from offline_ai.integrity import (
    BAD_HASH,
    PARTIAL,
    WRONG_SIZE,
    Check,
    check,
    part_path,
    remember_hash,
)
from offline_ai.manifest import Artifact, Manifest, local_path

CHUNK = 1024 * 1024
USER_AGENT = "offline-ai-fetch/1"
DEFAULT_YIELD_TO = ("D2R.exe",)
YIELD_POLL_SECONDS = 30.0

DONE = "done"
PAUSED = "paused"
YIELDED = "yielded"
FAILED = "failed"
SKIPPED = "skipped"


class FetchError(RuntimeError):
    pass


@dataclass(frozen=True)
class PlanItem:
    artifact: Artifact
    check: Check

    @property
    def need_bytes(self) -> int:
        if self.check.good:
            return 0
        if self.check.state == PARTIAL:
            return max(self.artifact.size - self.check.have_bytes, 0)
        return self.artifact.size


@dataclass(frozen=True)
class Outcome:
    artifact_id: str
    state: str
    bytes_done: int
    detail: str = ""


def select(
    manifest: Manifest,
    hosts: Sequence[str],
    ids: Sequence[str] = (),
    include_optional: bool = False,
) -> list[Artifact]:
    """Artifacts any of `hosts` must hold, each once, narrowed to `ids` when given."""
    unknown = [i for i in ids if i not in {a.id for a in manifest.artifacts}]
    if unknown:
        raise FetchError(f"unknown artifact id(s): {', '.join(unknown)}")
    chosen: list[Artifact] = []
    for art in manifest.artifacts:
        if ids:
            wanted = art.id in ids
        else:
            on_host = any(h in art.hosts for h in hosts)
            wanted = on_host and (include_optional or not manifest.is_optional(art))
        if wanted and art not in chosen:
            chosen.append(art)
    return chosen


def plan(artifacts: Iterable[Artifact], root: Path, cache: dict | None = None) -> list[PlanItem]:
    return [PlanItem(a, check(a, root, cache)) for a in artifacts]


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1000 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000
    return f"{n:.1f} GB"


def eta(need_bytes: int, mbps: float) -> str:
    if need_bytes <= 0:
        return "-"
    seconds = need_bytes * 8 / (mbps * 1_000_000)
    hours, rem = divmod(int(seconds), 3600)
    return f"{hours}h{rem // 60:02d}m"


def format_plan(items: Sequence[PlanItem], mbps: float, limit: int = 0) -> str:
    """The plan as a table. `limit` shows only the largest downloads; TOTAL covers all."""
    rows = [("artifact", "file", "size", "state", "to fetch", f"eta@{mbps:g}Mbps")]
    shown = list(items)
    if 0 < limit < len(shown):
        shown = sorted(shown, key=lambda it: it.need_bytes, reverse=True)[:limit]
    for it in shown:
        rows.append(
            (
                it.artifact.id,
                it.artifact.file,
                human_bytes(it.artifact.size),
                it.check.state,
                human_bytes(it.need_bytes),
                eta(it.need_bytes, mbps),
            )
        )
    hidden = len(items) - len(shown)
    if hidden:
        rows.append((f"... and {hidden} smaller", "", "", "", "", ""))
    total = sum(it.need_bytes for it in items)
    rows.append(("TOTAL", "", "", "", human_bytes(total), eta(total, mbps)))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows)


def parse_window(spec: str) -> tuple[dtime, dtime]:
    """`"01:00-07:00"` -> (start, end). A window may wrap midnight (`22:00-06:00`)."""
    try:
        start_s, end_s = spec.split("-")
        start = dtime.fromisoformat(start_s.strip())
        end = dtime.fromisoformat(end_s.strip())
    except ValueError as exc:
        raise FetchError(f"window {spec!r} is not HH:MM-HH:MM") from exc
    if start == end:
        raise FetchError(f"window {spec!r} is empty")
    return start, end


def in_window(now: dtime, window: tuple[dtime, dtime] | None) -> bool:
    if window is None:
        return True
    start, end = window
    if start < end:
        return start <= now < end
    return now >= start or now < end


def running_images(tasklist_csv: str) -> set[str]:
    """Image names from `tasklist /FO CSV /NH` output, lower-cased."""
    names = set()
    for line in tasklist_csv.splitlines():
        line = line.strip()
        if line.startswith('"'):
            names.add(line.split('","', 1)[0].strip('"').lower())
    return names


def busy_with(yield_to: Sequence[str], tasklist: Callable[[], str]) -> str | None:
    """The first of `yield_to` that is running, if any."""
    if not yield_to:
        return None
    running = running_images(tasklist())
    for image in yield_to:
        if image.lower() in running:
            return image
    return None


def windows_tasklist() -> str:
    try:
        return subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],  # noqa: S607 - Windows' own tasklist, on PATH
            capture_output=True,
            text=True,
            check=False,
            # The nightly task polls every 30 s: no console window flashing each time.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except OSError:
        return ""


@dataclass
class Gate:
    """When a download may move bytes: rate cap, time window, games to yield to."""

    max_mbps: float = 0.0
    window: tuple[dtime, dtime] | None = None
    yield_to: Sequence[str] = DEFAULT_YIELD_TO
    retries: int = 3
    retry_wait: float = 60.0
    clock: Callable[[], datetime] = datetime.now
    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    tasklist: Callable[[], str] = windows_tasklist
    _last_poll: float = -1e18

    def stop_reason(self) -> str | None:
        """Why bytes must stop for this run: outside the window. None to continue."""
        if not in_window(self.clock().time(), self.window):
            return "outside the download window"
        return None

    def game_running(self, force: bool = False) -> str | None:
        """The game to yield to, polled at most every YIELD_POLL_SECONDS."""
        now = self.monotonic()
        if not force and now - self._last_poll < YIELD_POLL_SECONDS:
            return None
        self._last_poll = now
        return busy_with(self.yield_to, self.tasklist)

    def wait_while_game(self) -> str | None:
        """Block until no game runs. Returns a stop reason if the window closes first."""
        while (game := self.game_running(force=True)) is not None:
            self.sleep(YIELD_POLL_SECONDS)
            reason = self.stop_reason()
            if reason:
                return f"{reason} (was yielding to {game})"
        return None

    def throttle(self, sent_bytes: int, started: float) -> None:
        if self.max_mbps <= 0:
            return
        should_take = sent_bytes * 8 / (self.max_mbps * 1_000_000)
        ahead = should_take - (self.monotonic() - started)
        if ahead > 0:
            self.sleep(ahead)


def _hash_prefix(path: Path) -> tuple[Any, int]:
    digest = hashlib.sha256()
    size = 0
    if path.exists():
        with path.open("rb") as fh:
            while block := fh.read(8 * CHUNK):
                digest.update(block)
                size += len(block)
    return digest, size


def open_url(url: str, start: int, timeout: float = 60.0):
    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"
    req = urllib.request.Request(url, headers=headers)  # noqa: S310 - manifest URLs are https-only, validated at load
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 - same: https-only manifest URL


def _finish(art: Artifact, part: Path, final: Path, sha: str, cache: dict | None) -> Outcome:
    size = part.stat().st_size
    if size != art.size:
        return Outcome(art.id, FAILED, size, f"got {size} bytes, manifest says {art.size}")
    if art.sha256 and sha != art.sha256:
        part.unlink()
        return Outcome(art.id, FAILED, size, f"sha256 {sha} != manifest; partial file removed")
    part.replace(final)
    if cache is not None:
        remember_hash(cache, final, sha)
    return Outcome(art.id, DONE, size)


def _halt(gate: Gate, art_id: str, moved: int) -> Outcome | None:
    reason = gate.stop_reason()
    if reason:
        return Outcome(art_id, PAUSED, moved, reason)
    game = gate.game_running()
    if game:
        return Outcome(art_id, YIELDED, moved, f"{game} is running")
    return None


def download(
    art: Artifact,
    root: Path,
    gate: Gate,
    opener: Callable[[str, int], Any] = open_url,
    cache: dict | None = None,
) -> Outcome:
    """Fetch `art` into `root`, resuming any `.part`. Never raises for network trouble."""
    final = local_path(root, art)
    final.parent.mkdir(parents=True, exist_ok=True)
    part = part_path(final)
    digest, have = _hash_prefix(part)
    if have > art.size:
        part.unlink()
        digest, have = hashlib.sha256(), 0
    if have == art.size:
        return _finish(art, part, final, digest.hexdigest(), cache)
    halt = _halt(gate, art.id, 0)
    if halt:
        return halt
    try:
        resp = opener(art.url, have)
    except urllib.error.HTTPError as exc:
        return Outcome(art.id, FAILED, 0, f"HTTP {exc.code} from {art.url}")
    except OSError as exc:  # URLError, timeouts and resets are all OSError
        return Outcome(art.id, FAILED, 0, f"cannot reach {art.url}: {exc}")
    if have and getattr(resp, "status", 200) != 206:
        digest, have = hashlib.sha256(), 0  # the server ignored Range: start over
    moved = 0
    started = gate.monotonic()
    try:
        with resp, part.open("ab" if have else "wb") as out:
            while block := resp.read(CHUNK):
                out.write(block)
                digest.update(block)
                moved += len(block)
                halt = _halt(gate, art.id, moved)
                if halt:
                    return halt
                gate.throttle(moved, started)
    except OSError as exc:
        return Outcome(art.id, FAILED, moved, f"interrupted after {moved} bytes: {exc}")
    return _finish(art, part, final, digest.hexdigest(), cache)


def run(
    items: Sequence[PlanItem],
    root: Path,
    gate: Gate,
    opener: Callable[[str, int], Any] = open_url,
    cache: dict | None = None,
) -> list[Outcome]:
    """Download every item that needs it, in order.

    A game running closes the connection and waits for the game to end; the window
    closing stops the whole run (PAUSED). A network failure is retried `gate.retries`
    times, each resuming where the last stopped, then the run moves on to the next item.
    """
    outcomes: list[Outcome] = []
    for item in items:
        if item.check.good:
            outcomes.append(Outcome(item.artifact.id, SKIPPED, 0, item.check.state))
            continue
        if item.check.state in (WRONG_SIZE, BAD_HASH):
            local_path(root, item.artifact).unlink()
        failures = 0
        while True:
            outcome = download(item.artifact, root, gate, opener, cache)
            if outcome.state == YIELDED:
                reason = gate.wait_while_game()
                if reason:
                    outcome = Outcome(item.artifact.id, PAUSED, outcome.bytes_done, reason)
                    break
                continue
            if outcome.state == FAILED and failures < gate.retries:
                failures += 1
                gate.sleep(gate.retry_wait)
                continue
            break
        outcomes.append(outcome)
        if outcome.state == PAUSED:
            break
    return outcomes


TASK_NAME = "offline-ai-fetch"


def schtasks_argv(
    python: str,
    script: str,
    at: str,
    window: str,
    max_mbps: float,
    extra: Sequence[str] = (),
) -> list[str]:
    """`schtasks` call registering the nightly fetch. Daily at `at`, inside `window`."""
    dtime.fromisoformat(at)  # raises on a malformed time
    parse_window(window)
    args = [f'"{python}"', f'"{script}"', "--go", "--window", window]
    if max_mbps > 0:
        args += ["--max-mbps", f"{max_mbps:g}"]
    args += list(extra)
    return [
        "schtasks",
        "/Create",
        "/F",
        "/TN",
        TASK_NAME,
        "/SC",
        "DAILY",
        "/ST",
        at,
        "/TR",
        " ".join(args),
    ]
