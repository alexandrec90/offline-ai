"""Is an artifact on this PC, whole, and the bytes the manifest pinned?

Hashing a 14 GB GGUF takes about a minute, so a verified hash is cached against the
file's size and mtime in `<store>/.verified.json`; `rehash=True` ignores the cache.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from offline_ai.manifest import Artifact, local_path

CHUNK = 8 * 1024 * 1024
CACHE_NAME = ".verified.json"
PART_SUFFIX = ".part"

OK = "ok"
MISSING = "missing"
PARTIAL = "partial"
WRONG_SIZE = "wrong-size"
BAD_HASH = "bad-hash"
UNPINNED = "unpinned"  # present, right size, but the manifest has no sha256 to check


@dataclass(frozen=True)
class Check:
    artifact_id: str
    path: str
    state: str
    have_bytes: int
    want_bytes: int
    detail: str = ""

    @property
    def good(self) -> bool:
        return self.state in (OK, UNPINNED)


def sha256_file(path: Path, chunk: int = CHUNK) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def part_path(path: Path) -> Path:
    return path.with_name(path.name + PART_SUFFIX)


def load_cache(root: Path) -> dict[str, dict[str, object]]:
    try:
        data = json.loads((root / CACHE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_cache(root: Path, cache: dict[str, dict[str, object]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / (CACHE_NAME + ".tmp")
    tmp.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(root / CACHE_NAME)


def cached_hash(cache: dict[str, dict[str, object]], path: Path) -> str | None:
    entry = cache.get(str(path))
    if not entry:
        return None
    stat = path.stat()
    if entry.get("size") != stat.st_size or entry.get("mtime_ns") != stat.st_mtime_ns:
        return None
    sha = entry.get("sha256")
    return sha if isinstance(sha, str) else None


def remember_hash(cache: dict[str, dict[str, object]], path: Path, sha: str) -> None:
    stat = path.stat()
    cache[str(path)] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha}


def check(
    art: Artifact,
    root: Path,
    cache: dict[str, dict[str, object]] | None = None,
    rehash: bool = False,
) -> Check:
    """State of `art` under `root`. Updates `cache` when it hashes."""
    cache = {} if cache is None else cache
    path = local_path(root, art)

    def result(state: str, have: int, detail: str = "") -> Check:
        return Check(art.id, str(path), state, have, art.size, detail)

    if not path.exists():
        part = part_path(path)
        if part.exists():
            return result(PARTIAL, part.stat().st_size)
        return result(MISSING, 0)
    size = path.stat().st_size
    if size != art.size:
        return result(WRONG_SIZE, size, f"{size} bytes, manifest says {art.size}")
    if not art.sha256:
        return result(UNPINNED, size, "manifest has no sha256 yet")
    sha = None if rehash else cached_hash(cache, path)
    if sha is None:
        sha = sha256_file(path)
        remember_hash(cache, path, sha)
    if sha != art.sha256:
        return result(BAD_HASH, size, f"sha256 {sha}")
    return result(OK, size)
