"""Small registry lookups the mirror planners need: a release's files, a tarball's size.

Metadata only, never a package: JSON documents and one-byte requests, each answer cached in
`logs/mirror-lookup.json` because a published version never changes. A lockfile already
carries most of it; this fills what it leaves out. Offline (no internet, or a game is
running) only the cache answers, and what it lacks is reported as unresolved.
"""

from __future__ import annotations

import gzip
import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from offline_ai.fetch import USER_AGENT

WORKERS = 8
GIVE_UP_AFTER = 3  # consecutive failures on one connection: the link is down
NPM_REGISTRY = "https://registry.npmjs.org"


def get_json(url: str, timeout: float = 30.0) -> Any:
    """The JSON at `url`, or None when it cannot be had."""
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
    req = urllib.request.Request(url, headers=headers)  # noqa: S310 - https registry URLs built below
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - same
            body = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
        return json.loads(body)
    except (OSError, ValueError):  # URLError and HTTPError are OSError
        return None


def size_from(status: int, headers: Mapping[str, str] | Message) -> int:
    """The whole file's size in the answer to a one-byte range request; 0 if it is absent."""
    if status == 206:
        total = (headers.get("Content-Range") or "").rpartition("/")[2]
    elif status == 200:  # the server ignored the range
        total = headers.get("Content-Length") or ""
    else:
        return 0
    return int(total) if total.isdigit() else 0


def _size_lot(
    urls: Sequence[str], connect: Callable[..., http.client.HTTPSConnection]
) -> dict[str, int]:
    """Sizes of `urls` over kept-alive connections: one TLS handshake per host, not per file."""
    sizes: dict[str, int] = {}
    conns: dict[str, http.client.HTTPSConnection] = {}
    failures = 0
    for url in urls:
        if failures >= GIVE_UP_AFTER:
            break
        parts = urlsplit(url)
        conn = conns.setdefault(parts.netloc, connect(parts.netloc, timeout=30))
        try:
            # Not HEAD: npm's registry answers one without a length.
            headers = {"User-Agent": USER_AGENT, "Range": "bytes=0-0"}
            conn.request("GET", parts.path, headers=headers)
            resp = conn.getresponse()
            if size := size_from(resp.status, resp.headers):
                sizes[url] = size
            if resp.status == 200:  # a whole file is on its way: hang up, do not read it
                conn.close()
                del conns[parts.netloc]
            else:
                resp.read()
            failures = 0
        except (OSError, http.client.HTTPException):
            failures += 1
            conn.close()
            del conns[parts.netloc]
    for conn in conns.values():
        conn.close()
    return sizes


def remote_sizes(
    urls: Sequence[str],
    connect: Callable[..., http.client.HTTPSConnection] = http.client.HTTPSConnection,
) -> dict[str, int]:
    lots = [urls[i::WORKERS] for i in range(WORKERS)]
    sizes: dict[str, int] = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for part in pool.map(lambda lot: _size_lot(lot, connect), lots):
            sizes.update(part)
    return sizes


class Lookup:
    """Registry answers, cached in one JSON file."""

    def __init__(
        self,
        path: Path,
        online: bool = True,
        fetch_json: Callable[[str], Any] = get_json,
        fetch_sizes: Callable[[Sequence[str]], dict[str, int]] = remote_sizes,
    ) -> None:
        self.path = path
        self.online = online
        self._json = fetch_json
        self._sizes = fetch_sizes
        self.cache: dict[str, Any] = {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if isinstance(data, dict):
            self.cache = data

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.cache, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def _cached(self, key: str, url: str, shape: Callable[[Any], Any], fixed: bool) -> Any:
        """The cached answer; asked again when `fixed` is False ("latest" moves)."""
        if self.online and not (fixed and key in self.cache):
            raw = self._json(url)
            if raw is not None:
                self.cache[key] = shape(raw)
        return self.cache.get(key)

    def pypi(self, name: str, version: str = "") -> dict | None:
        """`{"version", "files"}` of one release; the latest when `version` is empty."""
        path = f"{name}/{version}" if version else name
        return self._cached(
            f"pypi:{name}=={version or 'latest'}",
            f"https://pypi.org/pypi/{quote(path)}/json",
            _pypi_release,
            fixed=bool(version),
        )

    def npm(self, name: str, version: str) -> dict | None:
        """`{"url", "integrity"}` of one published npm version."""
        return self._cached(
            f"npm:{name}@{version}",
            f"{NPM_REGISTRY}/{quote(name, safe='@')}/{quote(version)}",
            _npm_dist,
            fixed=True,
        )

    def sizes(self, urls: Iterable[str]) -> dict[str, int]:
        """Bytes behind each URL that answers."""
        wanted = sorted(set(urls))
        missing = [u for u in wanted if f"size:{u}" not in self.cache]
        if missing and self.online:
            for url, size in self._sizes(missing).items():
                self.cache[f"size:{url}"] = size
        return {u: self.cache[f"size:{u}"] for u in wanted if f"size:{u}" in self.cache}


def _pypi_release(raw: dict) -> dict:
    return {
        "version": raw["info"]["version"],
        "files": [
            {
                "filename": f["filename"],
                "url": f["url"],
                "size": f["size"],
                "sha256": f["digests"]["sha256"],
            }
            for f in raw["urls"]
        ],
    }


def _npm_dist(raw: dict) -> dict:
    return {"url": raw["dist"]["tarball"], "integrity": raw["dist"].get("integrity", "")}
