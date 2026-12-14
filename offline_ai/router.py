"""A local failover router: one URL for every client, the first healthy server behind it.

Clients (Claude Code, OpenCode, Aider, Continue) point at `http://127.0.0.1:8090`. Each
request goes to the first backend in `fallback_order` that answers; a backend that
refuses, times out before answering, or says 503 (still loading the model) is skipped
and marked down for `DOWN_SECONDS`. So when ML5F3PJ stops `main` for D2R, or is off,
requests land on the laptop's `fallback` with no client setting touched.

Responses are streamed through as they arrive (server-sent events included), so a
long generation is not buffered. `GET /router/status` reports each backend.

**Self-contained on purpose: standard library only, no `offline_ai` imports.** It is
copied as one file to `C:\\offline-ai\\run\\router.py` on each client PC, beside its
`router.json`, and run by `pythonw` from a logon task, so it needs no checkout.

    python router.py --config router.json
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

DOWN_SECONDS = 15.0
CONNECT_TIMEOUT = 3.0
READ_TIMEOUT = 900.0  # a long generation on the CPU fallback
HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-connection",
    "transfer-encoding",
    "te",
    "trailer",
    "upgrade",
    "host",
    "content-length",
}
RETRY_STATUSES = {502, 503, 504}


@dataclass
class Backend:
    name: str
    url: str
    down_until: float = 0.0
    last_error: str = ""

    @property
    def host_port(self) -> tuple[str, int]:
        parts = urlsplit(self.url)
        return parts.hostname or "127.0.0.1", parts.port or 80


@dataclass
class Pool:
    backends: list[Backend]
    clock: Callable[[], float] = time.monotonic
    lock: threading.Lock = field(default_factory=threading.Lock)

    def order(self) -> list[Backend]:
        """Up backends first in fallback order, then the down ones as a last resort."""
        now = self.clock()
        with self.lock:
            up = [b for b in self.backends if b.down_until <= now]
            down = [b for b in self.backends if b.down_until > now]
        return up + down

    def mark_down(self, backend: Backend, error: str) -> None:
        with self.lock:
            backend.down_until = self.clock() + DOWN_SECONDS
            backend.last_error = error

    def mark_up(self, backend: Backend) -> None:
        with self.lock:
            backend.down_until = 0.0
            backend.last_error = ""

    def status(self) -> list[dict[str, object]]:
        now = self.clock()
        with self.lock:
            return [
                {
                    "name": b.name,
                    "url": b.url,
                    "up": b.down_until <= now,
                    "last_error": b.last_error,
                }
                for b in self.backends
            ]


def load_config(path: Path) -> tuple[str, int, list[Backend]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    backends = [Backend(b["name"], b["url"]) for b in data["backends"]]
    if not backends:
        raise ValueError(f"{path}: no backends")
    return data.get("listen", "127.0.0.1"), int(data.get("port", 8090)), backends


def forward_headers(headers: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(k, v) for k, v in headers if k.lower() not in HOP_HEADERS]


class RouterHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    pool: Pool  # set on the subclass `make_handler` builds

    def log_message(self, format: str, *args: object) -> None:
        return  # a pythonw process has no console; /router/status is the observable state

    def _body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _send_json(self, status: int, payload: object) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _relay(self) -> None:
        if self.path == "/router/status":
            self._send_json(200, {"backends": self.pool.status()})
            return
        body = self._body()
        headers = forward_headers(list(self.headers.items()))
        errors = []
        for backend in self.pool.order():
            resp, conn, error = _try_backend(backend, self.command, self.path, headers, body)
            if resp is None:
                self.pool.mark_down(backend, error)
                errors.append(f"{backend.name}: {error}")
                continue
            self.pool.mark_up(backend)
            try:
                self._stream(resp, backend)
            finally:
                conn.close()
            return
        self._send_json(502, {"error": "no backend answered", "tried": errors})

    def _stream(self, resp: http.client.HTTPResponse, backend: Backend) -> None:
        self.send_response(resp.status)
        for k, v in forward_headers(resp.getheaders()):
            self.send_header(k, v)
        self.send_header("X-Offline-AI-Backend", backend.name)
        length = resp.getheader("Content-Length")
        if length is not None:
            self.send_header("Content-Length", length)
            self.end_headers()
            self.wfile.write(resp.read())
            return
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        while chunk := resp.read1(65536):
            self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")

    do_GET = _relay
    do_POST = _relay
    do_PUT = _relay
    do_DELETE = _relay
    do_OPTIONS = _relay


def _try_backend(
    backend: Backend, method: str, path: str, headers: list[tuple[str, str]], body: bytes
) -> tuple[http.client.HTTPResponse | None, http.client.HTTPConnection, str]:
    """Send the request; a response the next backend should get instead is None."""
    host, port = backend.host_port
    conn = http.client.HTTPConnection(host, port, timeout=CONNECT_TIMEOUT)
    try:
        conn.connect()
        if conn.sock is not None:
            conn.sock.settimeout(READ_TIMEOUT)
        conn.putrequest(method, path, skip_accept_encoding=True)
        for k, v in headers:
            conn.putheader(k, v)
        conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        resp = conn.getresponse()
    except (OSError, http.client.HTTPException) as exc:
        conn.close()
        return None, conn, f"{type(exc).__name__}: {exc}"
    if resp.status in RETRY_STATUSES:
        resp.read()
        conn.close()
        return None, conn, f"HTTP {resp.status}"
    return resp, conn, ""


def make_handler(pool: Pool) -> type[RouterHandler]:
    return type("BoundRouterHandler", (RouterHandler,), {"pool": pool})


def make_server(listen: str, port: int, pool: Pool) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((listen, port), make_handler(pool))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="offline-ai failover router")
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("router.json"))
    args = p.parse_args(argv)
    try:
        listen, port, backends = load_config(args.config)
        server = make_server(listen, port, Pool(backends))
    except (OSError, ValueError, KeyError) as exc:
        print(f"router: {exc}", file=sys.stderr)
        return 2
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
