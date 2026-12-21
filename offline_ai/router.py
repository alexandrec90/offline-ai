"""A local failover router: one stable URL per endpoint, the first healthy backend behind it.

Clients point at `http://127.0.0.1:8090/<endpoint>`, such as `/chat/v1/messages` or
`/autocomplete/infill`, and never at a model or a server. Each endpoint has its own
chain. A request goes to the first backend that answers. A backend that refuses, times
out before answering, or says 502/503/504 (llama-server is still loading), 429 or 529
(a cloud API is busy) is skipped and held down for `DOWN_SECONDS`. So when the main PC
stops its server for a game, or is off, requests land on the next server in the chain
with no client setting touched. A path whose first segment is not an endpoint goes to
the default endpoint, so `http://127.0.0.1:8090/v1/...` still works.

A backend is a local server (`provider = "local"`) or a cloud API. For a cloud one the
router drops the client's placeholder key and adds the real one, read from the
environment variable the config names, at request time. It also puts the provider's
model name in place of the client's and removes the request fields the provider
rejects. A cloud backend whose key is not set is skipped, which keeps local the default.
A `placeholder` backend is answered by the router itself, in each API's own format
(`placeholder_reply`): put last in a chain, it lets every client work end to end before
any model exists, and its reply says that no model answered.

Responses are streamed through as they arrive (server-sent events included), so a
long generation is not buffered. `GET /router/status` reports each backend.

**Self-contained on purpose: standard library only, no `offline_ai` imports.** It is
copied as one file to `C:\\offline-ai\\run\\router.py` on each client PC, beside its
`router.json`, and run by `pythonw` from a logon task, so it needs no checkout.

    python router.py --config router.json
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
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
AUTH_HEADERS = {"authorization", "x-api-key"}
RETRY_STATUSES = {429, 502, 503, 504, 529}
LOCAL = "local"
ANTHROPIC_VERSION = "2023-06-01"
# A backend the router answers itself, with no model and no network: the last link of a
# chain, so every client works end to end before any model is downloaded, and says so.
PLACEHOLDER = "placeholder"
PLACEHOLDER_TEXT = (
    "[offline-ai placeholder] No model server answered, so this is a stand-in reply. "
    "Either no model is installed yet (scripts/fetch.py downloads them) or every server "
    "behind this endpoint is stopped. See http://127.0.0.1:8090/router/status."
)
EMBED_DIM = 1024  # Qwen3-Embedding-0.6B's; a request's `dimensions` overrides it


@dataclass
class Backend:
    name: str
    url: str
    provider: str = LOCAL
    model: str = ""  # a cloud provider's own model name; "" passes the client's through
    key_env: str = ""
    drop_fields: tuple[str, ...] = ()
    down_until: float = 0.0
    last_error: str = ""

    @property
    def host_port(self) -> tuple[str, int]:
        parts = urlsplit(self.url)
        default = 443 if parts.scheme == "https" else 80
        return parts.hostname or "127.0.0.1", parts.port or default

    @property
    def secure(self) -> bool:
        return urlsplit(self.url).scheme == "https"

    @property
    def base_path(self) -> str:
        return urlsplit(self.url).path.rstrip("/")


@dataclass
class Pool:
    backends: list[Backend]
    clock: Callable[[], float] = time.monotonic
    lock: threading.Lock = field(default_factory=threading.Lock)

    def order(self) -> list[Backend]:
        """Up backends first in chain order, then the down ones as a last resort."""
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
                    "provider": b.provider,
                    "up": b.down_until <= now,
                    "last_error": b.last_error,
                }
                for b in self.backends
            ]


@dataclass
class Routes:
    """Endpoint name -> its pool; requests naming no endpoint go to `default`."""

    pools: dict[str, Pool]
    default: str

    def resolve(self, path: str) -> tuple[str, str]:
        """`/chat/v1/messages` -> ("chat", "/v1/messages"); `/v1/x` -> (default, "/v1/x")."""
        route, sep, query = path.partition("?")
        head, _, rest = route.lstrip("/").partition("/")
        if head in self.pools:
            return head, "/" + rest + sep + query
        return self.default, path

    def status(self) -> dict[str, object]:
        endpoints = {name: pool.status() for name, pool in self.pools.items()}
        flat = [b for backends in endpoints.values() for b in backends]
        return {"default": self.default, "endpoints": endpoints, "backends": flat}


def _backend(raw: Mapping[str, Any]) -> Backend:
    return Backend(
        name=str(raw["name"]),
        url=str(raw["url"]),
        provider=str(raw.get("provider", LOCAL)),
        model=str(raw.get("model", "")),
        key_env=str(raw.get("key_env", "")),
        drop_fields=tuple(str(f) for f in raw.get("drop_fields") or ()),
    )


def load_config(path: Path) -> tuple[str, int, Routes]:
    data = json.loads(path.read_text(encoding="utf-8"))
    pools = {name: Pool([_backend(b) for b in chain]) for name, chain in data["endpoints"].items()}
    if not pools or not all(p.backends for p in pools.values()):
        raise ValueError(f"{path}: an endpoint with no backends")
    default = str(data.get("default", next(iter(pools))))
    if default not in pools:
        raise ValueError(f"{path}: default endpoint {default!r} is not defined")
    return data.get("listen", "127.0.0.1"), int(data.get("port", 8090)), Routes(pools, default)


def forward_headers(headers: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(k, v) for k, v in headers if k.lower() not in HOP_HEADERS]


class NoKey(Exception):
    """A cloud backend whose key is not in the environment: skip it, it is not down."""


def rewrite_body(body: bytes, model: str, drop: Sequence[str]) -> bytes:
    """Put the provider's model in a JSON request and drop the fields it rejects."""
    if not body or (not model and not drop):
        return body
    try:
        data = json.loads(body)
    except ValueError:
        return body
    if not isinstance(data, dict):
        return body
    if model and "model" in data:
        data["model"] = model
    for name in drop:
        data.pop(name, None)
    return json.dumps(data).encode("utf-8")


def prepare(
    backend: Backend,
    path: str,
    headers: Sequence[tuple[str, str]],
    body: bytes,
    env: Mapping[str, str],
) -> tuple[str, list[tuple[str, str]], bytes]:
    """The request this backend gets: its base path, its key, its model. Raises NoKey."""
    target = backend.base_path + path
    if backend.provider == LOCAL:
        # An external engine (Ollama, LM Studio...) picks its model by name; llama-server
        # serves one, so its backend names none and the body goes through untouched.
        return target, list(headers), rewrite_body(body, backend.model, ())
    key = env.get(backend.key_env, "")
    if not key:
        raise NoKey(f"no key: ${backend.key_env} is not set")
    sent = [(k, v) for k, v in headers if k.lower() not in AUTH_HEADERS]
    if backend.provider == "anthropic" and path.startswith("/v1/messages"):
        sent.append(("x-api-key", key))
        if not any(k.lower() == "anthropic-version" for k, _ in sent):
            sent.append(("anthropic-version", ANTHROPIC_VERSION))
    else:
        sent.append(("Authorization", f"Bearer {key}"))
    return target, sent, rewrite_body(body, backend.model, backend.drop_fields)


def _sse(events: Sequence[tuple[str, dict[str, Any]]]) -> bytes:
    """Server-sent events; an empty event name writes a bare `data:` line."""
    out = []
    for name, data in events:
        line = f"data: {json.dumps(data)}\n\n"
        out.append(f"event: {name}\n{line}" if name else line)
    return "".join(out).encode("utf-8")


def _anthropic_reply(model: str, stream: bool) -> tuple[str, bytes]:
    message: dict[str, Any] = {
        "id": "msg_placeholder",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": PLACEHOLDER_TEXT}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
    if not stream:
        return "application/json", json.dumps(message).encode("utf-8")
    start: dict[str, Any] = {**message, "content": [], "stop_reason": None}
    return "text/event-stream", _sse(
        [
            ("message_start", {"type": "message_start", "message": start}),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": PLACEHOLDER_TEXT},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 0},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )


def _openai_chat_reply(model: str, stream: bool) -> tuple[str, bytes]:
    base = {"id": "chatcmpl-placeholder", "created": 0, "model": model}
    if not stream:
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": PLACEHOLDER_TEXT},
            "finish_reason": "stop",
        }
        body = dict(base, object="chat.completion", choices=[choice])
        body["usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        return "application/json", json.dumps(body).encode("utf-8")
    delta = {"role": "assistant", "content": PLACEHOLDER_TEXT}
    first = dict(
        base,
        object="chat.completion.chunk",
        choices=[{"index": 0, "delta": delta, "finish_reason": None}],
    )
    last = dict(
        base,
        object="chat.completion.chunk",
        choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
    )
    return "text/event-stream", _sse([("", first), ("", last)]) + b"data: [DONE]\n\n"


def embedding(text: str, dim: int) -> list[float]:
    """A stand-in vector: unit length and the same for the same text, never all zeros,
    so an index built on it stores and compares without dividing by zero."""
    raw: list[float] = []
    seed = text.encode("utf-8")
    while len(raw) < dim:
        seed = hashlib.sha256(seed).digest()
        raw += [b / 127.5 - 1.0 for b in seed]
    vec = raw[:dim]
    norm = sum(x * x for x in vec) ** 0.5 or 1.0
    return [x / norm for x in vec]


def _embeddings_reply(req: Mapping[str, Any], model: str) -> dict[str, Any]:
    texts = req.get("input", "")
    items = [texts] if isinstance(texts, str) else list(texts)
    dim = int(req.get("dimensions") or EMBED_DIM)
    data = [
        {"object": "embedding", "index": i, "embedding": embedding(str(t), dim)}
        for i, t in enumerate(items)
    ]
    return {
        "object": "list",
        "data": data,
        "model": model,
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


def _as_json(payload: object) -> tuple[str, bytes]:
    return "application/json", json.dumps(payload).encode("utf-8")


def _request_json(body: bytes) -> dict[str, Any]:
    try:
        req = json.loads(body) if body else {}
    except ValueError:
        return {}
    return req if isinstance(req, dict) else {}


_Reply = Callable[[dict[str, Any], str, bytes], tuple[str, bytes]]
# Path suffix -> the placeholder's answer, most specific first. Chat says no model is
# there; autocomplete suggests nothing, so nothing is typed into the editor; embeddings
# get stand-in vectors, so an index can be built and rebuilt later.
PLACEHOLDER_ROUTES: tuple[tuple[str, _Reply], ...] = (
    ("/messages/count_tokens", lambda req, model, body: _as_json({"input_tokens": len(body) // 4})),
    ("/messages", lambda req, model, body: _anthropic_reply(model, bool(req.get("stream")))),
    (
        "/chat/completions",
        lambda req, model, body: _openai_chat_reply(model, bool(req.get("stream"))),
    ),
    (
        "/completions",
        lambda req, model, body: _as_json(
            {
                "id": "cmpl-placeholder",
                "object": "text_completion",
                "model": model,
                "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
            }
        ),
    ),
    ("/infill", lambda req, model, body: _as_json({"content": "", "stop": True})),
    ("/completion", lambda req, model, body: _as_json({"content": "", "stop": True})),
    ("/embeddings", lambda req, model, body: _as_json(_embeddings_reply(req, model))),
    (
        "/models",
        lambda req, model, body: _as_json(
            {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "offline-ai"}]}
        ),
    ),
    ("/health", lambda req, model, body: _as_json({"status": "ok"})),
)


def placeholder_reply(path: str, body: bytes) -> tuple[int, str, bytes]:
    """What the placeholder answers `path` with: (status, content type, body)."""
    req = _request_json(body)
    model = str(req.get("model") or PLACEHOLDER)
    route = path.partition("?")[0].rstrip("/")
    for suffix, reply in PLACEHOLDER_ROUTES:
        if route.endswith(suffix):
            return (200, *reply(req, model, body))
    return (404, *_as_json({"error": f"the placeholder has no {route}"}))


class RouterHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    routes: Routes  # set on the subclass `make_handler` builds
    env: Mapping[str, str] = os.environ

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
            self._send_json(200, self.routes.status())
            return
        endpoint, path = self.routes.resolve(self.path)
        pool = self.routes.pools[endpoint]
        body = self._body()
        headers = forward_headers(list(self.headers.items()))
        errors = []
        for backend in pool.order():
            if backend.provider == PLACEHOLDER:
                self._placeholder(backend, path, body)
                return
            try:
                target, sent, data = prepare(backend, path, headers, body, self.env)
            except NoKey as exc:
                errors.append(f"{backend.name}: {exc}")
                continue
            resp, conn, error = _try_backend(backend, self.command, target, sent, data)
            if resp is None:
                pool.mark_down(backend, error)
                errors.append(f"{backend.name}: {error}")
                continue
            pool.mark_up(backend)
            try:
                self._stream(resp, backend)
            finally:
                conn.close()
            return
        self._send_json(
            502, {"error": "no backend answered", "endpoint": endpoint, "tried": errors}
        )

    def _placeholder(self, backend: Backend, path: str, body: bytes) -> None:
        status, content_type, data = placeholder_reply(path, body)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Offline-AI-Backend", backend.name)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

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


def connect(backend: Backend) -> http.client.HTTPConnection:
    host, port = backend.host_port
    if backend.secure:
        return http.client.HTTPSConnection(host, port, timeout=CONNECT_TIMEOUT)
    return http.client.HTTPConnection(host, port, timeout=CONNECT_TIMEOUT)


def _try_backend(
    backend: Backend, method: str, path: str, headers: list[tuple[str, str]], body: bytes
) -> tuple[http.client.HTTPResponse | None, http.client.HTTPConnection, str]:
    """Send the request; a response the next backend should get instead is None."""
    conn = connect(backend)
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


def make_handler(routes: Routes, env: Mapping[str, str] | None = None) -> type[RouterHandler]:
    attrs: dict[str, object] = {"routes": routes}
    if env is not None:
        attrs["env"] = env
    return type("BoundRouterHandler", (RouterHandler,), attrs)


def make_server(
    listen: str, port: int, routes: Routes, env: Mapping[str, str] | None = None
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((listen, port), make_handler(routes, env))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="offline-ai failover router")
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("router.json"))
    args = p.parse_args(argv)
    try:
        listen, port, routes = load_config(args.config)
        server = make_server(listen, port, routes)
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
