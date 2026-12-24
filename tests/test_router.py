"""`offline_ai.router` over real localhost sockets, and `scripts/router.py`."""

from __future__ import annotations

import http.client
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest
from conftest import load_script

from offline_ai import manifest, remote, router, router_deploy


def fake_backend(name: str, status: int = 200, chunks: list[bytes] | None = None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        seen: ClassVar[list[tuple[str, bytes]]] = []
        headers_seen: ClassVar[list[dict[str, str]]] = []

        def log_message(self, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            Handler.seen.append((self.path, self.rfile.read(n)))
            Handler.headers_seen.append({k.lower(): v for k, v in self.headers.items()})
            self.send_response(status)
            if chunks is None:
                data = json.dumps({"from": name}).encode()
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for c in chunks:
                self.wfile.write(f"{len(c):X}\r\n".encode() + c + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")

        do_GET = do_POST

    return Handler


@pytest.fixture
def serve():
    servers: list[ThreadingHTTPServer] = []

    def start(server: ThreadingHTTPServer) -> int:
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server.server_address[1]

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def backend_url(serve, handler) -> str:
    return f"http://127.0.0.1:{serve(ThreadingHTTPServer(('127.0.0.1', 0), handler))}"


def dead_url() -> str:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


def start_router(
    serve, chat: list[router.Backend], env=None, **others: list[router.Backend]
) -> tuple[int, router.Routes]:
    pools = {"chat": router.Pool(chat)} | {k: router.Pool(v) for k, v in others.items()}
    routes = router.Routes(pools, "chat")
    return serve(router.make_server("127.0.0.1", 0, routes, env if env is not None else {})), routes


def call(
    port: int,
    method: str = "POST",
    path: str = "/v1/messages",
    body: bytes = b"{}",
    headers: dict[str, str] | None = None,
):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    sent = {"Content-Type": "application/json"} | (headers or {})
    conn.request(method, path, body=body, headers=sent)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp, data


def test_forwards_path_and_body_to_the_first_backend(serve):
    main = fake_backend("main")
    port, _ = start_router(
        serve,
        [router.Backend("main", backend_url(serve, main)), router.Backend("fallback", dead_url())],
    )
    resp, data = call(port, body=b'{"model":"x"}')
    assert resp.status == 200 and json.loads(data) == {"from": "main"}
    assert resp.getheader("X-Offline-AI-Backend") == "main"
    assert main.seen == [("/v1/messages", b'{"model":"x"}')]


def test_each_endpoint_has_its_own_chain_and_strips_its_prefix(serve):
    chat, fim = fake_backend("chat"), fake_backend("fim")
    port, _ = start_router(
        serve,
        [router.Backend("main", backend_url(serve, chat))],
        autocomplete=[router.Backend("autocomplete", backend_url(serve, fim))],
    )
    _, data = call(port, path="/autocomplete/infill?x=1")
    assert json.loads(data) == {"from": "fim"} and fim.seen[0][0] == "/infill?x=1"
    _, data = call(port, path="/chat/v1/chat/completions")
    assert json.loads(data) == {"from": "chat"} and chat.seen[-1][0] == "/v1/chat/completions"
    call(port, path="/v1/models")  # no endpoint named: the default one, path untouched
    assert chat.seen[-1][0] == "/v1/models"


def test_resolve_splits_the_endpoint_off_the_path():
    routes = router.Routes({"chat": router.Pool([]), "embed": router.Pool([])}, "chat")
    assert routes.resolve("/embed/v1/embeddings") == ("embed", "/v1/embeddings")
    assert routes.resolve("/embed") == ("embed", "/")
    assert routes.resolve("/embed?a=b") == ("embed", "/?a=b")
    assert routes.resolve("/v1/messages") == ("chat", "/v1/messages")
    assert routes.resolve("/embedding/x") == ("chat", "/embedding/x")


def test_a_refusing_backend_falls_through_and_is_marked_down(serve):
    port, routes = start_router(
        serve,
        [
            router.Backend("main", dead_url()),
            router.Backend("fallback", backend_url(serve, fake_backend("fallback"))),
        ],
    )
    _, data = call(port)
    assert json.loads(data) == {"from": "fallback"}
    status = {b["name"]: b for b in routes.pools["chat"].status()}
    assert status["main"]["up"] is False and status["main"]["last_error"]
    assert status["fallback"]["up"] is True


@pytest.mark.parametrize("busy", [503, 429, 529])
def test_a_loading_or_busy_backend_falls_through(serve, busy):
    port, _ = start_router(
        serve,
        [
            router.Backend("main", backend_url(serve, fake_backend("main", status=busy))),
            router.Backend("fallback", backend_url(serve, fake_backend("fallback"))),
        ],
    )
    resp, _ = call(port)
    assert resp.getheader("X-Offline-AI-Backend") == "fallback"


def test_nothing_up_is_a_502_naming_what_was_tried(serve):
    port, _ = start_router(
        serve, [router.Backend("main", dead_url()), router.Backend("fallback", dead_url())]
    )
    resp, data = call(port)
    body = json.loads(data)
    assert resp.status == 502 and len(body["tried"]) == 2 and body["endpoint"] == "chat"


def test_a_cloud_backend_gets_the_real_key_its_model_and_no_rejected_fields(serve):
    cloud = fake_backend("cloud")
    claude = router.Backend(
        "claude",
        backend_url(serve, cloud) + "/base",
        provider="anthropic",
        model="claude-sonnet-5-5",
        key_env="TEST_KEY",
        drop_fields=("temperature",),
    )
    port, _ = start_router(
        serve, [router.Backend("main", dead_url()), claude], env={"TEST_KEY": "sk-real"}
    )
    body = b'{"model": "chat", "temperature": 0.7, "max_tokens": 5}'
    resp, _ = call(port, body=body, headers={"x-api-key": "offline"})
    assert resp.getheader("X-Offline-AI-Backend") == "claude"
    path, sent = cloud.seen[-1]
    assert path == "/base/v1/messages"
    assert json.loads(sent) == {"model": "claude-sonnet-5-5", "max_tokens": 5}
    headers = cloud.headers_seen[-1]
    assert headers["x-api-key"] == "sk-real" and headers["anthropic-version"]
    assert "authorization" not in headers
    call(port, path="/v1/chat/completions", headers={"Authorization": "Bearer offline"})
    assert cloud.headers_seen[-1]["authorization"] == "Bearer sk-real"
    assert "x-api-key" not in cloud.headers_seen[-1]


def test_a_cloud_backend_without_its_key_is_skipped_not_marked_down(serve):
    cloud = fake_backend("cloud")
    claude = router.Backend("claude", backend_url(serve, cloud), "anthropic", key_env="UNSET")
    port, routes = start_router(serve, [claude])
    resp, data = call(port)
    assert resp.status == 502 and "$UNSET is not set" in json.loads(data)["tried"][0]
    assert cloud.seen == [] and routes.pools["chat"].status()[0]["up"] is True


def test_prepare_and_rewrite_body():
    local = router.Backend("m", "http://h:1")
    assert router.prepare(local, "/v1/x", [("a", "b")], b"{}", {}) == ("/v1/x", [("a", "b")], b"{}")
    # An external engine's server (Ollama...) gets its own model name, and keeps the headers.
    ollama = router.Backend("o", "http://h:11434", model="qwen2.5-coder:7b")
    _, kept, sent = router.prepare(ollama, "/v1/x", [("a", "b")], b'{"model":"chat"}', {})
    assert kept == [("a", "b")] and json.loads(sent) == {"model": "qwen2.5-coder:7b"}
    openai = router.Backend("o", "https://api.openai.com", "openai", "gpt", "K")
    path, headers, body = router.prepare(
        openai, "/v1/chat/completions", [], b'{"model":"chat"}', {"K": "k"}
    )
    assert path == "/v1/chat/completions"
    assert headers == [("Authorization", "Bearer k")] and json.loads(body)["model"] == "gpt"
    with pytest.raises(router.NoKey):
        router.prepare(openai, "/v1/x", [], b"", {})
    assert router.rewrite_body(b"not json", "m", ()) == b"not json"
    assert router.rewrite_body(b"[1]", "m", ()) == b"[1]"
    assert router.rewrite_body(b'{"a": 1}', "", ()) == b'{"a": 1}'
    assert json.loads(router.rewrite_body(b'{"a": 1}', "m", ("a",))) == {}


PLACEHOLDER = router.Backend("placeholder", "", router.PLACEHOLDER)


def test_the_placeholder_answers_when_no_server_does_and_never_before_one(serve):
    port, routes = start_router(serve, [router.Backend("main", dead_url()), PLACEHOLDER])
    resp, data = call(port, body=b'{"model": "chat", "messages": []}')
    assert resp.status == 200 and resp.getheader("X-Offline-AI-Backend") == "placeholder"
    assert json.loads(data)["content"][0]["text"] == router.PLACEHOLDER_TEXT
    assert routes.pools["chat"].status()[1]["up"] is True
    real = fake_backend("main")
    port, _ = start_router(serve, [router.Backend("main", backend_url(serve, real)), PLACEHOLDER])
    resp, data = call(port)
    assert json.loads(data) == {"from": "main"}


def _sse_events(body: bytes) -> list[str]:
    return [ln[len("event: ") :] for ln in body.decode().splitlines() if ln.startswith("event: ")]


def test_placeholder_speaks_the_anthropic_messages_api():
    status, kind, body = router.placeholder_reply("/v1/messages", b'{"model": "chat"}')
    msg = json.loads(body)
    assert (status, kind, msg["type"], msg["model"]) == (200, "application/json", "message", "chat")
    assert msg["content"] == [{"type": "text", "text": router.PLACEHOLDER_TEXT}]
    assert msg["stop_reason"] == "end_turn"
    _, kind, body = router.placeholder_reply("/v1/messages?beta=true", b'{"stream": true}')
    assert kind == "text/event-stream"
    assert _sse_events(body) == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert router.PLACEHOLDER_TEXT in body.decode()
    first = json.loads(body.decode().split("\n")[1][len("data: ") :])["message"]
    assert (first["content"], first["stop_reason"], first["role"]) == ([], None, "assistant")
    _, _, body = router.placeholder_reply("/v1/messages/count_tokens", b'{"messages": "abcdefgh"}')
    assert json.loads(body)["input_tokens"] > 0


def test_placeholder_speaks_the_openai_chat_api():
    _, _, body = router.placeholder_reply("/v1/chat/completions", b'{"model": "chat"}')
    reply = json.loads(body)
    assert reply["object"] == "chat.completion"
    assert reply["choices"][0]["message"] == {
        "role": "assistant",
        "content": router.PLACEHOLDER_TEXT,
    }
    _, kind, body = router.placeholder_reply("/v1/chat/completions", b'{"stream": true}')
    lines = [ln for ln in body.decode().splitlines() if ln.startswith("data: ")]
    assert kind == "text/event-stream" and lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[len("data: ") :]) for ln in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"]["content"] == router.PLACEHOLDER_TEXT
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("path", ["/infill", "/completion", "/v1/completions"])
def test_placeholder_autocomplete_suggests_nothing(path):
    status, _, body = router.placeholder_reply(path, b'{"input_prefix": "def f("}')
    reply = json.loads(body)
    assert status == 200
    assert reply.get("content", "") == "" and all(c["text"] == "" for c in reply.get("choices", []))


def test_placeholder_embeddings_are_stable_unit_vectors():
    _, _, body = router.placeholder_reply(
        "/v1/embeddings", b'{"input": ["a", "b"], "model": "embed"}'
    )
    data = json.loads(body)["data"]
    assert [d["index"] for d in data] == [0, 1]
    a, b = (d["embedding"] for d in data)
    assert len(a) == router.EMBED_DIM and a != b
    assert abs(sum(x * x for x in a) - 1.0) < 1e-9
    assert router.embedding("a", router.EMBED_DIM) == a
    _, _, body = router.placeholder_reply("/v1/embeddings", b'{"input": "one", "dimensions": 8}')
    assert len(json.loads(body)["data"][0]["embedding"]) == 8


def test_placeholder_lists_a_model_reports_health_and_refuses_the_unknown():
    _, _, body = router.placeholder_reply("/v1/models", b"")
    assert json.loads(body)["data"][0]["id"] == router.PLACEHOLDER
    assert json.loads(router.placeholder_reply("/health", b"")[2]) == {"status": "ok"}
    status, _, body = router.placeholder_reply("/v1/files", b"not json")
    assert status == 404 and "/v1/files" in json.loads(body)["error"]
    assert router.placeholder_reply("/v1/chat/completions", b"[1]")[0] == 200
    suffixes = [s for s, _ in router.PLACEHOLDER_ROUTES]
    assert suffixes.index("/messages/count_tokens") < suffixes.index("/messages")
    assert suffixes.index("/chat/completions") < suffixes.index("/completions")


def test_server_sent_events_stream_through_chunked(serve):
    events = [b"data: one\n\n", b"data: two\n\n"]
    port, _ = start_router(
        serve, [router.Backend("main", backend_url(serve, fake_backend("main", chunks=events)))]
    )
    resp, data = call(port)
    assert resp.getheader("Transfer-Encoding") == "chunked"
    assert data == b"".join(events)


def test_router_status_endpoint(serve):
    port, _ = start_router(
        serve, [router.Backend("main", dead_url())], embed=[router.Backend("e", dead_url())]
    )
    resp, data = call(port, "GET", "/router/status", b"")
    status = json.loads(data)
    assert resp.status == 200 and status["default"] == "chat"
    assert [b["name"] for b in status["backends"]] == ["main", "e"]
    assert status["endpoints"]["embed"][0]["provider"] == "local"


def test_pool_order_retries_a_down_backend_after_the_hold():
    t = [0.0]
    a, b = router.Backend("a", "http://x:1"), router.Backend("b", "http://y:2")
    pool = router.Pool([a, b], clock=lambda: t[0])
    pool.mark_down(a, "refused")
    assert [x.name for x in pool.order()] == ["b", "a"]
    t[0] = router.DOWN_SECONDS + 1
    assert [x.name for x in pool.order()] == ["a", "b"]
    pool.mark_down(b, "x")
    pool.mark_up(b)
    assert b.down_until == 0 and b.last_error == ""


def test_backend_address_and_forward_headers():
    assert router.Backend("m", "http://100.1.2.3:8080").host_port == ("100.1.2.3", 8080)
    cloud = router.Backend("c", "https://openrouter.ai/api/", "openrouter")
    assert cloud.host_port == ("openrouter.ai", 443) and cloud.secure
    assert cloud.base_path == "/api"
    assert isinstance(router.connect(cloud), http.client.HTTPSConnection)
    kept = router.forward_headers(
        [
            ("Host", "a"),
            ("Content-Type", "j"),
            ("Connection", "close"),
            ("Transfer-Encoding", "chunked"),
            ("x-api-key", "k"),
        ]
    )
    assert kept == [("Content-Type", "j"), ("x-api-key", "k")]


def test_load_config_and_main_errors(tmp_path):
    cfg = tmp_path / "router.json"
    chain = [{"name": "c", "url": "https://x", "provider": "openai", "drop_fields": ["top_k"]}]
    cfg.write_text(json.dumps({"port": 9, "default": "chat", "endpoints": {"chat": chain}}))
    listen, port, routes = router.load_config(cfg)
    backend = routes.pools["chat"].backends[0]
    assert (listen, port, backend.provider, backend.drop_fields) == (
        "127.0.0.1",
        9,
        "openai",
        ("top_k",),
    )
    cfg.write_text(json.dumps({"endpoints": {"chat": []}}))
    with pytest.raises(ValueError, match="no backends"):
        router.load_config(cfg)
    cfg.write_text(json.dumps({"default": "x", "endpoints": {"chat": chain}}))
    with pytest.raises(ValueError, match="default endpoint 'x'"):
        router.load_config(cfg)
    assert router.main(["--config", str(tmp_path / "missing.json")]) == 2


def test_make_handler_binds_the_routes_and_the_environment():
    routes = router.Routes({"chat": router.Pool([router.Backend("m", "http://h:1")])}, "chat")
    handler = router.make_handler(routes, {"K": "v"})
    assert handler.routes is routes and handler.env == {"K": "v"}
    assert issubclass(handler, router.RouterHandler)
    assert router.make_handler(routes).env is router.RouterHandler.env


# --- scripts/router.py --------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, monkeypatch):
    mod = load_script("router")
    monkeypatch.setattr(mod, "LOG", tmp_path / "logs" / "router.json")
    return mod


@pytest.fixture(scope="module")
def real():
    return manifest.load()


def test_build_parser_and_pick_clients(cli, real):
    assert cli.build_parser().parse_args([]).action == "plan"
    assert cli.pick_clients(real, []) == ["gpu-desktop", "thin-laptop"]
    with pytest.raises(manifest.ManifestError, match="not a client"):
        cli.pick_clients(real, ["cpu-desktop"])


def test_plan_lines_name_each_endpoint_and_where_a_cloud_key_lives(cli, real):
    real_with_cloud = router_deploy.router_config(real)
    real_with_cloud["endpoints"]["chat"].append(router_deploy.backend(real, "claude"))
    lines = cli.plan_lines(real_with_cloud)
    assert "  http://127.0.0.1:8090/chat  (also the default)" in lines
    assert any("-> claude" in ln and "key $ANTHROPIC_API_KEY" in ln for ln in lines)
    assert "  http://127.0.0.1:8090/embed" in lines
    assert any("-> placeholder" in ln and "answered by the router" in ln for ln in lines)


class FakeClient:
    def __init__(self, scp_code: int = 0):
        self.scp_code = scp_code
        self.calls: list[list[str]] = []

    def __call__(self, argv, timeout):
        self.calls.append(argv)
        if argv[0] == "scp":
            return self.scp_code, "" if self.scp_code == 0 else "denied"
        return 0, remote.MARKER + json.dumps({"registered": "offline-ai-router", "ok": True})


def test_install_on_another_pc_copies_both_files_then_registers(cli, real):
    fake = FakeClient()
    out = cli.install_one(real, "thin-laptop", "gpu-desktop", fake)
    assert out["registered"] == "offline-ai-router"
    scps = [c for c in fake.calls if c[0] == "scp"]
    assert [c[-1] for c in scps] == [
        "thin-laptop:C:/offline-ai/run/router.py",
        "thin-laptop:C:/offline-ai/run/router.json",
    ]


def test_install_here_copies_locally_and_registers_as_administrator(
    cli, real, tmp_path, monkeypatch
):
    monkeypatch.setattr(router_deploy, "run_dir", lambda m: str(tmp_path / "run"))
    fake = FakeClient()
    cli.install_one(real, "gpu-desktop", "gpu-desktop", fake)
    assert (tmp_path / "run" / "router.py").exists()
    cli.act(real, "status", ["gpu-desktop"], "gpu-desktop", fake)
    install, status = fake.calls
    assert install[0] == status[0] == "powershell", "nothing on this PC goes over SSH"
    assert "-Verb RunAs" in install[-1] and "-Verb RunAs" not in " ".join(status)


def test_act_reports_a_failed_copy_and_a_stopped_router(cli, real):
    results = cli.act(real, "install", ["thin-laptop"], "gpu-desktop", FakeClient(scp_code=1))
    assert "scp router.py" in results[0]["result"]["error"]
    assert cli.failed(results) == results

    def stopped(argv, timeout):
        return 0, remote.MARKER + json.dumps({"running": False, "error": "refused"})

    results = cli.act(real, "status", ["thin-laptop"], "gpu-desktop", stopped)
    assert cli.failed(results) == results
    assert cli.failed([{"host": "h", "result": {"running": True}}]) == []


def test_main_plan_and_unknown_client(cli, capsys):
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "-> main" in out and "-> fallback" in out
    assert cli.main(["status", "--host", "ghost"]) == 2
    assert "ghost" in json.loads(cli.LOG.read_text(encoding="utf-8"))["error"]


def test_main_action_writes_results(cli, monkeypatch):
    monkeypatch.setattr(
        cli, "act", lambda m, a, hosts, here: [{"host": "thin-laptop", "result": {"running": True}}]
    )
    assert cli.main(["status"]) == 0
    assert json.loads(cli.LOG.read_text(encoding="utf-8"))["ok"] is True


def test_write_log_overwrites(cli):
    cli.write_log({"a": 1})
    cli.write_log({"b": 2})
    assert json.loads(cli.LOG.read_text(encoding="utf-8")) == {"b": 2}
