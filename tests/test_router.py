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

        def log_message(self, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            Handler.seen.append((self.path, self.rfile.read(n)))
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


def start_router(serve, backends: list[router.Backend]) -> tuple[int, router.Pool]:
    pool = router.Pool(backends)
    return serve(router.make_server("127.0.0.1", 0, pool)), pool


def call(port: int, method: str = "POST", path: str = "/v1/messages", body: bytes = b"{}"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body, headers={"Content-Type": "application/json"})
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


def test_a_refusing_backend_falls_through_and_is_marked_down(serve):
    port, pool = start_router(
        serve,
        [
            router.Backend("main", dead_url()),
            router.Backend("fallback", backend_url(serve, fake_backend("fallback"))),
        ],
    )
    resp, data = call(port)
    assert json.loads(data) == {"from": "fallback"}
    status = {b["name"]: b for b in pool.status()}
    assert status["main"]["up"] is False and status["main"]["last_error"]
    assert status["fallback"]["up"] is True


def test_a_loading_backend_503_falls_through(serve):
    port, _ = start_router(
        serve,
        [
            router.Backend("main", backend_url(serve, fake_backend("main", status=503))),
            router.Backend("fallback", backend_url(serve, fake_backend("fallback"))),
        ],
    )
    resp, data = call(port)
    assert resp.getheader("X-Offline-AI-Backend") == "fallback"


def test_nothing_up_is_a_502_naming_what_was_tried(serve):
    port, _ = start_router(
        serve, [router.Backend("main", dead_url()), router.Backend("fallback", dead_url())]
    )
    resp, data = call(port)
    body = json.loads(data)
    assert resp.status == 502 and len(body["tried"]) == 2


def test_server_sent_events_stream_through_chunked(serve):
    events = [b"data: one\n\n", b"data: two\n\n"]
    port, _ = start_router(
        serve, [router.Backend("main", backend_url(serve, fake_backend("main", chunks=events)))]
    )
    resp, data = call(port)
    assert resp.getheader("Transfer-Encoding") == "chunked"
    assert data == b"".join(events)


def test_router_status_endpoint(serve):
    port, _ = start_router(serve, [router.Backend("main", dead_url())])
    resp, data = call(port, "GET", "/router/status", b"")
    assert resp.status == 200 and json.loads(data)["backends"][0]["name"] == "main"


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


def test_backend_host_port_and_forward_headers():
    assert router.Backend("m", "http://100.1.2.3:8080").host_port == ("100.1.2.3", 8080)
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
    cfg.write_text(json.dumps({"port": 9, "backends": [{"name": "m", "url": "http://h:1"}]}))
    listen, port, backends = router.load_config(cfg)
    assert (listen, port, backends[0].name) == ("127.0.0.1", 9, "m")
    cfg.write_text(json.dumps({"backends": []}))
    with pytest.raises(ValueError, match="no backends"):
        router.load_config(cfg)
    assert router.main(["--config", str(tmp_path / "missing.json")]) == 2


def test_make_handler_binds_the_pool():
    pool = router.Pool([router.Backend("m", "http://h:1")])
    assert router.make_handler(pool).pool is pool
    assert issubclass(router.make_handler(pool), router.RouterHandler)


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
    assert cli.pick_clients(real, []) == ["desktop-ml5f3pj", "alex-pc"]
    with pytest.raises(manifest.ManifestError, match="not a client"):
        cli.pick_clients(real, ["desktop-b9fc8vp"])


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
    out = cli.install_one(real, "alex-pc", "desktop-ml5f3pj", fake)
    assert out["registered"] == "offline-ai-router"
    scps = [c for c in fake.calls if c[0] == "scp"]
    assert [c[-1] for c in scps] == [
        "alex-pc:C:/offline-ai/run/router.py",
        "alex-pc:C:/offline-ai/run/router.json",
    ]


def test_install_here_copies_locally_and_registers_through_the_hop(
    cli, real, tmp_path, monkeypatch
):
    monkeypatch.setattr(router_deploy, "run_dir", lambda m: str(tmp_path / "run"))
    fake = FakeClient()
    cli.install_one(real, "desktop-ml5f3pj", "desktop-ml5f3pj", fake)
    assert (tmp_path / "run" / "router.py").exists()
    assert not any(c[0] == "scp" for c in fake.calls)
    assert fake.calls[-1][len(remote.SSH_OPTS) + 1] == "alex-pc"


def test_act_reports_a_failed_copy_and_a_stopped_router(cli, real):
    results = cli.act(real, "install", ["alex-pc"], "desktop-ml5f3pj", FakeClient(scp_code=1))
    assert "scp router.py" in results[0]["result"]["error"]
    assert cli.failed(results) == results

    def stopped(argv, timeout):
        return 0, remote.MARKER + json.dumps({"running": False, "error": "refused"})

    results = cli.act(real, "status", ["alex-pc"], "desktop-ml5f3pj", stopped)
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
        cli, "act", lambda m, a, hosts, here: [{"host": "alex-pc", "result": {"running": True}}]
    )
    assert cli.main(["status"]) == 0
    assert json.loads(cli.LOG.read_text(encoding="utf-8"))["ok"] is True


def test_write_log_overwrites(cli):
    cli.write_log({"a": 1})
    cli.write_log({"b": 2})
    assert json.loads(cli.LOG.read_text(encoding="utf-8")) == {"b": 2}
