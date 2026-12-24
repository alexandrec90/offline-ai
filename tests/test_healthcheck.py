"""`offline_ai.healthcheck` with stand-in servers and SSH, and `scripts/healthcheck.py`."""

from __future__ import annotations

import json
import socket
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import REPO_ROOT, load_script

from offline_ai import clients, healthcheck, manifest, remote
from offline_ai.healthcheck import FAIL, NOT_YET, OFF, OK, Reply, Result

OPENAI = json.dumps({"choices": [{"message": {"content": " ready "}}]}).encode()
ANTHROPIC = json.dumps({"content": [{"type": "text", "text": "ready"}]}).encode()


@pytest.fixture
def real():
    return manifest.load()


def marker(**facts) -> tuple[int, str]:
    return 0, remote.MARKER + json.dumps(facts)


def refuse(url, payload, timeout):
    raise ConnectionRefusedError("refused")


def all_up(url, payload, timeout):
    if url.endswith("/router/status"):
        return Reply(200, b'{"backends": [{"name": "main"}, {"name": "fallback"}]}')
    if payload is None:
        return Reply(200, b'{"status": "ok"}')
    return Reply(200, ANTHROPIC if url.endswith("/v1/messages") else OPENAI, "main")


# --- requests ---------------------------------------------------------------------------


def test_request_gets_posts_and_names_the_backend():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(503 if self.path == "/health" else 200)
            self.send_header("X-Offline-AI-Backend", "fallback")
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert healthcheck.request(f"{base}/health", None, 5) == Reply(503, b"", "fallback")
        assert healthcheck.request(f"{base}/v1/x", {"a": 1}, 5).body == b'{"a": 1}'
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(OSError):
        healthcheck.request(f"{base}/health", None, 1)


def test_request_turns_a_garbled_reply_into_an_oserror():
    with socket.create_server(("127.0.0.1", 0)) as listener:

        def garble():
            conn, _ = listener.accept()
            conn.recv(1024)
            conn.sendall(b"not http\r\n\r\n")
            conn.close()

        threading.Thread(target=garble, daemon=True).start()
        with pytest.raises(OSError, match="BadStatusLine"):
            healthcheck.request(f"http://127.0.0.1:{listener.getsockname()[1]}/", None, 5)


def test_guarded_turns_a_crash_into_that_checks_failure():
    def boom():
        raise ValueError("bad json")

    assert healthcheck.guarded("x", boom) == Result("x", FAIL, "ValueError: bad json")
    assert healthcheck.guarded("x", lambda: Result("x", OK)) == Result("x", OK)


# --- servers ----------------------------------------------------------------------------


def test_probe_script_lists_the_files_and_the_games(real):
    main = replace(real.roles["main"], yield_to=("D2R.exe",))
    script = healthcheck.probe_script(real, main)
    assert real.artifact(main.model).file in script
    assert "llama-server.exe" in script and "main.ps1" in script
    assert "Get-Process -Name 'D2R'" in script
    assert "Get-Process" not in healthcheck.probe_script(real, real.roles["embed"])


@pytest.mark.parametrize(
    ("reply", "state", "words"),
    [
        (marker(missing=[r"C:\offline-ai\models\m.gguf"], yielding=True), NOT_YET, "lacks m.gguf"),
        (marker(missing=[], yielding=True), FAIL, "while D2R.exe runs"),
        (marker(missing=[], yielding=False), FAIL, "installed on gpu-desktop, but: refused"),
        ((255, "timed out"), FAIL, "nor over SSH"),
    ],
)
def test_a_silent_server_is_explained(real, reply, state, words):
    main = replace(real.roles["main"], autostart=True, yield_to=("D2R.exe",))
    got = healthcheck.why_silent(
        real, main, "thin-laptop", OSError("refused"), lambda argv, t: reply
    )
    assert got.state == state and words in got.detail


@pytest.mark.parametrize(
    ("missing", "state", "words"),
    [([], OFF, "serve.py start --role main"), (["m.gguf"], NOT_YET, "lacks m.gguf")],
)
def test_a_silent_server_that_does_not_start_itself_is_off_not_broken(real, missing, state, words):
    reply = marker(missing=missing, yielding=True)
    got = healthcheck.why_silent(
        real, real.roles["main"], "thin-laptop", OSError("refused"), lambda argv, t: reply
    )
    assert got.state == state and words in got.detail


def test_check_routing_is_off_when_the_only_chat_model_installed_is(real):
    def placeholder(url, payload, timeout):
        return Reply(200, OPENAI, "placeholder")

    off = {"main": OFF, "fallback": NOT_YET}
    assert healthcheck.check_routing(real, off, placeholder).state == OFF
    broken = {"main": OFF, "fallback": FAIL}
    assert healthcheck.check_routing(real, broken, placeholder).state == FAIL


def test_a_silent_external_server_is_not_probed_for_our_files(real):
    ollama = replace(real.roles["fallback"], engine="external", model="qwen2.5-coder:7b")

    def runner(argv, timeout):
        raise AssertionError("an external engine's PC has none of our files to look for")

    got = healthcheck.why_silent(real, ollama, "gpu-desktop", OSError("refused"), runner)
    assert got.state == FAIL and "its own app on laptop" in got.detail


def test_this_pc_is_probed_without_ssh_and_another_with_it(real):
    calls = []

    def runner(argv, timeout):
        calls.append(argv[0])
        return marker(missing=["x"], yielding=False)

    for role in ("main", "fallback"):
        healthcheck.check_role(real, real.roles[role], "gpu-desktop", refuse, runner)
    assert calls == ["powershell", "ssh"]


@pytest.mark.parametrize(
    ("reply", "state", "words"),
    [
        (Reply(200, b'{"status": "ok"}'), OK, "100.64.0.3:8081"),
        (Reply(503, b""), FAIL, "still loading"),
        (Reply(400, b'{"error": "parsing"}'), FAIL, "HTTP 400, not llama-server's"),
        (Reply(200, b"<html>"), FAIL, "not llama-server's"),
    ],
)
def test_check_role_reads_health(real, reply, state, words):
    got = healthcheck.check_role(real, real.roles["fallback"], None, lambda u, p, t: reply)
    assert got.state == state and words in got.detail


def test_is_llama_health_wants_its_status():
    assert healthcheck.is_llama_health(b'{"status": "ok"}')
    for body in (b"", b"[]", b'{"Version": "4.48"}'):
        assert not healthcheck.is_llama_health(body)


def test_answer_text_reads_both_apis_and_refuses_the_rest():
    assert healthcheck.answer_text(healthcheck.CHAT_PATH, OPENAI) == "ready"
    assert healthcheck.answer_text(healthcheck.MESSAGES_PATH, ANTHROPIC) == "ready"
    for body in (b"[]", b"{}", b'{"choices": []}', b"<html>"):
        with pytest.raises(ValueError):
            healthcheck.answer_text(healthcheck.CHAT_PATH, body)


def test_ask_posts_one_short_prompt():
    seen = []
    healthcheck.ask(
        "http://h:1", "/v1/messages", "main", lambda *a: seen.append(a) or Reply(200, b"")
    )
    url, payload, _ = seen[0]
    assert url == "http://h:1/v1/messages"
    assert payload["model"] == "main" and payload["max_tokens"] == 16


def test_judge_answer_needs_text():
    path = healthcheck.CHAT_PATH
    empty = json.dumps({"choices": [{"message": {"content": None}}]}).encode()
    assert healthcheck.judge_answer("n", path, Reply(200, OPENAI)).state == OK
    assert healthcheck.judge_answer("n", path, Reply(200, empty)).detail == "empty answer"
    assert "HTTP 400" in healthcheck.judge_answer("n", path, Reply(400, b"no")).detail


def test_check_chat_asks_the_roles_own_server(real):
    seen = []

    def server(url, payload, timeout):
        seen.append(url)
        return all_up(url, payload, timeout)

    got = healthcheck.check_chat(real, real.roles["fallback"], "/v1/messages", server)
    assert got.state == OK and got.name == "fallback /v1/messages"
    assert seen == ["http://100.64.0.3:8081/v1/messages"]


def test_check_servers_prompts_only_the_chat_servers_that_are_up(real):
    results, states = healthcheck.check_servers(real, None, all_up)
    assert states == dict.fromkeys(real.roles, OK)
    names = [r.name for r in results]
    assert "main /v1/messages" in names and "fallback /v1/chat/completions" in names
    assert "embed /v1/messages" not in names
    assert {r.state for r in results} == {OK}

    results, states = healthcheck.check_servers(
        real, None, refuse, lambda argv, t: marker(missing=["m.gguf"], yielding=False)
    )
    assert len(results) == len(real.roles) and set(states.values()) == {NOT_YET}


# --- the router and the clients ---------------------------------------------------------


def test_check_router_tells_not_installed_from_not_answering(real, tmp_path):
    assert healthcheck.check_router(real, tmp_path, refuse).state == NOT_YET
    (tmp_path / "router.py").write_text("", encoding="utf-8")
    assert healthcheck.check_router(real, tmp_path, refuse).state == FAIL
    up = healthcheck.check_router(real, tmp_path, all_up)
    assert up.state == OK and up.detail.endswith("main, fallback")
    assert healthcheck.check_router(real, tmp_path, lambda *a: Reply(404, b"")).state == FAIL


def test_check_routing_fails_on_502_only_when_a_server_is_installed(real):
    def nobody(url, payload, timeout):
        return Reply(502, b"no backend answered")

    none, one = {"main": NOT_YET, "fallback": NOT_YET}, {"main": NOT_YET, "fallback": FAIL}
    assert healthcheck.check_routing(real, none, nobody).state == NOT_YET
    assert healthcheck.check_routing(real, one, nobody).state == FAIL
    routed = healthcheck.check_routing(real, one, all_up)
    assert routed.state == OK and "main answered" in routed.detail
    asked = []
    healthcheck.check_routing(real, one, lambda u, p, t: asked.append((u, p)) or all_up(u, p, t))
    assert asked[0][0] == "http://127.0.0.1:8090/chat/v1/chat/completions"
    assert asked[0][1]["model"] == "chat", "clients name the endpoint, never a model"


def test_a_placeholder_answer_is_never_an_ok(real):
    def stand_in(url, payload, timeout):
        return Reply(200, OPENAI, "placeholder")

    none, one = {"main": NOT_YET, "fallback": NOT_YET}, {"main": NOT_YET, "fallback": FAIL}
    waiting = healthcheck.check_routing(real, none, stand_in)
    assert waiting.state == NOT_YET and "no chat model is installed" in waiting.detail
    broken = healthcheck.check_routing(real, one, stand_in)
    assert broken.state == FAIL and "every chat server is down" in broken.detail


def test_urls_in_finds_servers_not_schemas():
    data = {"$schema": "https://x/y", "a": [{"b": "http://h:1/v1"}], "c": 3}
    assert healthcheck.urls_in(data) == ["http://h:1/v1"]


def test_endpoints_cover_every_role_and_the_router(real):
    known = healthcheck.endpoints(real, dict.fromkeys(real.roles, OK), FAIL)
    assert known["127.0.0.1:8090"] == FAIL and known["100.64.0.2:8012"] == OK


def test_a_client_is_as_good_as_the_worst_server_it_points_at():
    text = json.dumps({"chat": "http://a:1/v1", "embed": "http://b:2"})

    def state(**known):
        return healthcheck.check_client("x.json", text, {"a:1": OK, "b:2": OK, **known})

    assert state().state == OK
    assert state(**{"b:2": NOT_YET}).state == NOT_YET
    assert state(**{"a:1": FAIL, "b:2": NOT_YET}).state == FAIL
    assert "b:2" in healthcheck.check_client("x.json", text, {"a:1": OK}).detail


def test_the_committed_clients_pass_when_everything_is_up_and_a_lost_one_fails(real, tmp_path):
    known = healthcheck.endpoints(real, dict.fromkeys(real.roles, OK), OK)
    results = healthcheck.check_clients(REPO_ROOT / "clients", known)
    assert [r.state for r in results] == [OK] * len(clients.FILES)
    assert {r.state for r in healthcheck.check_clients(tmp_path, known)} == {FAIL}


# --- the report and the script ----------------------------------------------------------


def test_summary_and_format():
    rows = [Result("a", OK), Result("b", NOT_YET, "later")]
    assert healthcheck.summary(rows)["ok"] is True
    result = healthcheck.summary([*rows, Result("c", FAIL, "down")])
    assert result["ok"] is False and result["counts"] == {OK: 1, FAIL: 1, NOT_YET: 1, OFF: 0}
    assert [p["name"] for p in result["problems"]] == ["c"]
    assert healthcheck.format_result(rows[1]).split() == [NOT_YET, "b", "later"]


@pytest.fixture
def cli(tmp_path, monkeypatch):
    module = load_script("healthcheck")
    monkeypatch.setattr(module, "LOG", tmp_path / "logs" / "healthcheck.json")
    return module


def test_collect_runs_every_check_in_order(cli, real, monkeypatch, tmp_path):
    monkeypatch.setattr(
        cli.healthcheck,
        "check_servers",
        lambda m, here: ([Result("main /health", OK)], dict.fromkeys(m.roles, OK)),
    )
    monkeypatch.setattr(cli.healthcheck, "check_router", lambda m, d: Result("router", OK))
    monkeypatch.setattr(cli.healthcheck, "check_routing", lambda m, s: Result("routing", OK))
    monkeypatch.setattr(cli.mirror_check, "check_mirrors", lambda root: [Result("pip", NOT_YET)])
    names = [r.name for r in cli.collect(real, None)]
    assert names[:3] == ["main /health", "router", "routing"] and names[-1] == "pip"

    monkeypatch.setattr(cli.healthcheck, "check_router", lambda m, d: Result("router", FAIL))
    assert "routing" not in [r.name for r in cli.collect(real, None)]


@pytest.mark.parametrize(("state", "code"), [(OK, 0), (NOT_YET, 0), (FAIL, 1)])
def test_main_exit_code_and_artifact(cli, monkeypatch, capsys, state, code):
    monkeypatch.setattr(cli, "collect", lambda m, here: [Result("a", state, "why")])
    assert cli.main([]) == code
    logged = json.loads(cli.LOG.read_text(encoding="utf-8"))
    assert logged["all"] == [{"name": "a", "state": state, "detail": "why"}]
    assert f"1 {state}" in capsys.readouterr().out


def test_main_writes_the_artifact_for_a_broken_manifest(cli, tmp_path):
    bad = tmp_path / "models.toml"
    bad.write_text("schema = 9", encoding="utf-8")
    assert cli.main(["--manifest", str(bad)]) == 2
    assert "schema" in json.loads(cli.LOG.read_text(encoding="utf-8"))["error"]


def test_build_parser_defaults_to_the_committed_manifest(cli):
    assert cli.build_parser().parse_args([]).manifest == manifest.MANIFEST_PATH


def test_write_log_makes_the_folder(cli):
    cli.write_log({"ok": True})
    assert json.loads(cli.LOG.read_text(encoding="utf-8")) == {"ok": True}
