"""Does each installed piece work, with no internet? Servers, router, client configs.

Every check returns a `Result` in one of four states. A piece that was never put on its
PC (weights not downloaded, a mirror not fetched) is `not-yet-installed`, and a silent
server whose role has `autostart = false` is `off`; neither is a failure. A piece that is
there and does not work is `fail`. The mirrors' checks are in `offline_ai.mirror_check`.

Requests go through `http.client`, which reads no proxy setting: nothing here leaves the
LAN, whatever the PC is configured to do.
"""

from __future__ import annotations

import http.client
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import urlsplit

from offline_ai import clients, remote, router_deploy, serve
from offline_ai.manifest import CHAT, PLACEHOLDER, Manifest, Role, remote_path

OK = "ok"
FAIL = "fail"
NOT_YET = "not-yet-installed"
OFF = "off"

QUICK = 5.0
ANSWER = 300.0  # the CPU fallback reads a prompt slowly, and main may still be paging in
SSH_TIMEOUT = 60.0
PROMPT = "Reply with the single word: ready"
CHAT_PATH = "/v1/chat/completions"
MESSAGES_PATH = "/v1/messages"


@dataclass(frozen=True)
class Result:
    name: str
    state: str
    detail: str = ""


@dataclass(frozen=True)
class Reply:
    status: int
    body: bytes
    backend: str = ""  # which server the router handed the request to


Http = Callable[[str, dict[str, Any] | None, float], Reply]


def request(url: str, payload: dict[str, Any] | None, timeout: float) -> Reply:
    """GET `url`, or POST `payload` to it. Raises OSError when nothing answers."""
    parts = urlsplit(url)
    conn = http.client.HTTPConnection(parts.hostname or "", parts.port or 80, timeout=QUICK)
    try:
        conn.connect()
        if conn.sock is not None:
            conn.sock.settimeout(timeout)
        if payload is None:
            conn.request("GET", parts.path)
        else:
            headers = {"Content-Type": "application/json"}
            conn.request("POST", parts.path, json.dumps(payload).encode(), headers)
        resp = conn.getresponse()
        return Reply(resp.status, resp.read(), resp.getheader("X-Offline-AI-Backend") or "")
    except http.client.HTTPException as exc:
        raise OSError(f"{type(exc).__name__}: {exc}") from exc
    finally:
        conn.close()


def guarded(name: str, check: Callable[[], Result]) -> Result:
    """Run one check; whatever goes wrong in it fails that check and no other."""
    try:
        return check()
    except (OSError, ValueError, remote.RemoteError) as exc:
        return Result(name, FAIL, f"{type(exc).__name__}: {exc}")


def probe_script(m: Manifest, role: Role) -> str:
    """Which of the role's files its PC lacks, and whether a game has it stopped."""
    files = (
        remote_path(m, m.artifact(role.model)),
        serve.server_exe(m, role.host),
        serve.launcher_path(m, role),
    )
    listed = ",".join(remote.ps_quote(f) for f in files)
    games = ",".join(remote.ps_quote(PureWindowsPath(y).stem) for y in role.yield_to)
    busy = f"@(Get-Process -Name {games} -ErrorAction SilentlyContinue).Count -gt 0"
    return (
        f"$m=@();foreach ($p in @({listed})) {{if (-not (Test-Path -LiteralPath $p)) {{$m+=$p}}}};"
        f"$y={busy if games else '$false'};" + remote.emit("@{missing=$m;yielding=$y}")
    )


def why_silent(
    m: Manifest, role: Role, here: str | None, error: OSError, runner: remote.Runner
) -> Result:
    """A server that does not answer: never installed, stopped for a game, or broken."""
    name = f"{role.name} /health"
    if not serve.launched(role):
        return Result(name, FAIL, f"{error}; its own app on {role.host} serves it, not offline-ai")
    rt = remote.Here() if role.host == here else remote.route(m, role.host, here)
    try:
        found = remote.run_ps(rt, probe_script(m, role), SSH_TIMEOUT, runner)
    except remote.RemoteError as exc:
        return Result(name, FAIL, f"{role.host} does not answer, nor over SSH: {exc}")
    facts = found if isinstance(found, dict) else {}
    if missing := facts.get("missing"):
        names = ", ".join(PureWindowsPath(p).name for p in missing)
        return Result(name, NOT_YET, f"{role.host} lacks {names}")
    if not role.autostart:
        start = f"python scripts/serve.py start --role {role.name}"
        return Result(name, OFF, f"runs only once started: {start}")
    if facts.get("yielding"):
        games = ", ".join(role.yield_to)
        return Result(name, FAIL, f"stopped on purpose while {games} runs; it restarts after")
    return Result(name, FAIL, f"installed on {role.host}, but: {error}")


def check_role(
    m: Manifest,
    role: Role,
    here: str | None,
    http_call: Http = request,
    runner: remote.Runner = remote.run_cmd,
) -> Result:
    name, url = f"{role.name} /health", clients.role_url(m, role.name)
    try:
        reply = http_call(f"{url}/health", None, QUICK)
    except OSError as exc:
        return why_silent(m, role, here, exc, runner)
    if reply.status == 503:
        return Result(name, FAIL, f"{url}: still loading the model")
    if reply.status == 200 and is_llama_health(reply.body):
        return Result(name, OK, url)
    # A port another program holds answers too: SeaweedFS once had main's.
    return Result(name, FAIL, f"{url}: HTTP {reply.status}, not llama-server's /health answer")


def is_llama_health(body: bytes) -> bool:
    """llama-server says `{"status": "ok"}` once its model is loaded."""
    try:
        data = json.loads(body)
    except ValueError:
        return False
    return isinstance(data, dict) and data.get("status") == "ok"


def answer_text(path: str, body: bytes) -> str:
    """The generated text in an OpenAI or an Anthropic reply. Raises ValueError."""
    try:
        data = json.loads(body)
        if path == MESSAGES_PATH:
            return "".join(b.get("text", "") for b in data["content"]).strip()
        return (data["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError(f"not a chat reply: {body[:200]!r}") from exc


def ask(base: str, path: str, model: str, http_call: Http) -> Reply:
    payload = {
        "model": model,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": PROMPT}],
    }
    return http_call(base + path, payload, ANSWER)


def judge_answer(name: str, path: str, reply: Reply) -> Result:
    if reply.status != 200:
        return Result(name, FAIL, f"HTTP {reply.status}: {reply.body[:200]!r}")
    text = answer_text(path, reply.body)
    by = f"{reply.backend} answered " if reply.backend else "answered "
    return Result(name, OK, by + repr(text[:60])) if text else Result(name, FAIL, "empty answer")


def check_chat(m: Manifest, role: Role, path: str, http_call: Http = request) -> Result:
    """One prompt straight to one chat server, through one of its two APIs."""
    reply = ask(clients.role_url(m, role.name), path, role.name, http_call)
    return judge_answer(f"{role.name} {path}", path, reply)


def check_servers(
    m: Manifest,
    here: str | None,
    http_call: Http = request,
    runner: remote.Runner = remote.run_cmd,
) -> tuple[list[Result], dict[str, str]]:
    """Every role's `/health`, a prompt to each chat server that is up, and role -> state."""
    results: list[Result] = []
    states: dict[str, str] = {}
    for role in m.roles.values():
        health = guarded(
            f"{role.name} /health", partial(check_role, m, role, here, http_call, runner)
        )
        results.append(health)
        states[role.name] = health.state
        if health.state != OK or role.name not in m.chain(CHAT):
            continue
        for path in (CHAT_PATH, MESSAGES_PATH):
            check = partial(check_chat, m, role, path, http_call)
            results.append(guarded(f"{role.name} {path}", check))
    return results, states


def check_router(m: Manifest, run_dir: Path, http_call: Http = request) -> Result:
    name, url = "router /router/status", router_deploy.router_url(m)
    try:
        reply = http_call(f"{url}/router/status", None, QUICK)
    except OSError as exc:
        if not (run_dir / "router.py").exists():
            return Result(name, NOT_YET, "run: python scripts/router.py install")
        return Result(name, FAIL, f"installed, but {url} does not answer: {exc}")
    if reply.status != 200:
        return Result(name, FAIL, f"HTTP {reply.status}")
    backends = [b["name"] for b in json.loads(reply.body).get("backends", [])]
    return Result(name, OK, f"{url} -> {', '.join(backends)}")


def check_routing(m: Manifest, states: Mapping[str, str], http_call: Http = request) -> Result:
    """One prompt through the router, whichever chat server ends up answering it."""
    name = f"router {CHAT_PATH}"
    reply = ask(clients.endpoint_url(m, CHAT), CHAT_PATH, CHAT, http_call)
    found = {states.get(r.name) for r in m.local_chain(CHAT)}
    none_installed = found == {NOT_YET}
    placeholder = reply.backend in m.providers and m.providers[reply.backend].kind == PLACEHOLDER
    if placeholder:
        # The router works and the clients get an answer, but no model gave it.
        if OFF in found and found <= {OFF, NOT_YET}:
            return Result(name, OFF, "only the placeholder answers: the chat model is off")
        if none_installed:
            return Result(name, NOT_YET, "only the placeholder answers: no chat model is installed")
        return Result(name, FAIL, "only the placeholder answered: every chat server is down")
    if reply.status == 502 and none_installed:
        return Result(name, NOT_YET, "no chat server is installed for it to reach")
    return judge_answer(name, CHAT_PATH, reply)


def urls_in(value: object) -> list[str]:
    """Every http:// string in a parsed config. An https:// one is a schema, not a server."""
    if isinstance(value, str):
        return [value] if value.startswith("http://") else []
    children = list(value.values()) if isinstance(value, dict) else value
    if not isinstance(children, list):
        return []
    return [u for child in children for u in urls_in(child)]


def endpoints(m: Manifest, states: Mapping[str, str], router_state: str) -> dict[str, str]:
    """host:port -> the state its own check found, for everything a client may point at."""
    found = {urlsplit(clients.role_url(m, r)).netloc: states[r] for r in m.roles}
    found[urlsplit(router_deploy.router_url(m)).netloc] = router_state
    return found


def check_client(rel: str, text: str, known: Mapping[str, str]) -> Result:
    """A config is as good as the worst server it points at."""
    name = f"client {rel}"
    data = json.loads(text) if rel.endswith(".json") else clients.parse_yaml(text)
    targets = list(dict.fromkeys(urlsplit(u).netloc for u in urls_in(data)))
    if unknown := [t for t in targets if t not in known]:
        return Result(name, FAIL, f"points at {', '.join(unknown)}, which models.toml has not")
    for state, words in (
        (FAIL, "does not answer"),
        (NOT_YET, "is not installed yet"),
        (OFF, "is off until started"),
    ):
        if hit := [t for t in targets if known[t] == state]:
            return Result(name, state, f"{', '.join(hit)} {words}")
    return Result(name, OK, f"parses; reaches {', '.join(targets)}" if targets else "parses")


def check_clients(folder: Path, known: Mapping[str, str]) -> list[Result]:
    def read_and_check(rel: str) -> Result:
        return check_client(rel, (folder / rel).read_text(encoding="utf-8"), known)

    return [
        guarded(f"client {f.repo_path}", partial(read_and_check, f.repo_path))
        for f in clients.FILES
    ]


def summary(results: Sequence[Result]) -> dict[str, Any]:
    counts = {s: sum(r.state == s for r in results) for s in (OK, FAIL, NOT_YET, OFF)}
    return {
        "ok": counts[FAIL] == 0,
        "counts": counts,
        "problems": [vars(r) for r in results if r.state == FAIL],
        "all": [vars(r) for r in results],
    }


def format_result(r: Result) -> str:
    return f"{r.state:17}  {r.name:40}  {r.detail}".rstrip()
