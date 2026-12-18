"""`offline_ai.evals` and `scripts/eval.py`: tasks, scoring, targets, and a run against a
fake OpenAI-compatible server on 127.0.0.1."""

from __future__ import annotations

import json
import socket
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
from conftest import load_script, manifest_data

from offline_ai import evals, manifest

CODE_TASK = '''
id = "add"
title = "Add two numbers"
prompt = "Write add(a, b)."
check = """
from solution import add
assert add(2, 3) == 5
"""
reference = """
```python
def add(a, b):
    return a + b
```
"""
'''
RUBRIC_TASK = """
id = "why"
kind = "rubric"
prompt = "Why?"
keywords = [["none", "null"], "start"]
max_words = 20
"""


def write_task(directory: Path, name: str, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


# --- tasks -----------------------------------------------------------------------------


def test_load_tasks_reads_both_dirs_in_name_order_and_skips_a_missing_one(tmp_path):
    write_task(tmp_path / "tasks", "b.toml", CODE_TASK)
    write_task(tmp_path / "local", "a.toml", RUBRIC_TASK)
    tasks = evals.load_tasks([tmp_path / "tasks", tmp_path / "local", tmp_path / "nope"])
    assert [t.id for t in tasks] == ["add", "why"]
    code, rubric = tasks
    assert code.kind == evals.CODE and "add(2, 3)" in code.check and code.source == "b.toml"
    assert code.timeout == evals.DEFAULT_CHECK_TIMEOUT and code.title == "Add two numbers"
    assert rubric.keywords == (("none", "null"), ("start",)) and rubric.max_words == 20
    assert rubric.title == "why"


def test_load_tasks_filters_by_id_and_names_an_unknown_one(tmp_path):
    write_task(tmp_path, "a.toml", CODE_TASK)
    write_task(tmp_path, "b.toml", RUBRIC_TASK)
    assert [t.id for t in evals.load_tasks([tmp_path], only=["why"])] == ["why"]
    with pytest.raises(evals.EvalError, match="no task 'other'"):
        evals.load_tasks([tmp_path], only=["other"])


def test_a_duplicate_id_across_dirs_is_refused(tmp_path):
    write_task(tmp_path / "tasks", "a.toml", CODE_TASK)
    write_task(tmp_path / "local", "mine.toml", CODE_TASK)
    with pytest.raises(evals.EvalError, match=r"both a\.toml and mine\.toml"):
        evals.load_tasks([tmp_path / "tasks", tmp_path / "local"])


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"prompt": "x", "check": "y"}, "`id` is required"),
        ({"id": "t", "prompt": " ", "check": "y"}, "`prompt` is required"),
        ({"id": "t", "prompt": "x", "kind": "essay"}, "kind 'essay'"),
        ({"id": "t", "prompt": "x"}, "needs `check`"),
        ({"id": "t", "prompt": "x", "kind": "rubric"}, "needs `keywords`"),
        ({"id": "t", "prompt": "x", "kind": "rubric", "keywords": [[1]]}, "each keyword group"),
        ({"id": "t", "prompt": "x", "check": "y", "timeout": 0}, "`timeout`"),
    ],
)
def test_parse_task_errors_name_the_file(raw, message):
    with pytest.raises(evals.EvalError, match=message) as info:
        evals.parse_task(raw, "t.toml")
    assert str(info.value).startswith("t.toml: ")


def test_load_task_reports_bad_toml(tmp_path):
    with pytest.raises(evals.EvalError, match=r"^bad\.toml: "):
        evals.load_task(write_task(tmp_path, "bad.toml", "id = "))


def test_the_committed_tasks_load_and_each_reference_passes_its_check():
    tasks = evals.load_tasks([evals.TASKS_DIR])
    assert len(tasks) >= 8
    assert {t.kind for t in tasks} == evals.KINDS
    for task in tasks:
        assert task.reference, f"{task.id} has no reference answer"
        verdict = evals.score(task, task.reference)
        assert verdict.passed, f"{task.id}: {verdict.detail}"


def test_the_committed_code_checks_reject_an_empty_answer():
    for task in evals.load_tasks([evals.TASKS_DIR]):
        if task.kind == evals.CODE:
            assert not evals.score(task, "```python\npass\n```").passed, task.id


# --- extraction and scoring ------------------------------------------------------------


def test_extract_code_takes_the_longest_python_block():
    reply = (
        "Here:\n```python\nx = 1\n```\nand usage\n```py\ndef f():\n    return 2\n```\n"
        "```bash\nlong shell commands that are not python at all\n```"
    )
    assert evals.extract_code(reply) == "def f():\n    return 2\n"


def test_extract_code_accepts_an_untagged_block_and_skips_think():
    reply = "<think>\n```python\nthe draft that is much longer than the answer\n```\n</think>\n```\ny = 2\n```"
    assert evals.extract_code(reply) == "y = 2\n"


def test_extract_code_without_a_block_is_none():
    assert evals.extract_code("def f(): return 1") is None
    assert evals.extract_code("```text\nhello\n```") is None


def test_run_check_passes():
    verdict = evals.run_check(
        "def f():\n    return 1\n", "from solution import f\nassert f() == 1\n", 30
    )
    assert verdict == evals.Verdict(True, "check passed")


def test_run_check_fails_with_the_assertion():
    verdict = evals.run_check(
        "def f():\n    return 2\n", "from solution import f\nassert f() == 1, 'want 1'\n", 30
    )
    assert not verdict.passed and "want 1" in verdict.detail


def test_run_check_kills_a_run_past_its_timeout():
    verdict = evals.run_check("import time\ntime.sleep(60)\n", "import solution\n", 1)
    assert verdict == evals.Verdict(False, "timeout after 1s")


def test_run_check_runs_in_a_fresh_dir_without_this_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SOME_API_KEY", "secret")
    monkeypatch.chdir(tmp_path)
    check = (
        "import os, pathlib\n"
        "assert 'SOME_API_KEY' not in os.environ\n"
        "assert sorted(p.name for p in pathlib.Path('.').iterdir() if p.suffix == '.py') == ['check.py', 'solution.py']\n"
        "pathlib.Path('left.txt').write_text('x')\n"
    )
    assert evals.run_check("", check, 30).passed
    assert not (tmp_path / "left.txt").exists()


def test_check_env_keeps_only_what_python_needs():
    env = evals.check_env({"PATH": "p", "SYSTEMROOT": "s", "OPENAI_API_KEY": "k"}, "home-dir")
    assert env["PATH"] == "p" and env["SYSTEMROOT"] == "s" and "OPENAI_API_KEY" not in env
    assert env["HOME"] == env["USERPROFILE"] == "home-dir" and env["PYTHONUTF8"] == "1"


def test_task_defaults():
    task = evals.Task("t", "T", evals.RUBRIC, "why?")
    assert (task.check, task.keywords, task.max_words, task.reference) == ("", (), 0, "")
    assert task.timeout == evals.DEFAULT_CHECK_TIMEOUT


def test_http_post_refuses_a_non_http_url():
    with pytest.raises(ValueError, match="not an http"):
        evals.http_post("file:///etc/passwd", b"{}", {}, 1)


def test_score_rubric_needs_every_group_and_respects_max_words():
    groups = [["none", "null"], ["start"]]
    assert evals.score_rubric("It returns None at the START.", groups).passed
    missing = evals.score_rubric("It returns None.", groups)
    assert not missing.passed and missing.detail == "missing: start"
    long = evals.score_rubric("none start " * 20, groups, max_words=10)
    assert not long.passed and "40 words" in long.detail
    assert evals.score_rubric("<think>null start</think>nothing", groups).detail.startswith(
        "missing"
    )


def test_score_a_code_task_without_a_block_fails():
    task = evals.parse_task({"id": "t", "prompt": "x", "check": "pass"}, "t.toml")
    assert evals.score(task, "no code here") == evals.Verdict(
        False, "no fenced python block in the reply"
    )


# --- targets ---------------------------------------------------------------------------


@pytest.fixture
def m() -> manifest.Manifest:
    data = manifest_data()
    data["roles"]["ext"] = {
        "host": "far-pc",
        "engine": "external",
        "model": "coder:7b",
        "port": 11434,
    }
    return manifest.parse(data)


def test_router_and_role_targets(m):
    router = evals.router_target(m)
    assert (router.name, router.model) == ("router", "chat")
    assert router.url == f"http://127.0.0.1:{m.router_port}/chat/v1"
    main = evals.role_target(m, "main")
    assert (main.name, main.url, main.model) == ("role:main", "http://100.1.1.1:8080/v1", "main")
    assert evals.role_target(m, "ext").model == "coder:7b"
    with pytest.raises(evals.EvalError, match="no role 'nope'"):
        evals.role_target(m, "nope")


def test_url_and_resolved_targets(m):
    t = evals.url_target("http://127.0.0.1:8099/v1/", "cand", "CAND_KEY")
    assert t == evals.Target(
        "cand@http://127.0.0.1:8099/v1/", "http://127.0.0.1:8099/v1", "cand", "CAND_KEY"
    )
    assert evals.url_target("https://x/v1", "m", name="cloud").name == "cloud"
    with pytest.raises(evals.EvalError, match="not an http"):
        evals.url_target("ftp://x", "m")
    with pytest.raises(evals.EvalError, match="needs --model"):
        evals.url_target("http://x/v1", "")
    assert evals.resolve_target(m, "router").name == "router"
    assert evals.resolve_target(m, "main").name == "role:main"
    assert evals.resolve_target(m, "http://h/v1", "x").model == "x"


def test_api_key_is_read_from_the_named_variable():
    t = evals.Target("cloud", "https://x/v1", "m", "CLOUD_KEY")
    assert evals.api_key(t, {"CLOUD_KEY": "k"}) == "k"
    assert evals.api_key(evals.Target("local", "http://x/v1", "m"), {}) == ""
    with pytest.raises(evals.EvalError, match=r"\$CLOUD_KEY is not set"):
        evals.api_key(t, {})


# --- sending ---------------------------------------------------------------------------


def test_request_body_is_temperature_zero_with_the_target_model():
    task = evals.parse_task({"id": "t", "prompt": "do it", "check": "pass"}, "t.toml")
    body = json.loads(evals.request_body(evals.Target("x", "http://h/v1", "cand"), task, 99))
    assert body["model"] == "cand" and body["temperature"] == 0 and body["max_tokens"] == 99
    assert body["messages"][-1] == {"role": "user", "content": "do it"} and body["stream"] is False


def test_parse_reply_prefers_llama_server_timings():
    data = {"choices": [{"message": {"content": "hi"}}], "usage": {"completion_tokens": 10}}
    assert evals.parse_reply(data, 2.0) == evals.Reply("hi", 2.0, 10, 5.0)
    data["timings"] = {"predicted_per_second": 31.234}
    assert evals.parse_reply(data, 2.0).tokens_per_second == 31.23
    assert evals.parse_reply({}, 1.0) == evals.Reply("", 1.0, 0, 0.0)


def test_ask_sends_the_key_and_reports_a_failed_request():
    seen = {}

    def post(url, body, headers, timeout):
        seen.update(url=url, headers=headers)
        return {"choices": [{"message": {"content": "ok"}}]}

    task = evals.parse_task({"id": "t", "prompt": "x", "check": "pass"}, "t.toml")
    target = evals.Target("x", "http://h/v1", "m")
    assert evals.ask(target, task, "k", post).text == "ok"
    assert seen["url"] == "http://h/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer k"
    evals.ask(target, task, "", post)
    assert "Authorization" not in seen["headers"]

    def refuse(*_):
        raise urllib.error.URLError("refused")

    reply = evals.ask(target, task, "", refuse)
    assert reply.error.startswith("URLError") and reply.text == ""


# --- reporting -------------------------------------------------------------------------


def result(
    task: str, target: str, passed: bool, seconds: float = 1.0, tps: float = 10.0, error: str = ""
):
    return evals.TaskResult(task, target, passed, "", seconds, 5, tps, error)


def test_summarize_puts_targets_side_by_side():
    runs = {
        "new": [result("a", "new", True, 2.0, 20.0), result("b", "new", True, 4.0, 0.0)],
        "old": [result("a", "old", False, 1.0, 10.0, "boom")],
    }
    summary = evals.summarize(runs)
    assert summary["targets"]["new"] == {
        "passed": 2,
        "total": 2,
        "errors": 0,
        "median_seconds": 3.0,
        "mean_tokens_per_second": 20.0,
    }
    assert summary["targets"]["old"]["errors"] == 1
    assert summary["tasks"] == [
        {
            "task": "a",
            "new": {"passed": True, "seconds": 2.0},
            "old": {"passed": False, "seconds": 1.0},
        },
        {"task": "b", "new": {"passed": True, "seconds": 4.0}, "old": None},
    ]
    table = evals.format_summary(summary)
    assert "pass 2.0s" in table and "FAIL 1.0s" in table and "2/2, 20.0 tok/s" in table
    assert table.splitlines()[2].split()[-1] == "-"


def test_target_summary_of_nothing():
    assert evals.target_summary([])["median_seconds"] == 0


def test_format_plan_names_tasks_and_where_keys_come_from():
    task = evals.parse_task({"id": "t", "prompt": "x", "check": "pass"}, "t.toml")
    plan = evals.format_plan([task], [evals.Target("cloud", "https://x/v1", "m", "CLOUD_KEY")])
    assert "1 tasks:" in plan and "t.toml" in plan and "key from $CLOUD_KEY" in plan


# --- a fake OpenAI-compatible server ---------------------------------------------------


def fake_openai(answers: dict[str, str]):
    """Answers each request by the first key found in its user prompt."""

    class Handler(BaseHTTPRequestHandler):
        seen: ClassVar[list[dict]] = []

        def log_message(self, *args):
            return

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            Handler.seen.append(
                {"path": self.path, "body": body, "auth": self.headers.get("Authorization")}
            )
            prompt = body["messages"][-1]["content"]
            text = next((a for k, a in answers.items() if k in prompt), "I do not know.")
            data = json.dumps(
                {
                    "choices": [{"message": {"role": "assistant", "content": text}}],
                    "usage": {"completion_tokens": 12},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


@pytest.fixture
def serve():
    servers: list[ThreadingHTTPServer] = []

    def start(handler) -> str:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_address[1]}/v1"

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def test_http_post_against_a_fake_server(serve):
    url = serve(fake_openai({"x": "y"}))
    data = evals.http_post(
        f"{url}/chat/completions",
        json.dumps({"messages": [{"content": "x"}]}).encode(),
        {"Content-Type": "application/json"},
        10,
    )
    assert data["choices"][0]["message"]["content"] == "y"


def test_run_target_scores_each_task_and_reports_progress(serve, tmp_path):
    write_task(tmp_path, "a.toml", CODE_TASK)
    write_task(tmp_path, "b.toml", RUBRIC_TASK)
    tasks = evals.load_tasks([tmp_path])
    handler = fake_openai({"add(a, b)": tasks[0].reference, "Why": "None, at the start."})
    target = evals.Target("fake", serve(handler), "cand")
    seen: list[str] = []
    results = evals.run_target(target, tasks, "", progress=lambda r: seen.append(r.task))
    assert [(r.task, r.passed) for r in results] == [("add", True), ("why", True)]
    assert seen == ["add", "why"] and results[0].completion_tokens == 12
    assert handler.seen[0]["path"] == "/v1/chat/completions" and handler.seen[0]["auth"] is None


# --- scripts/eval.py -------------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, monkeypatch):
    mod = load_script("eval")
    monkeypatch.setattr(mod, "LOG", tmp_path / "logs" / "eval.json")
    monkeypatch.setattr(mod, "game_running", lambda args: None)
    tasks = tmp_path / "tasks"
    write_task(tasks, "a.toml", CODE_TASK)
    write_task(tasks, "b.toml", RUBRIC_TASK)
    mod.test_tasks = tasks
    return mod


def read_log(cli) -> dict:
    return json.loads(cli.LOG.read_text(encoding="utf-8"))


def test_dry_run_lists_tasks_and_targets_and_sends_nothing(cli, capsys):
    assert cli.main(["--tasks-dir", str(cli.test_tasks), "--against", "fallback"]) == 0
    out = capsys.readouterr().out
    assert "2 tasks:" in out and "router" in out and "role:fallback" in out and "dry run" in out
    log = read_log(cli)
    assert log["action"] == "plan" and log["tasks"] == ["add", "why"]
    assert [t["name"] for t in log["targets"]] == ["router", "role:fallback"]


def test_dry_run_of_the_committed_tasks(cli, capsys):
    assert cli.main([]) == 0
    assert read_log(cli)["tasks"] == [t.id for t in evals.load_tasks()]


def test_targets_pick_the_candidate_then_the_comparison(cli):
    m = manifest.load()
    parse = cli.build_parser().parse_args
    assert [t.name for t in cli.targets(parse(["--role", "main"]), m)] == ["role:main"]
    chosen = cli.targets(parse(["--url", "http://h/v1", "--model", "c", "--against", "router"]), m)
    assert [t.name for t in chosen] == ["c@http://h/v1", "router"]
    with pytest.raises(evals.EvalError, match="same target"):
        cli.targets(parse(["--against", "router"]), m)


def test_a_bad_target_or_missing_key_writes_the_error(cli, capsys):
    assert cli.main(["--role", "nope"]) == 2
    assert read_log(cli)["action"] == "error" and "no role 'nope'" in capsys.readouterr().err
    args = ["--go", "--url", "http://h/v1", "--model", "m", "--key-env", "EVAL_TEST_UNSET_KEY"]
    assert cli.main(args) == 2
    assert "$EVAL_TEST_UNSET_KEY is not set" in read_log(cli)["error"]


def test_go_compares_two_servers_and_writes_the_artifact(cli, serve, capsys, monkeypatch):
    tasks = evals.load_tasks([cli.test_tasks])
    good = fake_openai({"add(a, b)": tasks[0].reference, "Why": "None, at the start."})
    poor = fake_openai({"add(a, b)": "```python\ndef add(a, b):\n    return a - b\n```"})
    monkeypatch.setenv("EVAL_TEST_KEY", "k")
    args = ["--go", "--tasks-dir", str(cli.test_tasks), "--url", serve(good), "--model", "cand"]
    args += [
        "--name",
        "cand",
        "--key-env",
        "EVAL_TEST_KEY",
        "--against",
        serve(poor),
        "--against-model",
        "old",
    ]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "2/2" in out and "0/2" in out and "ok; see" in out
    log = read_log(cli)
    assert log["ok"] and log["summary"]["targets"]["cand"]["passed"] == 2
    assert [r["passed"] for r in log["results"]["cand"]] == [True, True]
    old_name = next(n for n in log["results"] if n != "cand")
    assert not any(r["passed"] for r in log["results"][old_name])
    assert "return a - b" in log["results"][old_name][0]["answer"]
    assert good.seen[0]["auth"] == "Bearer k" and good.seen[0]["body"]["temperature"] == 0
    assert poor.seen[0]["body"]["model"] == "old" and poor.seen[0]["auth"] is None
    assert "EVAL_TEST_KEY" in json.dumps(log["targets"]) and '"k"' not in cli.LOG.read_text(
        encoding="utf-8"
    )


def test_go_against_a_dead_server_is_a_request_error(cli, capsys):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{s.getsockname()[1]}/v1"
    s.close()
    assert cli.main(["--go", "--tasks-dir", str(cli.test_tasks), "--url", url, "--model", "m"]) == 1
    log = read_log(cli)
    assert not log["ok"] and log["summary"]["targets"][f"m@{url}"]["errors"] == 2


def test_go_is_skipped_while_the_game_runs(cli, capsys, monkeypatch):
    monkeypatch.setattr(cli, "game_running", lambda args: "D2R.exe")
    assert cli.main(["--go", "--tasks-dir", str(cli.test_tasks)]) == 0
    assert read_log(cli) == {"action": "skipped", "reason": "D2R.exe is running"}
    assert "skipped" in capsys.readouterr().out


def test_game_running_uses_fetch_gate_unless_told_not_to(monkeypatch):
    mod = load_script("eval")
    monkeypatch.setattr(
        mod.fetch, "windows_tasklist", lambda: '"D2R.exe","1","Console","1","9 K"\n'
    )
    assert mod.game_running(mod.build_parser().parse_args([])) == "D2R.exe"
    assert mod.game_running(mod.build_parser().parse_args(["--no-yield"])) is None


def test_progress_prints_one_line(cli, capsys):
    cli.progress(result("a", "t", False))
    assert capsys.readouterr().out.startswith("FAIL t")


def test_write_log_overwrites(cli):
    cli.write_log({"action": "one"})
    cli.write_log({"action": "two"})
    assert read_log(cli) == {"action": "two"}


def test_go_with_no_tasks_writes_an_empty_summary(cli, capsys):
    args = cli.build_parser().parse_args([])
    assert cli.go([], [evals.Target("t", "http://h/v1", "m")], {"t": ""}, args) == 0
    assert read_log(cli)["summary"]["targets"]["t"]["total"] == 0
