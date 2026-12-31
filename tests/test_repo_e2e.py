"""The repo eval end to end: the real OpenCode, a real git tree, a scripted model.

Marked `ci_e2e`: it needs OpenCode, from this PC's eval workspace or else from npm. The
"model" is a server that streams fixed tool calls, so the test is about the harness: that
the request and the notes arrive, that the tools work and the fence holds, that OpenCode
exits, and that the hidden test grades what was left."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
from test_repo_trees import BROKEN, FIXED, NEW_TEST, OLD_TEST, PYPROJECT, commit

from offline_ai import manifest, repo_agent, repo_trees
from offline_ai.evals import Target
from offline_ai.repo_tasks import Project, RepoTask


def scripted_model(steps):
    """Streams `steps` (tool name, arguments) one a turn, then says it is done."""

    class Handler(BaseHTTPRequestHandler):
        seen: ClassVar[list[dict]] = []

        def log_message(self, *args):
            return

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            turn = sum(m["role"] == "tool" for m in body["messages"])
            if body.get("tools") and turn < len(steps):
                name, given = steps[turn]
                function = {"name": name, "arguments": json.dumps(given)}
                call = {"index": 0, "id": f"c{turn}", "type": "function", "function": function}
                delta, reason = {"role": "assistant", "tool_calls": [call]}, "tool_calls"
            else:
                delta, reason = {"role": "assistant", "content": "Done."}, "stop"
            if body.get("tools"):
                Handler.seen.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            for extra in (
                {"choices": [{"index": 0, "delta": delta}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}], "usage": usage},
            ):
                chunk = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m"}
                self.wfile.write(f"data: {json.dumps(chunk | extra)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    return Handler


def opencode_workspace(tmp_path: Path) -> Path:
    """This PC's eval workspace when it has OpenCode, else one filled from npm."""
    installed = manifest.store_root(manifest.load()) / "repo-eval"
    if (installed / "opencode" / "node_modules").is_dir():
        return installed
    npm = shutil.which("npm")
    assert npm, "npm is needed to install OpenCode"
    package = f"opencode-ai@{repo_agent.OPENCODE_VERSION}"
    prefix = str(tmp_path / "opencode")
    subprocess.run([npm, "install", "--prefix", prefix, "--no-audit", package], check=True)  # noqa: S603 - npm, with a pinned package
    return tmp_path


@pytest.mark.ci_e2e
def test_opencode_fixes_a_bug_and_the_hidden_test_passes_it(tmp_path, monkeypatch):
    exe = repo_agent.opencode_exe(opencode_workspace(tmp_path))
    origin = tmp_path / "origin"
    origin.mkdir()
    repo_trees.git(origin, "init", "--quiet", "--initial-branch=main")
    base = {"app.py": BROKEN, "tests/test_app.py": OLD_TEST, "pyproject.toml": PYPROJECT}
    commit(origin, "Start", {**base, "CLAUDE.md": "PROJECT-RULES\n"})
    fix = commit(origin, "Fix", {"app.py": FIXED, "tests/test_app.py": NEW_TEST})
    task = RepoTask("double", "app", fix, "Make double\nreturn twice x.", ("tests/test_app.py",))
    projects = {"app": Project("app", str(origin), (), r"^app\.py$", {})}

    monkeypatch.setattr(repo_agent, "opencode_exe", lambda root: exe)
    monkeypatch.setattr(repo_trees.Trees, "_install", lambda self, tree, project: None)
    monkeypatch.setattr(repo_trees, "venv_python", lambda tree: Path(sys.executable))
    trees = repo_trees.Trees(tmp_path / "ws", projects)
    trees.home.mkdir(parents=True)
    app = str(trees.tree(task) / "app.py")
    outside = tmp_path / "outside.txt"
    handler = scripted_model(
        [
            ("read", {"filePath": app}),
            ("bash", {"command": "git push origin main", "description": "push"}),
            ("write", {"filePath": str(outside), "content": "escaped"}),
            ("edit", {"filePath": app, "oldString": "return x", "newString": "return x * 2"}),
            ("bash", {"command": "python -m pytest tests/test_app.py", "description": "test"}),
        ]
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        target = Target("fake", f"http://127.0.0.1:{server.server_address[1]}/v1", "m")
        setup = repo_agent.Setup(target, "m", 32768, notes="EVAL-NOTES", timeout=240)
        attempt = repo_agent.attempt_task(trees, task, setup, 1)
    finally:
        server.shutdown()
        server.server_close()

    assert attempt.end == repo_agent.PASSED, attempt
    assert (attempt.steps, attempt.tool_calls, attempt.tool_errors) == (6, 5, 2)
    assert "return x * 2" in attempt.patch and "1 passed" in attempt.transcript
    assert not outside.exists()
    first = json.dumps(handler.seen[0]["messages"])
    assert "PROJECT-RULES" in first and "EVAL-NOTES" in first
    asked = handler.seen[0]["messages"][-1]["content"]
    text = asked if isinstance(asked, str) else asked[0]["text"]
    assert text.startswith("Make double\nreturn twice x.")
    assert (trees.tree(task) / "app.py").read_text(encoding="utf-8") == BROKEN
