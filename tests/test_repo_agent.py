"""`offline_ai.repo_agent`: OpenCode's config and events, and how an attempt is scored."""

from __future__ import annotations

import json
import sys

import pytest

from offline_ai import repo_agent
from offline_ai.evals import EvalError, Target, Verdict
from offline_ai.repo_tasks import RepoTask
from offline_ai.repo_trees import TIMED_OUT, Done

TARGET = Target("role:main", "http://127.0.0.1:9/v1", "main")
TASK = RepoTask("t", "app", "a" * 40, "Fix it.", ("tests/test_a.py",))


def setup(**changes) -> repo_agent.Setup:
    return repo_agent.Setup(**{"target": TARGET, "model": "m1", "context": 32768, **changes})


def event(kind, **part) -> str:
    return json.dumps({"type": kind, "part": part})


STEP = event("step_finish", tokens={"output": 7})


# --- setup and config --------------------------------------------------------------------


def test_a_label_changes_with_whatever_could_change_a_result():
    same = setup().label()
    assert same == setup().label() and same.startswith("m1-")
    others = [
        setup(notes="Be brief."),
        setup(project_md=False),
        setup(context=1),
        setup(model="m2"),
    ]
    assert len({same, *(o.label() for o in others)}) == 5


def test_a_label_is_a_safe_folder_name():
    assert "/" not in setup(model="qwen/qwen3").label()


def test_config_points_at_the_server_and_never_holds_the_key(tmp_path):
    config = repo_agent.opencode_config(setup(), tmp_path / "notes.md")
    options = config["provider"]["eval"]["options"]
    assert options == {"baseURL": TARGET.url, "apiKey": "{env:REPO_EVAL_KEY}"}
    assert config["model"] == "eval/main"
    assert config["provider"]["eval"]["models"]["main"]["limit"]["context"] == 32768
    assert "instructions" not in config


def test_config_refuses_everything_not_listed(tmp_path):
    permission = repo_agent.opencode_config(setup(), tmp_path)["permission"]
    assert permission["*"] == permission["external_directory"] == permission["bash"]["*"] == "deny"
    # The last matching rule wins, so the refusal has to come first.
    assert next(iter(permission)) == next(iter(permission["bash"])) == "*"


def test_notes_reach_the_config_and_the_file(tmp_path):
    repo_agent.write_home(tmp_path, setup(notes="Read first."))
    config = json.loads((tmp_path / "config/opencode/opencode.json").read_text(encoding="utf-8"))
    assert config["instructions"] == [(tmp_path / "notes.md").as_posix()]
    assert (tmp_path / "notes.md").read_text(encoding="utf-8") == "Read first."


def test_agent_env_isolates_opencode_and_can_hide_the_project_md(tmp_path):
    env = repo_agent.agent_env(tmp_path, tmp_path / "home", setup(), "k")
    assert env["XDG_DATA_HOME"] == str(tmp_path / "home" / "data")
    assert env["REPO_EVAL_KEY"] == "k"
    assert "OPENCODE_DISABLE_CLAUDE_CODE_PROMPT" not in env
    hidden = repo_agent.agent_env(tmp_path, tmp_path, setup(project_md=False), "")
    assert hidden["OPENCODE_DISABLE_CLAUDE_CODE_PROMPT"] == "1" and hidden["REPO_EVAL_KEY"]


def test_opencode_exe_picks_the_plain_build_or_says_how_to_install(tmp_path):
    with pytest.raises(EvalError, match="npm install --prefix"):
        repo_agent.opencode_exe(tmp_path)
    name = "opencode.exe" if sys.platform == "win32" else "opencode"
    for package in ("opencode-ai", "opencode-os-x64", "opencode-os-x64-baseline"):
        folder = tmp_path / "opencode" / "node_modules" / package / "bin"
        folder.mkdir(parents=True)
        (folder / name).write_text("", encoding="utf-8")
    assert "opencode-os-x64" in repo_agent.opencode_exe(tmp_path).parts


# --- events ------------------------------------------------------------------------------


def test_read_events_counts_steps_tools_and_failures():
    stream = "\n".join(
        [
            "not json",
            event("tool_use", tool="read", state={"status": "completed", "output": "x = 1"}),
            STEP,
            event("tool_use", tool="edit", state={"status": "error", "error": "no match"}),
            STEP,
            event("text", text="Done."),
        ]
    )
    attempt = repo_agent.Attempt("t", 1, repo_agent.FAILED)
    repo_agent.read_events(stream, attempt)
    assert (attempt.steps, attempt.tool_calls, attempt.tool_errors) == (2, 2, 1)
    assert attempt.output_tokens == 14 and attempt.error == ""
    assert "FAILED: no match" in attempt.transcript and "SAID: Done." in attempt.transcript


def test_read_events_keeps_an_error():
    attempt = repo_agent.Attempt("t", 1, repo_agent.FAILED)
    repo_agent.read_events(json.dumps({"type": "error", "error": {"name": "Overflow"}}), attempt)
    assert "Overflow" in attempt.error


def test_clip_keeps_both_ends():
    assert repo_agent.clip("short") == "short"
    cut = repo_agent.clip("a" * 50 + "b" * 50, 20)
    assert cut.startswith("a" * 10) and cut.endswith("b" * 10) and "[...]" in cut


# --- attempts ----------------------------------------------------------------------------


class FakeTrees:
    def __init__(self, root, patch="+x", passes=True):
        self.root, self.home = root, root / "home"
        self.home.mkdir()
        self._patch, self._passes, self.resets = patch, passes, 0

    def prepare(self, task):
        return self.root

    def patch(self, task):
        return self._patch

    def grade(self, task):
        return Verdict(self._passes, "1 passed")

    def reset(self, task):
        self.resets += 1


@pytest.mark.parametrize(
    ("done", "patch", "passes", "up", "end"),
    [
        (Done(0, STEP, ""), "+x", True, True, repo_agent.PASSED),
        (Done(0, STEP, ""), "+x", False, True, repo_agent.FAILED),
        (Done(0, STEP, ""), "", True, True, repo_agent.NO_CHANGE),
        (Done(TIMED_OUT, STEP, ""), "+x", True, True, repo_agent.PASSED),
        (Done(TIMED_OUT, STEP, ""), "+x", False, True, repo_agent.TIMEOUT_END),
        (Done(TIMED_OUT, STEP, ""), "", False, True, repo_agent.TIMEOUT_END),
        (Done(0, STEP, ""), "+x", True, False, repo_agent.ERROR),
        (Done(1, "", "bad config"), "", True, True, repo_agent.ERROR),
        # An overrun window after some steps is the model's result, not the harness's.
        (Done(1, STEP + '\n{"type": "error", "error": "ctx"}', ""), "+x", False, True, "failed"),
    ],
)
def test_how_an_attempt_ends(tmp_path, monkeypatch, done, patch, passes, up, end):
    trees = FakeTrees(tmp_path, patch, passes)
    sent = {}

    def fake_run(cmd, cwd, timeout, env, stdin):
        sent.update(cmd=cmd, stdin=stdin)
        return done

    monkeypatch.setattr(repo_agent, "run_process", fake_run)
    monkeypatch.setattr(repo_agent, "opencode_exe", lambda root: root / "oc")
    monkeypatch.setattr(repo_agent, "server_answers", lambda target, key: up)
    attempt = repo_agent.attempt_task(trees, TASK, setup(), 2)
    assert (attempt.end, attempt.number, trees.resets) == (end, 2, 1)
    assert attempt.passed is (end == repo_agent.PASSED)
    assert (attempt.error != "") is (end == repo_agent.ERROR or "ctx" in done.out)
    assert sent["stdin"].startswith("Fix it.") and "Fix it." not in " ".join(sent["cmd"])


def test_server_answers_is_false_for_a_dead_port():
    assert not repo_agent.server_answers(TARGET, timeout=2)


def test_results_are_found_again_only_for_the_same_setup_and_task(tmp_path):
    results = repo_agent.Results(tmp_path)
    attempt = repo_agent.Attempt("t", 1, repo_agent.PASSED, transcript="> read")
    results.save(setup(), TASK, attempt)
    assert results.load(setup(), TASK, 1) == attempt
    assert results.load(setup(), TASK, 2) is None
    assert results.load(setup(notes="new"), TASK, 1) is None


def test_totals_count_passes_per_task():
    ends = [("a", "passed"), ("a", "failed"), ("b", "timeout")]
    table = repo_agent.totals([repo_agent.Attempt(t, 1, e) for t, e in ends])
    assert table == {"a": {"passed": 1, "runs": 2}, "b": {"passed": 0, "runs": 1}}


def test_keep_awake_asks_windows_and_then_lets_go(monkeypatch):
    if sys.platform != "win32":
        with repo_agent.keep_awake():
            return
    asked = []

    class Kernel:
        @staticmethod
        def SetThreadExecutionState(flags):
            asked.append(flags)

    monkeypatch.setattr(
        repo_agent.ctypes, "windll", type("W", (), {"kernel32": Kernel}), raising=False
    )
    with repo_agent.keep_awake():
        assert asked == [0x80000001]
    assert asked[-1] == 0x80000000
