"""`offline_ai.repo_tuning`: what Claude is asked, and when its notes are kept."""

from __future__ import annotations

import json

import pytest

from offline_ai import repo_tuning
from offline_ai.evals import EvalError
from offline_ai.repo_agent import Attempt
from offline_ai.repo_tasks import RepoTask
from offline_ai.repo_trees import Done

TASK = RepoTask(
    "app-double", "app", "a" * 40, "Fix `double_it` in `src/app.py`.", ("tests/test_app.py",)
)
VERDICT = {"cause": "wrong-logic", "quality": 2, "why": "It adds.", "notes_could_help": False}


def attempts(**passed: str) -> list[Attempt]:
    """`a="110"` is task a passing twice, then failing."""
    return [
        Attempt(task, n, "passed" if mark == "1" else "failed")
        for task, marks in passed.items()
        for n, mark in enumerate(marks, 1)
    ]


# --- asking ------------------------------------------------------------------------------


def test_parse_answer_takes_the_structured_output():
    assert repo_tuning.parse_answer(json.dumps({"structured_output": {"a": 1}})) == {"a": 1}


@pytest.mark.parametrize(
    "out",
    [
        "",
        "[]",
        json.dumps({"result": "limit reached", "is_error": True}),
        json.dumps({"structured_output": {"a": 1}, "is_error": True}),
    ],
)
def test_parse_answer_refuses_anything_else(out):
    with pytest.raises(EvalError, match="Claude"):
        repo_tuning.parse_answer(out)


def test_claude_is_asked_on_stdin_with_no_tools(tmp_path, monkeypatch):
    seen = {}

    def fake(cmd, cwd, timeout, stdin):
        seen.update(cmd=cmd, stdin=stdin)
        return Done(0, json.dumps({"structured_output": VERDICT}), "")

    monkeypatch.setattr(repo_tuning.shutil, "which", lambda name: "claude.exe")
    monkeypatch.setattr(repo_tuning, "run", fake)
    ask = repo_tuning.Claude(tmp_path / "c", "haiku")
    assert ask("system", "the prompt", {}) == VERDICT
    assert seen["stdin"] == "the prompt" and "the prompt" not in seen["cmd"]
    assert seen["cmd"][seen["cmd"].index("--tools") + 1] == ""


def test_claude_missing_is_said_plainly(tmp_path, monkeypatch):
    monkeypatch.setattr(repo_tuning.shutil, "which", lambda name: None)
    with pytest.raises(EvalError, match="not on the PATH"):
        repo_tuning.Claude(tmp_path)("s", "p", {})


def test_judge_sends_the_request_both_diffs_and_the_transcript():
    attempt = Attempt(
        "app-double", 1, "failed", patch="+bad", tests="1 failed", transcript="> read"
    )
    sent = {}

    def ask(system, prompt, schema):
        sent.update(prompt=prompt, schema=schema)
        return VERDICT

    assert repo_tuning.judge(ask, TASK, attempt, "+good") == VERDICT
    for part in (TASK.prompt, "+good", "+bad", "1 failed", "> read"):
        assert part in sent["prompt"]
    assert sent["schema"] is repo_tuning.JUDGE_SCHEMA


def test_judge_prompt_says_when_nothing_changed():
    prompt = repo_tuning.judge_prompt(TASK, Attempt("t", 1, "no-change", error="ctx"), "+good")
    assert "(nothing changed)" in prompt and "(not run)" in prompt and "Error: ctx" in prompt


# --- proposing ---------------------------------------------------------------------------


def test_propose_shows_the_verdicts_and_what_was_tried():
    sent = {}

    def ask(system, prompt, schema):
        sent["prompt"] = prompt
        return {"notes": " Read first. ", "reason": "It guessed."}

    seen = [(attempts(a="0")[0], VERDICT)]
    assert repo_tuning.propose(ask, "", seen, ["Old try."]) == ("Read first.", "It guessed.")
    assert "(none)" in sent["prompt"] and "It adds." in sent["prompt"]
    assert "Old try." in sent["prompt"]


def test_propose_prompt_leaves_out_rejected_notes_when_there_are_none():
    assert "already tried" not in repo_tuning.propose_prompt("Be brief.", [], [])


def test_propose_refuses_notes_over_the_limit():
    long = "word " * (repo_tuning.MAX_WORDS + 1)
    with pytest.raises(EvalError, match="251 words"):
        repo_tuning.propose(lambda *_: {"notes": long, "reason": ""}, "", [], [])


@pytest.mark.parametrize(
    ("notes", "found"),
    [
        ("Read the file before editing it.", []),
        ("Remember that double_it multiplies.", ["double_it"]),
        ("Look in src/app.py and tests/test_app.py.", ["src/app.py", "tests/test_app.py"]),
    ],
)
def test_leaks_finds_notes_that_name_a_task(notes, found):
    assert repo_tuning.leaks(notes, [TASK]) == found


# --- deciding ----------------------------------------------------------------------------


def test_no_gain_on_train_is_dropped_without_a_holdout():
    decision = repo_tuning.decide((attempts(a="10"), attempts(a="01")), ([], []))
    assert decision == repo_tuning.Decision(False, "train went 1/2 to 1/2: no gain")


def test_a_gain_that_costs_holdout_tasks_is_dropped():
    decision = repo_tuning.decide(
        (attempts(a="00"), attempts(a="11")), (attempts(h="11"), attempts(h="10"))
    )
    assert not decision.keep and "never saw" in decision.why


def test_a_gain_that_holds_is_kept_with_its_odds():
    decision = repo_tuning.decide(
        (attempts(a="00"), attempts(a="11")), (attempts(h="10"), attempts(h="10"))
    )
    assert decision.keep and "train 0/2 to 2/2, holdout 1/2 to 1/2" in decision.why
    assert "luck alone: 50%" in decision.why


def test_chance_counts_tasks_not_attempts():
    one = repo_tuning.chance(attempts(a="000"), attempts(a="111"))
    four = repo_tuning.chance(
        attempts(a="000", b="000", c="000", d="000"), attempts(a="111", b="111", c="111", d="111")
    )
    assert one == 0.5 and four == 1 / 16
    assert repo_tuning.chance(attempts(a="10"), attempts(a="01")) == 1.0


def test_improved_and_rate():
    assert repo_tuning.improved(attempts(a="0"), attempts(a="1"))
    assert not repo_tuning.improved(attempts(a="1"), attempts(a="1"))
    assert repo_tuning.rate(attempts(a="110")) == "2/3"
