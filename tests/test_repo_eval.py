"""`scripts/repo-eval.py`: the actions, over stand-ins for the model, the trees and Claude."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from conftest import load_script

from offline_ai import repo_agent, repo_tasks
from offline_ai.evals import EvalError, Target, Verdict

VERDICT = {"cause": "wrong-logic", "quality": 2, "why": "It adds.", "notes_could_help": True}


def make_task(name, split):
    return repo_tasks.RepoTask(name, "app", name[0] * 40, "Fix it.", ("tests/t.py",), split)


TRAIN, HELD = make_task("a-train", "train"), make_task("b-held", "holdout")
SETUP = repo_agent.Setup(Target("role:main", "http://127.0.0.1:9/v1", "main"), "m1", 32768)


@pytest.fixture
def mod(tmp_path, monkeypatch):
    repo_eval = load_script("repo-eval")
    monkeypatch.setattr(repo_eval, "LOG", tmp_path / "logs" / "repo-eval.json")
    monkeypatch.setattr(repo_eval, "NOTES", tmp_path / "notes.md")
    return repo_eval


@pytest.fixture
def session(mod, tmp_path):
    trees = SimpleNamespace(
        root=tmp_path, projects={}, reference_patch=lambda task: b"+good", home=tmp_path
    )
    return mod.Session(trees, repo_agent.Results(tmp_path))


@pytest.fixture
def model(monkeypatch):
    """A model that passes what `rule(task, notes)` says; records each attempt made."""
    made = []

    def install(rule):
        def attempt(trees, task, setup, number, key=""):
            made.append((task.id, setup.notes.strip(), number))
            return repo_agent.Attempt(task.id, number, rule(task.id, setup.notes.strip()))

        monkeypatch.setattr(repo_agent, "attempt_task", attempt)
        return made

    return install


def options(mod, tmp_path, **changes):
    base = {"notes": tmp_path / "notes.md", "repeats": 1, "rounds": 1}
    return SimpleNamespace(**{**base, **changes})


def claude(*proposals):
    queue = list(proposals)

    def ask(system, prompt, schema):
        if "notes" in schema["properties"]:
            return {"notes": queue.pop(0), "reason": "why"}
        return VERDICT

    return ask


# --- running -----------------------------------------------------------------------------


def test_run_all_covers_every_task_before_repeating_and_resumes(mod, session, model):
    made = model(lambda task, notes: "passed")
    done = mod.run_all(session, SETUP, [TRAIN, HELD], 2)
    assert [(t, n) for t, _, n in made] == [
        ("a-train", 1),
        ("b-held", 1),
        ("a-train", 2),
        ("b-held", 2),
    ]
    assert mod.run_all(session, SETUP, [TRAIN, HELD], 2) == done and len(made) == 4


def test_an_error_stops_the_run_and_is_not_kept(mod, session, model):
    model(lambda task, notes: repo_agent.ERROR)
    with pytest.raises(EvalError, match="a-train"):
        mod.run_all(session, SETUP, [TRAIN], 1)
    assert session.results.load(SETUP, TRAIN, 1) is None


def test_a_run_past_its_deadline_starts_nothing_new(mod, session, model):
    made = model(lambda task, notes: "passed")
    session.deadline = float("-inf")
    with pytest.raises(EvalError, match="--max-hours is up"):
        mod.run_all(session, SETUP, [TRAIN], 1)
    assert made == []


def test_require_server_says_how_to_start_the_role(mod, monkeypatch):
    monkeypatch.setattr(repo_agent, "server_answers", lambda target, key: False)
    with pytest.raises(EvalError, match=r"serve\.py start --role main"):
        mod.require_server(SETUP, "")


def test_print_scores_and_plan(mod, session, capsys):
    mod.print_scores(session, [repo_agent.Attempt("a-train", 1, "passed")])
    mod.print_plan(SETUP, [TRAIN], 3)
    out = capsys.readouterr().out
    assert "passed 1/1" in out and "1 tasks x 3, m1" in out
    assert session.log["scores"] == {"a-train": {"passed": 1, "runs": 1}}


# --- find and check ----------------------------------------------------------------------


def test_find_lists_candidates_and_refuses_an_unknown_project(mod, session, monkeypatch, capsys):
    project = repo_tasks.Project("app", "u", (), r"^src/", {})
    session.trees.projects = {"app": project}
    session.trees.mirror = lambda name, url: "mirror"
    log = f"\x1e{'c' * 40}\x1f2026-12-01\x1fFix it\n\n5\t1\tsrc/a.py\n3\t0\ttests/test_a.py\n"
    monkeypatch.setattr(mod.repo_trees, "git", lambda *args: log)
    monkeypatch.setattr(repo_tasks, "load_tasks", lambda projects: [TRAIN])
    args = SimpleNamespace(project="app", max_lines=70, max_files=2)
    assert mod.find(session, args)
    assert "Fix it" in capsys.readouterr().out and len(session.log["candidates"]) == 1
    args.project = "nope"
    with pytest.raises(EvalError, match="no project 'nope'"):
        mod.find(session, args)


def test_check_reports_every_task_even_after_a_bad_one(mod, session):
    def verdict(task):
        if task is TRAIN:
            raise EvalError("uv sync failed")
        return Verdict(True, "1 failed")

    session.trees.check = verdict
    assert not mod.check(session, [TRAIN, HELD])
    rows = session.log["tasks"]
    assert rows["a-train"] == {"sound": False, "detail": "uv sync failed"}
    assert rows["b-held"]["sound"]


# --- judging and tuning ------------------------------------------------------------------


def test_judge_all_asks_once_per_attempt(mod, session, model, capsys):
    model(lambda task, notes: "failed")
    mod.run_all(session, SETUP, [TRAIN], 2)
    asked = []

    def ask(system, prompt, schema):
        asked.append(prompt)
        return VERDICT

    assert mod.judge_all(session, SETUP, ask, [TRAIN, HELD], 3)
    assert mod.judge_all(session, SETUP, ask, [TRAIN, HELD], 3)
    assert len(asked) == 2 and "2/5 wrong-logic: It adds." in capsys.readouterr().out


def test_judge_all_with_nothing_run_says_so(mod, session):
    with pytest.raises(EvalError, match="run it first"):
        mod.judge_all(session, SETUP, claude(), [TRAIN], 1)


def test_first_failures_takes_one_failed_attempt_per_task(mod):
    made = [repo_agent.Attempt("a-train", n, end) for n, end in enumerate(("passed", "failed"), 1)]
    made += [repo_agent.Attempt("a-train", 3, "timeout"), repo_agent.Attempt("b-held", 1, "passed")]
    found = mod.first_failures([TRAIN, HELD], made)
    assert [(t.id, a.number) for t, a in found] == [("a-train", 2)]


def test_tune_keeps_notes_that_help_and_finds_their_results_again(mod, session, model, tmp_path):
    made = model(lambda task, notes: "passed" if notes == "Read first." else "failed")
    args = options(mod, tmp_path, rounds=2)
    assert mod.tune(session, SETUP, claude("Read first."), [TRAIN, HELD], args)
    assert args.notes.read_text(encoding="utf-8") == "Read first.\n"
    assert [r["result"] for r in session.log["rounds"]] == ["kept"]
    runs = len(made)
    kept = repo_agent.Setup(SETUP.target, "m1", 32768, args.notes.read_text(encoding="utf-8"))
    mod.run_all(session, kept, [TRAIN, HELD], 1)
    assert len(made) == runs


def test_tune_never_runs_holdout_for_notes_that_do_not_help_train(mod, session, model, tmp_path):
    made = model(lambda task, notes: "failed")
    args = options(mod, tmp_path)
    mod.tune(session, SETUP, claude("Try harder."), [TRAIN, HELD], args)
    assert {task for task, _, _ in made} == {"a-train"} and not args.notes.exists()
    assert session.log["rounds"][0]["result"] == "dropped"


def test_tune_drops_notes_that_hurt_the_holdout(mod, session, model, tmp_path):
    model(lambda task, notes: "passed" if (task == "a-train") == bool(notes) else "failed")
    args = options(mod, tmp_path)
    mod.tune(session, SETUP, claude("Overfit."), [TRAIN, HELD], args)
    assert "never saw" in session.log["rounds"][0]["why"] and not args.notes.exists()


def test_tune_drops_unrun_the_notes_that_name_a_task_or_change_nothing(
    mod, session, model, tmp_path
):
    made = model(lambda task, notes: "failed")
    args = options(mod, tmp_path, rounds=2)
    mod.tune(session, SETUP, claude("See tests/t.py.", ""), [TRAIN, HELD], args)
    whys = [r["why"] for r in session.log["rounds"]]
    assert "names task details" in whys[0] and "no change" in whys[1]
    assert len(made) == 1


def test_tune_stops_when_train_is_perfect_and_needs_both_splits(mod, session, model, tmp_path):
    model(lambda task, notes: "passed")
    args = options(mod, tmp_path)
    assert mod.tune(session, SETUP, claude(), [TRAIN, HELD], args)
    assert session.log["rounds"] == []
    with pytest.raises(EvalError, match="both train and holdout"):
        mod.tune(session, SETUP, claude(), [TRAIN], args)


# --- the command -------------------------------------------------------------------------


def read_log(mod):
    return json.loads(mod.LOG.read_text(encoding="utf-8"))


def test_run_is_a_dry_run_by_default(mod, tmp_path, capsys):
    assert mod.main(["--workspace", str(tmp_path), "run"]) == 0
    out = capsys.readouterr().out
    assert "Add --go to run it" in out and "devkit-intervals" in out
    assert read_log(mod)["model"] == "qwen3.6-35b-a3b"


def test_a_url_target_takes_its_own_context_and_notes(mod, tmp_path):
    notes = tmp_path / "mine.md"
    notes.write_text("Be brief.", encoding="utf-8")
    argv = ["run", "--url", "http://127.0.0.1:9/v1", "--model", "cand", "--notes", str(notes)]
    args = mod.build_parser().parse_args([*argv, "--context", "9000", "--no-project-md"])
    made = mod.setup_of(args, None)
    assert (made.model, made.context, made.notes) == ("cand", 9000, "Be brief.")
    assert not made.project_md


def test_act_narrows_check_to_the_tasks_named(mod, session):
    session.trees.projects = repo_tasks.load_projects()
    session.trees.check = lambda task: Verdict(True, "")
    args = mod.build_parser().parse_args(["check", "--task", "devkit-intervals"])
    assert mod.act(session, args, None)
    assert list(session.log["tasks"]) == ["devkit-intervals"]


def test_write_log_overwrites(mod):
    mod.write_log({"n": 1})
    mod.write_log({"n": 2})
    assert read_log(mod) == {"n": 2}


def test_judged_verdict_is_kept_beside_the_attempt(mod, session):
    attempt = repo_agent.Attempt("a-train", 1, "failed")
    session.results.save(SETUP, TRAIN, attempt)
    assert mod.judged(session, SETUP, claude(), TRAIN, attempt) == VERDICT
    assert session.results.path(SETUP, TRAIN, 1).with_suffix(".judge").exists()


def test_a_failure_is_written_to_the_log(mod, tmp_path, capsys):
    argv = ["--workspace", str(tmp_path), "run", "--notes", str(tmp_path / "gone.md")]
    assert mod.main(argv) == 1
    assert "does not exist" in read_log(mod)["error"] and "FAILED: run" in capsys.readouterr().out


def test_go_without_opencode_says_how_to_install_it(mod, tmp_path):
    assert mod.main(["--workspace", str(tmp_path), "run", "--go"]) == 1
    assert "npm install" in read_log(mod)["error"]


def test_a_go_run_scores_and_logs(mod, tmp_path, monkeypatch, model):
    model(lambda task, notes: "passed")
    monkeypatch.setattr(repo_agent, "opencode_exe", lambda root: root)
    monkeypatch.setattr(repo_agent, "server_answers", lambda target, key: True)
    argv = ["--workspace", str(tmp_path), "run", "--go", "--task", "devkit", "--repeats", "1"]
    assert mod.main([*argv, "--max-hours", "1"]) == 0
    log = read_log(mod)
    assert log["ok"] and len(log["scores"]) == 3
