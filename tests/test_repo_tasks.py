"""`offline_ai.repo_tasks`: the repo eval's projects, tasks, and the search for more."""

from __future__ import annotations

import pytest

from offline_ai import repo_tasks
from offline_ai.evals import EvalError

SHA = "a" * 40
PROJECT = repo_tasks.Project("app", "https://example.invalid/app", (), r"^src/.*\.py$", {})
PROJECTS = {"app": PROJECT}


def raw(**changes):
    data = {
        "id": "t",
        "project": "app",
        "commit": SHA,
        "prompt": "Do it.",
        "tests": ["tests/test_a.py"],
    }
    return {**data, **changes}


def write(folder, name, **changes):
    lines = [f"{key} = {value!r}".replace('"', "'") for key, value in raw(**changes).items()]
    (folder / name).write_text("\n".join(lines), encoding="utf-8")


def test_the_committed_tasks_load_and_cover_every_project_and_both_splits():
    projects = repo_tasks.load_projects()
    tasks = repo_tasks.load_tasks()
    assert {t.project for t in tasks} == set(projects)
    for split in repo_tasks.SPLITS:
        assert {t.project for t in tasks if t.split == split} == set(projects), split
    assert len({t.commit for t in tasks}) == len(tasks)


def test_a_task_defaults_to_train():
    task = repo_tasks.parse_task(raw(), "t.toml", PROJECTS)
    assert task.split == repo_tasks.TRAIN and task.tests == ("tests/test_a.py",)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"id": ""}, "`id` is required"),
        ({"project": "other"}, "no project 'other'"),
        ({"commit": "abc123"}, "full 40-character hash"),
        ({"prompt": " "}, "`prompt` is required"),
        ({"tests": []}, "`tests` names"),
        ({"tests": "tests/test_a.py"}, "list of strings"),
        ({"split": "dev"}, "split 'dev'"),
    ],
)
def test_a_bad_task_names_its_file_and_the_problem(changes, message):
    with pytest.raises(EvalError, match=message) as info:
        repo_tasks.parse_task(raw(**changes), "t.toml", PROJECTS)
    assert str(info.value).startswith("t.toml: ")


def test_a_fingerprint_changes_with_the_prompt_but_not_the_split():
    def mark(**changes):
        return repo_tasks.parse_task(raw(**changes), "t.toml", PROJECTS).fingerprint()

    assert mark() == mark(split="holdout")
    assert mark() != mark(prompt="Do something else.")
    assert mark() != mark(tests=["tests/test_b.py"])


def test_load_tasks_narrows_by_id_or_project_and_refuses_an_unknown_one(tmp_path):
    write(tmp_path, "a.toml", id="one")
    write(tmp_path, "b.toml", id="two")
    assert [t.id for t in repo_tasks.load_tasks(tmp_path, PROJECTS, ["two"])] == ["two"]
    assert len(repo_tasks.load_tasks(tmp_path, PROJECTS, ["app"])) == 2
    with pytest.raises(EvalError, match="no task or project 'three'"):
        repo_tasks.load_tasks(tmp_path, PROJECTS, ["three"])


def test_a_task_id_used_twice_is_refused(tmp_path):
    write(tmp_path, "a.toml")
    write(tmp_path, "b.toml")
    with pytest.raises(EvalError, match=r"b\.toml: task id 't' is used twice"):
        repo_tasks.load_tasks(tmp_path, PROJECTS)


def test_load_projects_reports_a_missing_file_and_bad_siblings(tmp_path):
    with pytest.raises(EvalError, match=r"gone\.toml"):
        repo_tasks.load_projects(tmp_path / "gone.toml")
    path = tmp_path / "projects.toml"
    path.write_text("[x]\nurl = 'u'\nsource = 's'\nsiblings = 'lake'\n", encoding="utf-8")
    with pytest.raises(EvalError, match="`siblings` is a table"):
        repo_tasks.load_projects(path)


# --- candidates --------------------------------------------------------------------------


def commit(sha, subject, *stats):
    return f"\x1e{sha}\x1f2026-12-01\x1f{subject}\n\n" + "\n".join(stats) + "\n"


SMALL = ("5\t3\tsrc/a.py", "9\t0\ttests/test_a.py")


def test_candidates_keeps_a_small_change_with_its_test():
    found = repo_tasks.candidates(commit("s1", "Fix it", *SMALL), PROJECT.source)
    assert found == [
        repo_tasks.Candidate("s1", "2026-12-01", "Fix it", ("src/a.py",), ("tests/test_a.py",), 8)
    ]


def test_candidates_allows_prose_beside_the_code():
    log = commit("s1", "Fix it", *SMALL, "4\t0\tREADME.md")
    assert len(repo_tasks.candidates(log, PROJECT.source)) == 1


@pytest.mark.parametrize(
    ("subject", "stats"),
    [
        ("Adopt devkit v1", SMALL),
        ("Tidy: formatters", SMALL),
        ("Revert it", SMALL),
        ("No test", ("5\t3\tsrc/a.py",)),
        ("Only a test", ("9\t0\ttests/test_a.py",)),
        ("Too big", ("90\t3\tsrc/a.py", "9\t0\ttests/test_a.py")),
        ("Config too", (*SMALL, "1\t1\tuv.lock")),
        ("A picture", (*SMALL, "-\t-\tlogo.png")),
        ("Three files", (*SMALL, "1\t1\tsrc/b.py", "1\t1\tsrc/c.py")),
    ],
)
def test_candidates_leaves_out_what_makes_a_bad_task(subject, stats):
    assert repo_tasks.candidates(commit("s1", subject, *stats), PROJECT.source) == []


def test_candidates_leaves_out_commits_already_used():
    log = commit("s1", "One", *SMALL) + commit("s2", "Two", *SMALL)
    found = repo_tasks.candidates(log, PROJECT.source, known=["s1"])
    assert [c.commit for c in found] == ["s2"]
