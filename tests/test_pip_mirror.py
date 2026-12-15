"""`offline_ai.pip_mirror`: which wheels the projects need, and the index over them."""

from __future__ import annotations

import pytest

from offline_ai import pip_mirror
from offline_ai.lookup import Lookup
from offline_ai.manifest import Artifact, local_path
from offline_ai.pip_mirror import File, Release

WIN = "win_amd64"

UV_LOCK = """
version = 1
[[package]]
name = "Num_Py"
version = "2.0"
source = { registry = "https://pypi.org/simple" }
sdist = { url = "https://x.invalid/num_py-2.0.tar.gz", hash = "sha256:aa", size = 9 }
wheels = [
  { url = "https://x.invalid/num_py-2.0%2Bcpu-cp312-cp312-win_amd64.whl", hash = "sha256:bb", size = 5 },
  { url = "https://x.invalid/num_py-2.0-cp312-cp312-manylinux2014_x86_64.whl", hash = "sha256:cc" },
]
[[package]]
name = "mine"
version = "0.1"
source = { editable = "." }
"""


def release(*names: str) -> Release:
    return Release("p", "1", [File(n, f"https://x.invalid/{n}", "", 1) for n in names])


def test_parse_uv_lock_takes_registry_packages_and_decodes_file_names():
    (rel,) = pip_mirror.parse_uv_lock(UV_LOCK)
    assert (rel.name, rel.version) == ("num-py", "2.0")
    assert rel.files[0] == File(
        "num_py-2.0+cpu-cp312-cp312-win_amd64.whl",
        "https://x.invalid/num_py-2.0%2Bcpu-cp312-cp312-win_amd64.whl",
        "bb",
        5,
    )
    assert [f.size for f in rel.files] == [5, 0, 9]


def test_parse_requirements_keeps_windows_pins():
    pins, loose = pip_mirror.parse_requirements(
        "# a comment\n-r other.txt\n"
        "Foo_Bar[x]==1.0 \\\n    --hash=sha256:aa\n"
        "colorama==0.4.6 ; sys_platform == 'win32'\n"
        "uvloop==0.22.1 ; platform_python_implementation != 'PyPy' and sys_platform != 'win32'\n"
        "either==1 ; sys_platform == 'linux' or python_version < '3.13'\n"
        "floating>=2\n"
    )
    assert pins == {("foo-bar", "1.0"), ("colorama", "0.4.6"), ("either", "1")}
    assert loose == ["floating>=2"]


def test_build_requires_pins_or_asks_for_the_latest():
    text = '[build-system]\nrequires = ["setuptools>=77", "Cython==3.1"]\n'
    assert pip_mirror.build_requires(text) == {("setuptools", ""), ("cython", "3.1")}
    assert pip_mirror.build_requires("[project]\nname = 'x'\n") == set()


def test_is_pip_input_and_normalise():
    assert pip_mirror.is_pip_input("requirements-dev.txt") and pip_mirror.is_pip_input("uv.lock")
    assert not pip_mirror.is_pip_input("requirements.in")
    assert pip_mirror.normalise("A._-b") == "a-b"


def test_collect_reads_every_project_and_names_one_without_a_lockfile(tmp_path):
    files = {
        "a/uv.lock": UV_LOCK,
        "a/pyproject.toml": '[project]\nname = "a"\n[build-system]\nrequires = ["hatchling"]\n',
        "b/pyproject.toml": '[project]\nname = "b"\n',
        "c/requirements.txt": "x==1\ny\n",
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    wanted = pip_mirror.collect(tmp_path, ["pip", "wheel==0.45"])
    assert isinstance(wanted, pip_mirror.Wanted)
    assert list(wanted.releases) == [("num-py", "2.0")]
    assert wanted.pins == {("hatchling", ""), ("x", "1"), ("pip", ""), ("wheel", "0.45")}
    assert [n.split(":")[0] for n in wanted.notes] == ["b/pyproject.toml", "c/requirements.txt"]


def test_resolve_asks_only_for_what_no_lockfile_lists(tmp_path):
    asked = []

    def answer(url):
        asked.append(url)
        if "gone" in url:
            return None
        return {"info": {"version": "3"}, "urls": []}

    wanted = pip_mirror.Wanted(
        {("a", "1"): Release("a", "1")}, {("a", "1"), ("pip", ""), ("gone", "9")}
    )
    releases, unresolved = pip_mirror.resolve(
        wanted, Lookup(tmp_path / "c.json", fetch_json=answer)
    )
    assert [(r.name, r.version) for r in releases] == [("a", "1"), ("pip", "3")]
    assert unresolved == ["gone==9: no answer from PyPI"]
    assert len(asked) == 2


@pytest.mark.parametrize(
    ("wheel", "runs"),
    [
        ("p-1-cp314-cp314-win_amd64.whl", True),
        ("p-1-cp313-cp313-win_amd64.whl", False),
        ("p-1-cp314-cp314t-win_amd64.whl", False),  # free-threaded builds are another ABI
        ("p-1-cp310-abi3-win_amd64.whl", True),
        ("p-1-cp315-abi3-win_amd64.whl", False),
        ("p-1-py2.py3-none-any.whl", True),
        ("p-1-py3-none-win_amd64.whl", True),
        ("p-1-py2-none-any.whl", False),
        ("p-1-cp314-cp314-win_arm64.whl", False),
        ("p-1-2-cp314-cp314-win_amd64.whl", True),  # with a build number
    ],
)
def test_wheel_rank_knows_what_runs_on_cpython_314(wheel, runs):
    assert (pip_mirror.wheel_rank(wheel, 14, WIN) is not None) is runs


def test_python_rank_prefers_exact_then_the_newest_stable_abi_then_pure():
    exact = pip_mirror.python_rank("cp314", ["cp314"], 14)
    newer = pip_mirror.python_rank("cp312", ["abi3"], 14)
    older = pip_mirror.python_rank("cp310", ["abi3"], 14)
    pure = pip_mirror.python_rank("py3", ["none"], 14)
    assert None not in (exact, newer, older, pure)
    ranks = [r for r in (exact, newer, older, pure) if r is not None]
    assert ranks == sorted(ranks, reverse=True) and len(set(ranks)) == 4
    assert pip_mirror.python_rank("cp313", ["none"], 14) is None


def test_choose_takes_pips_first_choice_once_per_python():
    exact, stable, pure = (
        "p-1-cp312-cp312-win_amd64.whl",
        "p-1-cp310-abi3-win_amd64.whl",
        "p-1-py3-none-any.whl",
    )
    files, gap = pip_mirror.choose(release(pure, stable, exact), (12, 13, 14), WIN)
    assert [f.filename for f in files] == [exact, stable] and gap == ""


def test_choose_names_what_is_missing():
    files, gap = pip_mirror.choose(release("p-1-cp312-cp312-win_amd64.whl"), (12, 15), WIN)
    assert len(files) == 1 and gap == "no wheel for CPython 3.15"
    files, gap = pip_mirror.choose(release("p-1-cp312-cp312-macosx_11_0_arm64.whl"), (12,), WIN)
    assert files == [] and "skipped" in gap
    files, gap = pip_mirror.choose(release("p-1.tar.gz"), (12,), WIN)
    assert [f.filename for f in files] == ["p-1.tar.gz"] and "source archive only" in gap


def test_plan_fills_in_sizes_and_reports_the_ones_it_cannot(tmp_path):
    rels = [
        Release("a", "1", [File("a-1-py3-none-any.whl", "https://x.invalid/a", "aa", 0)]),
        Release("b", "1", [File("b-1-py3-none-any.whl", "https://x.invalid/b", "", 0)]),
    ]
    look = Lookup(tmp_path / "c.json", fetch_sizes=lambda urls: {"https://x.invalid/a": 8})
    artifacts, unresolved, notes = pip_mirror.plan(rels, (12,), WIN, "hub", look)
    assert [(a.id, a.size, a.sha256) for a in artifacts] == [("a==1", 8, "aa")]
    assert artifacts[0].subdir == "mirror/pip/simple/a"
    assert unresolved == ["b-1-py3-none-any.whl: size unknown"] and notes == []


def test_write_index_covers_old_and_new_files_but_not_partial_ones(tmp_path):
    art = Artifact(
        id="a==1",
        kind="pip",
        file="a-1+cpu-py3-none-any.whl",
        size=1,
        sha256="ab",
        url="https://x.invalid/a",
        hosts=("h",),
        folder=f"{pip_mirror.SIMPLE}/a",
    )
    path = local_path(tmp_path, art)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")
    (path.parent / "a-0-py3-none-any.whl").write_bytes(b"x")
    (path.parent / "a-2-py3-none-any.whl.part").write_bytes(b"x")
    assert pip_mirror.write_index(tmp_path, [art]) == []
    page = (path.parent / "index.html").read_text(encoding="utf-8")
    assert 'href="a-1%2Bcpu-py3-none-any.whl#sha256=ab"' in page
    assert 'href="a-0-py3-none-any.whl"' in page and ".part" not in page
    root_page = (tmp_path / pip_mirror.SIMPLE / "index.html").read_text(encoding="utf-8")
    assert '<a href="a/">a</a>' in root_page
    assert pip_mirror.write_index(tmp_path / "empty", []) == []


def test_render_index_escapes():
    assert '<a href="x&amp;y">a&lt;b</a>' in pip_mirror.render_index([("x&y", "a<b")])
