"""`offline_ai.supplies`: the real `supplies.toml` loads, and bad ones are refused."""

from __future__ import annotations

import copy
from pathlib import Path, PureWindowsPath
from typing import Any

import pytest

from offline_ai import manifest, supplies
from offline_ai.manifest import ManifestError

DATA: dict[str, Any] = {
    "schema": 1,
    "hub": "hub-pc",
    "projects": {"root": "projects"},
    "pip": {"pythons": ["3.12", "3.15"]},
    "npm": {"extra": ["a@1.0.0"]},
    "supply": [
        {"id": "d", "kind": "docs", "file": "d.zim", "size": 3, "url": "https://x.invalid/d"},
        {
            "id": "big",
            "kind": "docs",
            "file": "b.zim",
            "size": 9,
            "url": "https://x.invalid/b",
            "optional": True,
        },
        {"id": "i", "kind": "installer", "file": "i.exe", "size": 5, "url": "https://x.invalid/i"},
    ],
}


def changed(**overrides: object) -> dict:
    data = copy.deepcopy(DATA)
    data.update(overrides)
    return data


def test_the_committed_supplies_toml_is_valid_and_its_hub_is_a_known_pc():
    s = supplies.load()
    assert s.hub in manifest.load().hosts
    assert s.projects == Path.home() / "vs-code", "`~` keeps the account name out of git"
    assert s.python_minors == (12, 13, 14, 15)
    assert any(x.startswith("@ai-sdk/openai-compatible@") for x in s.npm_extra)
    unpinned = {a.id for a in s.artifacts if not a.sha256}
    assert unpinned == {"python-3.12", "kiwix-tools"}, "the publisher offers no sha256 for these"


def test_the_default_docs_are_small_and_the_large_ones_optional():
    s = supplies.load()
    assert sum(a.size for a in s.of_kind("docs")) < 100 * 1000**2
    optional = [a for a in s.of_kind("docs", include_optional=True) if a.optional]
    assert "stackoverflow" in {a.id for a in optional}


def test_parse_fills_defaults_and_stores_everything_on_the_hub():
    s = supplies.parse(DATA)
    assert isinstance(s, supplies.Supplies)
    assert (s.python_minors, s.wheel_platform) == ((12, 15), "win_amd64")
    assert (s.npm_os, s.npm_cpu, s.npm_extra) == ("win32", "x64", ("a@1.0.0",))
    assert all(a.hosts == ("hub-pc",) for a in s.artifacts)
    assert [a.id for a in s.of_kind("docs")] == ["d"]
    assert [a.id for a in s.of_kind("docs", include_optional=True)] == ["d", "big"]


def test_supplies_land_in_their_own_folders(tmp_path):
    installer = supplies.parse(DATA).of_kind("installer")[0]
    assert manifest.local_path(tmp_path, installer) == tmp_path / "cache/installers/i.exe"
    assert PureWindowsPath(installer.subdir) == PureWindowsPath(r"cache\installers")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (changed(schema=2), "schema"),
        (changed(hub=""), "hub"),
        (changed(pip={"pythons": ["4.1"]}), "3.<minor>"),
        (changed(pip={"pythons": []}), "empty"),
        (changed(npm=None), r"missing \[npm\]"),
        (changed(supply=[DATA["supply"][0]] * 2), "duplicate"),
        (changed(supply=[{**DATA["supply"][0], "kind": "model"}]), "kind"),
    ],
)
def test_bad_supplies_are_refused(data, message):
    with pytest.raises(ManifestError, match=message):
        supplies.parse(data)


def test_parse_artifact_is_what_validates_a_supply():
    with pytest.raises(ManifestError, match="https"):
        manifest.parse_artifact({**DATA["supply"][0], "hosts": ["h"], "url": "http://x"}, 0)


def test_find_files_skips_worktrees_and_installs(tmp_path):
    for rel in (
        "app/uv.lock",
        "app/web/uv.lock",
        "app/.claude/worktrees/w/uv.lock",
        "app/web/node_modules/x/uv.lock",
        "app/.venv/uv.lock",
    ):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    found = supplies.find_files(tmp_path, lambda f: f == "uv.lock")
    assert [supplies.label(tmp_path, p) for p in found] == ["app/uv.lock", "app/web/uv.lock"]


def test_a_missing_projects_folder_is_an_error_not_an_empty_plan(tmp_path):
    with pytest.raises(ManifestError, match="does not exist"):
        supplies.find_files(tmp_path / "nope", lambda f: True)
