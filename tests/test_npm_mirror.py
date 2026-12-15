"""`offline_ai.npm_mirror`: which tarballs the lockfiles need, and npm's own hash check."""

from __future__ import annotations

import base64
import hashlib
import json

import pytest

from offline_ai import fetch, npm_mirror
from offline_ai.lookup import Lookup
from offline_ai.manifest import ManifestError, local_path
from offline_ai.npm_mirror import Package

REG = "https://registry.npmjs.org"
PACKAGE_LOCK = json.dumps(
    {
        "lockfileVersion": 3,
        "packages": {
            "": {"name": "app", "version": "1.0.0"},
            "packages/w": {"resolved": "packages/w", "link": True},
            "node_modules/a": {"version": "1.0.0", "resolved": f"{REG}/a/-/a-1.0.0.tgz"},
            "node_modules/a/node_modules/@s/b": {
                "version": "2.0.0",
                "resolved": f"{REG}/@s/b/-/b-2.0.0.tgz",
                "integrity": "sha512-xx",
                "os": ["linux"],
                "cpu": ["x64"],
            },
            "node_modules/alias": {
                "name": "real",
                "version": "3.0.0",
                "resolved": f"{REG}/real/-/real-3.0.0.tgz",
            },
            "node_modules/a/node_modules/bundled": {"version": "1.0.0", "inBundle": True},
        },
    }
)
PNPM_LOCK = """lockfileVersion: '9.0'

importers:
  .:
    dependencies:
      a:
        specifier: ^1.0.0

packages:

  '@s/b@2.0.0':
    resolution: {integrity: sha512-xx==}
    engines: {node: '>=18'}
    cpu: [x64]
    os: ['!win32', linux]

  a@1.0.0:
    resolution: {integrity: sha512-yy==}

snapshots:

  c@9.0.0: {}
"""


def test_parse_package_lock_skips_links_bundles_and_the_project_itself():
    found = npm_mirror.parse_package_lock(PACKAGE_LOCK)
    assert [p.id for p in found] == ["a@1.0.0", "@s/b@2.0.0", "real@3.0.0"]
    assert found[1].integrity == "sha512-xx" and found[1].os == ("linux",)
    with pytest.raises(ManifestError, match="lockfileVersion 1"):
        npm_mirror.parse_package_lock('{"lockfileVersion": 1, "dependencies": {}}')


def test_parse_pnpm_lock_reads_only_the_packages_section():
    found = npm_mirror.parse_pnpm_lock(PNPM_LOCK)
    assert [p.id for p in found] == ["@s/b@2.0.0", "a@1.0.0"]
    assert found[0] == Package(
        "@s/b", "2.0.0", f"{REG}/@s/b/-/b-2.0.0.tgz", "sha512-xx==", ("!win32", "linux"), ("x64",)
    )


def test_parse_pnpm_lock_drops_the_peer_suffix_of_older_lockfiles():
    (pkg,) = npm_mirror.parse_pnpm_lock("packages:\n\n  /@s/b@2.0.0(a@1.0.0):\n    dev: true\n")
    assert pkg.id == "@s/b@2.0.0"


def test_allowed_is_npms_rule():
    assert npm_mirror.allowed((), "win32")
    assert npm_mirror.allowed(("win32", "linux"), "win32")
    assert not npm_mirror.allowed(("linux",), "win32")
    assert npm_mirror.allowed(("!linux",), "win32")
    assert not npm_mirror.allowed(("!win32",), "win32")


def test_split_spec_and_registry_url():
    assert npm_mirror.split_spec("@s/b@2.0.0") == ("@s/b", "2.0.0")
    assert npm_mirror.registry_url("@s/b", "2.0.0") == f"{REG}/@s/b/-/b-2.0.0.tgz"
    with pytest.raises(ManifestError, match="name@version"):
        npm_mirror.split_spec("@s/b")


def test_collect_merges_projects_and_leaves_other_platforms_out(tmp_path):
    for rel, text in {"x/package-lock.json": PACKAGE_LOCK, "y/pnpm-lock.yaml": PNPM_LOCK}.items():
        (tmp_path / rel).parent.mkdir()
        (tmp_path / rel).write_text(text, encoding="utf-8")
    packages, notes = npm_mirror.collect(tmp_path, "win32", "x64")
    assert sorted(packages) == ["a@1.0.0", "real@3.0.0"]
    assert notes[-1] == "1 packages for another OS or CPU left out"


def test_add_extra_asks_the_registry_once_per_missing_package(tmp_path):
    def answer(url):
        dist = {"tarball": f"{REG}/n/-/n-1.0.0.tgz", "integrity": "sha512-n"}
        return None if "gone" in url else {"dist": dist}

    packages = {"a@1.0.0": Package("a", "1.0.0", "u")}
    look = Lookup(tmp_path / "c.json", fetch_json=answer)
    missing = npm_mirror.add_extra(packages, ["a@1.0.0", "n@1.0.0", "gone@1.0.0"], look)
    assert sorted(packages) == ["a@1.0.0", "n@1.0.0"]
    assert packages["n@1.0.0"].integrity == "sha512-n"
    assert missing == ["gone@1.0.0: no answer from the npm registry"]


def test_plan_lays_tarballs_out_as_the_registry_does(tmp_path):
    url = f"{REG}/@s/b/-/b-2.0.0.tgz"
    look = Lookup(tmp_path / "c.json", fetch_sizes=lambda urls: {url: 12})
    artifacts, unresolved = npm_mirror.plan(
        [Package("@s/b", "2.0.0", url, "sha512-x"), Package("a", "1", "https://x.invalid/a.tgz")],
        "hub",
        look,
    )
    (art,) = artifacts
    assert local_path(tmp_path, art) == tmp_path / "mirror/npm/@s/b/-/b-2.0.0.tgz"
    assert (art.size, art.integrity) == (12, "sha512-x")
    assert unresolved == ["a@1: size unknown"]


def sri(data: bytes) -> str:
    return "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()


def test_matches_integrity(tmp_path):
    path = tmp_path / "t.tgz"
    path.write_bytes(b"tarball")
    assert npm_mirror.matches_integrity(path, sri(b"tarball"))
    assert not npm_mirror.matches_integrity(path, sri(b"other"))
    assert npm_mirror.matches_integrity(path, ""), "the lockfile had no hash to hold it to"
    assert not npm_mirror.matches_integrity(path, "md5-abc"), "a hash we cannot check is no pass"


def test_verify_downloads_deletes_a_tarball_that_is_not_the_locked_one(tmp_path):
    look = Lookup(tmp_path / "c.json", fetch_sizes=lambda urls: dict.fromkeys(urls, 7))
    artifacts, _ = npm_mirror.plan(
        [
            Package("good", "1", "https://x.invalid/good.tgz", sri(b"tarball")),
            Package("bad", "1", "https://x.invalid/bad.tgz", sri(b"else")),
        ],
        "hub",
        look,
    )
    for art in artifacts:
        path = local_path(tmp_path, art)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"tarball")
    outcomes = [fetch.Outcome(a.id, fetch.DONE, 7) for a in artifacts]
    problems = npm_mirror.verify_downloads(tmp_path, artifacts, outcomes)
    assert len(problems) == 1 and problems[0].startswith("bad@1")
    assert {a.id: local_path(tmp_path, a).exists() for a in artifacts} == {
        "bad@1": False,
        "good@1": True,
    }
