"""`offline_ai.lookup`: cached registry metadata, never a package."""

from __future__ import annotations

import gzip
import io
import json
import urllib.error

import pytest

from offline_ai import lookup

PYPI = {
    "info": {"version": "2.0"},
    "urls": [
        {
            "filename": "a-2.0-py3-none-any.whl",
            "url": "https://x.invalid/a",
            "size": 7,
            "digests": {"sha256": "ab"},
        }
    ],
}


class Registry:
    def __init__(self, answer):
        self.answer = answer
        self.urls: list[str] = []

    def __call__(self, url):
        self.urls.append(url)
        return self.answer


def test_a_fixed_version_is_asked_once_and_survives_a_restart(tmp_path):
    path, registry = tmp_path / "logs" / "c.json", Registry(PYPI)
    first = lookup.Lookup(path, fetch_json=registry)
    release = first.pypi("a", "2.0")
    assert release is not None and release["files"][0]["sha256"] == "ab"
    first.save()
    again = lookup.Lookup(path, online=False, fetch_json=registry)
    assert again.pypi("a", "2.0") == release
    assert registry.urls == ["https://pypi.org/pypi/a/2.0/json"]


def test_latest_is_asked_again_and_falls_back_to_the_cache(tmp_path):
    registry = Registry(PYPI)
    look = lookup.Lookup(tmp_path / "c.json", fetch_json=registry)
    look.pypi("a")
    look.pypi("a")
    assert registry.urls == ["https://pypi.org/pypi/a/json"] * 2
    registry.answer = None
    latest = look.pypi("a")
    assert latest is not None and latest["version"] == "2.0"


def test_npm_quotes_a_scope_and_keeps_the_integrity(tmp_path):
    registry = Registry({"dist": {"tarball": "https://x.invalid/t.tgz", "integrity": "sha512-x"}})
    look = lookup.Lookup(tmp_path / "c.json", fetch_json=registry)
    assert look.npm("@s/p", "1.0.0") == {"url": "https://x.invalid/t.tgz", "integrity": "sha512-x"}
    assert registry.urls == [f"{lookup.NPM_REGISTRY}/@s%2Fp/1.0.0"]


def test_offline_answers_only_from_the_cache(tmp_path):
    def never(_):
        pytest.fail("went online")

    look = lookup.Lookup(tmp_path / "c.json", online=False, fetch_json=never, fetch_sizes=never)
    assert look.pypi("a", "1") is None
    assert look.sizes(["https://x.invalid/a"]) == {}


def test_sizes_asks_only_for_what_it_lacks(tmp_path):
    asked = []

    def sizes(urls):
        asked.append(list(urls))
        return {u: 5 for u in urls if u != "gone"}

    look = lookup.Lookup(tmp_path / "c.json", fetch_sizes=sizes)
    assert look.sizes(["a", "gone"]) == {"a": 5}
    assert look.sizes(["a", "b"]) == {"a": 5, "b": 5}
    assert asked == [["a", "gone"], ["b"]]


def test_a_corrupt_cache_is_an_empty_one(tmp_path):
    path = tmp_path / "c.json"
    path.write_text("{", encoding="utf-8")
    assert lookup.Lookup(path).cache == {}


def test_size_from_reads_the_range_total_or_the_whole_length():
    assert lookup.size_from(206, {"Content-Range": "bytes 0-0/24804"}) == 24804
    assert lookup.size_from(206, {"Content-Range": "bytes 0-0/*"}) == 0
    assert lookup.size_from(200, {"Content-Length": "12"}) == 12
    assert lookup.size_from(200, {}) == 0
    assert lookup.size_from(404, {"Content-Length": "12"}) == 0


class FakeConnection:
    """Answers by path: `/ok` in part, `/whole` in full, `/down` not at all."""

    opened = 0
    read_whole = False

    def __init__(self, host, timeout):
        type(self).opened += 1
        self.path = ""

    def request(self, method, path, headers):
        assert method == "GET" and headers["Range"] == "bytes=0-0"
        self.path = path
        if path.startswith("/down"):
            raise OSError("no route")

    def getresponse(self):
        self.status = 200 if self.path == "/whole" else 206
        self.headers = {"Content-Range": "bytes 0-0/9", "Content-Length": "900"}
        return self

    def read(self):
        if self.status == 200:
            type(self).read_whole = True

    def close(self):
        pass


def test_remote_sizes_never_reads_a_whole_file():
    FakeConnection.read_whole = False
    sizes = lookup.remote_sizes(
        ["https://x.invalid/ok", "https://x.invalid/whole"], connect=FakeConnection
    )
    assert sizes == {"https://x.invalid/ok": 9, "https://x.invalid/whole": 900}
    assert not FakeConnection.read_whole


def test_remote_sizes_gives_up_on_a_dead_link():
    FakeConnection.opened = 0
    urls = [f"https://x.invalid/down{i}" for i in range(lookup.WORKERS * 10)]
    assert lookup.remote_sizes(urls, connect=FakeConnection) == {}
    assert FakeConnection.opened == lookup.WORKERS * lookup.GIVE_UP_AFTER


def test_get_json_unzips_and_turns_failure_into_none(monkeypatch):
    class Response(io.BytesIO):
        headers = {"Content-Encoding": "gzip"}  # noqa: RUF012 - a stand-in, never mutated

    body = gzip.compress(json.dumps({"a": 1}).encode())
    monkeypatch.setattr(lookup.urllib.request, "urlopen", lambda req, timeout: Response(body))
    assert lookup.get_json("https://x.invalid") == {"a": 1}

    def down(req, timeout):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(lookup.urllib.request, "urlopen", down)
    assert lookup.get_json("https://x.invalid") is None
