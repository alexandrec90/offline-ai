"""`offline_ai.integrity`: presence, size, sha256 and the hash cache."""

from __future__ import annotations

import os

from conftest import PAYLOAD, PAYLOAD_SHA

from offline_ai import integrity
from offline_ai.manifest import local_path


def _place(root, art, data: bytes, suffix: str = ""):
    path = local_path(root, art)
    path.parent.mkdir(parents=True, exist_ok=True)
    path = path.with_name(path.name + suffix)
    path.write_bytes(data)
    return path


def test_sha256_file_matches_hashlib(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(PAYLOAD)
    assert integrity.sha256_file(p, chunk=7) == PAYLOAD_SHA


def test_missing_and_partial(small_manifest, tmp_path):
    m1 = small_manifest.artifact("m1")
    assert integrity.check(m1, tmp_path).state == integrity.MISSING
    _place(tmp_path, m1, PAYLOAD[:100], integrity.PART_SUFFIX)
    got = integrity.check(m1, tmp_path)
    assert (got.state, got.have_bytes, got.good) == (integrity.PARTIAL, 100, False)


def test_wrong_size_bad_hash_and_ok(small_manifest, tmp_path):
    m1 = small_manifest.artifact("m1")
    path = _place(tmp_path, m1, PAYLOAD[:-1])
    assert integrity.check(m1, tmp_path).state == integrity.WRONG_SIZE
    path.write_bytes(b"X" + PAYLOAD[1:])
    assert integrity.check(m1, tmp_path).state == integrity.BAD_HASH
    path.write_bytes(PAYLOAD)
    got = integrity.check(m1, tmp_path)
    assert got.state == integrity.OK and got.good


def test_unpinned_artifact_of_the_right_size_counts_as_good(small_manifest, tmp_path):
    m2 = small_manifest.artifact("m2")
    _place(tmp_path, m2, b"0123456789")
    got = integrity.check(m2, tmp_path)
    assert got.state == integrity.UNPINNED and got.good


def test_cache_skips_rehash_until_the_file_changes(small_manifest, tmp_path, monkeypatch):
    m1 = small_manifest.artifact("m1")
    path = _place(tmp_path, m1, PAYLOAD)
    cache: dict = {}
    assert integrity.check(m1, tmp_path, cache).state == integrity.OK
    integrity.save_cache(tmp_path, cache)
    calls = []
    monkeypatch.setattr(integrity, "sha256_file", lambda p: calls.append(p) or PAYLOAD_SHA)
    loaded = integrity.load_cache(tmp_path)
    assert integrity.check(m1, tmp_path, loaded).state == integrity.OK
    assert calls == []
    assert integrity.check(m1, tmp_path, loaded, rehash=True).state == integrity.OK
    assert calls == [path]
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert integrity.cached_hash(loaded, path) is None


def test_load_cache_tolerates_a_missing_or_corrupt_file(tmp_path):
    assert integrity.load_cache(tmp_path) == {}
    (tmp_path / integrity.CACHE_NAME).write_text("{not json", encoding="utf-8")
    assert integrity.load_cache(tmp_path) == {}
    (tmp_path / integrity.CACHE_NAME).write_text("[1]", encoding="utf-8")
    assert integrity.load_cache(tmp_path) == {}


def test_remember_hash_and_part_path(tmp_path):
    p = tmp_path / "f.gguf"
    p.write_bytes(b"abc")
    cache: dict = {}
    integrity.remember_hash(cache, p, "h")
    assert integrity.cached_hash(cache, p) == "h"
    assert integrity.part_path(p).name == "f.gguf.part"
