"""Shared helpers: load a `scripts/*.py` CLI as a module, and build small manifests."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# Every test sees the committed example identity, never this PC's hosts.local.toml: the
# same addresses in CI and on a workstation. A local-tier test that needs the real one
# asks for `manifest.real_identity()`.
os.environ["OFFLINE_AI_HOSTS"] = str(REPO_ROOT / "hosts.example.toml")


def load_script(name: str) -> ModuleType:
    """Import `scripts/<name>.py` under a private module name."""
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PAYLOAD = b"offline-ai test payload " * 1000
PAYLOAD_SHA = hashlib.sha256(PAYLOAD).hexdigest()


def manifest_data(**overrides: object) -> dict:
    """A small valid manifest as parsed TOML: two hosts, one server role."""
    data: dict = {
        "schema": 1,
        "store": {"root": r"C:\offline-ai", "pool": ""},
        "hosts": {
            "hub-pc": {
                "tailscale_ip": "100.1.1.1",
                "ram_gb": 16,
                "vram_gb": 8,
                "build": "cpu",
                "ssh": "",
            },
            "far-pc": {"tailscale_ip": "100.1.1.2", "ram_gb": 16, "build": "cpu", "ssh": "far-pc"},
        },
        "endpoints": {"chat": ["main"]},
        "roles": {
            "main": {"host": "hub-pc", "model": "m1", "port": 8080},
        },
        "artifact": [
            {
                "id": "m1",
                "kind": "model",
                "file": "m1.gguf",
                "size": len(PAYLOAD),
                "sha256": PAYLOAD_SHA,
                "url": "https://example.invalid/m1.gguf",
                "hosts": ["hub-pc"],
            },
            {
                "id": "m2",
                "kind": "model",
                "file": "m2.gguf",
                "size": 10,
                "sha256": "",
                "url": "https://example.invalid/m2.gguf",
                "hosts": ["far-pc"],
            },
            {
                "id": "alt",
                "kind": "model",
                "file": "alt.gguf",
                "size": 5,
                "sha256": "",
                "url": "https://example.invalid/alt.gguf",
                "hosts": ["hub-pc"],
                "optional": True,
            },
            {
                "id": "zip",
                "kind": "llama-cpp",
                "file": "llama.zip",
                "size": 3,
                "sha256": "",
                "url": "https://example.invalid/llama.zip",
                "hosts": ["hub-pc", "far-pc"],
                "build": "cpu",
                "version": "b1",
            },
        ],
    }
    data.update(overrides)
    return data


@pytest.fixture
def small_manifest():
    from offline_ai import manifest

    return manifest.parse(manifest_data())
