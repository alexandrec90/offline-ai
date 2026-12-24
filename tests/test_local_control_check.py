"""`checks/local_control.py`, the measurement behind the no-relay acceptance check."""

from __future__ import annotations

import importlib.util
import json
import tomllib

import pytest
from conftest import REPO_ROOT

from offline_ai import manifest, remote


@pytest.fixture(scope="module")
def check():
    path = REPO_ROOT / "checks" / "local_control.py"
    spec = importlib.util.spec_from_file_location("_check_local_control", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _answers(**facts):
    return lambda argv, timeout: (0, remote.MARKER + json.dumps(facts))


def test_a_pc_that_controls_its_own_model_measures_clean(check):
    got = check.measure(manifest.load(), "gpu-desktop", _answers(task=True, may=True))
    assert got == {
        "other_pcs_used": 0,
        "status_failures": 0,
        "models_the_owner_cannot_start": 0,
        "models_checked": 1,
    }


def test_each_failure_is_counted(check, monkeypatch):
    monkeypatch.setattr(remote, "route", lambda *a, **k: remote.Route("relay"))
    got = check.measure(manifest.load(), "gpu-desktop", _answers(error="timed out", may=False))
    assert got["other_pcs_used"] == got["status_failures"] == 1
    assert got["models_the_owner_cannot_start"] == 1


@pytest.mark.parametrize("here", ["laptop", None])
def test_a_pc_with_no_model_started_by_hand_asks_nothing(check, here):
    def never(argv, timeout):
        raise AssertionError(argv)

    assert set(check.measure(manifest.load(), here, never).values()) == {0}


def test_every_bound_is_a_value_the_script_prints(check):
    path = REPO_ROOT / "checks" / "local-control-without-relay.toml"
    bounds = tomllib.loads(path.read_text(encoding="utf-8"))["measure"]
    assert set(bounds) <= set(check.measure(manifest.load(), None))
