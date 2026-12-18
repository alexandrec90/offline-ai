"""`offline_ai.fetch` and `scripts/fetch.py`: planning, resumable download, the gate."""

from __future__ import annotations

import io
import json
import urllib.error
from datetime import datetime
from datetime import time as dtime

import pytest
from conftest import PAYLOAD, PAYLOAD_SHA, load_script, manifest_data

from offline_ai import fetch, integrity, manifest
from offline_ai.manifest import local_path


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, status: int = 200):
        super().__init__(data)
        self.status = status


class FakeServer:
    """Serves PAYLOAD, honouring Range unless told not to; can cut off mid-stream."""

    def __init__(self, data: bytes = PAYLOAD, honour_range: bool = True, cut_at: int = 0):
        self.data = data
        self.honour_range = honour_range
        self.cut_at = cut_at
        self.requests: list[int] = []

    def __call__(self, url: str, start: int):
        self.requests.append(start)
        if start and self.honour_range:
            body, status = self.data[start:], 206
        else:
            body, status = self.data, 200
        if self.cut_at:
            body, self.cut_at = body[: self.cut_at], 0
            resp = FakeResponse(body, status)
            real_read = resp.read

            def read(n=-1):
                block = real_read(n)
                if not block:
                    raise OSError("connection reset")
                return block

            resp.read = read  # type: ignore[method-assign]  # simulate a dropped socket
            return resp
        return FakeResponse(body, status)


def quiet_gate(**kw) -> fetch.Gate:
    clock = kw.pop("clock", lambda: datetime(2026, 12, 15, 2, 0))
    return fetch.Gate(
        yield_to=kw.pop("yield_to", ()),
        clock=clock,
        sleep=kw.pop("sleep", lambda s: None),
        tasklist=kw.pop("tasklist", lambda: ""),
        **kw,
    )


@pytest.fixture
def m1(small_manifest):
    return small_manifest.artifact("m1")


def test_select_by_host_dedupes_and_skips_optional(small_manifest):
    ids = [a.id for a in fetch.select(small_manifest, ["hub-pc", "far-pc"])]
    assert ids == ["m1", "m2", "zip"]
    ids = [a.id for a in fetch.select(small_manifest, ["hub-pc"], include_optional=True)]
    assert ids == ["m1", "alt", "zip"]


def test_select_fetches_an_optional_model_once_a_role_runs_it():
    data = manifest_data()
    data["roles"]["main"]["model"] = "alt"
    ids = [a.id for a in fetch.select(manifest.parse(data), ["hub-pc"])]
    assert ids == ["m1", "alt", "zip"]


def test_select_by_id_and_unknown_id(small_manifest):
    assert [a.id for a in fetch.select(small_manifest, [], ["alt"])] == ["alt"]
    with pytest.raises(fetch.FetchError, match="unknown artifact"):
        fetch.select(small_manifest, [], ["ghost"])


def test_plan_counts_only_missing_bytes(small_manifest, tmp_path, m1):
    path = local_path(tmp_path, m1)
    path.parent.mkdir(parents=True)
    integrity.part_path(path).write_bytes(PAYLOAD[:1000])
    items = fetch.plan([m1, small_manifest.artifact("zip")], tmp_path)
    assert [it.need_bytes for it in items] == [len(PAYLOAD) - 1000, 3]
    text = fetch.format_plan(items, 8)
    assert "partial" in text and "TOTAL" in text and "eta@8Mbps" in text


def test_plan_item_need_bytes(m1):
    def item(state, have):
        return fetch.PlanItem(m1, integrity.Check("m1", "p", state, have, m1.size))

    assert item(integrity.OK, m1.size).need_bytes == 0
    assert item(integrity.PARTIAL, 10).need_bytes == m1.size - 10
    assert item(integrity.MISSING, 0).need_bytes == m1.size
    assert item(integrity.BAD_HASH, m1.size).need_bytes == m1.size


def test_human_bytes_and_eta():
    assert fetch.human_bytes(999) == "999 B"
    assert fetch.human_bytes(13_806_312_608) == "13.8 GB"
    assert fetch.eta(0, 8) == "-"
    assert fetch.eta(13_806_312_608, 8) == "3h50m"


@pytest.mark.parametrize(
    ("spec", "now", "inside"),
    [
        ("01:00-07:00", dtime(3, 0), True),
        ("01:00-07:00", dtime(7, 0), False),
        ("22:00-06:00", dtime(23, 30), True),
        ("22:00-06:00", dtime(5, 59), True),
        ("22:00-06:00", dtime(12, 0), False),
    ],
)
def test_windows_including_ones_that_wrap_midnight(spec, now, inside):
    assert fetch.in_window(now, fetch.parse_window(spec)) is inside


def test_in_window_without_a_window_is_always_open():
    assert fetch.in_window(dtime(12, 0), None)


@pytest.mark.parametrize("spec", ["", "1-2-3", "25:00-01:00", "03:00-03:00"])
def test_parse_window_refuses_nonsense(spec):
    with pytest.raises(fetch.FetchError):
        fetch.parse_window(spec)


def test_running_images_and_busy_with():
    csv = '"System","4","Services","0","1 K"\n"D2R.exe","30776","Console","1","852,868 K"\n'
    assert fetch.running_images(csv) == {"system", "d2r.exe"}
    assert fetch.busy_with(["D2R.exe"], lambda: csv) == "D2R.exe"
    assert fetch.busy_with(["other.exe"], lambda: csv) is None
    assert fetch.busy_with([], lambda: csv) is None


def test_windows_tasklist_returns_stdout_or_nothing(monkeypatch):
    class Proc:
        stdout = '"D2R.exe","1"'

    monkeypatch.setattr(fetch.subprocess, "run", lambda *a, **k: Proc())
    assert fetch.windows_tasklist() == '"D2R.exe","1"'

    def missing(*a, **k):
        raise OSError("not windows")

    monkeypatch.setattr(fetch.subprocess, "run", missing)
    assert fetch.windows_tasklist() == ""


def test_open_url_sends_range_only_when_resuming(monkeypatch):
    sent = []
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda req, timeout: sent.append(req))
    fetch.open_url("https://example.invalid/f", 0)
    fetch.open_url("https://example.invalid/f", 42)
    assert sent[0].get_header("Range") is None
    assert sent[1].get_header("Range") == "bytes=42-"
    assert sent[1].get_header("User-agent") == fetch.USER_AGENT


def test_gate_methods_directly():
    t = [100.0]
    polls = []
    gate = quiet_gate(
        yield_to=["D2R.exe"],
        monotonic=lambda: t[0],
        tasklist=lambda: polls.append(1) or '"D2R.exe","1"',
        window=fetch.parse_window("01:00-07:00"),
    )
    assert gate.stop_reason() is None
    assert gate.game_running() == "D2R.exe"
    assert gate.game_running() is None and len(polls) == 1  # rate-limited
    assert gate.game_running(force=True) == "D2R.exe"
    late = quiet_gate(
        clock=lambda: datetime(2026, 12, 15, 9, 0), window=fetch.parse_window("01:00-07:00")
    )
    assert late.stop_reason() == "outside the download window"
    assert quiet_gate().wait_while_game() is None


def test_download_fresh_verifies_and_promotes(tmp_path, m1):
    cache: dict = {}
    out = fetch.download(m1, tmp_path, quiet_gate(), FakeServer(), cache)
    assert out.state == fetch.DONE
    final = local_path(tmp_path, m1)
    assert final.read_bytes() == PAYLOAD
    assert not integrity.part_path(final).exists()
    assert integrity.cached_hash(cache, final) == PAYLOAD_SHA


def test_download_resumes_with_a_range_request(tmp_path, m1):
    final = local_path(tmp_path, m1)
    final.parent.mkdir(parents=True)
    integrity.part_path(final).write_bytes(PAYLOAD[:5000])
    server = FakeServer()
    assert fetch.download(m1, tmp_path, quiet_gate(), server).state == fetch.DONE
    assert server.requests == [5000]
    assert final.read_bytes() == PAYLOAD


def test_download_restarts_when_the_server_ignores_range(tmp_path, m1):
    final = local_path(tmp_path, m1)
    final.parent.mkdir(parents=True)
    integrity.part_path(final).write_bytes(PAYLOAD[:5000])
    out = fetch.download(m1, tmp_path, quiet_gate(), FakeServer(honour_range=False))
    assert out.state == fetch.DONE
    assert final.read_bytes() == PAYLOAD


def test_a_complete_part_is_promoted_without_a_request(tmp_path, m1):
    final = local_path(tmp_path, m1)
    final.parent.mkdir(parents=True)
    integrity.part_path(final).write_bytes(PAYLOAD)
    server = FakeServer()
    assert fetch.download(m1, tmp_path, quiet_gate(), server).state == fetch.DONE
    assert server.requests == []


def test_an_oversized_part_is_discarded(tmp_path, m1):
    final = local_path(tmp_path, m1)
    final.parent.mkdir(parents=True)
    integrity.part_path(final).write_bytes(PAYLOAD + b"junk")
    assert fetch.download(m1, tmp_path, quiet_gate(), FakeServer()).state == fetch.DONE
    assert final.read_bytes() == PAYLOAD


def test_bad_hash_fails_and_removes_the_part(tmp_path, m1):
    corrupt = b"Y" + PAYLOAD[1:]
    out = fetch.download(m1, tmp_path, quiet_gate(), FakeServer(corrupt))
    assert out.state == fetch.FAILED and "sha256" in out.detail
    final = local_path(tmp_path, m1)
    assert not final.exists() and not integrity.part_path(final).exists()


def test_short_body_fails_and_keeps_the_part_for_resume(tmp_path, m1):
    out = fetch.download(m1, tmp_path, quiet_gate(), FakeServer(PAYLOAD[:100]))
    assert out.state == fetch.FAILED and "got 100 bytes" in out.detail
    assert integrity.part_path(local_path(tmp_path, m1)).stat().st_size == 100


def test_network_errors_become_outcomes_not_exceptions(tmp_path, m1):
    def http_404(url, start):
        raise urllib.error.HTTPError(url, 404, "nf", {}, None)

    def unreachable(url, start):
        raise urllib.error.URLError("no route")

    assert "HTTP 404" in fetch.download(m1, tmp_path, quiet_gate(), http_404).detail
    assert "cannot reach" in fetch.download(m1, tmp_path, quiet_gate(), unreachable).detail
    out = fetch.download(m1, tmp_path, quiet_gate(), FakeServer(cut_at=2000))
    assert out.state == fetch.FAILED and "interrupted" in out.detail


def test_outside_the_window_nothing_is_requested(tmp_path, m1):
    gate = quiet_gate(
        clock=lambda: datetime(2026, 12, 15, 12, 0), window=fetch.parse_window("01:00-07:00")
    )
    server = FakeServer()
    out = fetch.download(m1, tmp_path, gate, server)
    assert out.state == fetch.PAUSED and server.requests == []


def test_a_running_game_yields_and_run_waits_for_it_to_end(small_manifest, tmp_path, m1):
    # download sees the game, then wait_while_game polls: game, game, gone.
    polls = iter(['"D2R.exe","1"', '"D2R.exe","1"', '"D2R.exe","1"', ""])
    slept: list[float] = []
    clock_t = [0.0]
    gate = quiet_gate(
        yield_to=["D2R.exe"],
        tasklist=lambda: next(polls, ""),
        sleep=slept.append,
        monotonic=lambda: clock_t[0],
    )
    server = FakeServer()
    outcomes = fetch.run(fetch.plan([m1], tmp_path), tmp_path, gate, server)
    assert [o.state for o in outcomes] == [fetch.DONE]
    assert slept == [fetch.YIELD_POLL_SECONDS, fetch.YIELD_POLL_SECONDS]
    assert server.requests == [0]


def test_window_closing_while_yielding_pauses_the_run(small_manifest, tmp_path, m1):
    times = iter([datetime(2026, 12, 15, 6, 59), datetime(2026, 12, 15, 7, 1)])
    gate = quiet_gate(
        yield_to=["D2R.exe"],
        tasklist=lambda: '"D2R.exe","1"',
        clock=lambda: next(times, datetime(2026, 12, 15, 7, 1)),
        window=fetch.parse_window("01:00-07:00"),
    )
    zip_art = small_manifest.artifact("zip")
    outcomes = fetch.run(fetch.plan([m1, zip_art], tmp_path), tmp_path, gate, FakeServer())
    assert [o.state for o in outcomes] == [fetch.PAUSED]
    assert "yielding to D2R.exe" in outcomes[0].detail


def test_run_retries_failures_then_moves_on(small_manifest, tmp_path, m1):
    calls = []

    def flaky(url, start):
        calls.append(start)
        raise urllib.error.URLError("down")

    slept: list[float] = []
    outcomes = fetch.run(
        fetch.plan([m1, small_manifest.artifact("zip")], tmp_path),
        tmp_path,
        quiet_gate(sleep=slept.append, retries=2, retry_wait=5),
        flaky,
    )
    assert [o.state for o in outcomes] == [fetch.FAILED, fetch.FAILED]
    assert len(calls) == 6 and slept == [5, 5, 5, 5]


def test_run_skips_good_files_and_replaces_bad_ones(tmp_path, m1):
    final = local_path(tmp_path, m1)
    final.parent.mkdir(parents=True)
    final.write_bytes(b"Z" + PAYLOAD[1:])
    outcomes = fetch.run(fetch.plan([m1], tmp_path), tmp_path, quiet_gate(), FakeServer())
    assert outcomes[0].state == fetch.DONE and final.read_bytes() == PAYLOAD
    again = fetch.run(fetch.plan([m1], tmp_path), tmp_path, quiet_gate(), FakeServer())
    assert again[0].state == fetch.SKIPPED


def test_throttle_sleeps_to_hold_the_cap():
    slept: list[float] = []
    gate = quiet_gate(max_mbps=8, sleep=slept.append, monotonic=lambda: 0.5)
    gate.throttle(1_000_000, started=0.0)  # 8 Mbit at 8 Mbps = 1 s; 0.5 s elapsed
    assert slept == [pytest.approx(0.5)]
    quiet_gate(sleep=slept.append).throttle(10**9, 0.0)  # uncapped
    assert len(slept) == 1


def test_schtasks_argv_registers_a_daily_windowed_go():
    argv = fetch.schtasks_argv(
        r"C:\py\python.exe", r"C:\r\scripts\fetch.py", "01:00", "01:00-07:00", 6, ["--host", "x"]
    )
    assert argv[:4] == ["schtasks", "/Create", "/F", "/TN"]
    assert argv[argv.index("/ST") + 1] == "01:00"
    tr = argv[argv.index("/TR") + 1]
    assert "--go --window 01:00-07:00 --max-mbps 6 --host x" in tr
    with pytest.raises(ValueError):
        fetch.schtasks_argv("p", "s", "25:99", "01:00-07:00", 0)


# --- scripts/fetch.py ---------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, monkeypatch):
    mod = load_script("fetch")
    monkeypatch.setattr(mod, "LOG", tmp_path / "logs" / "fetch.json")
    monkeypatch.setenv(manifest.HOME_ENV, str(tmp_path / "store"))
    path = tmp_path / "models.toml"
    path.write_text(_toml(manifest_data()), encoding="utf-8")
    return mod, path


def _toml(data: dict) -> str:
    """Just enough TOML for the test manifest (tomllib cannot write)."""

    def val(v):
        return json.dumps(v) if not isinstance(v, bool) else str(v).lower()

    lines = [f"schema = {data['schema']}", "[store]"]
    lines += [f"{k} = {val(v)}" for k, v in data["store"].items()]
    for name, host in data["hosts"].items():
        lines.append(f"[hosts.{name}]")
        lines += [f"{k} = {val(v)}" for k, v in host.items()]
    lines.append("[endpoints]")
    lines += [f"{k} = {val(v)}" for k, v in data["endpoints"].items()]
    for name, role in data["roles"].items():
        lines.append(f"[roles.{name}]")
        lines += [f"{k} = {val(v)}" for k, v in role.items()]
    for art in data["artifact"]:
        lines.append("[[artifact]]")
        lines += [f"{k} = {val(v)}" for k, v in art.items()]
    return "\n".join(lines) + "\n"


def test_cli_is_a_dry_run_by_default(cli, capsys, monkeypatch):
    mod, path = cli
    monkeypatch.setattr(fetch, "run", lambda *a, **k: pytest.fail("dry run downloaded"))
    assert mod.main(["--manifest", str(path)]) == 0
    assert "dry run: nothing downloaded" in capsys.readouterr().out
    log = json.loads(mod.LOG.read_text(encoding="utf-8"))
    assert log["action"] == "plan" and {i["artifact_id"] for i in log["items"]} == {
        "m1",
        "m2",
        "zip",
    }


def test_cli_go_downloads_and_logs_failures(cli, monkeypatch):
    mod, path = cli
    seen = {}

    def fake_run(items, root, gate, cache=None):
        seen["gate"] = gate
        return [fetch.Outcome("m1", fetch.FAILED, 0, "boom")]

    monkeypatch.setattr(fetch, "run", fake_run)
    code = mod.main(
        [
            "--manifest",
            str(path),
            "--go",
            "--max-mbps",
            "4",
            "--window",
            "01:00-07:00",
            "--no-yield",
        ]
    )
    assert code == 1
    assert seen["gate"].max_mbps == 4 and seen["gate"].yield_to == ()
    log = json.loads(mod.LOG.read_text(encoding="utf-8"))
    assert log["ok"] is False and log["outcomes"][0]["detail"] == "boom"


def test_cli_unknown_host_is_an_error_with_a_log(cli, capsys):
    mod, path = cli
    assert mod.main(["--manifest", str(path), "--host", "ghost"]) == 2
    assert "unknown host" in json.loads(mod.LOG.read_text(encoding="utf-8"))["error"]


def test_cli_schedule_registers_the_task(cli, monkeypatch):
    mod, path = cli
    calls = []

    class Done:
        returncode = 0
        stdout = "SUCCESS"
        stderr = ""

    monkeypatch.setattr(mod.subprocess, "run", lambda argv, **k: calls.append(argv) or Done())
    assert mod.main(["--manifest", str(path), "--schedule", "01:30", "--host", "far-pc"]) == 0
    tr = calls[0][calls[0].index("/TR") + 1]
    assert "--window 01:00-07:00" in tr and "--host far-pc" in tr


def test_cli_bad_window_is_a_logged_error_not_a_traceback(cli):
    """Regression: --window was parsed outside the try, so a typo crashed the run."""
    mod, path = cli
    assert mod.main(["--manifest", str(path), "--go", "--window", "1am-7am"]) == 2
    assert "HH:MM-HH:MM" in json.loads(mod.LOG.read_text(encoding="utf-8"))["error"]


def test_check_hosts_names_the_unknown_one(cli, small_manifest):
    mod, _ = cli
    mod.check_hosts(small_manifest, ["hub-pc"])
    with pytest.raises(fetch.FetchError, match="'ghost'"):
        mod.check_hosts(small_manifest, ["hub-pc", "ghost"])


def test_schedule_defaults_the_window(cli, monkeypatch):
    mod, _ = cli
    calls = []

    class Done:
        returncode = 5
        stdout = ""
        stderr = "ERROR: access denied"

    monkeypatch.setattr(mod.subprocess, "run", lambda argv, **k: calls.append(argv) or Done())
    args = mod.build_parser().parse_args(["--schedule", "02:00"])
    assert mod.schedule(args) == 5
    assert "--window 01:00-07:00" in calls[0][calls[0].index("/TR") + 1]
    assert "access denied" in json.loads(mod.LOG.read_text(encoding="utf-8"))["output"]


def test_write_log_creates_logs_and_overwrites(cli):
    mod, _ = cli
    mod.write_log({"a": 1})
    mod.write_log({"b": 2})
    assert json.loads(mod.LOG.read_text(encoding="utf-8")) == {"b": 2}


def test_yield_list_and_schedule_extra(cli):
    mod, _ = cli
    args = mod.build_parser().parse_args(["--yield-to", "game.exe", "--include-optional"])
    assert mod.yield_list(args) == ("game.exe",)
    assert mod.schedule_extra(args) == ["--include-optional", "--yield-to", "game.exe"]
    args = mod.build_parser().parse_args([])
    assert mod.yield_list(args) == fetch.DEFAULT_YIELD_TO
    assert mod.yield_list(mod.build_parser().parse_args(["--no-yield"])) == ()
