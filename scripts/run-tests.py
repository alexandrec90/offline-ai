#!/usr/bin/env python3
"""Run the application test suite and write failures to a parseable artifact.

Same contract as `lint-all.py`: the agent fixing a failure reads
`logs/test-failures.log`, not the terminal. Each failure block is capped so one
broken test cannot flood the artifact and bury the other twenty.

**The default is the tests named by what changed**, not the suite: every file
changed since the branch left `origin/<default>`, mapped to `tests/test_<stem>.py`
and to each test holding a `# run-tests: reads <path>` line that covers it,
plus `CONTRACT_TESTS`, which read every module and instruction file. Where
`.devkit.toml` turns the `[frontend]` tier on, a changed source under its `src` runs
`vitest related` instead, which follows the imports to the tests that reach it.
Where it turns the `[desktop]` tier on, a changed C# source runs the solution's tests
through `scripts/desktop.py test`, and so does every whole-suite run, on Windows alone.
Named test files run with the contract tests too, unless `--only` says just these.
The whole suite is CI's, the push gate's (`PRE_COMMIT` is in the environment under
pre-commit) and `--all`'s. Where git cannot say what changed, the suite runs.

Every pytest run prints its slowest test files, seconds summed per file, pass or fail:
a CI log of the whole suite is how long each file takes, so a session balancing shards
reads it there instead of running the suite itself (6dfc93ab).

Usage:
    python scripts/run-tests.py             # the tests for what changed
    python scripts/run-tests.py --all       # the whole application suite
    python scripts/run-tests.py --changed   # pytest's last-failed subset
    python scripts/run-tests.py tests/test_a.py tests/test_b.py::test_c   # these, and the contracts
    python scripts/run-tests.py --only tests/test_a.py                    # just these
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACT = REPO_ROOT / "logs" / "test-failures.log"
USAGE = "%(prog)s [-h] [--all | --changed] [--only] [test file or pytest argument ...]"
# `--changed` is not `lint-all.py --changed`: a fixer took it for the changed files and
# read "passed" as theirs tested (e6929429), so the run says what it is.
LAST_FAILED_NOTE = (
    "run-tests: --changed reruns the tests that failed last time (every test when none "
    "did), not the files you changed -- run it bare for those"
)

# Where the whole suite is the point: CI, and the push gate that mirrors it (pre-commit
# exports `PRE_COMMIT` into every hook's environment).
FULL_SUITE_ENV = ("CI", "PRE_COMMIT")
# Where a changed module's test is looked for: the project's suite, then the vendored
# tier's beside the scripts it tests.
TEST_DIRS = ("tests", "scripts/hooks/tests")
# How a test says which files that are not its module it reads: a line of its own holding
# `# run-tests: reads stacks/ .env.example`, repo-relative, a directory ending in a slash.
# No file name leads from a compose file to the test that checks every stack, so a change
# to one alone ran nothing that reads it (homelab, a806f1b9).
READS = re.compile(r"^# run-tests: reads (.+)$", re.M)
READS_HINT = (
    "run-tests:   a test that reads one runs for it once it holds the line"
    " `# run-tests: reads <path>` (a directory ends in /)"
)
# The vendored tests that hold every module and instruction file to a contract -- the
# 500-line ceiling on `CLAUDE.md` and the rules, the structure ratchet, a test for each
# public symbol -- so no changed file's name maps to them, and a run of "the tests for
# what changed" skipped exactly what the gate then went red on: roguelike's CLAUDE.md at
# 500 lines, social-scraper's run-tests.py past the complexity limit (2026-10-01). About
# twenty seconds together; one the project does not hold is skipped. Named test files
# get them too, in runs of their own so the files' options do not bind to them: a
# session that named its files got none, and ran all of `scripts/hooks/tests` to reach
# them (devkit, 9caa3f5d). `--only` is the run of just the named files.
CONTRACT_TESTS = (
    "scripts/hooks/tests/test_repo_contract.py",
    "scripts/hooks/tests/test_structure_check.py",
    "scripts/hooks/tests/test_untested_symbols.py",
)
# What the `[frontend]` tier's tests are found from. Only a `.py` names a test by its
# stem, so a TypeScript-only change used to print "no test named for" each file and run
# nothing, with the vitest tier switched on (roguelike, bfbdaba6).
FRONTEND_SUFFIXES = (
    ".ts",
    ".tsx",
    ".mts",
    ".cts",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".vue",
    ".svelte",
)
# The vendored reader of `.devkit.toml`, which owns the tier's defaults.
HARNESS_CONFIG = Path("scripts") / "hooks" / "harness_config.py"
# The `[desktop]` tier: a change to any of these runs the C# tests, through the driver
# the gated tier vendors. `dotnet test` takes the whole solution, never a file list.
DESKTOP_SUFFIXES = (".cs", ".xaml", ".csproj", ".props", ".targets", ".slnx", ".sln")
DESKTOP_DRIVER = Path("scripts") / "desktop.py"
WINDOWS = os.name == "nt"
# How much of a failed vitest run the artifact keeps: its summary is at the end.
VITEST_TAIL_LINES = 120
# The per-test timeout of this runner's own vitest run, which shares the machine with
# every other agent's: roguelike's synchronous `src/knobs.test.ts`, 28 ms alone, timed
# out at vitest's default 5 s while imports took 37 s instead of 11 (bff74201). A test
# that hangs still fails; the project's own config, and CI, keep their timeout.
VITEST_TEST_TIMEOUT_MS = 60_000

# Per-failure line cap. Chosen to hold a first-party traceback plus the assertion
# without letting a single deep failure crowd out the rest of the run.
MAX_LINES_PER_FAILURE = 25

# pytest's EXIT_NOTESTSCOLLECTED, which is not a failure of this runner. It matters
# because `stop.py` calls this script with explicit targets (the changed files under
# tests/): editing a helper that holds no tests of its own — a conftest.py, a support
# module — collects nothing, and reporting that as a failure blocks the stop with "no
# tests ran", which no source edit can resolve. A named test file is another matter: see
# `nothing_ran`.
PYTEST_NO_TESTS_COLLECTED = 5

# A test marked for a tier `scripts/e2e.py` runs, which `addopts` deselects here, and the
# command that runs it.
TIER_MARK = re.compile(r"^\s*(?:@|\w+\s*=.*?)?pytest\.mark\.(ci_e2e|local)\b", re.M)
TIERS = {"ci_e2e": "python scripts/e2e.py --ci", "local": "python scripts/e2e.py"}


# An SGR escape sequence. A scheduled job runs under `FORCE_COLOR`, so pytest colours
# its output, and a coloured section banner or test header opens with one:
# `startswith("=")` missed the summary's banner, the durations section swallowed every
# line after it, and the artifact named no failing test while it held the failure's block.
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def plain(text: str) -> str:
    """`text` with its terminal colour codes removed. Pure."""
    return ANSI_ESCAPE.sub("", text)


def filter_output(raw: str) -> str:
    """Keep the failure sections; drop passing noise and third-party frames.

    Pure, so it is unit-testable without running pytest.
    """
    lines = plain(raw).splitlines()
    keep: list[str] = []
    in_failures = in_durations = False
    for line in lines:
        # `--durations=0` prints between the failures and the summary: what it times
        # is `durations_report`'s, not the artifact's.
        if line.startswith("="):
            in_durations = bool(DURATIONS_BANNER.search(line))
        if in_durations:
            continue
        # ERRORS holds what a test file that would not import raised (2619186f).
        if "= ERRORS =" in line or "= FAILURES =" in line:
            in_failures = True
        if "= short test summary info =" in line:
            in_failures = True
        if in_failures:
            # Library internals are noise: an agent cannot fix a frame inside
            # site-packages, and a 100-line SQLAlchemy traceback hides the one
            # first-party frame that matters.
            if "site-packages" in line or "/lib/python" in line:
                continue
            keep.append(line)
    return "\n".join(keep).strip()


# What `--durations=0` prints: its banner, and a line per phase of a test that took
# 5 ms or more, `0.52s call     tests/test_x.py::test_y`.
DURATIONS_FLAG = "--durations=0"
DURATIONS_BANNER = re.compile(r"=+ slowest (?:\d+ )?durations =+")
DURATION_LINE = re.compile(
    r"^\s*(?P<secs>\d+(?:\.\d+)?)s\s+(?:setup|call|teardown)\s+(?P<file>[^\s:]+)::", re.M
)
SLOWEST_FILES = 10


def file_durations(raw: str) -> list[tuple[str, float]]:
    """Seconds per test file in a `--durations=0` run's output, slowest first. Pure."""
    totals: dict[str, float] = {}
    for found in DURATION_LINE.finditer(raw):
        totals[found["file"]] = totals.get(found["file"], 0.0) + float(found["secs"])
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))


def durations_report(raw: str, limit: int = SLOWEST_FILES) -> list[str]:
    """The lines naming a run's slowest test files; none where it timed nothing.

    Printed pass or fail, because a passing run otherwise says only "passed", and a
    session sharding a CI suite by time then measured it by running the whole suite
    itself (6dfc93ab)."""
    ranked = file_durations(raw)
    if not ranked:
        return []
    head = f"run-tests: slowest test files, seconds per file ({len(ranked)} timed):"
    return [head, *(f"run-tests:   {secs:8.2f}  {path}" for path, secs in ranked[:limit])]


SUMMARY_BANNER = "= short test summary info ="

# The short summary is the run's index -- one `FAILED <id>` line per failure, which is
# what devkit's fix pass builds a fix prompt's test list from -- so it is never capped
# as a block. Riding on the last failure's block, it lost every FAILED line after the
# first long message to that block's cap. Each entry keeps its headline and this many
# of the lines its message continues on; the whole message is in the block above.
SUMMARY_LINES_PER_ENTRY = 3


def cap_failure_blocks(text: str, limit: int = MAX_LINES_PER_FAILURE) -> str:
    """Truncate each `___ test_name ___` block to `limit` lines, noting the cut, and
    each short-summary entry to its headline plus `SUMMARY_LINES_PER_ENTRY` lines."""
    lines = text.splitlines()
    cut = next((i for i, line in enumerate(lines) if SUMMARY_BANNER in line), len(lines))
    return "\n".join([*_cap_blocks(lines[:cut], limit), *_cap_summary(lines[cut:])])


def _cap_summary(lines: list[str]) -> list[str]:
    """The summary with every entry's headline kept; an indented continuation is capped."""
    out: list[str] = []
    extra = kept = 0
    for line in lines:
        if line and not line[0].isspace():
            out.extend(_more(extra))
            out.append(line)
            extra = kept = 0
        elif kept < SUMMARY_LINES_PER_ENTRY:
            out.append(line)
            kept += 1
        else:
            extra += 1
    return out + _more(extra)


def _more(count: int) -> list[str]:
    return [f"  ... ({count} more lines, truncated)"] if count else []


def _cap_blocks(lines: list[str], limit: int) -> list[str]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.startswith("_" * 5) and current:
            blocks.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append(current)

    out: list[str] = []
    for block in blocks:
        if len(block) > limit:
            out.extend(block[:limit])
            out.append(f"... ({len(block)} lines total, truncated)")
        else:
            out.extend(block)
    return out


def default_branch(root: Path, run=subprocess.run) -> str:
    """`origin/HEAD`'s branch, else whichever of `main` and `master` origin has, else `main`."""

    def git(*args: str):
        return run(["git", *args], cwd=root, capture_output=True, text=True, check=False)

    head = git("symbolic-ref", "--quiet", "refs/remotes/origin/HEAD")
    ref = (head.stdout or "").strip()
    if head.returncode == 0 and ref.startswith("refs/remotes/origin/"):
        return ref.rsplit("/", 1)[1]
    for candidate in ("main", "master"):
        if (
            git("rev-parse", "--verify", "--quiet", f"refs/remotes/origin/{candidate}").returncode
            == 0
        ):
            return candidate
    return "main"


def changed_paths(root: Path, run=subprocess.run) -> list[str] | None:
    """Every path changed since the branch left origin's default: committed, staged,
    unstaged and untracked. None when git cannot say -- no repository, no origin."""

    def git(*args: str):
        return run(["git", *args], cwd=root, capture_output=True, text=True, check=False)

    base = git("merge-base", "HEAD", f"origin/{default_branch(root, run)}")
    if base.returncode != 0 or not (base.stdout or "").strip():
        return None
    diff = git("diff", "--name-only", base.stdout.strip())
    untracked = git("ls-files", "--others", "--exclude-standard")
    if diff.returncode != 0 or untracked.returncode != 0:
        return None
    seen = (diff.stdout or "").splitlines() + (untracked.stdout or "").splitlines()
    return sorted({line.strip() for line in seen if line.strip()})


def tests_for(paths: list[str], root: Path = REPO_ROOT) -> tuple[list[str], list[str]]:
    """`(test files to run, changed files that name none)`.

    A test file names itself; any other `.py` names `test_<stem>.py` in each of
    `TEST_DIRS` with hyphens read as underscores, when that file exists. Any file also
    names the tests that declare they read it (`READS`). Everything else -- a document,
    a migration, a module with no test of its own -- is reported so the caller can see
    what the run did not cover.
    """
    tests: list[str] = []
    unnamed: list[str] = []
    readers = reading_tests(root)
    for path in paths:
        posix = path.replace("\\", "/")
        found = [name for name in _named_tests(posix) if (root / name).is_file()]
        found += [name for name, reads in readers.items() if is_read(posix, reads)]
        tests.extend(name for name in dict.fromkeys(found) if name not in tests)
        if not found:
            unnamed.append(posix)
    return tests, unnamed


def declared_reads(text: str) -> list[str]:
    """Every path a test file's `READS` lines name."""
    return [path for line in READS.findall(text) for path in line.split()]


def is_read(posix: str, reads: list[str]) -> bool:
    """`posix` is one of `reads`, or under one that ends in a slash."""
    return any(posix == read or (read.endswith("/") and posix.startswith(read)) for read in reads)


def reading_tests(root: Path) -> dict[str, list[str]]:
    """Each test file under `TEST_DIRS` that declares what it reads -> those paths."""
    found: dict[str, list[str]] = {}
    for folder in TEST_DIRS:
        for test in sorted((root / folder).rglob("test_*.py")):
            reads = declared_reads(test.read_text(encoding="utf-8", errors="replace"))
            if reads:
                found[test.relative_to(root).as_posix()] = reads
    return found


def contracts_beyond(targets: list[str], root: Path = REPO_ROOT) -> list[str]:
    """Every `CONTRACT_TESTS` file `root` holds that `targets` does not already run, by
    naming it or a directory holding it."""
    named = [t.replace("\\", "/").rstrip("/") for t in targets if not t.startswith("-")]

    def runs(contract: str) -> bool:
        return any(n in (contract, ".", "") or contract.startswith(f"{n}/") for n in named)

    return [t for t in CONTRACT_TESTS if not runs(t) and (root / t).is_file()]


def with_contracts(tests: list[str], root: Path = REPO_ROOT) -> list[str]:
    """`tests` followed by every `CONTRACT_TESTS` file `contracts_beyond` them."""
    return [*tests, *contracts_beyond(tests, root)]


def explicit_runs(targets: list[str], root: Path = REPO_ROOT) -> list[list[str]]:
    """The pytest runs for targets a caller named: those as one run, since they may carry
    options that bind to them, then the contract tests they do not run, one run per
    `TEST_DIRS` root. No targets is the whole suite, which holds every contract."""
    if not targets:
        return [targets]
    extra = contracts_beyond(targets, root)
    if extra:
        print(f"run-tests: and {len(extra)} contract test(s) besides; --only skips them")
    return [targets, *by_test_root(extra)]


def by_test_root(targets: list[str]) -> list[list[str]]:
    """`targets` split into one list per `TEST_DIRS` root, in first-seen order.

    Each root may hold a top-level `conftest.py`, and pytest's default import mode loads
    every one of them as the single module `conftest`: handed both trees in one process,
    `tests/`'s `from conftest import IsolatedSettings` resolved against
    `scripts/hooks/tests/conftest.py`, and every run errored with no test collected
    (social-scraper, 659c4f62). One process per root is how the gate runs them anyway.
    """
    roots = sorted(TEST_DIRS, key=len, reverse=True)
    groups: dict[str, list[str]] = {}
    for target in targets:
        posix = target.replace("\\", "/")
        root = next((d for d in roots if posix.startswith(f"{d}/")), "")
        groups.setdefault(root, []).append(target)
    return list(groups.values())


def _named_tests(posix: str) -> list[str]:
    """The test files the changed file `posix` could name, existing or not."""
    stem = posix.rsplit("/", 1)[-1]
    if not stem.endswith(".py"):
        return []
    if stem.startswith("test_") and any(posix.startswith(f"{d}/") for d in TEST_DIRS):
        return [posix]
    return [f"{d}/test_{name}.py" for name in _module_names(posix) for d in TEST_DIRS]


def _module_names(posix: str) -> list[str]:
    """`<stem>`, then `<package>_<stem>`: two `scraper.py` in sibling packages are tested
    as `test_x_scraper.py` and `test_reddit_scraper.py`, which the stem alone never named
    (social-scraper, 2026-10-07). Hyphens read as underscores."""
    parts = posix.removesuffix(".py").replace("-", "_").split("/")
    return [parts[-1], *(["_".join(parts[-2:])] if len(parts) > 1 else [])]


def harness_tier(root: Path, name: str) -> Any | None:
    """`.devkit.toml`'s `[<name>]` tier where it is turned on, else None.

    Read through the vendored `harness_config`, which owns the tiers' defaults; a tree
    without it has no tier to read.
    """
    path = root / HARNESS_CONFIG
    spec = importlib.util.spec_from_file_location("_run_tests_harness_config", path)
    if spec is None or spec.loader is None or not path.is_file():
        return None
    module = importlib.util.module_from_spec(spec)
    # Registered before it runs: `@dataclass` looks its defining module up by name.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        tier = getattr(module.load(root), name)
    except (ImportError, OSError, AttributeError):
        return None
    return tier if tier.enabled else None


def frontend_tier(root: Path) -> tuple[str, str] | None:
    """`(dir, src)` of the `[frontend]` tier where `.devkit.toml` turns it on, else None."""
    front = harness_tier(root, "frontend")
    return (front.dir, front.src) if front else None


def desktop_sources(paths: list[str]) -> list[str]:
    """The changed paths the desktop app's tests answer for."""
    return [p.replace("\\", "/") for p in paths if p.endswith(DESKTOP_SUFFIXES)]


def dotnet_sdk_missing(root: Path = REPO_ROOT) -> str:
    """Why this host cannot build the desktop app, or "" when it can.

    A `dotnet` on PATH is only the host: with no SDK installed it answers every build with
    "No .NET SDKs were found", which read as a red suite on a PC that simply lacks one
    (8448cfc1). So the SDK list is asked too, and an empty one is the same missing host.
    So is a list without the SDK `global.json` pins: every build then says "A compatible
    .NET SDK was not found" (176a4fa4).
    """
    if not shutil.which("dotnet"):
        return "no dotnet on PATH"
    try:
        listed = subprocess.run(
            ["dotnet", "--list-sdks"], capture_output=True, text=True, check=False, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"dotnet --list-sdks did not answer ({exc})"
    if not (listed.stdout or "").strip():
        return "dotnet on PATH lists no SDK"
    pinned = pinned_sdk(root)
    if pinned and not sdk_listed(listed.stdout, pinned):
        return f"dotnet on PATH lists no SDK that global.json's {pinned} rolls forward to"
    return ""


def pinned_sdk(root: Path) -> str:
    """The SDK version `root`'s `global.json` pins, or "" with none to read."""
    try:
        return str(json.loads((root / "global.json").read_text(encoding="utf-8"))["sdk"]["version"])
    except (OSError, ValueError, KeyError, TypeError):
        return ""


def _sdk_version(text: str) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in text.split("-", 1)[0].split("."))
    except ValueError:
        return None


def sdk_listed(listed: str, pinned: str) -> bool:
    """Whether `dotnet --list-sdks`' `listed` holds an SDK the `latestFeature` roll-forward
    `global.json` names accepts for `pinned`: its major.minor, at that version or later.
    A pin this cannot read is not second-guessed."""
    want = _sdk_version(pinned)
    if want is None or len(want) < 3:
        return True
    for line in listed.splitlines():
        have = _sdk_version(line.strip().split(" ", 1)[0]) if line.strip() else None
        if have and have[:2] == want[:2] and have >= want:
            return True
    return False


def run_desktop(root: Path) -> str:
    """`scripts/desktop.py test`; the artifact's text for a failure, empty for a pass.

    Off Windows, or with no `dotnet`, it is a skip with a note, not a failure: the PR
    gate's Windows job is where the tier is gated. The host is asked first because a
    Linux runner can carry `dotnet` and build the solution, and still has no WPF runtime
    to run its tests on. No driver is a tree whose gated files have not been pulled yet.
    """
    driver = root / DESKTOP_DRIVER
    if not driver.is_file():
        print("run-tests: scripts/desktop.py missing; run sync-devkit.py --pull")
        return ""
    if not WINDOWS:
        print("run-tests: the desktop tier needs Windows; desktop tests skipped")
        return ""
    if missing := dotnet_sdk_missing(root):
        print(f"run-tests: {missing}; desktop tests skipped (global.json names the SDK)")
        return ""
    print("run-tests: scripts/desktop.py test")
    result = subprocess.run(
        [sys.executable, str(driver), "test"],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode == 0:
        return ""
    log = root / "logs" / "desktop-test.log"
    return log.read_text(encoding="utf-8") if log.is_file() else result.stdout + result.stderr


def frontend_sources(paths: list[str], src: str) -> list[str]:
    """The changed paths under the tier's `src` that vitest can trace to a test."""
    prefix = src.replace("\\", "/").strip("/")
    prefix = "" if prefix in ("", ".") else prefix + "/"
    return [
        path
        for path in (p.replace("\\", "/") for p in paths)
        if path.startswith(prefix) and path.endswith(FRONTEND_SUFFIXES)
    ]


def vitest_related(root: Path, front_dir: str, sources: list[str]) -> list[str] | None:
    """`vitest related --run <sources>` from the tier's own `node_modules`, or None
    where the tree has none to run -- an unprovisioned tree, which is not a pass."""
    base = root / front_dir
    vitest = shutil.which("vitest", path=str(base / "node_modules" / ".bin"))
    if not vitest:
        return None
    paths = [os.path.relpath(root / s, base) for s in sources]
    return [vitest, "related", "--run", f"--testTimeout={VITEST_TEST_TIMEOUT_MS}", *paths]


def frontend_run(
    changed: list[str], unnamed: list[str], root: Path
) -> tuple[list[str], list[str], str]:
    """`(vitest command, still unnamed, failure)` for the frontend half of a change.

    The command is empty where the tier is off or nothing under it changed. `failure` is
    the artifact's text when the tier's tests are owed and cannot run: a tree with no
    `node_modules` answered "nothing to run" for a change it had not tested.
    """
    tier = frontend_tier(root)
    sources = frontend_sources(changed, tier[1]) if tier else []
    if not tier or not sources:
        return [], unnamed, ""
    rest = [path for path in unnamed if path not in sources]
    cmd = vitest_related(root, tier[0], sources)
    if cmd is None and provision_frontend(root, tier[0]):
        cmd = vitest_related(root, tier[0], sources)
    if cmd is None:
        where = (root / tier[0] / "node_modules" / ".bin").relative_to(root).as_posix()
        failure = (
            f"# vitest: {len(sources)} frontend file(s) changed and {where} has no vitest,\n"
            "# and installing it failed. Not the session's to fix: it is in logs/friction.md\n"
            "# for the fix pass. Do not install anything by hand; stop and report it.\n"
        )
        note_friction(root, f"run-tests.py: could not install the frontend's vitest ({where})")
        return [], rest, failure
    print(f"run-tests: vitest related for {len(sources)} frontend file(s)")
    return cmd, rest, ""


def run_vitest(cmd: list[str], cwd: Path) -> str:
    """Run `cmd`; the artifact's text for a failure, empty for a pass."""
    print(f"run-tests: vitest {' '.join(cmd[1:])}")
    try:
        result = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
    except OSError as exc:
        return f"# vitest could not start: {exc}\n"
    if result.returncode == 0:
        return ""
    tail = (result.stdout + result.stderr).strip().splitlines()[-VITEST_TAIL_LINES:]
    return "# source: vitest related\n# fix: npx vitest related --run <file>\n" + "\n".join(tail)


def with_basetemp(cmd: list[str], basetemp: str) -> list[str]:
    """`cmd` given a pytest temp root of its own, right after `-m pytest`.

    Left to itself pytest roots every run on the machine under one `pytest-of-<user>`,
    and on the way out stats every link there -- `pytest-current` included, which a run
    in another session is replacing or holding. On Windows that stat is an access-denied
    error raised after the last test, so a green suite exits 1 with no failed test to
    name. A directory only this run knows about cannot be contended; the caller creates
    and removes it.
    """
    return [*cmd[:3], f"--basetemp={basetemp}", *cmd[3:]]


def rerun_in_tree_venv(module: str, argv: list[str] | None) -> int | None:
    """This run's exit code under the tree's `.venv`, or None to carry on here.

    `python scripts/run-tests.py` from a fresh `claude --worktree` tree runs an
    interpreter with no pytest, or a pytest without this project's packages, and a tree
    with no `.venv`. The vendored `scripts/hooks/toolchain.py` provisions it with this
    project's own install command and runs this script again inside it; its
    `rerun_target` says when this interpreter is kept.

    Imported by name at run time, not by an `import` statement, as `lint-all.py` does:
    the vendored tree is on no mypy search path here, so a run naming this file reported
    `import-not-found` on the statement, a finding no edit to the project's code can fix.
    """
    rerun = getattr(vendored_toolchain(), "rerun_in_venv", None)
    if rerun is None:
        return None
    return rerun(
        REPO_ROOT, module, Path(__file__).resolve(), sys.argv[1:] if argv is None else argv
    )


def vendored_toolchain() -> Any | None:
    """The vendored `scripts/hooks/toolchain.py`, or None where the tree has none."""
    hooks = REPO_ROOT / "scripts" / "hooks"
    if not (hooks / "toolchain.py").is_file():
        return None
    if str(hooks) not in sys.path:
        sys.path.insert(0, str(hooks))
    try:
        return importlib.import_module("toolchain")
    except ImportError:
        return None


def provision_frontend(root: Path, front_dir: str) -> bool:
    """Whether the vendored toolchain installed the tier's `node_modules` just now.

    A tree with no vitest used to fail telling the session to run `npm ci` itself, and
    sessions doing that bootstrap by hand is what `.claude/rules/session-scope.md` ends.
    Never in CI, whose workflow builds its own; no vendored installer is a no.
    """
    install = getattr(vendored_toolchain(), "provision_frontend", None)
    if install is None or os.environ.get("CI"):
        return False
    return bool(install(root, front_dir))


def note_friction(root: Path, line: str) -> None:
    """Append `line` to the tree's `logs/friction.md`, which the fix pass files on the
    harness ledger. Never raises: the run's own failure is already being reported."""
    try:
        path = root / "logs" / "friction.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"- {line}\n")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    # The usage line names the test files by hand: they reach pytest as unknown
    # arguments, which argparse's own usage line leaves out, and a fixer told to pass
    # test files read that line as "accepts no test paths" (b8b42ded).
    parser = argparse.ArgumentParser(description=__doc__, usage=USAGE)
    parser.add_argument("--all", action="store_true", help="run the whole suite")
    parser.add_argument("--changed", action="store_true", help="run pytest's last-failed subset")
    parser.add_argument(
        "--only", action="store_true", help="run just the named tests, not the contract tests"
    )
    args, extra = parser.parse_known_args(argv)
    # After parsing, so `--help` answers without installing anything.
    rerun = rerun_in_tree_venv("pytest", argv)
    if rerun is not None:
        return rerun
    targets = [a for a in extra if a]

    cmd = [sys.executable, "-m", "pytest", DURATIONS_FLAG, "--tb=short", "-q"]
    if args.changed:
        cmd += ["--last-failed", "--last-failed-no-failures", "all"]
        print(LAST_FAILED_NOTE)
    whole = args.all or args.changed or targets or any(os.environ.get(k) for k in FULL_SUITE_ENV)
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    plan = None if whole else _plan_changed(REPO_ROOT)
    if plan is None:
        return _run_whole(cmd, targets, args.only)
    return _run_planned(cmd, *plan)


# `main`'s helpers are out of it for `structure_check`'s complexity limit, which the
# project's own gate holds this file to: it is the project's, rendered from devkit's
# template, so a branch added here reddens every project that refreshes it.


def _run_whole(cmd: list[str], targets: list[str], only: bool) -> int:
    """The suite, or the named pytest targets, with the contract tests unless `only` says
    just those; the desktop tests ride with the suite."""
    groups = [targets] if only else explicit_runs(targets, REPO_ROOT)
    for note in tier_notes(targets, REPO_ROOT):
        print(note)
    failures = [run_pytest(cmd + group, group) for group in groups]
    if not targets and harness_tier(REPO_ROOT, "desktop"):
        failures.append(run_desktop(REPO_ROOT))
    return _finish(failures, scope_note(groups))


def _plan_changed(root: Path) -> tuple[list[str], list[str], list[str], bool] | None:
    """`(pytest targets, vitest command, failures, desktop)` for what changed; None runs
    the suite."""
    changed = changed_paths(root)
    if changed is None:
        print("run-tests: git cannot say what changed; running the suite")
        return None
    targets, unnamed = tests_for(changed, root)
    front, unnamed, owed = frontend_run(changed, unnamed, root)
    desktop = desktop_sources(changed) if harness_tier(root, "desktop") else []
    unnamed = [path for path in unnamed if path not in desktop]
    print(
        f"run-tests: {len(targets)} test file(s) for {len(changed)} changed path(s), "
        "and the contract tests; --all runs the suite"
    )
    if changed:
        targets = with_contracts(targets, root)
    for path in unnamed:
        print(f"run-tests:   no test named for {path}")
    if unnamed:
        print(READS_HINT)
    return targets, front, [owed] if owed else [], bool(desktop)


def _run_planned(
    cmd: list[str], targets: list[str], front: list[str], failures: list[str], desktop: bool
) -> int:
    """Run the tests `_plan_changed` named, and nothing where it named none."""
    if not targets and not front and not failures and not desktop:
        ARTIFACT.write_text("", encoding="utf-8")
        print("run-tests: nothing to run (artifact cleared)")
        return 0
    groups = by_test_root(targets)
    failures = [*failures, *(run_pytest(cmd + group) for group in groups)]
    if front:
        failures = [*failures, run_vitest(front, REPO_ROOT)]
    if desktop:
        failures = [*failures, run_desktop(REPO_ROOT)]
    return _finish(failures, scope_note(groups))


def scope_note(groups: list[list[str]]) -> str:
    """What every pytest run of this invocation covered, for its last line.

    The project's tests and the vendored tier run as separate pytest processes, and each
    prints its own command and timings, so the tail of a run shows only the last one: a
    fixer read `... | tail -6` naming three `scripts/hooks/tests` contract files as "ran
    only the contract tests" and re-ran its changed `tests/` files by hand in one pytest
    with the vendored tier, which then failed on the shared `conftest` (social-scraper,
    33cb783f). The closing line counts all of them.
    """
    if any(not group for group in groups):
        return "the whole suite"
    files = [arg for group in groups for arg in group if arg.split("::")[0].endswith(".py")]
    return f"{len(files)} test file(s) in {len(groups)} pytest run(s)"


def _finish(failures: list[str], scope: str = "") -> int:
    """Write the artifact for what failed -- an empty text is a pass -- and the exit code."""
    failures = [text for text in failures if text]
    ran = f", {scope}" if scope else ""
    if not failures:
        # Clear on pass, so a stale artifact never sends the next agent chasing a
        # failure that is already fixed.
        ARTIFACT.write_text("", encoding="utf-8")
        print(f"run-tests: passed{ran} (artifact cleared: {ARTIFACT.relative_to(REPO_ROOT)})")
        return 0
    ARTIFACT.write_text("\n\n".join(failures) + "\n", encoding="utf-8")
    echo_in_ci(ARTIFACT)
    print(f"run-tests: FAILED{ran} — details in {ARTIFACT.relative_to(REPO_ROOT)}")
    return 1


def echo_in_ci(artifact: Path) -> None:
    """Print the artifact into a GitHub Actions log, folded; elsewhere, nothing.

    A CI log saying only "details in logs/test-failures.log" leaves whoever reads
    `gh run view --log-failed` reproducing the failure by hand, on whatever OS they
    have: the file is an upload they have to know to fetch. On a workstation it is on
    disk, so the terminal stays a status line.
    """
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    print(f"::group::{artifact.name}")
    print(artifact.read_text(encoding="utf-8", errors="replace").rstrip("\n"))
    print("::endgroup::")


def tier_notes(named: list[str], root: Path = REPO_ROOT) -> list[str]:
    """A line for each named file holding tests `addopts` deselects, saying what runs them.

    None where the caller chose the marks itself with `-m`."""
    notes = []
    for path in dict.fromkeys(t.split("::")[0] for t in named if "-m" not in named):
        if not path.endswith(".py") or not (root / path).is_file():
            continue
        text = (root / path).read_text(encoding="utf-8", errors="replace")
        for tier in sorted(set(TIER_MARK.findall(text))):
            notes.append(
                f"run-tests: {path} holds tests marked {tier}, which this run leaves out: "
                f"{TIERS[tier]} {path} runs them"
            )
    return notes


def nothing_ran(named: list[str]) -> str:
    """The artifact's text when pytest ran no test of a run that named test files, else "".

    Such a run read "passed": a tvshell fixer's reproduction, load test and mutation check
    of a file whose every test is `ci_e2e` had each run nothing (b426d1f1). A named file
    that holds no tests by its name, a `conftest.py` or `support.py`, stays a pass. Pure.
    """
    tests = [t for t in named if Path(t.split("::")[0]).name.startswith("test_")]
    if not tests:
        return ""
    return "\n".join(
        [
            "# source: scripts/run-tests.py",
            f"NO TEST RAN in {' '.join(tests)}: nothing was tested, so this is no pass.",
            "# every test there was deselected, by the marks `addopts` leaves out or by an option",
            *(
                f"# marked {tier}, they run with: {run} {' '.join(tests)}"
                for tier, run in TIERS.items()
            ),
        ]
    )


def run_pytest(cmd: list[str], named: list[str] | None = None) -> str:
    """Run pytest; the artifact's text for a failure, empty for a pass. `named` is what the
    caller asked for by name, which must have run something (`nothing_ran`)."""
    print(f"run-tests: {' '.join(cmd[2:])}")
    with tempfile.TemporaryDirectory(prefix="pytest-", ignore_cleanup_errors=True) as basetemp:
        run = with_basetemp(cmd, basetemp)
        # UTF-8 whatever the locale, and a stream a reader thread lost is empty: in
        # cp1252 one `0x9d` byte left `stdout` None and crashed the push gate (0f982488).
        result = subprocess.run(
            run, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
    raw = (result.stdout or "") + (result.stderr or "")
    for line in durations_report(raw):
        print(line)
    if result.returncode == PYTEST_NO_TESTS_COLLECTED:
        return nothing_ran(named or [])
    if result.returncode == 0:
        return ""
    body = cap_failure_blocks(filter_output(raw))
    # Never leave the agent with nothing: if filtering stripped everything (an
    # unexpected pytest output shape, a collection error, a run that died), say how it
    # ended and what ran, then its last lines.
    if not body.strip():
        body = unsummarised(raw, result.returncode, cmd)
    return "# source: scripts/run-tests.py\n# fix: pytest <the failing test id> --tb=long\n" + body


# pytest's own exit codes, for a run that ended without reporting a failure.
PYTEST_EXIT_CODES = {1: "tests failed", 2: "interrupted", 3: "internal error", 4: "usage error"}
UNSUMMARISED_TAIL = 40


def unsummarised(raw: str, code: int, cmd: list[str]) -> str:
    """A failed run that named no failure: its exit code, its command, its last lines.

    A run that dies before pytest summarises -- a crash, a kill, an error at exit --
    printed only progress dots, and with two runs behind one "FAILED" line the artifact
    said neither which run failed nor how (tvshell, 4e452240). Pure.
    """
    meaning = PYTEST_EXIT_CODES.get(code) or (
        f"not pytest's: the process crashed or was killed, 0x{code & 0xFFFFFFFF:08X}"
    )
    tail = plain(raw).strip().splitlines()[-UNSUMMARISED_TAIL:] or ["(no output)"]
    return "\n".join(
        [
            f"# pytest exited {code} ({meaning}) before reporting any failure",
            f"# run: pytest {' '.join(cmd[3:])}",
            "# its last output lines follow; run that command alone to see them all",
            *tail,
        ]
    )


if __name__ == "__main__":
    sys.exit(main())
