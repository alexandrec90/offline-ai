"""Plan a wheelhouse holding every Python package the projects pin.

`uv.lock` lists each release's files with their hashes; `requirements*.txt` gives only
versions, so PyPI's JSON fills those in. For each release the planner keeps one wheel per
wanted CPython, the one pip would choose on 64-bit Windows, and the source archive only
when the release has no wheel at all. A project's build backend (`[build-system]
requires`) is in no lockfile, so it is added at its latest release.

Layout, PEP 503 with the files beside each index page, so pip reads it with no server:

    mirror/pip/simple/index.html
    mirror/pip/simple/<project>/index.html
    mirror/pip/simple/<project>/<wheel>
"""

from __future__ import annotations

import html
import re
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote

from offline_ai import supplies
from offline_ai.lookup import Lookup
from offline_ai.manifest import Artifact

SIMPLE = "mirror/pip/simple"
ARCHIVES = (".whl", ".tar.gz", ".zip")
PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*==\s*([^\s;#\\]+)")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")
# A marker that can never hold on Windows. One with an `or` is kept: an extra wheel costs
# less than a missing one.
NOT_WINDOWS_RE = re.compile(
    r"""sys_platform\s*!=\s*['"]win32['"]"""
    r"""|sys_platform\s*==\s*['"](?:linux|darwin|cygwin)['"]"""
    r"""|platform_system\s*!=\s*['"]Windows['"]"""
    r"""|platform_system\s*==\s*['"](?:Linux|Darwin)['"]"""
)


@dataclass(frozen=True)
class File:
    filename: str
    url: str
    sha256: str
    size: int  # 0: not known yet


@dataclass
class Release:
    name: str  # normalised
    version: str
    files: list[File] = field(default_factory=list)


@dataclass
class Wanted:
    """What the projects ask for, before anything is looked up."""

    releases: dict[tuple[str, str], Release] = field(default_factory=dict)
    pins: set[tuple[str, str]] = field(default_factory=set)  # version "": the latest
    notes: list[str] = field(default_factory=list)


def normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def is_pip_input(filename: str) -> bool:
    return filename in ("pyproject.toml", "uv.lock") or (
        filename.startswith("requirements") and filename.endswith(".txt")
    )


def parse_uv_lock(text: str) -> list[Release]:
    """Every registry package of a `uv.lock`, with all its files."""
    releases = []
    for pkg in tomllib.loads(text).get("package", []):
        if "registry" not in pkg.get("source", {}):
            continue
        raw = [*pkg.get("wheels", []), *([pkg["sdist"]] if "sdist" in pkg else [])]
        files = [
            File(
                filename=unquote(f["url"].rsplit("/", 1)[-1]),  # `%2B` in a `+cpu` version
                url=f["url"],
                sha256=f.get("hash", "").removeprefix("sha256:"),
                size=int(f.get("size", 0)),
            )
            for f in raw
            if f.get("url", "").startswith("https://")
        ]
        releases.append(Release(normalise(pkg["name"]), pkg["version"], files))
    return releases


def parse_requirements(text: str) -> tuple[set[tuple[str, str]], list[str]]:
    """`(name, version)` pins that apply on Windows, and the lines that pin nothing."""
    pins: set[tuple[str, str]] = set()
    loose: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-")):
            continue
        marker = line.partition(";")[2]
        if " or " not in marker and NOT_WINDOWS_RE.search(marker):
            continue
        match = PIN_RE.match(line)
        if match:
            pins.add((normalise(match.group(1)), match.group(2)))
        else:
            loose.append(line)
    return pins, loose


def build_requires(text: str) -> set[tuple[str, str]]:
    """A `pyproject.toml`'s build backend: pinned where it pins, else the latest ("")."""
    pins = set()
    for req in tomllib.loads(text).get("build-system", {}).get("requires", []):
        pin = PIN_RE.match(req)
        name = NAME_RE.match(req)
        if pin:
            pins.add((normalise(pin.group(1)), pin.group(2)))
        elif name:
            pins.add((normalise(name.group(0)), ""))
    return pins


def collect(root: Path, extra: Iterable[str] = ()) -> Wanted:
    """Read every lockfile, requirements file and pyproject under `root`."""
    wanted = Wanted()
    paths = supplies.find_files(root, is_pip_input)
    locked = {p.parent for p in paths if p.name != "pyproject.toml"}
    for path in paths:
        text = path.read_text(encoding="utf-8")
        where = supplies.label(root, path)
        if path.name == "uv.lock":
            for rel in parse_uv_lock(text):
                wanted.releases.setdefault((rel.name, rel.version), rel)
        elif path.name == "pyproject.toml":
            wanted.pins |= build_requires(text)
            if path.parent not in locked and tomllib.loads(text).get("project"):
                wanted.notes.append(f"{where}: no lockfile, so its dependencies are not planned")
        else:
            pins, loose = parse_requirements(text)
            wanted.pins |= pins
            if loose:
                wanted.notes.append(f"{where}: {len(loose)} unpinned line(s) not planned")
    for req in extra:
        pin = PIN_RE.match(req)
        wanted.pins.add((normalise(pin.group(1)), pin.group(2)) if pin else (normalise(req), ""))
    return wanted


def resolve(wanted: Wanted, lookup: Lookup) -> tuple[list[Release], list[str]]:
    """Every release with its files; the pins PyPI could not answer for."""
    releases = dict(wanted.releases)
    unresolved = []
    for name, version in sorted(wanted.pins):
        if (name, version) in releases:
            continue
        found = lookup.pypi(name, version)
        if found is None:
            unresolved.append(f"{name}=={version or 'latest'}: no answer from PyPI")
            continue
        files = [File(**f) for f in found["files"]]
        releases.setdefault((name, found["version"]), Release(name, found["version"], files))
    return [releases[key] for key in sorted(releases)], unresolved


def python_rank(tag: str, abis: Sequence[str], minor: int) -> int | None:
    """How well one Python tag (`cp312`, `py3`) suits CPython 3.`minor`; None: it cannot run."""
    match = re.match(r"^(cp|py)3(\d*)$", tag)
    if not match:
        return None
    cpython, built_for = match.group(1) == "cp", int(match.group(2) or 0)
    if cpython and built_for == minor and tag in abis:
        return 3000
    if cpython and "abi3" in abis:
        return 1000 + built_for if built_for <= minor else None
    if "none" not in abis:
        return None
    runs = built_for == minor if cpython else built_for <= minor
    return built_for if runs else None


def wheel_rank(filename: str, minor: int, platform: str) -> int | None:
    """How well a wheel suits CPython 3.`minor` on `platform`; None when it cannot run.

    The order is pip's: built for this version, then the stable ABI of the newest version
    not above it, then pure Python; a platform wheel before an `any` one.
    """
    pythons, abis, platforms = (t.split(".") for t in filename[: -len(".whl")].split("-")[-3:])
    if platform not in platforms and "any" not in platforms:
        return None
    ranks = [r for r in (python_rank(tag, abis, minor) for tag in pythons) if r is not None]
    return max(ranks) * 2 + (platform in platforms) if ranks else None


def choose(rel: Release, minors: Sequence[int], platform: str) -> tuple[list[File], str]:
    """The files to keep for `rel`, and what is missing in words ("" when nothing is)."""
    wheels = [f for f in rel.files if f.filename.endswith(".whl")]
    if not wheels:
        return rel.files[:1], "source archive only: needs its build backend, maybe a compiler"
    chosen: list[File] = []
    lacking = []
    for minor in minors:
        ranked = [(wheel_rank(f.filename, minor, platform), f.filename, f) for f in wheels]
        fits = [(rank, name, f) for rank, name, f in ranked if rank is not None]
        if not fits:
            lacking.append(f"3.{minor}")
            continue
        best = max(fits, key=lambda r: r[:2])[2]
        if best not in chosen:
            chosen.append(best)
    if not chosen:
        return [], f"no {platform} wheel: skipped"
    return chosen, f"no wheel for CPython {', '.join(lacking)}" if lacking else ""


def plan(
    releases: Sequence[Release], minors: Sequence[int], platform: str, hub: str, lookup: Lookup
) -> tuple[list[Artifact], list[str], list[str]]:
    """`(artifacts, unresolved, notes)` for the whole set."""
    picked: list[tuple[Release, File]] = []
    notes = []
    for rel in releases:
        files, gap = choose(rel, minors, platform)
        picked += [(rel, f) for f in files]
        if gap:
            notes.append(f"{rel.name} {rel.version}: {gap}")
    sizes = lookup.sizes(f.url for _, f in picked if not f.size)
    artifacts, unresolved = [], []
    for rel, f in picked:
        size = f.size or sizes.get(f.url, 0)
        if not size:
            unresolved.append(f"{f.filename}: size unknown")
            continue
        artifacts.append(
            Artifact(
                id=f"{rel.name}=={rel.version}",
                kind="pip",
                file=f.filename,
                size=size,
                sha256=f.sha256,
                url=f.url,
                hosts=(hub,),
                folder=f"{SIMPLE}/{rel.name}",
            )
        )
    return artifacts, unresolved, notes


def render_index(links: Iterable[tuple[str, str]]) -> str:
    """A PEP 503 page: one `(href, text)` anchor a line."""
    rows = [f'<a href="{html.escape(h)}">{html.escape(t)}</a><br>' for h, t in links]
    return "\n".join(["<!DOCTYPE html>", "<html><body>", *rows, "</body></html>", ""])


def write_index(root: Path, artifacts: Sequence[Artifact], outcomes: object = None) -> list[str]:
    """Index what the wheelhouse holds on disk, releases from earlier runs included."""
    simple = root / SIMPLE
    hashes = {a.file: a.sha256 for a in artifacts}
    projects = []
    for folder in sorted(simple.iterdir()) if simple.is_dir() else []:
        if not folder.is_dir():
            continue
        names = sorted(f.name for f in folder.iterdir() if f.name.endswith(ARCHIVES))
        if not names:
            continue
        links = []
        for name in names:
            sha = hashes.get(name, "")
            links.append((quote(name) + (f"#sha256={sha}" if sha else ""), name))
        (folder / "index.html").write_text(render_index(links), encoding="utf-8")
        projects.append(folder.name)
    if projects:
        page = render_index((f"{p}/", p) for p in projects)
        (simple / "index.html").write_text(page, encoding="utf-8")
    return []
