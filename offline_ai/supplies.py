"""Load `supplies.toml`: what the offline mirrors hold besides the models.

Docs and installers are listed file by file, like `models.toml`'s artifacts, and parse to
the same `Artifact`, so `offline_ai.fetch` plans and downloads them unchanged. The pip and
npm sets are not listed: they are read from the projects' own lockfiles each time, so a
dependency bump needs no edit here.
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from offline_ai.manifest import REPO_ROOT, Artifact, ManifestError, parse_artifact

SUPPLIES_PATH = REPO_ROOT / "supplies.toml"
SUPPLY_KINDS = {"docs", "installer"}
SKIP_DIRS = {"node_modules", "venv", "site-packages", "dist", "build", "__pycache__"}
PYTHON_RE = re.compile(r"^3\.(\d+)$")


@dataclass(frozen=True)
class Supplies:
    hub: str
    projects: Path
    python_minors: tuple[int, ...]  # 12 for CPython 3.12
    wheel_platform: str
    pip_extra: tuple[str, ...]  # `name` (latest) or `name==version`
    npm_os: str
    npm_cpu: str
    npm_extra: tuple[str, ...]  # `name@version`
    artifacts: tuple[Artifact, ...]

    def of_kind(self, kind: str, include_optional: bool = False) -> list[Artifact]:
        return [
            a for a in self.artifacts if a.kind == kind and (include_optional or not a.optional)
        ]


def _minor(text: str) -> int:
    match = PYTHON_RE.match(text)
    if not match:
        raise ManifestError(f"pip.pythons: {text!r} is not 3.<minor>")
    return int(match.group(1))


def _table(data: dict, key: str) -> dict:
    table = data.get(key)
    if not isinstance(table, dict):
        raise ManifestError(f"supplies.toml: missing [{key}]")
    return table


def parse(data: dict) -> Supplies:
    """Build validated `Supplies` from already-parsed TOML."""
    if data.get("schema") != 1:
        raise ManifestError(f"unsupported supplies schema {data.get('schema')!r}; expected 1")
    hub = str(data.get("hub", ""))
    if not hub:
        raise ManifestError("supplies.toml: missing `hub`")
    pip, npm = _table(data, "pip"), _table(data, "npm")
    artifacts = tuple(
        parse_artifact({**raw, "hosts": [hub]}, i) for i, raw in enumerate(data.get("supply", []))
    )
    ids = [a.id for a in artifacts]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ManifestError(f"duplicate supply ids: {dupes}")
    for art in artifacts:
        if art.kind not in SUPPLY_KINDS:
            raise ManifestError(f"supply {art.id!r}: kind must be one of {sorted(SUPPLY_KINDS)}")
    minors = tuple(_minor(str(p)) for p in pip.get("pythons", ()))
    if not minors:
        raise ManifestError("pip.pythons is empty")
    return Supplies(
        hub=hub,
        # `~` keeps the user's name out of the committed file.
        projects=Path(str(_table(data, "projects").get("root", ""))).expanduser(),
        python_minors=minors,
        wheel_platform=str(pip.get("platform", "win_amd64")),
        pip_extra=tuple(str(x) for x in pip.get("extra", ())),
        npm_os=str(npm.get("os", "win32")),
        npm_cpu=str(npm.get("cpu", "x64")),
        npm_extra=tuple(str(x) for x in npm.get("extra", ())),
        artifacts=artifacts,
    )


def load(path: Path = SUPPLIES_PATH) -> Supplies:
    with path.open("rb") as fh:
        return parse(tomllib.load(fh))


def find_files(root: Path, wanted: Callable[[str], bool]) -> list[Path]:
    """Files under `root` whose name is `wanted`, skipping installs and hidden folders.

    Hidden folders hold the agents' worktrees (`.claude/worktrees`) and `.venv`s: copies
    of a project, or somebody else's.
    """
    if not root.is_dir():
        raise ManifestError(f"projects folder {root} does not exist")
    found: list[Path] = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
        found += [Path(folder) / f for f in sorted(files) if wanted(f)]
    return found


def label(root: Path, path: Path) -> str:
    """`path` as `<project>/<file>`, for reports."""
    return path.relative_to(root).as_posix()
