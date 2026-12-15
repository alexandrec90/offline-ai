"""Plan the tarballs of every npm package the projects lock.

`package-lock.json` (v2, v3) and `pnpm-lock.yaml` pin a version and a sha512 but no size,
so a one-byte request fills that in, once. Builds for another OS or CPU (esbuild and rollup
ship one package per platform) are left out, as `npm ci` leaves them out here.

Tarballs keep the registry's own paths, so any static server can stand in for it:

    mirror/npm/<name>/-/<tarball>
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from offline_ai import fetch, supplies
from offline_ai.lookup import NPM_REGISTRY, Lookup
from offline_ai.manifest import Artifact, ManifestError, local_path

FOLDER = "mirror/npm"
LOCKFILES = ("package-lock.json", "pnpm-lock.yaml")
CHUNK = 1024 * 1024


@dataclass(frozen=True)
class Package:
    name: str
    version: str
    url: str
    integrity: str = ""
    os: tuple[str, ...] = field(default=())
    cpu: tuple[str, ...] = field(default=())

    @property
    def id(self) -> str:
        return f"{self.name}@{self.version}"


def split_spec(spec: str) -> tuple[str, str]:
    """`@scope/name@1.2.3` -> its name and version."""
    name, _, version = spec.rpartition("@")
    if not name or not version:
        raise ManifestError(f"npm package {spec!r} is not name@version")
    return name, version


def registry_url(name: str, version: str) -> str:
    return f"{NPM_REGISTRY}/{name}/-/{name.rsplit('/', 1)[-1]}-{version}.tgz"


def parse_package_lock(text: str) -> list[Package]:
    data = json.loads(text)
    if "packages" not in data:
        raise ManifestError(f"lockfileVersion {data.get('lockfileVersion')} has no `packages`")
    found = []
    for path, entry in data["packages"].items():
        url = entry.get("resolved", "")
        if entry.get("link") or not url.startswith("https://"):
            continue  # the project itself, a workspace link, or a bundled copy
        found.append(
            Package(
                name=entry.get("name") or path.rpartition("node_modules/")[2],
                version=entry["version"],
                url=url,
                integrity=entry.get("integrity", ""),
                os=tuple(entry.get("os", ())),
                cpu=tuple(entry.get("cpu", ())),
            )
        )
    return found


PNPM_KEY_RE = re.compile(r"^  '?/?(@?[^@'(]+)@([^'(:]+)[^:]*:\s*$")


def _flow_list(line: str) -> tuple[str, ...]:
    inner = line.partition("[")[2].partition("]")[0]
    return tuple(x.strip().strip("'\"") for x in inner.split(",") if x.strip())


def parse_pnpm_lock(text: str) -> list[Package]:
    """The `packages:` section of a pnpm lockfile (v6, v9), read without a YAML library."""
    found: list[dict] = []
    inside = False
    for line in text.splitlines():
        if line and not line.startswith(" "):
            inside = line.startswith("packages:")
            continue
        if not inside:
            continue
        key = PNPM_KEY_RE.match(line)
        if key:
            name, version = key.groups()
            found.append({"name": name, "version": version, "url": registry_url(name, version)})
        elif found and (sri := re.search(r"integrity:\s*([^,}\s]+)", line)):
            found[-1]["integrity"] = sri.group(1)
        elif found and (limit := re.match(r"^    (os|cpu):", line)):
            found[-1][limit.group(1)] = _flow_list(line)
    return [Package(**f) for f in found]


def allowed(limits: Sequence[str], value: str) -> bool:
    """npm's `os` / `cpu` rule: a list of names, or of `!name` exclusions."""
    if f"!{value}" in limits:
        return False
    named = [x for x in limits if not x.startswith("!")]
    return not named or value in named


def collect(root: Path, os_name: str, cpu: str) -> tuple[dict[str, Package], list[str]]:
    """Every package the projects lock that runs on `os_name`/`cpu`, by `name@version`."""
    packages: dict[str, Package] = {}
    notes = []
    skipped = set()
    for path in supplies.find_files(root, lambda f: f in LOCKFILES):
        text = path.read_text(encoding="utf-8")
        parse = parse_package_lock if path.suffix == ".json" else parse_pnpm_lock
        found = parse(text)
        notes.append(f"{supplies.label(root, path)}: {len(found)} packages")
        for pkg in found:
            if allowed(pkg.os, os_name) and allowed(pkg.cpu, cpu):
                packages.setdefault(pkg.id, pkg)
            else:
                skipped.add(pkg.id)
    if skipped:
        notes.append(f"{len(skipped)} packages for another OS or CPU left out")
    return packages, notes


def add_extra(packages: dict[str, Package], extra: Iterable[str], lookup: Lookup) -> list[str]:
    """Add each `name@version` of `extra`; the ones the registry could not answer for."""
    unresolved = []
    for spec in extra:
        if spec in packages:
            continue
        name, version = split_spec(spec)
        dist = lookup.npm(name, version)
        if dist is None:
            unresolved.append(f"{spec}: no answer from the npm registry")
            continue
        packages[spec] = Package(name, version, dist["url"], dist["integrity"])
    return unresolved


def plan(packages: Iterable[Package], hub: str, lookup: Lookup) -> tuple[list[Artifact], list[str]]:
    """`(artifacts, unresolved)`: one tarball a package."""
    ordered = sorted(packages, key=lambda p: p.id)
    sizes = lookup.sizes(p.url for p in ordered)
    artifacts, unresolved = [], []
    for pkg in ordered:
        if pkg.url not in sizes:
            unresolved.append(f"{pkg.id}: size unknown")
            continue
        artifacts.append(
            Artifact(
                id=pkg.id,
                kind="npm",
                file=pkg.url.rsplit("/", 1)[-1],
                size=sizes[pkg.url],
                sha256="",
                url=pkg.url,
                hosts=(hub,),
                folder=f"{FOLDER}/{pkg.name}/-",
                integrity=pkg.integrity,
            )
        )
    return artifacts, unresolved


def matches_integrity(path: Path, integrity: str) -> bool:
    """Whether a file has the lockfile's hash (`sha512-<base64>`, maybe several)."""
    for entry in integrity.split():
        algorithm, _, want = entry.partition("-")
        if algorithm not in ("sha512", "sha384", "sha256", "sha1"):
            continue
        digest = hashlib.new(algorithm, usedforsecurity=False)
        with path.open("rb") as fh:
            while block := fh.read(CHUNK):
                digest.update(block)
        return base64.b64encode(digest.digest()).decode("ascii") == want
    return not integrity


def verify_downloads(
    root: Path, artifacts: Sequence[Artifact], outcomes: Sequence[fetch.Outcome]
) -> list[str]:
    """Check each new tarball against its lockfile hash, and delete one that fails."""
    done = {o.artifact_id for o in outcomes if o.state == fetch.DONE}
    problems = []
    for art in artifacts:
        path = local_path(root, art)
        if art.id in done and not matches_integrity(path, art.integrity):
            path.unlink()
            problems.append(f"{art.id}: does not match the lockfile's integrity; deleted")
    return problems
