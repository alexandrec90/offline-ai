"""Load and validate `models.toml`, the single source of truth for every PC.

Stdlib only, like everything under `offline_ai/` that a script reaches: the PCs this runs
on may have no `.venv` and no internet to build one, so the runtime needs Python alone.
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "models.toml"
HOME_ENV = "OFFLINE_AI_HOME"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
KINDS = {"model": "models", "llama-cpp": "cache", "installer": "cache"}
BUILDS = {"cuda", "cpu", "none"}


class ManifestError(ValueError):
    """`models.toml` says something the rest of the system cannot act on."""


@dataclass(frozen=True)
class Host:
    name: str
    tailscale_ip: str
    threads: int
    ram_gb: int
    vram_gb: int
    build: str
    ssh: str
    admin_hop: str = ""


@dataclass(frozen=True)
class Role:
    name: str
    host: str
    model: str
    port: int


@dataclass(frozen=True)
class Artifact:
    id: str
    kind: str
    file: str
    size: int
    sha256: str
    url: str
    hosts: tuple[str, ...]
    optional: bool = False
    quant: str = ""
    model: str = ""

    @property
    def subdir(self) -> str:
        return KINDS[self.kind]


@dataclass(frozen=True)
class Manifest:
    store_root: str
    pool: str
    hosts: dict[str, Host]
    roles: dict[str, Role]
    fallback_order: tuple[str, ...]
    artifacts: tuple[Artifact, ...] = field(default_factory=tuple)

    def artifact(self, artifact_id: str) -> Artifact:
        for art in self.artifacts:
            if art.id == artifact_id:
                return art
        raise KeyError(artifact_id)

    def for_host(self, host: str, include_optional: bool = False) -> list[Artifact]:
        return [
            a
            for a in self.artifacts
            if host in a.hosts and (include_optional or not a.optional)
        ]

    def roles_on(self, host: str) -> list[Role]:
        return [r for r in self.roles.values() if r.host == host]


def _require(table: dict[str, Any], key: str, where: str) -> Any:
    if key not in table:
        raise ManifestError(f"{where}: missing `{key}`")
    return table[key]


def _parse_host(name: str, raw: dict) -> Host:
    where = f"hosts.{name}"
    build = str(_require(raw, "build", where))
    if build not in BUILDS:
        raise ManifestError(f"{where}: build {build!r} is not one of {sorted(BUILDS)}")
    return Host(
        name=name,
        tailscale_ip=str(_require(raw, "tailscale_ip", where)),
        threads=int(raw.get("threads", 4)),
        ram_gb=int(_require(raw, "ram_gb", where)),
        vram_gb=int(raw.get("vram_gb", 0)),
        build=build,
        ssh=str(raw.get("ssh", "")),
        admin_hop=str(raw.get("admin_hop", "")),
    )


def _parse_artifact(raw: dict, index: int) -> Artifact:
    where = f"artifact[{index}]"
    art_id = str(_require(raw, "id", where))
    where = f"artifact {art_id!r}"
    kind = str(_require(raw, "kind", where))
    if kind not in KINDS:
        raise ManifestError(f"{where}: kind {kind!r} is not one of {sorted(KINDS)}")
    sha = str(raw.get("sha256", "")).lower()
    if sha and not SHA256_RE.match(sha):
        raise ManifestError(f"{where}: sha256 is not 64 hex digits")
    size = int(_require(raw, "size", where))
    if size <= 0:
        raise ManifestError(f"{where}: size must be positive")
    file = str(_require(raw, "file", where))
    if "/" in file or "\\" in file or file in {"", ".", ".."}:
        raise ManifestError(f"{where}: file must be a bare file name, got {file!r}")
    url = str(_require(raw, "url", where))
    if not url.startswith("https://"):
        raise ManifestError(f"{where}: url must be https")
    hosts = tuple(str(h) for h in _require(raw, "hosts", where))
    if not hosts:
        raise ManifestError(f"{where}: hosts is empty")
    return Artifact(
        id=art_id,
        kind=kind,
        file=file,
        size=size,
        sha256=sha,
        url=url,
        hosts=hosts,
        optional=bool(raw.get("optional", False)),
        quant=str(raw.get("quant", "")),
        model=str(raw.get("model", "")),
    )


def _parse_roles(raw: dict) -> tuple[dict[str, Role], tuple[str, ...]]:
    order = tuple(raw.get("fallback_order", ()))
    roles: dict[str, Role] = {}
    for name, table in raw.items():
        if not isinstance(table, dict):
            continue
        where = f"roles.{name}"
        roles[name] = Role(
            name=name,
            host=str(_require(table, "host", where)),
            model=str(_require(table, "model", where)),
            port=int(_require(table, "port", where)),
        )
    return roles, order


def _cross_check(m: Manifest) -> None:
    ids = [a.id for a in m.artifacts]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ManifestError(f"duplicate artifact ids: {dupes}")
    for art in m.artifacts:
        for host in art.hosts:
            if host not in m.hosts:
                raise ManifestError(f"artifact {art.id!r}: unknown host {host!r}")
    seen_ports: dict[tuple[str, int], str] = {}
    for role in m.roles.values():
        if role.host not in m.hosts:
            raise ManifestError(f"roles.{role.name}: unknown host {role.host!r}")
        art = next((a for a in m.artifacts if a.id == role.model), None)
        if art is None or art.kind != "model":
            raise ManifestError(f"roles.{role.name}: {role.model!r} is not a model artifact")
        if role.host not in art.hosts:
            raise ManifestError(
                f"roles.{role.name}: model {role.model!r} is not stored on {role.host!r}"
            )
        if m.hosts[role.host].build == "none":
            raise ManifestError(f"roles.{role.name}: host {role.host!r} serves nothing")
        key = (role.host, role.port)
        if key in seen_ports:
            raise ManifestError(
                f"roles.{role.name}: port {role.port} on {role.host} is taken by "
                f"roles.{seen_ports[key]}"
            )
        seen_ports[key] = role.name
    for name in m.fallback_order:
        if name not in m.roles:
            raise ManifestError(f"roles.fallback_order: unknown role {name!r}")


def parse(data: dict) -> Manifest:
    """Build a validated `Manifest` from already-parsed TOML."""
    if data.get("schema") != 1:
        raise ManifestError(f"unsupported schema {data.get('schema')!r}; expected 1")
    store = data.get("store", {})
    hosts = {name: _parse_host(name, raw) for name, raw in data.get("hosts", {}).items()}
    roles, order = _parse_roles(data.get("roles", {}))
    artifacts = tuple(_parse_artifact(raw, i) for i, raw in enumerate(data.get("artifact", [])))
    manifest = Manifest(
        store_root=str(_require(store, "root", "store")),
        pool=str(store.get("pool", "")),
        hosts=hosts,
        roles=roles,
        fallback_order=order,
        artifacts=artifacts,
    )
    _cross_check(manifest)
    return manifest


def load(path: Path = MANIFEST_PATH) -> Manifest:
    with path.open("rb") as fh:
        return parse(tomllib.load(fh))


def store_root(manifest: Manifest, env: Mapping[str, str] | None = None) -> Path:
    """This PC's store: `OFFLINE_AI_HOME` when set, else the manifest's root."""
    source: Mapping[str, str] = os.environ if env is None else env
    return Path(source.get(HOME_ENV) or manifest.store_root)


def local_path(root: Path, art: Artifact) -> Path:
    return root / art.subdir / art.file


def remote_path(manifest: Manifest, art: Artifact) -> str:
    """Where `art` lives on another PC: the manifest root, as a Windows path."""
    return str(PureWindowsPath(manifest.store_root) / art.subdir / art.file)


def this_host(manifest: Manifest, hostname: str) -> str | None:
    """Match a machine's hostname (any case) to its manifest name."""
    lowered = hostname.lower()
    for name in manifest.hosts:
        if name.lower() == lowered:
            return name
    return None
