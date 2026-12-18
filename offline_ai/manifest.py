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
# Each kind's folder under the store. The last four are the offline supplies
# (`supplies.toml` and the planned mirrors, offline_ai/supplies.py).
KINDS = {
    "model": "models",
    "llama-cpp": "cache",
    "installer": "cache/installers",
    "docs": "docs",
    "pip": "mirror/pip",
    "npm": "mirror/npm",
}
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
    ctx: int = 8192
    threads: int = 0  # 0: the host's `threads`
    fit_target_mib: int = 0  # 0: llama.cpp's own margin; GPU hosts only
    priority: str = "Normal"
    yield_to: tuple[str, ...] = ()
    args: tuple[str, ...] = ()


PRIORITIES = {"Idle", "BelowNormal", "Normal", "AboveNormal"}

# A cloud API a chain may fall to when online and wanted: base URL and the environment
# variable the router reads the key from. Only the variable's *name* is ever written down.
PROVIDER_PRESETS = {
    "anthropic": ("https://api.anthropic.com", "ANTHROPIC_API_KEY"),
    "openai": ("https://api.openai.com", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api", "OPENROUTER_API_KEY"),
    "openai-compatible": ("", ""),  # any other: `url` and `key_env` are required
}
ENDPOINT_RE = re.compile(r"^[a-z][a-z0-9-]*$")
RESERVED_ENDPOINTS = {"router", "v1", "health"}  # first path segments the router keeps
CHAT = "chat"


@dataclass(frozen=True)
class Provider:
    """A cloud backend: no host, no files, a key from the environment."""

    name: str
    kind: str  # a PROVIDER_PRESETS key
    url: str
    model: str  # the provider's own model name, sent in place of the client's
    key_env: str
    drop_fields: tuple[str, ...] = ()  # request fields the provider rejects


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
    build: str = ""  # llama-cpp only: "cuda" or "cpu"
    version: str = ""  # llama-cpp only: the release tag, e.g. b13269
    folder: str = ""  # mirrors only: a folder under the store, instead of the kind's own
    integrity: str = ""  # npm only: the lockfile's `sha512-<base64>`, npm's own hash

    @property
    def subdir(self) -> str:
        return self.folder or KINDS[self.kind]


@dataclass(frozen=True)
class Manifest:
    store_root: str
    pool: str
    hosts: dict[str, Host]
    roles: dict[str, Role]  # servers this system runs, each on one host
    endpoints: dict[str, tuple[str, ...]]  # what clients call -> roles/providers, in order
    artifacts: tuple[Artifact, ...] = field(default_factory=tuple)
    clients: tuple[str, ...] = ()  # PCs a person codes on: they run the router
    router_port: int = 8090
    providers: dict[str, Provider] = field(default_factory=dict)

    def chain(self, endpoint: str) -> tuple[str, ...]:
        return self.endpoints.get(endpoint, ())

    def local_chain(self, endpoint: str) -> list[Role]:
        """The roles (not cloud providers) behind `endpoint`, in order."""
        return [self.roles[n] for n in self.chain(endpoint) if n in self.roles]

    def artifact(self, artifact_id: str) -> Artifact:
        for art in self.artifacts:
            if art.id == artifact_id:
                return art
        raise KeyError(artifact_id)

    def for_host(self, host: str, include_optional: bool = False) -> list[Artifact]:
        return [
            a for a in self.artifacts if host in a.hosts and (include_optional or not a.optional)
        ]

    def roles_on(self, host: str) -> list[Role]:
        return [r for r in self.roles.values() if r.host == host]

    def llama_zips(self, host: str) -> list[Artifact]:
        """The llama.cpp zips that make up `host`'s build, all of one version."""
        build = self.hosts[host].build
        return [
            a
            for a in self.artifacts
            if a.kind == "llama-cpp" and a.build == build and host in a.hosts
        ]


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


def parse_artifact(raw: dict, index: int) -> Artifact:
    """One validated `[[artifact]]` (or `[[supply]]`, which has the same fields)."""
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
        build=str(raw.get("build", "")),
        version=str(raw.get("version", "")),
    )


def _check_llama(m: Manifest) -> None:
    for art in m.artifacts:
        if art.kind == "llama-cpp" and (art.build not in {"cuda", "cpu"} or not art.version):
            raise ManifestError(
                f"artifact {art.id!r}: llama-cpp needs build cuda|cpu and a version"
            )
    for host in {r.host for r in m.roles.values()}:
        zips = m.llama_zips(host)
        if not zips:
            raise ManifestError(
                f"hosts.{host}: serves a role but has no {m.hosts[host].build} llama.cpp zip"
            )
        if len({z.version for z in zips}) > 1:
            raise ManifestError(f"hosts.{host}: llama.cpp zips of more than one version")


def _parse_roles(raw: dict) -> dict[str, Role]:
    if "fallback_order" in raw:
        raise ManifestError("roles.fallback_order moved: list the chain as endpoints.chat")
    for name, table in raw.items():
        if not isinstance(table, dict):
            raise ManifestError(f"roles.{name}: expected a table")
    return {name: _parse_role(name, table) for name, table in raw.items()}


def _parse_provider(name: str, raw: dict) -> Provider:
    where = f"providers.{name}"
    kind = str(_require(raw, "kind", where))
    if kind not in PROVIDER_PRESETS:
        raise ManifestError(f"{where}: kind {kind!r} is not one of {sorted(PROVIDER_PRESETS)}")
    url, key_env = PROVIDER_PRESETS[kind]
    url = str(raw.get("url", url)).rstrip("/")
    key_env = str(raw.get("key_env", key_env))
    if not url.startswith("https://"):
        raise ManifestError(f"{where}: url must be https, got {url!r}")
    if not key_env:
        raise ManifestError(f"{where}: key_env names no environment variable")
    return Provider(
        name=name,
        kind=kind,
        url=url,
        model=str(_require(raw, "model", where)),
        key_env=key_env,
        drop_fields=tuple(str(f) for f in raw.get("drop_fields", ())),
    )


def _parse_endpoints(raw: dict) -> dict[str, tuple[str, ...]]:
    endpoints: dict[str, tuple[str, ...]] = {}
    for name, chain in raw.items():
        if not ENDPOINT_RE.match(name) or name in RESERVED_ENDPOINTS:
            raise ManifestError(f"endpoints.{name}: not a usable URL path segment")
        if not isinstance(chain, list) or not chain:
            raise ManifestError(f"endpoints.{name}: needs a non-empty list of roles/providers")
        endpoints[name] = tuple(str(x) for x in chain)
    return endpoints


def _check_endpoints(m: Manifest) -> None:
    if both := sorted(set(m.roles) & set(m.providers)):
        raise ManifestError(f"names used by both a role and a provider: {both}")
    if CHAT not in m.endpoints:
        raise ManifestError(f"endpoints.{CHAT}: every client needs it")
    for name, chain in m.endpoints.items():
        for member in chain:
            if member not in m.roles and member not in m.providers:
                raise ManifestError(f"endpoints.{name}: {member!r} is no role or provider")


def _parse_role(name: str, table: dict[str, Any]) -> Role:
    where = f"roles.{name}"
    priority = str(table.get("priority", "Normal"))
    if priority not in PRIORITIES:
        raise ManifestError(f"{where}: priority {priority!r} is not one of {sorted(PRIORITIES)}")
    port = int(_require(table, "port", where))
    if not 1024 <= port <= 65535:
        raise ManifestError(f"{where}: port {port} is outside 1024-65535")
    return Role(
        name=name,
        host=str(_require(table, "host", where)),
        model=str(_require(table, "model", where)),
        port=port,
        ctx=int(table.get("ctx", 8192)),
        threads=int(table.get("threads", 0)),
        fit_target_mib=int(table.get("fit_target_mib", 0)),
        priority=priority,
        yield_to=tuple(str(x) for x in table.get("yield_to", ())),
        args=tuple(str(x) for x in table.get("args", ())),
    )


def _check_artifacts(m: Manifest) -> None:
    ids = [a.id for a in m.artifacts]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ManifestError(f"duplicate artifact ids: {dupes}")
    for art in m.artifacts:
        for host in art.hosts:
            if host not in m.hosts:
                raise ManifestError(f"artifact {art.id!r}: unknown host {host!r}")


def _check_role(m: Manifest, role: Role) -> None:
    where = f"roles.{role.name}"
    if role.host not in m.hosts:
        raise ManifestError(f"{where}: unknown host {role.host!r}")
    model = next((a for a in m.artifacts if a.id == role.model), None)
    if model is None or model.kind != "model":
        raise ManifestError(f"{where}: {role.model!r} is not a model artifact")
    if role.host not in model.hosts:
        raise ManifestError(f"{where}: model {role.model!r} is not stored on {role.host!r}")
    if m.hosts[role.host].build == "none":
        raise ManifestError(f"{where}: host {role.host!r} serves nothing")


def _cross_check(m: Manifest) -> None:
    _check_artifacts(m)
    seen_ports: dict[tuple[str, int], str] = {}
    for role in m.roles.values():
        _check_role(m, role)
        key = (role.host, role.port)
        if key in seen_ports:
            raise ManifestError(
                f"roles.{role.name}: port {role.port} on {role.host} is taken by "
                f"roles.{seen_ports[key]}"
            )
        seen_ports[key] = role.name
    _check_endpoints(m)


def parse(data: dict) -> Manifest:
    """Build a validated `Manifest` from already-parsed TOML."""
    if data.get("schema") != 1:
        raise ManifestError(f"unsupported schema {data.get('schema')!r}; expected 1")
    store = data.get("store", {})
    hosts = {name: _parse_host(name, raw) for name, raw in data.get("hosts", {}).items()}
    artifacts = tuple(parse_artifact(raw, i) for i, raw in enumerate(data.get("artifact", [])))
    manifest = Manifest(
        store_root=str(_require(store, "root", "store")),
        pool=str(store.get("pool", "")),
        hosts=hosts,
        roles=_parse_roles(data.get("roles", {})),
        endpoints=_parse_endpoints(data.get("endpoints", {})),
        artifacts=artifacts,
        clients=tuple(str(h) for h in data.get("clients", {}).get("hosts", ())),
        router_port=int(data.get("clients", {}).get("router_port", 8090)),
        providers={n: _parse_provider(n, raw) for n, raw in data.get("providers", {}).items()},
    )
    unknown = [h for h in manifest.clients if h not in manifest.hosts]
    if unknown:
        raise ManifestError(f"clients.hosts: unknown host(s) {unknown}")
    _cross_check(manifest)
    _check_llama(manifest)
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
