"""Load and validate `models.toml`, the single source of truth for every PC.

The repository is public, so `models.toml` names each PC only by a neutral alias
(`gpu-desktop`) with its hardware. Who each alias *is* comes from a local identity file
that git never sees: its Windows hostname, its Tailscale address, how to SSH to it,
the storage pool's URL, and any chain this checkout opts into (a cloud provider, say).
The first of these is used:

1. `$OFFLINE_AI_HOSTS`;
2. `hosts.local.toml` in this checkout;
3. `hosts.local.toml` in the store (`$OFFLINE_AI_HOME`, else `C:\\offline-ai`), which
   every checkout on that PC shares;
4. `hosts.example.toml`, committed, with documentation addresses, so a fresh clone and
   CI load a complete manifest that reaches nothing real.

Stdlib only, like everything under `offline_ai/` that a script reaches: the PCs this runs
on may have no `.venv` and no internet to build one, so the runtime needs Python alone.
"""

from __future__ import annotations

import copy
import math
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path, PureWindowsPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "models.toml"
HOME_ENV = "OFFLINE_AI_HOME"
HOSTS_ENV = "OFFLINE_AI_HOSTS"
LOCAL_NAME = "hosts.local.toml"
EXAMPLE_PATH = REPO_ROOT / "hosts.example.toml"
DEFAULT_STORE = r"C:\offline-ai"
# What only the local identity file may say about a host: never committed.
IDENTITY_KEYS = {"hostname", "tailscale_ip", "ssh"}
LOCAL_TABLES = {"store", "hosts", "endpoints", "providers"}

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
    hostname: str = ""  # what Windows calls it, from the local identity file

    @property
    def ssh_target(self) -> str:
        return self.ssh or self.hostname or self.name


@dataclass(frozen=True)
class Role:
    """A server on one host running one model. What the *model* needs (window, GPU
    placement, template, sampling) is the model's entry; a role holds only what its host
    and job need, so pointing a role at another model is a one-line change."""

    name: str
    host: str
    model: str  # an artifact id; for the `external` engine, the name that app serves
    port: int
    ctx: int = 0  # 0: the model's own window
    threads: int = 0  # 0: the host's `threads`
    fit_target_mib: int = 0  # 0: llama.cpp's own margin; GPU hosts only
    priority: str = "Normal"
    yield_to: tuple[str, ...] = ()
    args: tuple[str, ...] = ()  # this job's flags (slots, batch, --embedding), not the model's
    engine: str = "llama.cpp"
    autostart: bool = True  # False: it runs only once someone starts it, never at boot
    min_free_gb: float = 0  # `serve.py start` refuses below this much free memory; 0: no check


PRIORITIES = {"Idle", "BelowNormal", "Normal", "AboveNormal"}
DEFAULT_CTX = 8192
LLAMA_CPP = "llama.cpp"
# A server another app runs and keeps (Ollama, LM Studio, vLLM...): OpenAI-compatible on
# the role's port. Nothing here installs or launches it; the router names its model.
EXTERNAL = "external"
ENGINES = {LLAMA_CPP, EXTERNAL}
GPU_LAYERS_RE = re.compile(r"^(auto|all|\d+)$")
TEMPLATE_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

# A cloud API a chain may fall to when online and wanted: base URL and the environment
# variable the router reads the key from. Only the variable's *name* is ever written down.
PROVIDER_PRESETS = {
    "anthropic": ("https://api.anthropic.com", "ANTHROPIC_API_KEY"),
    "openai": ("https://api.openai.com", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api", "OPENROUTER_API_KEY"),
    "openai-compatible": ("", ""),  # any other: `url` and `key_env` are required
}
# Answered by the router itself: no URL, no key, no model. The last link of a chain until
# a real model is installed (offline_ai/router.py).
PLACEHOLDER = "placeholder"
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
    # Models only: how to run it, wherever it runs.
    ctx: int = 0  # the context window it is served with
    gpu_layers: str = ""  # "" or "auto": llama.cpp's --fit places them; "all"; or a count
    n_cpu_moe: int = 0  # MoE layers whose experts stay in RAM; 0 leaves it to --fit
    chat_template: str = ""  # "": the template in the GGUF; else a llama.cpp built-in name
    args: tuple[str, ...] = ()  # the model's own flags: its recommended sampling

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
    identity: str = ""  # the local identity file the hosts' addresses came from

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

    def is_optional(self, art: Artifact) -> bool:
        """Marked optional and run by no role: pointing a role at it makes it required."""
        return art.optional and all(r.model != art.id for r in self.roles.values())

    def for_host(self, host: str, include_optional: bool = False) -> list[Artifact]:
        return [
            a
            for a in self.artifacts
            if host in a.hosts and (include_optional or not self.is_optional(a))
        ]

    def model_of(self, role: Role) -> Artifact | None:
        """The artifact a role runs; None for an external engine's own model."""
        if role.engine == EXTERNAL:
            return None
        return self.artifact(role.model)

    def ctx_of(self, role: Role) -> int:
        """The window a role runs with: its own override, else its model's."""
        model = self.model_of(role)
        return role.ctx or (model.ctx if model else 0) or DEFAULT_CTX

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
        hostname=str(raw.get("hostname", "")),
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
        **(_parse_run(raw, where) if kind == "model" else {}),
    )


def _parse_run(raw: dict, where: str) -> dict[str, Any]:
    """A model's own run settings, the same on any host that serves it."""
    layers = str(raw.get("gpu_layers", "")).lower()
    if layers and not GPU_LAYERS_RE.match(layers):
        raise ManifestError(f"{where}: gpu_layers {layers!r} is not auto, all or a count")
    template = str(raw.get("chat_template", ""))
    if template and not TEMPLATE_RE.match(template):
        raise ManifestError(f"{where}: chat_template {template!r} is not a llama.cpp built-in name")
    ctx, moe = int(raw.get("ctx", 0)), int(raw.get("n_cpu_moe", 0))
    if ctx < 0 or moe < 0:
        raise ManifestError(f"{where}: ctx and n_cpu_moe cannot be negative")
    return {
        "ctx": ctx,
        "gpu_layers": "" if layers == "auto" else layers,
        "n_cpu_moe": moe,
        "chat_template": template,
        "args": tuple(str(a) for a in raw.get("args", ())),
    }


def _check_llama(m: Manifest) -> None:
    for art in m.artifacts:
        if art.kind == "llama-cpp" and (art.build not in {"cuda", "cpu"} or not art.version):
            raise ManifestError(
                f"artifact {art.id!r}: llama-cpp needs build cuda|cpu and a version"
            )
    for host in {r.host for r in m.roles.values() if r.engine == LLAMA_CPP}:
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
    if kind == PLACEHOLDER:
        return Provider(name=name, kind=kind, url="", model="", key_env="")
    if kind not in PROVIDER_PRESETS:
        kinds = sorted([*PROVIDER_PRESETS, PLACEHOLDER])
        raise ManifestError(f"{where}: kind {kind!r} is not one of {kinds}")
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


def _parse_min_free(table: dict[str, Any], where: str) -> float:
    if "min_free_gb" not in table:
        return 0
    value = table["min_free_gb"]
    # A bool is an int to Python, and TOML can spell inf and nan.
    if type(value) not in (int, float) or not 0 < value < math.inf:
        raise ManifestError(f"{where}: min_free_gb must be a number above 0, got {value!r}")
    return value


def _parse_role(name: str, table: dict[str, Any]) -> Role:
    where = f"roles.{name}"
    priority = str(table.get("priority", "Normal"))
    if priority not in PRIORITIES:
        raise ManifestError(f"{where}: priority {priority!r} is not one of {sorted(PRIORITIES)}")
    port = int(_require(table, "port", where))
    if not 1024 <= port <= 65535:
        raise ManifestError(f"{where}: port {port} is outside 1024-65535")
    engine = str(table.get("engine", LLAMA_CPP))
    if engine not in ENGINES:
        raise ManifestError(f"{where}: engine {engine!r} is not one of {sorted(ENGINES)}")
    for moved in ("chat_template", "gpu_layers", "n_cpu_moe"):
        if moved in table:
            raise ManifestError(f"{where}: {moved} belongs to the model's [[artifact]] entry")
    autostart = table.get("autostart", True)
    if not isinstance(autostart, bool):
        raise ManifestError(f"{where}: autostart must be true or false, got {autostart!r}")
    return Role(
        autostart=autostart,
        min_free_gb=_parse_min_free(table, where),
        name=name,
        host=str(_require(table, "host", where)),
        model=str(_require(table, "model", where)),
        port=port,
        engine=engine,
        ctx=int(table.get("ctx", 0)),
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
    if role.min_free_gb >= (ram := m.hosts[role.host].ram_gb):
        raise ManifestError(
            f"{where}: min_free_gb {role.min_free_gb} can never be free on {role.host!r}, "
            f"which has {ram} GB"
        )
    if role.engine == EXTERNAL:
        return  # another app serves its own model there: nothing of ours to place
    model = next((a for a in m.artifacts if a.id == role.model), None)
    if model is None or model.kind != "model":
        raise ManifestError(f"{where}: {role.model!r} is not a model artifact")
    if role.host not in model.hosts:
        raise ManifestError(f"{where}: model {role.model!r} is not stored on {role.host!r}")
    if m.hosts[role.host].build == "none":
        raise ManifestError(f"{where}: host {role.host!r} serves nothing")


def _check_hosts(m: Manifest) -> None:
    unknown = [h for h in m.clients if h not in m.hosts]
    if unknown:
        raise ManifestError(f"clients.hosts: unknown host(s) {unknown}")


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
    _check_hosts(manifest)
    _cross_check(manifest)
    _check_llama(manifest)
    return manifest


def identity_path(env: Mapping[str, str] | None = None) -> Path:
    """The local identity file this checkout uses (see the module docstring)."""
    source: Mapping[str, str] = os.environ if env is None else env
    if source.get(HOSTS_ENV):
        return Path(source[HOSTS_ENV])
    store = Path(source.get(HOME_ENV) or DEFAULT_STORE)
    for candidate in (REPO_ROOT / LOCAL_NAME, store / LOCAL_NAME):
        if candidate.is_file():
            return candidate
    return EXAMPLE_PATH


def _merge_host(public: dict, alias: str, ident: object, where: str) -> dict:
    if alias not in public:
        raise ManifestError(f"{where}: hosts.{alias} is no host in models.toml")
    if not isinstance(ident, dict):
        raise ManifestError(f"{where}: hosts.{alias}: expected a table")
    if extra := sorted(set(ident) - IDENTITY_KEYS):
        raise ManifestError(
            f"{where}: hosts.{alias}: only {sorted(IDENTITY_KEYS)} belong here, not {extra}"
        )
    return {**public[alias], **ident}


def merge_identity(public: dict, local: dict, where: str) -> dict:
    """models.toml with the local identity file laid over it. Raises ManifestError."""
    if extra := sorted(set(local) - LOCAL_TABLES):
        raise ManifestError(f"{where}: unknown table(s) {extra}; it holds {sorted(LOCAL_TABLES)}")
    data = copy.deepcopy(public)
    data["store"] = {**public.get("store", {}), **local.get("store", {})}
    hosts = data.setdefault("hosts", {})
    for alias, ident in local.get("hosts", {}).items():
        hosts[alias] = _merge_host(hosts, alias, ident, where)
    if missing := sorted(a for a, raw in hosts.items() if "tailscale_ip" not in raw):
        raise ManifestError(f"{where}: no tailscale_ip for {missing}; see hosts.example.toml")
    for table in ("endpoints", "providers"):
        if table in local:
            data[table] = {**public.get(table, {}), **local[table]}
    return data


def _read(path: Path) -> dict:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def load(path: Path = MANIFEST_PATH, identity: Path | None = None) -> Manifest:
    """A manifest joined with an identity file: for `models.toml`, this PC's
    (`identity_path()`) unless one is given. Another manifest, a test's say, carries its
    hosts' identity inline and gets none unless one is given."""
    if identity is None and path.resolve() != MANIFEST_PATH.resolve():
        return parse(_read(path))
    ident = identity or identity_path()
    data = merge_identity(_read(path), _read(ident), ident.name)
    return replace(parse(data), identity=str(ident))


def real_identity() -> Path:
    """This PC's own identity file, whatever `$OFFLINE_AI_HOSTS` says: for local-tier tests."""
    return identity_path({k: v for k, v in os.environ.items() if k != HOSTS_ENV})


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
    """Match a machine's hostname (any case) to its alias: its `hostname`, else the alias."""
    lowered = hostname.lower()
    for name, host in manifest.hosts.items():
        if (host.hostname or name).lower() == lowered:
            return name
    return None
