"""Turn a Hugging Face GGUF into a `models.toml` `[[artifact]]` entry, without its weights.

Only metadata crosses the link: the repo's revision (its commit sha, card license and
the GGUF summary the Hub computes) and its file tree (each file's size and the sha256
Git LFS keeps for it), a few KB each. Every call goes through an injectable `opener`,
so the tests feed canned JSON and make no HTTP request.

What it produces is text in models.toml's own style, appended to the file as text so
its comments survive, and a fit estimate per host from the hosts' `ram_gb`/`vram_gb`.
The download itself stays `scripts/fetch.py`'s job: once the entry is in the manifest,
the scheduled fetch picks it up.

Stdlib only, like the rest of `offline_ai/`.
"""

from __future__ import annotations

import json
import re
import shlex
import tomllib
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from offline_ai import manifest

HF = "https://huggingface.co"
USER_AGENT = "offline-ai-add-model/1"
DEFAULT_CTX = 32768
# An approximate KV cache: 64 KiB a token is a mid-sized GQA model's f16 cache, so it
# overstates the q8_0 cache the roles ask for. Override it with --kv-kib-per-token.
DEFAULT_KV_KIB_PER_TOKEN = 64
OS_MARGIN_GB = 2.0
TIGHT_SHARE = 0.85  # above this share of the budget a fit is "tight"
GIB = 1024**3

FITS = "fits"
TIGHT = "tight"
NO_FIT = "does-not-fit"
NO_SERVE = "serves-nothing"

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
QUANT_RE = re.compile(
    r"[-.]((?:UD-)?(?:I?Q\d[A-Z0-9_]*|BF16|F16|F32|MXFP4[A-Z0-9_]*))$", re.IGNORECASE
)
RESOLVE_RE = re.compile(r"^https://huggingface\.co/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$")
MOE_NAME_RE = re.compile(r"(?:^|[-_.])A\d+(?:\.\d+)?B(?:$|[-_.])|gpt-oss|mixtral", re.IGNORECASE)

Opener = Callable[[str], bytes]


class AddModelError(ValueError):
    """The request cannot become a manifest entry; the message says why."""


def open_json(url: str, timeout: float = 30.0) -> bytes:
    """GET one small metadata document from the Hub. Never used for weights."""
    if not url.startswith(f"{HF}/api/"):
        raise AddModelError(f"refusing a non-metadata URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310 - https Hub API only, checked above
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - https Hub API only, checked above
        return resp.read()


def _get(opener: Opener, url: str) -> Any:
    try:
        return json.loads(opener(url))
    except json.JSONDecodeError as exc:
        raise AddModelError(f"{url}: not JSON ({exc})") from exc


# --- the request ------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """Where the file is: a repo, a revision to pin, and a file name or a quant."""

    repo: str
    revision: str = "main"
    file: str = ""  # a path in the repo, or a bare file name
    quant: str = ""


def parse_source(spec: str, file: str = "", quant: str = "", revision: str = "main") -> Source:
    """A repo id (with `file` or `quant`), or a full https resolve URL."""
    if spec.startswith("https://"):
        match = RESOLVE_RE.match(spec.split("?", 1)[0])
        if not match:
            raise AddModelError(f"not a Hugging Face resolve URL: {spec}")
        repo, rev, path = match.groups()
        return Source(repo=repo, revision=rev, file=urllib.parse.unquote(path), quant=quant)
    if spec.count("/") != 1 or spec.startswith("/") or spec.endswith("/"):
        raise AddModelError(f"not a repo id (owner/name): {spec!r}")
    if not file and not quant:
        raise AddModelError("name the file with --file or the quant with --quant")
    return Source(repo=spec, revision=revision, file=file, quant=quant)


# --- what the Hub says ------------------------------------------------------------------


@dataclass(frozen=True)
class RepoFile:
    path: str
    size: int
    sha256: str  # the LFS oid; "" for a file stored in git itself


@dataclass(frozen=True)
class Revision:
    sha: str
    license: str = ""
    context_length: int = 0
    architecture: str = ""
    params: int = 0


def parse_revision(info: Mapping[str, Any]) -> Revision:
    """The pinned commit, card license and GGUF summary from `/api/models/<repo>/revision/<rev>`."""
    sha = str(info.get("sha", ""))
    if not SHA_RE.match(sha):
        raise AddModelError(f"the Hub gave no commit sha for this revision (got {sha!r})")
    card = info.get("cardData") or {}
    lic = str(card.get("license", "") or "")
    if lic == "other" and card.get("license_name"):
        lic = str(card["license_name"])
    gguf = info.get("gguf") or {}
    return Revision(
        sha=sha,
        license=lic,
        context_length=int(gguf.get("context_length", 0) or 0),
        architecture=str(gguf.get("architecture", "") or ""),
        params=int(gguf.get("total", 0) or 0),
    )


def parse_tree(entries: Sequence[Mapping[str, Any]]) -> list[RepoFile]:
    """Files from `/api/models/<repo>/tree/<sha>?recursive=1`, with LFS size and sha256."""
    files = []
    for entry in entries:
        if entry.get("type") != "file":
            continue
        lfs = entry.get("lfs") or {}
        files.append(
            RepoFile(
                path=str(entry["path"]),
                size=int(lfs.get("size", entry.get("size", 0))),
                sha256=str(lfs.get("oid", "")).lower(),
            )
        )
    return files


def revision_url(repo: str, revision: str) -> str:
    return f"{HF}/api/models/{repo}/revision/{urllib.parse.quote(revision, safe='')}"


def tree_url(repo: str, sha: str) -> str:
    return f"{HF}/api/models/{repo}/tree/{sha}?recursive=1"


def pin(source: Source, opener: Opener) -> tuple[Revision, list[RepoFile]]:
    """Resolve the revision to its commit, then list the tree *at that commit*."""
    rev = parse_revision(_get(opener, revision_url(source.repo, source.revision)))
    tree = _get(opener, tree_url(source.repo, rev.sha))
    if not isinstance(tree, list):
        raise AddModelError(f"{source.repo}: the tree listing is not a list")
    return rev, parse_tree(tree)


# --- picking the file -------------------------------------------------------------------


def basename(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def quant_of(file: str) -> str:
    """The quant a GGUF's name ends with (`UD-Q4_K_XL`), or ""."""
    stem = SPLIT_RE.sub(".gguf", file)[: -len(".gguf")] if file.lower().endswith(".gguf") else file
    match = QUANT_RE.search(stem)
    return match.group(1) if match else ""


def _ggufs(files: Sequence[RepoFile]) -> list[RepoFile]:
    return [
        f
        for f in files
        if f.path.lower().endswith(".gguf") and not basename(f.path).lower().startswith("mmproj")
    ]


def _refuse_split(matches: Sequence[RepoFile]) -> None:
    if matches and all(SPLIT_RE.search(m.path) for m in matches):
        parts = SPLIT_RE.search(matches[0].path)
        total = parts.group(2) if parts else "?"
        raise AddModelError(
            f"{basename(matches[0].path)} is a split GGUF ({total} parts): fetch.py downloads "
            "one file per artifact, so pick a quant that ships as one file"
        )


def matching(ggufs: Sequence[RepoFile], source: Source) -> tuple[str, list[RepoFile]]:
    """What `source` asks for, lowered, and every GGUF that answers it, split parts included."""
    if source.file:
        want = source.file.lower()
        return want, [f for f in ggufs if want in {f.path.lower(), basename(f.path).lower()}]
    want = source.quant.lower()
    return want, [f for f in ggufs if quant_of(basename(f.path)).lower() == want]


def choose_file(files: Sequence[RepoFile], source: Source) -> RepoFile:
    """The one GGUF `source` names: by path or file name, else by quant. Refuses a
    split model, an ambiguous match and no match, naming what the repo has."""
    ggufs = _ggufs(files)
    want, matches = matching(ggufs, source)
    _refuse_split(matches)
    matches = [m for m in matches if not SPLIT_RE.search(m.path)]
    available = ", ".join(sorted({quant_of(basename(f.path)) or basename(f.path) for f in ggufs}))
    if not matches:
        raise AddModelError(f"no GGUF matches {want!r}; the repo has: {available or 'none'}")
    if len(matches) > 1:
        names = ", ".join(m.path for m in matches)
        raise AddModelError(f"{want!r} matches more than one file ({names}): pass --file")
    if not matches[0].sha256:
        raise AddModelError(f"{matches[0].path} has no LFS sha256 to pin")
    return matches[0]


# --- the entry --------------------------------------------------------------------------


@dataclass(frozen=True)
class RunSettings:
    ctx: int = 0  # 0: DEFAULT_CTX capped at the model's trained length
    gpu_layers: str = ""
    n_cpu_moe: int = 0
    chat_template: str = ""
    args: tuple[str, ...] = ()


@dataclass(frozen=True)
class Entry:
    id: str
    model: str
    quant: str
    file: str
    size: int
    sha256: str
    url: str
    hosts: tuple[str, ...]
    license: str = ""
    optional: bool = True
    run: RunSettings = field(default_factory=RunSettings)
    moe: bool = False


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9._]+", "-", text.lower()).strip("-.")


def model_name(file: str, quant: str) -> str:
    stem = basename(file)[: -len(".gguf")]
    if quant and stem.lower().endswith(quant.lower()):
        stem = stem[: -len(quant)]
    return stem.rstrip("-.") or stem


def window(requested: int, trained: int) -> int:
    """--ctx when given, else DEFAULT_CTX capped at the model's own trained length."""
    if requested:
        return requested
    return min(DEFAULT_CTX, trained) if trained > 0 else DEFAULT_CTX


def is_moe(rev: Revision, name: str) -> bool:
    return rev.architecture.lower().endswith("moe") or bool(MOE_NAME_RE.search(name))


def resolve_url(repo: str, sha: str, path: str) -> str:
    return f"{HF}/{repo}/resolve/{sha}/{urllib.parse.quote(path)}"


def build_entry(
    source: Source, rev: Revision, chosen: RepoFile, hosts: Sequence[str], **opts: Any
) -> Entry:
    """The `[[artifact]]` for `chosen`. `opts`: id, model, license, optional, run."""
    file = basename(chosen.path)
    quant = quant_of(file) or source.quant
    name = opts.get("model") or model_name(file, quant)
    run: RunSettings = opts.get("run") or RunSettings()
    return Entry(
        id=opts.get("id") or slug(file[: -len(".gguf")]),
        model=name,
        quant=quant,
        file=file,
        size=chosen.size,
        sha256=chosen.sha256,
        url=resolve_url(source.repo, rev.sha, chosen.path),
        hosts=tuple(hosts),
        license=opts.get("license") or rev.license,
        optional=bool(opts.get("optional", True)),
        run=RunSettings(
            ctx=window(run.ctx, rev.context_length),
            gpu_layers=run.gpu_layers,
            n_cpu_moe=run.n_cpu_moe,
            chat_template=run.chat_template,
            args=run.args,
        ),
        moe=is_moe(rev, name),
    )


def _q(value: str) -> str:
    return json.dumps(value)  # a JSON string is a valid TOML basic string


def _qlist(values: Sequence[str]) -> str:
    return "[" + ", ".join(_q(v) for v in values) + "]"


def entry_text(entry: Entry) -> str:
    """`entry` in models.toml's style, sha256 line carrying its allowlist pragma."""
    lines = [
        "[[artifact]]",
        f"id = {_q(entry.id)}",
        'kind = "model"',
        f"model = {_q(entry.model)}",
        f"quant = {_q(entry.quant)}",
        f"file = {_q(entry.file)}",
        f"size = {entry.size}",
        f"sha256 = {_q(entry.sha256)}  # pragma: allowlist secret",
        f"url = {_q(entry.url)}",
    ]
    if entry.license:
        lines.append(f"license = {_q(entry.license)}")
    lines.append(f"hosts = {_qlist(entry.hosts)}")
    if entry.optional:
        lines.append("optional = true")
    lines += _run_lines(entry.run)
    return "\n".join(lines) + "\n"


def _run_lines(run: RunSettings) -> list[str]:
    lines = [f"ctx = {run.ctx}"]
    if run.gpu_layers:
        lines.append(f"gpu_layers = {_q(run.gpu_layers)}")
    if run.n_cpu_moe:
        lines.append(f"n_cpu_moe = {run.n_cpu_moe}")
    if run.chat_template:
        lines.append(f"chat_template = {_q(run.chat_template)}")
    if run.args:
        lines.append(f"args = {_qlist(run.args)}")
    return lines


def split_args(text: str) -> tuple[str, ...]:
    return tuple(shlex.split(text)) if text else ()


# --- fit per host -----------------------------------------------------------------------


@dataclass(frozen=True)
class Fit:
    host: str
    need_gb: float  # weights plus the KV cache
    budget_gb: float  # VRAM + RAM minus the OS margin
    status: str
    in_vram: bool | None  # None for a host with no GPU build
    note: str = ""


def kv_gb(ctx: int, kib_per_token: float = DEFAULT_KV_KIB_PER_TOKEN) -> float:
    return ctx * kib_per_token * 1024 / GIB


def fit_one(name: str, host: Mapping[str, Any], need_gb: float, moe: bool) -> Fit:
    """How `need_gb` sits on one host: the status, and for a GPU host whether it fits VRAM."""
    ram, vram = float(host.get("ram_gb", 0)), float(host.get("vram_gb", 0))
    budget = ram + vram - OS_MARGIN_GB
    gpu = host.get("build") == "cuda"
    if host.get("build") == "none":
        return Fit(name, need_gb, budget, NO_SERVE, None, "client only")
    if need_gb > budget:
        status = NO_FIT
    elif need_gb > budget * TIGHT_SHARE:
        status = TIGHT
    else:
        status = FITS
    note = ""
    if gpu and moe and status != NO_FIT:
        note = "MoE: llama.cpp --fit (the role's fit_target_mib) places the experts"
    return Fit(name, need_gb, budget, status, (need_gb <= vram) if gpu else None, note)


def fit_table(
    hosts: Mapping[str, Mapping[str, Any]],
    entry: Entry,
    kib_per_token: float = DEFAULT_KV_KIB_PER_TOKEN,
) -> list[Fit]:
    need = entry.size / GIB + kv_gb(entry.run.ctx, kib_per_token)
    return [fit_one(name, raw, need, entry.moe) for name, raw in hosts.items()]


def suggested_hosts(fits: Sequence[Fit]) -> list[str]:
    """Where the entry should go: the hosts it fits with room to spare."""
    return [f.host for f in fits if f.status == FITS]


def format_fits(fits: Sequence[Fit], chosen: Sequence[str]) -> str:
    rows = [f"{'':2}{'host':<12} {'need GB':>8} {'budget GB':>10}  {'status':<14} in VRAM"]
    for f in fits:
        mark = "* " if f.host in chosen else "  "
        vram = "-" if f.in_vram is None else ("yes" if f.in_vram else "no")
        line = f"{mark}{f.host:<12} {f.need_gb:>8.1f} {f.budget_gb:>10.1f}  {f.status:<14} {vram}"
        rows.append(line + (f"  ({f.note})" if f.note else ""))
    rows.append("* = hosts the entry goes on")
    return "\n".join(rows)


# --- editing models.toml as text --------------------------------------------------------


def check_new(data: Mapping[str, Any], entry: Entry) -> None:
    """Refuse an id or a file models.toml already has."""
    for art in data.get("artifact", []):
        if art.get("id") == entry.id:
            raise AddModelError(f"models.toml already has an artifact with id {entry.id!r}")
        if art.get("file") == entry.file:
            raise AddModelError(f"models.toml already has {entry.file} as {art.get('id')!r}")


def append_entry(text: str, entry: Entry) -> str:
    """`text` with the entry appended after its last line: every comment kept."""
    body = text if text.endswith("\n") else text + "\n"
    header = f"# --- {entry.model} {entry.quant}: added by scripts/add-model.py "
    return body + "\n" + header.ljust(88, "-") + "\n" + entry_text(entry)


def _role_span(lines: Sequence[str], role: str) -> tuple[int, int]:
    header = re.compile(rf"^\[roles\.{re.escape(role)}\]\s*(#.*)?$")
    start = next((i for i, line in enumerate(lines) if header.match(line.strip())), -1)
    if start < 0:
        raise AddModelError(f"models.toml has no [roles.{role}]")
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")),
        len(lines),
    )
    return start, end


def point_role(text: str, role: str, model_id: str) -> str:
    """`text` with `[roles.<role>]`'s `model = ` line naming `model_id`, nothing else changed."""
    lines = text.splitlines(keepends=True)
    start, end = _role_span(lines, role)
    model_re = re.compile(r'^(\s*model\s*=\s*)"[^"]*"')
    for i in range(start + 1, end):
        if model_re.match(lines[i]):
            lines[i] = model_re.sub(lambda m: m.group(1) + _q(model_id), lines[i], count=1)
            return "".join(lines)
    raise AddModelError(f'[roles.{role}] has no `model = "..."` line to point')


def validate(text: str, identity: Mapping[str, Any]) -> manifest.Manifest:
    """The edited text still loads as a manifest, joined with `identity`."""
    try:
        data = tomllib.loads(text)
        return manifest.parse(manifest.merge_identity(data, dict(identity), "identity"))
    except tomllib.TOMLDecodeError as exc:
        raise AddModelError(f"the edited models.toml is not TOML: {exc}") from exc
    except manifest.ManifestError as exc:
        raise AddModelError(f"the edited models.toml is not a valid manifest: {exc}") from exc


def edit_manifest(text: str, entry: Entry, role: str = "") -> str:
    """The new models.toml text: the entry appended and, with `role`, that role pointed at it."""
    check_new(tomllib.loads(text), entry)
    new = append_entry(text, entry)
    return point_role(new, role, entry.id) if role else new


# --- queueing the download --------------------------------------------------------------


def fetch_command(entry_id: str, go: bool = False) -> str:
    return f"python scripts/fetch.py --id {entry_id}" + (" --go" if go else "")


def queue_text(entry: Entry) -> str:
    """A `.devkit-queue/fetch-<id>.toml` task: the next PC to run the queue downloads it."""
    return (
        f"# Queued by scripts/add-model.py: download {entry.file} "
        f"({entry.size / GIB:.1f} GiB), which models.toml now lists.\n"
        f"run = {_q(fetch_command(entry.id, go=True))}\n"
    )


def queue_path(repo_root: Path, entry_id: str) -> Path:
    return repo_root / ".devkit-queue" / f"fetch-{entry_id}.toml"
