"""Plan and refresh a bare mirror of every repository the owner has, on every PC.

The hub builds `git/<name>.git` in its store. A repository already cloned in the projects
folder is read from that clone's own copy of GitHub's branches (`refs/remotes/origin/*`),
so it costs no internet; only the rest come from GitHub. Every other PC then gets a
`git bundle` over the LAN, one file that its own git unpacks into the same bare mirror,
and records which refs it holds so an unchanged repository is not sent twice.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PureWindowsPath

from offline_ai import fetch, remote
from offline_ai.distribute import to_scp_path
from offline_ai.manifest import Manifest, ManifestError
from offline_ai.mirror import Context
from offline_ai.remote import Runner

FOLDER = "git"
REMOTE_NAME = "offline"
HEADS_AND_TAGS = ("+refs/heads/*:refs/heads/*", "+refs/tags/*:refs/tags/*")
# `origin/HEAD` is a pointer to the default branch, not a branch.
FROM_CLONE = (
    "+refs/remotes/origin/*:refs/heads/*",
    "^refs/remotes/origin/HEAD",
    "+refs/tags/*:refs/tags/*",
)
GITHUB_RE = re.compile(r"github\.com[:/]([^/]+)/(.+?)(?:\.git)?/?$")

DISK = "disk"
GITHUB = "github"
EMPTY = "empty"

CURRENT = "current"
SEND = "send"
UNREACHABLE = "unreachable"
SENT = "sent"

QUICK = 60.0
SLOW = 3600.0


@dataclass(frozen=True)
class Repo:
    owner: str
    name: str
    size: int
    default_branch: str  # "" for a repository with no commit

    @property
    def url(self) -> str:
        return f"https://github.com/{self.owner}/{self.name}.git"


@dataclass(frozen=True)
class Item:
    repo: Repo
    source: str  # DISK, GITHUB or EMPTY
    clone: str  # the local checkout's path, when there is one
    digest: str  # the hub mirror's refs; "" when there is no mirror yet
    hosts: dict[str, str] = field(default_factory=dict)  # every other PC -> its state

    @property
    def internet_bytes(self) -> int:
        """A first clone's size. A refresh moves only what is new, which is not knowable."""
        return self.repo.size if self.source == GITHUB and not self.digest else 0


def parse_remote(url: str) -> tuple[str, str] | None:
    """`(owner, name)` of a GitHub remote, https or ssh."""
    match = GITHUB_RE.search(url.strip())
    return (match.group(1), match.group(2)) if match else None


def parse_repo_list(output: str) -> list[Repo]:
    """`gh repo list --json name,owner,diskUsage,defaultBranchRef`."""
    repos = [
        Repo(
            owner=r["owner"]["login"],
            name=r["name"],
            size=int(r.get("diskUsage") or 0) * 1000,
            default_branch=(r.get("defaultBranchRef") or {}).get("name", ""),
        )
        for r in json.loads(output)
    ]
    return sorted(repos, key=lambda r: r.name.lower())


def list_repos(owner: str, runner: Runner) -> list[Repo]:
    argv = ["gh", "repo", "list", owner, "--limit", "1000"]
    code, out = runner([*argv, "--json", "name,owner,diskUsage,defaultBranchRef"], QUICK)
    if code != 0:
        raise ManifestError(f"gh repo list {owner}: exit {code}: {out.strip()[-300:]}")
    return parse_repo_list(out)


def origin_of(checkout: Path, runner: Runner) -> tuple[str, str] | None:
    code, out = runner(["git", "-C", str(checkout), "remote", "get-url", "origin"], QUICK)
    return parse_remote(out) if code == 0 else None


def local_clones(projects: Path, owner: str, runner: Runner) -> dict[str, Path]:
    """Full clones of `owner`'s repositories in the projects folder, by lower-cased name."""
    clones: dict[str, Path] = {}
    for folder in sorted(projects.iterdir()) if projects.is_dir() else []:
        if not (folder / ".git").exists():
            continue
        origin = origin_of(folder, runner)
        if origin is None or origin[0].lower() != owner.lower():
            continue
        argv = ["git", "-C", str(folder), "rev-parse", "--is-shallow-repository"]
        code, out = runner(argv, QUICK)
        if code == 0 and out.strip() == "false":
            clones.setdefault(origin[1].lower(), folder)
    return clones


def refs_digest(mirror: Path, runner: Runner) -> str:
    """A hash of every ref a mirror holds; "" when it holds none or does not exist."""
    if not (mirror / "HEAD").exists():
        return ""
    argv = ["git", "-C", str(mirror), "for-each-ref", "--format=%(refname) %(objectname)"]
    code, out = runner(argv, QUICK)
    if code != 0 or not out.strip():
        return ""
    return hashlib.sha256(out.encode()).hexdigest()


def mirror_path(root: Path, repo: Repo) -> Path:
    return root / FOLDER / f"{repo.name}.git"


def probe_script(folder: str) -> str:
    """The refs digest of each mirror a PC holds, as `name=digest` strings."""
    return (
        f"$n=@(Get-ChildItem -Path {remote.ps_quote(folder)} -Filter *.refs "
        "-ErrorAction SilentlyContinue | "
        "ForEach-Object { $_.BaseName + '=' + (Get-Content $_.FullName -TotalCount 1) });"
        + remote.emit("@{refs=$n}")
    )


def remote_folder(m: Manifest) -> str:
    return str(PureWindowsPath(m.store_root) / FOLDER)


def probe(m: Manifest, host: str, runner: Runner) -> dict[str, str] | None:
    """Mirror name -> refs digest on `host`; None when it does not answer."""
    rt = remote.Route(m.hosts[host].ssh or host)
    try:
        info = remote.run_ps(rt, probe_script(remote_folder(m)), QUICK, runner)
    except remote.RemoteError:
        return None
    refs = info.get("refs") if isinstance(info, dict) else None
    entries = [refs] if isinstance(refs, str) else refs or []
    return {name: digest for name, _, digest in (str(e).partition("=") for e in entries)}


def host_state(held: dict[str, str] | None, repo: Repo, digest: str) -> str:
    if held is None:
        return UNREACHABLE
    return CURRENT if digest and held.get(repo.name) == digest else SEND


def make_items(
    repos: Iterable[Repo],
    clones: dict[str, Path],
    digests: dict[str, str],
    held: dict[str, dict[str, str] | None],
) -> list[Item]:
    items = []
    for repo in repos:
        clone = clones.get(repo.name.lower())
        source = EMPTY if not repo.default_branch else DISK if clone else GITHUB
        digest = digests.get(repo.name, "")
        states = (
            {} if source == EMPTY else {h: host_state(s, repo, digest) for h, s in held.items()}
        )
        items.append(Item(repo, source, str(clone or ""), digest, states))
    return items


def fallback_commands(items: Sequence[Item], folder: str) -> list[str]:
    """Give each checkout the mirror as a second remote: `git fetch offline` needs no GitHub."""
    return [
        f'git -C "{it.clone}" remote add {REMOTE_NAME} '
        f'"{to_scp_path(str(PureWindowsPath(folder) / it.repo.name))}.git"'
        for it in items
        if it.source == DISK
    ]


def refresh(item: Item, root: Path, runner: Runner) -> fetch.Outcome:
    """Create or update the hub's mirror of one repository."""
    repo = item.repo
    dest = mirror_path(root, repo)
    git = ["git", "-C", str(dest)]
    source, refspecs = (
        (item.clone, FROM_CLONE) if item.source == DISK else (repo.url, HEADS_AND_TAGS)
    )
    steps = [
        [*git, "fetch", "--quiet", "--prune", "--no-tags", source, *refspecs],
        [*git, "symbolic-ref", "HEAD", f"refs/heads/{repo.default_branch}"],
        [*git, "config", "remote.origin.url", repo.url],
    ]
    if not (dest / "HEAD").exists():
        steps.insert(0, ["git", "init", "--quiet", "--bare", str(dest)])
    for argv in steps:
        code, out = runner(argv, SLOW)
        if code != 0:
            return fetch.Outcome(repo.name, fetch.FAILED, 0, f"exit {code}: {out.strip()[-300:]}")
    return fetch.Outcome(repo.name, fetch.DONE, 0, item.source)


def unpack_script(folder: str, repo: Repo, digest: str) -> str:
    """On the far PC: fetch the bundle into its bare mirror, then record the refs it holds."""
    specs = " ".join(remote.ps_quote(s) for s in HEADS_AND_TAGS)
    return (
        f"$g={remote.ps_quote(folder)};$n={remote.ps_quote(repo.name)};"
        '$b="$g\\$n.bundle";$d="$g\\$n.git";'
        'if (-not (Test-Path "$d\\HEAD")) { git init --quiet --bare $d };'
        f"git -C $d fetch --quiet --prune $b {specs};$code=$LASTEXITCODE;"
        "if ($code -eq 0) {"
        f" git -C $d symbolic-ref HEAD {remote.ps_quote('refs/heads/' + repo.default_branch)};"
        f' Set-Content -Path "$g\\$n.refs" -Value {remote.ps_quote(digest)};'
        " Remove-Item -LiteralPath $b -Force };" + remote.emit("@{code=$code}")
    )


def send(m: Manifest, host: str, repo: Repo, bundle: Path, digest: str, runner: Runner) -> str:
    """Put one bundle on one PC and unpack it there: "" on success, else what went wrong."""
    rt = remote.Route(m.hosts[host].ssh or host)
    folder = remote_folder(m)
    make = f"New-Item -ItemType Directory -Force -Path {remote.ps_quote(folder)} | Out-Null;"
    target = to_scp_path(str(PureWindowsPath(folder) / f"{repo.name}.bundle"))
    try:
        remote.run_ps(rt, make + remote.emit("@{ok=$true}"), QUICK, runner)
        code, out = runner(rt.scp_argv(str(bundle), target), SLOW)
        if code != 0:
            return f"scp exit {code}: {out.strip()[-300:]}"
        done = remote.run_ps(rt, unpack_script(folder, repo, digest), SLOW, runner)
    except remote.RemoteError as exc:
        return str(exc)
    unpacked = done.get("code") if isinstance(done, dict) else None
    return "" if unpacked == 0 else f"git on {host} exit {unpacked}"


def send_all(ctx: Context, item: Item, digest: str, runner: Runner) -> list[fetch.Outcome]:
    """Bring every reachable PC that holds other refs up to the hub's."""
    repo = item.repo
    behind = [h for h, s in item.hosts.items() if s != UNREACHABLE]
    if digest == item.digest:
        behind = [h for h in behind if item.hosts[h] != CURRENT]
    if not behind:
        return []
    bundle = ctx.root / FOLDER / f"{repo.name}.bundle"
    argv = ["git", "-C", str(mirror_path(ctx.root, repo)), "bundle", "create", "--quiet"]
    code, out = runner([*argv, str(bundle), "--all"], SLOW)
    if code != 0:
        return [fetch.Outcome(repo.name, fetch.FAILED, 0, f"bundle: {out.strip()[-300:]}")]
    results = []
    for host in behind:
        problem = send(ctx.manifest, host, repo, bundle, digest, runner)
        state = fetch.FAILED if problem else SENT
        results.append(fetch.Outcome(f"{repo.name} -> {host}", state, 0, problem))
    bundle.unlink(missing_ok=True)
    return results


def plan_row(item: Item, hosts: Sequence[str]) -> list[str]:
    """One repository's line of the plan, with a column per PC."""
    hub = "refresh" if item.digest else "-" if item.source == EMPTY else "create"
    size, net = fetch.human_bytes(item.repo.size), fetch.human_bytes(item.internet_bytes)
    return [item.repo.name, item.source, size, net, hub, *(item.hosts.get(h, "-") for h in hosts)]


@dataclass
class GitPlan:
    items: list[Item]
    folder: str  # where every PC keeps its mirrors
    runner: Runner = remote.run_cmd

    def text(self, mbps: float) -> str:
        hosts = list(next((it.hosts for it in self.items if it.hosts), {}))
        rows = [["repository", "source", "size", "from internet", "hub", *hosts]]
        rows += [plan_row(it, hosts) for it in self.items]
        net_total = sum(it.internet_bytes for it in self.items)
        size_total = fetch.human_bytes(sum(it.repo.size for it in self.items))
        rows.append(
            ["TOTAL", "", size_total, fetch.human_bytes(net_total), "", *("" for _ in hosts)]
        )
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        table = [
            "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows
        ]
        commands = fallback_commands(self.items, self.folder)
        return "\n".join(
            [
                *table,
                f"\ninternet ETA at {mbps:g} Mbps: {fetch.eta(net_total, mbps)}; the rest is disk and LAN",
                f"fallback remotes, not added for you ({len(commands)} in the log), such as:",
                *(f"  {c}" for c in commands[:2]),
            ]
        )

    def payload(self) -> dict:
        return {
            "total_bytes": sum(it.repo.size for it in self.items),
            "to_fetch_bytes": sum(it.internet_bytes for it in self.items),
            "items": [asdict(it) for it in self.items],
            "fallback_remotes": fallback_commands(self.items, self.folder),
        }

    def go(self, ctx: Context) -> tuple[bool, dict]:
        """One repository at a time, asking the gate before each: git cannot be paused
        or capped midway, and the largest repository here is a few minutes."""
        outcomes: list[fetch.Outcome] = []
        for item in self.items:
            if item.source == EMPTY:
                continue
            reason = ctx.gate.stop_reason() or ctx.gate.wait_while_game()
            if reason:
                outcomes.append(fetch.Outcome(item.repo.name, fetch.PAUSED, 0, reason))
                break
            done = refresh(item, ctx.root, self.runner)
            outcomes.append(done)
            if done.state == fetch.DONE:
                digest = refs_digest(mirror_path(ctx.root, item.repo), self.runner)
                outcomes += send_all(ctx, item, digest, self.runner)
        for o in outcomes:
            print(f"{o.state:8} {o.artifact_id}  {o.detail}")
        missed = sorted({h for it in self.items for h, s in it.hosts.items() if s == UNREACHABLE})
        ok = not missed and all(o.state != fetch.FAILED for o in outcomes)
        return ok, {"outcomes": [asdict(o) for o in outcomes], "unreachable": missed}


def build(ctx: Context, checkout: Path, here: str | None, runner: Runner) -> GitPlan:
    """The plan for the owner of `checkout`'s origin, over every PC in the manifest."""
    origin = origin_of(checkout, runner)
    if origin is None:
        raise ManifestError(f"{checkout} has no GitHub origin, so there is no owner to mirror")
    repos = list_repos(origin[0], runner)
    clones = local_clones(ctx.projects, origin[0], runner)
    digests = {r.name: refs_digest(mirror_path(ctx.root, r), runner) for r in repos}
    held = {h: probe(ctx.manifest, h, runner) for h in ctx.manifest.hosts if h != here}
    return GitPlan(make_items(repos, clones, digests, held), remote_folder(ctx.manifest), runner)
