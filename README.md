# Offline Ai

A local coding AI that keeps working with no internet, no Anthropic and no GitHub,
reproducible on any of the four home PCs: llama.cpp servers, a pinned model manifest,
coding-agent client config, and offline mirrors.

**Nothing large is downloaded implicitly.** Every download is the explicit, resumable
`scripts/fetch.py --go` (a dry run without it), which can be capped, confined to a night
window, and pauses while D2R runs.

## Who does what

| PC | Hardware | Role | Model |
| --- | --- | --- | --- |
| gpu-desktop | i5-10400, 16 GB, RTX 3060 Ti 8 GB | `main` chat/agent server, download hub | Qwen3.6-35B-A3B UD-Q3_K_S (15.4 GB), MoE experts in RAM; close other programs while coding |
| laptop | i5-1145G7, 16 GB, T500 2 GB | `fallback` chat server | Qwen2.5-Coder-7B-Instruct Q4_K_M (4.7 GB), CPU |
| cpu-desktop | i7-6700, 16 GB, no GPU | `autocomplete` + `embed` | Qwen2.5-Coder-1.5B Q8_0 (FIM), Qwen3-Embedding-0.6B Q8_0 |
| thin-laptop | i5-1335U, 8 GB | client only | none |

**The repository is public, so PCs are named by alias.** Who each alias is (its Windows
hostname, Tailscale address and SSH target), the storage pool's URL, and any chain this
PC opts into live in `hosts.local.toml`, which git ignores. Copy `hosts.example.toml`
and fill it in. Tests and CI use the example, whose addresses reach nothing. The loader
looks at `$OFFLINE_AI_HOSTS`, then `hosts.local.toml` here, then
`C:\offline-ai\hosts.local.toml` (shared by every checkout on that PC), then the example.
Never put an API key in it: the router reads keys from the environment.

No model is split across machines. Chat clients get `main`, then `fallback`
(`[endpoints] chat`). Optional alternates for `main` are in the manifest too, but
are not fetched unless asked: gpt-oss-20b MXFP4 (12.1 GB) and Qwen3-Coder-30B-A3B
UD-Q3_K_XL (13.8 GB), which leaves room to keep a browser open beside it. Qwen4-35B-A3B (December 2026) was checked and left out: its smallest quant
plus its engram table is about 23 GB, beyond 16 GB RAM + 8 GB VRAM.

## Layout

```text
models.toml              THE manifest: hosts, roles, every artifact (size, sha256, pinned URL)
supplies.toml            what the mirrors hold besides models: docs, installers, pip/npm settings
offline_ai/              stdlib-only runtime (runs on a PC with Python and nothing else)
  manifest.py            load + validate models.toml
  integrity.py           presence / size / sha256 with a per-store hash cache
  fetch.py               plan, resumable Range download, rate cap, window, yield-to-game
  verify.py              local and over-SSH (PowerShell, no remote Python) checks
  remote.py              SSH + encoded PowerShell to any PC; admin on this PC via the Windows prompt
  distribute.py          hub -> each PC over the LAN, hashed on arrival
  serve.py               llama-server flags per role; install / launcher / task / firewall PowerShell
  router.py              one-file stdlib failover proxy, copied to each client PC
  router_deploy.py       router.json from models.toml; the logon-task PowerShell
  supplies.py            load + validate supplies.toml; find the projects' lockfiles
  mirror.py              what every mirror_*.py shares: flags, dry run, --go, --schedule
  pip_mirror.py          the wheels the projects pin, and the index over them
  npm_mirror.py          the tarballs the projects lock
  git_mirror.py          bare mirrors: from local clones or GitHub, then bundles over the LAN
  lookup.py              cached registry metadata (release files, tarball sizes)
  healthcheck.py         does each server, the router and each client config answer?
  mirror_check.py        does each mirror install one small package, or clone?
  evals.py               the quick coding eval: tasks, sandboxed checks, targets, summary
  repo_tasks.py          the repo eval's projects and tasks, and the search for more
  repo_trees.py          its throwaway checkouts, and the hidden tests that grade them
  repo_agent.py          one attempt: OpenCode, fenced in, driving a model
  repo_tuning.py         Claude as judge and note writer; when a rewrite is kept
evals/tasks/             the eval's tasks, each with a prompt, a check and a reference answer
evals/repos/             the repo eval's projects.toml, its tasks, and the tuned notes.md
scripts/
  fetch.py               dry run by default; --go downloads; --schedule registers a nightly task
  verify.py              this PC, --host, --all-hosts, --hub
  distribute.py          dry run by default; --go copies what each PC lacks
  serve.py               plan | install | register | wait | start | stop | status | remove
  router.py              plan | install | status (the router on each client PC)
  mirror_*.py            pip, npm, git, docs, installers: dry run by default; --go fetches
  healthcheck.py         every installed piece: ok, fail or not-yet-installed; works unplugged
  eval.py                dry run by default; --go scores a model on evals/tasks, --against another
  repo-eval.py           find | check | run | judge | tune: a model on real past changes
tests/                   pytest, one file per module
```

**When the internet is down, follow [`RUNBOOK.md`](RUNBOOK.md)**: bringing it all up, which
tool to open, and restoring a PC.

Planned: copying the hub store to the SeaweedFS pool as a second source.

## Store

Each PC keeps its large files in `C:\offline-ai` (`OFFLINE_AI_HOME` overrides it):
`models\` for GGUF, `cache\` for zips and installers, and `.verified.json`, the hash
cache. The GPU desktop is the hub: `fetch.py` downloads there what *any* host needs, and the
other PCs are filled from it over the LAN.

## Downloading (later, on purpose)

```bash
python scripts/fetch.py                     # dry run: what is missing, sizes, ETA at 8 Mbps
python scripts/fetch.py --go --max-mbps 5 --window 01:00-07:00
python scripts/fetch.py --schedule 01:00 --window 01:00-07:00 --max-mbps 5   # nightly task
python scripts/verify.py --hub              # every file whole on the hub
python scripts/distribute.py --go           # LAN only: each PC gets its files from the hub
python scripts/verify.py --all-hosts        # every PC holds its own files
python scripts/serve.py install             # unzip llama.cpp b13269 on each serving PC
python scripts/serve.py register            # SYSTEM task per role, firewall to Tailscale only
python scripts/serve.py wait                # returns once every model has loaded (minutes)
python scripts/serve.py status
```

A new model is a config change. `add-model.py` reads only Hub metadata (the commit a
revision points at, the file's size and LFS sha256, the card's license), never weights,
and prints the `[[artifact]]` entry plus a fit estimate per host; `logs/add-model.json`
keeps both. A split GGUF (`-00001-of-0000N`) is refused: `fetch.py` takes one file per
artifact.

```bash
python scripts/add-model.py unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF --quant UD-Q4_K_XL
python scripts/add-model.py <repo> --quant Q4_K_M --host laptop --args="--temp 0.7" --write
python scripts/add-model.py <repo> --quant Q4_K_M --role fallback --write --queue
```

`--write` appends the entry to `models.toml` as text, comments kept, as `optional`;
`--role` also points that role's `model =` line at it, which makes it required. The
scheduled `fetch.py` then downloads it, and `--queue` adds a `.devkit-queue` task that
runs `fetch.py --id <id> --go`.

## Offline supplies

Everything else coding needs once the internet is gone. Each script prints a dry run with
its total and fetches nothing until `--go`, which resumes, and takes the same `--max-mbps`,
`--window` and `--schedule HH:MM` as `fetch.py` and pauses while D2R runs. None of it has
been fetched yet. Sizes as planned on 2026-12-15:

| Script | What | Where in the hub's store | Size |
| --- | --- | --- | --- |
| `mirror_pip.py` | the wheels every project pins, for CPython 3.12 to 3.15 on 64-bit Windows, and the build backends | `mirror\pip\simple` | 2.5 GB |
| `mirror_npm.py` | the tarballs every project locks, and `@ai-sdk/openai-compatible` for OpenCode | `mirror\npm` | 125 MB |
| `mirror_git.py` | a bare mirror of each of the owner's GitHub repositories, **on every PC** | `git` | 156 MB, 41 MB of it from the internet |
| `mirror_docs.py` | Kiwix ZIM files of DevDocs: Python, MDN's JavaScript/CSS/HTML/HTTP/DOM, Node, React and others | `docs` | 44 MB |
| `mirror_installers.py` | Python, uv, Node, Git, VS Code, Tailscale, OpenSSH, kiwix-tools | `cache\installers` | 713 MB |

- **What to fetch** is in `supplies.toml` for docs and installers, pinned like
  `models.toml`. The pip and npm sets are read from the lockfiles under
  `~\vs-code` at each run. A dry run asks the registries for metadata only
  (a few MB the first time, then cached in `logs/mirror-lookup.json`); `--offline`, or a
  running game, plans from the cache.
- **The plan names its gaps**: a package with no wheel for one of the Pythons, one that
  exists only as source, one whose size no registry gave (`UNRESOLVED`, which makes a
  `--go` run fail rather than pass short).
- **Stack Overflow**: Kiwix publishes no per-tag subset, only all of it (115 GB). It and
  Super User, Server Fault and Unix & Linux (7 GB together) are listed only with
  `--include-optional`. There is no separate MDN file; DevDocs carries MDN's text.

Using them:

```bash
pip install --index-url file:///C:/offline-ai/mirror/pip/simple <package>   # no server needed
git -C <checkout> remote add offline C:/offline-ai/git/<name>.git            # then: git fetch offline
kiwix-serve --port 8095 C:\offline-ai\docs\*.zim                            # from kiwix-tools
```

`mirror_git.py` writes the exact `git remote` command for each checkout to
`logs/mirror-git.json` and adds none itself. A repository already cloned here is read from
that clone's `refs/remotes/origin/*`, so its mirror is as fresh as the last `git fetch`
there. `--max-mbps` does not cap git, and a game pauses it between repositories, not
during one.

Still to build: something to serve `mirror\npm`. The tarballs keep the registry's paths,
which is enough for `npm ci` with `--registry` pointing at a static server, but `npm
install <name>` also asks for a package's version list, which no file holds yet. The pip
mirror, docs and installers live on the hub only.

## Servers

Each listens on its host's Tailscale address only (`python scripts/serve.py` prints each URL):

| Role | Host:port | Notes |
| --- | --- | --- |
| main | gpu-desktop:8082 | not 8080, which SeaweedFS holds; `--fit` puts what fits on the 3060 Ti (1.5 GB kept free), the rest of the MoE experts in RAM; below-normal priority; **off until started** (`autostart = false`; `serve.py start --role main`), so clients fall back; `start` refuses with under 7.5 GB of memory free there (`min_free_gb`); its task runs as the owner's own account, so starting and stopping it needs no administrator |
| fallback | laptop:8081 | CPU, 32k context like `main`, so a conversation survives the switch |
| autocomplete | cpu-desktop:8012 | FIM, `/infill` |
| embed | cpu-desktop:8013 | `/v1/embeddings` |

**Clients use one URL per endpoint, never a server's**: the failover router on each
client PC (gpu-desktop, thin-laptop; `[clients]` in `models.toml`) serves

| Endpoint | URL | Chain (`[endpoints]`) |
| --- | --- | --- |
| chat | `http://127.0.0.1:8090/chat` (OpenAI `/chat/v1/...`, Anthropic `/chat/v1/messages`) | `main`, then `fallback` |
| autocomplete | `http://127.0.0.1:8090/autocomplete` | `autocomplete` |
| embed | `http://127.0.0.1:8090/embed/v1` | `embed` |

A request goes to the first server in its chain that answers; one that refuses, times
out, is still loading (503) or is busy (429/529) is held off for 15 s. A path naming no
endpoint goes to `chat`. Responses stream through, and `/router/status` shows every
backend. It runs from a logon task with `pythonw`: `python scripts/router.py install`.

**Before any model is downloaded, everything still works end to end.** Each chain ends
in `placeholder`, a backend the router answers itself, with no model and no network:

- chat, on both APIs and streaming too, replies with a line saying that no model answered;
- autocomplete suggests nothing;
- embeddings get stand-in vectors that are stable per text.

So clients, the router and Claude Code's profile can be set up and tried now. Once a
real server is up it answers first, and the placeholder speaks only when every server in
the chain is down. `healthcheck.py` never counts a placeholder reply as `ok`.

**Switching a model or a server is a `models.toml` edit and a reinstall of the router,
never a client change:** clients send the endpoint's name (`chat`) as their model.

**A model carries how it runs; a role only where.** A model's `[[artifact]]` holds its
window (`ctx`), GPU placement (`gpu_layers`, `n_cpu_moe`, else `--fit` decides), a
llama.cpp built-in `chat_template` when the GGUF's own is wrong, and its recommended
sampling (`args`). A role holds the host, port, threads, priority, VRAM margin and its
job's flags. So pointing `main` at another model is the one line `model = "gpt-oss-20b"`,
then `python scripts/serve.py register --role main` (and `fetch.py`, which now fetches
that model although it is marked optional). A role's own `ctx` overrides the model's.

**A role may say how much memory it needs free.** With `min_free_gb`, `serve.py start`
checks the hosting PC first and, when it has less, starts nothing, says so and exits 1. A
role without it, or already running, is not checked. Change it when a role's model changes.
`register` does not check: it restarts only a server it has just stopped, whose memory that
freed.

**Engines.** A role runs under `engine = "llama.cpp"` (the default), which `serve.py`
installs and launches. `engine = "external"` is a server another app keeps, such as
Ollama, LM Studio or vLLM, on that host's port: `model` is that app's name for the
model, which the router puts in each request. `serve.py` leaves such a role alone, and
the router and `healthcheck.py` use it like any other. Another launched runtime is a
new engine value in `offline_ai/serve.py`.

**Cloud, when online and wanted.** `[providers.*]` names cloud APIs (Anthropic, OpenAI,
OpenRouter, any OpenAI-compatible URL). Add one to a chain, such as
`chat = ["main", "fallback", "claude"]`, and set its key in the client PC's user
environment (`setx ANTHROPIC_API_KEY ...`, then log off and on so the router's logon
task sees it). The router puts the key, the provider's model name and its URL in place
of the client's, and drops fields the provider rejects (`drop_fields`). Without the
key that backend is skipped, so local stays the default and nothing needs the internet.
Only the variable's *name* is ever written to a file.

Each server speaks llama-server's OpenAI API (`/v1/chat/completions`) and Anthropic API
(`/v1/messages`), and serves a web chat UI at its root. Logs:
`C:\offline-ai\logs\<role>.log` (the previous run in `.log.1`) and `<role>.events.log`
(starts, exits, yields).

## Trying a new model

A model earns a role by beating today's on the same small tasks, not by its model card.

1. **Add it.** `python scripts/add-model.py <hf-repo> --quant <quant> --host <alias>`
   prints the `[[artifact]]` entry and whether it fits each PC; `--write` adds it to
   `models.toml` as optional (until that script lands, write the entry by hand in the same
   style). Fetch it on purpose: `python scripts/fetch.py --id <id> --go`.
2. **Serve it beside today's,** on a free port: another `llama-server -m <gguf> --port
   8099` with the entry's flags, an external engine, or a cloud API.
3. **Eval it against today's:**

   ```bash
   python scripts/eval.py                                     # dry run: tasks and targets
   python scripts/eval.py --go --url http://127.0.0.1:8099/v1 --model cand --against router
   python scripts/eval.py --go --role fallback                # one role's own server
   python scripts/eval.py --go --url https://openrouter.ai/api/v1 --model qwen/qwen3-coder \
       --key-env OPENROUTER_API_KEY --against router          # a cloud model; key from the env
   ```

   Each task in `evals/tasks/*.toml` is sent at temperature 0. A code task's reply must
   hold a fenced python block, run against the task's `check` in a subprocess, in a fresh
   temp directory, with a timeout and without this environment's keys; the prose task is
   scored by keyword groups. The terminal shows pass/fail and seconds per task side by
   side, and tokens/s per target; `logs/eval.json` holds that and every answer.
   `--against` takes `router`, a role name, or a URL with `--against-model`. A `--go` run
   is skipped while D2R runs, so it does not slow the game (`--no-yield` overrides).
   Private tasks go in `evals/local/`, which git ignores and the eval loads too. Every
   task carries a `reference` answer, and a test holds each check to it.
4. **Switch the role:** `model = "<id>"` under `[roles.main]` (or whichever), then
   `python scripts/serve.py register --role main`.
5. **Register it everywhere:** `python scripts/router.py install` and
   `python scripts/healthcheck.py`. Clients need nothing: they ask for `chat`.

## Scoring a model on your own projects

`scripts/repo-eval.py` replays real merged changes from devkit, ibkr_trader, sports_betting
and social-scraper. The model works through OpenCode in a throwaway copy of the project as
it was before the change, and the change's own tests, which it never sees, decide.

```bash
npm install --prefix C:\offline-ai\repo-eval\opencode opencode-ai@1.19.6   # once
python scripts/repo-eval.py check                  # are the tasks sound? needs no model
python scripts/serve.py start --role main
python scripts/repo-eval.py run --go               # every task 3 times
python scripts/repo-eval.py judge                  # Claude names each failure's cause
python scripts/repo-eval.py tune --go --rounds 2   # Claude rewrites the notes, keeps gains
python scripts/repo-eval.py find ibkr_trader       # past commits that could be new tasks
```

- **It asks `main` directly,** never the router, whose failover would score another model.
  `--role` or `--url`/`--model` picks another server.
- **It resumes.** Finished attempts stay in `C:\offline-ai\repo-eval\results`, keyed by the
  model, the notes and the task, so a stopped run goes on where it was. `--max-hours 8` stops
  it in the morning. The PC is kept awake while it runs. It does not notice other changes to
  a server, such as its sampling flags: delete that model's results folder after one.
- **The notes** are the markdown the model reads first, `evals/repos/notes.md`. `tune` shows
  Claude the failed `train` attempts only, and writes its rewrite there when it passes more
  `train` attempts and no fewer `holdout` ones. It prints how often luck alone gives a gain
  that big; with few tasks, that is often. `--no-project-md` hides each project's own
  `CLAUDE.md`, to see whether that helps or only fills the window.
- **The model is fenced, not sandboxed.** It can edit inside the copy and run pytest there,
  and nothing else; but pytest runs the code it wrote, as you.
- **A new task** is a file in `evals/repos/tasks/`: a commit, its test files and a request.
  Name every function, option and message those tests look for, then run `check --task <id>`.

Results go to `logs/repo-eval.json`.

## Coding clients

`clients/` holds each tool's config, generated from `models.toml`
(`python scripts/clients.py render`; a test fails when they drift). Each holds only
router endpoint URLs and endpoint names: no server address, no model name.

| Tool | File | Where it goes |
| --- | --- | --- |
| Claude Code | `claude-code/settings.json` | a profile only: `claude --settings C:\offline-ai\clients\claude-code\settings.json` |
| OpenCode | `opencode/opencode.json` | `~/.config/opencode/opencode.json` |
| Aider | `aider/.aider.conf.yml`, `.aider.model.metadata.json` | `~/` |
| Continue | `continue/config.yaml` | `~/.continue/config.yaml` |

`python scripts/clients.py install` copies them to `C:\offline-ai\clients` on each
client PC, and to each tool's own path **only where that tool has no config yet**; one
that exists is reported as kept, never overwritten. Results: `logs/clients.json`.

**Claude Code against a local model: what to expect.** llama-server answers
`/v1/messages` itself, so no protocol proxy is needed, but:

- Every model name (Opus, Sonnet, Haiku, the background model) maps to `main`; there
  is one model, and `/model` changes nothing.
- 32k context, against the 200k Claude Code is written for. Its system prompt and tool
  definitions take a large share, so auto-compaction comes early and often.
  Claude Code does not know the model name `chat` and would assume a 1M window, so the
  profile declares the real one in `CLAUDE_CODE_MAX_CONTEXT_TOKENS`: the smallest
  `ctx` in the chat chain, re-rendered whenever `models.toml` changes it.
- Tool use is as good as Qwen3.6-35B-A3B's at Q3, which is far from Claude's: expect
  malformed tool calls and loops on long multi-step tasks. Keep tasks small.
- No web search or web fetch (no internet anyway), no image input, no extended
  thinking, no prompt caching across requests beyond llama-server's own slot reuse.
- Speed: about 15-25 tokens/s on the GPU desktop, single digits on the laptop's fallback, and a
  long first wait while a large prompt is processed.
- Plain `claude` is untouched and still talks to Anthropic when the internet is up.

OpenCode needs the npm package `@ai-sdk/openai-compatible` on first run: it comes
from the offline npm mirror ("Offline supplies"), once that is fetched and served.

The default set is about 21 GB (6 h at 8 Mbps). `--include-optional` adds 31 GB.
A run interrupted for any reason resumes its `.part` file. Results go to
`logs/fetch.json` and `logs/verify.json`.

## Development

Generated from [devkit](https://github.com/alexandrec90/devkit)'s project template. The
agent harness in `scripts/hooks/` is vendored from there; see `CLAUDE.md`.

```bash
uv sync --all-extras
pytest
```
