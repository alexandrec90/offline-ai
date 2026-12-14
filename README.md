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
| desktop-ml5f3pj | i5-10400, 16 GB, RTX 3060 Ti 8 GB | `main` chat/agent server, download hub | Qwen3-Coder-30B-A3B UD-Q3_K_XL (13.8 GB), MoE experts on CPU |
| desktop-900mt6f | i5-1145G7, 16 GB, T500 2 GB | `fallback` chat server | Qwen2.5-Coder-7B-Instruct Q4_K_M (4.7 GB), CPU |
| desktop-b9fc8vp | i7-6700, 16 GB, no GPU | `autocomplete` + `embed` | Qwen2.5-Coder-1.5B Q8_0 (FIM), Qwen3-Embedding-0.6B Q8_0 |
| alex-pc | i5-1335U, 8 GB | client only | none |

No model is split across machines. Clients try `main`, then `fallback`
(`[roles] fallback_order`). Optional alternates for `main` are in the manifest too, but
are not fetched unless asked: gpt-oss-20b MXFP4 (12.1 GB) and Qwen3.6-35B-A3B UD-Q3_K_S
(15.4 GB). Qwen4-35B-A3B (December 2026) was checked and left out: its smallest quant
plus its engram table is about 23 GB, beyond 16 GB RAM + 8 GB VRAM.

## Layout

```text
models.toml              THE manifest: hosts, roles, every artifact (size, sha256, pinned URL)
offline_ai/              stdlib-only runtime (runs on a PC with Python and nothing else)
  manifest.py            load + validate models.toml
  integrity.py           presence / size / sha256 with a per-store hash cache
  fetch.py               plan, resumable Range download, rate cap, window, yield-to-game
  verify.py              local and over-SSH (PowerShell, no remote Python) checks
  remote.py              SSH + encoded PowerShell to any PC; admin on this PC via a hop
  distribute.py          hub -> each PC over the LAN, hashed on arrival
  serve.py               llama-server flags per role; install / launcher / task / firewall PowerShell
  router.py              one-file stdlib failover proxy, copied to each client PC
  router_deploy.py       router.json from models.toml; the logon-task PowerShell
scripts/
  fetch.py               dry run by default; --go downloads; --schedule registers a nightly task
  verify.py              this PC, --host, --all-hosts, --hub
  distribute.py          dry run by default; --go copies what each PC lacks
  serve.py               plan | install | register | start | stop | status | remove
  router.py              plan | install | status (the router on each client PC)
tests/                   pytest, one file per module
```

Planned, one PR each:

```text
pool mirror              copy the hub store to the SeaweedFS pool as a second source
clients/                 OpenCode / Aider / Continue config generated from models.toml
                         plus a Claude Code profile (ANTHROPIC_BASE_URL -> llama-server /v1/messages)
scripts/mirror_*.py      pip / npm / git / docs / installer mirrors (design + dry run)
scripts/healthcheck.py   with the network off: the model answers, a client connects, a mirror installs
RUNBOOK.md               bringing it all up with no internet and no Claude
```

## Store

Each PC keeps its large files in `C:\offline-ai` (`OFFLINE_AI_HOME` overrides it):
`models\` for GGUF, `cache\` for zips and installers, and `.verified.json`, the hash
cache. ML5F3PJ is the hub: `fetch.py` downloads there what *any* host needs, and the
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
python scripts/serve.py status
```

## Servers

| Role | URL | Notes |
| --- | --- | --- |
| main | http://100.100.229.119:8080 | `--fit` puts what fits on the 3060 Ti (1.5 GB kept free), the rest of the MoE experts in RAM; below-normal priority; **stopped while D2R runs**, so clients fall back |
| fallback | http://100.85.216.78:8081 | CPU, 16k context |
| autocomplete | http://100.76.121.58:8012 | FIM, `/infill` |
| embed | http://100.76.121.58:8013 | `/v1/embeddings` |

**Clients use one URL: `http://127.0.0.1:8090`**, the failover router on each client
PC (ML5F3PJ, alex-pc; `[clients]` in `models.toml`). It sends each request to `main`,
or to `fallback` when `main` refuses, times out or is still loading (503), and holds a
failed server off for 15 s. It streams responses through and reports itself at
`/router/status`. It runs from a logon task with `pythonw`: `python scripts/router.py install`.

Each server speaks llama-server's OpenAI API (`/v1/chat/completions`) and Anthropic API
(`/v1/messages`), and serves a web chat UI at its root. Logs:
`C:\offline-ai\logs\<role>.log` (the previous run in `.log.1`) and `<role>.events.log`
(starts, exits, yields).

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
