# TODO — Offline Ai

## Setup

- [ ] Confirm `python scripts/sync-devkit.py --list` shows a stamped `DEVKIT_VERSION`
- [ ] Set `DEVKIT_DIR` in CI so the drift check actually gates — a
      `--check` that prints "nothing to do (skipping)" is checking nothing
      (once `DEVKIT_VERSION` is stamped it fails instead of skipping; to check
      drift on a machine with no devkit clone, `pre-commit run devkit-drift`)

## Build, one PR each

- [x] `models.toml` manifest, `scripts/fetch.py` (dry run by default, resumable), `scripts/verify.py`
- [x] `scripts/distribute.py`: hub -> each PC's store over the LAN
- [ ] Mirror the hub store to the SeaweedFS pool as a second source
- [x] llama.cpp install from the cached zip, `llama-server` per role as a scheduled task on the Tailscale IP
- [ ] Once weights are fetched: measure main's tokens/s and tune `fit_target_mib` / `ctx`
- [x] Client config: OpenCode, Aider, Continue; Claude Code profile and its limits
- [ ] Measure Claude Code tokens/s and its system-prompt size on `main` once the weights are in; adjust the README's numbers
- [x] Offline supplies (design + dry run): pip/npm mirrors, git bare mirrors, Kiwix/DevDocs, installer cache
- [ ] Fetch the offline supplies: `scripts/mirror_*.py --go` or `--schedule 01:00`, about 3.4 GB in all
- [ ] Serve `mirror\npm` (version lists as well as tarballs), so `npm install` and OpenCode work offline
- [x] `scripts/repo-eval.py`: real past changes as tasks, Claude as judge and note writer
- [ ] First `repo-eval.py run --go` on `main`; replace tasks it always or never passes, then `tune`
- [ ] Once `tune` has kept notes, give them to the real clients (`offline_ai/clients.py`)
- [x] `scripts/healthcheck.py` with the network off
- [x] `RUNBOOK.md`
- [ ] Find out whether a PC restarted with no internet still reaches the others. Tailscale caches its network map only with the `cache-network-maps` node attribute in the tailnet policy, which was off on 2026-12-15; its docs do not cover a LAN with no internet at all

## Archive

- [x] Replace the placeholder in `offline_ai/`; delete `tests/test_smoke.py`
