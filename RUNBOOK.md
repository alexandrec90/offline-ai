# Runbook: coding with no internet and no Claude

For a person sitting at the GPU desktop. Do the steps in order and stop when step 5 says
`ok`. Every `python scripts/...` command runs in PowerShell from the checkout:

```powershell
cd ~\vs-code\offline-ai
```

Each script also writes what it found to a file under `logs\`, and prints that path.

PCs are named here by their alias in `models.toml` (`gpu-desktop`, `cpu-desktop`,
`laptop`, `thin-laptop`). Which real PC each one is, its address and how to reach it
are in `hosts.local.toml` beside this file, which git never shares. A copy is kept in
`C:\offline-ai\hosts.local.toml` on every PC.

## Before an outage

The models, llama.cpp and the mirrors have to be downloaded while there is internet.
This tells you what is missing:

```powershell
python scripts/healthcheck.py
```

`not-yet-installed` lines are the things that will not be there when you need them. The
README's "Downloading" and "Offline supplies" sections have the commands that fetch them.
Install the tools you want (VS Code with Continue, Aider, OpenCode) beforehand too, and
open each one once.

**Once the internet is down, do not restart a PC, log out of Tailscale or restart it
unless you have to.** A running Tailscale keeps its connections to the other PCs. One that
starts with no internet may not find them, or even its own address.

## 1. Power on and check Tailscale

Turn on the PCs you need. Only the first is essential:

| PC | What it gives you |
| --- | --- |
| gpu-desktop (this one) | `main`, the better model, and the mirrors |
| laptop | `fallback`, the slower model |
| cpu-desktop | autocomplete and code search |
| thin-laptop | a second PC to code on; nothing else needs it, so it can stay off |

Then:

```powershell
tailscale status
```

Every PC that is on should be listed and not `offline`. If this PC has no Tailscale
address, or the others do not answer after a restart, go to
[Tailscale does not come up](#tailscale-does-not-come-up).

## 2. Are the files there?

```powershell
python scripts/verify.py --all-hosts
```

It reads every model in full, so it can take several minutes; add `--quick` to compare
sizes only. `missing` or `bad-hash` on another PC: send the file again from this one with
`python scripts/distribute.py --go`. `unreachable`: that PC is off, or not on Tailscale.

## 3. Are the servers running?

```powershell
python scripts/serve.py status
```

Each role but `main` should say `"listening": true`. `main` is off until you start it, because
it holds about 7 GB of this PC's memory; chat uses `fallback` until then:

```powershell
python scripts/serve.py start --role main
```

It needs 7.5 GB of free memory on this PC. With less, it is not started, and the `error` on
its line says how much is free: close some programs (a browser, Docker, a game) and run it
again.

Once started it runs until the PC restarts, or until you stop it:

```powershell
python scripts/serve.py stop --role main
```
The other servers start by themselves when their PC boots. A server needs a few minutes to load its model:
`python scripts/serve.py wait --role main` returns once it has, or says why it did not.
If it keeps stopping, read `C:\offline-ai\logs\<role>.log` on its PC.

None of that needs an administrator or another PC for `main`. `serve.py install`,
`register` and `remove` do change this PC, so Windows asks you to approve them.

## 4. Is the router running?

The router is what your tools talk to, at `http://127.0.0.1:8090/chat` (and `/autocomplete`,
`/embed`). It sends each chat request to `main`, or to `fallback` when `main` does not answer.

```powershell
python scripts/router.py status
```

`"running": true` is what you want. If not, start its task, which otherwise starts when
you log on:

```powershell
Start-ScheduledTask offline-ai-router
```

A client PC that is off shows an SSH error on its own line. That says nothing about this one.

## 5. Does it all work?

```powershell
python scripts/healthcheck.py
```

| Word | Meaning |
| --- | --- |
| `ok` | it was tried just now and it works |
| `not-yet-installed` | it was never put there; the rest works without it |
| `off` | it runs only once you start it, and nobody has; the line has the command |
| `fail` | it is installed and does not work; the line says why |

The last line starts with `ok` when nothing installed fails. `main` is `off` until you start
it.

## Which tool for what

| You want to | Open |
| --- | --- |
| ask a question | the chat page in a browser: each server's own, at the `url` `python scripts/serve.py plan` prints for `main` or `fallback` |
| write code with suggestions as you type, or ask about the open file | VS Code with the Continue extension |
| have a few files changed from a terminal | `aider`, in the project's folder |
| hand over a small task, step by step | `opencode`, or the Claude Code profile below |
| read documentation | Kiwix, below |

OpenCode fetches an npm package the first time it starts, and the mirror cannot serve that
yet. Offline it works only if you have already started it once with internet.

Continue, Aider and OpenCode use the local models only if their settings came from this
repository. `python scripts/clients.py install` puts the settings in place where a tool
has none, and leaves existing ones alone. The copies are in `C:\offline-ai\clients`.

### Claude Code against the local model

```powershell
claude --settings C:\offline-ai\clients\claude-code\settings.json
```

Plain `claude` still goes to Anthropic and does not work offline. With the profile:

- There is one model, whatever `/model` says, and it is far weaker than Claude. Expect
  broken tool calls, and loops on long tasks. Ask for one small change at a time.
- It remembers much less (32k tokens, not 200k), so it summarises early and often. Start a
  new session for each task.
- No web search, no images, no extended thinking.
- The first answer is slow, because it reads a long prompt first.

### Documentation

Unzip `C:\offline-ai\cache\installers\kiwix-tools_win-x86_64-3.8.1.zip` once. Then, from
the unzipped folder, run this and open <http://127.0.0.1:8095>:

```powershell
.\kiwix-serve.exe --port 8095 (Get-ChildItem C:\offline-ai\docs\*.zim).FullName
```

### Packages and code

```powershell
pip install --index-url file:///C:/offline-ai/mirror/pip/simple <package>
git clone C:/offline-ai/git/<name>.git
```

For npm, serve the mirror in one window:

```powershell
python -m http.server 8096 --bind 127.0.0.1 --directory C:\offline-ai\mirror\npm
```

and install in another, in a project that has a `package-lock.json`:

```powershell
npm ci --registry http://127.0.0.1:8096
```

`npm install <name>` does not work offline yet: the mirror has the packages but not the
lists of their versions.

## When `main` is down

**Nobody started it.** It is off after every restart of the PC, on purpose: step 3 has the
command.

**You are about to play a game.** Nothing stops `main` for you. If the game needs the memory
or the graphics card, stop `main` first (step 3).

**Answers are slow.** You are probably on `fallback`: a smaller model on a laptop
processor, a few words a second. Ask shorter questions and attach fewer files. Open
<http://127.0.0.1:8090/router/status> to see which servers the router thinks are up.

**You started it and it is still down.** Restart it, wait three minutes, then repeat
step 5:

```powershell
python scripts/serve.py stop --role main
python scripts/serve.py start --role main
```

If `start` says too little memory is free, close some programs and run it again (step 3).

**Both are down.** Chat answers with a line starting `[offline-ai placeholder]` instead of
a real answer, and autocomplete suggests nothing. Check that the laptop is on
and awake, then go back to step 1.

## Tailscale does not come up

The servers listen only on Tailscale addresses, so without Tailscale nothing finds them.
This PC can still run `main` for itself:

1. Print the command that starts it:

   ```powershell
   python scripts/serve.py plan --role main
   ```

2. Run that command in its own window with the address after `--host` (this PC's
   Tailscale address) changed to `127.0.0.1`. Leave the window open.
3. The chat page is now <http://127.0.0.1:8082>.
4. For the other tools, edit `C:\offline-ai\run\router.json`: in `main`'s `url`, change
   the same address to `127.0.0.1`, keeping `:8082`. Then restart the router:

   ```powershell
   Stop-ScheduledTask offline-ai-router
   Start-ScheduledTask offline-ai-router
   ```

When Tailscale is back, close that window and run `python scripts/router.py install`,
which puts the normal addresses back.

## Restoring a PC

The hub (this PC) holds the installers, every PC's models and the mirrors. `<pc>` below is
the PC's alias in `models.toml`, such as `cpu-desktop`.

**Signing a reinstalled PC in to Tailscale needs the internet.** Until it can sign in,
the rest of the PCs carry on without it.

1. Copy `C:\offline-ai\cache\installers` from the hub to a USB stick.
2. On the new PC, install Python, Git, OpenSSH and Tailscale from it. Sign in to
   Tailscale. A PC you code on also needs Node and VS Code.
3. Let the hub in: add the hub's public key (`~\.ssh\id_*.pub`) to
   `C:\ProgramData\ssh\administrators_authorized_keys` on the new PC. On the hub, ssh to
   the PC's `ssh` target from `hosts.local.toml`, running `hostname`: it must answer
   without asking for a password.
4. Compare the new PC's `tailscale ip -4` and `hostname` with its entry in
   `hosts.local.toml`. If either changed, correct it there and in
   `C:\offline-ai\hosts.local.toml`, and copy that file to the new PC's `C:\offline-ai`.
5. On the hub, send the files and check them:

   ```powershell
   python scripts/distribute.py --host <pc>
   python scripts/distribute.py --host <pc> --go
   python scripts/verify.py --host <pc>
   ```

   and copy `C:\offline-ai\git` to the new PC the same way as the USB stick, or with
   `scp -r` to its `ssh` target.

   The first only lists what would be sent.
6. If the PC runs a server (any but the thin laptop):

   ```powershell
   python scripts/serve.py install --host <pc>
   python scripts/serve.py register --host <pc>
   ```

7. If it is a PC you code on (the thin laptop), or its address changed in step 4:

   ```powershell
   python scripts/router.py install
   python scripts/clients.py install
   ```

8. Finish with `python scripts/healthcheck.py`.

**If the hub itself is lost,** its models and the pip, npm, docs and installer mirrors go
with it, because no second copy exists yet. Every other PC has the git mirrors, and each
keeps its own model, so `fallback` and autocomplete go on working. Get this repository
back with `git clone` from `C:\offline-ai\git\offline-ai.git` on any of them. The rest
waits for the internet: the README's "Downloading" section rebuilds it.
