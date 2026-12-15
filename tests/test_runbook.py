"""`RUNBOOK.md` is read when nobody can fix it: its commands, addresses and links must hold."""

from __future__ import annotations

import re

import pytest
from conftest import REPO_ROOT, load_script

from offline_ai import clients, manifest, mirror, router_deploy, supplies

TEXT = (REPO_ROOT / "RUNBOOK.md").read_text(encoding="utf-8")
COMMAND_RE = re.compile(r"python scripts/(\w+)\.py((?: [^`\n]+)?)")
COMMANDS = sorted({(name, args.strip()) for name, args in COMMAND_RE.findall(TEXT)})


def parser_of(name: str):
    script = load_script(name)
    return (
        script.build_parser()
        if hasattr(script, "build_parser")
        else mirror.build_parser(script.MIRROR)
    )


@pytest.mark.parametrize(("name", "args"), COMMANDS)
def test_every_command_is_one_the_script_accepts(name, args):
    parser_of(name).parse_args(args.split())  # an unknown action or flag exits


def test_the_steps_are_all_there_in_order():
    steps = [
        "tailscale status",
        "python scripts/verify.py --all-hosts",
        "python scripts/serve.py status",
        "python scripts/router.py status",
        "## 5.",
    ]
    places = [TEXT.index(s) for s in steps]
    assert places == sorted(places)


def test_every_address_is_one_models_toml_gives():
    m = manifest.load()
    known = {clients.role_url(m, r) for r in m.roles} | {router_deploy.router_url(m)}
    used = set(re.findall(r"http://100\.[\d.]+:\d+", TEXT))
    assert used and used <= known
    assert router_deploy.router_url(m) in TEXT
    assert f"http://127.0.0.1:{m.roles['main'].port}" in TEXT


def test_every_host_task_and_file_it_names_exists():
    m = manifest.load()
    assert set(re.findall(r"\bdesktop-\w+", TEXT)) <= set(m.hosts)
    assert router_deploy.TASK in TEXT
    assert "claude --settings " + clients.store_dir(m) + r"\claude-code\settings.json" in TEXT
    files = {a.file for a in supplies.load().artifacts}
    assert set(re.findall(r"kiwix-tools_[\w.-]+\.zip", TEXT)) <= files


def test_every_heading_link_lands():
    headings = {
        re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
        for h in re.findall(r"^#+ (.+)$", TEXT, re.MULTILINE)
    }
    assert set(re.findall(r"\]\(#([^)]+)\)", TEXT)) <= headings
