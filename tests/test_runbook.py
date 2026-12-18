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


def test_it_names_no_pcs_address_only_this_pcs_own_ports():
    """Public: a PC's Tailscale address is in hosts.local.toml, which the text points to."""
    m = manifest.load()
    assert not re.findall(r"\b100\.\d+\.\d+\.\d+\b", TEXT)
    assert "hosts.local.toml" in TEXT
    assert router_deploy.router_url(m) in TEXT
    assert f"http://127.0.0.1:{m.roles['main'].port}" in TEXT


def test_every_host_task_and_file_it_names_exists():
    m = manifest.load()
    table = set(re.findall(r"^\| ([a-z][a-z-]+)(?: \(this one\))? \|", TEXT, re.MULTILINE))
    assert table == set(m.hosts), "the PC table names every alias, and nothing else"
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
