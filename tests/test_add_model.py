"""add_model: Hub metadata to a models.toml entry, fit per host, textual edits, the CLI.

Every Hub response here is canned JSON behind a fake opener: no test makes an HTTP call.
"""

from __future__ import annotations

import json
import shutil
import tomllib
from dataclasses import replace

import pytest
from conftest import REPO_ROOT, load_script

from offline_ai import add_model, manifest
from offline_ai.add_model import AddModelError, RepoFile, Revision, Source

REPO = "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"
SHA = "a" * 40
SHA256_A = "1" * 64
SHA256_B = "2" * 64
FILE = "Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf"
SIZE = 17_664_603_744

REVISION_JSON = {
    "id": REPO,
    "sha": SHA,
    "cardData": {"license": "apache-2.0"},
    "gguf": {"total": 30_532_122_624, "architecture": "qwen3moe", "context_length": 262144},
}
TREE_JSON = [
    {"type": "file", "oid": "x", "size": 1584, "path": ".gitattributes"},
    {"type": "directory", "oid": "y", "size": 0, "path": "BF16"},
    {
        "type": "file",
        "oid": "z1",
        "size": SIZE,
        "lfs": {"oid": SHA256_A, "size": SIZE, "pointerSize": 135},
        "path": FILE,
    },
    {
        "type": "file",
        "oid": "z2",
        "size": 18_556_686_816,
        "lfs": {"oid": SHA256_B, "size": 18_556_686_816, "pointerSize": 135},
        "path": "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf",
    },
    {
        "type": "file",
        "oid": "z3",
        "size": 30_000_000_000,
        "lfs": {"oid": "3" * 64, "size": 30_000_000_000, "pointerSize": 135},
        "path": "BF16/Qwen3-Coder-30B-A3B-Instruct-BF16-00001-of-00002.gguf",
    },
    {
        "type": "file",
        "oid": "z4",
        "size": 31_000_000_000,
        "lfs": {"oid": "4" * 64, "size": 31_000_000_000, "pointerSize": 135},
        "path": "BF16/Qwen3-Coder-30B-A3B-Instruct-BF16-00002-of-00002.gguf",
    },
    {
        "type": "file",
        "oid": "z5",
        "size": 900_000_000,
        "lfs": {"oid": "5" * 64, "size": 900_000_000, "pointerSize": 135},
        "path": "mmproj-F16.gguf",
    },
]


def fake_opener(responses: dict[str, object], seen: list[str] | None = None):
    def opener(url: str) -> bytes:
        if seen is not None:
            seen.append(url)
        if url not in responses:
            raise AssertionError(f"unexpected URL {url}")
        return json.dumps(responses[url]).encode()

    return opener


def hub(revision: str = "main") -> dict[str, object]:
    return {
        add_model.revision_url(REPO, revision): REVISION_JSON,
        add_model.tree_url(REPO, SHA): TREE_JSON,
    }


def files() -> list[RepoFile]:
    return add_model.parse_tree(TREE_JSON)


# --- source and Hub parsing -------------------------------------------------------------


def test_parse_source_repo_and_quant() -> None:
    assert add_model.parse_source(REPO, quant="UD-Q4_K_XL") == Source(
        REPO, "main", "", "UD-Q4_K_XL"
    )


def test_parse_source_resolve_url() -> None:
    url = f"https://huggingface.co/{REPO}/resolve/v1.0/sub%20dir/{FILE}?download=true"
    assert add_model.parse_source(url) == Source(REPO, "v1.0", f"sub dir/{FILE}", "")


@pytest.mark.parametrize(
    ("spec", "kw", "msg"),
    [
        ("https://example.com/x.gguf", {}, "resolve URL"),
        ("just-a-name", {"quant": "Q4_K_M"}, "owner/name"),
        ("a/b/c", {"quant": "Q4_K_M"}, "owner/name"),
        (REPO, {}, "--file or the quant"),
    ],
)
def test_parse_source_refuses(spec: str, kw: dict, msg: str) -> None:
    with pytest.raises(AddModelError, match=msg):
        add_model.parse_source(spec, **kw)


def test_parse_tree_reads_lfs_sha256_and_size() -> None:
    parsed = files()
    assert [f.path for f in parsed][:3] == [".gitattributes", FILE, TREE_JSON[3]["path"]]
    assert parsed[1] == RepoFile(FILE, SIZE, SHA256_A)
    assert parsed[0].sha256 == ""  # stored in git, not LFS


def test_parse_tree_uppercase_oid_is_lowered() -> None:
    entry = {**TREE_JSON[2], "lfs": {"oid": "AB" * 32, "size": 5}}
    assert add_model.parse_tree([entry])[0] == RepoFile(FILE, 5, "ab" * 32)


def test_parse_revision_reads_card_and_gguf() -> None:
    assert add_model.parse_revision(REVISION_JSON) == Revision(
        sha=SHA,
        license="apache-2.0",
        context_length=262144,
        architecture="qwen3moe",
        params=30_532_122_624,
    )


def test_parse_revision_other_license_uses_its_name() -> None:
    info = {"sha": SHA, "cardData": {"license": "other", "license_name": "qwen-research"}}
    rev = add_model.parse_revision(info)
    assert (rev.license, rev.context_length) == ("qwen-research", 0)


def test_parse_revision_without_sha_is_refused() -> None:
    with pytest.raises(AddModelError, match="no commit sha"):
        add_model.parse_revision({"sha": "main"})


def test_pin_lists_the_tree_at_the_resolved_commit_not_the_branch() -> None:
    seen: list[str] = []
    rev, listed = add_model.pin(Source(REPO, "main", quant="Q4_K_M"), fake_opener(hub(), seen))
    assert rev.sha == SHA
    assert seen == [add_model.revision_url(REPO, "main"), add_model.tree_url(REPO, SHA)]
    assert len(listed) == 6


def test_pin_refuses_non_json() -> None:
    with pytest.raises(AddModelError, match="not JSON"):
        add_model.pin(Source(REPO, quant="Q4_K_M"), lambda _url: b"<html>")


def test_open_json_refuses_anything_but_the_api() -> None:
    with pytest.raises(AddModelError, match="non-metadata"):
        add_model.open_json(f"https://huggingface.co/{REPO}/resolve/main/{FILE}")


# --- choosing the file ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "quant"),
    [
        (FILE, "UD-Q4_K_XL"),
        ("Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf", "Q4_K_M"),
        ("qwen2.5-coder-1.5b-q8_0.gguf", "q8_0"),
        ("gpt-oss-20b-MXFP4.gguf", "MXFP4"),
        ("x-IQ4_XS.gguf", "IQ4_XS"),
        ("x-BF16-00001-of-00002.gguf", "BF16"),
        ("README.md", ""),
    ],
)
def test_quant_of(name: str, quant: str) -> None:
    assert add_model.quant_of(name) == quant


def test_choose_by_quant() -> None:
    chosen = add_model.choose_file(files(), Source(REPO, quant="ud-q4_k_xl"))
    assert chosen.path == FILE


def test_choose_by_file_name_or_path() -> None:
    by_name = add_model.choose_file(files(), Source(REPO, file=FILE))
    assert by_name.sha256 == SHA256_A


def test_choose_no_match_lists_what_the_repo_has() -> None:
    with pytest.raises(AddModelError, match=r"no GGUF matches 'q2_k'.*Q4_K_M.*UD-Q4_K_XL"):
        add_model.choose_file(files(), Source(REPO, quant="Q2_K"))


def test_choose_ambiguous_quant_is_refused() -> None:
    twin = RepoFile("other/" + FILE, SIZE, SHA256_B)
    with pytest.raises(AddModelError, match="more than one file"):
        add_model.choose_file([*files(), twin], Source(REPO, quant="UD-Q4_K_XL"))


def test_choose_ignores_mmproj() -> None:
    with pytest.raises(AddModelError, match="no GGUF matches"):
        add_model.choose_file(files(), Source(REPO, quant="F16"))


def test_split_gguf_is_refused() -> None:
    with pytest.raises(AddModelError, match=r"split GGUF \(00002 parts\)"):
        add_model.choose_file(files(), Source(REPO, quant="BF16"))


def test_split_gguf_by_file_is_refused() -> None:
    path = TREE_JSON[4]["path"]
    with pytest.raises(AddModelError, match="split GGUF"):
        add_model.choose_file(files(), Source(REPO, file=str(path)))


def test_file_without_lfs_sha_is_refused() -> None:
    with pytest.raises(AddModelError, match="no LFS sha256"):
        add_model.choose_file([RepoFile("x-Q4_K_M.gguf", 10, "")], Source(REPO, quant="Q4_K_M"))


# --- the entry --------------------------------------------------------------------------


def entry(**kw: object) -> add_model.Entry:
    rev = add_model.parse_revision(REVISION_JSON)
    chosen = add_model.choose_file(files(), Source(REPO, quant="UD-Q4_K_XL"))
    return add_model.build_entry(
        Source(REPO, quant="UD-Q4_K_XL"), rev, chosen, ["gpu-desktop"], **kw
    )


def test_build_entry_defaults() -> None:
    e = entry()
    assert e.id == "qwen3-coder-30b-a3b-instruct-ud-q4_k_xl"
    assert (e.model, e.quant, e.file) == ("Qwen3-Coder-30B-A3B-Instruct", "UD-Q4_K_XL", FILE)
    assert e.url == f"https://huggingface.co/{REPO}/resolve/{SHA}/{FILE}"
    assert (e.license, e.optional, e.moe) == ("apache-2.0", True, True)
    assert e.run.ctx == 32768


def test_build_entry_overrides() -> None:
    run = add_model.RunSettings(
        ctx=16384, gpu_layers="all", n_cpu_moe=20, chat_template="chatml", args=("--temp", "0.7")
    )
    e = entry(id="coder", model="Coder", license="mit", optional=False, run=run)
    assert (e.id, e.model, e.license, e.optional) == ("coder", "Coder", "mit", False)
    assert e.run == run


@pytest.mark.parametrize(
    ("requested", "trained", "ctx"),
    [
        (0, 0, 32768),
        (0, 8192, 8192),
        (0, 32768, 32768),
        (0, 262144, 32768),
        (4096, 262144, 4096),
    ],
)
def test_window(requested: int, trained: int, ctx: int) -> None:
    assert add_model.window(requested, trained) == ctx


def test_is_moe_by_architecture_or_name() -> None:
    assert add_model.is_moe(Revision(SHA, architecture="qwen3moe"), "x")
    assert add_model.is_moe(Revision(SHA), "Qwen3.6-35B-A3B")
    assert add_model.is_moe(Revision(SHA), "gpt-oss-20b")
    assert not add_model.is_moe(Revision(SHA, architecture="qwen2"), "Qwen2.5-Coder-7B-Instruct")


def test_entry_text_is_accepted_by_parse_artifact() -> None:
    run = add_model.RunSettings(
        ctx=16384, gpu_layers="all", n_cpu_moe=4, chat_template="chatml", args=("--temp", "0.7")
    )
    text = add_model.entry_text(entry(run=run))
    assert "  # pragma: allowlist secret" in text.splitlines()[7]
    raw = tomllib.loads(text)["artifact"][0]
    art = manifest.parse_artifact(raw, 0)
    assert (art.id, art.kind, art.size, art.sha256) == (entry().id, "model", SIZE, SHA256_A)
    assert (art.ctx, art.gpu_layers, art.n_cpu_moe, art.chat_template) == (
        16384,
        "all",
        4,
        "chatml",
    )
    assert art.args == ("--temp", "0.7")
    assert art.optional and art.hosts == ("gpu-desktop",)


def test_entry_text_leaves_out_empty_settings() -> None:
    text = add_model.entry_text(replace(entry(optional=False), license=""))
    for key in ("license", "optional", "gpu_layers", "n_cpu_moe", "chat_template", "args"):
        assert f"\n{key} =" not in text


def test_split_args() -> None:
    assert add_model.split_args("--temp 0.7 --top-k 20") == ("--temp", "0.7", "--top-k", "20")
    assert add_model.split_args("") == ()


# --- fit --------------------------------------------------------------------------------

GPU = {"ram_gb": 16, "vram_gb": 8, "build": "cuda"}
CPU = {"ram_gb": 16, "vram_gb": 0, "build": "cpu"}


def test_kv_estimate() -> None:
    assert add_model.kv_gb(32768) == 2.0  # 64 KiB x 32768 tokens
    assert add_model.kv_gb(16384, 32) == 0.5


@pytest.mark.parametrize(
    ("need", "status"),
    [
        (0.85 * 14 - 0.01, add_model.FITS),
        (0.85 * 14 + 0.01, add_model.TIGHT),
        (14.0, add_model.TIGHT),
        (14.01, add_model.NO_FIT),
    ],
)
def test_fit_edges_on_a_cpu_host(need: float, status: str) -> None:
    fit = add_model.fit_one("cpu", CPU, need, moe=False)
    assert (fit.budget_gb, fit.status, fit.in_vram) == (14.0, status, None)


def test_fit_on_a_gpu_host_checks_vram_too() -> None:
    assert add_model.fit_one("gpu", GPU, 8.0, moe=False).in_vram is True
    big = add_model.fit_one("gpu", GPU, 8.01, moe=False)
    assert (big.status, big.in_vram, big.budget_gb) == (add_model.FITS, False, 22.0)


def test_moe_on_a_gpu_host_notes_fit() -> None:
    assert "--fit" in add_model.fit_one("gpu", GPU, 15, moe=True).note
    assert add_model.fit_one("cpu", CPU, 5, moe=True).note == ""
    assert add_model.fit_one("gpu", GPU, 30, moe=True).note == ""


def test_client_only_host_serves_nothing() -> None:
    fit = add_model.fit_one("thin", {"ram_gb": 8, "build": "none"}, 1, moe=False)
    assert fit.status == add_model.NO_SERVE


def test_fit_table_and_suggestions() -> None:
    fits = add_model.fit_table(
        {"gpu": GPU, "cpu": CPU, "thin": {"ram_gb": 8, "build": "none"}}, entry()
    )
    need = SIZE / add_model.GIB + 2.0
    assert [f.need_gb for f in fits] == [need] * 3
    assert [f.status for f in fits] == [add_model.FITS, add_model.NO_FIT, add_model.NO_SERVE]
    assert add_model.suggested_hosts(fits) == ["gpu"]
    table = add_model.format_fits(fits, ["gpu"])
    assert "* gpu" in table and "  cpu" in table and "--fit" in table


# --- editing models.toml as text --------------------------------------------------------


@pytest.fixture
def models_copy(tmp_path):
    path = tmp_path / "models.toml"
    shutil.copy(REPO_ROOT / "models.toml", path)
    return path


def example_identity() -> dict:
    with manifest.EXAMPLE_PATH.open("rb") as fh:
        return tomllib.load(fh)


def test_append_keeps_every_line_and_loads(models_copy) -> None:
    text = models_copy.read_text(encoding="utf-8")
    new = add_model.edit_manifest(text, entry())
    assert new.startswith(text)
    m = add_model.validate(new, example_identity())
    assert m.artifact(entry().id).sha256 == SHA256_A
    assert m.is_optional(m.artifact(entry().id))


def test_append_to_text_without_trailing_newline() -> None:
    assert add_model.append_entry("schema = 1", entry()).startswith("schema = 1\n\n# --- ")


def test_role_edit_changes_one_line(models_copy) -> None:
    text = models_copy.read_text(encoding="utf-8")
    # The models the roles run now are read, not spelled: choosing another is a one-line edit.
    before = manifest.load(models_copy, identity=manifest.EXAMPLE_PATH).roles
    e = entry(optional=False)
    new = add_model.edit_manifest(text, e, role="main")
    old_lines, new_lines = text.splitlines(), new.splitlines()[: len(text.splitlines())]
    changed = [(a, b) for a, b in zip(old_lines, new_lines, strict=True) if a != b]
    assert changed == [(f'model = "{before["main"].model}"', f'model = "{e.id}"')]
    m = add_model.validate(new, example_identity())
    assert m.roles == {**before, "main": replace(before["main"], model=e.id)}
    assert not m.is_optional(m.artifact(e.id))


def test_role_edit_keeps_a_trailing_comment() -> None:
    text = '[roles.a]\nmodel = "old"   # why\nport = 1\n[roles.b]\nmodel = "x"\n'
    assert add_model.point_role(text, "a", "new") == (
        '[roles.a]\nmodel = "new"   # why\nport = 1\n[roles.b]\nmodel = "x"\n'
    )


def test_role_edit_refuses_unknown_role_and_missing_line() -> None:
    with pytest.raises(AddModelError, match=r"no \[roles.nope\]"):
        add_model.point_role('[roles.a]\nmodel = "x"\n', "nope", "y")
    with pytest.raises(AddModelError, match="no `model"):
        add_model.point_role('[roles.a]\nport = 1\n[roles.b]\nmodel = "x"\n', "a", "y")


def test_duplicate_id_is_refused(models_copy) -> None:
    text = models_copy.read_text(encoding="utf-8")
    with pytest.raises(AddModelError, match="already has an artifact with id"):
        add_model.edit_manifest(text, replace(entry(), id="qwen3-coder-30b-a3b"))


def test_duplicate_file_is_refused(models_copy) -> None:
    text = models_copy.read_text(encoding="utf-8")
    with pytest.raises(AddModelError, match=r"already has qwen2\.5-coder-1\.5b-q8_0\.gguf"):
        add_model.edit_manifest(text, replace(entry(), file="qwen2.5-coder-1.5b-q8_0.gguf"))


def test_validate_refuses_a_broken_manifest(models_copy) -> None:
    text = models_copy.read_text(encoding="utf-8")
    bad = add_model.append_entry(text, replace(entry(), hosts=("nowhere",)))
    with pytest.raises(AddModelError, match="unknown host"):
        add_model.validate(bad, example_identity())


def test_queue_text_runs_fetch_with_no_host() -> None:
    raw = tomllib.loads(add_model.queue_text(entry()))
    assert raw == {"run": f"python scripts/fetch.py --id {entry().id} --go"}


def test_check_new_accepts_a_new_id_and_file() -> None:
    add_model.check_new({"artifact": [{"id": "other", "file": "other.gguf"}]}, entry())
    add_model.check_new({}, entry())


def test_fetch_command_and_queue_path(tmp_path) -> None:
    assert add_model.fetch_command("m") == "python scripts/fetch.py --id m"
    assert add_model.fetch_command("m", go=True).endswith("--id m --go")
    assert add_model.queue_path(tmp_path, "m") == tmp_path / ".devkit-queue" / "fetch-m.toml"


def test_basename_and_fit_record() -> None:
    assert add_model.basename("BF16/x.gguf") == "x.gguf"
    assert add_model.basename("x.gguf") == "x.gguf"
    fit = add_model.Fit("h", 1.0, 2.0, add_model.FITS, None)
    assert fit.note == ""


def test_names_and_urls() -> None:
    assert add_model.slug("Qwen2.5 Coder/7B_Q4") == "qwen2.5-coder-7b_q4"
    assert add_model.model_name("x-Q4_K_M.gguf", "Q4_K_M") == "x"
    assert add_model.model_name("plain.gguf", "") == "plain"
    assert add_model.resolve_url(REPO, SHA, "a b/c.gguf") == (
        f"https://huggingface.co/{REPO}/resolve/{SHA}/a%20b/c.gguf"
    )


def test_matching_returns_split_parts_for_the_caller_to_refuse() -> None:
    want, found = add_model.matching(files(), Source(REPO, quant="BF16"))
    assert want == "bf16" and len(found) == 2
    want, found = add_model.matching(files(), Source(REPO, file=FILE.upper()))
    assert want == FILE.lower() and [f.path for f in found] == [FILE]


# --- the CLI ----------------------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, monkeypatch):
    mod = load_script("add-model")
    monkeypatch.setattr(mod, "LOG", tmp_path / "logs" / "add-model.json")
    return mod


def test_cli_dry_run_writes_the_log_and_leaves_models_toml(cli, models_copy, capsys) -> None:
    before = models_copy.read_text(encoding="utf-8")
    code = cli.main(
        [REPO, "--quant", "UD-Q4_K_XL", "--manifest", str(models_copy)], fake_opener(hub())
    )
    assert code == 0
    assert models_copy.read_text(encoding="utf-8") == before
    log = json.loads(cli.LOG.read_text(encoding="utf-8"))
    assert (log["action"], log["revision"]) == ("plan", SHA)
    assert log["entry"]["hosts"] == ["gpu-desktop"]  # the one host it fits with room
    assert {f["host"]: f["status"] for f in log["fits"]}["thin-laptop"] == add_model.NO_SERVE
    assert log["fetch"] == f"python scripts/fetch.py --id {entry().id} --go"
    out = capsys.readouterr().out
    assert "[[artifact]]" in out and "dry run" in out


def test_cli_write_role_and_queue(cli, models_copy) -> None:
    argv = [
        REPO,
        "--quant",
        "UD-Q4_K_XL",
        "--manifest",
        str(models_copy),
        "--role",
        "main",
        "--args=--temp 0.7 --top-k 20",
        "--write",
        "--queue",
    ]
    assert cli.main(argv, fake_opener(hub())) == 0
    m = manifest.load(models_copy, identity=manifest.EXAMPLE_PATH)
    art = m.artifact(entry().id)
    assert m.roles["main"].model == art.id and not art.optional
    assert art.args == ("--temp", "0.7", "--top-k", "20")
    queued = models_copy.parent / ".devkit-queue" / f"fetch-{art.id}.toml"
    assert "--go" in tomllib.loads(queued.read_text(encoding="utf-8"))["run"]


def test_cli_helpers(cli, models_copy, capsys) -> None:
    args = cli.build_parser().parse_args(
        [
            REPO,
            "--quant",
            "UD-Q4_K_XL",
            "--manifest",
            str(models_copy),
            "--args=--temp 0.6",
            "--gpu-layers",
            "all",
            "--n-cpu-moe",
            "3",
            "--chat-template",
            "chatml",
            "--ctx",
            "8192",
        ]
    )
    assert cli.run_settings(args) == add_model.RunSettings(
        8192, "all", 3, "chatml", ("--temp", "0.6")
    )
    data = tomllib.loads(models_copy.read_text(encoding="utf-8"))
    assert cli.role_host(data, "fallback") == "laptop"
    data["roles"]["ext"] = {"engine": "external", "host": "laptop"}
    with pytest.raises(AddModelError, match="external engine"):
        cli.role_host(data, "ext")
    fits = add_model.fit_table(data["hosts"], entry())
    assert cli.choose_hosts(args, data, fits) == ["gpu-desktop"]
    no_room = [replace(f, status=add_model.TIGHT) for f in fits]
    with pytest.raises(AddModelError, match="fits no host"):
        cli.choose_hosts(args, data, no_room)
    p = cli.plan(args, fake_opener(hub()))
    assert isinstance(p, cli.Plan) and p.sha == SHA and p.entry.run.ctx == 8192
    assert cli.apply(p, args) is None  # a dry run writes nothing
    cli.report(p, args, None)
    assert "dry run" in capsys.readouterr().out
    cli.write_log({"a": 1})
    assert json.loads(cli.LOG.read_text(encoding="utf-8")) == {"a": 1}


def test_cli_role_host_is_added(cli, models_copy) -> None:
    argv = [
        REPO,
        "--quant",
        "UD-Q4_K_XL",
        "--manifest",
        str(models_copy),
        "--host",
        "cpu-desktop",
        "--role",
        "main",
        "--write",
    ]
    assert cli.main(argv, fake_opener(hub())) == 0
    art = manifest.load(models_copy, identity=manifest.EXAMPLE_PATH).artifact(entry().id)
    assert art.hosts == ("cpu-desktop", "gpu-desktop")


@pytest.mark.parametrize(
    ("extra", "msg"),
    [
        (["--quant", "Q2_K", "--write"], "no GGUF matches"),
        (["--quant", "BF16", "--write"], "split GGUF"),
        (["--quant", "UD-Q4_K_XL", "--host", "nowhere", "--write"], "unknown host"),
        (["--quant", "UD-Q4_K_XL", "--role", "nope", "--write"], "no role"),
        (["--quant", "UD-Q4_K_XL", "--queue"], "--queue needs --write"),
        (
            ["--quant", "UD-Q4_K_XL", "--id", "qwen2.5-coder-7b", "--write"],
            "already has an artifact",
        ),
    ],
)
def test_cli_errors_go_to_the_log(cli, models_copy, extra: list[str], msg: str) -> None:
    before = models_copy.read_text(encoding="utf-8")
    code = cli.main([REPO, *extra, "--manifest", str(models_copy)], fake_opener(hub()))
    assert code == 2
    assert models_copy.read_text(encoding="utf-8") == before
    log = json.loads(cli.LOG.read_text(encoding="utf-8"))
    assert log["action"] == "error" and msg in log["error"]
