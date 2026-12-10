"""The presets, the LLM config and the documented command lines of the LoCoMo benchmark folder."""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

import pytest
from tests import locomo_benchmark_support as support

support.require_folder()
run = support.load_script("bench_run")

README = support.LOCOMO / "README.md"
PRESET_NAMES = (
    "d2v3-llm",
    "d2v3-llm-score",
    "d2v3-raw",
    "d2v3-raw-score",
    "d2v3-raw-chat",
    "raw-stronger",
    "d2",
    "a10",
    "grid",
)
EXAMPLE = support.LOCOMO / "config" / "llms.example.toml"
BLOCK = re.compile(r"<!-- preset:(?P<name>[\w-]+) -->\s*```bash\n(?P<body>.*?)```", re.DOTALL)


def documented_commands() -> dict[str, str]:
    commands = {}
    for match in BLOCK.finditer(README.read_text(encoding="utf-8")):
        body = match["body"].replace("\\\n", " ")
        commands[match["name"]] = " ".join(body.split())
    return commands


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_the_generated_command_equals_the_documented_one(name: str) -> None:
    documented = documented_commands()
    assert name in documented, f"the README has no preset block for {name}"
    assert run.render_command(run.load_preset(name)) == documented[name]


def test_the_readme_documents_no_preset_that_does_not_exist() -> None:
    assert set(documented_commands()) == set(PRESET_NAMES)
    assert {p.stem for p in run.PRESETS.glob("*.toml")} == set(PRESET_NAMES)


def test_the_headline_preset_uses_the_shipped_local_defaults() -> None:
    preset = run.load_preset("d2v3-llm")
    args = list(preset.args)
    assert args == [
        "--consolidate",
        "--speakers",
        "name",
        "--selection",
        "on",
        "--packer-mode",
        "density",
        "--reader-prompt",
        "v3",
    ]
    assert not {"--k", "--max-chars"} & set(args)
    assert not {
        "MEMORY_MAX_PER_SESSION",
        "MEMORY_FUSION_RRF_K",
        "MEMORY_INJECTION_MAX_CHARS",
    } & set(preset.env)
    assert dict(preset.env) == {
        "MEMORY_EMBEDDING_PROVIDER": "local",
        "MEMORY_RERANKER_PROVIDER": "none",
    }


def test_the_older_rows_keep_their_settings() -> None:
    d2, a10, grid = (run.load_preset(name) for name in ("d2", "a10", "grid"))
    assert d2.args[-2:] == ("--reader-prompt", "v2") and "--selection" in d2.args
    assert "--selection" not in a10.args and a10.args[a10.args.index("--k") + 1] == "50"
    assert (a10.env["MEMORY_MAX_PER_SESSION"], a10.env["MEMORY_FUSION_RRF_K"]) == ("0", "60")
    assert grid.runner == "grid" and "--grid" in grid.args and "--max-chars" in grid.args
    assert (grid.env["MEMORY_MAX_PER_SESSION"], grid.env["MEMORY_FUSION_RRF_K"]) == ("3", "60")


def test_a_preset_cannot_set_an_option_that_run_sh_owns(tmp_path: Path) -> None:
    (tmp_path / "bad.toml").write_text(
        'name = "bad"\nrunner = "run_qa"\nargs = ["--out", "x", "--yes"]\n', encoding="utf-8"
    )
    with pytest.raises(run.ConfigError, match="--out"):
        run.load_preset("bad", tmp_path)


def test_an_unknown_preset_names_the_known_ones() -> None:
    with pytest.raises(run.ConfigError, match="d2v3"):
        run.load_preset("nope")


def test_smoke_drops_the_gate_option_and_its_packer_mode_only() -> None:
    assert run.smoke_args(run.load_preset("d2v3-llm").args) == [
        "--consolidate", "--speakers", "name", "--reader-prompt", "v3",
    ]  # fmt: skip


def write_config(tmp_path: Path, text: str, *, mode: int = 0o600) -> Path:
    key = tmp_path / "reader.key"
    key.write_text("not-a-real-key\n", encoding="utf-8")
    key.chmod(mode)
    path = tmp_path / "llms.toml"
    path.write_text(text.replace("KEYFILE", str(key)), encoding="utf-8")
    return path


GOOD = """\
[reader]
protocol = "anthropic"
base_url = "https://llm.example.com/v1"
key_file = "KEYFILE"
model = "reader-model"
auth_style = "bearer"
max_tokens = 4096
effort = "medium"
price_in = 1.0
price_out = 5.0

[judge]
model = "judge-model"
max_tokens = 2048
price_in = 0.5
price_out = 2.5
"""


def test_the_toml_fields_map_to_the_runner_variables(tmp_path: Path) -> None:
    config, warnings = run.load_config(write_config(tmp_path, GOOD), run.load_preset("d2v3-llm"))
    assert warnings == []
    assert config.env() == {
        "MEMTRUNK_QA_PROTOCOL": "anthropic",
        "MEMTRUNK_QA_BASE_URL": "https://llm.example.com/v1",
        "MEMTRUNK_QA_API_KEY_FILE": str(tmp_path / "reader.key"),
        "MEMTRUNK_QA_READER_MODEL": "reader-model",
        "MEMTRUNK_QA_AUTH_STYLE": "bearer",
        "MEMTRUNK_QA_READER_MAX_TOKENS": "4096",
        "MEMTRUNK_QA_JUDGE_MODEL": "judge-model",
        "MEMTRUNK_QA_JUDGE_MAX_TOKENS": "2048",
    }
    assert config.effort_args() == ["--reader-effort", "medium"]
    assert config.price_args() == [
        "--price-in", "reader=1.0", "--price-out", "reader=5.0",
        "--price-in", "judge=0.5", "--price-out", "judge=2.5",
        "--price-in", "summarizer=1.0", "--price-out", "summarizer=5.0",
    ]  # fmt: skip
    assert config.prices() == ["reader=1.0,5.0", "judge=0.5,2.5", "summarizer=1.0,5.0"]
    assert config.hosts() == []


def test_the_private_host_is_listed_for_the_export(tmp_path: Path) -> None:
    text = GOOD.replace("llm.example.com", "gateway.private-host.test")
    config, _ = run.load_config(write_config(tmp_path, text), run.load_preset("d2v3-llm"))
    assert config.hosts() == ["gateway.private-host.test"]


def test_a_judge_on_another_host_gets_its_own_variables(tmp_path: Path) -> None:
    other = tmp_path / "judge.key"
    other.write_text("k\n", encoding="utf-8")
    other.chmod(0o600)
    text = GOOD.replace(
        'model = "judge-model"',
        f'model = "judge-model"\nbase_url = "https://judge.example.com/v1"\nkey_file = "{other}"\nprotocol = "openai"',
    )
    config, _ = run.load_config(write_config(tmp_path, text), run.load_preset("d2v3-llm"))
    env = config.env()
    assert env["MEMTRUNK_QA_JUDGE_BASE_URL"] == "https://judge.example.com/v1"
    assert env["MEMTRUNK_QA_JUDGE_API_KEY_FILE"] == str(other)
    assert env["MEMTRUNK_QA_JUDGE_PROTOCOL"] == "openai"
    assert "MEMTRUNK_QA_JUDGE_AUTH_STYLE" not in env


def test_the_example_config_is_valid(tmp_path: Path) -> None:
    key = tmp_path / "reader.key"
    key.write_text("k\n", encoding="utf-8")
    key.chmod(0o600)
    text = EXAMPLE.read_text(encoding="utf-8").replace("~/.config/memtrunk/reader.key", str(key))
    path = tmp_path / "llms.toml"
    path.write_text(text, encoding="utf-8")
    config, warnings = run.load_config(path, run.load_preset("d2v3-llm"))
    assert warnings == []
    assert config.env()["MEMTRUNK_QA_READER_MODEL"] == "claude-haiku-5-5"
    assert config.env()["MEMTRUNK_QA_READER_MAX_TOKENS"] == "4096"


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (lambda t: t.replace('model = "reader-model"', 'model = ""'), "[reader] model is missing"),
        (lambda t: t.replace('model = "judge-model"', ""), "[judge] model is missing"),
        (
            lambda t: t.replace('key_file = "KEYFILE"', 'key_file = "/nonexistent/key"'),
            "does not exist",
        ),
        (lambda t: t.replace('key_file = "KEYFILE"', ""), "[reader] key_file is missing"),
        (
            lambda t: t.replace('protocol = "anthropic"', 'protocol = "ftp"'),
            "protocol must be one of",
        ),
        (lambda t: t.replace('protocol = "anthropic"', 'protocol = "openai"'), "must be anthropic"),
        (lambda t: t.replace('effort = "medium"', 'effort = "extreme"'), "effort must be one of"),
        (lambda t: t.replace("max_tokens = 4096", "max_tokens = 0"), "max_tokens"),
        (lambda t: t.replace("price_out = 5.0", ""), "price_in and price_out together"),
        (
            lambda t: t.replace("https://llm.example.com/v1", "llm.example.com"),
            "base_url must start with",
        ),
        (lambda t: t + "\n[extra]\nx = 1\n", "unknown table [extra]"),
        (
            lambda t: t.replace("max_tokens = 2048", "max_tokenz = 2048"),
            "unknown field 'max_tokenz'",
        ),
        (
            lambda t: (
                t
                + '\n[summarizer]\nprotocol = "anthropic"\nbase_url = "https://x.example.com/v1"\nkey_file = "KEYFILE"\nmodel = "other"\n'
            ),
            "[summarizer] model must equal",
        ),
        (
            lambda t: t.replace(
                'model = "judge-model"',
                'model = "judge-model"\nbase_url = "https://j.example.com/v1"',
            ),
            "[judge] key_file is required",
        ),
    ],
)
def test_config_problems_are_named(tmp_path: Path, edit, expected: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(run.ConfigError) as caught:
        run.load_config(write_config(tmp_path, edit(GOOD)), run.load_preset("d2v3-llm"))
    assert any(expected in problem for problem in caught.value.problems), caught.value.problems


def test_all_problems_come_back_together(tmp_path: Path) -> None:
    text = GOOD.replace('model = "reader-model"', 'model = ""').replace('model = "judge-model"', "")
    with pytest.raises(run.ConfigError) as caught:
        run.load_config(write_config(tmp_path, text), run.load_preset("d2v3-llm"))
    assert len(caught.value.problems) >= 2


def test_a_missing_config_file_is_named(tmp_path: Path) -> None:
    with pytest.raises(run.ConfigError, match="cannot read the config"):
        run.load_config(tmp_path / "none.toml", run.load_preset("d2v3-llm"))


def test_a_key_file_with_a_wide_mode_is_refused_and_names_the_fix(tmp_path: Path) -> None:
    config = write_config(tmp_path, GOOD, mode=0o644)
    with pytest.raises(run.ConfigError) as caught:
        run.load_config(config, run.load_preset("d2v3-llm"))
    assert "chmod 600" in caught.value.problems[0]
    assert shlex.quote(str(tmp_path / "reader.key")) in caught.value.problems[0]
    _, warnings = run.load_config(config, run.load_preset("d2v3-llm"), allow_loose_key=True)
    assert warnings and "chmod 600" in warnings[0]


def test_a_tighter_mode_gives_no_warning(tmp_path: Path) -> None:
    _, warnings = run.load_config(
        write_config(tmp_path, GOOD, mode=0o400), run.load_preset("d2v3-llm")
    )
    assert warnings == []


def test_the_stronger_preset_copies_the_d2v3_raw_corpus_and_asks_for_the_model_difference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def record(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        calls.append(list(command))
        return subprocess.CompletedProcess(command, 0, stdout="copied", stderr="")

    monkeypatch.setattr(run.subprocess, "run", record)
    arm = run.load_preset("raw-stronger")
    assert (arm.from_preset, arm.only_gate_differs, arm.allow_model_difference) == (
        "d2v3-raw", False, True,
    )  # fmt: skip
    assert arm.mode == "raw" and not arm.consolidates
    assert arm.args == run.load_preset("d2v3-raw").args
    assert not any("model" in key.lower() for key in arm.env)
    run.copy_corpus(
        tmp_path / "t", tmp_path / "s", arm, None, Path("d.json"), run.Console(), smoke=False
    )
    (command,) = calls
    assert command[command.index("--from-run") + 1] == str(tmp_path / "s")
    assert command[command.index("--reader-prompt") + 1] == "v3"
    assert "--allow-model-difference" in command and "--only-gate-differs" not in command


def test_the_other_locomo_presets_never_ask_for_the_model_difference() -> None:
    names = {p.stem for p in run.PRESETS.glob("*.toml")} - {"raw-stronger"}
    assert not any(run.load_preset(name).allow_model_difference for name in names)
