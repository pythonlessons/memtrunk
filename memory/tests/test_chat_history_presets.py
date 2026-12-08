"""The chat-history presets state the settings that the committed runs of the profile recorded.

No test here starts a run. Each test parses a preset, hands its arguments to the argument parser of
``qa_bench`` and compares the manifest settings that this run would record with the settings in the
``manifest.json`` of the committed runs.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from memtrunk_benchmarks import _qa_selection, qa_bench
from tests import locomo_benchmark_support as support

support.require_folder()
run = support.load_script("bench_run")
profiles = support.load_script("bench_profile")

LME = profiles.LONGMEMEVAL
LOCOMO = profiles.LOCOMO
LME_RESULTS = LME.folder / "results"
LOCOMO_RESULTS = LOCOMO.folder / "results"
CHAT_KEYS = (
    "selectionKeepFloor",
    "injectionMaxRowChars",
    "injectionRowExcerpt",
    "injectionRowCapExemptRows",
)
OPT_IN_ENV = (
    "MEMORY_SELECTION_KEEP_FLOOR",
    "MEMORY_INJECTION_MAX_ROW_CHARS",
    "MEMORY_INJECTION_ROW_EXCERPT",
    "MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS",
)
PROFILE_ON = tuple(f"20261129-8f66d68-raw-product-gate-on{suffix}" for suffix in ("", "-2", "-3"))
PROFILE_OFF = tuple(f"20261129-8f66d68-raw-product-gate-off{suffix}" for suffix in ("", "-2", "-3"))
DEFAULT_ON = (
    "20261125-49e7431-raw-product-gate-on",
    "20261125-4c2758d-raw-product-gate-on",
    "20261128-e165596-raw-product-gate-on",
)
DEFAULT_OFF = (
    "20261125-49e7431-raw-product-gate-off",
    "20261128-e165596-raw-product-gate-off",
    "20261128-e165596-raw-product-gate-off-2",
)
LOCOMO_PROFILE = "20261128-b772bf6-d2v3-raw"
LOCOMO_DEFAULT = (
    "20261124-a986e17-d2v3-raw",
    "20261128-50365e2-d2v3-raw",
    "20261128-e165596-d2v3-raw",
)


def effective_settings(
    name: str, profile: Any, benchmark: str, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """The manifest settings that a run of the preset records, without starting a run."""
    for variable in OPT_IN_ENV:
        monkeypatch.delenv(variable, raising=False)
    preset = run.load_preset(name, profile=profile)
    for variable, value in preset.env.items():
        monkeypatch.setenv(variable, value)
    args = qa_bench._parser().parse_args(
        ["--benchmark", benchmark, "--dataset", "dataset.json", *preset.args]
    )
    args.artifact_sha256 = "recorded by the run"
    settings = _qa_selection.manifest_settings(args)
    if "selection" in settings:
        settings["selection"] = settings["selection"]["mode"]
    return settings


def recorded(results: Any, run_id: str) -> dict[str, Any]:
    settings = json.loads((results / run_id / "manifest.json").read_text(encoding="utf-8"))[
        "settings"
    ]
    if "selection" in settings:
        settings["selection"] = settings["selection"]["mode"]
    return settings


def comparable(settings: dict[str, Any]) -> dict[str, Any]:
    """The keys that a preset states. The other keys of a manifest do not come from the preset."""
    keys = {"selection", "render", "injectionMaxChars", "maxPerSession", "fusionRrfK", *CHAT_KEYS}
    return {key: value for key, value in settings.items() if key in keys}


@pytest.mark.parametrize(
    ("preset", "runs"),
    [
        ("raw-product-gate-on-chat", PROFILE_ON),
        ("raw-product-gate-off-chat", PROFILE_OFF),
        ("raw-product-gate-on", DEFAULT_ON),
        ("raw-product-gate-off", DEFAULT_OFF),
    ],
)
def test_a_longmemeval_preset_states_the_settings_of_its_committed_runs(
    preset: str, runs: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    wanted = effective_settings(preset, LME, "longmemeval", monkeypatch)
    assert all(comparable(recorded(LME_RESULTS, name)) == comparable(wanted) for name in runs)


def test_the_chat_profile_runs_record_the_four_settings_with_the_gate_on() -> None:
    settings = comparable(recorded(LME_RESULTS, PROFILE_ON[0]))
    assert [settings[key] for key in CHAT_KEYS] == [30, 500, True, 3]
    assert all(comparable(recorded(LME_RESULTS, name)) == settings for name in PROFILE_ON)


def test_the_chat_profile_runs_record_three_settings_and_no_floor_with_the_gate_off() -> None:
    settings = comparable(recorded(LME_RESULTS, PROFILE_OFF[0]))
    assert "selectionKeepFloor" not in settings and "selection" not in settings
    assert [settings[key] for key in CHAT_KEYS[1:]] == [500, True, 3]


def test_the_default_runs_record_none_of_the_four_settings() -> None:
    for name in (*DEFAULT_ON, *DEFAULT_OFF):
        assert not set(CHAT_KEYS) & set(recorded(LME_RESULTS, name))


def test_the_off_preset_never_passes_the_floor_and_differs_from_the_on_preset_in_the_gate() -> None:
    on = list(run.load_preset("raw-product-gate-on-chat", profile=LME).args)
    off = list(run.load_preset("raw-product-gate-off-chat", profile=LME).args)
    assert "--keep-floor" not in off
    floor, packer = on.index("--keep-floor"), on.index("--packer-mode")
    without_floor = [
        arg for i, arg in enumerate(on) if i not in {floor, floor + 1, packer, packer + 1}
    ]
    assert off == ["off" if arg == "on" else arg for arg in without_floor]
    assert "--packer-mode" not in off


def test_the_default_presets_set_none_of_the_four_options() -> None:
    options = ("--keep-floor", "--max-row-chars", "--row-excerpt", "--row-exempt-rows")
    for name in ("raw-product-gate-on", "raw-product-gate-off"):
        assert not set(options) & set(run.load_preset(name, profile=LME).args)
    assert "--keep-floor" not in run.load_preset("d2v3-raw", profile=LOCOMO).args


def test_the_locomo_chat_preset_states_the_floor_of_its_committed_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wanted = effective_settings("d2v3-raw-chat", LOCOMO, "locomo", monkeypatch)
    assert wanted["selectionKeepFloor"] == 30
    assert comparable(recorded(LOCOMO_RESULTS, LOCOMO_PROFILE)) == comparable(wanted)


def test_the_locomo_default_preset_states_the_settings_of_its_committed_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wanted = effective_settings("d2v3-raw", LOCOMO, "locomo", monkeypatch)
    assert "selectionKeepFloor" not in wanted
    assert all(
        comparable(recorded(LOCOMO_RESULTS, name)) == comparable(wanted) for name in LOCOMO_DEFAULT
    )


@pytest.mark.parametrize(
    ("folder", "name"),
    [
        (LME.folder, "raw-product-gate-on"),
        (LME.folder, "raw-product-gate-off"),
        (LOCOMO.folder, "d2v3-raw"),
    ],
)
def test_a_default_preset_says_that_it_runs_the_shipped_default(folder: Any, name: str) -> None:
    text = (folder / "config" / "presets" / f"{name}.toml").read_text(encoding="utf-8")
    comment = " ".join(re.findall(r"^# ?(.*)$", text, flags=re.MULTILINE))
    assert "runs the shipped default" in comment


@pytest.mark.parametrize(
    ("folder", "name"),
    [
        (LME.folder, "raw-product-gate-on-chat"),
        (LME.folder, "raw-product-gate-off-chat"),
        (LOCOMO.folder, "d2v3-raw-chat"),
    ],
)
def test_a_chat_preset_says_that_it_is_opt_in_and_not_the_product_default(
    folder: Any, name: str
) -> None:
    text = (folder / "config" / "presets" / f"{name}.toml").read_text(encoding="utf-8")
    comment = " ".join(re.findall(r"^# ?(.*)$", text, flags=re.MULTILINE))
    assert "opt-in" in comment and "not the product default" in comment


@pytest.mark.parametrize(
    ("name", "profile", "benchmark", "mode"),
    [
        ("raw-product-gate-on", LME, "longmemeval", "density"),
        ("raw-product-gate-on-density", LME, "longmemeval", "density"),
        ("raw-product-gate-on-score", LME, "longmemeval", "score"),
        ("raw-product-gate-on-chat", LME, "longmemeval", "density"),
        ("d2v3-raw", LOCOMO, "locomo", "density"),
    ],
)
def test_a_preset_with_the_gate_on_records_its_packer_mode(
    name: str, profile: Any, benchmark: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert effective_settings(name, profile, benchmark, monkeypatch)["packerMode"] == mode


def test_a_preset_with_the_gate_off_records_no_packer_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("raw-product-gate-off", "raw-product-gate-off-chat"):
        assert "packerMode" not in effective_settings(name, LME, "longmemeval", monkeypatch)


def test_the_two_packer_presets_differ_in_the_packer_mode_only() -> None:
    score = run.load_preset("raw-product-gate-on-score", profile=LME)
    density = run.load_preset("raw-product-gate-on-density", profile=LME)
    assert [("density" if a == "score" else a) for a in score.args] == list(density.args)
    assert (score.runner, score.from_preset, score.only_gate_differs, dict(score.env)) == (
        density.runner,
        density.from_preset,
        density.only_gate_differs,
        dict(density.env),
    )
    assert (score.from_preset, score.only_gate_differs) == ("raw", False)


def test_every_preset_with_the_gate_on_names_its_packer_mode() -> None:
    for profile in (LME, LOCOMO):
        for path in sorted((profile.folder / "config" / "presets").glob("*.toml")):
            args = list(run.load_preset(path.stem, profile=profile).args)
            gate_on = (
                "on" in args[args.index("--selection") + 1 :][:1]
                if "--selection" in args
                else False
            )
            grid_on = "--grid-selector" in args and "on" in args[args.index("--grid-selector") + 1]
            assert ("--packer-mode" in args) == (gate_on or grid_on), path.name
