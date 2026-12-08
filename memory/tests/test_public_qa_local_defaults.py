"""The four opt-in settings in the manifest of the public QA runner.

The keep floor, the row limit, the query excerpt and the exempt rows are off by default, also in
the local engine. A default run names none of them. A run that turns one on names its effective
value, from the flag or else from the environment.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_selection, qa_bench  # noqa: E402

from tests.settings_support import reset_settings_caches  # noqa: E402

OPT_IN_KEYS = {
    "injectionMaxRowChars",
    "injectionRowExcerpt",
    "injectionRowCapExemptRows",
    "selectionKeepFloor",
}
ENV_ON = {
    "MEMORY_INJECTION_MAX_ROW_CHARS": "500",
    "MEMORY_INJECTION_ROW_EXCERPT": "true",
    "MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS": "3",
    "MEMORY_SELECTION_KEEP_FLOOR": "30",
}
ENV_OFF = {
    "MEMORY_INJECTION_MAX_ROW_CHARS": "0",
    "MEMORY_INJECTION_ROW_EXCERPT": "false",
    "MEMORY_INJECTION_ROW_CAP_EXEMPT_ROWS": "0",
    "MEMORY_SELECTION_KEEP_FLOOR": "0",
}
ON_RECORD = {
    "injectionMaxRowChars": 500,
    "injectionRowExcerpt": True,
    "injectionRowCapExemptRows": 3,
    "selectionKeepFloor": 30,
}
RULE_RECORD = {"injectionMaxChars": 24000, "maxPerSession": 0, "fusionRrfK": 10}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ENV_ON:
        monkeypatch.delenv(name, raising=False)
    reset_settings_caches()
    yield
    reset_settings_caches()


def _manifest(*argv: str) -> dict[str, object]:
    return _qa_selection.manifest_settings(qa_bench._parser().parse_args(list(argv)))


@pytest.mark.parametrize("render", ["reader", "product"])
@pytest.mark.parametrize(
    "selection", [[], ["--selection", "on", "--packer-mode", "density"], ["--selection", "off"]]
)
def test_a_default_run_names_none_of_the_four_settings(render: str, selection: list[str]) -> None:
    settings = _manifest("--render", render, *selection)
    assert not OPT_IN_KEYS & settings.keys()
    assert RULE_RECORD.items() <= settings.items()


def test_a_default_product_run_keeps_the_manifest_settings_of_the_runs_before_the_four_existed() -> (
    None
):
    assert _manifest("--render", "product") == RULE_RECORD | {"render": "product"}
    gated = _manifest("--render", "product", "--selection", "on", "--packer-mode", "density")
    assert RULE_RECORD.items() <= gated.items()
    assert not OPT_IN_KEYS & gated.keys()


def test_the_environment_names_each_setting_with_its_effective_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in ENV_ON.items():
        monkeypatch.setenv(name, value)
    reset_settings_caches()
    settings = _manifest("--render", "product", "--selection", "on", "--packer-mode", "density")
    assert ON_RECORD.items() <= settings.items()


@pytest.mark.parametrize("name", list(ENV_ON))
def test_one_setting_in_the_environment_names_only_that_setting(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(name, ENV_ON[name])
    reset_settings_caches()
    settings = _manifest("--render", "product", "--selection", "on", "--packer-mode", "density")
    assert len(OPT_IN_KEYS & settings.keys()) == 1


def test_each_setting_is_left_out_when_its_environment_value_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in ENV_OFF.items():
        monkeypatch.setenv(name, value)
    reset_settings_caches()
    settings = _manifest("--render", "product", "--selection", "on", "--packer-mode", "density")
    assert not OPT_IN_KEYS & settings.keys()


def test_an_explicit_flag_beats_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in ENV_ON.items():
        monkeypatch.setenv(name, value)
    reset_settings_caches()
    settings = _manifest(
        "--render",
        "product",
        "--selection",
        "on",
        "--max-row-chars",
        "300",
        "--row-exempt-rows",
        "2",
        "--keep-floor",
        "60",
    )
    assert settings["injectionMaxRowChars"] == 300
    assert settings["injectionRowCapExemptRows"] == 2
    assert settings["selectionKeepFloor"] == 60


def test_the_flags_name_each_setting_without_any_environment_value() -> None:
    settings = _manifest(
        "--render",
        "product",
        "--selection",
        "on",
        "--max-row-chars",
        "500",
        "--row-excerpt",
        "--row-exempt-rows",
        "3",
        "--keep-floor",
        "30",
    )
    assert ON_RECORD.items() <= settings.items()
