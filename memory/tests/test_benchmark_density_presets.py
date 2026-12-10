"""The packer twin presets: the LongMemEval presets ``llm-all-*`` and the LoCoMo presets ``*-score``.

No test starts a run, and no test makes a network call.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from tests import locomo_benchmark_support as support

support.require_folder()
run = support.load_script("bench_run")
profiles = support.load_script("bench_profile")

LME, LOCOMO = profiles.LONGMEMEVAL, profiles.LOCOMO
LME_README = " ".join((LME.folder / "README.md").read_text(encoding="utf-8").split())
SHARED_ENV = {"MEMORY_EMBEDDING_PROVIDER": "local", "MEMORY_RERANKER_PROVIDER": "none"}
TWINS = [
    (LME, "llm-all-score", "llm-all-density"),
    (LOCOMO, "d2v3-raw-score", "d2v3-raw"),
    (LOCOMO, "d2v3-llm-score", "d2v3-llm"),
]


def comment_of(profile: Any, name: str) -> str:
    text = (profile.folder / "config" / "presets" / f"{name}.toml").read_text(encoding="utf-8")
    return " ".join(re.findall(r"^# ?(.*)$", text, flags=re.MULTILINE))


@pytest.mark.parametrize(("profile", "score", "density"), TWINS)
def test_a_twin_pair_differs_in_the_packer_mode_only(
    profile: Any, score: str, density: str
) -> None:
    low, high = (run.load_preset(name, profile=profile) for name in (score, density))
    assert [("density" if a == "score" else a) for a in low.args] == list(high.args)
    assert low.args[low.args.index("--packer-mode") + 1] == "score"
    assert high.args[high.args.index("--packer-mode") + 1] == "density"
    assert (low.runner, low.from_preset, dict(low.env)) == (
        high.runner,
        high.from_preset,
        dict(high.env),
    )
    assert dict(low.env) == SHARED_ENV


@pytest.mark.parametrize("name", ["llm-all-score", "llm-all-density"])
def test_a_llm_all_preset_runs_every_question_with_the_product_render(name: str) -> None:
    packer = name.removeprefix("llm-all-")
    preset = run.load_preset(name, profile=LME)
    assert list(preset.args) == [
        "--consolidate", "--selection", "on", "--packer-mode", packer, "--render", "product",
    ]  # fmt: skip
    assert not {"--sample-per-type", "--seed", "--reader-prompt", "--from-run"} & set(preset.args)
    assert preset.mode == LME.presets[name] == "llm" and preset.from_preset is None
    assert name in LME.preset_names


@pytest.mark.parametrize("name", ["llm-all-score", "llm-all-density"])
def test_a_llm_all_preset_says_that_it_is_meant_for_10_shards(name: str) -> None:
    comment = comment_of(LME, name)
    assert "run_sharded.sh" in comment and "10 shards" in comment
    assert "--from-run SHARD --shard I/N" in comment


@pytest.mark.parametrize("name", ["d2v3-raw-score", "d2v3-llm-score"])
def test_a_locomo_score_twin_is_in_the_profile_with_the_mode_of_its_twin(name: str) -> None:
    twin = name.replace("-score", "")
    assert LOCOMO.presets[name] == LOCOMO.presets[twin] and name in LOCOMO.preset_names
    assert run.load_preset(name, profile=LOCOMO).mode == LOCOMO.presets[twin]


def test_the_density_presets_of_locomo_stay_as_they_were() -> None:
    for name in ("d2v3-raw", "d2v3-llm"):
        args = list(run.load_preset(name, profile=LOCOMO).args)
        assert args[args.index("--packer-mode") + 1] == "density"


def test_the_longmemeval_readme_lists_the_llm_all_presets_in_its_table_and_its_modes_marker() -> (
    None
):
    marker = re.search(
        r"<!-- results:begin modes benchmark=longmemeval presets=(\S+) -->", LME_README
    )
    assert marker and {"llm-all-score", "llm-all-density"} <= set(marker[1].split(","))
    assert "| `llm-all-score` | llm | on |" in LME_README
    assert "| `llm-all-density` | llm | on |" in LME_README
    assert "`source shards`" in LME_README and "`from_run_shards`" in LME_README


def test_the_locomo_readme_lists_the_score_twins_in_its_modes_marker() -> None:
    text = (LOCOMO.folder / "README.md").read_text(encoding="utf-8")
    marker = re.search(r"<!-- results:begin modes benchmark=locomo presets=(\S+) -->", text)
    assert marker and {"d2v3-raw-score", "d2v3-llm-score"} <= set(marker[1].split(","))


@pytest.mark.parametrize(
    ("profile", "name"),
    [
        (LOCOMO, "d2v3-raw"),
        (LOCOMO, "d2v3-raw-score"),
        (LOCOMO, "d2v3-llm"),
        (LOCOMO, "d2v3-llm-score"),
        (LME, "llm-all-score"),
        (LME, "llm-all-density"),
    ],
)
def test_the_mode_of_a_table_row_equals_the_mode_of_the_profile(profile: Any, name: str) -> None:
    assert support.load_script("tables").mode_of_preset(name) == profile.presets[name]
