"""The numbers of the LoCoMo packer comparison follow from the committed rows."""

from __future__ import annotations

import hashlib
import json
import math
import tomllib

import pytest

from tests import locomo_benchmark_support as support

support.require_folder()

RESULTS = support.LOCOMO / "results"
README = (support.LOCOMO / "README.md").read_text(encoding="utf-8")
PREFIX = "20261210-f27d66f-d2v3-"
WORDS = {46: "Forty-six", 18: "Eighteen", 9: "Nine"}


def _runs(preset: str) -> list[dict[str, dict]]:
    names = [f"{PREFIX}{preset}{suffix}" for suffix in ("", "-2", "-3")]
    return [
        {
            r["id"]: r
            for r in map(json.loads, (RESULTS / n / "questions.jsonl").read_text().splitlines())
        }
        for n in names
    ]


def _sign_p(left: int, right: int) -> float:
    total = left + right
    tail = sum(math.comb(total, i) for i in range(min(left, right) + 1))
    return min(1.0, 2 * tail / 2**total) if total else 1.0


def _p_matches(p: float, text: str) -> bool:
    if text.startswith("below "):
        return p < float(text.removeprefix("below "))
    return abs(p - float(text)) <= 0.5 * 10 ** -len(text.split(".")[1])


def _section() -> str:
    start = README.index("### Packer comparison: score order and density order\n")
    return " ".join(README[start : README.index("\n## ", start)].split())


MODES = {
    "raw": {
        "score": "raw-score",
        "density": "raw",
        "run_p": ["0.0002", "below 0.0001", "0.0009"],
        "majority_p": "below 0.0001",
        "sign_p": "below 0.0001",
        "stable_p": "0.0006",
        "rows": "The mean over the three runs is {d:.1f} rows for each question, against {s:.1f} for the score packer.",
        "block": "The mean block has {d:,} characters for the density packer and {s:,} for the score packer.",
        "mean": "The mean is {c:,.1f}, or {a:.2f} percent",
    },
    "llm": {
        "score": "llm-score",
        "density": "llm",
        "run_p": ["0.38", "0.92", "0.68"],
        "majority_p": "0.59",
        "sign_p": "0.87",
        "stable_p": "0.12",
        "rows": "The density packer delivers {d:.1f} rows for each question on average, and the score packer delivers {s:.1f}.",
        "block": "The mean block has {d:,} characters for the density packer and {s:,} for the score packer.",
        "mean": "The mean is {c:,.1f}, or {a:.2f} percent",
    },
}


@pytest.mark.parametrize("mode", sorted(MODES))
def test_the_numbers_of_the_locomo_packer_section_follow_from_the_committed_rows(mode: str) -> None:
    spec = MODES[mode]
    section = _section()
    arms = {"score": _runs(spec["score"]), "density": _runs(spec["density"])}
    ids = sorted(arms["score"][0])
    assert len(ids) == 1540

    for arm, runs in arms.items():
        counts = [sum(r["correct"] for r in run.values()) for run in runs]
        listed = (
            f"{counts[0]:,}, {counts[1]:,} and {counts[2]:,} of 1,540 correct"
            if arm == "score"
            else (f"{counts[0]:,}, {counts[1]:,} and {counts[2]:,} correct")
        )
        assert f"The {arm} packer has {listed}." in section
        mean = sum(counts) / 3
        assert spec["mean"].format(c=mean, a=100 * mean / 1540) in section

    for n in range(3):
        score, density = arms["score"][n], arms["density"][n]
        gained = sum(density[i]["correct"] and not score[i]["correct"] for i in ids)
        lost = sum(score[i]["correct"] and not density[i]["correct"] for i in ids)
        p_text = spec["run_p"][n]
        assert _p_matches(_sign_p(gained, lost), p_text)
        text = (
            f"In run 1 the counts are {gained} gained and {lost} lost, with p {p_text}."
            if n == 0
            else f"They are {gained} and {lost} in run {n + 1}, with p {p_text}."
        )
        assert text in section

    votes = {
        arm: [sum(run[i]["correct"] for run in runs) for i in ids] for arm, runs in arms.items()
    }
    score_votes, density_votes = votes["score"], votes["density"]
    majority = {arm: [v >= 2 for v in vs] for arm, vs in votes.items()}
    only_score = sum(
        a and not b for a, b in zip(majority["score"], majority["density"], strict=True)
    )
    only_density = sum(
        b and not a for a, b in zip(majority["score"], majority["density"], strict=True)
    )
    assert _p_matches(_sign_p(only_score, only_density), spec["majority_p"])
    assert (
        f"The majority has {sum(majority['score']):,} correct for the score packer "
        f"and {sum(majority['density']):,} for the density packer."
    ) in section
    assert (
        f"The density packer alone answers {only_density} questions "
        f"and the score packer alone answers {only_score}."
    ) in section
    assert f"The exact sign test gives p {spec['majority_p']}." in section

    higher_score = sum(s > d for s, d in zip(score_votes, density_votes, strict=True))
    higher_density = sum(d > s for s, d in zip(score_votes, density_votes, strict=True))
    assert _p_matches(_sign_p(higher_score, higher_density), spec["sign_p"])
    assert (
        f"The sign test on the number of correct runs of each question gives p {spec['sign_p']}."
    ) in section
    assert (
        f"The score packer is higher on {higher_score} questions, the density packer on "
        f"{higher_density}, and {1540 - higher_score - higher_density:,} are equal."
    ) in section

    score_stable = sum(s == 3 and d == 0 for s, d in zip(score_votes, density_votes, strict=True))
    density_stable = sum(d == 3 and s == 0 for s, d in zip(score_votes, density_votes, strict=True))
    assert _p_matches(_sign_p(score_stable, density_stable), spec["stable_p"])
    assert (
        f"{WORDS[score_stable]} questions are correct in all three score runs and wrong in all "
        f"three density runs. {WORDS[density_stable]} questions go the other way. "
        f"An exact sign test on these two counts gives p {spec['stable_p']}."
    ) in section

    flat = {arm: [r for run in runs for r in run.values()] for arm, runs in arms.items()}
    rows = {arm: sum(r["delivered"] for r in rs) / len(rs) for arm, rs in flat.items()}
    assert spec["rows"].format(d=rows["density"], s=rows["score"]) in section
    chars = {
        arm: round(sum(r["formatted_chars"] for r in rs) / len(rs)) for arm, rs in flat.items()
    }
    assert spec["block"].format(d=chars["density"], s=chars["score"]) in section
    same = [
        sum(set(a[i]["delivered_ids"] or []) == set(b[i]["delivered_ids"] or []) for i in ids)
        for a, b in zip(arms["score"], arms["density"], strict=True)
    ]
    assert (
        f"deliver the same rows in {same[0]}, {same[1]} and {same[2]} of 1,540 questions" in section
    )


BENCHMARKS_README = (support.REPOSITORY / "benchmarks" / "README.md").read_text(encoding="utf-8")
LME_README = (support.REPOSITORY / "benchmarks" / "longmemeval" / "README.md").read_text(
    encoding="utf-8"
)


def _flat(text: str) -> str:
    return " ".join(text.split())


def _wilson(correct: float, total: int) -> tuple[float, float]:
    z = 1.959964
    p = correct / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return 100 * (centre - half), 100 * (centre + half)


@pytest.mark.parametrize(
    ("mode", "score_phrase", "density_phrase"),
    [
        (
            "raw",
            "The Wilson 95 percent interval of the mean at 1,540 questions is {lo:.1f} to {hi:.1f} percent.",
            "with the interval {lo:.1f} to {hi:.1f} percent.",
        ),
        (
            "llm",
            "with the Wilson 95 percent interval {lo:.1f} to {hi:.1f} percent.",
            "with the interval {lo:.1f} to {hi:.1f} percent.",
        ),
    ],
)
def test_the_wilson_intervals_and_the_means_of_the_locomo_section_follow_from_the_rows(
    mode, score_phrase, density_phrase
) -> None:
    section = _section()
    spec = MODES[mode]
    for arm, phrase in (("score", score_phrase), ("density", density_phrase)):
        counts = [sum(r["correct"] for r in run.values()) for run in _runs(spec[arm])]
        low, high = _wilson(sum(counts) / 3, 1540)
        assert phrase.format(lo=low, hi=high) in section


def test_the_categories_are_lower_for_density_in_the_raw_mode_as_the_section_says() -> None:
    section = _section()
    score, density = _runs("raw-score"), _runs("raw")
    sizes: dict[str, int] = {}
    means: dict[str, list[float]] = {}
    for category in sorted({r["category"] for r in score[0].values()}):
        sizes[category] = sum(r["category"] == category for r in score[0].values())
        means[category] = [
            sum(r["correct"] for run in runs for r in run.values() if r["category"] == category) / 3
            for runs in (score, density)
        ]
    assert all(density_mean < score_mean for score_mean, density_mean in means.values())
    assert "The density packer is lower in all four categories." in section
    single = means["single-hop"] if "single-hop" in means else None
    assert (
        single is not None
        and f"{single[1]:.1f} against {single[0]:.1f} in single-hop ({sizes['single-hop']})"
        in section
    )


def test_the_lead_paragraph_and_the_intro_state_the_density_mean_and_the_scores_of_the_older_runs() -> (
    None
):
    density = _runs("raw")
    mean = sum(sum(r["correct"] for r in run.values()) for run in density) / 3
    flat = _flat(README)
    assert f"the density packer scores {100 * mean / 1540:.2f} percent (mean of three runs)" in flat
    assert "The paired p values of the three runs are 0.0002, below 0.0001 and 0.0009" in flat
    older = [
        json.loads((RESULTS / name / "metrics.json").read_text())["scores"]["overall"]["correct"]
        for name in (
            "20261124-a986e17-d2v3-raw",
            "20261128-50365e2-d2v3-raw",
            "20261128-e165596-d2v3-raw",
        )
    ]
    assert older == [1244, 1248, 1255]
    assert (
        "The score packer was the shipped default before memtrunk-memory 0.28.0. "
        "It scores 81.1 percent in raw mode (1,244, 1,248 and 1,255 of 1,540 correct in the older runs)."
    ) in flat


def test_the_old_rows_of_the_mode_table_carry_the_score_order_note() -> None:
    flat = _flat(README)
    assert (
        "The rows `d2v3-raw` and `d2v3-llm` show runs from before memtrunk-memory 0.28.0. Those runs packed in score order."
        in flat
    )
    assert "The presets of these names now use the density packer." in flat
    assert "77.66 percent in raw mode and 84.61 percent in consolidated mode." in flat
    assert "say the same until a run of that preset is committed" not in flat


def test_the_category_note_counts_the_scopes_of_the_tables() -> None:
    for folder, readme, words in (
        ("locomo", README, "seven"),
        ("longmemeval", LME_README, "eight"),
    ):
        history = tomllib.loads(
            (support.REPOSITORY / "benchmarks" / folder / "results" / "history.toml").read_text()
        )
        paired = [
            t
            for t in history["table"]
            if t["id"].startswith("packer-") and t["kind"] == "pairscopes"
        ]
        assert paired
        assert {len(t["scopes"]) for t in paired} == {{"seven": 7, "eight": 8}[words]}
        note = f"The tables give an uncorrected p for each of the {words} scopes of each run. We did not correct for that."
        assert _flat(readme).count(note) == 2
        assert "We made no test for a category" not in readme


def test_the_post_hoc_sentences_and_the_cross_corpus_text_are_in_place() -> None:
    section = _section()
    assert "We added two analyses after we saw the counts." in section
    assert "They are not planned tests." in section
    assert section.count("This is a post hoc analysis.") == 2
    flat = _flat(BENCHMARKS_README)
    assert (
        "No majority-of-three test shows that the density packer improves accuracy. "
        "One of the six LongMemEval per-run tests has p 0.034 in favor of the density packer (500 questions)."
    ) in flat
    assert (
        "One result shows that the density packer lowers accuracy. It is LoCoMo in raw mode."
        in flat
    )
    assert (
        "It is not significant at the 0.05 level in the majority test. One per-run test has p 0.034."
        in flat
    )


CHANGELOG = (support.REPOSITORY / "CHANGELOG.md").read_text(encoding="utf-8")
HASHES = {"raw": ("27d23d9", "ae7dca3"), "llm": ("7fac0c1", "08f2440")}


def _manifest(name: str) -> dict:
    return json.loads((RESULTS / name / "manifest.json").read_text())


def test_the_hash_pairs_and_the_batches_follow_from_the_committed_manifests() -> None:
    section = _section()
    batches: dict[str, dict[str, str]] = {}
    for mode, source_name in (("raw", "raw-score"), ("llm", "llm-score")):
        source = RESULTS / f"{PREFIX}{source_name}" / "manifest.json"
        committed = hashlib.sha256(source.read_bytes()).hexdigest()
        recorded, expected = HASHES[mode]
        assert committed.startswith(expected)
        for preset in (source_name, "raw" if mode == "raw" else "llm"):
            for suffix in ("", "-2", "-3"):
                manifest = _manifest(f"{PREFIX}{preset}{suffix}")
                started = manifest["timing"]["started_at"]
                batches.setdefault(mode, {})[f"{preset}{suffix}"] = started[11:13]
                if (preset, suffix) == (source_name, ""):
                    continue
                assert manifest["from_run"]["runId"] == {"raw": "raw-s1", "llm": "cons-s1"}[mode]
                assert manifest["from_run"]["manifestSha256"].startswith(recorded)
        assert manifest["judge"]["max_tokens"] == 1024
        assert manifest["reader"]["max_tokens"] == 4096
    assert (
        "`raw-s1` is `20261210-f27d66f-d2v3-raw-score`, and `cons-s1` is `20261210-f27d66f-d2v3-llm-score`."
    ) in section
    assert (
        "(`27d23d9` and `7fac0c1`) does not match the committed manifest (`ae7dca3` and `08f2440`)"
        in section
    )
    assert "The manifests record a judge limit of 1,024 tokens. Keep that value." in section
    raw, llm = batches["raw"], batches["llm"]
    assert raw["raw-score-2"] == raw["raw-2"] == "17" and raw["raw-score-3"] == raw["raw-3"] == "18"
    assert llm["llm-score-2"] == "17" and llm["llm-2"] == "18"
    assert {raw["raw-score"], llm["llm-score"]} == {"14"}
    assert (
        "In the raw mode, the two runs with number 2 ran in the first batch. "
        "The two runs with number 3 ran in the second batch. "
        "In the llm mode, the two runs with number 2 ran in different batches."
    ) in section
    assert "The two build runs started at 14:55 UTC." in section


def test_the_changelog_the_preset_comments_and_the_score_order_notes_are_in_place() -> None:
    assert (
        "On LoCoMo in raw mode the density packer scores significantly lower "
        "(majority of three runs, p below 0.0001, 1,540 questions). "
        "The other three sets show no difference at the 0.05 level in the majority test. "
        "See the LoCoMo README."
    ) in _flat(CHANGELOG)
    assert "does not show a gain" not in CHANGELOG
    presets = support.LOCOMO / "config" / "presets"
    for name, percent in (("d2v3-raw", "80.78"), ("d2v3-llm", "84.48")):
        lines = (presets / f"{name}.toml").read_text().splitlines()
        assert (
            lines[0]
            == f"# The published number of this row ({percent} percent) comes from a run in score order."
        )
        assert lines[1].startswith("# The headline row in ")
    flat = _flat(README)
    for note in (
        "The historical D2 run packed in score order. The preset now uses the density packer.",
        "The historical grid runs packed in score order. The preset now uses the density packer.",
        "The runs of the profile packed in score order. The preset now uses the density packer.",
        "The run `raw-stronger` and its source packed in score order. The preset now uses the density packer.",
    ):
        assert note in flat
    assert "On the same store the score packer scores 80.71 percent (mean of three runs)." in flat
    assert "In consolidated mode the difference is not significant (p 0.59)." in flat
    score = _runs("raw-score")
    assert (
        f"{100 * sum(sum(r['correct'] for r in run.values()) for run in score) / 3 / 1540:.2f}"
        == "80.71"
    )
    assert '"--packer-mode", "density"' in (presets / "grid.toml").read_text()
