"""The numbers of the LoCoMo packer comparison follow from the committed rows."""

from __future__ import annotations

import json
import math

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
        "rows": "The mean is {d:.1f} rows for each question, against {s:.1f} for the score packer.",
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
