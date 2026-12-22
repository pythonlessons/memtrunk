"""The refusal of ``--reuse auto``: its text and its exemptions, on fabricated stores.

No run starts and no test opens a database or reaches the network. A store is a run directory
with a manifest, ingest rows and an empty ``benchmark.db``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_catalog, _qa_reuse_run  # noqa: E402
from memtrunk_memory.hooks_cli import consolidation_switches  # noqa: E402
from tests.test_public_qa_catalog import change, edit_source, make_run, manifest  # noqa: E402

Usd = Callable[[Any], "list[float] | None"]


def timed(run: Path, seconds: float | None, calls: int = 0) -> None:
    """Record the ingest time and the summarizer calls of each row. None leaves the time out."""
    path = run / "ingest.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["summarizer_calls"] = calls
        if seconds is None:
            row.pop("ingestWallS", None)
        else:
            row["ingestWallS"] = seconds
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")


def priced(per_case: float) -> Usd:
    return lambda cases: [per_case * len(cases)] * 2


def refusal(
    root: Path,
    request_manifest: dict[str, Any],
    cases: list[str],
    *,
    mode: str = "auto",
    usd: Usd | None = None,
) -> list[str]:
    usd = usd or priced(0.5)
    view = _qa_reuse_run.consult(_qa_catalog.scan(root), request_manifest, cases, root, usd)
    return _qa_reuse_run.refusal_lines(view, mode, usd)


def stale(
    tmp_path: Path, count: int = 4, *, seconds: float | None = 3600.0, calls: int = 5
) -> Path:
    """A store that holds *count* cases and differs from every request by its captions setting."""
    root = tmp_path / "stores"
    make_run(root / "held", [f"c{n}" for n in range(1, count + 1)])
    edit_source(root / "held", lambda body: body["settings"].update(captions=True))
    timed(root / "held", seconds, calls)
    return root


def case_ids(count: int) -> list[str]:
    return [f"c{n}" for n in range(1, count + 1)]


def test_the_refusal_names_the_store_and_each_reason_in_plain_words(tmp_path: Path) -> None:
    root = tmp_path / "stores"
    make_run(root / "held", case_ids(4))
    timed(root / "held", 3600.0, 5)
    request_manifest = change("memory.consolidation_switches.memoryKnownFactsEnabled", False)
    request_manifest["memory"]["summarizer"]["model"] = "other"

    lines = refusal(root, request_manifest, case_ids(4))

    text = "\n".join(lines)
    assert lines[0] == lines[-1] == _qa_reuse_run.BANNER
    assert (
        "REFUSED: --reuse auto does not build cases that a finished store of this dataset holds."
        in lines
    )
    assert "  Store held holds 4 cases of these." in text
    assert "Known facts: on in the store, off in the request." in text
    assert "Summarizer model: haiku in the store, other in the request." in text
    assert (
        "A fresh build would repeat 4 cases that these stores already hold: c1, c2, c3, c4."
        in lines
    )
    assert "The stores would repay about 20 summarizer calls, USD 2.00, 4.0 ingest hours." in lines
    assert (
        "  Change the request to match a store. These settings differ: summarizer model, "
        "known facts."
    ) in lines
    assert (
        "  --reuse never: build every case fresh on purpose. This pays for these cases again."
        in lines
    )
    assert not any("--reuse partial" in line for line in lines)
    assert not any("cases load from" in line for line in lines)


def test_a_raw_request_against_a_consolidated_store_says_consolidated_and_raw(
    tmp_path: Path,
) -> None:
    root = tmp_path / "stores"
    make_run(root / "held", case_ids(4))
    timed(root / "held", 3600.0)

    text = "\n".join(refusal(root, change("memory.consolidation", "off"), case_ids(4)))

    assert "Write mode: consolidated in the store, raw in the request." in text


def test_an_unknown_profile_key_keeps_its_raw_text(tmp_path: Path) -> None:
    root = tmp_path / "stores"
    make_run(root / "held", case_ids(4))
    timed(root / "held", 3600.0)
    request_manifest = change("memory.consolidation_switches.memoryBrandNewSwitch", True)

    lines = refusal(root, request_manifest, case_ids(4))

    assert "switches.memoryBrandNewSwitch differs: request True, source None." in "\n".join(lines)
    assert (
        "  Change the request to match a store. These settings differ: switches.memoryBrandNewSwitch."
        in lines
    )


def test_a_reason_without_a_profile_key_keeps_its_raw_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "stores"
    make_run(root / "held", case_ids(4))
    timed(root / "held", 3600.0)
    monkeypatch.setitem(_qa_catalog.WRITE_PATH_EPOCHS, "0.29.0", 2)

    lines = refusal(root, manifest(**{"memtrunk-memory": "0.29.0"}), case_ids(4))

    assert (
        "  Store held holds 4 cases of these. write-path epoch differs: request 2, source 1."
        in lines
    )
    assert "  Change the request to match a store, as the reasons above say." in lines


def test_a_long_list_of_cases_shows_ten_and_counts_the_rest(tmp_path: Path) -> None:
    root = stale(tmp_path, 12)

    lines = refusal(root, manifest(), case_ids(12))

    listed = ", ".join(case_ids(10))
    assert (
        f"A fresh build would repeat 12 cases that these stores already hold: {listed} and 2 more."
        in lines
    )


def test_a_partial_match_names_the_cases_that_would_be_built_and_offers_partial(
    tmp_path: Path,
) -> None:
    root = stale(tmp_path, 1)
    make_run(root / "good", ["c8", "c9"])

    lines = refusal(root, manifest(), ["c8", "c9", "c1", "c2"])

    assert "2 of 4 cases load from finished stores." in lines
    assert "2 cases would be built: c1, c2." in lines
    assert "A fresh build would repeat 1 case that these stores already hold: c1." in lines
    assert "  --reuse partial: load the 2 cases that match and build the other 2." in lines


def test_the_shards_of_one_store_with_the_same_reason_share_a_line(tmp_path: Path) -> None:
    root = tmp_path / "stores"
    make_run(root / "parent" / "s1", ["c1", "c2"], shard=1)
    make_run(root / "parent" / "s2", ["c3"], shard=2)
    make_run(root / "alone", ["c4"])
    for name in ("parent/s1", "parent/s2"):
        edit_source(root / name, lambda body: body["settings"].update(captions=True))
        timed(root / name, 3600.0)
    edit_source(root / "alone", lambda body: body["settings"].update(speakers="name"))
    timed(root / "alone", 3600.0)

    lines = refusal(root, manifest(), case_ids(4))

    assert (
        "  Shards of parent (2 shards) hold 3 cases of these. Image captions: on in the store, off in the request."
        in lines
    )
    assert (
        "  Store alone holds 1 case of these. Speaker labels: name in the store, role in the request."
        in lines
    )


def test_a_single_shard_is_named_as_a_shard(tmp_path: Path) -> None:
    root = tmp_path / "stores"
    make_run(root / "parent" / "s1", ["c1"], shard=1)
    edit_source(root / "parent" / "s1", lambda body: body["settings"].update(captions=True))
    timed(root / "parent" / "s1", 3600.0)

    text = "\n".join(refusal(root, manifest(), ["c1"]))

    assert "  Shard parent/s1 holds 1 case of these." in text


def test_an_unknown_ingest_time_is_said_and_does_not_count_as_tiny(tmp_path: Path) -> None:
    lines = refusal(stale(tmp_path, seconds=None), manifest(), case_ids(4))

    assert (
        "The stores would repay about 20 summarizer calls, USD 2.00, an ingest time that no row records."
        in lines
    )


def test_a_price_that_is_unknown_is_said_and_does_not_count_as_tiny(tmp_path: Path) -> None:
    lines = refusal(stale(tmp_path, seconds=60.0), manifest(), case_ids(4), usd=lambda cases: None)

    assert any("USD price unknown" in line for line in lines)


@pytest.mark.parametrize("mode", ["never", "partial"])
def test_only_the_auto_mode_refuses(tmp_path: Path, mode: str) -> None:
    assert refusal(stale(tmp_path), manifest(), case_ids(4), mode=mode) == []


def test_no_view_and_no_near_match_do_not_refuse(tmp_path: Path) -> None:
    root = tmp_path / "stores"
    make_run(root / "twin", case_ids(4))

    assert refusal(root, manifest(), case_ids(4)) == []
    assert _qa_reuse_run.refusal_lines(None, "auto", priced(0.5)) == []
    assert refusal(root, manifest(), ["c8", "c9"]) == []


@pytest.mark.parametrize(
    ("count", "seconds", "per_case", "refused"),
    [
        (9, 60.0, 0.0, False),
        (10, 60.0, 0.0, True),
        (4, 60.0, 0.24, False),
        (4, 60.0, 0.25, True),
        (4, 224.0, 0.0, False),
        (4, 225.0, 0.0, True),
        (4, None, 0.0, True),
    ],
    ids=[
        "tiny",
        "ten-cases",
        "just-under-one-usd",
        "one-usd",
        "just-under-a-quarter-hour",
        "a-quarter-hour",
        "unknown-time",
    ],
)
def test_a_tiny_build_does_not_refuse_and_each_limit_makes_it_refuse(
    tmp_path: Path, count: int, seconds: float | None, per_case: float, refused: bool
) -> None:
    root = stale(tmp_path, count, seconds=seconds)

    lines = refusal(root, manifest(), case_ids(count), usd=priced(per_case))

    assert bool(lines) is refused


def test_one_row_without_a_time_makes_the_build_not_tiny(tmp_path: Path) -> None:
    root = stale(tmp_path, 4, seconds=60.0)
    path = root / "held" / "ingest.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0].pop("ingestWallS")
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")

    assert refusal(root, manifest(), case_ids(4), usd=priced(0.0)) != []


def test_the_cases_to_build_count_the_cases_that_no_store_holds(tmp_path: Path) -> None:
    root = stale(tmp_path, 1, seconds=60.0)

    assert refusal(root, manifest(), case_ids(1), usd=priced(0.0)) == []
    assert refusal(root, manifest(), case_ids(12), usd=priced(0.0)) != []


def test_the_limits_are_named_constants() -> None:
    assert (_qa_reuse_run.TINY_CASES, _qa_reuse_run.TINY_USD, _qa_reuse_run.TINY_HOURS) == (
        10,
        1.0,
        0.25,
    )
    assert _qa_reuse_run.REFUSED_EXIT == 20


def test_every_live_consolidation_switch_has_a_plain_word() -> None:
    names = {f"switches.{name}" for name in consolidation_switches()}

    assert names <= _qa_reuse_run._PROFILE_WORDS.keys()


def test_the_never_banner_of_a_store_without_times_says_so(tmp_path: Path) -> None:
    root = stale(tmp_path, seconds=None)
    usd = priced(0.5)
    view = _qa_reuse_run.consult(_qa_catalog.scan(root), manifest(), case_ids(4), root, usd)

    lines = _qa_reuse_run.guard_lines(view, "never")

    assert lines[0] == _qa_reuse_run.BANNER and lines.count(_qa_reuse_run.BANNER) == 2
    assert "Finished stores of this dataset hold 4 cases of these that they cannot supply." in lines
    assert (
        "This build pays for them a second time: 20 summarizer calls, USD 2.00, "
        "an ingest time that no row records."
    ) in lines
    assert not any("Finished stores already hold" in line for line in lines)
    assert _qa_reuse_run.BANNER not in _qa_reuse_run.guard_lines(view, "auto")


def test_the_refusal_error_keeps_its_lines() -> None:
    error = _qa_reuse_run.NearMatchRefused(["one", "two"])

    assert error.lines == ["one", "two"] and str(error) == "one\ntwo"
