"""The stop-word rule and the information rule of the SQLite lexical query."""

from __future__ import annotations

import sqlite3

import pytest

from memtrunk_memory.shared.models import FTS5_AVAILABLE
from memtrunk_memory.shared.fts_terms import (
    KEEP_SHARE,
    RARE_TERM_ROWS,
    STOP_WORDS,
    TermStats,
    build_fts_query,
    term_stats,
    tokenize,
)


def _match(query: str) -> str:
    built = build_fts_query(query)
    assert built is not None
    return built.match


def test_stop_words_are_dropped_from_the_match_string():
    assert _match("what is the release process for the team") == '"release" OR "process" OR "team"'


def test_punctuation_does_not_hide_a_stop_word():
    assert _match("Where, exactly, is the Quillmark contract?") == (
        '"exactly," OR "quillmark" OR "contract?"'
    )


def test_a_query_of_only_stop_words_keeps_its_full_word_list():
    assert _match("what is the") == '"what" OR "is" OR "the"'


def test_a_query_without_a_token_has_no_match_string():
    assert build_fts_query("") is None
    assert build_fts_query("?? -- !!") is None


def test_a_word_that_only_contains_a_stop_word_is_kept():
    assert _match("my_func_name ERR_TIMEOUT_42") == '"my_func_name" OR "err_timeout_42"'


def test_a_contraction_of_stop_words_is_dropped():
    assert _match("don't restart quillmark") == '"restart" OR "quillmark"'


def test_a_word_of_another_language_is_kept():
    assert _match("Kada įvyko susitikimas dėl sutarties") == (
        '"kada" OR "įvyko" OR "susitikimas" OR "dėl" OR "sutarties"'
    )


def test_an_embedded_quote_is_doubled_so_it_stays_a_literal():
    assert _match('say "hi"') == '"say" OR """hi"""'


def test_words_that_differ_only_in_punctuation_count_as_one_term():
    built = build_fts_query("my_func my-func my.func")
    assert built is not None
    assert len(built.needles) == 1
    assert built.phrases == ('"my_func"',)


def test_each_term_has_the_quoted_phrase_that_counts_its_rows():
    built = build_fts_query("What is the release process?")
    assert built is not None
    assert built.phrases == ('"release"', '"process?"')
    assert built.needles == (" release ", " process ")


def _plain(*weights: float) -> TermStats:
    return TermStats(weights, (False,) * len(weights))


def test_a_rare_term_weighs_more_than_a_common_one():
    common, rare = term_stats(1000, (800, 2)).weights
    assert rare > 5 * common > 0


def test_a_term_that_no_row_holds_weighs_as_a_term_that_one_row_holds():
    assert term_stats(100, (0,)).weights == term_stats(100, (1,)).weights


def test_the_weights_of_an_empty_table_are_zero():
    assert term_stats(0, (0, 0)).weights == (0.0, 0.0)


def test_a_term_is_rare_when_one_to_the_rare_limit_rows_hold_it():
    counts = (0, 1, RARE_TERM_ROWS, RARE_TERM_ROWS + 1)
    assert term_stats(1000, counts).rare == (False, True, True, False)
    assert RARE_TERM_ROWS == 3


def test_a_hit_stays_at_exactly_the_keep_share_and_goes_below_it():
    built = build_fts_query("alpha beta")
    assert built is not None
    held = 1.0
    at_share = _plain(held, held * (1 - KEEP_SHARE) / KEEP_SHARE)
    below_share = _plain(held, at_share.weights[1] * 1.01)
    assert built.keeps("alpha", at_share)
    assert not built.keeps("alpha", below_share)
    assert built.keeps("alpha beta", below_share)


def test_a_hit_with_a_quarter_of_the_weight_stays_and_one_with_a_sixth_goes():
    built = build_fts_query("alpha beta")
    assert built is not None
    assert built.keeps("alpha", _plain(1.0, 3.0))
    assert not built.keeps("alpha", _plain(1.0, 5.67))


def test_a_hit_with_a_rare_term_stays_whatever_the_weight_of_the_other_terms():
    built = build_fts_query("alpha beta")
    assert built is not None
    assert built.keeps("alpha", TermStats((1.0, 99.0), (True, False)))
    assert not built.keeps("alpha", TermStats((1.0, 99.0), (False, False)))


def test_two_names_out_of_six_terms_stay_when_the_other_four_terms_are_common():
    built = build_fts_query("Which race did Theo's sister Priya run in Banff?")
    assert built is not None
    assert built.needles == (" race ", " theo s ", " sister ", " priya ", " run ", " banff ")
    stats = term_stats(1000, (300, 250, 200, 5, 400, 6))
    assert not any(stats.rare)
    assert built.keeps("Priya also ran the Banff half marathon after we finished hiking.", stats)
    assert not built.keeps("The race was cancelled because of the rain.", stats)


def test_matching_folds_case_and_splits_on_punctuation_and_underscore():
    built = build_fts_query("my_func_name timeout")
    assert built is not None
    assert tokenize("Calls MY_FUNC_NAME() before the TIMEOUT.") == [
        "calls",
        "my",
        "func",
        "name",
        "before",
        "the",
        "timeout",
    ]
    assert built.keeps("Calls MY_FUNC_NAME() before the TIMEOUT.", _plain(1.0, 1.0))


def test_matching_removes_diacritics_like_the_fts_tokenizer():
    assert tokenize("Šaltas Žiema ĄČĘ naïve") == ["saltas", "ziema", "ace", "naive"]


def test_the_tokens_of_a_term_must_be_next_to_each_other():
    built = build_fts_query("my_func_name error")
    assert built is not None
    stats = _plain(9.0, 1.0)
    assert not built.keeps("my name func and an error", stats)
    assert built.keeps("my func name raised an error", stats)


def test_the_stop_list_holds_no_content_word_of_the_keyed_probes():
    assert not {"release", "service", "following", "contract", "name"} & STOP_WORDS


@pytest.mark.skipif(not FTS5_AVAILABLE, reason="this SQLite build has no FTS5")
@pytest.mark.parametrize(
    "text",
    [
        "Hello, World! my_func_name ERR_TIMEOUT_42",
        "Šaltas ŽIEMA ąčęėįšųūž naïve café Ångström",
        "state-of-the-art e-mail a.b.c 3.14 x_y don't it's",
        "Die Straße größer ß Ünïcödé łódź øre æble",
        "Привет Мир Йод ёж Ελληνικά άέή",
        "日本語のテキスト 中文 한국어 텍스트",
        "emoji 😀 $100 50% C++ #tag @user ²",
    ],
)
def test_the_tokens_equal_the_terms_the_fts_tokenizer_stores(text: str):
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE VIRTUAL TABLE docs USING fts5(content)")
        db.execute("INSERT INTO docs(content) VALUES (?)", (text,))
        db.execute("CREATE VIRTUAL TABLE terms USING fts5vocab(docs, 'row')")
        stored = {term for (term,) in db.execute("SELECT term FROM terms")}
    assert set(tokenize(text)) == stored
