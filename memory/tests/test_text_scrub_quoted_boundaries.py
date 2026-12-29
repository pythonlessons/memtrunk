"""Check where a quoted password value ends, in stored text and in log messages."""

from collections.abc import Callable

import pytest

from memtrunk_memory.shared.platform.scrub import MAX_TEXT_CHARS, scrub_text
from memtrunk_memory.shared.text_scrub import REDACTED, scrub_for_storage, scrub_secret_shapes

Scrubber = Callable[[str], str]
STORAGE = [scrub_secret_shapes, scrub_for_storage]
ALL = [*STORAGE, scrub_text]
SEPARATORS = [",", ";", "&", "|"]
TAIL = "Zq7TAILSECRET"
TRUNCATED = "...[truncated]"


@pytest.mark.parametrize("scrub", ALL)
@pytest.mark.parametrize("s", SEPARATORS)
@pytest.mark.parametrize(
    "form",
    [
        "password=' https://u:Ab1x'{s}k='v'{s}{tail}@maple.test/p'",
        "password=' https://u:Ab1x'{s}k=''{s}{tail}@maple.test'",
        "password='''https://u:Ab1x'''{s}k='v'{s}{tail}@maple.test'''",
        r"password=\" https://u:Ab1x\"{s}k=\"v\"{s}{tail}@maple.test\"",
    ],
)
def test_fields_inside_a_url_password_stay_hidden(scrub: Scrubber, s: str, form: str) -> None:
    out = scrub(form.format(s=s, tail=TAIL))
    assert TAIL not in out
    assert scrub(out) == out


@pytest.mark.parametrize("s", SEPARATORS)
@pytest.mark.parametrize(
    ("password", "neighbors", "log_password"),
    [
        (
            "password=' https://u:pw@maple.test/p?x='",
            '{s}token="Ab1cdEf\'{tail}"',
            "password='{mark}'",
        ),
        (
            "password=' https://u:pw@maple.test'",
            '{s}retries=3{s}token="Ab1@cd\'{tail}"',
            "password=' https://u:{mark}@maple.test'",
        ),
    ],
)
def test_a_token_behind_a_url_password(
    s: str, password: str, neighbors: str, log_password: str
) -> None:
    rest = neighbors.format(s=s, tail=TAIL)
    for scrub in STORAGE:
        assert TAIL not in scrub(password + rest)
    assert scrub_text(password + rest) == log_password.format(mark=REDACTED) + rest


@pytest.mark.parametrize("scrub", ALL)
@pytest.mark.parametrize("s", SEPARATORS)
@pytest.mark.parametrize(
    "form",
    [
        "password=' old{s} token=\"Xy9abc'{tail}\"",
        'grep "password=\' " app.ini {s}{s} export API_KEY="Qx7mLp2\'{tail}"',
    ],
)
def test_an_inner_quote_does_not_uncover_a_key_value(scrub: Scrubber, s: str, form: str) -> None:
    assert TAIL not in scrub(form.format(s=s, tail=TAIL))


@pytest.mark.parametrize("scrub", STORAGE)
@pytest.mark.parametrize("s", SEPARATORS)
def test_an_inner_quote_does_not_uncover_a_key_block(scrub: Scrubber, s: str) -> None:
    # The marker is built here so that the secret scan does not read a key block in this file.
    label = " ".join(["PRIVATE", "KEY"])
    text = f"password=' v2{s} -----BEGIN {label}-----'\nMIIEvQIBADAN{TAIL}\n"
    assert TAIL not in scrub(text + f"-----END {label}-----")


@pytest.mark.parametrize("scrub", ALL)
@pytest.mark.parametrize("s", SEPARATORS)
def test_json_fields_behind_a_url_password_stay(scrub: Scrubber, s: str) -> None:
    left = '{"password":" https://u:'
    right = f'@maple.test"{s}"retries":3{s}"secret":"P@ss\'x"}}'
    assert scrub(left + "pw" + right) == left + REDACTED + right


@pytest.mark.parametrize("scrub", ALL)
@pytest.mark.parametrize("s", SEPARATORS)
@pytest.mark.parametrize("quote", ["'", '"', "'''", '"""'])
def test_a_long_tail_beyond_the_log_window(scrub: Scrubber, s: str, quote: str) -> None:
    body = f" https://u:Ab1{quote}{s} x{quote}{s} y" + "c" * 70536 + "@maple.test"
    end = TRUNCATED if scrub is scrub_text else quote
    assert scrub(f"password={quote}{body}{quote}") == f"password={quote}{REDACTED}{end}"


@pytest.mark.parametrize("s", SEPARATORS)
def test_a_line_longer_than_the_log_window_hides_the_rest(s: str) -> None:
    text = f"password=' https://u:pw@maple.test'{s}label=" + "y" * MAX_TEXT_CHARS * 2
    assert scrub_text(text) == f"password='{REDACTED}{TRUNCATED}"


def test_an_assignment_behind_the_log_cap_is_not_read() -> None:
    padding = "." * MAX_TEXT_CHARS
    assert scrub_text(padding + " password=' Mica8Fox'") == padding + TRUNCATED


def test_a_bearer_token_on_the_next_line_stays_hidden() -> None:
    assert TAIL not in scrub_text(f"password=' https://u:elm Bearer\n{TAIL}abcdefgh")


@pytest.mark.parametrize(
    "head",
    ["password=' https://u:elm Bearer", "password=' Mica8Fox' x@ Bearer"],
)
def test_a_bearer_token_stays_hidden_in_a_long_log(head: str) -> None:
    text = f"{head}\n{TAIL}abcdefgh\n" + "z" * (MAX_TEXT_CHARS + 10)
    assert TAIL not in scrub_text(text)


@pytest.mark.parametrize("scrub", ALL)
@pytest.mark.parametrize(
    "text",
    [
        "password='{v}', email=bob@maple.test, mode=fast",
        "curl -d \"password='{v}'\" https://maple.test/login -v",
        'body=\'{{"password": "{v}"}}\' code=201 user=amy',
        r'{{"body": "{{\"password\":\"{v}\"}}", "status": 200, "id": 7}}',
    ],
)
def test_separate_text_behind_a_password_stays(scrub: Scrubber, text: str) -> None:
    assert scrub(text.format(v=" Mica8Fox")) == text.format(v=REDACTED)


@pytest.mark.parametrize("scrub", ALL)
def test_lines_behind_a_plain_triple_value_stay(scrub: Scrubber) -> None:
    text = 'password=""" a flower""" # ask bob@maple.test\nline two\nline three'
    assert scrub(text) == text


@pytest.mark.parametrize("scrub", ALL)
@pytest.mark.parametrize(
    "text",
    [
        "x='password=' Ab1' {tail}' end",
        "5\" pipe password=' Ab1' {tail}\" end",
        "say \"\npassword=' Ab1' {tail}\" end",
        'say "' + "a " * 600 + "password=' Ab1' {tail}\" end",
        "run \"password=' https://u:Ab1'\" {tail}@maple.test/trail'\"",
        'c "password=\' Ab1\'" " {tail}',
    ],
)
def test_only_an_open_wrapper_quote_counts(scrub: Scrubber, text: str) -> None:
    assert TAIL not in scrub(text.format(tail=TAIL))


@pytest.mark.parametrize("scrub", ALL)
def test_an_ordinary_value_over_the_bound_stays(scrub: Scrubber) -> None:
    text = "password=' " + "a" * 5000 + "' isn't"
    assert scrub(text) == text


def test_a_plain_value_across_the_log_cap_is_hidden() -> None:
    left = "password='".rjust(MAX_TEXT_CHARS - 6, ".")
    assert scrub_text(left + " a flower here'") == left + REDACTED + TRUNCATED


@pytest.mark.parametrize("scrub", ALL)
def test_a_value_that_holds_a_mark_is_hidden_whole(scrub: Scrubber) -> None:
    text = "password=' ghp_abcdefghijklmnopqrstuvwx word'"
    assert scrub(text) == f"password='{REDACTED}'"


@pytest.mark.parametrize("scrub", ALL)
@pytest.mark.parametrize(("inner", "proven"), [(15, True), (16, False)])
def test_the_number_of_closing_quotes_is_capped(scrub: Scrubber, inner: int, proven: bool) -> None:
    text = "password=' a" + "'b" * inner + "Fern7Sail', mode=fast"
    kept = "', mode=fast" if proven else ""
    assert scrub(text) == f"password='{REDACTED}{kept}"
