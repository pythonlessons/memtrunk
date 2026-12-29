"""Check quoted password assignments in stored text and log messages."""

from collections.abc import Callable

import pytest

from memtrunk_memory.shared.platform import scrub as log_scrub
from memtrunk_memory.shared.platform.scrub import MAX_TEXT_CHARS, WITHHELD, scrub_text
from memtrunk_memory.shared.text_scrub import REDACTED, scrub_for_storage, scrub_secret_shapes

Scrubber = Callable[[str], str]
pytestmark = pytest.mark.parametrize("scrub", [scrub_secret_shapes, scrub_for_storage, scrub_text])


@pytest.mark.parametrize("quote", ["'", '"'])
@pytest.mark.parametrize(
    ("width", "body"),
    [
        (1, " Mica8Fox"),
        (1, r" Fern7Sail\ +reed4sun"),
        (1, " mist8oak\\{q}twig54Moon\\\\"),
        (3, "Mica8Fox"),
        (3, "\nleafy7Tin{q}{q},\r\nWren91Fog\n"),
        (3, "reed4sun\\{q}{q}{q}kestrel6Bay"),
    ],
)
def test_only_the_password_changes(scrub: Scrubber, quote: str, width: int, body: str) -> None:
    delimiter = quote * width
    left = f"mode=fast, DB_PASSWORD = {delimiter}"
    right = f"{delimiter}; label={quote}cedar{quote}"
    expected = left + REDACTED + right
    assert scrub(left + body.format(q=quote) + right) == expected
    assert scrub(expected) == expected


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""'])
def test_quoted_keys_and_adjacent_values(scrub: Scrubber, delimiter: str) -> None:
    first = f'"Password":{delimiter} Mica8Fox{delimiter}'
    second = f"password={delimiter} Fern7Sail{delimiter}"
    text = f"[{first},note='dawn'&{second}]"
    assert scrub(text) == text.replace(" Mica8Fox", REDACTED).replace(" Fern7Sail", REDACTED)


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""'])
def test_url_keeps_its_leading_space_and_neighbors(scrub: Scrubber, delimiter: str) -> None:
    text = (
        f"password=' Amber4Fin',password={delimiter} https://reader:Slate9Bud@maple.test/trail"
        f'{delimiter}&password=" Cloud6Elm"'
    )
    expected = (
        f"password='{REDACTED}',password={delimiter} https://reader:{REDACTED}@maple.test/trail"
        f'{delimiter}&password="{REDACTED}"'
    )
    assert scrub(text) == expected
    assert scrub(expected) == expected


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""'])
def test_url_password_with_plus_in_path(scrub: Scrubber, delimiter: str) -> None:
    left = f"password={delimiter} https://visitor:"
    right = f"@willow.test/pond+bank/reeds{delimiter}"
    assert scrub(left + "lily" + right) == left + REDACTED + right


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""'])
@pytest.mark.parametrize("user", ["visitor+tag", "guide%2Bwest"])
def test_url_user_variants_keep_their_structure(scrub: Scrubber, delimiter: str, user: str) -> None:
    left = f"password={delimiter} https://{user}:"
    right = f"@hazel.test/field{delimiter}"
    assert scrub(left + "petal" + right + ",password=' Rain7Fern'") == (
        left + REDACTED + right + f",password='{REDACTED}'"
    )


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""'])
@pytest.mark.parametrize("size", [256, 257, 4096, 4097, 8192])
def test_long_url_password_keeps_neighbors(scrub: Scrubber, delimiter: str, size: int) -> None:
    left = f"password={delimiter} https://scout+east:"
    right = f"@birch.test/grove+hill{delimiter}"
    password = "b" * (size - 4) + "moss"
    text = left + password + right + ",password=' Gale9Reef'"
    assert scrub(text) == left + REDACTED + right + f",password='{REDACTED}'"


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""', r"\""])
@pytest.mark.parametrize("size", [12, 257, 4097])
def test_delimiter_inside_url_password(scrub: Scrubber, delimiter: str, size: int) -> None:
    body = "Dune8".ljust(size, "s") + delimiter + "cove"
    text = (
        f"password={delimiter} https://hiker:{body}@cedar.test/ridge{delimiter}"
        ",password=' Pine7Bog'"
    )
    later = f"{delimiter},password='{REDACTED}'"
    whole = f"password={delimiter}{REDACTED}{later}"
    kept = f"password={delimiter} https://hiker:{REDACTED}@cedar.test/ridge{later}"
    # The stored-text URL rule can mask the whole password first. The safe URL parts then stay.
    assert scrub(text) in ([whole] if scrub is scrub_text else [whole, kept])


_URL_QUOTES = ["'", '"', "'''", '"""', r"\'", r"\"", r"\'" * 3, r"\"" * 3]


@pytest.mark.parametrize("delimiter", _URL_QUOTES)
@pytest.mark.parametrize("separator", [",", ";", "&", "|"])
@pytest.mark.parametrize("fragment", ["rosewood", "tone=rosewood", "tone={q}elm{q}rosewood"])
def test_separator_inside_url_password(
    scrub: Scrubber, delimiter: str, separator: str, fragment: str
) -> None:
    left, right = f"password={delimiter}", f"{delimiter},color=tan"
    body = " https://reader:" + "Elm4".ljust(247, "b") + delimiter + separator
    text = left + body + fragment.format(q=delimiter) + "@maple.test/trail" + right
    whole = left + REDACTED + right
    kept = f"{left} https://reader:{REDACTED}@maple.test/trail{right}"
    assert scrub(text) in ([whole] if scrub is scrub_text else [whole, kept])


@pytest.mark.parametrize("delimiter", _URL_QUOTES)
@pytest.mark.parametrize("separator", [",", ";", "&", "|"])
def test_adjacent_quoted_address_keeps_its_field(
    scrub: Scrubber, delimiter: str, separator: str
) -> None:
    left = f"password={delimiter} https://reader:"
    contact = f"contact={delimiter}gull@lagoon.test{delimiter}"
    right = f"@maple.test{delimiter}{separator}{contact},color=tan"
    assert scrub(left + "elm" + right) == left + REDACTED + right


@pytest.mark.parametrize("separator", [",", ";", "&", "|"])
def test_separator_before_the_url_username_ends(scrub: Scrubber, separator: str) -> None:
    body = f" https://ridge'{separator}west:juniper@maple.test/trail"
    assert scrub(f"password='{body}',mode=fast") == f"password='{REDACTED}',mode=fast"


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""'])
@pytest.mark.parametrize("separator", [",", ";", "&", "|"])
def test_space_behind_a_separator_does_not_end_the_password(
    scrub: Scrubber, delimiter: str, separator: str
) -> None:
    left, right = f"password={delimiter}", f"{delimiter},color=tan"
    body = f" https://reader:elm{delimiter}{separator} rosewood@maple.test/trail"
    assert scrub(left + body + right) == left + REDACTED + right


@pytest.mark.parametrize("delimiter", _URL_QUOTES)
@pytest.mark.parametrize("separator", [",", ";", "&", "|"])
def test_unclear_url_hides_a_later_quoted_password(
    scrub: Scrubber, delimiter: str, separator: str
) -> None:
    left, right = f"password={delimiter}", f"{delimiter},color=tan"
    body = f" https://reader:elm{delimiter}{separator}west@maple.test"
    later = f"{separator}password={delimiter}Fern7Sail"
    assert scrub(left + body + later + right) == left + REDACTED + right


@pytest.mark.parametrize("separator", [",", ";", "&", "|"])
def test_split_username_before_a_host_beyond_the_log_window(
    scrub: Scrubber, separator: str
) -> None:
    body = f" https://ridge'{separator}west:"
    left = "password='".rjust(MAX_TEXT_CHARS - len(body), ".")
    text = left + body + "j" * 8192 + "@maple.test/trail',color=tan"
    suffix = "...[truncated]" if scrub is scrub_text else "',color=tan"
    assert scrub(text) == left + REDACTED + suffix


def test_quoted_address_key_after_url(scrub: Scrubber) -> None:
    left = '"password":" https://reader:'
    right = '@maple.test","contact":"gull@lagoon.test"'
    assert scrub(left + "elm" + right) == left + REDACTED + right


def test_complete_neighbor_before_log_cut(scrub: Scrubber) -> None:
    left = "password=' https://reader:"
    right = "@maple.test',contact='gull@lagoon.test'\nlabel="
    padding = "x" * (MAX_TEXT_CHARS - len(left + "elm" + right))
    tail = "y" * 8192
    expected = left + REDACTED + right + padding
    assert scrub(left + "elm" + right + padding + tail) == expected + (
        "...[truncated]" if scrub is scrub_text else tail
    )


@pytest.mark.parametrize("separator", [",", ";", "&", "|"])
@pytest.mark.parametrize("fragment", ["rosewood", "tone=rosewood"])
def test_separator_before_a_host_beyond_the_log_window(
    scrub: Scrubber, separator: str, fragment: str
) -> None:
    body = " https://reader:elm@west'" + separator + fragment
    left = "password='".rjust(MAX_TEXT_CHARS - len(body), ".")
    text = left + body + "b" * 8192 + "@maple.test/trail',color=tan"
    suffix = "...[truncated]" if scrub is scrub_text else "',color=tan"
    assert scrub(text) == left + REDACTED + suffix


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""'])
@pytest.mark.parametrize("size", [5, 257, 4097])
def test_url_without_a_username(scrub: Scrubber, delimiter: str, size: int) -> None:
    left, right = f"password={delimiter} redis://:", f"@hollow.test/pool{delimiter},mode=fast"
    assert scrub(left + "acorn".ljust(size, "a") + right) == left + REDACTED + right


@pytest.mark.parametrize("delimiter", ["'''", '"""'])
@pytest.mark.parametrize("padding", ["\n", "\r\n\t ", " \t\n\t"])
def test_multiline_url_padding(scrub: Scrubber, delimiter: str, padding: str) -> None:
    left, right = f"password={delimiter}{padding}https://guide:", f"@pine.test/dune{delimiter}"
    assert scrub(left + "shell" + right) == left + REDACTED + right


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""'])
@pytest.mark.parametrize("user_size", [128, 129, 8192])
@pytest.mark.parametrize("password_size", [256, 257])
def test_url_username_bound(
    scrub: Scrubber, delimiter: str, user_size: int, password_size: int
) -> None:
    prefix = f" https://{'r' * user_size}:"
    tail = "@aspen.test/meadow"
    value = prefix + "w" * password_size + tail
    expected = prefix + REDACTED + tail if user_size == 128 else REDACTED
    left, right = f"password={delimiter}", f"{delimiter},color=ochre"
    assert scrub(left + value + right) == left + expected + right


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""', r"\""])
def test_second_host_after_apparent_closer(scrub: Scrubber, delimiter: str) -> None:
    value = f" https://bird:hazel@west{delimiter}brook@spruce.test/creek"
    left, right = f"password={delimiter}", f"{delimiter}&password=' Dusk3Hen'"
    assert scrub(left + value + right) == left + REDACTED + f"{delimiter}&password='{REDACTED}'"


@pytest.mark.parametrize("separator", [",", ";", "&", "|", " "])
@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""'])
def test_url_stops_before_an_independent_address(
    scrub: Scrubber, separator: str, delimiter: str
) -> None:
    left = f"password={delimiter}"
    right = f"{delimiter}{separator}contact='gull@lagoon.test'"
    port = left + REDACTED + right
    if scrub is not scrub_text and separator != " ":
        # The stored-text URL rule reads the port and the neighbor as one password up to the "@".
        url = f"{left} https://islet.test:{REDACTED}@lagoon.test'"
        port = url if delimiter == "'" else left + REDACTED
    assert scrub(left + " https://islet.test:8443" + right) == port
    assert scrub(left + " https://pilot:reed@islet.test" + right) == (
        left + f" https://pilot:{REDACTED}@islet.test" + right
    )


@pytest.mark.parametrize("size", [257, 8192])
@pytest.mark.parametrize(
    "tail",
    ["@north@birch.test", "@birch.test/path?tag=reed", '"twig@birch.test'],
)
def test_unclear_url_boundary_masks_whole_value(scrub: Scrubber, size: int, tail: str) -> None:
    text = "password=' https://scout:" + "b" * size + tail + "',color=tan"
    assert scrub(text) == f"password='{REDACTED}',color=tan"


def test_second_host_beyond_log_window(scrub: Scrubber) -> None:
    body = " https://watcher:plume@lake'fern"
    left = "password='".rjust(MAX_TEXT_CHARS - len(body), ".")
    text = left + body + "z" * 8192 + "@inlet.test',mode=slow"
    suffix = "...[truncated]" if scrub is scrub_text else "',mode=slow"
    assert scrub(text) == left + REDACTED + suffix


@pytest.mark.parametrize("size", [5, 8192])
def test_cap_after_embedded_url_quote(scrub: Scrubber, size: int) -> None:
    body = " https://walker:" + "j" * 4100 + "'dune"
    left = "password='".rjust(MAX_TEXT_CHARS - len(body), ".")
    text = left + body + "crest".ljust(size, "c") + "@beach.test/shore',mode=safe"
    stored = f" https://walker:{REDACTED}@beach.test/shore',mode=safe"
    assert scrub(text) == left + (REDACTED + "...[truncated]" if scrub is scrub_text else stored)


def test_log_cap_inside_long_url_password(scrub: Scrubber) -> None:
    left = 'password=" https://scout:'.rjust(MAX_TEXT_CHARS - 300, ".")
    right = '@birch.test/shore"'
    text = left + "b" * 8192 + right
    if scrub is scrub_text:
        assert scrub(text) == left.split('"')[0] + f'"{REDACTED}...[truncated]'
    else:
        assert scrub(text) == left + REDACTED + right


def test_url_with_an_encoded_path_keeps_the_path(scrub: Scrubber) -> None:
    text = 'password=" https://archer:flax@elm.test/lake%20view"'
    assert scrub(text) == f'password=" https://archer:{REDACTED}@elm.test/lake%20view"'


def test_url_with_a_query_cannot_leave_the_password_visible(scrub: Scrubber) -> None:
    text = 'password=" https://archer:flax@elm.test/pond?color=blue"'
    assert scrub(text) == f'password="{REDACTED}"'


@pytest.mark.parametrize("delimiter", ["'''", '"""'])
def test_triple_quoted_url_without_padding(scrub: Scrubber, delimiter: str) -> None:
    left, right = f"password={delimiter}https://reader:", f"@maple.test/trail{delimiter}"
    assert scrub(left + "sprout" + right) == left + REDACTED + right


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""'])
@pytest.mark.parametrize(
    "body",
    [
        " Bright2Ash",
        " Bright2Ash https://maple.test/trail",
        " https://reader:Slate9Bud@maple.test/trail Bright2Ash",
        " https://reader:Slate9Bud@maple.test/trail?password=Bright2Ash",
    ],
)
def test_ordinary_password_mask_includes_leading_space(
    scrub: Scrubber, delimiter: str, body: str
) -> None:
    left = f"password={delimiter}"
    assert scrub(left + body + delimiter) == left + REDACTED + delimiter


def test_encoded_quotes(scrub: Scrubber) -> None:
    text = r"{\"password\":\" fern7Sail\\\"reed4sun\",\"color\":\"red\"}"
    assert scrub(text) == rf"{{\"password\":\"{REDACTED}\",\"color\":\"red\"}}"


@pytest.mark.parametrize("delimiter", ["'", '"""'])
@pytest.mark.parametrize(("size", "hide"), [(7, False), (8, True), (4096, True), (4097, False)])
def test_value_bounds_count_characters(
    scrub: Scrubber, delimiter: str, size: int, hide: bool
) -> None:
    value = " Z4a\\+z".ljust(size, "x")
    left, right = f"password={delimiter}", f"{delimiter},keep"
    assert scrub(left + value + right) == left + (REDACTED if hide else value) + right


@pytest.mark.parametrize(
    "text",
    [
        'password=" a flower"',
        "password='''${PLANT_84}'''",
        'password="""./fern7Sail"""',
        'password="""Mica8Fox""',
        "password=' Mica8Fox\nlabel='dusk'",
        "password=' Mica8Fox\rlabel='dusk'",
        'password="Mica8Fox Fern7Sail"',
        'passphrase=" Mica8Fox"',
        'oldpassword=" Mica8Fox"',
        "token='''Mica8Fox'''",
        'password:         " Mica8Fox"',
        'password=>" Mica8Fox"',
    ],
)
def test_unrelated_or_incomplete_text_stays(scrub: Scrubber, text: str) -> None:
    assert scrub(text) == text


def test_near_misses_leave_the_next_assignment_visible_to_the_scan(scrub: Scrubber) -> None:
    prefix = ("password=' meadow\\'\n" * 512) + 'password="""' + "w" * 4097
    assert scrub(prefix + ";password=' Mica8Fox'.") == prefix + f";password='{REDACTED}'."


def test_log_cap_still_applies_before_replacement(scrub: Scrubber) -> None:
    text = 'password="""Mica8Fox"""'
    message = text.ljust(MAX_TEXT_CHARS, "-")
    expected = message.replace("Mica8Fox", REDACTED)
    assert scrub(message) == expected
    assert scrub(message + "z") == expected + ("...[truncated]" if scrub is scrub_text else "z")


@pytest.mark.parametrize("delimiter", ["'", '"', "'''", '"""'])
@pytest.mark.parametrize("visible", [3, 10])
def test_cap_inside_password_or_before_closer(
    scrub: Scrubber, delimiter: str, visible: int
) -> None:
    body = " Birch7Sky" if len(delimiter) == 1 else "Birch7Skye"
    left = f"password={delimiter}".rjust(MAX_TEXT_CHARS - visible, ".")
    suffix = "...[truncated]" if scrub is scrub_text else delimiter + ",color=blue"
    assert scrub(left + body + delimiter + ",color=blue") == left + REDACTED + suffix


def test_cap_after_complete_assignment(scrub: Scrubber) -> None:
    first = "password=' Larch6Dew',"
    second = 'password="""'
    padding = "." * (MAX_TEXT_CHARS - len(first + second) - 4)
    text = first + padding + second + 'Thyme3Bee""",color=gold'
    suffix = "...[truncated]" if scrub is scrub_text else '""",color=gold'
    assert scrub(text) == f"password='{REDACTED}'," + padding + second + REDACTED + suffix


def test_log_helper_failure_withholds_text(
    scrub: Scrubber, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(text: str) -> str:
        raise RuntimeError

    monkeypatch.setattr(log_scrub, "scrub_quoted_passwords", fail)
    text = "password=' https://scout:" + "b" * 257 + "@birch.test'"
    expected = f"password=' https://scout:{REDACTED}@birch.test'"
    assert scrub(text) == (WITHHELD if scrub is scrub_text else expected)


def test_existing_masks_keep_their_scope(scrub: Scrubber) -> None:
    text = 'password="Mica8Fox", password=Fern7Sail ?key=twig54Moon'
    expected = (
        f'password="Mica8Fox", password=Fern7Sail ?key={REDACTED}'
        if scrub is scrub_text
        else f'password="{REDACTED}", password={REDACTED} ?key=twig54Moon'
    )
    assert scrub(text) == expected
