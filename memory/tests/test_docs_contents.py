"""The ``## Contents`` list of each long public page matches the headings of that page.

A page is long when it has more than 80 lines or more than 4 ``##`` sections. Every long page of
the fixed globs below must have a Contents list. Every link of the list must resolve to a heading
of the same page, and every ``##`` heading must appear in the list. Anchors follow the GitHub
rules, duplicates included. Headings inside fenced code blocks do not count.

The pages sit in the repository root beside ``memory/``. A ``memory/`` that is lifted out on its
own has no such pages, so the tests skip.
"""

from __future__ import annotations

import re

import pytest

from tests import locomo_benchmark_support as support

support.require_folder()

PAGE_GLOBS = (
    "*.md",
    "docs/*.md",
    "memory/README.md",
    "embedder/README.md",
    "benchmarks/README.md",
    "benchmarks/*/README.md",
    "benchmarks/*/results/README.md",
    "memtrunk_benchmarks/README.md",
)
EXCLUDED_PAGES = frozenset({"README.md", "CHANGELOG.md", "CODE_OF_CONDUCT.md"})
LONG_PAGE_LINES = 80
LONG_PAGE_SECTIONS = 4
CONTENTS = "Contents"

HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t#]*$")
FENCE = re.compile(r"^\s*(```|~~~)")
INLINE_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
LIST_LINK = re.compile(r"\]\(([^)\s]*)\)")
NOT_IN_SLUG = re.compile(r"[^\w\- ]")


def slug(heading: str) -> str:
    """The GitHub anchor of a heading, before the ``-1``, ``-2`` suffix of a repeated one."""
    text = INLINE_LINK.sub(r"\1", heading).replace("`", "").strip().lower()
    return NOT_IN_SLUG.sub("", text).replace(" ", "-")


def headings(text: str) -> list[tuple[int, str, str, int]]:
    """Every heading outside a fenced block as ``(level, text, anchor, line index)``."""
    found, seen, fence = [], {}, None
    for index, line in enumerate(text.split("\n")):
        if m := FENCE.match(line):
            fence = None if fence == m.group(1) else fence or m.group(1)
            continue
        if fence or not (m := HEADING.match(line)):
            continue
        base = slug(m.group(2))
        count = seen[base] = seen.get(base, -1) + 1
        found.append(
            (len(m.group(1)), m.group(2), base if count == 0 else f"{base}-{count}", index)
        )
    return found


def contents_span(text: str) -> tuple[int, int] | None:
    """The first and last line index of the Contents section, or None when the page has none."""
    found = headings(text)
    for position, (level, title, _, index) in enumerate(found):
        if level == 2 and title == CONTENTS:
            return index, next((h[3] for h in found[position + 1 :]), len(text.split("\n")))
    return None


def is_long(text: str) -> bool:
    """The page without its Contents list has more than 80 lines or more than 4 ``##`` sections."""
    lines = text.rstrip("\n").split("\n")
    if span := contents_span(text):
        lines = lines[: span[0]] + lines[span[1] :]
    sections = [h for h in headings("\n".join(lines)) if h[0] == 2]
    return len(lines) > LONG_PAGE_LINES or len(sections) > LONG_PAGE_SECTIONS


def problems(text: str) -> list[str]:
    """What is wrong with the Contents list of one page. An empty list means the page is fine."""
    span = contents_span(text)
    if span is None:
        return [f"has no '## {CONTENTS}' section"] if is_long(text) else []
    found = headings(text)
    anchors = {anchor for _, _, anchor, _ in found}
    lines = text.split("\n")[span[0] + 1 : span[1]]
    linked = [target for line in lines for target in LIST_LINK.findall(line)]
    unresolved = [
        f"link '{t}' resolves to no heading" for t in linked if t.lstrip("#") not in anchors
    ]
    unresolved += [f"link '{t}' is not an in-page anchor" for t in linked if not t.startswith("#")]
    listed = {t.lstrip("#") for t in linked}
    missing = [
        f"heading '## {title}' (#{anchor}) is not in the Contents list"
        for level, title, anchor, _ in found
        if level == 2 and title != CONTENTS and anchor not in listed
    ]
    return [*unresolved, *missing]


def inside_a_results_block(text: str, line_index: int) -> bool:
    """True when the line sits between a ``results:begin`` marker and its ``results:end``."""
    inside = False
    for line in text.split("\n")[:line_index]:
        if line.startswith("<!-- results:begin"):
            inside = True
        elif line.startswith("<!-- results:end"):
            inside = False
    return inside


def page_texts() -> dict[str, str]:
    """The text of each public page, by its path relative to the repository root."""
    repository = support.REPOSITORY
    pages = {page for pattern in PAGE_GLOBS for page in repository.glob(pattern)}
    texts = {page.relative_to(repository).as_posix(): page for page in sorted(pages)}
    return {
        label: page.read_text(encoding="utf-8")
        for label, page in texts.items()
        if label not in EXCLUDED_PAGES
    }


def test_the_globs_find_the_long_public_pages() -> None:
    found = set(page_texts())
    assert {"docs/benchmarks.md", "memory/README.md", "benchmarks/locomo/README.md"} <= found
    assert not found & EXCLUDED_PAGES


def test_every_long_page_has_a_correct_contents_list() -> None:
    report = [f"{label}: {m}" for label, text in page_texts().items() for m in problems(text)]
    assert not report, "\n".join(report)


def test_the_known_long_pages_have_a_contents_list() -> None:
    texts = page_texts()
    known = ("docs/benchmarks.md", "docs/faq.md", "memory/README.md", "CONTRIBUTING.md")
    assert [label for label in known if contents_span(texts[label]) is None] == []


def test_a_contents_list_stays_outside_every_generated_block() -> None:
    report = [
        f"{label}: the Contents list sits inside a results block"
        for label, text in page_texts().items()
        if (span := contents_span(text)) and inside_a_results_block(text, span[0])
    ]
    assert not report, "\n".join(report)


GOOD = """# Title

Intro.

## Contents

- [One](#one)
- [Two `code`](#two-code)
  - [Nested](#nested)
- [One](#one-1)

## One

text

### Nested

## Two `code`

```bash
## not a heading
```

## One
"""


def long_page(text: str) -> str:
    return text + "filler\n" * (LONG_PAGE_LINES + 1)


def test_the_checker_accepts_a_page_that_matches() -> None:
    assert problems(long_page(GOOD)) == []


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "## Two `code`\n",
            "## Three\n",
            "heading '## Three' (#three) is not in the Contents list",
        ),
        ("## One\n\ntext", "## One\n\ntext\n\n## Extra\n", "heading '## Extra' (#extra)"),
        ("(#nested)", "(#nestd)", "link '#nestd' resolves to no heading"),
        ("(#one-1)", "(#one-2)", "link '#one-2' resolves to no heading"),
        ("- [One](#one-1)", "- [One](other.md)", "link 'other.md' is not an in-page anchor"),
    ],
)
def test_the_checker_flags_each_kind_of_drift(old: str, new: str, message: str) -> None:
    assert old in GOOD
    result = problems(long_page(GOOD.replace(old, new, 1)))
    assert any(message in line for line in result), result


def test_the_checker_flags_a_long_page_without_a_contents_list() -> None:
    bare = GOOD[GOOD.index("## One") :]
    assert problems("# Title\n\n" + long_page(bare)) == [f"has no '## {CONTENTS}' section"]
    assert problems("# Title\n\n## Only\n\ntext\n") == []


def test_five_sections_make_a_short_page_long() -> None:
    page = "# T\n\n" + "".join(f"## S{n}\n\ntext\n\n" for n in range(LONG_PAGE_SECTIONS + 1))
    assert is_long(page)
    assert not is_long(page.replace("## S4\n\ntext\n\n", ""))


def test_a_heading_in_a_fenced_block_is_not_a_section() -> None:
    page = "# T\n\n## A\n\n```\n## B\n```\n\n~~~\n## C\n~~~\n"
    assert [h[1] for h in headings(page)] == ["T", "A"]


def test_a_contents_list_inside_a_results_block_is_flagged() -> None:
    text = "# T\n\n<!-- results:begin x -->\n## Contents\n<!-- results:end -->\n\n## A\n"
    assert (span := contents_span(text)) is not None
    assert inside_a_results_block(text, span[0])
    assert (good := contents_span(GOOD)) is not None
    assert not inside_a_results_block(GOOD, good[0])
