"""A shared note shows ``~`` in place of a home folder. A note of the caller does not change."""

from __future__ import annotations

from functools import partial
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory.retrieval.shared_rows import pooled_rows
from memtrunk_memory.shared import home_paths
from memtrunk_memory.shared.home_paths import shorten_home
from memtrunk_memory.shared.models import SessionMemory
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from tests._cpu_ratio import cpu_seconds
from tests.project_pool_support import (
    ANN,
    BOB,
    MINE,
    THEIRS,
    ask,
    hop,
    saved,
    sent,
    setup,
    tool_recall,
)
from tests.test_recall_loop_scope import QUESTION, _row, _seed, providers  # noqa: F401
from tests.test_shared_item_fields import _hook_output


# The roots are parts, so that no line of this file holds the path of a home folder.
HOME = "/home"
USERS = "/Users"


@pytest.mark.parametrize(
    ("text", "short"),
    [
        (f"{HOME}/ann/work/x.py", "~/work/x.py"),
        (f"{USERS}/ann/work", "~/work"),
        ("/home/ann", "~"),
        ("/Users/ann", "~"),
        ("see /home/ann.", "see ~."),
        ("see /home/ann, then", "see ~, then"),
        (f"{HOME}/john.doe/x", "~/x"),
        ("/home/o'brien/x", "~/x"),
        ("/home/ann@example.org/x", "~/x"),
        ("/home//ann/x", "~/x"),
        (f"PATH={HOME}/ann/bin:{USERS}/ann/bin", "PATH=~/bin:~/bin"),
        ("--dir=/home/ann", "--dir=~"),
        (f"host:{HOME}/ann/x", "host:~/x"),
        ("cwd '/home/ann' here", "cwd '~' here"),
        (f"[log]({HOME}/ann/a.log)", "[log](~/a.log)"),
        (f"a\n{HOME}/ann/x\nb", "a\n~/x\nb"),
        (r"C:\Users\ann\work", r"~\work"),
        (r"c:\users\ann\work", r"~\work"),
        (r"D:\USERS\ann", "~"),
        (r"C:\\Users\\ann\\work", r"~\\work"),
        (f"C:{USERS}/ann/work", "~/work"),
        (r"C:\Users\Ann Lee\work", r"~\work"),
        (r"C:\\Users\\Ann Lee\\work", r"~\\work"),
        ("C:/Users/Ann Mary Lee/work", "~/work"),
        ('{"cwd": "C:\\\\Users\\\\Ann Lee"}', '{"cwd": "~"}'),
        (r"'C:\Users\Ann Lee'", "'~'"),
        (r"C:\Users\ann", "~"),
        (r"open C:\Users\ann and run it", "open ~ and run it"),
        (r"C:\Users\ann and/or more", "~ and/or more"),
        (r"C:\Users\ann is the folder of a\b", r"~ is the folder of a\b"),
        ('run "cd C:\\Users\\ann and go"', 'run "cd ~ and go"'),
        (f"file://{HOME}/ann/x", "file://~/x"),
        ("file:///Users/ann", "file://~"),
        (f"file:///C:{USERS}/ann/x", "file://~/x"),
        (f"file:///mnt/c{USERS}/ann/x", "file://~/x"),
        (f"/mnt/c{USERS}/ann/x", "~/x"),
        ("/mnt/d/users/Ann Lee/x", "~/x"),
        (f"/c{USERS}/ann/x", "~/x"),
        ("/c/Users/Ann Lee/x", "~/x"),
        (rf"C:\Users\ann\a and {HOME}/bob/b", r"~\a and ~/b"),
        (f"gcc -I{HOME}/ann/inc -L{HOME}/ann/lib", "gcc -I~/inc -L~/lib"),
        ("docker run -w/home/ann", "docker run -w~"),
        ("-v/home/ann:/x", "-v~:/x"),
        (r"-IC:\Users\ann\inc", r"-I~\inc"),
        (f"-I/c{USERS}/ann/inc", "-I~/inc"),
        (rf"a\n{HOME}/ann/x", r"a\n~/x"),
        (rf"a\t{HOME}/ann/x", r"a\t~/x"),
        (rf"a\r{HOME}/ann/x", r"a\r~/x"),
        (rf"a\n-I{HOME}/ann/x", r"a\n-I~/x"),
        (r"a\nC:\Users\ann", r"a\n~"),
        (rf"a\t/mnt/c{USERS}/ann/x", r"a\t~/x"),
        (f"file://localhost{HOME}/ann/x", "file://localhost~/x"),
        (f"file://localhost/C:{USERS}/ann/x", "file://localhost~/x"),
        (f"file://localhost/mnt/c{USERS}/ann/x", "file://localhost~/x"),
    ],
)
def test_the_home_folder_at_the_start_of_a_path_becomes_a_tilde(text, short):
    assert shorten_home(text) == short


@pytest.mark.parametrize("lead", list(" \n\t\"'`=([{,;:"), ids=repr)
def test_an_option_after_each_start_of_a_word_is_read(lead):
    assert shorten_home(f"{lead}-I/home/ann") == f"{lead}-I~"


@pytest.mark.parametrize(
    "text",
    [
        "https://example.org/home/ann",
        "https://example.org:8080/home/ann",
        "https://example.org/c/Users/ann",
        "https://example.org/app/#/home/ann",
        "https://example.org/api-/home/ann",
        "/srv/home/ann",
        "docs/home/ann",
        "./home/ann",
        "~/home/ann",
        "//home/ann",
        "/homework/ann",
        "/home/",
        "/home/<name>/x",
        "GET /users/42",
        "/c/users/42",
        f"{USERS}/Shared/x",
        "/home/public",
        r"C:\Users\Public\x",
        r"C:\Users\Default\x",
        r"C:\Users\All Users\x",
        r"abcC:\Users\ann",
        "the home of the users",
        f"${{ROOT}}{HOME}/ann/x",
        "$(pwd)/home/ann",
        f"f'{{base}}{HOME}/feed'",
        "arr[0]/home/ann",
        "%ROOT%/home/ann",
        f"{HOME}/${{USER}}/x",
        "/home/$(whoami)",
        "/home/$USER",
        "/Users/%s",
        r"C:\Users\%USERNAME%\x",
        "-I${ROOT}/home/ann",
        "-L$(pwd)/home/ann",
        f"-I{HOME}/${{USER}}/inc",
        "-w/home/$(whoami)",
        "-v${PWD}/home/ann:/x",
        "${ROOT}-I/home/ann",
        "my-I/home/ann",
        "https://example.org/x-I/home/ann",
        "https://example.org/-I/home/ann",
        "-isystem/home/ann",
        r"-IC:\Users\%USERNAME%\inc",
        r"a\n${ROOT}/home/ann",
        rf"a\t{HOME}/${{USER}}",
        f"file://localhost{HOME}/${{USER}}/x",
        "https://localhost/home/ann",
        "file://example.org/home/ann",
    ],
)
def test_a_path_that_is_no_home_folder_stays(text):
    assert shorten_home(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "home " + "/" * 200_000,
        "/home/" + "/" * 200_000,
        "/home/" * 33_000,
        "/home/" + "a." * 100_000,
        "users C:" + "\\" * 200_000,
        "C:\\Users\\" + "a" * 200_000,
        "C:\\Users\\" + "a " * 100_000,
        "C:\\Users\\a " * 17_000,
        '"C:\\Users\\a b c d e ' * 10_000,
        "a:" * 100_000 + "users",
        "-I/home/" * 25_000,
        "-I" * 100_000 + "home",
        "\\n/home/$" * 22_000,
        "${x}/home/" * 20_000,
        "file://localhost/home/" * 10_000,
        "/home/$" + "a" * 200_000,
    ],
)
def test_a_long_hostile_note_takes_a_linear_time(text):
    assert cpu_seconds(partial(shorten_home, text)) < 3.0


def test_a_note_without_the_words_of_a_home_folder_is_not_searched(monkeypatch):
    monkeypatch.setattr(home_paths, "_HOME", None)

    assert shorten_home("/srv/app/x" * 100) == "/srv/app/x" * 100


def test_the_path_is_shortened_in_a_copy_of_a_row_of_another_member():
    theirs_row = {"userId": ANN, "content": f"{HOME}/ann/x", "knowledgeType": "decision"}
    mine_row = {"userId": BOB, "content": f"{HOME}/bob/x", "knowledgeType": None}
    plain = {"userId": ANN, "content": "no path", "knowledgeType": "decision"}

    rows = pooled_rows(
        [theirs_row, mine_row, plain], user_id=[BOB, ANN], project=None, authorized=None
    )

    assert [row["content"] for row in rows] == ["~/x", f"{HOME}/bob/x", "no path"]
    assert rows[1] is mine_row and rows[2] is plain
    assert theirs_row["content"] == f"{HOME}/ann/x"


async def test_a_shared_note_is_short_in_each_output_and_stored_as_before(
    db_session, monkeypatch, capsys
):
    await setup(db_session, rows=False)
    await _seed(
        db_session,
        _noted(THEIRS, ANN, f"{HOME}/ann/work/a.py"),
        _noted(MINE, BOB, f"{HOME}/bob/work/b.py"),
    )

    tool = await tool_recall()
    reply = await ask()
    replayed = await ask(later=True, is_side_request=True)
    hopped = (await hop(reply, pin=None)).rendered or ""
    hooked = await _hook_output(monkeypatch, capsys, "/work/alpha")

    items = {item["shared"]: item["content"] for item in tool["items"]}
    assert "~/work/a.py" in items[True] and f"{HOME}/bob/work/b.py" in items[False]
    outputs = {
        "formatted": tool["formatted"],
        "block": sent(reply),
        "saved": saved(),
        "replayed": sent(replayed),
        "hop": hopped,
        "hook": hooked,
    }
    for name, text in outputs.items():
        assert "~/work/a.py" in text, name
        assert "/home/ann" not in text, name
        assert f"{HOME}/bob/work/b.py" in text, name
    async with get_memory_sessionmaker()() as session:
        stored = await session.scalars(
            select(SessionMemory.content).where(SessionMemory.userId == ANN)
        )
        assert f"{HOME}/ann/work/a.py" in stored.one()


def _noted(marker: str, user_id: str, path: str) -> dict[str, Any]:
    row = _row(marker, user_id=user_id, session_id=f"s-{user_id}")
    return row | {"content": f"{QUESTION} note zq-{marker} in {path}"}
