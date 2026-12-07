"""The reserved database-name guard: the helper, its refusal set and every call site.

The shipped digest names no database, so these tests replace the pinned pairs with the pair of a
neutral prefix. The expected result is always what a lowercase ``startswith`` gives.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
import re
import time
from unittest.mock import MagicMock
from urllib.parse import quote, unquote

import pytest

from memtrunk_memory.shared import settings
from memtrunk_memory.shared.data_migration import MigrationRefused, check_endpoints
from memtrunk_memory.shared.platform import migrations
from memtrunk_memory.shared.settings import (
    MemorySettings,
    derive_memory_database_url,
    _reserved_window_in,
    is_reserved_database_name,
    reachable_database_names,
    refuse_reserved_database,
)

PREFIX = "reserved"
MESSAGE = "this database name is reserved and off-limits"


def _pair(prefix: str) -> tuple[int, str]:
    return len(prefix), hashlib.sha256(prefix.encode()).hexdigest()


@pytest.fixture
def reserved_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "RESERVED_DATABASE_PREFIXES", (_pair(PREFIX),))


def _postgres(database: str) -> str:
    return f"postgresql+asyncpg://u:p@localhost:5432/{database}"


def test_the_shipped_constant_holds_one_pair_of_eight_characters_and_a_sha256_digest() -> None:
    [(length, digest)] = settings.RESERVED_DATABASE_PREFIXES
    assert length == 8
    assert re.fullmatch(r"[0-9a-f]{64}", digest)


def test_the_shipped_pairs_equal_the_expected_value() -> None:
    """Change detector for the one value that no public test can derive from a name."""
    expected_sha256 = "0417ed8f6c040dfbef33db9ef6f907bfe663090d503c6845c5b22c5b5ec1fb44"
    assert settings.RESERVED_DATABASE_PREFIXES == ((8, expected_sha256),)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize(
    "name",
    [
        PREFIX,
        f"{PREFIX}_dev",
        f"{PREFIX}_memory",
        f"{PREFIX}x",
        PREFIX.upper(),
        PREFIX.capitalize(),
        "RESERVED_Dev",
        "rEsErVeD",
    ],
)
def test_a_name_that_starts_with_the_prefix_is_reserved_in_any_letter_case(name: str) -> None:
    assert is_reserved_database_name(name)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize(
    "name",
    ["", "r", PREFIX[:-1], f"my_{PREFIX}", f"x{PREFIX}", f" {PREFIX}", f'"{PREFIX}"', "memtrunk"],
)
def test_a_short_empty_embedded_or_padded_name_is_not_reserved(name: str) -> None:
    assert not is_reserved_database_name(name)
    assert name.lower().startswith(PREFIX) is False


def _generated_names() -> list[str]:
    rng = random.Random(7)
    ascii_letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_- \"'%"
    names = [
        "".join(rng.choice(ascii_letters) for _ in range(rng.randrange(0, 16))) for _ in range(150)
    ]
    names += [
        "".join(chr(rng.randrange(0x110000)) for _ in range(rng.randrange(0, 12)))
        for _ in range(150)
    ]
    folding = "rRsSeEvVdD\u0130K\u212a\ud800"
    names += ["".join(rng.choices(folding, k=rng.randrange(0, 14))) for _ in range(100)]
    for _ in range(100):
        index = rng.randrange(len(PREFIX))
        changed = PREFIX[:index] + rng.choice(ascii_letters + "\u0130\u212a") + PREFIX[index + 1 :]
        names += [changed, changed.upper(), changed + "_dev"]
    for _ in range(60):
        cased = "".join(rng.choice((c, c.upper())) for c in PREFIX)
        names.append(cased + "".join(rng.choices(ascii_letters, k=rng.randrange(0, 8))))
    for cut in range(len(PREFIX) + 1):
        names += [PREFIX[:cut], PREFIX[cut:], PREFIX[:cut].upper(), f"{PREFIX[:cut]}\u0130"]
    for pad in (" ", "_", '"', "\u00a0", "\u200b", "\ud800", "\u0130", "\u0307"):
        names += [pad + PREFIX, PREFIX + pad, pad + PREFIX + pad, pad + PREFIX.upper()]
    return names


@pytest.mark.usefixtures("reserved_prefix")
def test_the_helper_agrees_with_a_lowercase_prefix_test_on_generated_names() -> None:
    names = _generated_names()
    assert len(set(names)) >= 200
    expected = [name.lower().startswith(PREFIX) for name in names]
    assert [is_reserved_database_name(name) for name in names] == expected
    assert sum(expected) >= 50
    assert not all(expected)


@pytest.mark.parametrize("prefix", ["i\u0307i\u0307", "x\u00e9\u00fc", "\u00df\u00df\u00df"])
def test_the_helper_agrees_with_a_lowercase_prefix_test_for_a_prefix_that_is_not_ascii(
    monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    monkeypatch.setattr(settings, "RESERVED_DATABASE_PREFIXES", (_pair(prefix),))
    names = [
        "\u0130\u0130",
        "\u0130\u0130x",
        "\u0130",
        "\u0130\u0130".upper(),
        f"{prefix}_dev",
        prefix.upper(),
        prefix[:-1],
        f"a{prefix}",
        "x\u00c9\u00dc",
        "x\u00c9\u00dcz",
        "\u1e9e\u1e9e\u1e9e",
        "SS",
        "",
    ]
    assert any(name.lower().startswith(prefix) for name in names)
    assert [is_reserved_database_name(name) for name in names] == [
        name.lower().startswith(prefix) for name in names
    ]


def test_a_name_with_a_lone_surrogate_is_never_reserved_and_never_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "RESERVED_DATABASE_PREFIXES", (_pair(PREFIX),))
    assert not is_reserved_database_name("\ud800" + PREFIX)
    assert not is_reserved_database_name(PREFIX[:3] + "\ud800" + PREFIX[3:])
    assert is_reserved_database_name(PREFIX + "\ud800")


def test_a_name_that_starts_with_any_pinned_prefix_is_reserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "RESERVED_DATABASE_PREFIXES", (_pair(PREFIX), _pair("banned")))
    names = [PREFIX, "banned_dev", "BANNED", "ban", "other", "", "banner", "reserve"]
    assert [is_reserved_database_name(name) for name in names] == [
        name.lower().startswith((PREFIX, "banned")) for name in names
    ]


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("database", [PREFIX, f"{PREFIX}_dev", PREFIX.upper(), "Reserved_Memory"])
@pytest.mark.parametrize("scheme", ["postgresql", "postgresql+asyncpg", "postgresql+psycopg"])
def test_the_guard_refuses_a_postgresql_url_of_a_reserved_name(scheme: str, database: str) -> None:
    with pytest.raises(ValueError, match=re.escape(MESSAGE)) as raised:
        refuse_reserved_database(f"{scheme}://u:p@h:5432/{database}?sslmode=require")
    assert repr(database) in str(raised.value)
    assert "p@h" not in str(raised.value)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize(
    "url",
    [
        f"sqlite+aiosqlite:///{PREFIX}.db",
        f"sqlite:///{PREFIX}_dev",
        "sqlite+aiosqlite:///:memory:",
        "postgresql+asyncpg://u:p@h/",
        "postgresql+asyncpg://u:p@h",
        "postgresql+asyncpg://u:p@h/memtrunk_memory",
        f"postgresql+asyncpg://u:p@h/my_{PREFIX}",
        f"postgresql+asyncpg://u:p@h/%20{PREFIX}",
        "postgresql+asyncpg://u:p@h/reserve",
    ],
)
def test_the_guard_returns_every_other_url_unchanged(url: str) -> None:
    assert refuse_reserved_database(url) == url


@pytest.mark.usefixtures("reserved_prefix")
def test_a_derived_database_url_refuses_a_reserved_gateway_database() -> None:
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        derive_memory_database_url(_postgres(f"{PREFIX}_dev"))
    assert derive_memory_database_url(_postgres("gateway")).endswith("/gateway_memory")
    sqlite = f"sqlite+aiosqlite:///{PREFIX}.db"
    assert derive_memory_database_url(sqlite) == sqlite


@pytest.fixture
def clean_database_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DATABASE_URL",
        "DATABASE_DIRECT_URL",
        "MEMORY_DATABASE_URL",
        "MEMORY_DATABASE_DIRECT_URL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.usefixtures("reserved_prefix", "clean_database_env")
@pytest.mark.parametrize("field", ["memory_database_url", "database_url"])
def test_the_effective_memory_database_url_refuses_a_reserved_name(field: str) -> None:
    configured = MemorySettings(**{field: _postgres(PREFIX)})
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        configured.effective_memory_database_url


@pytest.mark.usefixtures("reserved_prefix", "clean_database_env")
@pytest.mark.parametrize("field", ["memory_database_direct_url", "memory_database_url"])
def test_the_effective_direct_database_url_refuses_a_reserved_name(field: str) -> None:
    configured = MemorySettings(**{field: _postgres(f"{PREFIX}_memory")})
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        configured.effective_memory_direct_database_url


@pytest.mark.usefixtures("reserved_prefix", "clean_database_env")
def test_the_effective_urls_of_a_sqlite_reserved_name_pass() -> None:
    url = f"sqlite+aiosqlite:///{PREFIX}.db"
    configured = MemorySettings(memory_database_url=url)
    assert configured.effective_memory_database_url == url
    assert configured.effective_memory_direct_database_url == url


@pytest.mark.usefixtures("reserved_prefix")
def test_the_migration_entry_refuses_a_reserved_name_before_any_connection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = MagicMock(side_effect=AssertionError("connected to a refused database"))
    monkeypatch.setattr(migrations, "create_async_engine", engine)
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        migrations._database_name(_postgres(f"{PREFIX}_dev"))
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        asyncio.run(migrations._ensure_database(_postgres(PREFIX.upper())))
    engine.assert_not_called()
    assert migrations._database_name(_postgres("memtrunk_memory")) == "memtrunk_memory"


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("role", ["source", "target"])
@pytest.mark.parametrize(
    "refused",
    [
        _postgres(PREFIX),
        _postgres(f"{PREFIX.upper()}_dev"),
        f"sqlite+aiosqlite:///{PREFIX}.db",
        f"sqlite:////tmp/data/{PREFIX}_memory.sqlite3",
    ],
)
def test_check_endpoints_refuses_a_reserved_label_on_either_side(role: str, refused: str) -> None:
    other = "sqlite+aiosqlite:///other.db"
    source, target = (refused, other) if role == "source" else (other, refused)
    with pytest.raises(MigrationRefused, match=re.escape(MESSAGE)) as raised:
        check_endpoints(source, target)
    assert str(raised.value).startswith(f"refusing {role} database ")


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize(
    ("source", "target"),
    [
        (_postgres("gateway"), _postgres("memtrunk_memory")),
        ("sqlite+aiosqlite:///a.db", "sqlite+aiosqlite:///b.db"),
        (_postgres(f"my_{PREFIX}"), _postgres(PREFIX[:-1])),
        (f"sqlite:///x/{PREFIX}/data.db", f"sqlite:///x/ {PREFIX}.db"),
    ],
)
def test_check_endpoints_accepts_other_labels(source: str, target: str) -> None:
    check_endpoints(source, target)


SCHEMES = ("postgresql+asyncpg", "postgresql+psycopg", "postgresql+psycopg2")


def _encoded(name: str) -> str:
    return f"%{ord(name[0]):02X}{name[1:]}"


def _reaching_urls(name: str) -> list[str]:
    tails = [
        f"/safe?database={name}",
        f"/safe?dbname={name}",
        f"/safe?database=other&dbname={name}",
        f"/safe?dbname=other&database={name}",
        f"/safe?database={name}&database=other",
        f"/safe?database=other&database={name}",
        f"/safe?database={_encoded(name)}",
        f"/safe?%64atabase={name}",
        f"/safe?database={name.upper()}",
        f"/?database={name}",
        f"/?dbname={name}",
        f"?dbname={name}",
        f"/safe?dsn=postgresql://h/{name}",
        f"/?dsn=postgresql://h/{name}",
        f"/?dsn=postgresql://h/{_encoded(name)}",
        f"/?dsn=postgresql://h/%25{ord(name[0]):02X}{name[1:]}",
        f"/?dsn=postgres://h1,h2:5433/{name}?sslmode=require",
        f"/?dsn=postgresql://h/safe%3Fdbname%3D{name}",
        f"/?dsn=dbname%3D{name}",
        f"/?dsn=host%3Dh%20dbname%3D%27{name}%27%20user%3Du",
        f"/?user={name}",
    ]
    return [f"{scheme}://u:p@h:5432{tail}" for scheme in SCHEMES for tail in tails] + [
        f"{scheme}://{name}:p@h:5432{tail}" for scheme in SCHEMES for tail in ("", "/")
    ]


def _passing_urls(name: str) -> list[str]:
    tails = [
        "/safe",
        "/safe?database=other",
        "/safe?dbname=other",
        "/safe?database=",
        f"/safe?DATABASE={name}",
        f"/safe?Dbname={name}",
        f"/safe?DBNAME={name}",
        "/safe?service=svc",
        "/safe?options=-cX%3D1",
        f"/safe?application_name={name}&host={name}",
        f"/safe?options=-c%20search_path%3D{name}",
        f"/safe?user={name}",
        "/safe?dsn=postgresql://h/safe",
        "/?dsn=postgresql://h/safe?dbname=other",
        "/?dsn=dbname%3Dsafe",
        "/?dsn=postgresql://h/",
        "/?dsn=host%3Dh",
    ]
    return [f"{scheme}://u:p@h:5432{tail}" for scheme in SCHEMES for tail in tails] + [
        f"{scheme}://{name}:p@h:5432/safe" for scheme in SCHEMES
    ]


REACHING = _reaching_urls(PREFIX)
PASSING = _passing_urls(PREFIX)


def test_the_query_forms_of_the_reserved_name_are_many() -> None:
    assert len(REACHING) >= 60 and len(set(REACHING)) == len(REACHING)
    assert len(PASSING) >= 50 and len(set(PASSING)) == len(PASSING)


@pytest.mark.parametrize(
    ("url", "names"),
    [
        (_postgres("safe"), ("safe",)),
        (f"{_postgres('safe')}?database=a&database=b&dbname=c", ("safe", "a", "b", "c")),
        ("postgresql://usr@h", ("usr",)),
        ("postgresql://usr@h/?user=q", ("usr", "q")),
        ("postgresql://h/safe?DATABASE=x&options=-cX%3D1&service=s", ("safe",)),
        ("postgresql://h", ()),
        ("sqlite:///a.db?database=x", ()),
        ("mysql://u@h/db?database=x", ()),
    ],
)
def test_the_reachable_names_of_a_url(url: str, names: tuple[str, ...]) -> None:
    assert reachable_database_names(url) == names


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("url", REACHING)
def test_the_guard_refuses_a_reserved_name_that_a_query_or_a_dsn_reaches(url: str) -> None:
    with pytest.raises(ValueError, match=re.escape(MESSAGE)) as raised:
        refuse_reserved_database(url)
    assert "'" in str(raised.value)
    assert "p@h" not in str(raised.value)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("url", PASSING)
def test_the_guard_returns_a_safe_path_with_a_safe_query_unchanged(url: str) -> None:
    assert refuse_reserved_database(url) == url
    assert derive_memory_database_url(url)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize(
    ("tail", "shown"),
    [
        (f"/safe?database={PREFIX}_dev", f"{PREFIX}_dev"),
        (f"/safe?dbname={PREFIX}_dev", f"{PREFIX}_dev"),
        (f"/?dsn=postgresql://h/{PREFIX}_dev", PREFIX),
        (f"/?dsn=dbname%3D{PREFIX}_dev", PREFIX),
        (f"/?dsn=postgresql://u:secret@h/{PREFIX}_dev", PREFIX),
    ],
)
def test_the_error_names_the_refused_value_and_nothing_else(tail: str, shown: str) -> None:
    with pytest.raises(ValueError) as raised:
        refuse_reserved_database(f"postgresql+asyncpg://u:secret@h{tail}")
    assert str(raised.value) == f"refusing database {shown!r}: {MESSAGE}"


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize(
    "url", [f"sqlite+aiosqlite:///safe.db?database={PREFIX}", f"sqlite:///x?dbname={PREFIX}"]
)
def test_a_sqlite_url_with_a_reserved_query_still_passes_the_settings_guard(url: str) -> None:
    assert refuse_reserved_database(url) == url
    assert derive_memory_database_url(url) == url


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("url", REACHING)
def test_a_derived_database_url_refuses_a_reserved_query_name(url: str) -> None:
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        derive_memory_database_url(url)


@pytest.mark.usefixtures("reserved_prefix", "clean_database_env")
@pytest.mark.parametrize("url", REACHING[::3])
@pytest.mark.parametrize(
    ("field", "attribute"),
    [
        ("memory_database_url", "effective_memory_database_url"),
        ("database_url", "effective_memory_database_url"),
        ("memory_database_direct_url", "effective_memory_direct_database_url"),
        ("memory_database_url", "effective_memory_direct_database_url"),
        ("database_direct_url", "effective_memory_direct_database_url"),
    ],
)
def test_every_effective_url_path_refuses_a_reserved_query_name(
    field: str, attribute: str, url: str
) -> None:
    configured = MemorySettings(**{field: url})
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        getattr(configured, attribute)


@pytest.mark.usefixtures("reserved_prefix", "clean_database_env")
@pytest.mark.parametrize("url", PASSING[::4])
def test_every_effective_url_path_passes_a_safe_query(url: str) -> None:
    assert MemorySettings(memory_database_url=url).effective_memory_database_url == url
    assert MemorySettings(memory_database_url=url).effective_memory_direct_database_url == url
    assert MemorySettings(database_url=url).effective_memory_database_url


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("url", REACHING)
def test_the_migration_entry_refuses_a_reserved_query_name_before_any_connection(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    engine = MagicMock(side_effect=AssertionError("connected to a refused database"))
    monkeypatch.setattr(migrations, "create_async_engine", engine)
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        migrations._database_name(url)
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        asyncio.run(migrations._ensure_database(url))
    engine.assert_not_called()


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("role", ["source", "target"])
@pytest.mark.parametrize("refused", REACHING)
def test_check_endpoints_refuses_a_reserved_query_name_on_either_side(
    role: str, refused: str
) -> None:
    other = "sqlite+aiosqlite:///other.db"
    source, target = (refused, other) if role == "source" else (other, refused)
    with pytest.raises(MigrationRefused, match=re.escape(MESSAGE)) as raised:
        check_endpoints(source, target)
    assert str(raised.value).startswith(f"refusing {role} database '")


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("safe", PASSING)
def test_check_endpoints_accepts_a_safe_path_with_a_safe_query(safe: str) -> None:
    other = "postgresql+asyncpg://u:p@elsewhere:5432/other"
    check_endpoints(safe, other)
    check_endpoints(other, safe)


@pytest.mark.usefixtures("reserved_prefix")
def test_check_endpoints_ignores_a_query_name_of_a_sqlite_url_and_keeps_its_label_rule() -> None:
    check_endpoints(f"sqlite:///a.db?database={PREFIX}", f"sqlite:///b.db?dbname={PREFIX}")
    with pytest.raises(MigrationRefused, match=re.escape(MESSAGE)):
        check_endpoints(f"sqlite:///{PREFIX}.db?database=safe", "sqlite:///b.db")


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("key", ["database", "dbname"])
def test_the_guard_agrees_with_a_lowercase_prefix_test_on_names_in_a_query(key: str) -> None:
    names = []
    for name in _generated_names():
        try:
            name.encode()
        except UnicodeEncodeError:
            continue
        names.append(name)
    refused = []
    for name in names:
        url = f"postgresql+asyncpg://u:p@h/safe?{key}={quote(name, safe='')}"
        try:
            refuse_reserved_database(url)
        except ValueError:
            refused.append(True)
        else:
            refused.append(False)
    assert refused == [name.lower().startswith(PREFIX) for name in names]
    assert sum(refused) >= 50


def _gap_urls(name: str) -> dict[str, list[str]]:
    asyncpg = "postgresql+asyncpg://h"
    libpq = "postgresql+psycopg://u:p@h:5432/safe"
    cut = f"{name[:3]}%s{name[3:]}"
    controls = {"tab": "%09", "lf": "%0A", "cr": "%0D"}
    return {
        "control characters in a dsn": [
            *(f"{asyncpg}/?dsn=postgresql://h2/{cut % c}" for c in controls.values()),
            *(f"{asyncpg}/?dsn=postgresql://h2/?us{c}er={name}" for c in controls.values()),
            *(f"{asyncpg}/?dsn=postgresql://h2/?dbn{c}ame={name}" for c in controls.values()),
            f"{asyncpg}/?dsn=postgresql://h2/?datab%0Aase={name}",
        ],
        "a user in a dsn": [
            f"{asyncpg}/?dsn=postgresql://{name}@h2/",
            f"{asyncpg}/?dsn=postgresql://{name}:pw@h2/",
            f"{asyncpg}/?dsn=postgresql://%{ord(name[0]):02X}{name[1:]}@h2/",
            f"{asyncpg}/?dsn=postgresql://h2/?user={name}",
            f"{asyncpg}/?dsn=user%3D{name}",
            f"{asyncpg}/?dsn=host%3Dh2%20user%3D%27{name}%27",
            f"postgresql+asyncpg://u:p@h:5432/?dsn=postgresql://{name}@h2/",
        ],
        "an odd key in libpq text": [
            f"{libpq}?dbname%20={name}",
            f"{libpq}?%20dbname={name}",
            f"{libpq}?dbname%09={name}",
            f"{libpq}?application_name%3Da%20dbname={name}",
            f"{libpq}?a%3Db%20dbname={name}",
            f"{libpq}?dbname%20={name}&dbname%20=other",
        ],
        "an escaped or glued dbname in a key/value dsn": [
            f"{asyncpg}/?dsn=dbname%3D{name[:3]}%5C{name[3:]}",
            f"{asyncpg}/?dsn=dbname%3D%27{name[:3]}%5C{name[3:]}%27",
            f"{asyncpg}/?dsn=host%3D%27h%27dbname%3D{name}",
            f"{asyncpg}/?dsn=host%3Dh%5C%20x%20dbname%3D{name}",
            f"{libpq}?dsn=host%3D%27h%27dbname%3D{name}",
        ],
    }


GAPS = _gap_urls(PREFIX)
GAP_URLS = [url for urls in GAPS.values() for url in urls]


def _gap_controls(name: str) -> list[str]:
    asyncpg = "postgresql+asyncpg://h"
    libpq = "postgresql+psycopg://u:p@h:5432/safe"
    return [
        f"{asyncpg}/?dsn=postgresql://h2/safe",
        f"{asyncpg}/?dsn=postgresql://h2/safe?user=u2",
        f"{asyncpg}/?dsn=user%3Du2%20dbname%3Dsafe",
        f"postgresql+asyncpg://{name}:p@h/safe",
        f"postgresql+asyncpg://u:{name}@h/safe",
        f"postgresql+asyncpg://u:p@{name}/safe",
        f"postgresql+asyncpg://u:{name}@h:5432/?dsn=postgresql://h2/safe",
        f"{libpq}?application_name={name}",
        f"{libpq}?options=-csearch_path%3D{name}",
        f"{libpq}?host=/var/run/{name}",
        f"{libpq}?application_name%3Da%20dbname=safe",
        f"{libpq}?dbname%20=safe",
        f"{asyncpg}/?dsn=postgresql://[h/safe",
    ]


GAP_CONTROLS = _gap_controls(PREFIX)


def test_every_gap_has_shapes() -> None:
    assert {name: len(urls) for name, urls in GAPS.items() if "parser" not in name} == {
        "control characters in a dsn": 10,
        "a user in a dsn": 7,
        "an odd key in libpq text": 6,
        "an escaped or glued dbname in a key/value dsn": 5,
    }


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("url", GAPS["control characters in a dsn"])
def test_the_guard_refuses_a_dsn_whose_url_parser_strips_a_control_character(url: str) -> None:
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        refuse_reserved_database(url)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("url", GAPS["a user in a dsn"])
def test_the_guard_refuses_a_reserved_user_in_a_dsn_when_no_database_is_named(url: str) -> None:
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        refuse_reserved_database(url)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("url", GAPS["an odd key in libpq text"])
def test_the_guard_refuses_a_query_key_that_injects_a_dbname_into_libpq_text(url: str) -> None:
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        refuse_reserved_database(url)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("url", GAPS["an escaped or glued dbname in a key/value dsn"])
def test_the_guard_refuses_an_escaped_or_glued_dbname_in_a_key_value_dsn(url: str) -> None:
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        refuse_reserved_database(url)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("url", GAP_CONTROLS)
def test_a_gap_control_still_passes_every_call_site(url: str) -> None:
    assert refuse_reserved_database(url) == url
    assert derive_memory_database_url(url)
    check_endpoints(url, "postgresql+asyncpg://u:p@elsewhere:5432/other")
    check_endpoints("postgresql+asyncpg://u:p@elsewhere:5432/other", url)


def _assert_refused_at_each_call_site(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    engine = MagicMock(side_effect=AssertionError("connected to a refused database"))
    monkeypatch.setattr(migrations, "create_async_engine", engine)
    other = "postgresql+asyncpg://u:p@elsewhere:5432/other"
    for call in (derive_memory_database_url, migrations._database_name):
        with pytest.raises(ValueError, match=re.escape(MESSAGE)):
            call(url)
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        asyncio.run(migrations._ensure_database(url))
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        MemorySettings(memory_database_url=url).effective_memory_database_url
    for source, target in ((url, other), (other, url)):
        with pytest.raises(MigrationRefused, match=re.escape(MESSAGE)):
            check_endpoints(source, target)
    engine.assert_not_called()


@pytest.mark.usefixtures("reserved_prefix", "clean_database_env")
@pytest.mark.parametrize("url", GAP_URLS)
def test_a_gap_url_is_refused_at_each_call_site_before_any_connection(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    _assert_refused_at_each_call_site(monkeypatch, url)


ASYNCPG = "postgresql+asyncpg://h"
LIBPQ = "postgresql+psycopg://u:p@h:5432/safe"
OTHER = "postgresql+asyncpg://u:p@elsewhere:5432/other"
SKIPPED = ["\t", "\n", "\r", "\x0b", "\x0c", "\x00", "\x01", " ", "\\", "'", '"']


def _dsn_url(dsn: str, key: str = "dsn", base: str = ASYNCPG) -> str:
    return f"{base}/?{key}={quote(dsn, safe='')}"


def _pct(text: str, depth: int) -> str:
    encoded = "".join(f"%{ord(c):02X}" for c in text)
    for _ in range(depth - 1):
        encoded = quote(encoded, safe="")
    return encoded


def _parser_shapes(name: str) -> list[str]:
    leading = [
        f"{c}postgresql://h/{name}" for c in ("\x20", "\n", "\t", "\x0c", "\x0b", "\x00", "\x01")
    ]
    inside = [f"post{c}gresql://h/{name}" for c in ("\t", "\n", "\r")]
    return [
        *leading,
        *inside,
        f"postgresql:/{name}",
        f"postgresql:{name}",
        f"postgresql:?database={name}",
        f"POSTGRESQL://h/{name}",
        f"PostgreSQL://h/{name}",
        f"postgres://h/{name}",
        f"postgresql://h1,h2:5433/{name}",
        f"postgresql://u:p@h1:1,h2:2/{name}?sslmode=require",
    ]


GAPS["a dsn that the driver parser still reads as a URI"] = [
    *(_dsn_url(dsn) for dsn in _parser_shapes(PREFIX)),
    _dsn_url(f"postgresql://h/{PREFIX}", key="conninfo", base=LIBPQ.rsplit("/", 1)[0]),
    _dsn_url(f"dbname={PREFIX}", key="conninfo", base=LIBPQ.rsplit("/", 1)[0]),
    _dsn_url(f"host=h dbname='{PREFIX}'", key="conninfo", base=LIBPQ.rsplit("/", 1)[0]),
]
GAP_URLS = [url for urls in GAPS.values() for url in urls]

BY_DESIGN = [
    f"{ASYNCPG}/safe?dsn=postgresql://{PREFIX}@h2/",
    f"{ASYNCPG}/safe?dsn=user%3D{PREFIX}",
    f"{ASYNCPG}/?dsn=postgresql://u:{PREFIX}@h2/safe",
    f"{ASYNCPG}/?dsn=postgresql://{PREFIX}.example.com/safe",
    f"{ASYNCPG}/?dsn=host%3D%27{PREFIX}%27%20dbname%3Dsafe",
    f"{ASYNCPG}/?dsn=application_name%3D{PREFIX}%20dbname%3Dsafe",
    f"{ASYNCPG}/?dsn=dbname%3Dsafe%20options%3D%27-csearch_path%3D{PREFIX}%27",
    f"{ASYNCPG}/?dsn=postgresql://[h/{PREFIX}",
    f"{LIBPQ}?x%20y={PREFIX}",
    f"{LIBPQ}?conninfo=application_name%3D{PREFIX}",
]


@pytest.mark.parametrize(
    ("url", "names"),
    [
        (f"{ASYNCPG}/?dsn=postgresql://h/{PREFIX}_dev", (PREFIX,)),
        (f"{ASYNCPG}/safe?dsn=postgresql://h/{PREFIX}", ("safe", PREFIX)),
        (f"{ASYNCPG}/?dsn=postgresql://h/{PREFIX}&conninfo=x%3D{PREFIX}", (PREFIX, PREFIX)),
        (f"{ASYNCPG}/?dsn=postgresql://h/safe", ()),
        (f"{ASYNCPG}/?dsn=postgresql://h/safe&dsn=postgresql://h/{PREFIX}", (PREFIX,)),
        (f"{ASYNCPG}/?dsn=postgresql://h/{PREFIX}&dsn=postgresql://h/safe", (PREFIX,)),
        (f"{ASYNCPG}/?conninfo=dbname%3Dsafe&conninfo=dbname%3D{PREFIX}", (PREFIX,)),
        (f"{ASYNCPG}/?conninfo=a%3D1&conninfo=b%3D2&conninfo=dbname%3D{PREFIX}", (PREFIX,)),
        (f"{LIBPQ}?a%20b={PREFIX}.{PREFIX}", ("safe", PREFIX)),
    ],
)
@pytest.mark.usefixtures("reserved_prefix")
def test_a_reserved_window_of_a_dsn_joins_the_reachable_names(
    url: str, names: tuple[str, ...]
) -> None:
    assert reachable_database_names(url) == names


def test_the_shapes_of_the_driver_parser_family_are_many() -> None:
    shapes = GAPS["a dsn that the driver parser still reads as a URI"]
    assert len(shapes) == len(_parser_shapes(PREFIX)) + 3 == 21
    assert len(set(GAP_URLS)) == len(GAP_URLS)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("url", GAPS["a dsn that the driver parser still reads as a URI"])
def test_the_guard_refuses_each_dsn_that_the_driver_parser_reads_as_a_uri(url: str) -> None:
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        refuse_reserved_database(url)


@pytest.mark.usefixtures("reserved_prefix", "clean_database_env")
@pytest.mark.parametrize(
    "url", [*GAPS["a dsn that the driver parser still reads as a URI"], *BY_DESIGN]
)
def test_a_late_gap_url_is_refused_at_each_call_site_before_any_connection(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    _assert_refused_at_each_call_site(monkeypatch, url)


LATER_VALUES = [
    f"{ASYNCPG}/?dsn=postgresql://h/safe&dsn=postgresql://h/{PREFIX}",
    f"{ASYNCPG}/?dsn=postgresql://h/safe&dsn=postgresql://h/other&dsn=postgresql://h/{PREFIX}",
    f"{LIBPQ}?conninfo=dbname%3Dsafe&conninfo=dbname%3D{PREFIX}",
    f"{LIBPQ}?dsn=host%3Dh&conninfo=postgresql://h/safe&conninfo=postgresql://h/{PREFIX}",
]


@pytest.mark.usefixtures("reserved_prefix", "clean_database_env")
@pytest.mark.parametrize("url", LATER_VALUES)
def test_a_reserved_name_in_a_later_value_of_a_repeated_key_is_refused_at_each_call_site(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    _assert_refused_at_each_call_site(monkeypatch, url)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("url", BY_DESIGN)
def test_a_reserved_name_anywhere_in_a_dsn_is_refused_by_design(url: str) -> None:
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        refuse_reserved_database(url)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize(
    "url",
    [
        f"{ASYNCPG}/?dsn=postgresql://h/safe?sslmode=require",
        f"{ASYNCPG}/?conninfo=host%3Dh%20dbname%3Dsafe",
        f"postgresql+asyncpg://{PREFIX}:p@h/safe",
        f"postgresql+asyncpg://u:{PREFIX}@h/safe?dsn=postgresql://h/safe",
        f"postgresql+asyncpg://u:p@{PREFIX}/safe",
        f"{LIBPQ}?application_name={PREFIX}&host=/var/run/{PREFIX}",
        f"{LIBPQ}?options=-csearch_path%3D{PREFIX}",
    ],
)
def test_a_reserved_name_outside_the_dsn_still_passes(url: str) -> None:
    assert refuse_reserved_database(url) == url
    check_endpoints(url, OTHER)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_a_name_percent_encoded_in_a_dsn_is_refused_up_to_three_rounds(depth: int) -> None:
    url = _dsn_url(f"postgresql://h/{_pct(PREFIX, depth)}")
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        refuse_reserved_database(url)


@pytest.mark.usefixtures("reserved_prefix")
def test_a_name_percent_encoded_four_times_in_a_dsn_passes() -> None:
    url = _dsn_url(f"postgresql://h/{_pct(PREFIX, 4)}")
    assert refuse_reserved_database(url) == url


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("skipped", ["\x0c", "\x00", "\x0b", "\x1f", "\x7f"])
def test_a_name_split_by_a_control_character_in_a_dsn_is_refused_though_a_driver_keeps_it(
    skipped: str,
) -> None:
    url = _dsn_url(f"postgresql://h/{PREFIX[:4]}{skipped}{PREFIX[4:]}")
    with pytest.raises(ValueError, match=re.escape(MESSAGE)):
        refuse_reserved_database(url)


@pytest.mark.usefixtures("reserved_prefix")
@pytest.mark.parametrize("kept", ["\u200b", "\u00ad", "\u2060", "\u00a0", "\ufeff"])
def test_a_name_split_by_a_character_that_a_driver_keeps_passes(kept: str) -> None:
    url = _dsn_url(f"postgresql://h/{PREFIX[:4]}{kept}{PREFIX[4:]}")
    assert refuse_reserved_database(url) == url


def _wrappers() -> list[str]:
    return [
        "postgresql://{n}@h/",
        "postgresql://u:p@{n}/x",
        "postgresql://h/{n}",
        "postgresql://h/?dbname={n}",
        "POSTGRES://h:5432/{n}?sslmode=x",
        "{n}",
        "dbname={n}",
        "host=h dbname='{n}'",
        "host='h'dbname={n}",
        "user={n} password=p",
        "postgresql:/{n}",
        "postgresql:{n}",
        "postgresql:?database={n}",
        "postgresql://h1,h2:5433/{n}",
        "x=y&z={n}",
    ]


def _reserved_forms(rng: random.Random) -> str:
    cased = "".join(rng.choice((c, c.upper())) for c in PREFIX)
    chars = list(cased)
    for _ in range(rng.randrange(0, 3)):
        chars.insert(rng.randrange(1, len(PREFIX)), rng.choice(SKIPPED))
    chars = [
        _pct(c, rng.randrange(1, 4)) if c.isalpha() and rng.random() < 0.3 else c for c in chars
    ]
    return "".join(chars) + rng.choice(["", "_dev", "x", "_memory"])


@pytest.mark.usefixtures("reserved_prefix")
def test_a_dsn_that_holds_a_reserved_name_in_any_generated_form_is_refused() -> None:
    rng = random.Random(11)
    leading = ["", " ", "\t", "\n", "\x0c", "\x00", "\x01", "\x0b"]
    refused = 0
    for _ in range(600):
        dsn = rng.choice(leading) + rng.choice(_wrappers()).format(n=_reserved_forms(rng))
        key = rng.choice(["dsn", "conninfo"])
        url = _dsn_url(dsn, key=key, base="postgresql+psycopg://u:p@h:5432")
        with pytest.raises(ValueError, match=re.escape(MESSAGE)):
            refuse_reserved_database(url)
        refused += 1
    assert refused == 600


@pytest.mark.usefixtures("reserved_prefix")
def test_a_dsn_built_from_text_without_a_reserved_name_passes() -> None:
    rng = random.Random(12)
    alphabet = "abcfghijklmnopqtuwxyzABCFGHIJKLMNOPQTUWXYZ0123456789_-.:"
    leading = ["", " ", "\t", "\n", "\x0c"]
    for _ in range(600):
        text = "".join(rng.choices(alphabet, k=rng.randrange(0, 20)))
        dsn = rng.choice(leading) + rng.choice(_wrappers()).format(n=text)
        url = _dsn_url(dsn, base="postgresql+psycopg://u:p@h:5432/safe")
        assert refuse_reserved_database(url) == url


def _oracle(text: str) -> bool:
    for _ in range(3):
        decoded = unquote(text)
        if decoded == text:
            break
        text = decoded
    normal = re.sub("[\x00-\x1f\x7f \\\\'\"]", "", text.lower())
    return any(is_reserved_database_name(window) for window in re.findall("(?=([a-z]{8}))", normal))


@pytest.mark.usefixtures("reserved_prefix")
def test_the_dsn_scan_agrees_with_the_helper_on_each_window_of_generated_text() -> None:
    rng = random.Random(13)
    texts = [_reserved_forms(rng) for _ in range(200)]
    texts += [
        "".join(chr(rng.randrange(0x20, 0x3000)) for _ in range(rng.randrange(0, 30)))
        for _ in range(200)
    ]
    texts += [PREFIX[:k] + "\u0130" + PREFIX[k:] for k in range(len(PREFIX))]
    texts += [f"{PREFIX[:k]}%{PREFIX[k:]}" for k in range(len(PREFIX))]
    texts += [t.upper() for t in texts[:50]] + [
        "",
        "%",
        "%%",
        "%25" * 5,
        "\ud800" + PREFIX,
        PREFIX + "\ud800",
    ]
    expected = [_oracle(text) for text in texts]
    assert [_reserved_window_in(text) is not None for text in texts] == expected
    assert 0 < sum(expected) < len(texts)
    words = ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=8)) for _ in range(20_000)]
    assert PREFIX not in words
    assert _reserved_window_in(" ".join(words)) is None


@pytest.mark.usefixtures("reserved_prefix")
def test_a_long_dsn_of_odd_shapes_gives_the_right_result() -> None:
    rng = random.Random(14)
    patterned = ("abcdefghi'\\" * 100_000)[:1_000_000]
    quoted = "a" * 900_000 + "'" * 50_000 + "\\" * 50_000
    letters = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=1_000_000))
    for text in (patterned, quoted, letters, "%" * 1_000_000, "%25" * 333_333):
        assert _reserved_window_in(text) is None
    assert _reserved_window_in(letters + PREFIX) == PREFIX
    assert _reserved_window_in(PREFIX + quoted) == PREFIX


def _best_time(text: str) -> float:
    _reserved_window_in(text)
    return min(_timed(text) for _ in range(3))


def _timed(text: str) -> float:
    started = time.perf_counter()
    assert _reserved_window_in(text) is None
    return time.perf_counter() - started


@pytest.mark.usefixtures("reserved_prefix")
def test_the_scan_time_of_a_long_dsn_grows_in_proportion_to_its_size() -> None:
    rng = random.Random(15)
    small = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=100_000))
    large = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=400_000))
    assert _best_time(large) < 8 * _best_time(small) + 0.05
