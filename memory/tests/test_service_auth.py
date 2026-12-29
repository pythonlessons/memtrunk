"""Who may call the standalone service: gateway bearer tokens and service-owned API keys."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import pytest
from sqlalchemy import select

from memtrunk_memory import auth
from memtrunk_memory.admin.registry import ADMIN_OPERATIONS
from memtrunk_memory.shared.models import MemoryServiceApiKey
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker
from memtrunk_memory.shared.settings import MemorySettings, parse_service_auth_tokens
from tests.service_support import AUTH, TOKEN, ServiceFactory
from tests.settings_support import reset_settings_caches

_NO_PARAMS: dict[str, Any] = {}


def _admin_routes() -> list[tuple[str, str]]:
    return [
        (
            op.method.upper(),
            op.path.replace("{job_id}", "1").replace("{labelId}", "1").replace("{user_id}", "u"),
        )
        for op in ADMIN_OPERATIONS.values()
    ]


_META = (
    "/v1/admin/observability/snapshot",
    "/v1/admin/meta/settings-snapshot",
    "/v1/admin/meta/dedup-thresholds",
    "/v1/admin/meta/purge-tables",
    "/v1/admin/meta/summarizer-meta",
    "/v1/admin/meta/worker-labels",
    "/v1/admin/meta/pending-endpoints",
)

_GATEWAY_ONLY_ROUTES = [
    ("GET", "/metrics"),
    ("POST", "/v1/recall"),
    ("POST", "/v1/live-sessions"),
    ("POST", "/v1/hop"),
    ("POST", "/v1/capture"),
    ("POST", "/v1/capture/excerpts"),
    ("POST", "/v1/docs/sync"),
    ("PUT", "/v1/principals/u"),
    ("DELETE", "/v1/principals/u"),
    ("PUT", "/v1/principals/orgs/o"),
    ("DELETE", "/v1/principals/orgs/o"),
    ("POST", "/v1/principals/prune"),
    ("PUT", "/v1/policy"),
    ("GET", "/v1/project-sources"),
    ("PUT", "/v1/project-sources"),
    ("GET", "/v1/events"),
    ("POST", "/v1/events/ack"),
    ("POST", "/v1/admin/meta/store-endpoint"),
    *(("GET", path) for path in _META),
    *_admin_routes(),
]
_STANDALONE_ROUTES = [("POST", "/v1/ingest"), ("POST", "/mcp")]


@pytest.mark.parametrize(("method", "path"), [*_GATEWAY_ONLY_ROUTES, *_STANDALONE_ROUTES])
async def test_service_requires_bearer(
    make_service: ServiceFactory, method: str, path: str
) -> None:
    client = await make_service()
    assert (await client.request(method, path)).status_code == 401
    wrong = await client.request(method, path, headers={"Authorization": "Bearer nope"})
    assert wrong.status_code == 401
    basic = await client.request(method, path, headers={"Authorization": f"Basic {TOKEN}"})
    assert basic.status_code == 401


async def test_healthz_is_open_and_names_the_process(make_service: ServiceFactory) -> None:
    client = await make_service(role="api")
    response = await client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["role"] == "api"
    assert body["status"] == "ok"
    assert TOKEN not in response.text


async def test_every_gateway_route_is_mounted_and_not_a_404(make_service: ServiceFactory) -> None:
    client = await make_service()
    for method, path in _GATEWAY_ONLY_ROUTES:
        response = await client.request(method, path, headers=AUTH)
        assert response.status_code not in (404, 405), (method, path, response.status_code)


async def test_a_service_without_any_token_answers_503_not_open(
    make_service: ServiceFactory,
) -> None:
    client = await make_service(MEMORY_SERVICE_AUTH_TOKEN="")
    for method, path in (
        ("GET", "/metrics"),
        ("POST", "/v1/recall"),
        ("GET", "/v1/admin/meta/purge-tables"),
    ):
        assert (await client.request(method, path, headers=AUTH)).status_code == 503
    assert (await client.get("/healthz")).status_code == 200


async def test_named_tokens_rotate_beside_the_legacy_one(make_service: ServiceFactory) -> None:
    client = await make_service(
        MEMORY_SERVICE_AUTH_TOKENS="gateway-a:tok-a, gateway-b:tok-b:with-colon"
    )
    for token in (TOKEN, "tok-a", "tok-b:with-colon"):
        ok = await client.get("/metrics", headers={"Authorization": f"Bearer {token}"})
        assert ok.status_code == 200, token
    assert (
        await client.get("/metrics", headers={"Authorization": "Bearer tok-b"})
    ).status_code == 401


async def test_tokens_are_compared_in_constant_time_against_every_configured_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compared: list[bytes] = []
    real = auth.hmac.compare_digest

    def spy(a: bytes, b: bytes) -> bool:
        compared.append(b)
        return real(a, b)

    monkeypatch.setattr(auth.hmac, "compare_digest", spy)
    assert auth.match_token("one", {"a": "one", "b": "two", "c": "three"}) == "a"
    assert compared == [b"one", b"two", b"three"]


@pytest.mark.parametrize(
    "raw", ["secret-without-name", "name:", ":secret-token", "a:secret-1,a:secret-2"]
)
def test_a_malformed_token_list_refuses_boot_without_echoing_a_token(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setenv("MEMORY_SERVICE_AUTH_TOKENS", raw)
    with pytest.raises(ValueError) as excinfo:
        MemorySettings()
    assert "memory_service_auth_tokens" in str(excinfo.value)
    assert "secret" not in str(excinfo.value)


def test_the_token_list_parses_names_and_keeps_colons_in_tokens() -> None:
    assert parse_service_auth_tokens("") == {}
    assert parse_service_auth_tokens(" a:1 , b:x:y ,") == {"a": "1", "b": "x:y"}


async def test_service_api_key_hashed_prefixed_shown_once(db_engine) -> None:
    created = await auth.create_service_api_key(user_id="user-1", name="laptop")
    raw = created.key
    assert raw.startswith("mk_") and len(raw) > 40
    async with get_memory_sessionmaker()() as session:
        rows = list(await session.scalars(select(MemoryServiceApiKey)))
    assert len(rows) == 1
    row = rows[0]
    assert row.keyHash == hashlib.sha256(raw.encode()).hexdigest()
    assert row.keyPrefix == raw[:11] and raw != row.keyPrefix
    assert raw not in repr(vars(row)) and raw not in str(row.keyHash)
    assert row.userId == "user-1" and sorted(row.scopes) == ["ingest", "mcp"]
    listed = await auth.list_service_api_keys()
    assert [(k.id, k.key_prefix, k.user_id, k.name) for k in listed] == [
        (row.id, row.keyPrefix, "user-1", "laptop")
    ]
    assert (
        raw not in repr(listed)
        and not hasattr(listed[0], "key")
        and not hasattr(listed[0], "key_hash")
    )
    assert (await auth.resolve_service_api_key(raw)).id == row.id
    assert await auth.resolve_service_api_key(raw + "x") is None
    assert await auth.resolve_service_api_key(row.keyPrefix) is None


async def test_a_revoked_key_stops_resolving_and_keeps_its_row(db_engine) -> None:
    created = await auth.create_service_api_key(user_id="u", scopes=("mcp",))
    assert await auth.revoke_service_api_key(created.record.id) is True
    assert await auth.resolve_service_api_key(created.key) is None
    assert await auth.revoke_service_api_key(created.record.id) is False
    assert await auth.revoke_service_api_key(999) is False
    (record,) = await auth.list_service_api_keys()
    assert record.revoked_at is not None


async def test_resolving_a_key_stamps_last_used_once_a_minute(db_engine) -> None:
    created = await auth.create_service_api_key(user_id="u")
    assert (await auth.list_service_api_keys())[0].last_used_at is None
    await auth.resolve_service_api_key(created.key)
    first = (await auth.list_service_api_keys())[0].last_used_at
    assert first is not None
    await auth.resolve_service_api_key(created.key)
    assert (await auth.list_service_api_keys())[0].last_used_at == first


@pytest.mark.parametrize(
    "kwargs",
    [{"user_id": " "}, {"user_id": "u", "scopes": ()}, {"user_id": "u", "scopes": ("admin",)}],
)
async def test_a_key_needs_a_user_and_known_scopes(db_engine, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        await auth.create_service_api_key(**kwargs)
    assert await auth.list_service_api_keys() == []


async def test_a_service_key_reaches_only_its_own_scopes(make_service: ServiceFactory) -> None:
    client = await make_service()
    mcp_only = await auth.create_service_api_key(user_id="u", scopes=("mcp",))
    headers = {"Authorization": f"Bearer {mcp_only.key}"}
    assert (await client.post("/v1/ingest", headers=headers, json={})).status_code == 403
    assert (await client.post("/mcp", headers=headers, json=[])).status_code == 200
    for method, path in (("GET", "/metrics"), ("POST", "/v1/recall"), ("GET", "/v1/events")):
        assert (await client.request(method, path, headers=headers)).status_code == 401, path


async def test_a_revoked_key_is_a_401_on_the_routes_it_used_to_reach(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    created = await auth.create_service_api_key(user_id="u")
    headers = {"Authorization": f"Bearer {created.key}"}
    assert (await client.post("/mcp", headers=headers, json=[])).status_code == 200
    await auth.revoke_service_api_key(created.record.id)
    assert (await client.post("/mcp", headers=headers, json=[])).status_code == 401


def test_the_settings_cache_picks_up_a_token_added_later(monkeypatch: pytest.MonkeyPatch) -> None:
    assert auth.configured_tokens() == {}
    monkeypatch.setenv("MEMORY_SERVICE_AUTH_TOKEN", "t")
    reset_settings_caches()
    assert auth.configured_tokens() == {"default": "t"}


_ACCENTED = "s\u00e9cret"
_NOT_UTF8 = "s\udcffcret"  # how os.environ reads the byte 0xFF


async def _get_metrics(client, value: bytes) -> int:
    headers = [(b"authorization", b"Bearer " + value)]
    return (await client.get("/metrics", headers=headers)).status_code


@pytest.mark.parametrize("setting", ["MEMORY_SERVICE_AUTH_TOKEN", "MEMORY_SERVICE_AUTH_TOKENS"])
@pytest.mark.parametrize(
    ("configured", "wire"),
    [
        (_ACCENTED, _ACCENTED.encode("latin-1")),
        (_ACCENTED, _ACCENTED.encode("utf-8")),
        (_NOT_UTF8, b"s\xffcret"),
    ],
    ids=["latin1", "utf8", "not_utf8"],
)
async def test_a_configured_token_that_is_not_ascii_admits_nobody(
    make_service: ServiceFactory, setting: str, configured: str, wire: bytes
) -> None:
    named = setting == "MEMORY_SERVICE_AUTH_TOKENS"
    env = {setting: f"bad:{configured}" if named else configured}
    env.setdefault("MEMORY_SERVICE_AUTH_TOKENS", "good:tok-good")
    client = await make_service(**env)
    assert await _get_metrics(client, wire) == 401
    assert await _get_metrics(client, b"nope") == 401
    assert await _get_metrics(client, (TOKEN if named else "tok-good").encode()) == 200
    key = (await auth.create_service_api_key(user_id="u")).key
    headers = {"Authorization": f"Bearer {key}"}
    assert (await client.post("/mcp", headers=headers, json=[])).status_code == 200


@pytest.mark.parametrize("pad", [b"\xa0", b"\x85"], ids=["nbsp", "nel"])
async def test_a_presented_value_that_is_not_ascii_is_refused(
    make_service: ServiceFactory, pad: bytes
) -> None:
    client = await make_service()
    key = (await auth.create_service_api_key(user_id="u")).key.encode()
    for value in (TOKEN.encode() + pad, pad + TOKEN.encode()):
        assert await _get_metrics(client, value) == 401, value
    headers = [(b"authorization", b"Bearer " + key + pad)]
    assert (await client.post("/mcp", headers=headers, json=[])).status_code == 401


async def test_ascii_padding_around_a_token_is_still_accepted(
    make_service: ServiceFactory,
) -> None:
    client = await make_service()
    assert await _get_metrics(client, b" \t" + TOKEN.encode() + b" \x1c") == 200


def test_a_configured_lone_surrogate_does_not_raise() -> None:
    assert auth.match_token("one", {"a": "x\ud800", "b": "one"}) == "b"


@pytest.mark.parametrize(
    ("env", "named_settings"),
    [
        ({}, []),
        ({"MEMORY_SERVICE_AUTH_TOKEN": _ACCENTED}, ["MEMORY_SERVICE_AUTH_TOKEN"]),
        ({"MEMORY_SERVICE_AUTH_TOKENS": f"a:{_NOT_UTF8}"}, ["MEMORY_SERVICE_AUTH_TOKENS"]),
        (
            {
                "MEMORY_SERVICE_AUTH_TOKEN": _NOT_UTF8,
                "MEMORY_SERVICE_AUTH_TOKENS": f"a:tok-a,b:{_ACCENTED}",
            },
            ["MEMORY_SERVICE_AUTH_TOKEN", "MEMORY_SERVICE_AUTH_TOKENS"],
        ),
    ],
    ids=["ascii", "single", "named", "both"],
)
async def test_start_warns_about_a_token_that_is_not_ascii_without_its_value(
    make_service: ServiceFactory,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    env: dict[str, str],
    named_settings: list[str],
) -> None:
    monkeypatch.setattr(logging.getLogger("memtrunk_memory"), "propagate", True)
    await make_service(**env)
    warnings = [m for m in caplog.messages if "not ASCII" in m]
    assert [m.split()[0] for m in warnings] == named_settings
    assert "cret" not in caplog.text and TOKEN not in caplog.text and "tok-a" not in caplog.text
