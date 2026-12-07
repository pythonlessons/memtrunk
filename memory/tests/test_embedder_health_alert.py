"""The embedder health alerts: the sampler records them in the event outbox, a failed event write
is retried on the next tick, and the two count knobs are safe to read and to write."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from memtrunk_memory import service_workers
from memtrunk_memory.api import MemoryActor, MemoryAdminError, memory_admin_call
from memtrunk_memory.clients.embedder_client import EmbedderEndpointConfig
from memtrunk_memory.observability import embedder_health_alert
from memtrunk_memory.repositories import embedder_health, events
from memtrunk_memory.shared import knob_store
from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

URL = "http://embedder.test:8080"
OTHER_URL = "http://other.test"
LINK = "#/system-health?tab=embedder"
THROTTLE_SEC = 12 * 3600
BUCKET = 1000
CONNECT_ERROR = "ConnectError: refused"
MIN_KEY = "embedderHealthMinConsecutiveFailures"
THROTTLE_KEY = "embedderHealthThrottleHours"


def _endpoint(url: str = URL) -> EmbedderEndpointConfig:
    return EmbedderEndpointConfig(url, "tok", None)


def _health(**over: Any) -> dict[str, Any]:
    return {
        "status": "ok",
        "latencyMs": 1.0,
        "model": "m",
        "dim": 384,
        "reranker": False,
        "rerankerModel": None,
        "rerankerEnabled": None,
        "version": "1",
        "lastError": None,
    } | over


def _unhealthy(last_error: str | None = CONNECT_ERROR) -> dict[str, Any]:
    return _health(status="unhealthy", lastError=last_error)


@pytest.fixture
def probe(db_engine, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """One configured endpoint whose probe answers whatever the test sets as ``return_value``."""
    spy = AsyncMock(return_value=_health())
    monkeypatch.setattr(service_workers, "effective_embedder_endpoints", lambda: [_endpoint()])
    monkeypatch.setattr(service_workers, "probe_embedder_health", spy)
    return spy


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Pin the throttle bucket: set ``bucket`` to move into another window."""
    pinned = SimpleNamespace(bucket=BUCKET, time=lambda: pinned.bucket * THROTTLE_SEC + 5.0)
    monkeypatch.setattr(embedder_health_alert, "time", pinned)
    return pinned


@pytest.fixture
def warn(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    spy = MagicMock()
    monkeypatch.setattr(service_workers.logger, "warn", spy)
    return spy


def _broken_sessionmaker() -> None:
    raise RuntimeError("outbox down")


@pytest.fixture
def outbox(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Make the next ``fail`` event writes fail inside ``emit_memory_event``, which then returns False."""
    state = SimpleNamespace(fail=0)
    real = embedder_health_alert.get_memory_sessionmaker

    def sessionmaker() -> Any:
        if state.fail > 0:
            state.fail -= 1
            return _broken_sessionmaker
        return real()

    monkeypatch.setattr(embedder_health_alert, "get_memory_sessionmaker", sessionmaker)
    return state


async def _tick(probe: AsyncMock, outcome: dict[str, Any], times: int = 1) -> None:
    probe.return_value = outcome
    for _ in range(times):
        await service_workers._sample_embedders()


async def _events() -> list[events.MemoryEventRecord]:
    return await events.list_unacked(get_memory_sessionmaker(), 100)


async def _row(url: str = URL):
    async with get_memory_sessionmaker()() as session:
        return await embedder_health.get_by_url(session, url)


async def test_one_failure_below_the_minimum_emits_nothing(probe, clock) -> None:
    await _tick(probe, _unhealthy())
    assert await _events() == []


async def test_the_minimum_emits_one_unhealthy_event(probe, clock) -> None:
    await _tick(probe, _unhealthy(), times=2)
    [event] = await _events()
    assert (event.kind, event.severity, event.audience) == (
        "embedder_unhealthy",
        "warning",
        "admins",
    )
    assert event.title == "Embedder unhealthy: embedder.test:8080"
    assert event.message == (
        "embedder.test:8080 has been unhealthy for 2 consecutive checks. Last error: ConnectError."
    )
    assert event.link == LINK
    assert event.metadata == {
        "host": "embedder.test:8080",
        "status": "unhealthy",
        "consecutiveFailures": 2,
    }
    assert event.dedupe_key == f"embedder_unhealthy:embedder.test:8080:{BUCKET}"


async def _ack_all() -> None:
    await events.ack(get_memory_sessionmaker(), [event.id for event in await _events()])


async def test_a_repeat_in_the_same_bucket_emits_nothing_after_the_gateway_acked(
    probe, clock
) -> None:
    await _tick(probe, _unhealthy(), times=2)
    assert len(await _events()) == 1
    await _ack_all()
    await _tick(probe, _unhealthy(), times=2)
    assert await _events() == []


async def test_the_next_bucket_emits_again(probe, clock) -> None:
    await _tick(probe, _unhealthy(), times=2)
    clock.bucket = BUCKET + 1
    await _tick(probe, _unhealthy())
    first, second = await _events()
    assert first.dedupe_key == f"embedder_unhealthy:embedder.test:8080:{BUCKET}"
    assert second.dedupe_key == f"embedder_unhealthy:embedder.test:8080:{BUCKET + 1}"
    assert second.metadata["consecutiveFailures"] == 3


async def test_ok_after_an_alert_emits_one_recovery_and_counts_it(probe, clock) -> None:
    await _tick(probe, _unhealthy(), times=2)
    await _tick(probe, _health())
    unhealthy, recovered = await _events()
    assert unhealthy.kind == "embedder_unhealthy"
    assert (recovered.kind, recovered.severity, recovered.audience) == (
        "embedder_recovered",
        "info",
        "admins",
    )
    assert recovered.title == "Embedder recovered: embedder.test:8080"
    assert recovered.message == "embedder.test:8080 is healthy again."
    assert recovered.link == LINK
    assert recovered.metadata == {
        "host": "embedder.test:8080",
        "status": "ok",
        "consecutiveFailures": 0,
    }
    row = await _row()
    assert recovered.dedupe_key == f"embedder_recovered:embedder.test:8080:{row.checkedAt}"
    assert row.recoveries == 1 and row.lastRecoveryAt is not None


async def test_a_second_ok_after_an_acked_recovery_emits_nothing(probe, clock) -> None:
    await _tick(probe, _unhealthy(), times=2)
    await _tick(probe, _health())
    await _ack_all()
    await _tick(probe, _health(), times=2)
    assert await _events() == []
    assert (await _row()).recoveries == 1


async def test_ok_without_a_prior_alert_emits_nothing(probe, clock) -> None:
    await _tick(probe, _health(), times=3)
    assert await _events() == []
    row = await _row()
    assert row.recoveries == 0 and row.lastRecoveryAt is None


async def test_failures_below_the_minimum_then_ok_is_no_recovery(probe, clock) -> None:
    await _tick(probe, _unhealthy())
    await _tick(probe, _health())
    assert await _events() == []
    assert (await _row()).recoveries == 0


async def test_alerts_off_emits_nothing_and_claims_nothing(probe, clock) -> None:
    await knob_store.set_knobs({"embedderHealthAlertsEnabled": False})
    await _tick(probe, _unhealthy(), times=3)
    await _tick(probe, _health())
    assert await _events() == []
    row = await _row()
    assert row.lastAlertBucket is None and row.recoveries == 0


async def test_the_minimum_knob_is_honoured(probe, clock) -> None:
    await knob_store.set_knobs({"embedderHealthMinConsecutiveFailures": 3})
    await _tick(probe, _unhealthy(), times=2)
    assert await _events() == []
    await _tick(probe, _unhealthy())
    assert len(await _events()) == 1


async def test_the_throttle_knob_sets_the_bucket_width(
    probe, monkeypatch: pytest.MonkeyPatch
) -> None:
    await knob_store.set_knobs({"embedderHealthThrottleHours": 1})
    monkeypatch.setattr(embedder_health_alert, "time", SimpleNamespace(time=lambda: 7200.5))
    await _tick(probe, _unhealthy(), times=2)
    [event] = await _events()
    assert event.dedupe_key == "embedder_unhealthy:embedder.test:8080:2"


async def test_a_disabled_embedder_emits_nothing(probe, clock) -> None:
    await _tick(probe, _health(status="disabled"), times=3)
    assert await _events() == []
    row = await _row()
    assert row.lastAlertBucket is None and row.recoveries == 0


async def test_the_text_never_carries_the_url_userinfo_path_or_query(
    probe, clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_url = "http://user:secret@embedder.test:8080/path?token=x"
    monkeypatch.setattr(
        service_workers, "effective_embedder_endpoints", lambda: [_endpoint(secret_url)]
    )
    await _tick(probe, _unhealthy(f"ConnectError: refused {secret_url}"), times=2)
    await _tick(probe, _health())
    unhealthy, recovered = await _events()
    for event in (unhealthy, recovered):
        flat = " ".join([event.title, event.message, str(event.metadata), event.dedupe_key])
        assert "embedder.test:8080" in flat
        for leaked in ("secret", "token=x", "http", "refused", "/path", "user"):
            assert leaked not in flat
    assert unhealthy.message.endswith("Last error: ConnectError.")


@pytest.mark.parametrize(
    "url", ["user:secret@weird", "http://secret@", "http://user:secret", "", "not a url"]
)
async def test_a_url_without_a_usable_host_shows_a_fixed_word(
    probe, clock, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    monkeypatch.setattr(service_workers, "effective_embedder_endpoints", lambda: [_endpoint(url)])
    await _tick(probe, _unhealthy(), times=2)
    [event] = await _events()
    assert event.title == "Embedder unhealthy: embedder"
    assert "secret" not in f"{event.message}{event.metadata}{event.dedupe_key}"


@pytest.mark.parametrize(
    ("last_error", "tail"),
    [
        ("ConnectError: refused", " Last error: ConnectError."),
        ("httpx.ConnectError: refused", " Last error: httpx.ConnectError."),
        (" ReadTimeout : slow", " Last error: ReadTimeout."),
        ("password is hunter2: refused", ""),
        ("hunter2 refused", ""),
        ("A" * 81 + ": refused", ""),
        ("Bearer abc123: refused", ""),
        (": refused", ""),
        ("", ""),
        (None, ""),
    ],
)
async def test_only_a_plain_error_type_reaches_the_message(
    probe, clock, last_error: str | None, tail: str
) -> None:
    await _tick(probe, _unhealthy(last_error), times=2)
    [event] = await _events()
    assert event.message == f"embedder.test:8080 has been unhealthy for 2 consecutive checks.{tail}"
    assert "hunter2" not in event.message and "abc123" not in event.message


async def test_one_endpoint_failing_in_the_evaluator_does_not_stop_the_next(
    probe, clock, warn, monkeypatch: pytest.MonkeyPatch
) -> None:
    await knob_store.set_knobs({"embedderHealthMinConsecutiveFailures": 1})
    monkeypatch.setattr(
        service_workers,
        "effective_embedder_endpoints",
        lambda: [_endpoint(f"{URL}/leaky?token=x"), _endpoint(OTHER_URL)],
    )
    real_claim = embedder_health.claim_unhealthy_alert

    async def claim(session: Any, url: str, bucket: str) -> bool:
        if "leaky" in url:
            raise RuntimeError(f"boom {url}")
        return await real_claim(session, url, bucket)

    monkeypatch.setattr(embedder_health, "claim_unhealthy_alert", claim)
    await _tick(probe, _unhealthy())
    [event] = await _events()
    assert event.title == "Embedder unhealthy: other.test"
    assert (await _row(f"{URL}/leaky?token=x")).status == "unhealthy"
    logged = " ".join(str(call.args[0]) for call in warn.call_args_list)
    assert "RuntimeError" in logged
    assert "boom" not in logged and "token" not in logged and "leaky" not in logged


async def test_a_cold_knob_cache_emits_nothing(
    probe, clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(embedder_health_alert, "ensure_loaded", AsyncMock())
    monkeypatch.setattr(embedder_health_alert, "knobs_loaded", lambda: False)
    await _tick(probe, _unhealthy(), times=3)
    assert await _events() == []
    assert (await _row()).lastAlertBucket is None


def _assert_unhealthy(
    event: events.MemoryEventRecord, *, failures: int, bucket: int | str = BUCKET
) -> None:
    assert (event.kind, event.severity, event.audience) == (
        "embedder_unhealthy",
        "warning",
        "admins",
    )
    assert event.title == "Embedder unhealthy: embedder.test:8080"
    assert event.message == (
        f"embedder.test:8080 has been unhealthy for {failures} consecutive checks."
        " Last error: ConnectError."
    )
    assert event.link == LINK
    assert event.metadata == {
        "host": "embedder.test:8080",
        "status": "unhealthy",
        "consecutiveFailures": failures,
    }
    assert event.dedupe_key == f"embedder_unhealthy:embedder.test:8080:{bucket}"


async def _assert_recovered(event: events.MemoryEventRecord) -> None:
    assert (event.kind, event.severity, event.audience) == ("embedder_recovered", "info", "admins")
    assert event.title == "Embedder recovered: embedder.test:8080"
    assert event.message == "embedder.test:8080 is healthy again."
    assert event.link == LINK
    assert event.metadata == {
        "host": "embedder.test:8080",
        "status": "ok",
        "consecutiveFailures": 0,
    }
    assert event.dedupe_key == f"embedder_recovered:embedder.test:8080:{(await _row()).checkedAt}"


def _emit_failures(warn: MagicMock, kind: str) -> int:
    expected = f"memory event emit failed for {kind}: RuntimeError"
    return sum(call.args[0] == expected for call in warn.call_args_list)


@pytest.mark.parametrize(
    ("stored", "alerts_at_first_failure"), [(0, True), (-3, True), (None, False)]
)
async def test_a_stored_minimum_that_is_not_valid_reads_as_1_or_the_default(
    probe, clock, warn, stored: int | None, alerts_at_first_failure: bool
) -> None:
    await knob_store.set_knobs({MIN_KEY: stored})
    await _tick(probe, _unhealthy())
    assert len(await _events()) == alerts_at_first_failure
    if not alerts_at_first_failure:
        await _tick(probe, _unhealthy())
    [event] = await _events()
    _assert_unhealthy(event, failures=1 if alerts_at_first_failure else 2)
    assert (await _row()).lastAlertBucket == str(BUCKET)
    warn.assert_not_called()


@pytest.mark.parametrize(("stored", "bucket"), [(0, 2), (-3, 2), (None, 0)])
async def test_a_stored_throttle_that_is_not_valid_reads_as_1_hour_or_the_default(
    probe, warn, monkeypatch: pytest.MonkeyPatch, stored: int | None, bucket: int
) -> None:
    await knob_store.set_knobs({THROTTLE_KEY: stored})
    monkeypatch.setattr(embedder_health_alert, "time", SimpleNamespace(time=lambda: 7200.5))
    await _tick(probe, _unhealthy(), times=2)
    [event] = await _events()
    _assert_unhealthy(event, failures=2, bucket=bucket)
    assert (await _row()).lastAlertBucket == str(bucket)
    warn.assert_not_called()


@pytest.mark.parametrize("key", [MIN_KEY, THROTTLE_KEY])
@pytest.mark.parametrize("stored", ["3", 1.5, True])
async def test_a_stored_non_integer_count_reads_as_the_default(
    probe, clock, warn, key: str, stored: Any
) -> None:
    await knob_store.set_knobs({key: stored})
    await _tick(probe, _unhealthy())
    assert await _events() == []
    await _tick(probe, _unhealthy())
    [event] = await _events()
    _assert_unhealthy(event, failures=2)
    warn.assert_not_called()


async def test_a_failed_unhealthy_write_is_retried_on_the_next_tick(
    probe, clock, outbox, warn
) -> None:
    await _tick(probe, _unhealthy())
    outbox.fail = 1
    await _tick(probe, _unhealthy())
    assert await _events() == []
    row = await _row()
    assert row.lastAlertBucket is None and row.lastAlertedStatus is None
    assert _emit_failures(warn, "embedder_unhealthy") == 1
    await _tick(probe, _unhealthy())
    [event] = await _events()
    _assert_unhealthy(event, failures=3)
    row = await _row()
    assert (row.lastAlertBucket, row.lastAlertedStatus) == (str(BUCKET), "unhealthy")
    assert _emit_failures(warn, "embedder_unhealthy") == 1


async def test_two_failed_unhealthy_writes_then_one_event(probe, clock, outbox, warn) -> None:
    await knob_store.set_knobs({MIN_KEY: 1})
    outbox.fail = 2
    await _tick(probe, _unhealthy(), times=2)
    assert await _events() == []
    assert _emit_failures(warn, "embedder_unhealthy") == 2
    await _tick(probe, _unhealthy())
    [event] = await _events()
    _assert_unhealthy(event, failures=3)
    assert (await _row()).lastAlertBucket == str(BUCKET)


async def test_no_second_event_after_a_retried_write_the_gateway_acked(
    probe, clock, outbox
) -> None:
    outbox.fail = 1
    await _tick(probe, _unhealthy(), times=3)
    [event] = await _events()
    _assert_unhealthy(event, failures=3)
    await _ack_all()
    await _tick(probe, _unhealthy(), times=3)
    assert await _events() == []


async def test_a_failed_alert_after_a_recorded_one_keeps_the_outage_alerted(
    probe, clock, outbox
) -> None:
    await _tick(probe, _unhealthy(), times=2)
    await _ack_all()
    clock.bucket = BUCKET + 1
    outbox.fail = 1
    await _tick(probe, _unhealthy())
    assert await _events() == []
    row = await _row()
    assert (row.lastAlertBucket, row.lastAlertedStatus) == (None, "unhealthy")
    await _tick(probe, _health())
    [recovered] = await _events()
    await _assert_recovered(recovered)
    assert (await _row()).recoveries == 1


async def test_a_failed_unhealthy_write_followed_by_recovery_sends_no_recovery(
    probe, clock, outbox
) -> None:
    outbox.fail = 1
    await _tick(probe, _unhealthy(), times=2)
    await _tick(probe, _health(), times=2)
    assert await _events() == []
    row = await _row()
    assert row.lastAlertedStatus is None and row.recoveries == 0 and row.lastRecoveryAt is None


async def test_a_failed_recovery_write_leaves_the_claim_open_and_is_retried(
    probe, clock, outbox, warn
) -> None:
    await _tick(probe, _unhealthy(), times=2)
    await _ack_all()
    outbox.fail = 1
    await _tick(probe, _health())
    assert await _events() == []
    row = await _row()
    assert (row.lastAlertedStatus, row.recoveries, row.lastRecoveryAt) == ("unhealthy", 0, None)
    assert _emit_failures(warn, "embedder_recovered") == 1
    await _tick(probe, _health())
    [recovered] = await _events()
    await _assert_recovered(recovered)
    row = await _row()
    assert (row.lastAlertedStatus, row.recoveries) == ("ok", 1)
    stamped = row.lastRecoveryAt
    assert stamped is not None
    await _ack_all()
    await _tick(probe, _health(), times=2)
    assert await _events() == []
    row = await _row()
    assert (row.recoveries, row.lastRecoveryAt) == (1, stamped)


async def test_two_failed_recovery_writes_then_one_event_and_one_count(
    probe, clock, outbox
) -> None:
    await _tick(probe, _unhealthy(), times=2)
    await _ack_all()
    outbox.fail = 2
    await _tick(probe, _health(), times=2)
    assert await _events() == []
    assert (await _row()).recoveries == 0
    await _tick(probe, _health())
    [recovered] = await _events()
    await _assert_recovered(recovered)
    assert (await _row()).recoveries == 1


def _actor() -> MemoryActor:
    return MemoryActor(
        user_id="admin-1",
        role="master_admin",
        auth_enabled=True,
        can_read_all=True,
        is_master_admin=True,
        read_only=False,
        impersonating=False,
    )


@pytest.mark.parametrize(
    "key", ["embedderHealthThrottleHours", "embedderHealthMinConsecutiveFailures"]
)
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "3", None])
async def test_a_knob_below_one_or_not_an_int_is_a_422_and_writes_nothing(
    db_engine, key: str, value: Any
) -> None:
    before = knob_store.knob_snapshot()[key]
    with pytest.raises(MemoryAdminError) as raised:
        await memory_admin_call("settings.put", _actor(), body={"updates": {key: value}})
    assert raised.value.status_code == 422
    assert key in raised.value.detail
    assert knob_store.knob_snapshot()[key] == before


@pytest.mark.parametrize(
    "key", ["embedderHealthThrottleHours", "embedderHealthMinConsecutiveFailures"]
)
async def test_a_knob_of_one_passes(db_engine, key: str) -> None:
    await memory_admin_call("settings.put", _actor(), body={"updates": {key: 1}})
    assert knob_store.knob_snapshot()[key] == 1
