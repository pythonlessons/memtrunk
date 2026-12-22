"""The service lifespan starts the digest spend buffer before the first worker and stops it after
the last worker and before the engine goes. A process that serves only the API never buffers."""

from __future__ import annotations

import pytest

from memtrunk_memory import app as service_app
from memtrunk_memory.repositories import digest_spend
from tests.settings_support import reset_settings_caches

WORKERS = ("agent", "enrichment", "consolidation", "signals", "sweep", "sampler")


class _Recorder:
    """Records worker starts and stops, the buffer calls and the engine disposal in one list."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[str] = []
        self.buffering_at_start: dict[str, bool] = {}
        monkeypatch.setattr(
            service_app,
            "_WORKERS",
            tuple((self._start(name), self._stop(f"stop:{name}")) for name in WORKERS),
        )
        monkeypatch.setattr(service_app.extensions, "get_workers", lambda: ())
        monkeypatch.setattr(service_app, "acquire_memory_worker_lock", self._noop)
        monkeypatch.setattr(service_app, "release_memory_worker_lock", self._noop)
        real_start, real_stop = service_app.start_spend_buffering, service_app.stop_spend_buffering
        real_dispose = service_app.dispose_memory_engine

        def start(sm) -> None:
            self.calls.append("buffer:start")
            real_start(sm)

        async def stop() -> None:
            self.calls.append("buffer:stop")
            await real_stop()

        async def dispose() -> None:
            self.calls.append("engine:dispose")
            await real_dispose()

        monkeypatch.setattr(service_app, "start_spend_buffering", start)
        monkeypatch.setattr(service_app, "stop_spend_buffering", stop)
        monkeypatch.setattr(service_app, "dispose_memory_engine", dispose)

    async def _noop(self) -> None:
        return None

    def _start(self, name: str):
        def start() -> None:
            self.calls.append(f"start:{name}")
            self.buffering_at_start[name] = digest_spend._buffering

        return start

    def _stop(self, label: str):
        async def stop() -> None:
            self.calls.append(label)

        return stop


def _app(monkeypatch: pytest.MonkeyPatch, role: str):
    monkeypatch.setenv("MEMORY_ROLE", role)
    reset_settings_caches()
    return service_app.create_app()


@pytest.mark.parametrize("role", ["worker", "all"])
async def test_a_worker_role_buffers_from_before_the_first_worker_until_after_the_last(
    db_engine, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    recorder = _Recorder(monkeypatch)
    app = _app(monkeypatch, role)
    async with app.router.lifespan_context(app):
        assert digest_spend._buffering is True
        assert recorder.calls[0] == "buffer:start"
        assert all(recorder.buffering_at_start.values()) and len(recorder.buffering_at_start) == 6
    assert digest_spend._buffering is False
    stops = [call for call in recorder.calls if call.startswith("stop:")]
    assert stops == [f"stop:{name}" for name in reversed(WORKERS)]
    assert recorder.calls.index("buffer:stop") > recorder.calls.index(stops[-1])
    assert recorder.calls.index("buffer:stop") < recorder.calls.index("engine:dispose")


async def test_the_api_role_never_starts_the_buffer(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _Recorder(monkeypatch)
    app = _app(monkeypatch, "api")
    async with app.router.lifespan_context(app):
        assert digest_spend._buffering is False
        assert digest_spend._flush_task is None
    assert not [call for call in recorder.calls if call.startswith("buffer:")]


async def test_a_worker_that_fails_to_start_still_stops_the_buffer(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _Recorder(monkeypatch)

    def broken() -> None:
        raise RuntimeError("worker failed to start")

    workers = list(service_app._WORKERS)
    workers[2] = (broken, workers[2][1])
    monkeypatch.setattr(service_app, "_WORKERS", tuple(workers))
    app = _app(monkeypatch, "worker")
    with pytest.raises(RuntimeError, match="failed to start"):
        async with app.router.lifespan_context(app):
            pytest.fail("the service must not serve past a failed worker start")
    assert digest_spend._buffering is False
    assert digest_spend._flush_task is None
    assert recorder.calls.index("buffer:stop") < recorder.calls.index("engine:dispose")
    assert recorder.calls[:3] == ["buffer:start", "start:agent", "start:enrichment"]


async def test_the_spend_that_a_worker_buffered_is_written_when_the_service_stops(
    db_engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy import select

    from memtrunk_memory.shared.models import DigestSpendDaily
    from memtrunk_memory.shared.platform.engine import get_memory_sessionmaker

    _Recorder(monkeypatch)
    app = _app(monkeypatch, "all")
    sm = get_memory_sessionmaker()
    async with app.router.lifespan_context(app):
        await digest_spend.add_daily_cost(sm, user_id="u1", bucket_day="2026-03-01", cost_usd=0.5)
        async with sm() as session:
            assert await session.scalar(select(DigestSpendDaily.costUsd)) is None
    async with sm() as session:
        assert await session.scalar(select(DigestSpendDaily.costUsd)) == 0.5
