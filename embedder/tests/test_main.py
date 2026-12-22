"""`python -m embedder_service` entrypoint — crash-loop regression guard.

uvicorn only reads $WEB_CONCURRENCY into config.workers when the caller passes
workers=None (uvicorn/config.py); main() must always pass workers=1 explicitly
so the shared docker-compose `env_file: .env` (tuned for the app services'
WEB_CONCURRENCY) can never leak an env override into the sidecar and hit
uvicorn's "must pass an import string to enable workers" guard (sys.exit(1)).
"""

from __future__ import annotations

import pytest
import uvicorn

from embedder_service.__main__ import main


def test_main_pins_workers_to_one_even_with_web_concurrency_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEB_CONCURRENCY", "4")
    recorded: dict[str, object] = {}

    def _fake_run(app: object, **kwargs: object) -> None:
        recorded["app"] = app
        recorded.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", _fake_run)

    main([])

    assert recorded.get("workers") == 1
    assert not isinstance(recorded.get("app"), str)


@pytest.mark.parametrize(
    ("env_host", "host"), [(None, "127.0.0.1"), ("0.0.0.0", "0.0.0.0"), ("192.0.2.1", "192.0.2.1")]
)
def test_main_binds_loopback_unless_host_says_otherwise(
    monkeypatch: pytest.MonkeyPatch, env_host: str | None, host: str
) -> None:
    monkeypatch.delenv("HOST", raising=False)
    if env_host is not None:
        monkeypatch.setenv("HOST", env_host)
    recorded: dict[str, object] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: recorded.update(kwargs))

    main([])

    assert recorded["host"] == host


def _fail_if_served(app: object, **kwargs: object) -> None:
    pytest.fail("the server started")


def test_help_prints_the_usage_and_starts_no_server(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(uvicorn, "run", _fail_if_served)

    with pytest.raises(SystemExit) as stop:
        main(["--help"])

    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert "usage: memtrunk-embedder" in out
    assert "EMBEDDER_SERVICE_PORT" in out


def test_an_unknown_argument_exits_with_status_two_and_starts_no_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(uvicorn, "run", _fail_if_served)

    with pytest.raises(SystemExit) as stop:
        main(["--port", "9"])

    assert stop.value.code == 2
