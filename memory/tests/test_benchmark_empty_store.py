"""A benchmark run must not ingest into a database other than its own store.

The settings of the memory package are cached. Code that ran before the store of a run was prepared
(the gate check of the QA runner) cached settings with no database URL. The ingest process then wrote
to ``data/memtrunk.db`` in its working directory. The run directory held an empty store, the recall
stage returned nothing for every question and the paid read stage scored zero.

These tests run the stages as separate processes, as ``run_qa.sh`` does.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import (  # noqa: E402
    _common,
    _qa_guard,
    _qa_selection,
    _retrieval_run,
    locomo_bench,
    longmemeval_bench,
)

from memtrunk_memory.hooks_cli import get_memory_settings  # noqa: E402
from tests import locomo_benchmark_support as support  # noqa: E402
from tests.qa_stub import reset_process_state  # noqa: E402
from tests.settings_support import reset_settings_caches  # noqa: E402

CACHE_FIRST = (
    "import sys\n"
    "from memtrunk_memory.hooks_cli import get_memory_settings\n"
    "get_memory_settings()\n"
    "from memtrunk_benchmarks import qa_bench\n"
    "sys.exit(qa_bench.main(sys.argv[1:]))\n"
)
PLAIN = (
    "import sys\nfrom memtrunk_benchmarks import qa_bench\nsys.exit(qa_bench.main(sys.argv[1:]))\n"
)
ENVIRONMENT_KEYS = (
    "MEMTRUNK_CONFIG_DIR",
    "MEMORY_DATABASE_URL",
    "MEMORY_DATABASE_DIRECT_URL",
    "MEMORY_EMBEDDING_PROVIDER",
    "MEMORY_RERANKER_PROVIDER",
)


@pytest.fixture
def isolated(monkeypatch: pytest.MonkeyPatch) -> Any:
    for key in ENVIRONMENT_KEYS:
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    reset_settings_caches()
    yield
    reset_settings_caches()


def process_environment() -> dict[str, str]:
    base = {k: v for k, v in os.environ.items() if not k.startswith(("MEMTRUNK_QA_", "MEMORY_"))}
    return base | {
        "MEMORY_EMBEDDING_PROVIDER": "none",
        "MEMORY_RERANKER_PROVIDER": "none",
        "MEMTRUNK_MEMORY_EXTENSIONS": "off",
        "MEMTRUNK_QA_VIA_SHELL": "1",
        "MEMTRUNK_QA_BASE_URL": "http://127.0.0.1:9",
        "MEMTRUNK_QA_API_KEY": "not-a-key",
        "MEMTRUNK_QA_READER_MODEL": "stub",
        "MEMTRUNK_QA_JUDGE_MODEL": "stub",
    }


def stage(
    code: str, out: Path, name: str, cwd: Path, *extra: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, "-c", code,
            "--benchmark", "locomo", "--smoke", "--out", str(out), "--yes", "--resume",
            "--stages", name, *extra,
        ],
        cwd=cwd, env=process_environment(), capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip


def rows_of(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_isolated_environment_drops_settings_that_were_cached_before_it(
    tmp_path: Path, isolated: None
) -> None:
    assert get_memory_settings().memory_database_url is None
    _common.isolated_environment(tmp_path, offline=True)
    url = get_memory_settings().effective_memory_database_url
    assert url == f"sqlite+aiosqlite:///{tmp_path / 'benchmark.db'}"


def test_the_ingest_and_the_recall_of_separate_processes_share_the_run_store(
    tmp_path: Path,
) -> None:
    out, work = tmp_path / "run", tmp_path / "work"
    work.mkdir()
    ingest = stage(CACHE_FIRST, out, "ingest", work)
    assert ingest.returncode == 0, ingest.stdout + ingest.stderr
    assert (out / "store" / "benchmark.db").stat().st_size > 0
    assert not (work / "data").exists(), "the ingest wrote into the working directory"
    (row,) = rows_of(out / "ingest.jsonl")[:1]
    assert row["dbBytes"] > 0 and sum(row["rowsByTier"].values()) == row["turns"]
    recall = stage(PLAIN, out, "recall", work)
    assert recall.returncode == 0, recall.stdout + recall.stderr
    rows = rows_of(out / "recall.jsonl")
    assert rows and all(sum(r["recalled"]["by_tier"].values()) > 0 for r in rows)
    assert not (out / "read.jsonl").exists()


def test_a_recall_that_finds_an_empty_store_stops_the_run_before_the_read_stage(
    tmp_path: Path,
) -> None:
    out, work = tmp_path / "run", tmp_path / "work"
    work.mkdir()
    assert stage(PLAIN, out, "ingest", work).returncode == 0
    for path in (out / "store").iterdir():
        path.unlink()
    recall = stage(PLAIN, out, "recall", work)
    assert recall.returncode != 0
    assert "invalid run: all" in recall.stderr + recall.stdout
    assert "Nothing was sent to the reader or the judge" in recall.stderr + recall.stdout
    read = stage(PLAIN, out, "read", work)
    assert read.returncode != 0 and "invalid run" in read.stderr + read.stdout
    assert not (out / "read.jsonl").exists()


def test_an_ingest_that_leaves_no_store_file_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def empty(_: str) -> dict[str, Any]:
        return {
            "rowsByTier": {"episodic": 5},
            "rowsByRole": {},
            "digestRows": 0,
            "factRows": 0,
            "procedureRows": 0,
            "dbBytes": 0,
            "embedding": {"provider": "none", "dim": None, "modelHash": None, "nullReason": "x"},
        }

    monkeypatch.setattr(_common, "store_facts", empty)
    assert longmemeval_bench.main(["--smoke", "--out", str(tmp_path / "run")]) == 1
    error = capsys.readouterr().err
    assert (
        "error: " in error
        and "left no store file in the run directory" in error
        and "invalid run" in error
    )
    assert not (tmp_path / "run" / "DONE").exists()


def test_the_guard_rule_for_the_recalls() -> None:
    empty, full = {"recalled": {"by_tier": {}}}, {"recalled": {"by_tier": {"episodic": 3}}}
    assert "all 3 recalls" in str(_qa_guard.empty_recall_reason([empty] * 3))
    assert _qa_guard.empty_recall_reason([full, empty, full]) is None
    mostly = [empty] * 26 + [full] * 24 + [full] * 100
    assert "26 of the first 50" in str(_qa_guard.empty_recall_reason(mostly))
    assert _qa_guard.empty_recall_reason([empty] * 25 + [full] * 25 + [empty] * 200) is None
    assert _qa_guard.empty_recall_reason([]) is None
    assert _qa_guard.empty_recall_reason([{"id": "x"}]) is None
    assert _qa_guard.empty_recall_reason([{"deliveredCount": 0}, {"deliveredCount": 0}])
    assert _qa_guard.empty_recall_reason([{"poolSize": 0}])
    assert _qa_guard.empty_recall_reason([{"deliveredCount": 4}]) is None


def test_a_tiny_run_is_stopped_only_when_every_recall_is_empty() -> None:
    empty, full = {"recalled": {"by_tier": {}}}, {"recalled": {"by_tier": {"episodic": 3}}}
    assert _qa_guard.empty_recall_reason([empty] * 5 + [full] * 4) is None
    assert _qa_guard.empty_recall_reason([empty] * 9)
    assert _qa_guard.empty_recall_reason([empty] * 6 + [full] * 4)
    assert _qa_guard.empty_recall_reason([empty] * 5 + [full] * 5) is None
    stats = support.load_script("bench_stats")
    zero, some = {"delivered": 0, "pool": 0}, {"delivered": 3, "pool": 5}
    assert stats.empty_recall_reason([zero] * 5 + [some] * 4) is None
    assert stats.empty_recall_reason([zero] * 9)
    assert stats.empty_recall_reason([zero] * 6 + [some] * 4)
    assert stats.empty_recall_reason([zero] * 5 + [some] * 5) is None


def test_the_guard_rule_for_the_ingest() -> None:
    good = {"rowsByTier": {"episodic": 4}, "dbBytes": 100}
    assert _qa_guard.empty_ingest_reason("c", 4, good) is None
    assert "no store file" in str(_qa_guard.empty_ingest_reason("c", 4, good | {"dbBytes": 0}))
    assert "no memory row" in str(
        _qa_guard.empty_ingest_reason("c", 4, {"rowsByTier": {}, "dbBytes": 9})
    )
    assert _qa_guard.empty_ingest_reason("c", 0, {"rowsByTier": {}, "dbBytes": 0}) is None


# --- verify_results --------------------------------------------------------------------------

support.require_folder()
verify = support.load_script("verify_results")
LOCOMO = support.LOCOMO


def smoke_result(root: Path) -> Path:
    done = subprocess.run(
        [
            "bash", str(LOCOMO / "run.sh"), "--smoke", "--yes", "--preset", "d2v3-raw",
            "--runs-dir", str(root / "runs"), "--results-dir", str(root / "results"),
        ],
        env={
            **os.environ, "MEMTRUNK_PYTHON": sys.executable, "MEMTRUNK_LOCOMO_POLL": "0.2",
            "MEMTRUNK_MEMORY_EXTENSIONS": "off",
        },
        capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    (found,) = (p for p in (root / "results").iterdir() if p.is_dir())
    return found


def resealed(source: Path, copy: Path, change: Any) -> list[str]:
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(source, copy)
    rows = rows_of(copy / "questions.jsonl")
    change(rows)
    (copy / "questions.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8"
    )
    sums = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
        for p in sorted(copy.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    ]
    (copy / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    problems: list[str] = []
    verify.verify_run(copy, problems)
    return problems


def test_a_result_with_empty_recalls_fails_as_an_invalid_run(tmp_path: Path) -> None:
    source = smoke_result(tmp_path / "smoke")
    problems: list[str] = []
    verify.verify_run(source, problems)
    assert problems == []

    def empty_all(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            row |= {"delivered": 0, "pool": 0, "kept": 0, "correct": False}

    found = resealed(source, tmp_path / "all", empty_all)
    assert any("invalid run: all" in p and "recalls returned no memory" in p for p in found)

    def empty_most_of_a_tiny_run(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            row |= {"delivered": 5, "pool": 5}
        for row in rows[: len(rows) // 2 + 1]:
            row |= {"delivered": 0, "pool": 0}

    assert not any(
        "invalid run" in p for p in resealed(source, tmp_path / "most", empty_most_of_a_tiny_run)
    )

    def empty_half(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            row |= {"delivered": 5, "pool": 5}
        for row in rows[: len(rows) // 2]:
            row |= {"delivered": 0, "pool": 0}

    assert not any("invalid run" in p for p in resealed(source, tmp_path / "half", empty_half))

    def unrecorded(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            row |= {"delivered": None, "pool": None}

    assert not any("invalid run" in p for p in resealed(source, tmp_path / "none", unrecorded))


def test_the_retrieval_arm_keeps_its_store_in_the_run_after_the_gate_check(
    tmp_path: Path, isolated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate check runs before the store exists and caches the settings."""

    async def caches_the_settings(args: Any, stages: Any) -> None:
        get_memory_settings()

    monkeypatch.setattr(_qa_selection, "preflight", caches_the_settings)
    monkeypatch.chdir(tmp_path)
    assert longmemeval_bench.main(["--smoke", "--out", str(tmp_path / "run")]) == 0
    assert not (tmp_path / "data").exists()
    assert all(row["dbBytes"] > 0 for row in rows_of(tmp_path / "run" / "ingest.jsonl"))


ENGINE_FIRST = (
    "import sys\n"
    "import os\n"
    "os.environ['MEMORY_DATABASE_URL'] = 'sqlite+aiosqlite:///' + sys.argv[1]\n"
    "from memtrunk_memory.hooks_cli import get_memory_engine\n"
    "get_memory_engine()\n"
    "from memtrunk_benchmarks import qa_bench\n"
    "sys.exit(qa_bench.main(sys.argv[2:]))\n"
)
SECRET_URL = "postgresql+asyncpg://runner:not-a-password@db.example/memory"


def test_an_engine_that_exists_before_the_run_store_is_refused(tmp_path: Path) -> None:
    out, work, old = tmp_path / "run", tmp_path / "work", tmp_path / "old.db"
    work.mkdir()
    done = subprocess.run(
        [
            sys.executable, "-c", ENGINE_FIRST, str(old),
            "--benchmark", "locomo", "--smoke", "--out", str(out), "--yes", "--stages", "ingest",
        ],
        cwd=work, env=process_environment(), capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    text = done.stdout + done.stderr
    assert done.returncode == 1, text
    assert "error: " in done.stderr and "Traceback" not in text
    assert "does not point at the store of the run" in text
    assert "Something created the engine before the run prepared its store" in text
    assert not (out / "ingest.jsonl").exists()


def test_the_database_url_in_a_refusal_hides_the_password(
    tmp_path: Path, isolated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Settings:
        effective_memory_database_url = SECRET_URL

    monkeypatch.setattr(_common, "get_memory_settings", lambda: Settings())
    with pytest.raises(_common.StoreLocationError) as refusal:
        _common.isolated_environment(tmp_path, offline=True)
    message = str(refusal.value)
    assert "not-a-password" not in message and "runner:***@db.example/memory" in message
    assert str(tmp_path / "benchmark.db") in message


def test_the_shown_url_keeps_a_url_without_a_password_whole() -> None:
    assert _common._shown("sqlite+aiosqlite:////a/b.db") == "sqlite+aiosqlite:////a/b.db"
    assert "not-a-password" not in _common._shown(SECRET_URL)


def qa_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in process_environment().items():
        monkeypatch.setenv(key, value)


def poor_facts(**changes: Any) -> Any:
    async def facts(_: str) -> dict[str, Any]:
        return {
            "rowsByTier": {"episodic": 5},
            "rowsByRole": {},
            "digestRows": 0,
            "factRows": 0,
            "procedureRows": 0,
            "dbBytes": 4096,
            "embedding": {"provider": "none", "dim": None, "modelHash": None, "nullReason": "x"},
        } | changes

    return facts


@pytest.mark.parametrize(
    ("changes", "wording"),
    [
        ({"dbBytes": 0}, "left no store file"),
        ({"rowsByTier": {}}, "stored no memory row"),
        ({"fileRows": 0}, "counted 5 rows with the engine, but the store file"),
    ],
)
def test_the_qa_ingest_stops_when_the_run_store_lacks_the_rows(
    changes: dict[str, Any],
    wording: str,
    tmp_path: Path,
    isolated: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from memtrunk_benchmarks import qa_bench  # noqa: PLC0415 -- it reads the environment at import

    qa_process_environment(monkeypatch)
    monkeypatch.setattr(
        _common,
        "store_facts",
        poor_facts(**changes),
    )
    if "fileRows" in changes:
        monkeypatch.setattr(_common, "file_rows", lambda _: 0)
    args = ["--benchmark", "locomo", "--smoke", "--out", str(tmp_path / "run"), "--yes"]
    try:
        assert qa_bench.main([*args, "--stages", "ingest"]) == 1
    finally:
        reset_process_state()
    error = capsys.readouterr().err
    assert "invalid run" in error and wording in error
    assert not (tmp_path / "run" / "ingest.jsonl").exists()


def test_the_retrieval_run_stops_when_every_recall_is_empty(
    tmp_path: Path,
    isolated: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        _retrieval_run,
        "recall_row",
        lambda item_id, content, measures: {"id": item_id, "deliveredCount": 0},
    )
    out = tmp_path / "run"
    assert longmemeval_bench.main(["--smoke", "--out", str(out)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") or "\nerror: " in error
    assert "invalid run: all 7 recalls returned no memory" in error
    assert not (out / "DONE").exists() and not (out / "summary.json").exists()


def test_the_store_file_count_reads_the_file_not_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3  # noqa: PLC0415

    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    assert _common.file_rows("u") == 0
    with sqlite3.connect(tmp_path / "benchmark.db") as store:
        assert _common.file_rows("u") == 0
        store.execute('create table session_memory ("userId" text)')
        store.executemany("insert into session_memory values (?)", [("u",), ("u",), ("v",)])
    assert (_common.file_rows("u"), _common.file_rows("v"), _common.file_rows("w")) == (2, 1, 0)


def test_the_ingest_guard_names_the_file_rows() -> None:
    facts = {"rowsByTier": {"episodic": 4}, "dbBytes": 9, "fileRows": 3}
    assert "holds 3" in str(_qa_guard.empty_ingest_reason("c", 4, facts))
    assert _qa_guard.empty_ingest_reason("c", 4, facts | {"fileRows": 4}) is None
    assert _qa_guard.empty_ingest_reason("c", 4, facts | {"fileRows": 9}) is None
    assert _qa_guard.empty_ingest_reason("c", 4, {"rowsByTier": {"e": 4}, "dbBytes": 9}) is None


def test_a_url_that_does_not_parse_is_never_printed(
    tmp_path: Path, isolated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = "u:p@ss%25w:rd@host:5432/db"
    assert _common._shown(broken) == _common.UNPARSEABLE_URL

    class Settings:
        effective_memory_database_url = broken

    monkeypatch.setattr(_common, "get_memory_settings", lambda: Settings())
    with pytest.raises(_common.StoreLocationError) as refusal:
        _common.isolated_environment(tmp_path, offline=True)
    message = str(refusal.value)
    assert _common.UNPARSEABLE_URL in message
    assert not [piece for piece in ("ss%25w", "rd@host", "u:p") if piece in message]


ENGINE_FIRST_PLAIN = ENGINE_FIRST.replace(
    "from memtrunk_benchmarks import qa_bench\nsys.exit(qa_bench.main(sys.argv[2:]))",
    "from memtrunk_benchmarks import longmemeval_bench\nsys.exit(longmemeval_bench.main(sys.argv[2:]))",
)


@pytest.mark.parametrize("extra", [[], ["--out", "run"]], ids=["plain-bench", "retrieval-run"])
def test_the_retrieval_benches_refuse_an_engine_that_exists_first(
    extra: list[str], tmp_path: Path
) -> None:
    done = subprocess.run(
        [sys.executable, "-c", ENGINE_FIRST_PLAIN, str(tmp_path / "old.db"), "--smoke", *extra],
        cwd=tmp_path, env=process_environment(), capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    text = done.stdout + done.stderr
    assert done.returncode == 1, text
    assert "error: " in done.stderr and "Traceback" not in text
    assert "does not point at the store of the run" in text
    assert not (tmp_path / "run" / "ingest.jsonl").exists()


def test_a_relative_run_directory_works_for_the_qa_runner(
    tmp_path: Path, isolated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from memtrunk_benchmarks import qa_bench  # noqa: PLC0415 -- it reads the environment at import

    qa_process_environment(monkeypatch)
    monkeypatch.chdir(tmp_path)
    try:
        args = ["--benchmark", "locomo", "--smoke", "--out", "locomo-rel", "--yes"]
        assert qa_bench.main([*args, "--stages", "ingest"]) == 0
    finally:
        reset_process_state()
    rows = rows_of(tmp_path / "locomo-rel" / "ingest.jsonl")
    assert rows and all(row["dbBytes"] > 0 for row in rows)
    assert (tmp_path / "locomo-rel" / "store" / "benchmark.db").stat().st_size > 0
    assert not (tmp_path / "data").exists()


def test_a_relative_run_directory_works_for_the_retrieval_run(
    tmp_path: Path, isolated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert longmemeval_bench.main(["--smoke", "--out", "rel"]) == 0
    assert all(row["dbBytes"] > 0 for row in rows_of(tmp_path / "rel" / "ingest.jsonl"))
    assert (tmp_path / "rel" / "DONE").exists() and not (tmp_path / "data").exists()


def test_a_relative_runs_directory_works_for_run_sh(tmp_path: Path) -> None:
    done = subprocess.run(
        [
            "bash", str(LOCOMO / "run.sh"), "--smoke", "--yes", "--preset", "d2v3-raw",
            "--runs-dir", "rruns", "--results-dir", "rresults",
        ],
        cwd=tmp_path,
        env={
            **os.environ, "MEMTRUNK_PYTHON": sys.executable, "MEMTRUNK_LOCOMO_POLL": "0.2",
            "MEMTRUNK_MEMORY_EXTENSIONS": "off",
        },
        capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
    assert "verified: verify_results.py found no mismatch" in done.stdout
    assert not (tmp_path / "data").exists()


# --- file_rows, URL redaction, gate probe and summarizer guard of the plain mode ---------------


class Unreadable:
    """A stand-in for ``sqlite3.connect`` that fails the way a locked file does."""

    def __init__(self, failures: int, message: str = "database is locked") -> None:
        self.failures, self.message, self.calls = failures, message, 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        if self.calls <= self.failures:
            raise sqlite3.OperationalError(self.message)
        return real_connect(*args, **kwargs)


real_connect = sqlite3.connect


def store_file(path: Path) -> None:
    with sqlite3.connect(path / "benchmark.db") as store:
        store.execute('create table session_memory ("userId" text)')
        store.executemany("insert into session_memory values (?)", [("u",), ("u",)])


def test_a_locked_store_file_is_not_reported_as_zero_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(_common.time, "sleep", lambda _: None)
    store_file(tmp_path)
    locked = Unreadable(failures=99)
    monkeypatch.setattr(_common.sqlite3, "connect", locked)
    with pytest.raises(_common.StoreFileError, match="cannot be read.*database is locked"):
        _common.file_rows("u")
    assert locked.calls == _common.FILE_READ_TRIES
    assert isinstance(_common.StoreFileError("x"), _qa_guard.StoreError)


def test_a_lock_that_clears_within_the_tries_gives_the_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(_common.time, "sleep", lambda _: None)
    store_file(tmp_path)
    monkeypatch.setattr(_common.sqlite3, "connect", Unreadable(failures=2))
    assert _common.file_rows("u") == 2


def test_only_a_missing_table_or_file_counts_as_zero_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    assert _common.file_rows("u") == 0
    with sqlite3.connect(tmp_path / "benchmark.db") as store:
        store.execute("create table other (x int)")
    assert _common.file_rows("u") == 0
    monkeypatch.setattr(_common.time, "sleep", lambda _: None)
    monkeypatch.setattr(_common.sqlite3, "connect", Unreadable(99, "unable to open database file"))
    with pytest.raises(_common.StoreFileError):
        _common.file_rows("u")


def test_a_password_in_the_query_string_is_hidden() -> None:
    shown = _common._shown(
        "postgresql+asyncpg://runner:pw1@db.example/m?password=pw2&sslpassword=pw3&sslmode=require"
        "&application_name=x&api_key=pw4&TOKEN=pw5"
    )
    assert not [word for word in ("pw1", "pw2", "pw3", "pw4", "pw5") if word in shown]
    assert "sslmode=require" in shown and "application_name=x" in shown


def test_a_url_with_an_unescaped_at_sign_prints_no_fragment() -> None:
    for broken in (
        "postgresql://runner:p@ss@db.example/m",
        "postgresql://runner:p@ss:w0rd@db.example:5432/m?password=x",
    ):
        assert _common._shown(broken) == _common.UNPARSEABLE_URL
    assert _common._shown("postgresql://runner:p%40ss@db.example/m") == (
        "postgresql://runner:***@db.example/m"
    )


GATE_REFUSED = "--selection on: a probe recall did not use the gate"


def test_the_plain_mode_refuses_a_gate_that_cannot_run(
    tmp_path: Path,
    isolated: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The embedder provider is local, so only the probe can tell that the gate does not run."""
    pytest.importorskip("numpy")

    async def refuses(*, smoke: bool) -> None:
        raise _qa_selection.SelectionRefused(GATE_REFUSED + " (reason: test)")

    async def stub(*_: Any, **__: Any) -> dict[str, Any]:
        raise AssertionError("the run started although the gate cannot run")

    monkeypatch.setattr(_qa_selection, "probe", refuses)
    monkeypatch.setattr(_common, "run_benchmark", stub)
    dataset = tmp_path / "set.json"
    dataset.write_text(json.dumps(longmemeval_bench.smoke_entries()), encoding="utf-8")
    monkeypatch.setenv("MEMORY_EMBEDDING_PROVIDER", "local")
    for bench in (longmemeval_bench, locomo_bench):
        args = [
            "--dataset",
            str(dataset),
            "--selection",
            "on",
            "--packer-mode",
            "density",
            "--json",
        ]
        assert bench.main(args) == 2
        assert GATE_REFUSED in capsys.readouterr().err


def test_the_plain_mode_refuses_the_gate_in_a_smoke_run(
    isolated: None, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("numpy")
    assert (
        longmemeval_bench.main(
            ["--smoke", "--selection", "on", "--packer-mode", "density", "--json"]
        )
        == 2
    )
    assert "refused:" in capsys.readouterr().err


@pytest.mark.parametrize("bench", [longmemeval_bench, locomo_bench], ids=["longmemeval", "locomo"])
def test_the_plain_mode_stops_when_a_summarizer_variable_is_set(
    bench: Any, isolated: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MEMORY_SUMMARIZER_API_KEY", "not-a-key")
    assert bench.main(["--smoke", "--json"]) == 2
    error = capsys.readouterr().err
    assert "MEMORY_SUMMARIZER_API_KEY" in error and "not-a-key" not in error
    assert "refused:" in error
    assert bench.main(["--smoke", "--json", "--allow-summarizer-env"]) == 0
    assert json.loads(capsys.readouterr().out)["overall"]


def test_the_locomo_bench_has_no_out_option(isolated: None) -> None:
    with pytest.raises(SystemExit):
        locomo_bench.main(["--smoke", "--out", "x"])


def test_a_file_that_is_not_a_database_is_not_reported_as_zero_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMTRUNK_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(_common.time, "sleep", lambda _: None)
    (tmp_path / "benchmark.db").write_bytes(b"this is not a sqlite database" * 40)
    with pytest.raises(_common.StoreFileError, match="not a readable database"):
        _common.file_rows("u")


def test_the_query_keys_that_name_an_authorization_are_hidden() -> None:
    shown = _common._shown(
        "postgresql://u:pw@db.example/m?authorization=a1&sas_token=a2&X-Signature=a3&auth=a4"
        "&sslmode=require"
    )
    assert not [word for word in ("a1", "a2", "a3", "a4") if word in shown]
    assert "sslmode=require" in shown
