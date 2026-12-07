"""``db upgrade`` converts the JSON-text vectors of an old SQLite file to float32 bytes."""

from __future__ import annotations

import json
import random
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from memtrunk_memory import __main__ as cli
from memtrunk_memory.shared import vector_scan
from memtrunk_memory.shared.platform import migrations
from memtrunk_memory.shared.platform.migrations import (
    convert_sqlite_vectors,
    run_memory_migrations_upgrade_head,
)
from memtrunk_memory.shared.vector_codec import float32_view, pack_vector, unit_vector
from tests.settings_support import reset_settings_caches
from tests.vector_scan_support import DIM, MODEL, random_vector, reference_cosine

_MEMORY = (
    "INSERT INTO session_memory (sessionContentId, userId, sessionId, ts, role, content, "
    "embedding, \"embeddingModel\", \"enrichedAt\") VALUES (?, 'alice', 's', "
    "'2026-08-06T00:00:00.000Z', 'user', 'c', ?, ?, '2026-08-06T00:00:00.000Z')"
)
_CHUNK = (
    'INSERT INTO session_memory_chunk ("memoryId", "chunkIndex", text, embedding, '
    "\"embeddingModel\", \"userId\") VALUES (?, ?, 't', ?, ?, 'alice')"
)


@pytest.fixture
def old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A SQLite file whose rows hold JSON text, one blob row and one NULL row among them."""
    file = tmp_path / "memory.db"
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{file}")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    reset_settings_caches()
    run_memory_migrations_upgrade_head()
    rng = random.Random(30)
    with closing(sqlite3.connect(file)) as conn, conn:
        for i in range(1, 8):
            conn.execute(_MEMORY, (i, json.dumps(random_vector(rng, scale=3.0)), MODEL))
        conn.execute(_MEMORY, (8, None, None))
        conn.execute(_MEMORY, (9, pack_vector(random_vector(rng)), MODEL))
        for i in range(1, 6):
            conn.execute(_CHUNK, (1, i, json.dumps(random_vector(rng)), MODEL))
    return file


def _kinds(file: Path, table: str) -> list[str]:
    with closing(sqlite3.connect(file)) as conn:
        return [r[0] for r in conn.execute(f"SELECT typeof(embedding) FROM {table} ORDER BY id")]


def _values(file: Path, table: str) -> list:
    with closing(sqlite3.connect(file)) as conn:
        return [r[0] for r in conn.execute(f"SELECT embedding FROM {table} ORDER BY id")]


def test_an_old_file_converts_and_reports_the_rows_per_table(old_file):
    before = _values(old_file, "session_memory")
    assert convert_sqlite_vectors() == {"session_memory": 7, "session_memory_chunk": 5}
    assert _kinds(old_file, "session_memory") == ["blob"] * 7 + ["null", "blob"]
    assert set(_kinds(old_file, "session_memory_chunk")) == {"blob"}
    for old, new in zip(before[:7], _values(old_file, "session_memory")[:7], strict=True):
        original = json.loads(old)
        assert float(reference_cosine(original, list(float32_view(new)))) == pytest.approx(1.0)
        assert list(float32_view(new)) == pytest.approx(unit_vector(original), abs=1e-6)


def test_a_second_run_converts_nothing(old_file):
    convert_sqlite_vectors()
    assert convert_sqlite_vectors() == {"session_memory": 0, "session_memory_chunk": 0}


def test_the_schema_step_that_a_hook_runs_does_not_convert(old_file):
    run_memory_migrations_upgrade_head()
    assert _kinds(old_file, "session_memory").count("text") == 7


def test_an_interrupted_run_leaves_a_file_that_still_scores_and_the_next_run_finishes(
    old_file, monkeypatch
):
    monkeypatch.setattr(migrations, "_CONVERSION_BATCH", 3)
    real_pack = migrations.pack_vector
    calls = 0

    def interrupt_on_the_fifth_row(values):
        nonlocal calls
        calls += 1
        if calls == 5:
            raise KeyboardInterrupt
        return real_pack(values)

    monkeypatch.setattr(migrations, "pack_vector", interrupt_on_the_fifth_row)
    with pytest.raises(KeyboardInterrupt):
        convert_sqlite_vectors()
    monkeypatch.setattr(migrations, "pack_vector", real_pack)

    kinds = _kinds(old_file, "session_memory")
    assert 0 < kinds[:7].count("blob") < 7 and "text" in kinds[:7]
    stored = [v for v in _values(old_file, "session_memory") if v is not None]
    query = vector_scan.unit_vector(random_vector(random.Random(31)))
    scores = vector_scan.STDLIB_SCORER.score(query, stored)
    assert all(-1.0 <= score <= 1.0 + 1e-6 for score in scores)

    done = convert_sqlite_vectors()
    assert done["session_memory"] == kinds[:7].count("text")
    assert set(_kinds(old_file, "session_memory")) == {"blob", "null"}


@pytest.mark.parametrize("value", ["not json", "[" * 200_000], ids=["text", "deep-nesting"])
def test_a_value_that_is_not_a_json_list_stays_as_it_is(old_file, value):
    with closing(sqlite3.connect(old_file)) as conn, conn:
        conn.execute("UPDATE session_memory SET embedding = ? WHERE id = 1", (value,))
    assert convert_sqlite_vectors()["session_memory"] == 6
    assert _values(old_file, "session_memory")[0] == value


def _writer_acts_once(file: Path, monkeypatch, value) -> None:
    """Make a writer replace row 1 once, after the converter read its batch."""
    real_pack = migrations.pack_vector
    fired = False

    def pack(values):
        nonlocal fired
        if not fired:
            fired = True
            with closing(sqlite3.connect(file)) as conn, conn:
                conn.execute(
                    "UPDATE session_memory SET embedding = ?, \"embeddingModel\" = 'new-model' "
                    "WHERE id = 1",
                    (value,),
                )
        return real_pack(values)

    monkeypatch.setattr(migrations, "pack_vector", pack)
    monkeypatch.setattr(migrations, "_CONVERSION_BATCH", 100)


def _model(file: Path) -> str:
    with closing(sqlite3.connect(file)) as conn:
        return conn.execute('SELECT "embeddingModel" FROM session_memory WHERE id = 1').fetchone()[
            0
        ]


def test_a_row_that_a_writer_replaced_with_a_blob_after_the_read_is_left_alone(
    old_file, monkeypatch
):
    fresh = migrations.pack_vector([1.0] * DIM)
    _writer_acts_once(old_file, monkeypatch, fresh)
    assert convert_sqlite_vectors()["session_memory"] == 6
    assert _values(old_file, "session_memory")[0] == fresh
    assert _model(old_file) == "new-model"


def test_a_row_that_an_old_writer_replaced_with_json_after_the_read_keeps_the_new_vector(
    old_file, monkeypatch
):
    stale = json.dumps([0.5] * DIM)
    _writer_acts_once(old_file, monkeypatch, stale)
    assert convert_sqlite_vectors()["session_memory"] == 6
    assert _values(old_file, "session_memory")[0] == stale
    assert _model(old_file) == "new-model"
    monkeypatch.undo()
    assert convert_sqlite_vectors()["session_memory"] == 1
    assert _values(old_file, "session_memory")[0] == migrations.pack_vector([0.5] * DIM)


def test_the_full_text_index_still_finds_a_converted_row(old_file):
    convert_sqlite_vectors()
    with closing(sqlite3.connect(old_file)) as conn:
        hits = conn.execute(
            "SELECT count(*) FROM session_memory_fts WHERE session_memory_fts MATCH 'c'"
        ).fetchone()
    assert hits == (9,)


def test_db_upgrade_prints_how_many_rows_it_converted(old_file, capsys):
    with pytest.raises(SystemExit) as done:
        cli.main(["db", "upgrade"])
    assert done.value.code == 0
    first = capsys.readouterr().out
    assert "memory: converted 12 SQLite vectors to float32 (session_memory 7" in first
    assert "one-way: the previous release cannot read this file" in first
    with pytest.raises(SystemExit):
        cli.main(["db", "upgrade"])
    assert "converted" not in capsys.readouterr().out


def test_a_postgresql_url_has_nothing_to_convert(monkeypatch):
    monkeypatch.setenv("MEMORY_DATABASE_URL", "postgresql+asyncpg://u:p@127.0.0.1:1/none")
    monkeypatch.setenv("MEMORY_DATABASE_DIRECT_URL", "postgresql+asyncpg://u:p@127.0.0.1:1/none")
    reset_settings_caches()
    assert convert_sqlite_vectors() == {}


def test_a_missing_file_has_nothing_to_convert(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORY_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path}/absent.db")
    monkeypatch.delenv("MEMORY_DATABASE_DIRECT_URL", raising=False)
    reset_settings_caches()
    assert convert_sqlite_vectors() == {}
    assert not (tmp_path / "absent.db").exists()
