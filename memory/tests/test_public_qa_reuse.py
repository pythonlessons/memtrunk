"""The import of one finished case into a new store: the copy, the digest and the refusals.

Every database here is a synthetic SQLite file with the real schema of the memory package. No test
opens a real benchmark store, calls a model or reaches the network.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine

from memtrunk_memory.repositories.purge import PURGE_TABLES
from memtrunk_memory.shared.models import MemoryBase
from tests.test_public_qa_catalog import manifest

pytest.importorskip(
    "memtrunk_benchmarks", reason="the benchmarks package ships beside memory/, not in it"
)

from memtrunk_benchmarks import _qa_catalog, _qa_reuse, _qa_store  # noqa: E402

Tweak = Callable[[sqlite3.Connection], None]
SESSION_OFFSETS = (0, 1, 3, 4, 8)


def schema(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}")
    MemoryBase.metadata.create_all(engine)
    engine.dispose()


def insert(conn: sqlite3.Connection, table: str, **values: Any) -> None:
    """Insert one row. A required column that the caller leaves out gets a filler value."""
    for _, name, kind, required, default, key in conn.execute(f'PRAGMA table_info("{table}")'):
        if required and default is None and not key and name not in values:
            values[name] = 0 if "INT" in kind.upper() else 0.0 if "FLOAT" in kind.upper() else "x"
    names = ", ".join(f'"{name}"' for name in values)
    conn.execute(
        f"INSERT INTO {table} ({names}) VALUES ({', '.join('?' * len(values))})",
        list(values.values()),
    )


def populate(conn: sqlite3.Connection, user: str, *, base: int, word: str) -> dict[str, list[int]]:
    """One case in every copied table. Ids have gaps, and two bases give two ranges."""
    caps = [base, base + 2, base + 5]
    sessions = [base + offset for offset in SESSION_OFFSETS]
    entities = [base + 1, base + 4, base + 9]
    jobs = [base + 1, base + 2]
    relations = [base + 5, base + 6]
    for index, cap in enumerate(caps):
        insert(
            conn, "memory_capture_turn", id=cap, captureKey=f"{user}-{index}", ts="2026-01-01",
            userId=user, role="user", content=f"{word} turn {index}",
        )  # fmt: skip
    rows: list[dict[str, Any]] = [
        {
            "sessionContentId": caps[0],
            "content": f"{word} apples",
            "embedding": b"\x00\x01\xff\xfe" * 4,
            "importance": 0.5,
            "concepts": '["a", "b"]',
        },
        {"sessionContentId": caps[1], "content": f"{word} apples and oranges"},
        {
            "content": f"{word} banana digest",
            "tier": "semantic",
            "sourceIds": json.dumps([sessions[0], sessions[1]]),
        },
        {
            "sessionContentId": caps[2],
            "content": f"{word} old fact",
            "isLatest": 0,
            "supersededBy": sessions[4],
        },
        {
            "content": f"{word} cherry fact",
            "tier": "semantic",
            "sourceIds": json.dumps([sessions[3]]),
            "confidence": 0.25,
        },
    ]
    for session, row in zip(sessions, rows, strict=True):
        insert(
            conn, "session_memory", id=session, userId=user, ts="2026-01-02", role="user",
            enrichedAt="2026-01-03", **row,
        )  # fmt: skip
    for entity, name in zip(entities, "xyz", strict=True):
        insert(
            conn, "memory_entity", id=entity, userId=user, name=f"{word}-{name}",
            normalizedName=f"{word}-{name}", firstSeenTs="2026-01-01", lastSeenTs="2026-01-02",
        )  # fmt: skip
    for number, (concept_id, memory) in enumerate(zip([3, 4, 7, 8], [0, 0, 2, 4], strict=True)):
        insert(
            conn, "memory_concept", id=base + concept_id, memoryId=sessions[memory], userId=user,
            concept=f"{word}-concept-{number}",
        )  # fmt: skip
    pairs = [(0, 0), (0, 2), (1, 2), (2, 4)]
    for mention, (entity, memory) in zip([2, 6, 7, 9], pairs, strict=True):
        insert(
            conn, "memory_entity_mention", id=base + mention, entityId=entities[entity],
            memoryId=sessions[memory], userId=user,
        )  # fmt: skip
    insert(
        conn, "memory_relation", id=relations[0], userId=user, sourceEntityId=entities[0],
        targetEntityId=entities[1], relationType="related_to", createdAt="2026-01-01",
        sourceMemoryIds=json.dumps([sessions[2]]), isLatest=0, supersededBy=relations[1],
    )  # fmt: skip
    insert(
        conn, "memory_relation", id=relations[1], userId=user, sourceEntityId=entities[1],
        targetEntityId=entities[2], relationType="related_to", createdAt="2026-01-01",
        sourceMemoryIds=json.dumps([sessions[2], sessions[4]]), weight=0.1,
    )  # fmt: skip
    for job, name in zip(jobs, ("s-a", "s-b"), strict=True):
        insert(
            conn, "consolidation_job", id=job, userId=user, sessionId=name,
            createdAt="2026-01-01", updatedAt="2026-01-01", status="done",
        )  # fmt: skip
    insert(conn, "consolidation_job_progress", jobId=jobs[0], units=3)
    insert(conn, "memory_principal_project", userId=user, project="/p", enabled=1)
    insert(
        conn, "digest_spend_daily", userId=user, bucketDay="2026-01-01",
        costUsd=0.2650000000000001, digestCount=5, updatedAt="2026-01-01",
    )  # fmt: skip
    for number in range(2):
        insert(
            conn, "memory_recall_stat", bucket="2026-01-01", userId=user, project="/p",
            metric="tier", key=f"k{number}", count=number + 1,
        )  # fmt: skip
    return {"sessions": sessions, "captures": caps, "entities": entities, "jobs": jobs}


def canonical(row: dict[str, Any]) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")


def make_source(
    root: Path,
    name: str,
    cases: dict[str, tuple[int, str]],
    *,
    gold: bool = True,
    summarizer: bool = True,
    tweak: Tweak | None = None,
) -> Path:
    """A finished run directory. *cases* maps a case id to the id base and the word of its rows."""
    run = root / name
    db = run / "store" / "benchmark.db"
    schema(db)
    ingest, golds, calls = [], [], []
    with closing(sqlite3.connect(db)) as conn:
        for case, (base, word) in cases.items():
            user = f"{case}~x1"
            ids = populate(conn, user, base=base, word=word)
            ingest.append({"id": case, "store_user": user, "sessions": 2, "digestRows": 3})
            golds.append(
                {
                    "id": user,
                    "refs": {str(s): f"{case}-ref-{n}" for n, s in enumerate(ids["sessions"])},
                }
            )
            calls += [
                {"id": f"{user}:{n}", "case": case, "ms": 1.5 + n, "ok": True} for n in range(2)
            ]
        calls.append({"id": "other~x1:0", "case": "other-case", "ms": 9.0, "ok": True})
        insert(conn, "memory_capture_turn", id=900, captureKey="orphan", ts="t", userId="orphan~zz",
               role="user", content="orphan turn")  # fmt: skip
        insert(conn, "memory_entity", id=900, userId="orphan~zz", name="o", normalizedName="o",
               firstSeenTs="t", lastSeenTs="t")  # fmt: skip
        insert(
            conn, "memory_entity_mention", id=900, entityId=900, memoryId=900, userId="orphan~zz"
        )
        if tweak:
            tweak(conn)
        conn.commit()
    (run / "manifest.json").write_text(json.dumps(manifest()), encoding="utf-8")
    (run / "DONE").write_text("done\n", encoding="utf-8")
    write_jsonl(run / "ingest.jsonl", ingest)
    if gold:
        write_jsonl(run / "gold.jsonl", golds)
    if summarizer:
        write_jsonl(run / "summarizer_calls.jsonl", calls)
    return run


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("template") / "benchmark.db"
    schema(path)
    with closing(sqlite3.connect(path)) as conn:
        populate(conn, "other~x1", base=51, word="other")
        conn.commit()
    return path


@pytest.fixture
def dest(tmp_path: Path, template: Path) -> Path:
    run = tmp_path / "dest"
    (run / "store").mkdir(parents=True)
    shutil.copy(template, run / "store" / "benchmark.db")
    return run


@pytest.fixture(scope="module")
def sources(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, _qa_catalog.Entry]]:
    """Two source runs. Their ids collide: the first case of each starts at the same base."""
    root = tmp_path_factory.mktemp("sources")
    make_source(root, "a", {"c-a1": (1, "alpha"), "c-a2": (101, "beta")})
    make_source(root, "b", {"c-b1": (1, "gamma")})
    yield {entry.case_id: entry for entry in _qa_catalog.scan(root).entries}


def db_of(run: Path) -> Path:
    return run / "store" / "benchmark.db"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def column(db: Path, sql: str, *params: Any) -> list[Any]:
    with closing(sqlite3.connect(db)) as conn:
        return [row[0] for row in conn.execute(sql, params)]


def counts(db: Path) -> dict[str, int]:
    names = (*_qa_reuse.COPIED, "session_memory_fts_docsize")
    with closing(sqlite3.connect(db)) as conn:
        return {name: conn.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in names}


def session_ids(db: Path, user: str) -> list[int]:
    return column(db, 'SELECT id FROM session_memory WHERE "userId" = ? ORDER BY id', user)


def test_the_copy_keeps_every_table_and_gives_new_ids(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    entry, user = sources["c-a1"], "c-a1~x1"
    source_sha = file_sha(entry.db_path)
    other_max = max(session_ids(db_of(dest), "other~x1"))
    result = _qa_reuse.import_case(entry, dest)
    assert file_sha(entry.db_path) == source_sha
    assert result.rows == {
        "memory_capture_turn": 3,
        "session_memory": 5,
        "memory_entity": 3,
        "memory_concept": 4,
        "memory_entity_mention": 4,
        "memory_relation": 2,
        "consolidation_job": 2,
        "consolidation_job_progress": 1,
        "memory_principal_project": 1,
        "digest_spend_daily": 1,
        "memory_recall_stat": 2,
    }
    assert (result.case_id, result.store_user, result.summarizer_rows) == ("c-a1", user, 2)
    assert (result.gold_copied, result.fts_rows) == (True, 5)
    source = _qa_reuse.case_digest(entry.db_path, user)
    copied = _qa_reuse.case_digest(db_of(dest), user, read_only=False)
    assert copied.tables == source.tables
    assert copied.sha256 == source.sha256 == result.digest
    new = session_ids(db_of(dest), user)
    assert new == list(range(other_max + 1, other_max + 6))
    assert set(new).isdisjoint(session_ids(entry.db_path, user))


def test_every_reference_names_a_row_of_the_copy(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    user = "c-a1~x1"
    _qa_reuse.import_case(sources["c-a1"], dest)
    db = db_of(dest)
    ids = session_ids(db, user)
    captures = column(db, 'SELECT id FROM memory_capture_turn WHERE "userId" = ? ORDER BY id', user)
    entities = column(db, 'SELECT id FROM memory_entity WHERE "userId" = ? ORDER BY id', user)
    relations = column(db, 'SELECT id FROM memory_relation WHERE "userId" = ? ORDER BY id', user)
    jobs = column(db, 'SELECT id FROM consolidation_job WHERE "userId" = ? ORDER BY id', user)
    assert column(
        db, 'SELECT "sessionContentId" FROM session_memory WHERE "userId" = ? ORDER BY id', user
    ) == [captures[0], captures[1], None, captures[2], None]
    assert column(
        db, 'SELECT "supersededBy" FROM session_memory WHERE "userId" = ? ORDER BY id', user
    ) == [None, None, None, ids[4], None]
    sources_of = column(
        db, 'SELECT "sourceIds" FROM session_memory WHERE "userId" = ? ORDER BY id', user
    )
    assert [json.loads(v) if v else None for v in sources_of] == [
        None, None, [ids[0], ids[1]], None, [ids[3]]
    ]  # fmt: skip
    assert column(
        db, 'SELECT "memoryId" FROM memory_concept WHERE "userId" = ? ORDER BY id', user
    ) == [ids[0], ids[0], ids[2], ids[4]]
    with closing(sqlite3.connect(db)) as conn:
        mentions = conn.execute(
            'SELECT "entityId", "memoryId" FROM memory_entity_mention WHERE "userId" = ? ORDER BY id',
            (user,),
        ).fetchall()
        relation_rows = conn.execute(
            'SELECT "sourceEntityId", "targetEntityId", "sourceMemoryIds", "supersededBy" '
            'FROM memory_relation WHERE "userId" = ? ORDER BY id',
            (user,),
        ).fetchall()
        progress = conn.execute(
            'SELECT "jobId", units FROM consolidation_job_progress WHERE "jobId" IN '
            '(SELECT id FROM consolidation_job WHERE "userId" = ?)',
            (user,),
        ).fetchall()
    assert mentions == [
        (entities[0], ids[0]), (entities[0], ids[2]), (entities[1], ids[2]), (entities[2], ids[4])
    ]  # fmt: skip
    assert [(s, t, json.loads(m), p) for s, t, m, p in relation_rows] == [
        (entities[0], entities[1], [ids[2]], relations[1]),
        (entities[1], entities[2], [ids[2], ids[4]], None),
    ]
    assert progress == [(jobs[0], 3)]


def test_the_full_text_index_finds_the_copied_rows_for_the_right_user(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    user = "c-a1~x1"
    _qa_reuse.import_case(sources["c-a1"], dest)
    ids = session_ids(db_of(dest), user)
    find = (
        "SELECT sm.id FROM session_memory_fts JOIN session_memory sm ON sm.id = "
        'session_memory_fts.rowid WHERE session_memory_fts MATCH ? AND sm."userId" = ? ORDER BY sm.id'
    )
    assert column(db_of(dest), find, "apples", user) == [ids[0], ids[1]]
    assert column(db_of(dest), find, "alpha", user) == ids
    assert column(db_of(dest), find, "alpha", "other~x1") == []
    assert column(db_of(dest), find, "other", user) == []
    assert column(db_of(dest), find, "other", "other~x1") != []
    with closing(sqlite3.connect(db_of(dest))) as conn:
        conn.execute(
            "INSERT INTO session_memory_fts(session_memory_fts, rank) VALUES('integrity-check', 1)"
        )


def test_the_blob_and_the_float_survive_the_copy(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    _qa_reuse.import_case(sources["c-a1"], dest)
    with closing(sqlite3.connect(db_of(dest))) as conn:
        kind, blob, importance = conn.execute(
            'SELECT typeof(embedding), embedding, importance FROM session_memory WHERE "userId" = ? '
            "ORDER BY id LIMIT 1",
            ("c-a1~x1",),
        ).fetchone()
        (cost,) = conn.execute(
            'SELECT "costUsd" FROM digest_spend_daily WHERE "userId" = ?', ("c-a1~x1",)
        ).fetchone()
    assert (kind, blob, importance, cost) == (
        "blob",
        b"\x00\x01\xff\xfe" * 4,
        0.5,
        0.2650000000000001,
    )


def test_the_run_directory_gets_the_same_rows_plus_two_keys(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    entry, user = sources["c-a1"], "c-a1~x1"
    result = _qa_reuse.import_case(entry, dest)
    ingest = _qa_store.load_rows(dest / "ingest.jsonl")
    assert list(ingest) == ["c-a1"]
    row = ingest["c-a1"]
    assert row == {
        **entry.ingest_row,
        "reusedFrom": {
            "runDir": "a",
            "manifestSha256": entry.manifest_sha256,
            "storeUser": user,
        },
        "corpusSha256": result.digest,
    }
    source_calls = [
        r for r in _qa_store.load_rows(entry.run_dir / "summarizer_calls.jsonl").values()
        if r["case"] == "c-a1"
    ]  # fmt: skip
    written = (dest / "summarizer_calls.jsonl").read_text(encoding="utf-8").splitlines()
    assert written == [canonical(r) for r in source_calls]
    gold = _qa_store.load_rows(dest / "gold.jsonl")[user]
    source_gold = _qa_reuse.gold_for(entry)
    assert source_gold is not None
    new = session_ids(db_of(dest), user)
    assert list(gold["refs"]) == [str(i) for i in new]
    assert list(gold["refs"].values()) == list(source_gold["refs"].values())


def test_a_shard_names_its_parent_in_the_provenance(tmp_path: Path, dest: Path) -> None:
    run = make_source(tmp_path / "stores" / "parent", "s1", {"c-s1": (1, "delta")})
    body = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    (run / "manifest.json").write_text(
        json.dumps(body | {"shard": {"index": 1, "count": 2}}), encoding="utf-8"
    )
    entry = _qa_catalog.scan(tmp_path / "stores").entries[0]
    _qa_reuse.import_case(entry, dest)
    assert _qa_store.load_rows(dest / "ingest.jsonl")["c-s1"]["reusedFrom"]["runDir"] == "parent/s1"


def test_cases_of_colliding_sources_get_ids_that_do_not_collide(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    results = [_qa_reuse.import_case(sources[case], dest) for case in ("c-a1", "c-a2", "c-b1")]
    users = [f"{case}~x1" for case in ("c-a1", "c-a2", "c-b1")]
    groups = [session_ids(db_of(dest), user) for user in (*users, "other~x1")]
    assert [len(group) for group in groups] == [5, 5, 5, 5]
    assert len({i for group in groups for i in group}) == 20
    for result, user, case in zip(results, users, ("c-a1", "c-a2", "c-b1"), strict=True):
        source = _qa_reuse.case_digest(sources[case].db_path, user)
        assert _qa_reuse.case_digest(db_of(dest), user, read_only=False).sha256 == source.sha256
        assert result.digest == source.sha256
    assert counts(db_of(dest))["session_memory"] == 20
    assert sorted(_qa_store.load_rows(dest / "ingest.jsonl")) == ["c-a1", "c-a2", "c-b1"]


def test_a_user_of_the_source_that_is_not_a_case_is_not_copied(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    _qa_reuse.import_case(sources["c-a1"], dest)
    for table in ("memory_capture_turn", "memory_entity", "memory_entity_mention"):
        assert column(
            db_of(dest), f'SELECT count(*) FROM {table} WHERE "userId" = ?', "orphan~zz"
        ) == [0]


def test_the_digest_does_not_depend_on_the_ids(tmp_path: Path) -> None:
    make_source(tmp_path, "p", {"c-same": (1, "same")})
    make_source(tmp_path, "q", {"c-same": (500, "same")})
    one = _qa_reuse.case_digest(db_of(tmp_path / "p"), "c-same~x1")
    two = _qa_reuse.case_digest(db_of(tmp_path / "q"), "c-same~x1")
    assert one == two
    assert one.tables["memory_recall_stat"].rows == 2
    assert _qa_reuse.case_digest(db_of(tmp_path / "p"), "nobody").tables["session_memory"].rows == 0


def test_the_digest_changes_when_one_value_changes(
    sources: dict[str, _qa_catalog.Entry], tmp_path: Path
) -> None:
    entry = sources["c-a1"]
    changed = tmp_path / "changed.db"
    shutil.copy(entry.db_path, changed)
    with closing(sqlite3.connect(changed)) as conn:
        conn.execute("UPDATE memory_concept SET concept = 'x' WHERE id = 4")
        conn.commit()
    one = _qa_reuse.case_digest(entry.db_path, "c-a1~x1")
    two = _qa_reuse.case_digest(changed, "c-a1~x1")
    assert one.sha256 != two.sha256
    assert {n for n in one.tables if one.tables[n] != two.tables[n]} == {"memory_concept"}


def test_the_digest_keeps_apart_values_that_print_alike() -> None:
    values = [None, 1, 1.0, "1", b"1", "n", ""]
    assert len({_qa_reuse._encode(value) for value in values}) == len(values)


def test_a_changed_source_row_with_a_recorded_digest_is_refused(
    sources: dict[str, _qa_catalog.Entry], dest: Path, tmp_path: Path
) -> None:
    entry, user = sources["c-a1"], "c-a1~x1"
    recorded = _qa_reuse.case_digest(entry.db_path, user).sha256
    tampered = tmp_path / "tampered.db"
    shutil.copy(entry.db_path, tampered)
    with closing(sqlite3.connect(tampered)) as conn:
        conn.execute("UPDATE session_memory SET content = content || '!' WHERE id = 2")
        conn.commit()
    changed = dataclasses.replace(
        entry, db_path=tampered, ingest_row={**entry.ingest_row, "corpusSha256": recorded}
    )
    before = (file_sha(db_of(dest)), counts(db_of(dest)))
    with pytest.raises(_qa_reuse.ReuseRefused, match="do not match the digest"):
        _qa_reuse.import_case(changed, dest)
    assert (file_sha(db_of(dest)), counts(db_of(dest))) == before
    assert not (dest / "ingest.jsonl").exists()


def test_an_unchanged_source_with_a_recorded_digest_is_accepted(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    entry = sources["c-a1"]
    recorded = _qa_reuse.case_digest(entry.db_path, "c-a1~x1").sha256
    known = dataclasses.replace(entry, ingest_row={**entry.ingest_row, "corpusSha256": recorded})
    assert known.digest == recorded
    assert _qa_reuse.import_case(known, dest).digest == recorded


def test_a_case_that_the_run_directory_already_holds_is_refused(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    _qa_reuse.import_case(sources["c-a1"], dest)
    before = counts(db_of(dest))
    with pytest.raises(_qa_reuse.ReuseRefused, match="already holds an ingest row"):
        _qa_reuse.import_case(sources["c-a1"], dest)
    assert counts(db_of(dest)) == before


def test_a_crash_before_the_ingest_row_is_repaired_by_the_next_import(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    user = "c-a1~x1"
    first = _qa_reuse.import_case(sources["c-a1"], dest)
    ids = session_ids(db_of(dest), user)
    (dest / "ingest.jsonl").write_text("", encoding="utf-8")
    second = _qa_reuse.import_case(sources["c-a1"], dest)
    assert second.digest == first.digest
    assert session_ids(db_of(dest), user) == ids
    assert counts(db_of(dest))["session_memory"] == 10
    assert len(_qa_store.load_rows(dest / "gold.jsonl")) == 1
    assert len(_qa_store.load_rows(dest / "summarizer_calls.jsonl")) == 2
    assert list(_qa_store.load_rows(dest / "ingest.jsonl")) == ["c-a1"]


def test_a_row_in_a_table_that_the_import_does_not_copy_is_refused(
    tmp_path: Path, dest: Path
) -> None:
    def report(conn: sqlite3.Connection) -> None:
        insert(conn, "memory_agent_report", id=1, userId="c-r~x1", memoryId=1)

    make_source(tmp_path / "stores", "r", {"c-r": (1, "rho")}, tweak=report)
    entry = _qa_catalog.scan(tmp_path / "stores").entries[0]
    before = counts(db_of(dest))
    with pytest.raises(_qa_reuse.ReuseRefused, match="memory_agent_report: the case has 1 rows"):
        _qa_reuse.import_case(entry, dest)
    assert counts(db_of(dest)) == before


def test_a_reference_that_names_no_row_of_the_case_is_refused(tmp_path: Path, dest: Path) -> None:
    def dangle(conn: sqlite3.Connection) -> None:
        conn.execute('UPDATE memory_concept SET "memoryId" = 9999 WHERE id = 4')

    make_source(tmp_path / "stores", "d", {"c-d": (1, "dee")}, tweak=dangle)
    entry = _qa_catalog.scan(tmp_path / "stores").entries[0]
    with pytest.raises(_qa_reuse.ReuseRefused, match=r"memory_concept\.memoryId: the id 9999"):
        _qa_reuse.import_case(entry, dest)
    assert counts(db_of(dest))["memory_concept"] == 4


def test_a_gold_map_with_an_unknown_memory_id_rolls_the_copy_back(
    tmp_path: Path, dest: Path
) -> None:
    run = make_source(tmp_path / "stores", "g", {"c-g": (1, "gee")})
    gold = _qa_store.load_rows(run / "gold.jsonl")["c-g~x1"]
    write_jsonl(run / "gold.jsonl", [{**gold, "refs": {**gold["refs"], "9999": "ref"}}])
    entry = _qa_catalog.scan(tmp_path / "stores").entries[0]
    before = counts(db_of(dest))
    with pytest.raises(_qa_reuse.ReuseRefused, match="gold map names a memory id"):
        _qa_reuse.import_case(entry, dest)
    assert counts(db_of(dest)) == before
    assert not (dest / "gold.jsonl").exists()


def test_a_broken_full_text_index_rolls_the_copy_back(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    with closing(sqlite3.connect(db_of(dest))) as conn:
        conn.execute("DROP TRIGGER session_memory_ai")
        conn.commit()
    before = counts(db_of(dest))
    with pytest.raises(_qa_reuse.ReuseRefused, match="session_memory_fts: 0 index entries for 5"):
        _qa_reuse.import_case(sources["c-a1"], dest)
    assert counts(db_of(dest)) == before
    assert not (dest / "ingest.jsonl").exists()


def test_a_destination_with_other_columns_is_refused(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    with closing(sqlite3.connect(db_of(dest))) as conn:
        conn.execute("ALTER TABLE memory_concept ADD COLUMN extra TEXT")
        conn.commit()
    with pytest.raises(_qa_reuse.ReuseRefused, match="memory_concept: the columns"):
        _qa_reuse.import_case(sources["c-a1"], dest)
    assert counts(db_of(dest))["session_memory"] == 5


def test_the_import_does_not_create_a_database(
    sources: dict[str, _qa_catalog.Entry], tmp_path: Path
) -> None:
    with pytest.raises(_qa_reuse.ReuseRefused, match="no database file"):
        _qa_reuse.import_case(sources["c-a1"], tmp_path / "empty")
    assert not db_of(tmp_path / "empty").exists()


def test_a_source_without_gold_and_summarizer_files_imports_with_no_such_rows(
    tmp_path: Path, dest: Path
) -> None:
    make_source(tmp_path / "stores", "raw", {"c-w": (1, "wow")}, gold=False, summarizer=False)
    result = _qa_reuse.import_case(_qa_catalog.scan(tmp_path / "stores").entries[0], dest)
    assert (result.gold_copied, result.summarizer_rows) == (False, 0)
    assert not (dest / "gold.jsonl").exists()
    assert not (dest / "summarizer_calls.jsonl").exists()
    assert list(_qa_store.load_rows(dest / "ingest.jsonl")) == ["c-w"]


def test_a_caller_that_holds_the_run_directory_passes_it_in(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    with _qa_store.RunDir(dest) as run:
        _qa_reuse.import_case(sources["c-a1"], dest, run=run)
        with pytest.raises(_qa_store.StoreError, match="another run holds"):
            _qa_reuse.import_case(sources["c-a2"], dest)
    assert list(_qa_store.load_rows(dest / "ingest.jsonl")) == ["c-a1"]


def test_the_import_refuses_a_source_that_holds_no_row_of_the_case(
    sources: dict[str, _qa_catalog.Entry], dest: Path
) -> None:
    ghost = dataclasses.replace(sources["c-a1"], store_user="nobody~x1")
    with pytest.raises(_qa_reuse.ReuseRefused, match="holds no row of this case"):
        _qa_reuse.import_case(ghost, dest)


def test_every_user_scoped_purge_table_is_copied_or_known_to_be_empty() -> None:
    handled = {*_qa_reuse.COPIED, *_qa_reuse.MUST_BE_EMPTY}
    assert set(PURGE_TABLES) - handled == set(), (
        "A user scoped table of the memory purge is neither copied by _qa_reuse nor checked to be "
        "empty. Add it to TABLES or to _EMPTY_SCOPES in memtrunk_benchmarks/_qa_reuse.py."
    )


def test_the_tables_that_the_import_names_exist_in_the_schema(tmp_path: Path) -> None:
    db = tmp_path / "schema.db"
    schema(db)
    with closing(sqlite3.connect(db)) as conn:
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
        assert {*_qa_reuse.COPIED, *_qa_reuse.MUST_BE_EMPTY} <= names
        conn.execute("ATTACH DATABASE ? AS src", (str(db),))
        _qa_reuse._check_no_other_rows(conn, "src", "nobody")
        for table in _qa_reuse.TABLES:
            assert _qa_reuse._fetch(conn, "main", table, "nobody") == (
                [r[1] for r in conn.execute(f'PRAGMA table_info("{table.name}")')],
                [],
            )


def test_a_source_with_data_in_its_write_ahead_log_is_refused(tmp_path: Path, dest: Path) -> None:
    run = make_source(tmp_path / "stores", "w", {"c-w": (1, "wal")})
    holder = sqlite3.connect(db_of(run))
    try:
        holder.execute("PRAGMA journal_mode = WAL")
        holder.execute("PRAGMA wal_autocheckpoint = 0")
        holder.execute("UPDATE session_memory SET content = 'newer' WHERE id = 1")
        holder.commit()
        assert db_of(run).with_name("benchmark.db-wal").stat().st_size > 0
        entry = _qa_catalog.scan(tmp_path / "stores").entries[0]
        before = counts(db_of(dest))
        with pytest.raises(_qa_reuse.ReuseRefused, match="write-ahead log holds data"):
            _qa_reuse.import_case(entry, dest)
        with pytest.raises(_qa_reuse.ReuseRefused, match="write-ahead log holds data"):
            _qa_reuse.case_digest(entry.db_path, entry.store_user)
        assert counts(db_of(dest)) == before
    finally:
        holder.close()


def test_a_source_with_an_empty_write_ahead_log_is_accepted(tmp_path: Path, dest: Path) -> None:
    run = make_source(tmp_path / "stores", "e", {"c-e": (1, "empty")})
    db_of(run).with_name("benchmark.db-wal").write_bytes(b"")
    entry = _qa_catalog.scan(tmp_path / "stores").entries[0]
    assert _qa_reuse.import_case(entry, dest).rows["session_memory"] == 5


def test_a_locked_destination_is_refused_and_nothing_changes(
    sources: dict[str, _qa_catalog.Entry], dest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_qa_reuse, "BUSY_TIMEOUT_S", 0.05)
    before = counts(db_of(dest))
    holder = sqlite3.connect(db_of(dest), isolation_level=None)
    try:
        holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(_qa_reuse.ReuseRefused, match="destination database is locked"):
            _qa_reuse.import_case(sources["c-a1"], dest)
    finally:
        holder.close()
    assert counts(db_of(dest)) == before
    assert not (dest / "ingest.jsonl").exists()
    assert _qa_reuse.import_case(sources["c-a1"], dest).rows["session_memory"] == 5


def changed_digest(
    entry: _qa_catalog.Entry, tmp_path: Path, sql: str
) -> tuple[_qa_reuse.CaseDigest, _qa_reuse.CaseDigest]:
    copy = tmp_path / "copy.db"
    shutil.copy(entry.db_path, copy)
    with closing(sqlite3.connect(copy)) as conn:
        assert conn.execute(sql).rowcount > 0
        conn.commit()
    return (
        _qa_reuse.case_digest(entry.db_path, entry.store_user),
        _qa_reuse.case_digest(copy, entry.store_user),
    )


@pytest.mark.parametrize(
    ("sql", "table"),
    [
        (
            "UPDATE digest_spend_daily SET costUsd = 0.2650000000000002",
            "digest_spend_daily",
        ),
        ("UPDATE session_memory SET concepts = '' WHERE id = 2", "session_memory"),
        (
            "UPDATE session_memory SET embedding = X'0001fffe0001fffe0001fffe0001fffd' WHERE id = 1",
            "session_memory",
        ),
        (
            "UPDATE session_memory SET importance = 0.5000000000000001 WHERE id = 1",
            "session_memory",
        ),
    ],
    ids=["real-last-digit", "null-to-empty-text", "blob-byte", "real-in-another-table"],
)
def test_the_digest_sees_the_smallest_change_of_a_value(
    sources: dict[str, _qa_catalog.Entry], tmp_path: Path, sql: str, table: str
) -> None:
    one, two = changed_digest(sources["c-a1"], tmp_path, sql)
    assert one.sha256 != two.sha256
    assert {name for name in one.tables if one.tables[name] != two.tables[name]} == {table}


@pytest.mark.parametrize(
    "ids",
    ["[[1]]", '[{"a": 1}]', "[true]", "[1.0]", '"x"', "{}", "[1, 99]"],
)
def test_a_json_id_list_with_anything_but_ids_of_the_case_is_refused(
    tmp_path: Path, dest: Path, ids: str
) -> None:
    def hostile(conn: sqlite3.Connection) -> None:
        conn.execute("UPDATE session_memory SET sourceIds = ? WHERE id = 4", (ids,))

    make_source(tmp_path / "stores", "h", {"c-h": (1, "hostile")}, tweak=hostile)
    entry = _qa_catalog.scan(tmp_path / "stores").entries[0]
    with pytest.raises(_qa_reuse.ReuseRefused, match=r"session_memory\.sourceIds"):
        _qa_reuse.import_case(entry, dest)
    assert counts(db_of(dest))["session_memory"] == 5


@pytest.mark.parametrize("refs", [[], None, "text", {"abc": "ref"}, [["1", "ref"]], {"1.5": "r"}])
def test_a_gold_map_that_is_not_a_map_of_memory_ids_is_refused(
    tmp_path: Path, dest: Path, refs: Any
) -> None:
    run = make_source(tmp_path / "stores", "gm", {"c-gm": (1, "gold")})
    write_jsonl(run / "gold.jsonl", [{"id": "c-gm~x1", "refs": refs}])
    entry = _qa_catalog.scan(tmp_path / "stores").entries[0]
    before = counts(db_of(dest))
    with pytest.raises(_qa_reuse.ReuseRefused, match="gold map"):
        _qa_reuse.import_case(entry, dest)
    assert counts(db_of(dest)) == before
    assert not (dest / "gold.jsonl").exists()


# Columns that end in Id, Ids or By and hold no id of a copied row. Each one is text that the
# import copies as it is.
TEXT_COLUMNS = {
    "userId": "the owner key, which the import keeps as the same store_user",
    "sessionId": "the id of the client session, a text",
    "agentId": "the name of the agent, a text",
    "correlationId": "a text that the client chose",
    "claimedBy": "the name of the worker that claimed a job, a text",
}


def test_every_column_that_looks_like_an_id_is_mapped_or_known_to_be_text(tmp_path: Path) -> None:
    db = tmp_path / "schema.db"
    schema(db)
    unknown = []
    with closing(sqlite3.connect(db)) as conn:
        for table in _qa_reuse.TABLES:
            mapped = {name for name, _ in (*table.refs, *table.json_refs)}
            for _, name, *_ in conn.execute(f'PRAGMA table_info("{table.name}")'):
                looks_like_id = name.endswith(("Id", "Ids", "By")) or "MemoryIds" in name
                if looks_like_id and name not in mapped and name not in TEXT_COLUMNS:
                    unknown.append(f"{table.name}.{name}")
    assert unknown == [], (
        "A column looks like an id but _qa_reuse neither maps it nor knows it as text. "
        "Add it to refs or json_refs in TABLES, or to TEXT_COLUMNS with a reason."
    )


def recall_wrote(db: Path, user: str) -> None:
    """What one recall writes: the access counters of the rows and a row in the recall stat."""
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "UPDATE session_memory SET accessCount = accessCount + 2, "
            "lastAccessedAt = '2026-12-10T10:00:00Z' WHERE userId = ?",
            (user,),
        )
        conn.execute("UPDATE memory_recall_stat SET count = count + 7 WHERE userId = ?", (user,))
        insert(conn, "memory_recall_stat", bucket="2026-12-10", userId=user, project="/p",
               metric="outcome", key="injected", count=1)  # fmt: skip
        conn.commit()


def test_the_digest_ignores_the_state_that_recall_writes(
    sources: dict[str, _qa_catalog.Entry], tmp_path: Path
) -> None:
    entry = sources["c-a1"]
    copy = tmp_path / "recalled.db"
    shutil.copy(entry.db_path, copy)
    recall_wrote(copy, entry.store_user)
    one = _qa_reuse.case_digest(entry.db_path, entry.store_user)
    two = _qa_reuse.case_digest(copy, entry.store_user)
    assert one.sha256 == two.sha256
    assert one.tables["session_memory"] == two.tables["session_memory"]
    assert (one.tables["memory_recall_stat"].rows, two.tables["memory_recall_stat"].rows) == (2, 3)


def test_the_digest_still_sees_any_other_column_next_to_the_recall_counters(
    sources: dict[str, _qa_catalog.Entry], tmp_path: Path
) -> None:
    sql = "UPDATE session_memory SET accessCount = 9, importance = importance + 1 WHERE id = 1"
    one, two = changed_digest(sources["c-a1"], tmp_path, sql)
    assert one.sha256 != two.sha256


def test_a_chain_of_copies_survives_a_recall_between_the_copies(
    sources: dict[str, _qa_catalog.Entry], tmp_path: Path, template: Path
) -> None:
    entry = sources["c-a1"]
    first, second = tmp_path / "b", tmp_path / "c"
    for run in (first, second):
        (run / "store").mkdir(parents=True)
        shutil.copy(template, db_of(run))
    recorded = _qa_reuse.import_case(entry, first).digest
    (first / "manifest.json").write_text(json.dumps(manifest()), encoding="utf-8")
    (first / "DONE").write_text("done\n", encoding="utf-8")
    recall_wrote(db_of(first), entry.store_user)
    middle = next(e for e in _qa_catalog.scan(tmp_path).entries if e.run_dir == first)
    assert middle.digest == recorded

    result = _qa_reuse.import_case(middle, second)

    assert result.digest == recorded
    assert result.rows["memory_recall_stat"] == 3
    assert column(db_of(second), "SELECT max(accessCount) FROM session_memory") == [2]
