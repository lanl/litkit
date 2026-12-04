"""Tests for litkit.db: schema creation, file registration, chunk-to-paper lookups."""

import sqlite3
import sys
from types import SimpleNamespace

import pytest

from conftest import SCHEMA_0_3_33
from litkit.db import already_processed, chunk_ids_to_paper_ids, init_db, register_file, schema


@pytest.fixture
def conn(tmp_path):
    c = init_db(tmp_path / "sqlite" / "litkit.sqlite3")
    yield c
    c.close()


def _names(conn, kind):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type=? AND name NOT LIKE 'sqlite_%'", (kind,)
    )
    return {r[0] for r in rows}


def test_init_db_creates_schema_and_pragmas(conn):
    assert _names(conn, "table") == {"papers", "chunks", "files", "workspace_meta", "citation_targets"}
    assert {
        "papers_pmcid_uq",
        "papers_pmid_uq",
        "papers_doc_id_uq",
        "papers_doi_lower",
        "papers_year",
    } <= _names(conn, "index")
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "truncate"
    assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2  # FULL
    cols = {r[1] for r in conn.execute("PRAGMA table_info(papers)")}
    assert {"doc_id", "pmid", "pmcid", "doi", "year", "authors", "journal", "title", "abstract", "in_index"} <= cols
    chunk_cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)")}
    assert {"paper_id", "ord", "text", "page", "section", "in_index"} <= chunk_cols


def test_init_db_is_idempotent(tmp_path):
    path = tmp_path / "db.sqlite3"
    c = init_db(path)
    c.execute("INSERT INTO papers(doc_id, pmid, pmcid) VALUES ('d1', '1', 'PMC1')")
    c.commit()
    c.close()
    c = init_db(path)
    assert c.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 1
    c.close()


@pytest.mark.parametrize("existing", [False, True])
def test_concurrent_wal_initializers(tmp_path, existing):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path = tmp_path / "shared.sqlite3"
    if existing:
        init_db(path).close()
    gate = Barrier(16)

    def initialize():
        gate.wait(timeout=15)
        conn = init_db(path, "WAL", busy_timeout_ms=5000)
        try:
            return conn.execute("PRAGMA journal_mode").fetchone(), _names(conn, "table")
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=gate.parties) as executor:
        futures = [executor.submit(initialize) for _ in range(gate.parties)]
        for future in futures:
            mode, tables = future.result(timeout=20)
            assert mode == ("wal",)
            assert {"papers", "chunks", "files"} <= tables


def test_busy_journal_switch_uses_one_deadline_and_restores_timeout(tmp_path, monkeypatch):
    from contextlib import closing

    path = tmp_path / "busy.sqlite3"
    with closing(init_db(path)) as owner, closing(sqlite3.connect(path)) as waiter:
        owner.execute("BEGIN EXCLUSIVE")
        clock = [0.0]
        monkeypatch.setattr(schema.time, "monotonic", lambda: clock[0])

        def advance(seconds):
            assert waiter.execute("PRAGMA busy_timeout").fetchone() == (0,)
            clock[0] += seconds

        monkeypatch.setattr(schema.time, "sleep", advance)
        with pytest.raises(sqlite3.OperationalError) as caught:
            schema._set_journal_mode(waiter, "WAL", 40)
        assert caught.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
        assert clock[0] == pytest.approx(0.04)
        assert waiter.execute("PRAGMA busy_timeout").fetchone() == (40,)


def test_unsupported_journal_mode_falls_back_to_truncate(tmp_path):
    c = init_db(tmp_path / "db.sqlite3", journal_mode="DELETE")
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "truncate"
    c.close()


def test_pmcid_is_unique_but_empty_ids_may_repeat(conn):
    conn.execute("INSERT INTO papers(doc_id, pmid, pmcid) VALUES ('a', '1', 'PMC1')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO papers(doc_id, pmid, pmcid) VALUES ('b', '2', 'PMC1')")
    # PubMed-only records have pmcid '' and must not collide with each other.
    conn.execute("INSERT INTO papers(doc_id, pmid, pmcid) VALUES ('c', '3', '')")
    conn.execute("INSERT INTO papers(doc_id, pmid, pmcid) VALUES ('d', '4', '')")


# Databases created before doc_id was added in 0.3.34 (#10): the 0.3.33 schema, and
# an older one without in_index. Paper 2 has no files row.
PRE_DOC_ID_SCHEMAS = {
    "0.3.33": SCHEMA_0_3_33
    + "INSERT INTO papers(pmid, pmcid, title, in_index) VALUES ('1', 'PMC1', 'kept', 1);"
    "INSERT INTO papers(pmid, pmcid, title, in_index) VALUES ('2', '', 'no file', 1);"
    "INSERT INTO chunks(paper_id, ord, text, in_index) VALUES (1, 0, 'body', 1);",
    "no in_index": (
        "CREATE TABLE papers (id INTEGER PRIMARY KEY AUTOINCREMENT, pmid TEXT, pmcid TEXT,"
        " title TEXT, abstract TEXT);"
        "CREATE TABLE chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, paper_id INTEGER NOT NULL,"
        " ord INTEGER NOT NULL, text TEXT NOT NULL);"
        "CREATE TABLE files (path TEXT PRIMARY KEY, size INTEGER, mtime REAL, paper_id INTEGER);"
        "INSERT INTO papers(pmid, pmcid, title) VALUES ('1', 'PMC1', 'kept');"
        "INSERT INTO papers(pmid, pmcid, title) VALUES ('2', '', 'no file');"
        "INSERT INTO chunks(paper_id, ord, text) VALUES (1, 0, 'body');"
    ),
}
# Paper 1 was seen under two member paths; the build keeps the first as its doc_id.
OLD_FILES = [("tar:///data/a.tar!/x/PMC1.nxml", 1), ("tar:///data/b.tar!/y/PMC1.nxml", 1)]


def _old_db(path, version, files=OLD_FILES):
    old = sqlite3.connect(path)
    old.executescript(PRE_DOC_ID_SCHEMAS[version])
    old.executemany("INSERT INTO files(path, size, mtime, paper_id) VALUES (?, 1, 1.0, ?)", files)
    old.commit()
    old.close()


# A build keeps the doc_id of the archive it read a paper from first, which need not be
# the alphabetically first path.
@pytest.mark.parametrize("files", [OLD_FILES, OLD_FILES[::-1]], ids=["a first", "b first"])
@pytest.mark.parametrize("version", PRE_DOC_ID_SCHEMAS)
def test_init_db_upgrades_database_created_before_doc_id(tmp_path, version, files):
    """#10: SCHEMA created the doc_id index before the migration added the column, so
    these databases failed to open with "no such column: doc_id". Old papers get the
    doc_id a build gives them, the path they were first read from, so multi-node merges
    and segment ingestion can find them."""
    path = tmp_path / "old.sqlite3"
    _old_db(path, version, files)
    in_index = 1 if version == "0.3.33" else 0  # the migration must not reset it
    for _ in range(2):  # the upgrade, then a normal reopen
        c = init_db(path)
        assert c.execute("SELECT title, in_index, doc_id FROM papers ORDER BY id").fetchall() == [
            ("kept", in_index, files[0][0]),
            ("no file", in_index, None),
        ]
        assert c.execute("SELECT text, in_index FROM chunks").fetchall() == [("body", in_index)]
        assert {"papers_doc_id_uq", "chunks_paper_ord"} <= _names(c, "index")
        with pytest.raises(sqlite3.IntegrityError):
            c.execute("INSERT INTO papers(doc_id) VALUES (?)", (files[0][0],))
        c.close()


def test_doc_id_migration_is_redone_after_a_crash(tmp_path, monkeypatch):
    """#10: the column and its values are added in one transaction. A crash between
    adding the column and filling it in must not leave old papers at NULL."""
    path = tmp_path / "old.sqlite3"
    _old_db(path, "0.3.33")

    def crash(cur):
        raise KeyboardInterrupt

    monkeypatch.setattr(schema, "_fill_doc_ids", crash)
    with pytest.raises(KeyboardInterrupt):
        init_db(path)
    with sqlite3.connect(path) as c:
        assert "doc_id" not in {r[1] for r in c.execute("PRAGMA table_info(papers)")}
    monkeypatch.undo()
    c = init_db(path)
    assert c.execute("SELECT doc_id FROM papers WHERE id = 1").fetchone() == (OLD_FILES[0][0],)
    c.close()


@pytest.mark.parametrize("mode", ["deferred", "autocommit"])
def test_doc_id_migration_joins_a_transaction_the_caller_has_open(tmp_path, mode):
    """#10: a caller with uncommitted work, in legacy or autocommit mode, upgrades the
    database without "cannot start a transaction within a transaction", and its work
    still commits or rolls back with it."""
    path = tmp_path / "old.sqlite3"
    _old_db(path, "0.3.33")
    for keep in (False, True):
        c = sqlite3.connect(path, **({"autocommit": True} if mode == "autocommit" else {}))
        if mode == "autocommit":
            c.execute("BEGIN")
        c.execute("INSERT INTO papers(title) VALUES ('caller')")
        schema.ensure_in_index_columns(c)
        (c.commit if keep else c.rollback)()
        if mode == "autocommit":
            c.execute("COMMIT" if keep else "ROLLBACK")
        c.close()
        with sqlite3.connect(path) as check:
            titles = [r[0] for r in check.execute("SELECT title FROM papers ORDER BY id")]
            cols = {r[1] for r in check.execute("PRAGMA table_info(papers)")}
        assert titles == ["kept", "no file"] + ["caller"] * keep
        assert ("doc_id" in cols) == keep
    c = init_db(path)
    assert c.execute("SELECT doc_id FROM papers WHERE id = 1").fetchone() == (OLD_FILES[0][0],)
    c.close()


def test_doc_id_migration_commits_on_an_autocommit_connection(tmp_path):
    """#10: with autocommit=True, Connection.commit() does nothing, so an explicit BEGIN
    left open would lose the upgrade when the connection closes."""
    path = tmp_path / "old.sqlite3"
    _old_db(path, "0.3.33")
    c = sqlite3.connect(path, autocommit=True)
    schema._add_doc_id_column(c)
    assert not c.in_transaction
    c.close()
    with sqlite3.connect(path) as check:
        assert check.execute("SELECT doc_id FROM papers WHERE id = 1").fetchone() == (
            OLD_FILES[0][0],
        )
    check.close()


@pytest.mark.parametrize("mode", ["autocommit", "caller transaction"])
def test_doc_id_migration_rolls_back_only_itself_after_a_crash(tmp_path, monkeypatch, mode):
    """#10: a crash while filling in doc_id undoes the column, and leaves neither an open
    transaction nor the caller's own uncommitted work undone."""
    path = tmp_path / "old.sqlite3"
    _old_db(path, "0.3.33")

    def crash(cur):
        raise KeyboardInterrupt

    monkeypatch.setattr(schema, "_fill_doc_ids", crash)
    c = sqlite3.connect(path, autocommit=True)
    if mode == "caller transaction":
        c.execute("BEGIN")
        c.execute("INSERT INTO papers(title) VALUES ('caller')")
    with pytest.raises(KeyboardInterrupt):
        schema._add_doc_id_column(c)
    assert c.in_transaction == (mode == "caller transaction")
    if c.in_transaction:
        c.execute("COMMIT")
    c.close()
    with sqlite3.connect(path) as check:
        titles = [r[0] for r in check.execute("SELECT title FROM papers ORDER BY id")]
        cols = {r[1] for r in check.execute("PRAGMA table_info(papers)")}
    check.close()
    assert "doc_id" not in cols
    assert titles == ["kept", "no file"] + ["caller"] * (mode == "caller transaction")


def test_doc_id_migration_waits_for_another_process_migrating_the_same_database(
    tmp_path, monkeypatch
):
    """#10: two jobs opening the same old database at once. The second waits for the
    first's migration and finds the column there, instead of failing with "database is
    locked" or "duplicate column name: doc_id"."""
    import threading

    path = tmp_path / "old.sqlite3"
    _old_db(path, "0.3.33")
    fill, second = schema._fill_doc_ids, {}

    def open_second():
        try:
            init_db(path, busy_timeout_ms=30000).close()
            second["ok"] = True
        except Exception as e:  # reported by the assertion below
            second["error"] = e

    def fill_then_race(cur):
        fill(cur)
        monkeypatch.setattr(schema, "_fill_doc_ids", fill)
        second["thread"] = threading.Thread(target=open_second)
        second["thread"].start()
        second["thread"].join(1.0)  # the first still holds its transaction

    monkeypatch.setattr(schema, "_fill_doc_ids", fill_then_race)
    init_db(path).close()
    second["thread"].join(60)
    assert second.get("ok"), second.get("error")
    c = init_db(path)
    assert c.execute("SELECT doc_id FROM papers WHERE id = 1").fetchone() == (OLD_FILES[0][0],)
    c.close()


OPEN_AT = """\
import sys, time
from litkit.db.schema import init_db, init_shard_db
kind, path, start = sys.argv[1], sys.argv[2], float(sys.argv[3])
while time.time() < start:
    pass
(init_db(path) if kind == "db" else init_shard_db(path, 0)).close()
"""


def test_old_database_opened_by_many_processes_at_once_is_upgraded_by_one(tmp_path):
    """#10: jobs started together (a consumer and producers, or several workers) each
    check for the missing columns and add them. Unlocked, the late ones failed with
    "duplicate column name". Every opener must succeed, three times over."""
    import subprocess
    import time

    for attempt in range(3):
        path = tmp_path / f"old{attempt}.sqlite3"
        _old_db(path, "0.3.33")
        start = str(time.time() + 3)
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", OPEN_AT, ("db", "shard")[i % 2], str(path), start],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for i in range(16)
        ]
        outs = [p.communicate(timeout=120)[0] for p in procs]
        assert [p.returncode for p in procs] == [0] * 16, "\n".join(o for o in outs if o)
        c = init_db(path)
        assert c.execute("SELECT doc_id FROM papers WHERE id = 1").fetchone() == (OLD_FILES[0][0],)
        c.close()


def test_doc_id_migration_skips_a_column_another_process_added(tmp_path):
    """#10: the column is checked again once the migration holds the write lock."""
    path = tmp_path / "old.sqlite3"
    _old_db(path, "0.3.33")
    with sqlite3.connect(path) as c:
        c.execute("ALTER TABLE papers ADD COLUMN doc_id TEXT")
        c.execute("UPDATE papers SET doc_id = 'set elsewhere' WHERE id = 1")
    c = sqlite3.connect(path)
    schema._add_doc_id_column(c)
    assert c.execute("SELECT doc_id FROM papers ORDER BY id").fetchall() == [
        ("set elsewhere",),
        (None,),
    ]
    c.close()


# ---------------------------------------------------------------- files table


def _st(size, mtime):
    return SimpleNamespace(st_size=size, st_mtime=mtime)


def test_register_then_already_processed(conn):
    cur = conn.cursor()
    path = "tar:///data/a.tar!/x.nxml"
    assert not already_processed(cur, path, _st(10, 1.5))
    register_file(cur, path, 7, _st(10, 1.5))
    assert already_processed(cur, path, _st(10, 1.5))
    assert not already_processed(cur, path, _st(11, 1.5))  # size changed
    assert not already_processed(cur, path, _st(10, 2.5))  # mtime changed
    assert not already_processed(cur, path + "x", _st(10, 1.5))


def test_register_file_replaces_previous_record(conn):
    cur = conn.cursor()
    register_file(cur, "p", 1, _st(10, 1.0))
    register_file(cur, "p", 2, _st(20, 2.0))
    assert cur.execute("SELECT size, mtime, paper_id FROM files").fetchall() == [(20, 2.0, 2)]


# ------------------------------------------------------- chunk_ids_to_paper_ids


def _add_chunks(conn, n):
    """n chunks, chunk i belongs to paper i % 7 + 1."""
    conn.executemany(
        "INSERT INTO chunks(id, paper_id, ord, text) VALUES (?, ?, 0, 't')",
        [(i, i % 7 + 1) for i in range(1, n + 1)],
    )


def test_chunk_ids_to_paper_ids_across_batches(conn):
    _add_chunks(conn, 1203)
    # 1203 ids plus 2 that don't exist: 3 batches of 500 (500, 500, 205).
    ids = list(range(1, 1204)) + [5000, 5001]
    got = chunk_ids_to_paper_ids(conn, ids)
    assert got == {i: i % 7 + 1 for i in range(1, 1204)}


class _CountingConn:
    """Wraps a connection and records the number of '?' in each SELECT ... IN query."""

    def __init__(self, conn):
        self._conn = conn
        self.params_per_query = []

    def cursor(self):
        outer = self

        class _Cur:
            def __init__(self, cur):
                self._cur = cur

            def execute(self, sql, params=()):
                outer.params_per_query.append(len(params))
                return self._cur.execute(sql, params)

            def fetchall(self):
                return self._cur.fetchall()

        return _Cur(self._conn.cursor())


def test_chunk_ids_to_paper_ids_batches_at_500(conn):
    # This SQLite build allows far more than 500 variables, so check batching directly.
    _add_chunks(conn, 1001)
    counting = _CountingConn(conn)
    got = chunk_ids_to_paper_ids(counting, list(range(1, 1002)))
    assert len(got) == 1001
    assert counting.params_per_query == [500, 500, 1]


def test_chunk_ids_to_paper_ids_empty(conn):
    assert chunk_ids_to_paper_ids(conn, []) == {}


@pytest.mark.parametrize("legacy", [False, True])
def test_merge_and_retrieve_chunk_citation(tmp_path, legacy):
    from litkit.db import merge_shard_databases
    from litkit.retrieval import get_chunks

    path = tmp_path / "litkit_shard_00.sqlite3"
    shard = init_db(path)
    shard.execute(
        "INSERT INTO papers(id, doc_id, source_path, doi, year, authors, journal) "
        "VALUES (4, 'doc', 'notes/manual.pdf', '10.1000/test', 2024, 'Doe, Jane', 'J. Test')"
    )
    shard.execute(
        "INSERT INTO chunks(paper_id, ord, text, page, section) VALUES (4, 0, 'Stop.', 3, 'Methods')"
    )
    if legacy:
        shard.execute("DROP INDEX IF EXISTS papers_doi_lower")
        shard.execute("DROP INDEX IF EXISTS papers_year")
        for col in ("source_path", "doi", "year", "authors", "journal"):
            shard.execute(f"ALTER TABLE papers DROP COLUMN {col}")
        for col in ("page", "section"):
            shard.execute(f"ALTER TABLE chunks DROP COLUMN {col}")
    shard.commit()
    shard.close()

    if legacy:
        # Searching an old workspace must also work for a read-only user.
        with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as old:
            row, = get_chunks(old, [1])
            assert (
                row["text"],
                row["source_path"],
                row["page"],
                row["doi"],
                row["year"],
                row["authors"],
                row["journal"],
                row["section"],
            ) == ("Stop.", None, None, None, None, None, None, None)
        old.close()
    main = init_db(tmp_path / "main.sqlite3")
    try:
        assert merge_shard_databases(main, delete_after_merge=False)["chunks"] == 1
        row, = get_chunks(main, [1])
        expected = (
            (None, None, None, None, None, None, None)
            if legacy
            else ("notes/manual.pdf", 3, "10.1000/test", 2024, "Doe, Jane", "J. Test", "Methods")
        )
        assert (
            row["source_path"],
            row["page"],
            row["doi"],
            row["year"],
            row["authors"],
            row["journal"],
            row["section"],
        ) == expected
    finally:
        main.close()

    migrated = init_db(path)
    try:
        assert get_chunks(migrated, [1])[0]["text"] == "Stop."
        migrated.execute("UPDATE chunks SET page=7, section='Results'")
        migrated.execute("UPDATE papers SET source_path='new.pdf', doi='10.1000/new', year=2025")
    finally:
        migrated.close()


def test_merge_commits_and_detaches_each_shard_before_removal(tmp_path):
    from contextlib import closing

    from litkit.db import init_shard_db, merge_shard_databases, shard_db_path

    for i in range(12):
        with closing(init_shard_db(shard_db_path(tmp_path, i), i)) as shard, shard:
            pid = shard.execute(
                "INSERT INTO papers(doc_id, embedding_text) VALUES (?, ?)",
                (f"doc-{i}", f"version {i}"),
            ).lastrowid
            shard.execute("INSERT INTO chunks(paper_id, ord, text) VALUES (?, -1, 'text')", (pid,))
    with closing(init_db(tmp_path / "main.sqlite3")) as main:
        stats = merge_shard_databases(main)
        assert (stats["shards"], stats["papers"], stats["chunks"]) == (12, 12, 12)
        assert main.execute(
            "SELECT COUNT(*) FROM papers WHERE embedding_text IS NOT NULL"
        ).fetchone() == (12,)
        assert {r[1] for r in main.execute("PRAGMA database_list")} <= {"main", "temp"}
    assert not list(tmp_path.glob("litkit_shard_*.sqlite3"))


def test_merge_failure_preserves_source_shard_and_rolls_back_its_rows(tmp_path):
    from contextlib import closing

    from litkit.db import init_shard_db, merge_shard_databases, shard_db_path

    path = shard_db_path(tmp_path, 0)
    with closing(init_shard_db(path, 0)) as shard, shard:
        shard.execute("INSERT INTO papers(doc_id) VALUES ('doc')")
        shard.execute("DROP TABLE files")
    with closing(init_db(tmp_path / "main.sqlite3")) as main:
        with pytest.raises(sqlite3.OperationalError, match="files"):
            merge_shard_databases(main)
        assert main.execute("SELECT COUNT(*) FROM papers").fetchone() == (0,)
        assert {r[1] for r in main.execute("PRAGMA database_list")} <= {"main", "temp"}
    assert path.is_file()


def test_merge_drains_producers_one_at_a_time_and_accepts_unpadded_shards(tmp_path):
    from contextlib import closing, contextmanager

    from litkit.concurrent.locking import FileLock
    from litkit.db.sharding import merged_shard_databases, producer_shard_lock

    names = ["litkit_shard_0.sqlite3", *(f"litkit_shard_{i:02}.sqlite3" for i in range(12))]
    for name in names:
        shard_id = int(name.removeprefix("litkit_shard_").split(".")[0])
        with producer_shard_lock(tmp_path, shard_id):
            with closing(init_db(tmp_path / name)) as shard, shard:
                shard.execute("INSERT INTO papers(doc_id) VALUES (?)", (name,))
    acquired = set()
    held = set()

    @contextmanager
    def track_descriptors(path):
        assert path not in held, "a second flock on the same path would deadlock"
        held.add(path)
        acquired.add(path.name)
        assert len(held) <= 2
        with FileLock(path):
            yield
        held.remove(path)

    with closing(init_db(tmp_path / "main.sqlite3")) as main:
        with merged_shard_databases(main, lock_factory=track_descriptors) as stats:
            assert stats["papers"] == stats["shards"] == len(names)
            assert held == {tmp_path / "producer-admission.lock"}
    assert acquired == {"producer-admission.lock", *(f"producer_{i}.lock" for i in range(12))}


def test_merge_rejects_unverified_shard_local_numeric_segment_ids(tmp_path):
    from contextlib import closing

    import numpy as np

    from litkit.db import merge_shard_databases, shard_db_path

    segments = tmp_path / "segments"
    segments.mkdir()
    for i in range(2):
        with closing(init_db(shard_db_path(tmp_path, i))) as shard, shard:
            shard.execute("INSERT INTO papers(id, doc_id) VALUES (1, ?)", (f"doc-{i}",))
            shard.execute("INSERT INTO chunks(id, paper_id, ord, text) VALUES (1, 1, -1, ?)", (f"text-{i}",))
            shard.execute("INSERT INTO files(path, paper_id) VALUES ('paper.xml', 1)")
    for table in ("papers", "chunks"):
        np.savez(segments / f"{table}_sh0_001.npz", ids=[1], vecs=[[1., 0.]])
    with closing(init_db(tmp_path / "main.sqlite3")) as main:
        with pytest.raises(RuntimeError, match="numeric IDs"):
            merge_shard_databases(main, segment_dir=segments)
        assert main.execute("SELECT COUNT(*) FROM papers").fetchone() == (0,)
    assert all(shard_db_path(tmp_path, i).is_file() for i in range(2))


def test_unverified_legacy_shard_keeps_its_source_when_an_identifier_overlaps(tmp_path):
    from contextlib import closing

    from litkit.db import init_shard_db, merge_shard_databases, shard_db_path

    source = shard_db_path(tmp_path, 0)
    with closing(init_shard_db(source, 0)) as shard, shard:
        shard.execute("INSERT INTO papers(doc_id, pmcid) VALUES ('second.xml', 'PMC42')")
        shard.execute("INSERT INTO files(path, paper_id) VALUES ('second.xml', 1)")
    with closing(init_db(tmp_path / "main.sqlite3")) as main:
        with main:
            main.execute("INSERT INTO papers(doc_id, pmcid) VALUES ('first.xml', 'PMC42')")
        with pytest.raises(RuntimeError, match="Cannot verify overlapping article second.xml"):
            merge_shard_databases(main)
        assert main.execute("SELECT doc_id FROM papers").fetchall() == [("first.xml",)]
    with closing(sqlite3.connect(source)) as shard:
        assert shard.execute("SELECT path FROM files").fetchall() == [("second.xml",)]


def test_merge_shard_databases_merges_more_shards_than_sqlite_can_attach(tmp_path):
    """#1: SQLite attaches at most 10 databases at once, so each shard must be detached
    before the next is attached. Twelve shards check that rows from all of them arrive."""
    from litkit.db import init_shard_db, merge_shard_databases, shard_db_path

    sqlite_dir = tmp_path / "sqlite"
    n_shards = 12
    for shard_id in range(n_shards):
        shard = init_shard_db(shard_db_path(sqlite_dir, shard_id), shard_id)
        doc_id = f"tar:///data/{shard_id}.tar!/a.nxml"
        shard.execute(
            "INSERT INTO papers(id, doc_id, pmcid, title) VALUES (1, ?, ?, ?)",
            (doc_id, f"PMC{shard_id}", f"paper {shard_id}"),
        )
        shard.execute(
            "INSERT INTO chunks(paper_id, ord, text) VALUES (1, 0, ?)", (f"text {shard_id}",)
        )
        shard.execute(
            "INSERT INTO files(path, size, mtime, paper_id) VALUES (?, 1, 1.0, 1)", (doc_id,)
        )
        shard.commit()
        shard.close()

    main = init_db(sqlite_dir / "litkit.sqlite3")
    try:
        stats = merge_shard_databases(main, delete_after_merge=True)
        assert stats == dict(papers=n_shards, chunks=n_shards, files=n_shards, shards=n_shards)
        titles = {r[0] for r in main.execute("SELECT title FROM papers")}
        assert titles == {f"paper {i}" for i in range(n_shards)}
        texts = main.execute(
            "SELECT c.text, p.title FROM chunks c JOIN papers p ON p.id = c.paper_id"
        ).fetchall()
        assert sorted(texts) == sorted((f"text {i}", f"paper {i}") for i in range(n_shards))
        assert main.execute("SELECT COUNT(*) FROM files").fetchone()[0] == n_shards
        # Every shard was detached and the merge left no transaction open.
        assert {r[1] for r in main.execute("PRAGMA database_list")} <= {"main", "temp"}
        assert not main.in_transaction
    finally:
        main.close()
    assert list(sqlite_dir.glob("litkit_shard_*.sqlite3")) == []


def test_merge_shard_databases_raises_when_a_shard_cannot_be_detached(tmp_path):
    """#1: a failed DETACH used to be ignored, and the shards after it then failed to attach."""
    from litkit.db import init_shard_db, merge_shard_databases, shard_db_path

    sqlite_dir = tmp_path / "sqlite"
    for shard_id in range(2):
        shard = init_shard_db(shard_db_path(sqlite_dir, shard_id), shard_id)
        rows = [(f"{shard_id}a",), (f"{shard_id}b",)]
        shard.executemany("INSERT INTO papers(doc_id) VALUES (?)", rows)
        shard.commit()
        shard.close()

    class ShardQueryLeftOpen:
        """The main connection, except that each commit leaves a query open on the
        attached shard. DETACH then fails with "is locked", as it did while the
        merge's own transaction held the shard."""

        def __init__(self, conn):
            self._conn = conn
            self.open = []

        def __getattr__(self, name):
            return getattr(self._conn, name)

        def commit(self):
            self._conn.commit()
            for _, name, _ in self._conn.execute("PRAGMA database_list").fetchall():
                if name.startswith("shard_db_"):
                    self.open.append(self._conn.execute(f"SELECT id FROM {name}.papers"))

    main = init_db(sqlite_dir / "litkit.sqlite3")
    conn = ShardQueryLeftOpen(main)
    try:
        with pytest.raises(sqlite3.OperationalError, match="litkit_shard_00.*is locked"):
            merge_shard_databases(conn, delete_after_merge=True)
        conn.open.clear()
        # Shard 0 was merged and committed, then the merge stopped before shard 1.
        assert sorted(r[0] for r in main.execute("SELECT doc_id FROM papers")) == ["0a", "0b"]
    finally:
        conn.open.clear()
        main.close()
    assert shard_db_path(sqlite_dir, 0).exists()  # not deleted after the failed DETACH


def test_workspace_stage1_mode_metadata_and_legacy_compat(tmp_path):
    from litkit.db import (
        DEFAULT_STAGE1_MODE,
        get_recorded_stage1_mode,
        get_stage1_mode,
        set_stage1_mode,
    )

    # New DB: unset until written, effective default is specter2.
    conn = init_db(tmp_path / "new.sqlite3")
    try:
        assert get_recorded_stage1_mode(conn) is None
        assert get_stage1_mode(conn) == DEFAULT_STAGE1_MODE == "specter2"
        for mode in ("mpnet", "none", "specter2"):
            set_stage1_mode(conn, mode)
            conn.commit()
            assert get_recorded_stage1_mode(conn) == mode
            assert get_stage1_mode(conn) == mode
        with pytest.raises(ValueError, match="Invalid stage1_mode"):
            set_stage1_mode(conn, "bm25")
    finally:
        conn.close()

    # Legacy read-only DB without workspace_meta table defaults cleanly without writing.
    old_path = tmp_path / "legacy.sqlite3"
    _old_db(old_path, "0.3.33")
    ro = sqlite3.connect(f"{old_path.as_uri()}?mode=ro", uri=True)
    try:
        assert get_recorded_stage1_mode(ro) is None
        assert get_stage1_mode(ro) == "specter2"
    finally:
        ro.close()


def test_shard_merge_propagates_and_validates_stage1_mode(tmp_path):
    from litkit.db import (
        get_recorded_stage1_mode,
        init_shard_db,
        merge_shard_databases,
        set_stage1_mode,
        shard_db_path,
    )

    sqlite_dir = tmp_path / "sqlite"
    shard0 = init_shard_db(shard_db_path(sqlite_dir, 0), 0)
    set_stage1_mode(shard0, "mpnet")
    shard0.execute("INSERT INTO papers(doc_id, title) VALUES ('d0', 'Policy 0')")
    shard0.commit()
    shard0.close()

    main = init_db(sqlite_dir / "litkit.sqlite3")
    try:
        merge_shard_databases(main, delete_after_merge=True)
        assert get_recorded_stage1_mode(main) == "mpnet"

        # A shard built with a conflicting stage1_mode must fail fast instead of mixing vectors.
        shard1 = init_shard_db(shard_db_path(sqlite_dir, 1), 1)
        set_stage1_mode(shard1, "specter2")
        shard1.execute("INSERT INTO papers(doc_id, title) VALUES ('d1', 'Paper 1')")
        shard1.commit()
        shard1.close()
        with pytest.raises(RuntimeError, match="stage1_mode='specter2'.*stage1_mode='mpnet'"):
            merge_shard_databases(main, delete_after_merge=True)
        shard_db_path(sqlite_dir, 1).unlink()

        # A legacy pre-#45 shard (no workspace_meta table, papers present) must also be rejected
        # when merging into an mpnet workspace so SPECTER2 and MPNet vectors are never mixed.
        legacy_shard = shard_db_path(sqlite_dir, 2)
        _old_db(legacy_shard, "0.3.33")
        with pytest.raises(RuntimeError, match="stage1_mode='specter2'.*stage1_mode='mpnet'"):
            merge_shard_databases(main, delete_after_merge=True)
    finally:
        main.close()
