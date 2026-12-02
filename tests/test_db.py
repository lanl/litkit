"""Tests for litkit.db: schema creation, file registration, chunk-to-paper lookups."""

import sqlite3
from types import SimpleNamespace

import pytest

from litkit.db import already_processed, chunk_ids_to_paper_ids, init_db, register_file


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
    assert _names(conn, "table") == {"papers", "chunks", "files"}
    assert {"papers_pmcid_uq", "papers_pmid_uq", "papers_doc_id_uq"} <= _names(conn, "index")
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "truncate"
    assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2  # FULL
    cols = {r[1] for r in conn.execute("PRAGMA table_info(papers)")}
    assert {"doc_id", "pmid", "pmcid", "title", "abstract", "in_index"} <= cols


def test_init_db_is_idempotent(tmp_path):
    path = tmp_path / "db.sqlite3"
    c = init_db(path)
    c.execute("INSERT INTO papers(doc_id, pmid, pmcid) VALUES ('d1', '1', 'PMC1')")
    c.commit()
    c.close()
    c = init_db(path)
    assert c.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 1
    c.close()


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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="#10: missing doc_id column")
def test_init_db_upgrades_database_created_before_doc_id(tmp_path):
    path = tmp_path / "old.sqlite3"
    old = sqlite3.connect(path)
    old.executescript(
        "CREATE TABLE papers (id INTEGER PRIMARY KEY AUTOINCREMENT, pmid TEXT, pmcid TEXT,"
        " title TEXT, abstract TEXT);"
        "CREATE TABLE chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, paper_id INTEGER NOT NULL,"
        " ord INTEGER NOT NULL, text TEXT NOT NULL);"
        "CREATE TABLE files (path TEXT PRIMARY KEY, size INTEGER, mtime REAL, paper_id INTEGER);"
        "INSERT INTO papers(pmid, pmcid, title) VALUES ('1', 'PMC1', 'kept');"
    )
    old.commit()
    old.close()
    try:
        c = init_db(path)
    except sqlite3.OperationalError as e:
        # Only #10's own error counts as the expected failure; any other SQL error
        # in the migration propagates and fails the test.
        assert "no such column: doc_id" not in str(e), str(e)
        raise
    assert c.execute("SELECT title, in_index FROM papers").fetchall() == [("kept", 0)]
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
    shard.execute("INSERT INTO papers(id, doc_id, source_path) VALUES (4, 'doc', 'notes/manual.pdf')")
    shard.execute("INSERT INTO chunks(paper_id, ord, text, page) VALUES (4, 0, 'Stop.', 3)")
    if legacy:
        shard.execute("ALTER TABLE papers DROP COLUMN source_path")
        shard.execute("ALTER TABLE chunks DROP COLUMN page")
    shard.commit()
    shard.close()

    if legacy:
        # Searching an old workspace must also work for a read-only user.
        with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as old:
            row, = get_chunks(old, [1])
            assert (row["text"], row["source_path"], row["page"]) == ("Stop.", None, None)
        old.close()
    main = init_db(tmp_path / "main.sqlite3")
    try:
        assert merge_shard_databases(main, delete_after_merge=False)["chunks"] == 1
        row, = get_chunks(main, [1])
        assert (row["source_path"], row["page"]) == ((None, None) if legacy else ("notes/manual.pdf", 3))
    finally:
        main.close()

    migrated = init_db(path)
    try:
        assert get_chunks(migrated, [1])[0]["text"] == "Stop."
        migrated.execute("UPDATE chunks SET page=7")
        migrated.execute("UPDATE papers SET source_path='new.pdf'")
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
