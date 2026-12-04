# litkit/db/schema.py
"""SQLite schema definition and database initialization for litkit."""

from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path

from litkit.db.connection import commit_transaction, rollback_transaction
from litkit.db.normalization import register_search_normalizer

# ---------------------------------------------------------------------------
# Workspace Metadata & Stage-1 Mode
# ---------------------------------------------------------------------------

STAGE1_MODES: tuple[str, ...] = ("specter2", "mpnet", "none")
DEFAULT_STAGE1_MODE = "specter2"


# ---------------------------------------------------------------------------
# Schema Definition (matches cli.py exactly)
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS workspace_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS papers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  doc_id TEXT,                      -- stable document identifier (pmcid or pmid or hash)
  pmid TEXT,
  pmcid TEXT,
  doi TEXT,
  year INTEGER,
  authors TEXT,
  journal TEXT,
  title TEXT,
  abstract TEXT,
  source_path TEXT,
  -- 0=not yet in FAISS, 1=added
  in_index INTEGER DEFAULT 0,
  -- Paper vector input when multiple versions share an ID
  embedding_text TEXT,
  references_json TEXT,
  license TEXT, license_url TEXT, build_member TEXT, text_source TEXT,
  publication_source BLOB,
  article_type TEXT,
  publication_types TEXT,
  retracted INTEGER
);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  paper_id INTEGER NOT NULL,
  ord INTEGER NOT NULL,
  text TEXT NOT NULL,
  page INTEGER,
  section TEXT,
  cited_refs TEXT,
  in_index INTEGER DEFAULT 0,       -- 0=not yet in FAISS, 1=added
  FOREIGN KEY(paper_id) REFERENCES papers(id)
);
CREATE INDEX IF NOT EXISTS chunks_paper_id ON chunks(paper_id);
CREATE INDEX IF NOT EXISTS chunks_paper_ord ON chunks(paper_id, ord);
CREATE TABLE IF NOT EXISTS files (
  path TEXT PRIMARY KEY,
  size INTEGER,
  mtime REAL,
  content_sha256 BLOB,
  paper_id INTEGER
);
CREATE UNIQUE INDEX IF NOT EXISTS papers_pmcid_uq ON papers(pmcid) WHERE pmcid <> '';
CREATE UNIQUE INDEX IF NOT EXISTS papers_pmid_uq  ON papers(pmid)  WHERE pmid  <> '';
"""
# papers_doc_id_uq is created by ensure_in_index_columns(), once the doc_id column
# exists: databases created before 0.3.34 don't have it, and SCHEMA runs first (#10).


# ---------------------------------------------------------------------------
# Schema Migration
# ---------------------------------------------------------------------------

def table_columns(conn: sqlite3.Connection, table: str, schema: str = "main") -> set[str]:
    """Return the set of column names present on `schema.table` without writing."""
    return {row[1] for row in conn.execute(f"PRAGMA {schema}.table_info({table})")}


def optional_paper_columns(
    conn: sqlite3.Connection, schema: str = "main", alias: str = "p"
) -> dict[str, str]:
    """Return SQL expressions for optional `papers` columns, falling back to NULL on legacy DBs."""
    cols = table_columns(conn, "papers", schema)
    prefix = f"{alias}." if alias else ""
    return {
        name: (f"{prefix}{name}" if name in cols else "NULL")
        for name in ("doc_id", "source_path", "doi", "year", "authors", "journal", "references_json",
                     "license", "license_url", "build_member", "text_source", "publication_source", "article_type", "publication_types", "retracted")
    }


def optional_chunk_columns(
    conn: sqlite3.Connection, schema: str = "main", alias: str = "c"
) -> dict[str, str]:
    """Return SQL expressions for optional `chunks` columns, falling back to NULL on legacy DBs."""
    cols = table_columns(conn, "chunks", schema)
    prefix = f"{alias}." if alias else ""
    return {
        name: (f"{prefix}{name}" if name in cols else "NULL")
        for name in ("page", "section", "cited_refs")
    }


def citation_columns(conn: sqlite3.Connection, schema: str = "main") -> tuple[str, str]:
    """Select available citation fields without writing to old indexes or producer shards."""
    paper_cols = table_columns(conn, "papers", schema)
    chunk_cols = table_columns(conn, "chunks", schema)
    return ("p.source_path" if "source_path" in paper_cols else "NULL",
            "c.page" if "page" in chunk_cols else "NULL")


def get_workspace_meta(
    conn: sqlite3.Connection, key: str, schema: str = "main"
) -> str | None:
    """Read a workspace metadata value without mutating old or read-only databases."""
    try:
        row = conn.execute(
            f"SELECT value FROM {schema}.workspace_meta WHERE key = ?",
            (key,),
        ).fetchone()
    except sqlite3.OperationalError as err:
        if "no such table" in str(err).lower():
            return None
        raise
    return str(row[0]) if row is not None and row[0] is not None else None


def set_workspace_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    """Persist a workspace metadata key/value pair."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS workspace_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT OR REPLACE INTO workspace_meta (key, value) VALUES (?, ?)",
        (key, value),
    )


def get_recorded_stage1_mode(
    conn: sqlite3.Connection, schema: str = "main"
) -> str | None:
    """Return the workspace's explicitly stored Stage-1 mode, or None if unset."""
    value = get_workspace_meta(conn, "stage1_mode", schema=schema)
    if value is None:
        return None
    mode = value.strip().lower()
    if mode not in STAGE1_MODES:
        raise ValueError(
            f"Unsupported workspace stage1_mode={value!r}; expected one of {STAGE1_MODES}"
        )
    return mode


def get_stage1_mode(
    conn: sqlite3.Connection,
    schema: str = "main",
    *,
    default: str = DEFAULT_STAGE1_MODE,
) -> str:
    """Return the effective Stage-1 mode for a workspace (defaults to 'specter2')."""
    return get_recorded_stage1_mode(conn, schema=schema) or default


def set_stage1_mode(conn: sqlite3.Connection, mode: str) -> None:
    """Validate and persist the workspace Stage-1 mode in SQLite metadata."""
    normalized = (mode or "").strip().lower()
    if normalized not in STAGE1_MODES:
        raise ValueError(
            f"Invalid stage1_mode={mode!r}; expected one of {STAGE1_MODES}"
        )
    set_workspace_meta(conn, "stage1_mode", normalized)


def _add_doc_id_column(conn: sqlite3.Connection) -> None:
    """Add papers.doc_id to a database created before 0.3.34 and fill it in (#10).

    Multi-node merges and segment ingestion find a paper only by doc_id, so a row
    left NULL drops out of every multi-node build. Each old paper gets the doc_id a
    build gives it: the path of the archive member it came from, its first row in
    the files table. The build loop assigns the same value when it meets one of
    these papers again. Papers without a files row stay NULL.

    One transaction: a crash leaves the column missing, and the next open migrates
    again. BEGIN IMMEDIATE takes the write lock before the column is checked again, so
    two processes opening the same old database migrate it once. Inside a caller's
    open transaction it runs in a savepoint, which commits with the caller's work.
    """
    nested = conn.in_transaction
    conn.execute("SAVEPOINT litkit_doc_id" if nested else "BEGIN IMMEDIATE")
    try:
        if "doc_id" not in {row[1] for row in conn.execute("PRAGMA table_info(papers)")}:
            cur = conn.cursor()
            cur.execute("ALTER TABLE papers ADD COLUMN doc_id TEXT")
            # files is keyed by path, so map paper_id -> first path through an indexed
            # temp table instead of a correlated subquery that scans files per paper.
            cur.execute(
                "CREATE TEMP TABLE _doc_id_paths AS SELECT paper_id, path FROM files"
                " WHERE rowid IN (SELECT MIN(rowid) FROM files WHERE paper_id IS NOT NULL"
                " GROUP BY paper_id)"
            )
            cur.execute("CREATE UNIQUE INDEX temp._doc_id_paths_pid ON _doc_id_paths(paper_id)")
            _fill_doc_ids(cur)
            cur.execute("DROP TABLE temp._doc_id_paths")
        if nested:
            conn.execute("RELEASE litkit_doc_id")
        else:
            commit_transaction(conn)
    except BaseException:
        if nested:
            conn.execute("ROLLBACK TO litkit_doc_id")
            conn.execute("RELEASE litkit_doc_id")
        else:
            rollback_transaction(conn)
        raise


def _fill_doc_ids(cur: sqlite3.Cursor) -> None:
    cur.execute(
        "UPDATE papers SET doc_id = (SELECT path FROM _doc_id_paths WHERE paper_id = papers.id)"
    )


def paper_embedding_column(conn: sqlite3.Connection, schema: str = "main") -> str:
    """Select the recorded paper input when reading a current or legacy database."""
    columns = {row[1] for row in conn.execute(f"PRAGMA {schema}.table_info(papers)")}
    return "p.embedding_text" if "embedding_text" in columns else "NULL"


def paper_embedding_input(conn: sqlite3.Connection) -> str:
    """SQL for the exact paper input used to backfill or verify a legacy row."""
    recorded = paper_embedding_column(conn)
    return (
        f"COALESCE(NULLIF({recorded}, ''), (SELECT NULLIF(c.text,'') FROM chunks c "
        "WHERE c.paper_id=p.id AND c.ord=-1 ORDER BY c.id DESC LIMIT 1), "
        "NULLIF(TRIM(COALESCE(p.title,'') || ' ' || COALESCE(p.abstract,'')),''), 'untitled')"
    )


def ensure_paper_embedding_column(conn: sqlite3.Connection) -> None:
    """Upgrade a writable connection opened on a database from an earlier release."""
    if paper_embedding_column(conn) == "NULL":
        conn.execute("ALTER TABLE main.papers ADD COLUMN embedding_text TEXT")


_ADDED_COLUMNS = (
    ("papers", "license", "TEXT"), ("papers", "license_url", "TEXT"),
    ("papers", "build_member", "TEXT"), ("papers", "text_source", "TEXT"),
    ("files", "content_sha256", "BLOB"),
    ("papers", "publication_source", "BLOB"),
    ("papers", "article_type", "TEXT"),
    ("papers", "publication_types", "TEXT"),
    ("papers", "retracted", "INTEGER"),
    ("papers", "references_json", "TEXT"),
    ("chunks", "cited_refs", "TEXT"),
    ("papers", "in_index", "INTEGER DEFAULT 0"),
    ("chunks", "in_index", "INTEGER DEFAULT 0"),
    ("papers", "source_path", "TEXT"),
    ("chunks", "page", "INTEGER"),
    ("papers", "embedding_text", "TEXT"),
    ("papers", "doi", "TEXT"),
    ("papers", "year", "INTEGER"),
    ("papers", "authors", "TEXT"),
    ("papers", "journal", "TEXT"),
    ("chunks", "section", "TEXT"),
)


def _missing_columns(conn: sqlite3.Connection) -> list[tuple[str, str, str]]:
    cols = {
        table: {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for table in ("papers", "chunks", "files")
    }
    missing = [c for c in _ADDED_COLUMNS if c[1] not in cols[c[0]]]
    if "doc_id" not in cols["papers"]:
        missing.append(("papers", "doc_id", "TEXT"))
    return missing


def ensure_in_index_columns(conn: sqlite3.Connection) -> None:
    """Add missing index, document identity and citation columns to writable databases.
    
    This handles databases created before these columns were added to the
    schema. Safe to call on every database open. Work the caller has not committed
    stays uncommitted.

    An upgrade takes the write lock (BEGIN IMMEDIATE) and checks the columns again
    under it, so jobs opening the same old database at once upgrade it once; the
    others wait, then find the columns. Inside a caller's open transaction it runs in
    a savepoint instead.
    """
    caller_transaction = conn.in_transaction
    if _missing_columns(conn):
        conn.execute("SAVEPOINT litkit_schema" if caller_transaction else "BEGIN IMMEDIATE")
        try:
            for table, column, sql_type in _missing_columns(conn):
                if column == "doc_id":
                    _add_doc_id_column(conn)
                else:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")
            if caller_transaction:
                conn.execute("RELEASE litkit_schema")
            else:
                commit_transaction(conn)
        except BaseException:
            if caller_transaction:
                conn.execute("ROLLBACK TO litkit_schema")
                conn.execute("RELEASE litkit_schema")
            else:
                rollback_transaction(conn)
            raise
    conn.execute("CREATE INDEX IF NOT EXISTS papers_pmcid_lower ON papers(lower(pmcid)) WHERE pmcid<>''")
    conn.execute("CREATE INDEX IF NOT EXISTS papers_title_lower ON papers(lower(title)) WHERE title<>''")
    # The bibliography is copied with the paper when producer shards merge.
    # Maintain reverse lookups in the same transaction, including on revision.
    conn.execute("""CREATE TABLE IF NOT EXISTS citation_targets (
        identifier TEXT COLLATE NOCASE NOT NULL, paper_id INTEGER NOT NULL,
        PRIMARY KEY(identifier, paper_id)) WITHOUT ROWID""")
    conn.execute("CREATE INDEX IF NOT EXISTS citation_targets_paper ON citation_targets(paper_id)")
    insert_targets = """
        INSERT OR IGNORE INTO citation_targets(identifier, paper_id)
        SELECT field.key || ':' || field.value, NEW.id
        FROM json_each(NEW.references_json) AS ref, json_each(ref.value) AS field
        WHERE field.key IN ('doi','pmid','pmcid','title') AND field.value <> '';
    """
    conn.execute(f"""CREATE TRIGGER IF NOT EXISTS citation_targets_insert AFTER INSERT ON papers
        WHEN NEW.references_json IS NOT NULL BEGIN {insert_targets} END""")
    conn.execute(f"""CREATE TRIGGER IF NOT EXISTS citation_targets_update AFTER UPDATE OF references_json ON papers
        WHEN OLD.references_json IS NOT NEW.references_json BEGIN
        DELETE FROM citation_targets WHERE paper_id=OLD.id; {insert_targets} END""")
    conn.execute("""CREATE TRIGGER IF NOT EXISTS citation_targets_delete AFTER DELETE ON papers BEGIN
        DELETE FROM citation_targets WHERE paper_id=OLD.id; END""")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS papers_doc_id_uq ON papers(doc_id) WHERE doc_id <> ''"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS papers_doi_lower ON papers(lower(doi)) WHERE doi <> ''"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS papers_year ON papers(year) WHERE year IS NOT NULL"
    )
    if not caller_transaction:
        commit_transaction(conn)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _eprint(msg: str = "", *, end: str = "\n") -> None:
    """Print to stderr with flush."""
    sys.stderr.write(msg + end)
    try:
        sys.stderr.flush()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Database Initialization
# ---------------------------------------------------------------------------

def _set_journal_mode(conn: sqlite3.Connection, mode: str, busy_timeout_ms: int) -> None:
    """SQLite can decline to invoke its busy handler when upgrading a read lock."""
    deadline = time.monotonic() + busy_timeout_ms / 1000
    # Own the entire wait here. A new native busy wait on every retry would
    # restart the full timeout if the competing process changes lock levels.
    conn.execute("PRAGMA busy_timeout=0")
    try:
        while True:
            try:
                conn.execute(f"PRAGMA journal_mode={mode}").fetchone()
                return
            except sqlite3.OperationalError as error:
                remaining = deadline - time.monotonic()
                if (getattr(error, "sqlite_errorcode", 0) & 0xff) != sqlite3.SQLITE_BUSY or remaining <= 0:
                    raise
                time.sleep(min(0.025, remaining))
    finally:
        conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")


def init_db(
    db_path: Path,
    journal_mode: str = "TRUNCATE",
    busy_timeout_ms: int = 120000,
) -> sqlite3.Connection:
    """Initialize (or open) the main SQLite database and ensure schema exists.
    
    Args:
        db_path: Path to the SQLite database file
        journal_mode: SQLite journal mode (TRUNCATE recommended for NFS/Lustre)
        busy_timeout_ms: Timeout in milliseconds when waiting for locks
    
    Returns:
        Open database connection with schema initialized
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(str(db_path), isolation_level="DEFERRED", timeout=busy_timeout_ms / 1000.0)
    register_search_normalizer(conn)
    
    mode = (journal_mode or "TRUNCATE").upper()
    supported = {"TRUNCATE", "WAL"}
    if mode not in supported:
        _eprint(f"[db] WARNING: unsupported journal_mode={mode!r} -> forcing TRUNCATE")
        mode = "TRUNCATE"
    
    _set_journal_mode(conn, mode, busy_timeout_ms)
    
    if mode == "WAL":
        _eprint(
            "[db] WARNING: WAL selected. Ensure the DB is on node-local storage. "
            "On shared FS (NFS/Lustre), prefer --sqlite-journal-mode TRUNCATE."
        )
        conn.execute("PRAGMA wal_autocheckpoint=1000;")
    
    eff_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    _eprint(f"[db] journal_mode set to {eff_mode}")
    
    conn.execute("PRAGMA synchronous=FULL;")
    conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)};")
    conn.execute("PRAGMA temp_store=MEMORY;")
    
    conn.executescript(SCHEMA)
    ensure_in_index_columns(conn)
    conn.commit()
    
    return conn


def init_shard_db(
    shard_path: Path,
    shard_id: int,
    journal_mode: str = "TRUNCATE",
    busy_timeout_ms: int = 120000,
) -> sqlite3.Connection:
    """Initialize a shard-specific SQLite database for producer mode.
    
    In distributed builds, each producer writes to its own shard database.
    These are later merged into the main database by the consumer.
    
    Args:
        shard_path: Path to the shard database file
        shard_id: Shard identifier (for logging)
        journal_mode: SQLite journal mode
        busy_timeout_ms: Timeout in milliseconds when waiting for locks
    
    Returns:
        Open database connection with schema initialized
    """
    shard_path = Path(shard_path)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    
    _eprint(f"[db] Producer shard {shard_id}: using {shard_path}")
    
    conn = sqlite3.connect(str(shard_path), isolation_level="DEFERRED", timeout=busy_timeout_ms / 1000.0)
    register_search_normalizer(conn)
    
    mode = (journal_mode or "TRUNCATE").upper()
    _set_journal_mode(conn, mode, busy_timeout_ms)
    conn.execute("PRAGMA synchronous=FULL;")
    conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)};")
    conn.execute("PRAGMA temp_store=MEMORY;")
    
    conn.executescript(SCHEMA)
    ensure_in_index_columns(conn)
    conn.commit()
    
    return conn
