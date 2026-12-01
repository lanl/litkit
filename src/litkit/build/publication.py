"""Publish a tar batch across SQLite and the filesystem, including after a restart."""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from uuid import UUID, uuid4

from litkit.build.helpers import maybe_fsync_dir
from litkit.db.sharding import list_shard_dbs
from litkit.segments.checkpoint import load_checkpoint, save_checkpoint
from litkit.segments.writer import finalized_name


def _has_journal(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ingest_publication'"
        ).fetchone()
        is not None
    )


def has_unpublished_batch(conn: sqlite3.Connection) -> bool:
    return (
        _has_journal(conn)
        and conn.execute("SELECT 1 FROM ingest_publication WHERE tar IS NOT NULL").fetchone()
        is not None
    )


def unpublished_shards(sqlite_dir: Path) -> list[Path]:
    """Find committed producer work whose segment publication has not finished."""
    pending = []
    for shard in list_shard_dbs(sqlite_dir):
        uri = shard.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            if has_unpublished_batch(conn):
                pending.append(shard)
    return pending


def clear_publication(conn: sqlite3.Connection) -> None:
    """Retain the workspace identity so a reset can reclaim its staging files."""
    if _has_journal(conn):
        conn.execute(
            "UPDATE ingest_publication SET tar=NULL, members=NULL, token=NULL, paper=NULL, chunk=NULL"
        )


class BatchPublication:
    """A single writer owns each database and its private staging directories."""

    def __init__(self, conn, ckpt_path, ckpt_lock, shard_id, paper_dir, chunk_dir):
        self.conn: sqlite3.Connection = conn
        self.ckpt_path = ckpt_path
        self.ckpt_lock = ckpt_lock
        self.shard_id = shard_id
        self.outputs = (Path(paper_dir), Path(chunk_dir))
        self.owner: str | None = None
        self.checkpoint = load_checkpoint(ckpt_path, shard_id=shard_id)

    def checkpoint_tar(self, tar: str, members: int) -> None:
        self.checkpoint.setdefault("build_stream", {})[tar] = members
        save_checkpoint(self.checkpoint, self.ckpt_path, self.ckpt_lock, shard_id=self.shard_id)

    @property
    def prefix(self) -> str:
        if self.owner is None or UUID(hex=self.owner).hex != self.owner:
            raise ValueError("Invalid publication owner in SQLite")
        return f".litkit-batch-{self.owner}-"

    def _stage_name(self, token: str) -> str:
        if UUID(hex=token).hex != token:
            raise ValueError("Invalid batch directory in SQLite")
        return self.prefix + token

    def publish(
        self,
        tar: str,
        members: int,
        write: Callable[[Path, Path], tuple[Path | None, Path | None]],
    ) -> None:
        """Keep staged files on a post-commit error so recovery can finish publishing."""
        token = uuid4().hex
        stage = self._stage_name(token)
        directories = [root / stage for root in dict.fromkeys(self.outputs)]
        try:
            for directory in directories:
                directory.mkdir(parents=True)
                maybe_fsync_dir(directory)
            paper, chunk = write(*(root / stage for root in self.outputs))
            for staged in (paper, chunk):
                if staged is not None:
                    maybe_fsync_dir(staged)
            record = (
                tar,
                members,
                token,
                paper.name if paper else None,
                chunk.name if chunk else None,
            )
            updated = self.conn.execute(
                "UPDATE ingest_publication SET tar=?, members=?, token=?, paper=?, chunk=? "
                "WHERE owner=? AND tar IS NULL",
                (*record, self.owner),
            )
            if updated.rowcount != 1:
                raise RuntimeError("Another batch is awaiting publication")
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            # A signal can arrive just after SQLite made the commit durable.
            if not has_unpublished_batch(self.conn):
                for directory in directories:
                    shutil.rmtree(directory, ignore_errors=True)
            raise
        self._finish(*record)

    def _finish(self, tar, members, token, paper, chunk):
        stage = self._stage_name(token)
        for root, name in zip(self.outputs, (paper, chunk), strict=True):
            directory = root / stage
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Cannot resume batch: missing staging directory {directory}"
                )
            if name is None:
                continue
            if name != Path(name).name or name in (".", ".."):
                raise ValueError("Invalid staged filename in SQLite")
            pending = directory / name
            target = root / (finalized_name(pending) if name.endswith("_pending.npz") else name)
            # In this committed, private directory, only the atomic rename removes
            # a staged file. A consumer may already have claimed or deleted its target.
            if pending.exists():
                pending.replace(target)
            maybe_fsync_dir(target)
            maybe_fsync_dir(pending)
        self.checkpoint_tar(tar, members)
        clear_publication(self.conn)
        self.conn.commit()
        for root in dict.fromkeys(self.outputs):
            (root / stage).rmdir()

    def recover(self, *, initialize: bool = False) -> bool:
        """Finish any committed batch and reclaim only this database's private staging."""
        if initialize and not _has_journal(self.conn):
            self.conn.execute(
                "CREATE TABLE ingest_publication (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
                "owner TEXT NOT NULL, tar TEXT, members INTEGER, token TEXT, paper TEXT, chunk TEXT)"
            )
        if not _has_journal(self.conn):
            return False
        row = self.conn.execute(
            "SELECT owner, tar, members, token, paper, chunk FROM ingest_publication WHERE singleton=1"
        ).fetchone()
        if row is None:
            if not initialize:
                return False
            self.owner = uuid4().hex
            self.conn.execute(
                "INSERT INTO ingest_publication(singleton, owner) VALUES (1, ?)", (self.owner,)
            )
            self.conn.commit()
            return False
        self.owner, tar, members, token, paper, chunk = row
        if tar is not None:
            self._finish(tar, members, token, paper, chunk)
        # Another workspace can use the same --embed-outdir and shard number.
        # The SQLite identity survives relocation and never names that workspace's files.
        prefix = self.prefix
        for root in dict.fromkeys(self.outputs):
            for directory in root.glob(prefix + "?" * 32):
                token = directory.name.removeprefix(prefix)
                if all(ch in "0123456789abcdef" for ch in token) and directory.is_dir():
                    shutil.rmtree(directory)
        return tar is not None
