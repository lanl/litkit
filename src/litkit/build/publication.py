"""Publish a tar batch across SQLite and the filesystem, including after a restart."""

from __future__ import annotations

import os
import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path
from uuid import UUID, uuid4

from litkit.build.helpers import maybe_fsync_dir
from litkit.db.connection import batch_transaction, commit_transaction, rollback_transaction
from litkit.db.publication import PublicationRecord, read_publication
from litkit.segments.checkpoint import load_checkpoint, save_checkpoint
from litkit.segments.discovery import segment_order
from litkit.segments.writer import finalized_name


def reset_publication(conn: sqlite3.Connection) -> None:
    """Invalidate the active batch in the same transaction as an explicit rebuild."""
    if read_publication(conn):
        conn.execute("UPDATE ingest_publication SET tar=NULL WHERE singleton=1")


class BatchPublication:
    """One reserved directory per active batch. Only its owning database cleans it."""

    def __init__(self, conn, ckpt_path, ckpt_lock, shard_id, paper_dir, chunk_dir):
        self.conn: sqlite3.Connection = conn
        self.ckpt_path = ckpt_path
        self.ckpt_lock = ckpt_lock
        self.shard_id = shard_id
        paper_root, chunk_root = Path(paper_dir).resolve(), Path(chunk_dir).resolve()
        if (paper_root != chunk_root and paper_root.exists() and chunk_root.exists()
                and paper_root.samefile(chunk_root)):
            chunk_root = paper_root
        self.outputs = paper_root, chunk_root
        self.checkpoint = load_checkpoint(ckpt_path, shard_id=shard_id)
        self.token: str | None = None

    def checkpoint_tar(self, tar: str, members: int) -> None:
        self.checkpoint.setdefault("build_stream", {})[tar] = members
        if self.shard_id is not None and self.token is not None:
            self.checkpoint["producer_revision"] = self.token
        self.checkpoint.pop("batch_reservation", None)
        self.save_checkpoint()

    def save_checkpoint(self) -> None:
        save_checkpoint(self.checkpoint, self.ckpt_path, self.ckpt_lock, shard_id=self.shard_id)

    def _database(self) -> str:
        return self.conn.execute("PRAGMA database_list").fetchone()[2]

    def _shares_source_staging(self, record: PublicationRecord) -> bool:
        """A backup may publish its own copy of staging, or resume the original DB in place."""
        current = self._database()
        if current == record.source_db or (
            Path(record.source_db).exists() and os.path.samefile(current, record.source_db)
        ):
            return False
        for root, source in zip(self.outputs, (record.paper_root, record.chunk_root), strict=True):
            if root.resolve() == Path(source) or (
                root.exists() and Path(source).exists() and root.samefile(source)
            ):
                return True
        return False

    def _directories(self, token: str) -> tuple[Path, Path]:
        if UUID(hex=token).hex != token:
            raise ValueError("Invalid batch directory in SQLite")
        name = ".litkit-batch-" + token
        return self.outputs[0] / name, self.outputs[1] / name

    def reserve(self) -> None:
        """Record exactly which files recovery may reclaim before starting the article transaction."""
        if self.token is not None:
            return
        in_transaction = self.conn.in_transaction
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS ingest_publication (singleton INTEGER PRIMARY KEY "
            "CHECK(singleton=1), token TEXT NOT NULL, source_db TEXT NOT NULL, "
            "paper_root TEXT NOT NULL, chunk_root TEXT NOT NULL, "
            "tar TEXT, members INTEGER, paper TEXT, chunk TEXT)"
        )
        token = uuid4().hex
        owner = (token, self._database(), *(str(root.resolve()) for root in self.outputs))
        if in_transaction:
            # A rollback also erases the reservation inside a caller's existing
            # transaction. Record ownership without advancing the member count.
            self.checkpoint["batch_reservation"] = owner
            self.save_checkpoint()
        self.conn.execute(
            "INSERT INTO ingest_publication(singleton, token, source_db, paper_root, chunk_root) "
            "VALUES (1, ?, ?, ?, ?)",
            owner,
        )
        if not in_transaction:
            commit_transaction(self.conn)
        self.token = token

    def _retire(self):
        self.conn.execute("DELETE FROM ingest_publication WHERE singleton=1")
        commit_transaction(self.conn)
        self.token = None

    def discard_uncommitted(self) -> None:
        """Drop a reservation after an empty batch or after SQLite rolled back the articles."""
        journal = read_publication(self.conn)
        record = journal
        if record is None and "batch_reservation" in self.checkpoint:
            record = PublicationRecord(*self.checkpoint["batch_reservation"], None, None, None, None)
        if record is None:
            self.token = None
            return
        if record.tar is not None:
            raise RuntimeError("Cannot discard a committed batch awaiting publication")
        # A database backup taken during ingest can contain the reservation. Its
        # files may still belong to the live database in a shared --embed-outdir.
        if not self._shares_source_staging(record):
            for directory in set(self._directories(record.token)):
                if directory.exists():
                    shutil.rmtree(directory)
        if "batch_reservation" in self.checkpoint:
            del self.checkpoint["batch_reservation"]
            self.save_checkpoint()
        if journal is not None:
            self._retire()
        else:
            self.token = None

    def publish(
        self,
        tar: str,
        members: int,
        write: Callable[[Path, Path], tuple[Path | None, Path | None]],
    ) -> None:
        """Commit the rows and staged filenames together, then publish and checkpoint."""
        if self.token is None:
            raise RuntimeError("Missing batch reservation")
        directories = self._directories(self.token)
        try:
            for directory in set(directories):
                directory.mkdir(parents=True)
                maybe_fsync_dir(directory)
            paper, chunk = write(*directories)
            for staged in (paper, chunk):
                if staged is not None:
                    maybe_fsync_dir(staged)
            record = (tar, members, paper.name if paper else None, chunk.name if chunk else None)
            self.conn.execute(
                "UPDATE ingest_publication SET tar=?, members=?, paper=?, chunk=? WHERE token=?",
                (*record, self.token),
            )
            commit_transaction(self.conn)
        except BaseException:
            rollback_transaction(self.conn)
            # A signal can arrive after SQLite made the commit durable.
            row = read_publication(self.conn)
            if row is None or row.tar is None:
                self.discard_uncommitted()
            raise
        self._finish(directories, *record)

    def _finish(self, directories, tar, members, paper, chunk):
        for directory, name in zip(directories, (paper, chunk), strict=True):
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Cannot resume batch: missing staging directory {directory}"
                )
            if name is None:
                continue
            if name != Path(name).name or name in (".", ".."):
                raise ValueError("Invalid staged filename in SQLite")
            pending = directory / name
            target = directory.parent / (
                finalized_name(pending) if name.endswith("_pending.npz") else name
            )
            # Only the atomic rename removes a committed file from this private
            # directory. Its final name may already have been claimed by a consumer.
            if pending.exists():
                pending.replace(target)
            maybe_fsync_dir(target)
            maybe_fsync_dir(pending)
        sequenced, _, sequence, _ = segment_order(chunk or paper or "")
        if sequenced:
            self.checkpoint["segment_sequence"] = max(sequence, self.checkpoint.get("segment_sequence", 0))
        self.checkpoint_tar(tar, members)
        # Keep the token across cleanup. An interrupted rmdir can then be
        # retried without re-publishing or requiring both directories to exist.
        with batch_transaction(self.conn):
            self.conn.execute("UPDATE ingest_publication SET tar=NULL WHERE singleton=1")
        for directory in set(directories):
            directory.rmdir()
        self._retire()

    def recover(self) -> bool:
        """Finish a committed batch or discard its rolled-back staging files."""
        record = read_publication(self.conn)
        if record is None:
            if "batch_reservation" in self.checkpoint:
                self.discard_uncommitted()
            return False
        if record.tar is None:
            self.discard_uncommitted()
            return False
        if self._shares_source_staging(record):
            raise RuntimeError(
                "This database copy shares staging with its original database. "
                "Resume the original workspace, or use a matching copy of its segment directory."
            )
        self.token = record.token
        self._finish(
            self._directories(record.token), record.tar, record.members, record.paper, record.chunk
        )
        return True
