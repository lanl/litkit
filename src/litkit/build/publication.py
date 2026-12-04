"""Publish a tar batch across SQLite and the filesystem, including after a restart."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path
from uuid import UUID, uuid4

from litkit.build.helpers import maybe_fsync_dir
from litkit.db.connection import batch_transaction, commit_transaction, rollback_transaction
from litkit.db.handoff import (
    consumed_output,
    output_markers,
    verify_checkpoint_revision,
    verify_output_markers,
)
from litkit.db.publication import PublicationRecord, read_publication
from litkit.segments.checkpoint import load_checkpoint, save_checkpoint, shard_ckpt_path
from litkit.segments.discovery import segment_order
from litkit.segments.writer import finalized_name


def reset_publication(conn: sqlite3.Connection, sqlite_dir: Path, seg_dir: Path) -> None:
    """Retire writer and detached shard progress while producer admission is held."""
    from litkit.db.sharding import shard_db_path
    from litkit.db.handoff import completed_checkpoint, merged_checkpoints, readable_database
    from litkit.segments.metadata import verify_legacy_shard

    if read_publication(conn):
        conn.execute("UPDATE ingest_publication SET tar=NULL WHERE singleton=1")
    for table in ("merged_paper_revisions", "obsolete_chunk_vectors", "obsolete_paper_vectors", "paper_doc_aliases", "paper_citation_links", "build_sources"):
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            conn.execute(f"DELETE FROM {table}")
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='merged_shard_checkpoints'").fetchone():
        for (shard_id,) in conn.execute("SELECT shard_id FROM merged_shard_checkpoints").fetchall():
            checkpoint = shard_ckpt_path(sqlite_dir, shard_id)
            source = shard_db_path(sqlite_dir, shard_id)
            if source.exists():
                with readable_database(source) as shard:
                    verify_checkpoint_revision(shard, load_checkpoint(checkpoint), read_publication(shard),
                                               merged_checkpoints(conn, shard_id).get(shard_id))
                    verify_legacy_shard(shard, shard_id, seg_dir, seg_dir, before_rebuild=True)
                    if not completed_checkpoint(shard):
                        continue  # Its external checkpoint can still depend on the merged receipt.
                # The retained shard owns its checkpoint. Its rows will be merged
                # into the new main database on the next consume.
            else:
                checkpoint.unlink(missing_ok=True)
                # If the reset rolls back, the SQLite receipt can restore the JSON.
                maybe_fsync_dir(checkpoint)
            conn.execute("DELETE FROM merged_shard_checkpoints WHERE shard_id=?", (shard_id,))


def _same_path(first, second):
    first, second = Path(first), Path(second)
    return first.resolve() == second.resolve() or (first.exists() and second.exists() and first.samefile(second))


class BatchPublication:
    """One reserved directory per active batch. Only its owning database cleans it."""

    def __init__(self, conn, ckpt_path, ckpt_lock, shard_id, paper_dir, chunk_dir):
        self.conn: sqlite3.Connection = conn
        self.ckpt_path = ckpt_path
        self.ckpt_lock = ckpt_lock
        self.shard_id = shard_id
        self.outputs = (Path(paper_dir).resolve(), Path(chunk_dir).resolve())
        self.checkpoint = load_checkpoint(ckpt_path, shard_id=shard_id)
        self.token: str | None = None
        self.producer = False

    def bind_producer_outputs(self, merged=None, main_db=None):
        self.producer = True
        record = read_publication(self.conn)
        saved = verify_checkpoint_revision(self.conn, self.checkpoint, record, merged)
        publishing = record.token if record and record.tar is not None else None
        current = self.checkpoint or saved or {}
        verify_output_markers(
            current,
            *self.outputs,
            publishing=publishing,
            consumed=lambda: publishing is None
            and consumed_output(current, merged, main_db),
        )
        if saved and not self.checkpoint:
            self.checkpoint = saved
            self.save_checkpoint()

    def checkpoint_tar(self, tar: str, members: int) -> None:
        if self.producer:
            if "segment_output" not in self.checkpoint:
                self.checkpoint["segment_output"] = self.token or uuid4().hex
            if self.token is not None:
                self.checkpoint["producer_revision"] = self.token
            revision = self.checkpoint.get("producer_revision", "")
            for marker in output_markers(self.checkpoint, *self.outputs):
                if marker.is_file() and marker.read_text() == revision:
                    continue
                marker.parent.mkdir(parents=True, exist_ok=True)
                temporary = marker.with_name(marker.name + ".tmp")
                with temporary.open("w") as stream:
                    stream.write(revision)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, marker)
                maybe_fsync_dir(marker)
        self.checkpoint.setdefault("build_stream", {})[tar] = members
        self.checkpoint.pop("batch_reservation", None)
        self.save_checkpoint()

    def save_checkpoint(self) -> None:
        save_checkpoint(self.checkpoint, self.ckpt_path, self.ckpt_lock, shard_id=self.shard_id)

    def _database(self) -> str:
        return self.conn.execute("PRAGMA database_list").fetchone()[2]

    def _directories(self, token: str, roots=None) -> tuple[Path, Path]:
        if UUID(hex=token).hex != token:
            raise ValueError("Invalid batch directory in SQLite")
        paper, chunk = self.outputs if roots is None else roots
        return paper / f".litkit-batch-{token}-papers", chunk / f".litkit-batch-{token}-chunks"

    def _recovery_directories(self, record, *, committed):
        """Identify the private directories this connection can publish or remove."""
        roots = (Path(record.paper_root), Path(record.chunk_root))
        original = self._directories(record.token, roots)
        if _same_path(self._database(), record.source_db):
            if committed and not all(_same_path(a, b) for a, b in zip(self.outputs, roots, strict=True)):
                raise RuntimeError("Resume this committed batch with its original paper and chunk output directories.")
            return original

        independent = []
        for root, stage in zip(self.outputs, self._directories(record.token), strict=True):
            shared = any(_same_path(root, other) for other in roots) or any(
                _same_path(stage, other) for other in original
            )
            if not shared:
                independent.append(stage)
            elif committed:
                raise RuntimeError(
                    "This database copy shares staging with its original database. "
                    "Resume the original workspace, or use a matching copy of its segment directory."
                )
        return independent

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
        if self.producer and self.checkpoint.get("producer_revision"):
            self.conn.execute("CREATE TABLE IF NOT EXISTS ingest_ancestors (revision TEXT PRIMARY KEY)")
            self.conn.execute(
                "INSERT OR IGNORE INTO ingest_ancestors VALUES (?)", (self.checkpoint["producer_revision"],)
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
        for directory in self._recovery_directories(record, committed=False):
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
            for directory in directories:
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
        for directory in directories:
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Cannot resume batch: missing staging directory {directory}"
                )
        for directory, name in zip(directories, (paper, chunk), strict=True):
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
        if self.producer and self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='publication_refreshes'"
        ).fetchone():
            # A metadata-only refresh emits no segment filename. Its durable
            # sequence must advance on recovery as well as on a clean commit.
            latest = self.conn.execute("SELECT MAX(sequence) FROM publication_refreshes").fetchone()[0]
            if latest is not None:
                sequence = max(latest, sequence or 0)
                sequenced = True
        if sequenced:
            self.checkpoint["segment_sequence"] = max(sequence, self.checkpoint.get("segment_sequence", 0))
        self.checkpoint_tar(tar, members)
        # Keep the token across cleanup. An interrupted rmdir can then be
        # retried without re-publishing or requiring both directories to exist.
        with batch_transaction(self.conn):
            if self.producer:
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS ingest_checkpoint (singleton INTEGER PRIMARY KEY "
                    "CHECK(singleton=1), checkpoint TEXT NOT NULL)"
                )
                self.conn.execute(
                    "INSERT OR REPLACE INTO ingest_checkpoint(singleton, checkpoint) VALUES (1, ?)",
                    (json.dumps(self.checkpoint),),
                )
            self.conn.execute("UPDATE ingest_publication SET tar=NULL WHERE singleton=1")
        for directory in directories:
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
        directories = self._recovery_directories(record, committed=True)
        if not _same_path(self._database(), record.source_db):
            # An independent copy can be incomplete even when it contains
            # both private directories. Verify the files before publishing any.
            for directory, name in zip(directories, (record.paper, record.chunk), strict=True):
                if name is None:
                    continue
                staged = directory / name
                target = directory.parent / (finalized_name(staged) if name.endswith("_pending.npz") else name)
                if not any(path.is_file() for path in (staged, target, target.with_name(target.name + ".ingesting"))):
                    raise FileNotFoundError(f"Cannot verify {name} in the copied staging directory {directory}.")
        self.token = record.token
        self._finish(directories, record.tar, record.members, record.paper, record.chunk)
        return True
