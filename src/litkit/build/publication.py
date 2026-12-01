"""Publish a tar batch across SQLite and the filesystem, including after a restart."""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Callable
from pathlib import Path
from uuid import UUID, uuid4

from litkit.build.helpers import maybe_fsync_dir
from litkit.segments.checkpoint import load_checkpoint, save_checkpoint
from litkit.segments.writer import finalized_name


class BatchPublication:
    """A single writer owns each database and its private staging directories."""

    def __init__(self, conn, ckpt_path, ckpt_lock, shard_id, paper_dir, chunk_dir):
        self.conn: sqlite3.Connection = conn
        self.ckpt_path = ckpt_path
        self.ckpt_lock = ckpt_lock
        self.shard_id = shard_id
        self.outputs = (Path(paper_dir), Path(chunk_dir))
        self.prefix = f".litkit-batch-{'writer' if shard_id is None else shard_id}-"
        self.checkpoint = load_checkpoint(ckpt_path, shard_id=shard_id)

    def checkpoint_tar(self, tar: str, members: int) -> None:
        self.checkpoint.setdefault("build_stream", {})[tar] = members
        save_checkpoint(self.checkpoint, self.ckpt_path, self.ckpt_lock, shard_id=self.shard_id)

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
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS ingest_publication ("
                "singleton INTEGER PRIMARY KEY CHECK(singleton=1), tar TEXT, members INTEGER, "
                "token TEXT, paper TEXT, chunk TEXT)"
            )
            self.conn.execute(
                "INSERT INTO ingest_publication VALUES (1, ?, ?, ?, ?, ?)",
                (tar, members, token, paper.name if paper else None, chunk.name if chunk else None),
            )
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            # A signal can arrive just after SQLite made the commit durable.
            if self._record() is None:
                for directory in directories:
                    shutil.rmtree(directory, ignore_errors=True)
            raise
        self._finish(
            tar, members, token, paper.name if paper else None, chunk.name if chunk else None
        )

    def _record(self):
        if not self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ingest_publication'"
        ).fetchone():
            return None
        return self.conn.execute(
            "SELECT tar, members, token, paper, chunk FROM ingest_publication WHERE singleton=1"
        ).fetchone()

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
        self.conn.execute("DELETE FROM ingest_publication WHERE singleton=1")
        self.conn.commit()
        for root in dict.fromkeys(self.outputs):
            (root / stage).rmdir()

    def recover(self) -> bool:
        """Complete a committed batch, then discard this writer's uncommitted staging."""
        record = self._record()
        if record:
            self._finish(*record)
        for root in dict.fromkeys(self.outputs):
            for directory in root.glob(self.prefix + "?" * 32):
                token = directory.name.removeprefix(self.prefix)
                if all(ch in "0123456789abcdef" for ch in token) and directory.is_dir():
                    shutil.rmtree(directory)
        return record is not None
