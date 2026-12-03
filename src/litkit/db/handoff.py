"""Publish a completed node-local shard on shared storage. The caller holds the shard lock.

The cluster script also runs this module directly on hosts without LitKit installed.
"""

import hashlib
import json
import os
import shutil
import sqlite3
import sys
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import UUID


@contextmanager
def readable_database(path):
    """Open an existing database read-only, allowing SQLite to recover a hot journal first."""
    uri = path.resolve().as_uri()
    with closing(sqlite3.connect(uri + "?mode=ro", uri=True)) as reader:
        try:
            reader.execute("PRAGMA schema_version").fetchone()
        except sqlite3.OperationalError as error:
            # Older cluster-host Pythons do not expose sqlite_errorcode.
            code = getattr(error, "sqlite_errorcode", None)
            read_only = "readonly" in str(error).lower() if code is None else (code & 0xff) == sqlite3.SQLITE_READONLY
            if not read_only:
                raise
        else:
            yield reader
            return
    with closing(sqlite3.connect(uri + "?mode=rw", uri=True)) as recovery:
        recovery.execute("PRAGMA schema_version").fetchone()
    with closing(sqlite3.connect(uri + "?mode=ro", uri=True)) as reader:
        yield reader


def completed_checkpoint(db):
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='ingest_checkpoint'").fetchone():
        row = db.execute("SELECT checkpoint FROM ingest_checkpoint WHERE singleton=1").fetchone()
        if row:
            return json.loads(row[0])
    return None


def merged_checkpoints(db, shard_id=None):
    if db is None or not db.execute("SELECT 1 FROM sqlite_master WHERE name='merged_shard_checkpoints'").fetchone():
        return {}
    query = "SELECT shard_id, checkpoint FROM merged_shard_checkpoints"
    rows = db.execute(query) if shard_id is None else db.execute(query + " WHERE shard_id=?", (shard_id,))
    return {i: json.loads(value) for i, value in rows}


def verify_checkpoint_revision(conn, checkpoint, record=None, merged=None):
    """Return the last completed SQLite checkpoint and check any external revision."""
    local = completed_checkpoint(conn)
    if local and merged and merged.get("producer_revision") not in (None, local.get("producer_revision")):
        has_history = conn.execute("SELECT 1 FROM sqlite_master WHERE name='ingest_ancestors'").fetchone()
        if not has_history or not conn.execute(
            "SELECT 1 FROM ingest_ancestors WHERE revision=?", (merged["producer_revision"],)
        ).fetchone():
            raise RuntimeError(
                "The shard database does not descend from the batch already merged into the main database. "
                "Resume from the latest matching shard and output directories."
            )
    saved = local or merged
    revisions = {saved.get("producer_revision")} if saved else {None}
    if record and record.tar is not None:
        # SQLite may have committed the next batch and published its checkpoint
        # without yet retiring the journal and recording the completed revision.
        revisions.add(record.token)
    if checkpoint and checkpoint.get("producer_revision") not in revisions:
        raise RuntimeError(
            "The checkpoint and shard database describe different batches. "
            "Resume with a matching copy of the database, checkpoint and segment directories."
        )
    return saved


def output_markers(checkpoint, paper_dir, chunk_dir):
    """Return the two directory identities carried with a producer's checkpoint."""
    token = checkpoint.get("segment_output")
    if token is None:
        return ()
    if UUID(hex=token).hex != token:
        raise ValueError("Invalid segment output identity in checkpoint")
    return (paper_dir / f".litkit-output-{token}-papers", chunk_dir / f".litkit-output-{token}-chunks")


def _stage1_disabled(db):
    try:
        row = db.execute("SELECT value FROM workspace_meta WHERE key='stage1_mode'").fetchone()
    except sqlite3.OperationalError as err:
        if "no such table" in str(err).lower():
            return False
        raise
    return row is not None and str(row[0]).strip().lower() == "none"


def consumed_output(checkpoint, merged, main_db):
    """Return True when the consumer has indexed everything this checkpoint describes.

    Nothing then depends on the old segment directory, so a producer may continue
    in a new or emptied one. The main database must hold this exact batch, and no
    row may still wait for its vector.
    """
    if not checkpoint or not merged or main_db is None or checkpoint.get("segment_output") is None:
        return False
    if any(checkpoint.get(key) != merged.get(key) for key in ("producer_revision", "segment_output")):
        return False
    tables = ("chunks",) if _stage1_disabled(main_db) else ("papers", "chunks")
    for table in tables:
        try:
            if main_db.execute(f"SELECT 1 FROM {table} WHERE in_index=0 LIMIT 1").fetchone():
                return False
        except sqlite3.OperationalError:
            return False
    return True


def verify_output_markers(checkpoint, paper_dir, chunk_dir, *, publishing=None, consumed=None):
    """Check that the segment directories belong to the checkpoint.

    ``consumed`` is called only when a marker is missing. If it returns True, the
    directories may lack the markers; the next published batch writes them again.
    """
    markers = output_markers(checkpoint, paper_dir, chunk_dir)
    revisions = {checkpoint.get("producer_revision", "")}
    if publishing is not None:
        revisions.add(publishing)
    if consumed is not None and not all(marker.is_file() for marker in markers) and consumed():
        markers = tuple(marker for marker in markers if marker.is_file())
    for marker in markers:
        if not marker.is_file():
            raise RuntimeError(
                f"The checkpoint does not belong to the segment directory {marker.parent}. "
                "Use the original paper and chunk output directories or their complete copies."
            )
        if marker.read_text() not in revisions:
            raise RuntimeError(
                f"The checkpoint and segment directory {marker.parent} describe different batches. "
                "Use a matching copy of the database, checkpoint and segment directories."
            )
    return markers


def _staging(sqlite_dir, shard_id):
    name = ".litkit-handoff-" + str(shard_id)
    return sqlite_dir / name, sqlite_dir.parent / "emb_segments" / name


def staged_shards(sqlite_dir):
    for path in sqlite_dir.glob(".litkit-handoff-*"):
        suffix = path.name.rsplit("-", 1)[-1]
        if suffix.isdecimal() and path.is_dir():
            yield int(suffix)


def _sync_dir(directory):
    if os.name != "nt":
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _backup(source, target):
    with readable_database(source) as db:
        with closing(sqlite3.connect(str(target))) as backup:
            db.backup(backup)


def _copy_file(source, target):
    shutil.copyfile(source, target)
    # Flush while the private copy is writable, before restoring its source permissions.
    with target.open("r+b") as stream:
        os.fsync(stream.fileno())
    shutil.copystat(source, target)


def _shared_version(sqlite_dir, shard_id):
    """Identify the shared state a local job is allowed to replace under the shard lock."""
    checkpoint = sqlite_dir / f"build_checkpoint_shard_{shard_id:02d}.json"
    receipt = sqlite_dir / f"producer_{shard_id}.transfer"
    db = sqlite_dir / f"litkit_shard_{shard_id:02d}.sqlite3"
    version = {}
    for path in (checkpoint, receipt):
        if path.is_file():
            version[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    # A direct shared-storage producer can have a live SQLite publication
    # before its checkpoint advances. Include the database and recovery files.
    for path in (db, db.with_name(db.name + "-journal"), db.with_name(db.name + "-wal")):
        if path.is_file():
            stat = path.stat()
            version[path.name] = [stat.st_size, stat.st_mtime_ns]
    return version


def _remember_version(base, version):
    temporary = base.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(version, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(base)
    _sync_dir(base.parent)


def _transfer_checkpoint(database, progress, merged):
    """Verify the snapshot before replacing any shared files or acknowledging a retry."""
    if database.is_file():
        with readable_database(database) as db:
            journal = db.execute("SELECT 1 FROM sqlite_master WHERE name='ingest_publication'").fetchone()
            if journal and db.execute("SELECT 1 FROM ingest_publication").fetchone():
                raise RuntimeError("Resume the producer to finish its pending publication before transferring the shard.")
            saved = verify_checkpoint_revision(db, progress, merged=merged)
    else:
        saved = merged
        if progress and progress.get("producer_revision") != (saved or {}).get("producer_revision"):
            raise RuntimeError("The checkpoint and merged shard database describe different batches.")
    return progress or saved or {}


def _consumed_shared(checkpoint, sqlite_dir, shard_id):
    main = sqlite_dir / "litkit.sqlite3"
    if not main.is_file():
        return False
    with readable_database(main) as db:
        return consumed_output(checkpoint, merged_checkpoints(db, shard_id).get(shard_id), db)


def prepare_local_shard(local, workspace, shard_id):
    """Seed an empty local workspace from shared progress before running the producer."""
    if not hasattr(sqlite3.Connection, "backup"):
        # RHEL 8 hosts can run Python 3.6. The container handles shared
        # storage directly when the host cannot take a consistent SQLite copy.
        print("Host Python lacks SQLite backup support. Using shared storage.", file=sys.stderr)
        return False
    sqlite_dir = workspace / "sqlite"
    finish_handoff(sqlite_dir, shard_id)
    target = local / "sqlite" / f"litkit_shard_{shard_id:02d}.sqlite3"
    source = sqlite_dir / target.name
    checkpoint = sqlite_dir / f"build_checkpoint_shard_{shard_id:02d}.json"
    saved = None
    if source.is_file():
        with readable_database(source) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='files'").fetchone():
                return False  # The producer must finish interrupted schema initialization on shared storage.
            legacy = not db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='ingest_publication'"
            ).fetchone()
            if not legacy and db.execute("SELECT 1 FROM ingest_publication").fetchone():
                return False  # Recover private staging in its original workspace.
            saved = completed_checkpoint(db)
            if not saved and db.execute("SELECT 1 FROM files LIMIT 1").fetchone():
                return False  # Verify inherited rows even if the first modern reservation rolled back.
    if saved is None and not checkpoint.is_file() and (sqlite_dir / "litkit.sqlite3").is_file():
        with readable_database(sqlite_dir / "litkit.sqlite3") as main:
            saved = merged_checkpoints(main, shard_id).get(shard_id)
    if saved and not checkpoint.is_file():
        # Recover the JSON and verify the output revisions on shared storage
        # before seeding a new node. This never substitutes an empty local dir.
        return False
    if checkpoint.is_file():
        try:
            progress = json.loads(checkpoint.read_text())
        except (ValueError, OSError):
            return False
        if not isinstance(progress, dict) or "batch_reservation" in progress:
            return False
        shared_segments = workspace / "emb_segments"
        markers = verify_output_markers(
            progress, shared_segments, shared_segments,
            consumed=lambda: _consumed_shared(progress, sqlite_dir, shard_id),
        )
    base = target.parent / f"producer_{shard_id}.base"
    if target.is_file():
        # A requeued job can retain an older local directory after another
        # node has published new work. Resume from shared storage in that case.
        version = _shared_version(sqlite_dir, shard_id)
        expected = json.loads(base.read_text()) if base.is_file() else {}
        return expected == version
    if any(target.parent.iterdir()) or any((local / "emb_segments").iterdir()):
        # Cleanup of a completed job can remove its database before its old
        # segments. A new local seed must start in empty directories.
        return False
    if source.is_file():
        _backup(source, target.with_suffix(".seed"))
    if checkpoint.is_file():
        dest = target.parent / checkpoint.name
        local_segments = local / "emb_segments"
        for marker in markers:
            _copy_file(marker, local_segments / marker.name)
        _sync_dir(local_segments)
        _copy_file(checkpoint, dest.with_suffix(".seed"))
        dest.with_suffix(".seed").replace(dest)
    _remember_version(base, _shared_version(sqlite_dir, shard_id))
    if source.is_file():
        target.with_suffix(".seed").replace(target)
    _sync_dir(target.parent)
    return True


def finish_handoff(sqlite_dir, shard_id, *, database_open=False):
    """Finish all renames after a complete copy, or discard an interrupted private copy."""
    db_stage, seg_stage = _staging(sqlite_dir, shard_id)
    if not db_stage.exists():
        return
    ready = db_stage / "READY"
    if ready.is_file():
        if database_open:
            raise RuntimeError("Close the shard connection and resume the producer CLI to finish its staged transfer.")
        done = seg_stage / f"producer_{shard_id}.done"
        for stage in (seg_stage, db_stage):
            if stage == db_stage:
                # The staged SQLite backup is self-contained. Sidecars left by
                # an older copy do not belong to this snapshot.
                for suffix in ("-journal", "-wal", "-shm"):
                    sidecar = sqlite_dir / f"litkit_shard_{shard_id:02d}.sqlite3{suffix}"
                    if sidecar.exists():
                        sidecar.unlink()
            for source in stage.iterdir():
                if source != ready and source != done:
                    source.replace(stage.parent / source.name)
            _sync_dir(stage.parent)
            _sync_dir(stage)
        if done.exists():
            done.replace(seg_stage.parent / done.name)
        _sync_dir(seg_stage.parent)
        _sync_dir(seg_stage)
        ready.replace(sqlite_dir / f"producer_{shard_id}.transfer")
        _sync_dir(sqlite_dir)
        _sync_dir(db_stage)
    # Keep the discoverable database-side directory until all cleanup succeeds.
    if seg_stage.exists():
        shutil.rmtree(seg_stage)
        _sync_dir(seg_stage.parent)
    shutil.rmtree(db_stage)
    _sync_dir(db_stage.parent)


def copy_handoff(source, workspace, shard_id):
    """Receive both directories privately before publishing any checkpoint or segment."""
    if __package__:
        from litkit.segments.discovery import iter_shard_segment_files
    else:
        from discovery import iter_shard_segment_files
    sqlite_dir = workspace / "sqlite"
    finish_handoff(sqlite_dir, shard_id)
    db_stage, seg_stage = _staging(sqlite_dir, shard_id)
    source_db = source / "sqlite" / f"litkit_shard_{shard_id:02d}.sqlite3"
    checkpoint = source / "sqlite" / f"build_checkpoint_shard_{shard_id:02d}.json"
    segment_dir = source / "emb_segments"
    done = segment_dir / f"producer_{shard_id}.done"
    segments = sorted(
        path for kind in ("papers", "chunks") for path in iter_shard_segment_files(segment_dir, kind, shard_id)
    )
    if not source_db.is_file() or not done.is_file():
        raise RuntimeError(f"Incomplete local producer output for shard {shard_id} in {source}")
    checkpoint_bytes = checkpoint.read_bytes() if checkpoint.is_file() else None
    if not checkpoint_bytes:
        with readable_database(source_db) as db:
            saved = completed_checkpoint(db)
        if saved:
            checkpoint_bytes = json.dumps(saved, indent=2).encode()
    digest = hashlib.sha256(checkpoint_bytes or b"")
    for path in segments:
        digest.update(b"\0" + os.fsencode(path.name))
    receipt = sqlite_dir / f"producer_{shard_id}.transfer"
    old_identity = digest.hexdigest()
    # A fresh producer invocation can finish without producing a new batch.
    # Its marker still belongs to a different run than an old transfer retry.
    digest.update(b"\0done\0" + done.read_bytes())
    identity = digest.hexdigest()
    shared_checkpoint = sqlite_dir / checkpoint.name
    merged = None
    if (sqlite_dir / "litkit.sqlite3").is_file():
        with readable_database(sqlite_dir / "litkit.sqlite3") as main:
            merged = merged_checkpoints(main, shard_id).get(shard_id)
    shared_progress = json.loads(shared_checkpoint.read_bytes()) if shared_checkpoint.is_file() else {}
    shared_progress = _transfer_checkpoint(sqlite_dir / source_db.name, shared_progress, merged)
    shared_segments = workspace / "emb_segments"
    verify_output_markers(
        shared_progress, shared_segments, shared_segments,
        consumed=lambda: _consumed_shared(shared_progress, sqlite_dir, shard_id),
    )
    progress = json.loads(checkpoint_bytes) if checkpoint_bytes else {}
    # A previous transfer can match the public filenames while a newer
    # committed batch is still private in the retained source database.
    _transfer_checkpoint(source_db, progress, merged)
    markers = verify_output_markers(
        progress, segment_dir, segment_dir,
        consumed=lambda: _consumed_shared(progress, sqlite_dir, shard_id),
    )
    same_checkpoint = progress == shared_progress
    base = source_db.parent / f"producer_{shard_id}.base"
    expected = json.loads(base.read_text()) if base.is_file() else {}
    if same_checkpoint and receipt.is_file() and (
        (sqlite_dir / source_db.name).is_file() or (sqlite_dir / "litkit.sqlite3").is_file()
    ):
        recorded = receipt.read_text()
        if recorded == identity or (recorded == old_identity and expected != _shared_version(sqlite_dir, shard_id)):
            # The receipt was published after the marker. A successful consumer
            # may have since removed the marker. A repeat transfer is a no-op.
            return
    if expected != _shared_version(sqlite_dir, shard_id):
        raise RuntimeError(
            f"Shared progress changed since local shard {shard_id} was prepared. "
            "Resume the producer from shared storage before copying this shard."
        )
    db_stage.mkdir(parents=True)
    seg_stage.mkdir(parents=True)
    _backup(source_db, db_stage / source_db.name)
    for path in (checkpoint, source / "sqlite" / "ingest_failures.jsonl"):
        if path.is_file():
            _copy_file(path, db_stage / path.name)
    if checkpoint_bytes and not checkpoint.is_file():
        with (db_stage / checkpoint.name).open("wb") as stream:
            stream.write(checkpoint_bytes)
            stream.flush()
            os.fsync(stream.fileno())
    meta = segment_dir / "build_meta.json"
    for path in [*segments, *markers, done]:
        _copy_file(path, seg_stage / path.name)
    if meta.is_file():
        _copy_file(meta, seg_stage / meta.name)
    for stage in (db_stage, seg_stage):
        _sync_dir(stage)
        _sync_dir(stage.parent)
    # Publish the complete receipt atomically too. A crash during its write
    # leaves an uncommitted copy which a new producer may safely discard.
    temporary = db_stage / "READY.tmp"
    with temporary.open("x") as ready:
        ready.write(identity)
        ready.flush()
        os.fsync(ready.fileno())
    temporary.replace(db_stage / "READY")
    _sync_dir(db_stage)
    finish_handoff(sqlite_dir, shard_id)


if __name__ == "__main__":
    if not __package__:
        # The cluster host runs this file without an installed LitKit package.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "segments"))
    operation, source, workspace, shard = sys.argv[1:]
    result = {"prepare": prepare_local_shard, "copy": copy_handoff}[operation](Path(source), Path(workspace), int(shard))
    if operation == "prepare":
        print("local" if result else "shared")
