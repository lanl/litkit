"""Discover consumer input. Also run directly on cluster hosts without LitKit installed."""

import argparse
import json
import re
import sys
from itertools import chain, islice
from pathlib import Path

PAPER_SEGMENT_PREFIX = "paper_seg"
CHUNK_SEGMENT_PREFIX = "chunk_seg"
SEGMENT_EXTENSION = ".npz"
PENDING_SUFFIX = "_pending"


def segment_order(name):
    """Sort older formats first, then by producer, numeric batch order, and filename."""
    match = re.match(r"^(?:paper|chunk)_seg_(-?\d+)_(b?)(\d+)_", name)
    if match:
        return bool(match[2]), int(match[1]), int(match[3]), name
    return False, -1, -1, name


def is_pending_segment(name):
    # Older NumPy writers appended .npz to a filename ending in .npz.pending.
    if name.endswith(".ingesting"):
        name = name[:-len(".ingesting")]
    return name.endswith((PENDING_SUFFIX + SEGMENT_EXTENSION, ".npz.pending", ".npz.pending.npz"))


def segment_shard(name):
    match = re.match(r"(?:paper|chunk)_seg_(-?\d+)_", name) or re.match(
        r"(?:papers|chunks)(?:_|\.seg\.)sh(\d+)[_.]", name
    )
    return int(match[1]) if match else None


def iter_segment_files(seg_dir, kind):
    """Yield finalized segments and interrupted consumer claims, including legacy names."""
    prefix = PAPER_SEGMENT_PREFIX if kind == "papers" else CHUNK_SEGMENT_PREFIX
    for pattern in (prefix + "_*", kind + "_*", kind + ".seg.*"):
        for suffix in (SEGMENT_EXTENSION, SEGMENT_EXTENSION + ".ingesting"):
            for path in seg_dir.glob(pattern + suffix):
                if not is_pending_segment(path.name) and path.is_file():
                    yield path


def iter_shard_segment_files(seg_dir, kind, shard_id):
    """Include unnumbered legacy files and files explicitly owned by this shard."""
    for path in iter_segment_files(seg_dir, kind):
        if segment_shard(path.name) in (None, shard_id):
            yield path


def _shard_count(directory, segments, transfers=(), ids=()):
    roots = chain((directory / path.name for path in transfers), [directory])
    for root in roots:
        try:
            count = json.loads((root / "build_meta.json").read_text())["num_shards"]
            if type(count) is int and count > 0:
                return count
        except FileNotFoundError:
            continue  # A committed transfer may have just moved its metadata to the public directory.
        except (ValueError, KeyError, TypeError):
            pass
        print(
            "Cannot read shard count from build_meta.json. Checking producer files.",
            file=sys.stderr,
        )
    # Older builds may lack metadata. Completed producers include shards that
    # emitted no segments or whose last segment has already been consumed.
    ids = list(ids)
    for marker in directory.glob("producer_*.done"):
        match = re.fullmatch(r"producer_(\d+)\.done", marker.name)
        if match:
            ids.append(int(match[1]))
    for path in segments:
        shard_id = segment_shard(path.name)
        if shard_id is not None and shard_id >= 0:
            ids.append(shard_id)
    return max(ids) + 1 if ids else 2  # historic resume-script default


def resume_shard_count(directory):
    """Return zero when caught up, otherwise the shard count needed by the consumer."""
    sqlite_dir = directory.parent / "sqlite"
    transfers = []
    ids = []
    for ready in sqlite_dir.glob(".litkit-handoff-*/READY"):
        suffix = ready.parent.name.rsplit("-", 1)[-1]
        if suffix.isdecimal() and ready.is_file():
            transfers.append(ready.parent)
            ids.append(int(suffix))
    for db in sqlite_dir.glob("litkit_shard_*.sqlite3"):
        suffix = db.stem.rsplit("_", 1)[-1]
        if suffix.isdecimal():
            ids.append(int(suffix))
    segments = chain(iter_segment_files(directory, "papers"), iter_segment_files(directory, "chunks"))
    first = next(segments, None)
    if first is None and not ids:
        return 0
    return _shard_count(directory, chain([first], segments) if first else (), transfers, ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("count", "sample", "shards", "resume"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    files = chain(
        iter_segment_files(args.directory, "papers"), iter_segment_files(args.directory, "chunks")
    )
    if args.operation == "count":
        print(sum(1 for _ in files))
    elif args.operation == "sample":
        for path in islice(files, 5):
            print(path)
    elif args.operation == "resume":
        print(resume_shard_count(args.directory))
    else:
        print(_shard_count(args.directory, files))


if __name__ == "__main__":
    main()
