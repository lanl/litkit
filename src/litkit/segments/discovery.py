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


def iter_segment_files(seg_dir, kind):
    """Yield finalized segments and interrupted consumer claims, including legacy names."""
    prefix = PAPER_SEGMENT_PREFIX if kind == "papers" else CHUNK_SEGMENT_PREFIX
    for pattern in (prefix + "_*", kind + "_*", kind + ".seg.*"):
        for suffix in (SEGMENT_EXTENSION, SEGMENT_EXTENSION + ".ingesting"):
            for path in seg_dir.glob(pattern + suffix):
                if not is_pending_segment(path.name) and path.is_file():
                    yield path


def _shard_count(directory, segments):
    meta = directory / "build_meta.json"
    if meta.exists():
        try:
            count = json.loads(meta.read_text())["num_shards"]
            if type(count) is int and count > 0:
                return count
        except (ValueError, KeyError, TypeError):
            pass
        print(
            "Cannot read shard count from build_meta.json. Checking producer files.",
            file=sys.stderr,
        )
    # Older builds may lack metadata. Completed producers include shards that
    # emitted no segments or whose last segment has already been consumed.
    ids = []
    for marker in directory.glob("producer_*.done"):
        match = re.fullmatch(r"producer_(\d+)\.done", marker.name)
        if match:
            ids.append(int(match[1]))
    for path in segments:
        match = re.match(r"(?:paper|chunk)_seg_(\d+)_", path.name) or re.search(
            r"_sh(\d+)_", path.name
        )
        if match:
            ids.append(int(match[1]))
    return max(ids) + 1 if ids else 2  # historic resume-script default


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("count", "sample", "shards"))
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
    else:
        print(_shard_count(args.directory, files))


if __name__ == "__main__":
    main()
