"""Discover consumer input. Also run directly on cluster hosts without LitKit installed."""

import argparse
import json
import re
import sys
import time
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


def _recorded_shard_count(directory, transfers=()):
    """Return the shard count build_meta.json records, or None."""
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
    return None


def _shard_count(directory, segments, transfers=(), ids=()):
    count = _recorded_shard_count(directory, transfers)
    if count is not None:
        return count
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


def _ready_transfers(sqlite_dir):
    for ready in sqlite_dir.glob(".litkit-handoff-*/READY"):
        suffix = ready.parent.name.rsplit("-", 1)[-1]
        if suffix.isdecimal() and ready.is_file():
            yield ready.parent, int(suffix)


def resume_shard_count(directory):
    """Return zero when caught up, otherwise the shard count needed by the consumer."""
    sqlite_dir = directory.parent / "sqlite"
    transfers = []
    ids = []
    for transfer, shard_id in _ready_transfers(sqlite_dir):
        transfers.append(transfer)
        ids.append(shard_id)
    for db in sqlite_dir.glob("litkit_shard_*.sqlite3"):
        suffix = db.stem.rsplit("_", 1)[-1]
        if suffix.isdecimal():
            ids.append(int(suffix))
    segments = chain(iter_segment_files(directory, "papers"), iter_segment_files(directory, "chunks"))
    first = next(segments, None)
    if first is None and not ids:
        return 0
    return _shard_count(directory, chain([first], segments) if first else (), transfers, ids)


def _mtime(path):
    """Modification time, or None if the file is gone (a consumer may claim it meanwhile)."""
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        return None


def _modified(mtime):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime))


def _segments_by_shard(directory):
    """{shard id: [(path, pending), ...]} for every segment file, from one listing."""
    shards = {}
    for path in directory.glob("*"):
        shard_id = segment_shard(path.name)
        if shard_id is None or shard_id < 0:
            continue
        # Only names the consumer ingests: segments the consumer set aside after a run
        # (X.npz.unresolved.N, X.npz.unverified.N) stay for good and belong to no job.
        if path.name.endswith(SEGMENT_EXTENSION) or path.name.endswith(
            SEGMENT_EXTENSION + ".ingesting"
        ):
            shards.setdefault(shard_id, []).append((path, is_pending_segment(path.name)))
    return shards


def shard_leftovers(directory, shard_id, segments=None):
    """Describe what a producer shard left on shared storage. Files from an earlier
    build in the same workspace look the same, so each comes with its time.
    segments: the result of _segments_by_shard, to list the directory only once."""
    sqlite_dir = directory.parent / "sqlite"
    if segments is None:
        segments = _segments_by_shard(directory)
    found = []
    for label, path in (
        ("shard database", sqlite_dir / f"litkit_shard_{shard_id:02d}.sqlite3"),
        ("transfer", sqlite_dir / f".litkit-handoff-{shard_id}"),
        ("checkpoint", sqlite_dir / f"build_checkpoint_shard_{shard_id:02d}.json"),
    ):
        mtime = _mtime(path)
        if mtime is not None:
            found.append(f"{label} (modified {_modified(mtime)})")
    for pending in (False, True):
        times = [
            _mtime(path) for path, is_pending in segments.get(shard_id, ()) if is_pending == pending
        ]
        times = [mtime for mtime in times if mtime is not None]
        if times:
            kind = "unfinished" if pending else "finished"
            found.append(
                f"{len(times)} {kind} segment(s) (newest modified {_modified(max(times))})"
            )
    return ", ".join(found) or "nothing on shared storage"


def confirmed_shards(value, num_shards):
    """Parse confirm=: "all", or shard ids separated by commas or spaces."""
    if value.strip().lower() == "all":
        return set(range(num_shards))
    shards = set()
    for item in value.replace(",", " ").split():
        if not re.fullmatch(r"[0-9]+", item) or int(item) >= num_shards:
            raise ValueError(
                f"confirm={value!r}: {item!r} is not a shard id from 0 to "
                f"{num_shards - 1}; use shard ids separated by commas, or 'all'."
            )
        shards.add(int(item))
    return shards


REPORT_SHARDS = 50


def _leftover_lines(directory, missing):
    segments = _segments_by_shard(directory)
    lines = [
        f"[resume]   shard {shard}: {shard_leftovers(directory, shard, segments)}"
        for shard in missing[:REPORT_SHARDS]
    ]
    if len(missing) > REPORT_SHARDS:
        lines.append(f"[resume]   ... and {len(missing) - REPORT_SHARDS} more shard(s)")
    return lines


def shards_to_resume(directory, num_shards, confirmed="", count_arg=""):
    """Return the shards without a producer_N.done marker, all of which the operator has
    confirmed. A missing marker means the producer crashed, was killed or never ran, and
    a consumer that goes on without it indexes only what that producer published (#40).
    Leftover files can't tell this job's output from an earlier build's, so the operator
    decides. Raise SystemExit with a report if any missing shard is unconfirmed."""
    # A complete node-local transfer (READY) holds its producer's marker until the
    # consumer moves it into place; that producer finished.
    transferred = {
        shard
        for _, shard in _ready_transfers(directory.parent / "sqlite")
        if (directory / f".litkit-handoff-{shard}" / f"producer_{shard}.done").is_file()
    }
    missing = [
        shard
        for shard in range(num_shards)
        if shard not in transferred and not (directory / f"producer_{shard}.done").is_file()
    ]
    if not missing:
        return []
    try:
        accepted = confirmed_shards(confirmed, num_shards)
    except ValueError as err:
        raise SystemExit(f"[resume] ERROR: {err}") from None
    unconfirmed = [shard for shard in missing if shard not in accepted]
    if not unconfirmed:
        return missing
    ids = ",".join(map(str, missing))
    lines = [
        f"[resume] ERROR: producer shard(s) {ids} have no completion marker (producer_N.done).",
        "[resume] Their producers crashed, were killed or never ran in this job. A consumer that",
        "[resume] goes on without them indexes only what they published. What they left:",
        *_leftover_lines(directory, missing),
        "[resume] Files from an earlier build in this workspace look the same; check the times.",
        "[resume] Rerun those producers or copy back their node-local output. To go on without",
        "[resume] whatever they did not publish, confirm the shards and submit again:",
        f"[resume]   sbatch vector_resume_consumer.sbatch confirm={ids}{count_arg}",
    ]
    raise SystemExit("\n".join(lines))


MAX_SHARDS = 10000


def _shards_with_output(directory):
    """{shard id: files} for shards that left a marker, shard database, transfer or
    finished segment.

    Build checkpoints and unfinished segments are left out: checkpoints stay after a
    successful build until --rebuild, and the consumer never ingests or removes
    unfinished segments, so either would refuse a later job with fewer nodes its true
    count."""
    sqlite_dir = directory.parent / "sqlite"
    found = {}
    for path, name in chain(
        (
            (path, path.name[len("producer_") : -len(".done")])
            for path in directory.glob("producer_*.done")
        ),
        (
            (path, path.stem.rsplit("_", 1)[-1])
            for path in sqlite_dir.glob("litkit_shard_*.sqlite3")
        ),
        ((path, path.name.rsplit("-", 1)[-1]) for path in sqlite_dir.glob(".litkit-handoff-*")),
    ):
        if re.fullmatch(r"[0-9]+", name):
            found.setdefault(int(name), []).append(path)
    for shard_id, segments in _segments_by_shard(directory).items():
        finished = [path for path, pending in segments if not pending]
        if finished:
            found.setdefault(shard_id, []).extend(finished)
    return found


def resume_plan(directory, derived_count, confirmed="", given_count=""):
    """Return (shard count, shards whose markers to write) for vector_resume_consumer.sbatch.

    The operator gives the shard count (num_shards=). Nothing on shared storage can be
    trusted for it: a count guessed from producer files misses a producer that crashed
    before writing anything, and build_meta.json may be left from an earlier job with
    another node count, since only producer 0 writes it and only when it is missing.
    Either way the consumer would finish without that shard (#40)."""
    sqlite_dir = directory.parent / "sqlite"
    recorded = _recorded_shard_count(directory, [path for path, _ in _ready_transfers(sqlite_dir)])
    if not given_count:
        hint = f"build_meta.json records {recorded}" if recorded else "build_meta.json is missing"
        raise SystemExit(
            "\n".join(
                [
                    "[resume] ERROR: give the number of producer shards the job ran (for",
                    "[resume] vector_build_multi.sbatch, its node count minus one):",
                    "[resume]   sbatch vector_resume_consumer.sbatch num_shards=<N>",
                    f"[resume] ({hint} and the producer files suggest {derived_count}, but either",
                    "[resume] can be left from an earlier job or miss a producer that crashed.)",
                ]
            )
        )
    if not re.fullmatch(r"[0-9]+", given_count) or int(given_count) == 0:
        raise SystemExit(f"[resume] ERROR: num_shards={given_count!r} is not a positive number.")
    count = int(given_count)
    if count > MAX_SHARDS:
        raise SystemExit(
            f"[resume] ERROR: num_shards={count} is above {MAX_SHARDS}; check the count."
        )
    output = _shards_with_output(directory)
    beyond = sorted(shard for shard in output if shard >= count)
    if beyond:
        lines = [
            f"[resume] ERROR: num_shards={count}, but shard(s) {','.join(map(str, beyond))} "
            "left files on shared storage:"
        ]
        for shard in beyond[:REPORT_SHARDS]:
            paths = sorted(output[shard])
            names = ", ".join(str(path) for path in paths[:3])
            more = f" and {len(paths) - 3} more" if len(paths) > 3 else ""
            lines.append(f"[resume]   shard {shard}: {names}{more}")
        if len(beyond) > REPORT_SHARDS:
            lines.append(f"[resume]   ... and {len(beyond) - REPORT_SHARDS} more shard(s)")
        lines += [
            "[resume] Give the node count of the job that wrote them, or, if they are left",
            "[resume] from an earlier build, move them out of the workspace and submit again.",
        ]
        raise SystemExit("\n".join(lines))
    shards = shards_to_resume(directory, count, confirmed, f" num_shards={count}")
    if recorded is not None and recorded != count:
        print(
            f"[resume] WARNING: build_meta.json records {recorded} shards; using num_shards={count}.",
            file=sys.stderr,
        )
    return count, shards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("count", "sample", "shards", "resume", "plan"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("num_shards", type=int, nargs="?", help="for 'plan': derived count")
    parser.add_argument("confirmed", nargs="?", default="", help="for 'plan': confirm=")
    parser.add_argument("given_count", nargs="?", default="", help="for 'plan': num_shards=")
    args = parser.parse_args()
    if args.operation == "plan":
        count, shards = resume_plan(
            args.directory, args.num_shards, args.confirmed, args.given_count
        )
        print(count)
        print(" ".join(map(str, shards)))
        return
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
