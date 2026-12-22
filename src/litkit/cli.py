# src/litkit/cli.py
# The macOS OpenMP settings (KMP_DUPLICATE_LIB_OK, OMP_NUM_THREADS) are set in
# litkit/__init__.py, which runs before this module and before anything imports
# faiss or torch (#16).

"""Litkit CLI entrypoint.

This module provides the command-line interface for litkit, including:
- Build/index management (--rebuild, --update, --build-only)
- Two-stage RAG retrieval (paper shortlisting + chunk search)
- LLM-powered question answering

Business logic is delegated to well-organized submodules:
- litkit.db: SQLite operations
- litkit.index: FAISS index operations
- litkit.build: Build pipeline orchestration
- litkit.retrieval: RAG retrieval pipeline
- litkit.segments: Embedding segment I/O
- litkit.ingest: Tar/XML parsing
"""

import os
import sys

from . import __version__ as LITKIT_VERSION

# -------- simple early quieting (env), used before argparse exists ----------
# Set LITKIT_QUIET=1 to squelch startup banners that print before args are parsed.
# NOTE: Do not use a frozen QUIET variable here - use is_quiet() from progress.py
# which checks os.environ on each call for consistent behavior after --quiet is parsed.
# For --version/--help, argparse exits before any printing, so no special handling needed.


def _version_banner() -> str:
    git = (os.environ.get("LITKIT_SHA") or "").strip()
    if git and len(git) > 12:
        git = git[:12]
    tail = f" (git:{git})" if git else ""
    return f"litkit {LITKIT_VERSION}{tail}"


# -------------------- Standard library imports --------------------
# Only imports needed BEFORE argparse runs (for --help/--version) are at module level.
# Other stdlib imports are deferred to their use sites to minimize import-time side effects.
import argparse
import logging
import threading
from collections.abc import Iterator
from pathlib import Path

# Third-party import used early in XML parsing utilities.
# from lxml import etree
from types import SimpleNamespace

# ═══════════════════════════════════════════════════════════════════════════════
# IMPORT STRATEGY: Stdlib + lightweight only at module level
# ═══════════════════════════════════════════════════════════════════════════════
#
# Module-level imports must NOT pull in faiss, numpy, torch, lxml, transformers.
# This ensures `python -m litkit --help` and `python -m litkit --version` work
# even if heavy dependencies are missing.
#
# Heavy imports are deferred to:
#   1. main() - after argparse runs (most imports)
#   2. Function scope - for thin wrappers and build_or_update_indices
#
# What CAN stay at module level:
#   - stdlib (os, sys, pathlib, typing, argparse, etc.)
#   - litkit.progress (pure Python, no heavy deps)
#   - litkit.concurrent (pure Python, uses fcntl which is stdlib)
#   - litkit.config.paths (pure Python)
#   - TYPE_CHECKING blocks for type hints
# ═══════════════════════════════════════════════════════════════════════════════
from typing import TYPE_CHECKING, Any

from litkit.concurrent import (
    FileLock as _FileLockBase,
)
from litkit.concurrent import (
    LockManager,
)
from litkit.progress import (
    eprint as _eprint,
)

# Type hints only - not imported at runtime
if TYPE_CHECKING:
    from litkit.config.paths import WorkspacePaths
    from litkit.embeddings.base import Embedder
    from litkit.ingest.ingest import ArticleMeta, TarMemberMeta
# Heavy imports (litkit.db, litkit.segments, litkit.embeddings.*, litkit.ingest.*)
# are deferred via _load_heavy_deps(). This function is idempotent and must be
# called at the top of any function that uses these dependencies.

_heavy_lock = threading.Lock()
_deps: SimpleNamespace | None = None  # Populated by _load_heavy_deps()


def _load_internal_modules() -> SimpleNamespace:
    """Load heavy litkit internal modules (db, segments, embeddings, etc).

    This imports modules that are part of litkit itself and always succeed
    if litkit is installed correctly. These pull in torch, transformers,
    lxml, numpy etc. which is why they're deferred.

    Separate from _probe_faiss() to make failure modes clear:
    - Internal module import failure = broken litkit install
    - FAISS probe failure = optional dependency missing

    Returns:
        SimpleNamespace with all imported functions/classes.
    """
    from litkit.db import (
        DEFAULT_STAGE1_MODE as db_default_stage1_mode,
    )
    from litkit.db import (
        chunk_ids_to_paper_ids as db_chunk_ids_to_paper_ids,
    )
    from litkit.db import (
        connect_db as db_connect_db,
    )
    from litkit.db import (
        flush_pending_marks as db_flush_pending_marks,
    )
    from litkit.db import (
        get_recorded_stage1_mode as db_get_recorded_stage1_mode,
    )
    from litkit.db import (
        get_stage1_mode as db_get_stage1_mode,
    )
    from litkit.db import (
        init_db as db_init_db,
    )
    from litkit.db import (
        init_shard_db as db_init_shard_db,
    )
    from litkit.db import (
        load_temp_candidates as db_load_temp_candidates,
    )
    from litkit.db import (
        set_stage1_mode as db_set_stage1_mode,
    )
    from litkit.db import (
        shard_db_path as db_shard_db_path,
    )
    from litkit.embeddings.devices import configure_threads, detect_device
    from litkit.embeddings.factory import make_chunk_embedder, make_paper_embedder
    from litkit.formatting.answers import normalize_answer_and_build_refs, render_references
    from litkit.ingest import is_uncompressed_tar, shard_filter
    from litkit.ingest.ingest import (
        iter_tar_paths,
        iter_tar_xml_streams,
        parallel_iter_tar_articles,
        parse_xml_fileobj,
    )
    from litkit.segments import (
        ChunkSegmentWriter,
        SegmentWriter,
    )
    from litkit.segments import (
        ConsumerCoordinator as SegConsumerCoordinator,
    )
    from litkit.segments import (
        ProducerCoordinator as SegProducerCoordinator,
    )
    from litkit.segments import (
        has_segment_files as seg_has_segment_files,
    )
    from litkit.segments import (
        ingest_chunk_segments as seg_ingest_chunk_segments,
    )
    from litkit.segments import (
        ingest_paper_segments as seg_ingest_paper_segments,
    )
    from litkit.segments import (
        read_build_meta as seg_read_build_meta,
    )
    from litkit.segments import (
        validate_shard_consistency as seg_validate_shard_consistency,
    )
    from litkit.segments import (
        write_build_meta as seg_write_build_meta,
    )

    return SimpleNamespace(
        # Embeddings
        configure_threads=configure_threads,
        detect_device=detect_device,
        make_paper_embedder=make_paper_embedder,
        make_chunk_embedder=make_chunk_embedder,
        # Formatting
        normalize_answer_and_build_refs=normalize_answer_and_build_refs,
        render_references=render_references,
        # Ingest
        iter_tar_paths=iter_tar_paths,
        iter_tar_xml_streams=iter_tar_xml_streams,
        parallel_iter_tar_articles=parallel_iter_tar_articles,
        parse_xml_fileobj=parse_xml_fileobj,
        is_uncompressed_tar=is_uncompressed_tar,
        shard_filter=shard_filter,
        # DB
        db_default_stage1_mode=db_default_stage1_mode,
        db_init_db=db_init_db,
        db_init_shard_db=db_init_shard_db,
        db_connect_db=db_connect_db,
        db_get_recorded_stage1_mode=db_get_recorded_stage1_mode,
        db_get_stage1_mode=db_get_stage1_mode,
        db_set_stage1_mode=db_set_stage1_mode,
        db_shard_db_path=db_shard_db_path,
        db_chunk_ids_to_paper_ids=db_chunk_ids_to_paper_ids,
        db_flush_pending_marks=db_flush_pending_marks,
        db_load_temp_candidates=db_load_temp_candidates,
        # Segments
        seg_validate_shard_consistency=seg_validate_shard_consistency,
        seg_write_build_meta=seg_write_build_meta,
        seg_read_build_meta=seg_read_build_meta,
        seg_has_segment_files=seg_has_segment_files,
        SegmentWriter=SegmentWriter,
        ChunkSegmentWriter=ChunkSegmentWriter,
        SegProducerCoordinator=SegProducerCoordinator,
        SegConsumerCoordinator=SegConsumerCoordinator,
        seg_ingest_paper_segments=seg_ingest_paper_segments,
        seg_ingest_chunk_segments=seg_ingest_chunk_segments,
    )


def _probe_faiss() -> bool:
    """Probe FAISS availability and configure if present.

    Returns True if faiss is importable and usable, False otherwise.

    Side effects (if available):
    - Sets faiss.cvar.seed for reproducible IVF training

    This is separate from _load_internal_modules() because:
    1. FAISS is optional for some operations (--help, early validation)
    2. Failure here != broken install, just missing optional dep
    3. Makes it easy to add more optional probes (torch version, cuda, etc.)

    Does NOT raise on missing faiss - caller uses _require_faiss() for that.
    """
    # IMPORTANT: Only catch ImportError (missing faiss), NOT other exceptions.
    # A broken faiss install should fail fast, not be silently ignored.
    try:
        import faiss

        try:
            faiss.cvar.seed = int(os.environ.get("LITKIT_FAISS_SEED", "123456"))
        except AttributeError:
            pass  # faiss.cvar.seed not available in this build (e.g., macOS faiss-cpu)
        return True
    except ImportError:
        return False  # Will fail fast via _require_faiss() when actually needed


def _load_heavy_deps() -> None:
    """Idempotent, thread-safe loader for heavy dependencies.

    Orchestrates loading of:
    1. Internal litkit modules (db, segments, embeddings, etc.) via _load_internal_modules()
    2. Optional third-party deps probe (FAISS) via _probe_faiss()

    Must be called at the top of any function that uses:
    - litkit.embeddings.* (torch, transformers)
    - litkit.db.* (sqlite3 wrappers)
    - litkit.segments.* (numpy)
    - litkit.ingest.* (lxml)
    - litkit.formatting.* (answer rendering)

    Safe to call multiple times from multiple threads; only loads once.
    Uses double-checked locking to avoid races while minimizing lock contention.

    After loading, access dependencies via `_deps.name` (e.g., `_deps.db_connect_db`).
    """
    global _deps
    if _deps is not None:
        return
    with _heavy_lock:
        if _deps is not None:  # Double-check inside lock
            return

        # Load internal litkit modules (always required for most operations)
        modules = _load_internal_modules()

        # Probe optional third-party dependencies
        faiss_available = _probe_faiss()

        # Reserved keys that _load_heavy_deps() sets explicitly (not from modules)
        # If modules ever exports a conflicting name, we fail fast rather than
        # silently overriding with zero warning.
        reserved_keys = frozenset({"faiss_available"})
        module_keys = set(vars(modules).keys())
        collisions = reserved_keys & module_keys
        if collisions:
            raise RuntimeError(
                f"_load_internal_modules() exported reserved key(s): {collisions}. "
                "Rename in the module to avoid namespace collision with _load_heavy_deps()."
            )

        # Consolidate into deps namespace (collision-safe after check above)
        _deps = SimpleNamespace(
            faiss_available=faiss_available,
            **vars(modules),  # Merge all module exports
        )


def deps() -> SimpleNamespace:
    """Load heavy dependencies (idempotent) and return the deps namespace.

    Use this instead of accessing _deps directly to ensure deps are loaded
    and avoid NoneType crashes if someone forgets _load_heavy_deps().

    Example:
        d = deps()
        conn = d.db_connect_db(...)
    """
    _load_heavy_deps()
    assert _deps is not None, "_load_heavy_deps() failed to populate _deps"
    return _deps


def _require_faiss(context: str = "this operation") -> None:
    """Fail fast if FAISS is not available.

    FAISS is required for build and retrieval operations:
    - Build paths: creating/updating indices (--rebuild, --update, --build-only, etc.)
    - Query paths: shortlist_papers(), search_chunks_constrained()
    - Maintenance: --reconcile-only, --consume-only

    NOT required for: --help, --version, early validation errors, pure-SQLite queries.

    Call this early in any code path that touches FAISS indices.
    """
    d = deps()
    if not d.faiss_available:
        raise SystemExit(
            f"[error] FAISS is required for {context}.\n"
            "Install faiss-cpu or faiss-gpu:\n"
            "  pip install faiss-cpu    # CPU-only\n"
            "  pip install faiss-gpu    # CUDA-enabled"
        )


def _maybe_cleanup_own_stale_guard():
    """Best-effort cleanup of a guard file left by THIS process.

    Only removes the guard if ALL three conditions match:
    1. PID matches os.getpid()
    2. Host matches socket.gethostname()
    3. Timestamp is within a reasonable window (7 days)

    This handles the case where the same process tries to re-create
    a guard (e.g., after a soft restart), but does NOT clean up
    guards left by crashed processes - that's handled by TTL-based
    stale detection in _create_writer_guard_or_exit.

    Why all three checks? On busy HPC clusters, PID reuse is not rare.
    A stale guard from a dead process could have the same PID as the
    current process (after kernel PID wraparound). Requiring host match
    and recent timestamp greatly reduces false positives.
    """
    import socket
    import time

    get_runtime()  # ensure WRITER_GUARD is bound
    try:
        if WRITER_GUARD.exists():
            # Parse guard file: PID HOST TIMESTAMP
            parts = WRITER_GUARD.read_text().split()
            if len(parts) < 3:
                return  # malformed guard, don't touch

            pid_str, host, ts_str = parts[0], parts[1], parts[2]

            # Only cleanup if ALL three match "this process":
            # 1. PID matches current process
            # 2. Host matches current hostname (guards against PID reuse on different node)
            # 3. Timestamp is within reasonable window (7 days = 604800 sec)
            MAX_AGE_SEC = 604800  # 7 days
            if (
                pid_str.isdigit()
                and int(pid_str) == os.getpid()
                and host == socket.gethostname()
                and ts_str.isdigit()
                and (time.time() - int(ts_str)) < MAX_AGE_SEC
            ):
                WRITER_GUARD.unlink(missing_ok=True)
    except Exception:
        pass


def _create_writer_guard_or_exit(*, ttl_sec: int | None = None):
    """Create a writer guard file or exit if another writer is active.

    Stdlib imports (atexit, errno, signal, socket, time) are deferred to this function
    to minimize import-time side effects for --help/--version.

    Uses a bounded retry loop (max 2 attempts) to handle stale guard cleanup.

    DESIGN DECISIONS (cross-host TTL eviction & signal handling):

    1. Cross-host guard handling:
       - On same host: we check PID liveness via os.kill(pid, 0) before evicting
       - On different host: we REFUSE to auto-evict (cannot verify PID liveness)
         * Exit with instructions to manually remove the guard:
           rm $WORKSPACE/sqlite/faiss_writer.guard
         * This prevents data corruption from evicting a legitimately running build
       - TTL only applies to same-host scenarios where we can verify PID is dead
       - Mitigations for stale cross-host guards:
         * SLURM scripts include `rm -f $WORKSPACE/sqlite/faiss_writer.guard` at job start
         * Users can manually remove stale guards if certain the other job is dead
       - Rationale: false eviction is catastrophic; manual intervention is safer

    2. Signal handler uses os._exit(1):
       - On SIGINT/SIGTERM, we clean up the guard file then os._exit(1)
       - This bypasses normal Python shutdown (atexit, finally, destructors)
       - Risk: FAISS indices and SQLite may have unflushed data
       - Why this is safe:
         * reconcile_sqlite_flags_with_faiss() runs on EVERY faiss_writer startup
         * backfill_unindexed_vectors() repairs any missing vectors
         * Guard cleanup is CRITICAL: a leftover guard blocks all future runs
         * Normal shutdown can deadlock if interrupted during a lock hold
       - Accepted tradeoff: rely on reconcile+backfill vs. risk deadlock/blocked runs
    """
    # Deferred imports to minimize module-level side effects
    import atexit
    import errno
    import signal
    import socket
    import time

    paths = get_runtime()
    if os.name == "nt":
        # Windows owns the guard for the process lifetime, including crash cleanup.
        # In particular, os.kill(pid, 0) is not a liveness probe on Windows.
        LockManager.from_paths(paths).create_writer_guard_or_exit(faiss_writer=True)
        return
    _maybe_cleanup_own_stale_guard()
    if ttl_sec is None:
        try:
            # Default TTL=0 (disabled) for safety in multi-host HPC environments.
            # Cross-host TTL eviction cannot verify PID liveness, so auto-eviction
            # risks evicting a legitimate long-running build (>24h jobs are common).
            # Same-host: PID check via os.kill(pid, 0) still works regardless of TTL.
            # Set LITKIT_WRITER_GUARD_TTL=86400 (or higher) to enable auto-eviction.
            ttl_sec = int(os.environ.get("LITKIT_WRITER_GUARD_TTL", "0"))
        except ValueError:
            _eprint("[writer] WARNING: invalid LITKIT_WRITER_GUARD_TTL; using 0 (disabled)")
            ttl_sec = 0

    def _cleanup_guard():
        try:
            WRITER_GUARD.unlink(missing_ok=True)
        except Exception:
            pass

    max_attempts = 2  # initial try + one retry after stale cleanup
    for attempt in range(max_attempts):
        try:
            # Use os.fspath() for explicit Path→str conversion (consistent with other os.* calls)
            fd = os.open(os.fspath(WRITER_GUARD), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {socket.gethostname()} {int(time.time())}\n".encode())
            try:
                os.fsync(fd)
            except Exception:
                pass
            os.close(fd)
            atexit.register(_cleanup_guard)
            try:
                if threading.current_thread() is threading.main_thread():
                    # ═══════════════════════════════════════════════════════════════
                    # SIGNAL HANDLER SCOPE: ENTIRE WRITER SESSION
                    # ═══════════════════════════════════════════════════════════════
                    # This handler is installed for the ENTIRE --faiss-writer session,
                    # not just critical regions. Any SIGINT/SIGTERM during writer mode
                    # will hard-exit and rely on reconcile+backfill to repair partial
                    # state on next startup. This is intentional and documented.
                    #
                    # Non-writer roles (--embed-producer, query-only) do NOT get this
                    # handler - they use normal Python shutdown.
                    # ═══════════════════════════════════════════════════════════════

                    # HARD KILL on SIGINT/SIGTERM: clean up guard file, then os._exit(1).
                    #
                    # WHY os._exit(1) instead of sys.exit():
                    # 1. Avoids deadlock if interrupted while holding FileLock (flock is not reentrant)
                    # 2. Avoids partial writes from half-executed finally/atexit handlers
                    # 3. Guard cleanup is CRITICAL: leftover guard blocks ALL future runs
                    #
                    # WHY this is SAFE despite bypassing normal shutdown:
                    # 1. FAISS saves are ATOMIC (see litkit/index/io.py):
                    #    - write to .tmp, fsync, os.replace, fsync dir
                    #    - index file is either fully old or fully new, never corrupt
                    # 2. reconcile_sqlite_flags_with_faiss() runs on EVERY faiss_writer start
                    # 3. backfill_unindexed_vectors() re-embeds any missing vectors
                    # 4. Producer mode: segments are durable (written before checkpoint advance)
                    # 5. Writer mode: FAISS saves are checkpointed; partial batches are re-embedded
                    #
                    # The invariant: reconcile+backfill ALWAYS runs before any new work.
                    # See build_or_update_indices() near the faiss_writer block.
                    #
                    # NOTE: Signal handlers are installed AFTER guard creation and fsync,
                    # so we cannot exit mid-guard-write. Logging is explicit and flushed
                    # before os._exit() per red team feedback.

                    def _signal_exit_handler(signum, frame):
                        """Hard exit handler with explicit logging before os._exit(1)."""
                        import signal as sig_mod  # local import to get signal names

                        sig_name = (
                            sig_mod.Signals(signum).name
                            if hasattr(sig_mod, "Signals")
                            else f"signal {signum}"
                        )
                        # Write to stderr and flush immediately before hard exit
                        msg = f"\n[signal] Received {sig_name}; cleaning up guard and exiting (hard exit).\n"
                        msg += "[signal] NOTE: reconcile+backfill will repair any partial state on next startup.\n"
                        try:
                            sys.stderr.write(msg)
                            sys.stderr.flush()
                        except Exception:
                            pass  # best effort - don't let logging failure block cleanup
                        _cleanup_guard()
                        os._exit(1)

                    signal.signal(signal.SIGINT, _signal_exit_handler)
                    signal.signal(signal.SIGTERM, _signal_exit_handler)
            except Exception:
                pass
            return  # Success - guard created
        except FileExistsError:
            info = "unknown"
            stale_cleaned = False
            try:
                info = Path(WRITER_GUARD).read_text().strip()
                parts = info.split()
                ts = 0
                guard_pid = None
                guard_host = None
                if len(parts) >= 1 and parts[0].isdigit():
                    guard_pid = int(parts[0])
                if len(parts) >= 2:
                    guard_host = parts[1]
                if len(parts) >= 3:
                    try:
                        ts = int(parts[2])
                    except ValueError:
                        ts = 0

                # Explicit malformed guard detection: if we couldn't parse PID or host,
                # the guard file is corrupt (not just "another writer active").
                # Give a targeted message instead of the confusing generic error.
                if guard_pid is None or not guard_host:
                    sys.stderr.write(
                        f"[writer] Guard file appears corrupt (expected: 'PID HOST TIMESTAMP'):\n"
                        f"         File: {WRITER_GUARD}\n"
                        f"         Contents: {info!r}\n"
                        "         If you are CERTAIN no writer is running, remove it:\n"
                        f"           rm {WRITER_GUARD}\n"
                    )
                    sys.exit(2)

                # TTL ≤ 0 means "never consider guards stale" (manual cleanup required).
                if ttl_sec > 0 and ts and (time.time() - ts) > ttl_sec and attempt == 0:
                    # Guard appears stale by timestamp, but check PID liveness first
                    # to avoid evicting long-running builds that exceed TTL.
                    is_live = False
                    if guard_host == socket.gethostname() and guard_pid is not None:
                        # Same host: can check if PID is still alive
                        try:
                            os.kill(guard_pid, 0)  # Signal 0 = check existence
                            is_live = True
                            _eprint(
                                f"[writer] Guard PID {guard_pid} is still alive (long build?). Not evicting."
                            )
                        except OSError as e:
                            # ESRCH (no such process) or EPERM (exists but we can't signal)
                            if e.errno == errno.ESRCH:
                                is_live = False  # Process dead, safe to evict
                            elif e.errno == errno.EPERM:
                                is_live = True  # Process exists but we can't signal it
                            else:
                                is_live = True  # Unknown error, be conservative
                    # Different host: NEVER auto-evict. We cannot verify PID liveness,
                    # so auto-eviction could corrupt data if a build is still running.
                    # User must manually remove the guard: rm $WORKSPACE/sqlite/faiss_writer.guard
                    if guard_host != socket.gethostname():
                        sys.stderr.write(
                            f"[writer] Guard held by DIFFERENT HOST ({guard_host}); cannot verify if process is alive.\n"
                            f"         Guard file: {WRITER_GUARD}\n"
                            f"         Guard info: {info}\n"
                            "         If you are CERTAIN the other job is dead, manually remove the guard:\n"
                            f"           rm {WRITER_GUARD}\n"
                        )
                        sys.exit(2)

                    # Same host: we verified PID is dead (is_live=False), safe to evict
                    if not is_live:
                        _eprint(
                            f"[writer] Guard appears stale (> {ttl_sec}s, process dead): {info}. Attempting exclusive cleanup."
                        )
                        try:
                            stale = WRITER_GUARD.with_name(
                                f"{WRITER_GUARD.name}.stale.{os.getpid()}"
                            )
                            # Atomic claim: if this replace fails, someone else is cleaning.
                            os.replace(WRITER_GUARD, stale)
                            stale.unlink(missing_ok=False)
                            stale_cleaned = True  # retry once via continue
                        except Exception as e:
                            _eprint(f"[writer] ERROR: failed to remove guard: {e}.")
                            sys.exit(2)
            except Exception:
                pass

            if stale_cleaned:
                continue  # Retry exactly once after successful cleanup

            # Not stale, or already retried, or couldn't determine staleness
            sys.stderr.write(
                f"[writer] Another FAISS writer appears active (guard {WRITER_GUARD} exists: {info}).\n"
                "Stop the other job or remove the stale guard if you are sure it is dead.\n"
            )
            sys.exit(2)


# -- Paths / offline env --
# Path discovery and workspace configuration delegated to litkit.config.paths
# WorkspacePaths import is deferred to _init_runtime() for future-proofing:
# if someone later adds numpy/torch to paths.py, --help/--version still work.


# ═══════════════════════════════════════════════════════════════════════════════
# LAZY RUNTIME INITIALIZATION (Phase 2 refactor)
# ═══════════════════════════════════════════════════════════════════════════════
# Path discovery and filesystem I/O are deferred until first access.
#
# What IS deferred (lazy):
# - Path constant resolution (via __getattr__/get_runtime())
# - Directory creation (sqlite_dir, indices_dir)
# - Environment variable setup (HF_HOME, HF_HUB_OFFLINE, etc.)
# (Note: faiss.cvar.seed is now set in _load_heavy_deps(), not here)
#
# What is NOT deferred (import-time):
# - Third-party imports: faiss, numpy (heavyweight but necessary for type hints)
# - Internal module imports: litkit.build, litkit.retrieval, etc.
#
# Access any path constant (e.g., SQLITE_DIR) to trigger initialization.
# ═══════════════════════════════════════════════════════════════════════════════

_runtime: "WorkspacePaths | None" = None  # String annotation - import deferred
_runtime_lock = threading.Lock()


def get_runtime() -> "WorkspacePaths":
    """Thread-safe lazy initialization of runtime paths and directories.

    Side effects (first call only):
    - Creates SQLITE_DIR and INDICES_DIR directories
    - Sets HF_HOME, HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE, TOKENIZERS_PARALLELISM env vars
    - Populates module-level globals (ROOT, WORKSPACE, DB_PATH, etc.)

    Returns:
        WorkspacePaths: Immutable container with all path constants.
    """
    global _runtime
    if _runtime is not None:
        return _runtime
    with _runtime_lock:
        if _runtime is not None:
            return _runtime
        _runtime = _init_runtime()
        # Populate module-level globals for internal code that uses bare names
        for attr_name, field_name in _LAZY_PATH_ATTRS.items():
            globals()[attr_name] = getattr(_runtime, field_name)
        return _runtime


def _init_runtime() -> "WorkspacePaths":
    """Perform all one-time initialization. Called only by get_runtime()."""
    from litkit.config.paths import WorkspacePaths  # deferred for future-proofing

    paths = WorkspacePaths.from_env_or_default()

    # Set environment variables (safe defaults for HPC/offline use)
    paths.setup_environment()

    # Create required directories
    paths.ensure_directories()

    return paths


# Backward compatibility: module-level __getattr__ for lazy path access
# Allows both `litkit.cli.SQLITE_DIR` and `from litkit.cli import SQLITE_DIR`
_LAZY_PATH_ATTRS = {
    "ROOT": "root",
    "WORKSPACE": "workspace",
    "HF_HOME": "hf_home",
    "SQLITE_DIR": "sqlite_dir",
    "INDICES_DIR": "indices_dir",
    "EMBED_SEGMENTS_DIR": "embed_segments_dir",
    "DB_PATH": "db_path",
    "CKPT_PATH": "ckpt_path",
    "DB_LOCK": "db_lock",
    "FAISS_LOCK": "faiss_lock",
    "WRITER_GUARD": "writer_guard",
    "PAPER_INDEX_PATH": "paper_index_path",
    "CHUNK_INDEX_PATH": "chunk_index_path",
    "CHUNK_TRAINED_FLAG": "chunk_trained_flag",
    "CKPT_LOCK": "ckpt_lock",
}


if TYPE_CHECKING:
    # get_runtime() binds these module globals from _LAZY_PATH_ATTRS.
    ROOT = get_runtime().root
    WORKSPACE = get_runtime().workspace
    HF_HOME = get_runtime().hf_home
    SQLITE_DIR = get_runtime().sqlite_dir
    INDICES_DIR = get_runtime().indices_dir
    EMBED_SEGMENTS_DIR = get_runtime().embed_segments_dir
    DB_PATH = get_runtime().db_path
    CKPT_PATH = get_runtime().ckpt_path
    DB_LOCK = get_runtime().db_lock
    FAISS_LOCK = get_runtime().faiss_lock
    WRITER_GUARD = get_runtime().writer_guard
    PAPER_INDEX_PATH = get_runtime().paper_index_path
    CHUNK_INDEX_PATH = get_runtime().chunk_index_path
    CHUNK_TRAINED_FLAG = get_runtime().chunk_trained_flag
    CKPT_LOCK = get_runtime().ckpt_lock


def __getattr__(name: str):
    """Module-level __getattr__ for lazy initialization of path constants.

    This function is called when an attribute is not found in the module namespace.
    On first access, we populate the module globals so subsequent local lookups work.
    """
    if name in _LAZY_PATH_ATTRS:
        # Trigger full initialization and populate ALL path globals
        rt = get_runtime()
        for attr_name, field_name in _LAZY_PATH_ATTRS.items():
            globals()[attr_name] = getattr(rt, field_name)
        # Return the requested attribute
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _report_paths(
    tar_dir: Path | None,
    workspace: Path,
    tar_manifest: Path | None,
    tar_dir_origin: str | None = None,  # "(from LITKIT_TAR_DIR)" or "(default)"
):
    """Print paths once args are parsed, so banners reflect reality."""
    # Use is_quiet() to check env var at runtime (not frozen at import time)
    from litkit.progress import is_quiet

    if is_quiet():
        return
    if tar_manifest:
        _eprint(f"[paths] using manifest -> " f"{tar_manifest} for paths to tar shards")
    else:
        src = str(tar_dir) if tar_dir else "(unset)"
        origin = f" {tar_dir_origin}" if tar_dir_origin else ""
        _eprint(f"[paths] using {src} as source directory for tar shards{origin}")
    _eprint(f"[paths] using {workspace} as writable directory for job artifacts/outputs")


# Reasonable defaults for large Lustre/NFS runs:
# ~131,072 vectors/segment ≈ 0.4 GB per file (fp32, dim=768). Half that if stored as fp16.
DEFAULT_EMBED_SEGMENT_SIZE = int(os.environ.get("LITKIT_EMBED_SEGMENT_SIZE", "131072"))
DEFAULT_EMBED_SEGMENT_DTYPE = os.environ.get("LITKIT_EMBED_SEGMENT_DTYPE", "fp16")  # fp16|fp32

# Default SQLite busy timeout in milliseconds (tunable for shared filesystems).
DEFAULT_BUSY_TIMEOUT_MS = int(os.environ.get("LITKIT_SQLITE_BUSY_TIMEOUT_MS", "120000"))


# FileLock wrapper that binds the DB_LOCK and FAISS_LOCK paths at runtime
# for lock depth tracking. Uses litkit.concurrent.FileLock as the base.
class FileLock(_FileLockBase):
    """File lock with runtime binding of DB_LOCK and FAISS_LOCK paths."""

    def __init__(self, path: Path):
        get_runtime()  # ensure DB_LOCK and FAISS_LOCK are initialized
        super().__init__(path, db_lock_path=DB_LOCK, faiss_lock_path=FAISS_LOCK)


# Always acquire in this order to avoid deadlock: DB_LOCK then FAISS_LOCK
# (These constants are now provided via lazy __getattr__ from get_runtime())

# Producer-mode segment writers (set in main)
chunk_seg_writer = None
paper_seg_writer = None


# -------------------- LLM defaults --------------------
# cluster production: o3; laptop testing: gpt-oss:20b
DEFAULT_LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-oss:20b")
# default LLM timeout (seconds) for OpenAI client; safe on air-gapped cluster
OPENAI_TIMEOUT_SEC = int(os.environ.get("LITKIT_OPENAI_TIMEOUT_SEC", "15"))


def _default_base_url_for(model: str) -> str:
    """Default base URL for OpenAI-compatible endpoints.

    All models currently use the same default; the parameter is retained
    for future model-specific routing if needed.
    """
    return os.environ.get("OPENAI_BASE_URL", "http://localhost:1234/v1")


def _default_api_key_for(model: str) -> str:
    """Provide an API key default appropriate for the target endpoint.

    Local testing (gpt-oss:*) tolerates "no-auth". OpenAI (o3*) expects a key.
    """
    m = model.lower()
    if m.startswith("gpt-oss"):
        return os.environ.get("OPENAI_API_KEY", "no-auth")
    if m.startswith("o3"):
        return os.environ.get("OPENAI_API_KEY", "")
    return os.environ.get("OPENAI_API_KEY", "")


def _is_openai_cloud(url: str | None) -> bool:
    """True only for the official OpenAI cloud endpoint."""
    if not url:
        return True  # be conservative if unknown
    try:
        from urllib.parse import urlparse

        host = (urlparse(url).hostname or "").lower()
        return host.endswith("api.openai.com")
    except Exception:
        return "openai.com" in url.lower()


# -------------------- Build / search knobs (sane defaults) --------------------
TOP_PAPERS_DEFAULT = 500  # wide shortlist for quality in Stage 1
TOP_CHUNKS_DEFAULT = 30  # final chunks given to LLM in Stage 2
OVERSHOOT_DEFAULT = 20  # widen ANN chunk search before candidate-paper filter

# -------------------- Progress / render defaults --------------------
# How often to refresh per-tar progress (seconds). Higher = fewer lines.
TAR_RENDER_SEC = float(os.environ.get("LITKIT_TAR_RENDER_SEC", "5.0"))

# Optional % gating. 0 => disabled (time-based only).
# Accept both the canonical var and the short alias LITKIT_TAR_RENDER_PCT_STP.
TAR_RENDER_PCT_STEP = float(
    os.environ.get("LITKIT_TAR_RENDER_PCT_STEP", os.environ.get("LITKIT_TAR_RENDER_PCT_STP", "0"))
)

# batching (large batches are OK; flush gated by --faiss-writer)
PAPER_BATCH = 20000  # embed-add papers per batch
CHUNK_BATCH = 20000  # embed-add chunks per batch
TRAIN_CHUNK_SAMPLES = 150_000  # IVF-PQ training sample size (chunk embeddings)
CKPT_EVERY = 500  # checkpoint scan progress every N processed files

# chunking parameters (aggregate paragraphs into ~CHUNK_TARGET_CHARS)
BODY_MIN_CHARS = 300
CHUNK_TARGET_CHARS = 1200
CHUNK_OVERLAP_CHARS = 200
MAX_FIGURE_CHARS_DEFAULT = 4000
MAX_TABLE_CHARS_DEFAULT = 4000
STAGE1_MODES = ("specter2", "mpnet", "none")
DEFAULT_STAGE1_MODE = "specter2"
BATCH_TRAIN_FLUSH = int(
    os.environ.get("LITKIT_TRAIN_FLUSH", "4000")
)  # how many training chunks per embed flush


# -------------------- Destructive action confirmation --------------------
def _fmt_bytes(n: int) -> str:
    """Human-ish size."""
    units = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    x = float(n)
    while x >= 1024.0 and i < len(units) - 1:
        x /= 1024.0
        i += 1
    return f"{x:.1f} {units[i]}"


def _file_size_str(p: Path) -> str:
    try:
        st = p.stat()
        return _fmt_bytes(st.st_size)
    except FileNotFoundError:
        return "missing"
    except Exception:
        return "unknown"


def _confirm_rebuild(conn) -> None:
    """Ask the user to confirm --rebuild when in an interactive TTY.
    In non-interactive mode, require --yes or LITKIT_ASSUME_YES=1.
    """
    get_runtime()  # ensure path globals are bound
    # Allow fully non-interactive approvals
    assume_yes = os.environ.get("LITKIT_ASSUME_YES", "0") == "1"
    if assume_yes:
        return
    is_tty = sys.stdin.isatty() and sys.stdout.isatty()
    if not is_tty:
        sys.stderr.write(
            "[rebuild] Refusing to proceed non-interactively without --yes (or LITKIT_ASSUME_YES=1).\n"
        )
        sys.exit(2)

    # Summarize what will be affected
    p_idx_sz = _file_size_str(PAPER_INDEX_PATH)
    c_idx_sz = _file_size_str(CHUNK_INDEX_PATH)
    tf_flag = f"{CHUNK_TRAINED_FLAG} ({'exists' if CHUNK_TRAINED_FLAG.exists() else 'missing'})"
    ckpt_sz = _file_size_str(CKPT_PATH) if CKPT_PATH.exists() else "missing"
    try:
        cur = conn.cursor()
        n_p = cur.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
        n_c = cur.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        n_f = cur.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        counts = f"DB rows → papers={n_p}, chunks={n_c}, files={n_f}"
    except Exception:
        counts = "DB rows → (unavailable)"

    _eprint("\n[rebuild] You asked to perform a HARD REBUILD. This will:")
    _eprint(f"  • Delete index file: {PAPER_INDEX_PATH} [{p_idx_sz}]")
    _eprint(f"  • Delete index file: {CHUNK_INDEX_PATH} [{c_idx_sz}]")
    _eprint(f"  • Remove trained-flag: {tf_flag}")
    _eprint(f"  • Clear SQLite tables in: {DB_PATH}")
    _eprint(f"  • Remove checkpoint: {CKPT_PATH} [{ckpt_sz}]")
    _eprint(f"  • {counts}")
    # Note: _eprint (litkit.progress.eprint) supports end= in its signature:
    # def eprint(msg: str = "", *, end: str = "\n") -> None
    _eprint("\nType 'yes' to continue (anything else aborts): ", end="")
    resp = input().strip().lower()
    if resp not in ("y", "yes"):
        _eprint("[rebuild] Aborted by user.")
        sys.exit(2)


def _resolve_question(args) -> str | None:
    """Resolve the effective question from one of:
    1) --question-file FILE (or '-' for stdin)
    2) Positional 'question' that is:
        - '@path' shorthand (explicit file read)
        - a literal string otherwise
    Returns the question text (stripped) or None.

    NOTE: Implicit file read (treating any existing file path as "read this file")
    was removed as a footgun. Use '@path' or --question-file for file input.
    """
    # 1) explicit flag wins
    if args.question_file is not None:
        if str(args.question_file) == "-":
            return sys.stdin.read().strip()
        return args.question_file.read_text(encoding="utf-8", errors="ignore").strip()

    q = args.question
    if not q:
        return None

    # 2a) '@file' shorthand - explicit opt-in to file read
    if q.startswith("@") and len(q) > 1:
        p = Path(q[1:])
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="ignore").strip()
        # '@path' was specified but file doesn't exist - treat as literal (user error)

    # 2b) treat as literal question (no implicit file read)
    return q.strip()


# -------------------- Embedders --------------------

# Note: faiss.cvar.seed is set inside _load_heavy_deps() for conceptual purity
# (_init_runtime() is now purely filesystem/env; faiss belongs with heavy deps)


# -------------------- FAISS index helpers --------------------
# (Constants PQ_BITS and USE_DOWNCAST_FALLBACK are now imported from litkit.index)
# (Path constants are now provided via lazy __getattr__ from get_runtime():
#  PAPER_INDEX_PATH, CHUNK_INDEX_PATH, CHUNK_TRAINED_FLAG, CKPT_LOCK)

# ------------------------------------------------------------------
# Producer-mode segment writer handle (set in main(); read elsewhere)
# ------------------------------------------------------------------


# Throttle index saves to reduce I/O on shared filesystems.
_SAVE_MIN_SEC = int(os.environ.get("LITKIT_SAVE_EVERY_SEC", "120"))
_last_save_ts = {"papers": 0.0, "chunks": 0.0}


# -------------------- Embedding segment I/O (producer↔writer) --------------------


def backfill_unindexed_vectors(
    conn,
    paper_embedder,
    chunk_embedder,
    paper_index,
    chunk_index,
    batch=20000,
    paper_bs=None,
    chunk_bs=None,
):
    """Thin wrapper: delegates to litkit.build.backfill with runtime paths."""
    _load_heavy_deps()  # litkit.build pulls in faiss/numpy
    from litkit.build import backfill_unindexed_vectors as build_backfill_unindexed_vectors

    get_runtime()
    return build_backfill_unindexed_vectors(
        conn,
        paper_embedder,
        chunk_embedder,
        paper_index,
        chunk_index,
        paper_index_path=PAPER_INDEX_PATH,
        chunk_index_path=CHUNK_INDEX_PATH,
        faiss_lock_path=FAISS_LOCK,
        db_lock_path=DB_LOCK,
        FileLock=FileLock,
        batch=batch,
        paper_bs=paper_bs,
        chunk_bs=chunk_bs,
    )


def _post_build_sanity_check(conn, args):
    """Thin wrapper: delegates to litkit.build.post_build_sanity_check with runtime paths."""
    _load_heavy_deps()  # litkit.build pulls in faiss/numpy
    from litkit.build import post_build_sanity_check as build_post_build_sanity_check

    get_runtime()
    return build_post_build_sanity_check(
        conn,
        paper_index_path=PAPER_INDEX_PATH,
        chunk_index_path=CHUNK_INDEX_PATH,
    )


def _auto_top_papers() -> int:
    """Heuristic for Stage-1 shortlist size based on corpus size."""
    d = deps()  # ensures loaded + returns namespace (consistent pattern)
    get_runtime()  # ensure path globals are initialized for library use

    def _piecewise_heuristic(n: int) -> int:
        if n < 50_000:
            return 500
        if n < 500_000:
            return 1000
        if n < 2_000_000:
            return 2000
        return 4000

    conn = None
    try:
        conn = d.db_connect_db(DB_PATH)
        n = conn.execute("SELECT COUNT(1) FROM papers").fetchone()[0]
        return _piecewise_heuristic(n)
    except Exception:
        return _piecewise_heuristic(0)
    finally:
        if conn is not None:
            conn.close()


# NOTE: load_checkpoint and save_checkpoint moved to litkit.segments.checkpoint
# Use seg_load_checkpoint() and seg_save_checkpoint() from imports above.


def _read_workspace_stage1_mode(db_path: Path) -> str | None:
    """Read workspace stage1_mode using stdlib sqlite3 without loading heavy deps."""
    if not db_path.is_file():
        return None
    import sqlite3

    from litkit.db.handoff import readable_database

    try:
        timeout_ms = int(
            os.environ.get("LITKIT_SQLITE_BUSY_TIMEOUT_MS", str(DEFAULT_BUSY_TIMEOUT_MS))
        )
    except ValueError:
        timeout_ms = DEFAULT_BUSY_TIMEOUT_MS

    with readable_database(db_path) as conn:
        conn.execute(f"PRAGMA busy_timeout={timeout_ms};")
        try:
            row = conn.execute(
                "SELECT value FROM workspace_meta WHERE key = 'stage1_mode'"
            ).fetchone()
        except sqlite3.OperationalError as err:
            if "no such table" in str(err).lower():
                return None
            raise
    if row is None or row[0] is None:
        return None
    mode = str(row[0]).strip().lower()
    if mode not in STAGE1_MODES:
        raise SystemExit(
            f"[stage1] ERROR: unsupported workspace stage1_mode={row[0]!r}; "
            f"expected one of {', '.join(STAGE1_MODES)}."
        )
    return mode


def _vector_store_ready() -> bool:
    """Return True if the workspace has all files needed for its Stage-1 mode."""
    get_runtime()
    if not (DB_PATH.exists() and CHUNK_INDEX_PATH.exists()):
        return False
    if PAPER_INDEX_PATH.exists():
        return True
    return _read_workspace_stage1_mode(DB_PATH) == "none"


def iter_tar_articles(
    tar_path: Path,
    parse_workers: int = 8,
    *,
    include_tables: bool = False,
    max_table_chars: int = MAX_TABLE_CHARS_DEFAULT,
    include_figures: bool = False,
    max_figure_chars: int = MAX_FIGURE_CHARS_DEFAULT,
) -> Iterator[tuple["TarMemberMeta | SimpleNamespace", "ArticleMeta"]]:
    """Unified iterator over articles in a tar file.

    For uncompressed .tar files (when parse_workers > 1), uses parallel XML parsing.
    For compressed .tar.gz/.tar.bz2 files, uses sequential parsing.

    Yields:
        (member_meta, article_meta) tuples where:
        - member_meta has .name, .size, .mtime attributes
        - article_meta is the parsed ArticleMeta dict
    """
    d = deps()  # ensures loaded + returns namespace (consistent pattern)
    use_parallel = parse_workers > 1 and d.is_uncompressed_tar(tar_path)

    if use_parallel:
        # Parallel path for uncompressed tars
        from litkit.progress import is_quiet

        if not is_quiet():
            _eprint(
                f"[scan] using parallel XML parsing ({parse_workers} workers) for {tar_path.name}"
            )
        for member_meta, article_meta in d.parallel_iter_tar_articles(
            tar_path,
            workers=parse_workers,
            include_tables=include_tables,
            max_table_chars=max_table_chars,
            include_figures=include_figures,
            max_figure_chars=max_figure_chars,
        ):
            yield member_meta, article_meta
    else:
        # Sequential path for compressed tars (or when parallel disabled)
        for tarinfo, fobj in d.iter_tar_xml_streams(tar_path):
            try:
                article_meta = d.parse_xml_fileobj(
                    fobj,
                    tarinfo.name,
                    include_tables=include_tables,
                    max_table_chars=max_table_chars,
                    include_figures=include_figures,
                    max_figure_chars=max_figure_chars,
                )
                if article_meta is not None:
                    # Wrap TarInfo in SimpleNamespace for consistent interface
                    member_meta = SimpleNamespace(
                        name=tarinfo.name,
                        size=int(getattr(tarinfo, "size", 0)),
                        mtime=float(getattr(tarinfo, "mtime", 0.0) or 0.0),
                    )
                    yield member_meta, article_meta
            finally:
                try:
                    fobj.close()
                except Exception:
                    pass


def _recover_writer_batch(conn):
    from litkit.build.publication import BatchPublication

    with FileLock(DB_LOCK), FileLock(FAISS_LOCK):
        BatchPublication(
            conn, CKPT_PATH, CKPT_LOCK, None, PAPER_INDEX_PATH.parent, CHUNK_INDEX_PATH.parent
        ).recover()


def build_or_update_indices(args):
    """Build or update indices & DB depending on flags.

    Modes
    -----
    * --rebuild: wipe DB & indices, then rebuild from scratch (writer creates indices).
    * --update : append-only update (skip previously seen files).
    * --build-only: ingest/build but do not run a query.
    * --consume-only: skip tar scanning and embedding, only ingest segments in a polling loop.

    Writer vs Non-writer
    --------------------
    Exactly one process should run with --faiss-writer to add vectors to FAISS and
    save indices. Other processes (possibly using --shard-id/--num-shards) only
    populate SQLite rows and commit; they do not mutate FAISS indices.
    """
    if args.embed_producer:
        get_runtime()
        from litkit.db.sharding import producer_shard_lock

        # Acquire ownership before opening the shard. A consumer holding this
        # lock may commit the merge and unlink the previous database.
        with producer_shard_lock(SQLITE_DIR, args.shard_id, FileLock):
            return _build_or_update_indices(args)
    if args.rebuild and not args.init_indices_only:
        get_runtime()
        from litkit.db.sharding import drained_producers

        # A producer consults the main database for previously merged files.
        # Let it see either the previous build or the finished replacement.
        with drained_producers(SQLITE_DIR, FileLock):
            return _build_or_update_indices(args)
    return _build_or_update_indices(args)


def _build_or_update_indices(args):
    # ═══════════════════════════════════════════════════════════════════════════
    # FAST EARLY EXIT: explicit build-mode enumeration (maintainability fix)
    # ═══════════════════════════════════════════════════════════════════════════
    # Instead of checking "NOT need AND NOT flag1 AND NOT flag2 AND ..." (fragile),
    # we explicitly enumerate all build-related flags. Adding a new maintenance mode
    # means adding it to BUILD_FLAGS - one place, hard to forget.
    #
    # This ensures pure query runs don't pay the 2-5s import penalty for torch,
    # transformers, lxml, etc. Only Path.exists() and args flags are used here.
    # ═══════════════════════════════════════════════════════════════════════════
    get_runtime()  # pure filesystem/env - no torch/numpy

    # Explicit list of all flags that indicate build-related work
    # When adding new maintenance modes, ADD THEM HERE
    BUILD_FLAGS = (
        "rebuild",
        "update",
        "build_only",
        "consume_only",
        "init_indices_only",
        "embed_producer",
    )

    # Check if ANY build mode explicitly requested
    explicit_build_requested = any(getattr(args, flag, False) for flag in BUILD_FLAGS)

    if not explicit_build_requested:
        # Query-only run: skip heavy deps if store is already complete
        if _vector_store_ready():
            return  # fast path for queries - no heavy deps needed
        # Store incomplete but no explicit build mode → fall through to load deps
        # and attempt to detect if we need to build (backward compat for bare runs)

    # ═══════════════════════════════════════════════════════════════════════════
    # HEAVY DEPS: only loaded if we actually have build work to do
    # ═══════════════════════════════════════════════════════════════════════════
    d = deps()  # loads torch, transformers, lxml, etc.
    _require_faiss("building/updating indices")
    from litkit.build import (
        BuildConfig,
    )
    from litkit.build import (
        init_empty_indices as build_init_empty_indices,
    )
    from litkit.build import (
        load_or_create_chunk_index as build_load_or_create_chunk_index,
    )
    from litkit.build import (
        load_or_create_paper_index as build_load_or_create_paper_index,
    )
    from litkit.build import (
        process_tar_files as build_process_tar_files,
    )
    from litkit.build import (
        run_consume_only_mode as build_run_consume_only_mode,
    )
    from litkit.build import (
        train_ivfpq_index as build_train_ivfpq_index,
    )
    from litkit.index import faiss_save_force, kind_and_core

    # Validate build mode and shard count consistency BEFORE any work begins
    # Determine the build mode based on args
    is_multi_node = args.num_shards > 1 or args.embed_producer or args.consume_only
    build_mode = "multi" if is_multi_node else "single"
    seg_dir = args.embed_outdir or EMBED_SEGMENTS_DIR

    # Bootstrap doesn't assign archives to producers or change the shard count.
    if not args.init_indices_only and (
        d.seg_has_segment_files(seg_dir) or d.seg_read_build_meta(seg_dir) is not None
    ):
        d.seg_validate_shard_consistency(seg_dir, args.num_shards, current_mode=build_mode)

    # Write build metadata if this is a fresh start
    # For multi-node: producer 0 writes it; for single-node: the writer writes it
    if is_multi_node:
        if args.embed_producer and args.shard_id == 0:
            meta = d.seg_read_build_meta(seg_dir)
            if meta is None:
                manifest_path = str(args.tar_manifest) if args.tar_manifest else None
                d.seg_write_build_meta(seg_dir, args.num_shards, manifest_path, mode="multi")
    else:
        # Single-node mode: write metadata if fresh start
        if args.faiss_writer:
            meta = d.seg_read_build_meta(seg_dir)
            if meta is None and not args.init_indices_only:
                manifest_path = str(args.tar_manifest) if args.tar_manifest else None
                d.seg_write_build_meta(seg_dir, args.num_shards, manifest_path, mode="single")

    # A producer's done marker from an earlier run would tell the consumer that this
    # shard is finished while it is still running (#5).
    if args.embed_producer:
        d.SegProducerCoordinator(seg_dir, args.shard_id, args.num_shards).clear_stale_marker()

    # ═══════════════════════════════════════════════════════════════════════════
    # DATABASE CONCURRENCY CONTRACT
    # ═══════════════════════════════════════════════════════════════════════════
    #
    # SQLite concurrency model for litkit builds:
    #
    #   1. PRODUCERS (--embed-producer): Each gets its own shard-specific DB file.
    #      No external locking needed; SQLite handles single-writer internally.
    #
    #   2. CONSUMER/WRITER (--faiss-writer): Uses the main DB exclusively.
    #      Pure-DB writes (INSERT, UPDATE) rely on SQLite busy_timeout.
    #      Cross-resource ops (DB + FAISS) use FileLock(DB_LOCK) + FileLock(FAISS_LOCK).
    #
    #   3. QUERIES (search path): Read-only; no locking required.
    #
    # ⚠️  DO NOT run multiple --faiss-writer processes against the same DB!
    #     SQLite handles concurrent readers, but concurrent writers to the same
    #     file WILL cause SQLITE_BUSY errors, especially on NFS/Lustre.
    #
    # See README.md "Concurrency Model" for the correct multi-node setup.
    # ═══════════════════════════════════════════════════════════════════════════

    # Use shard-specific DB for producers (lock-free parallel writes)
    if args.embed_producer and not args.faiss_writer:
        _eprint(f"[build] Producer mode: using shard-specific DB for shard {args.shard_id}")
        conn = d.db_init_shard_db(
            d.db_shard_db_path(SQLITE_DIR, args.shard_id),
            args.shard_id,
            args.sqlite_journal_mode,
            args.sqlite_busy_timeout_ms,
        )
    else:
        _eprint(f"[build] using DB at {DB_PATH}")
        conn = d.db_init_db(DB_PATH, args.sqlite_journal_mode, args.sqlite_busy_timeout_ms)
    cur = conn.cursor()

    if args.faiss_writer and (not args.rebuild or args.init_indices_only):
        _recover_writer_batch(conn)

    def _resolve_build_stage1_mode(*, persist: bool) -> str:
        requested = getattr(args, "stage1_mode", None)
        if args.rebuild and not args.init_indices_only:
            return requested or DEFAULT_STAGE1_MODE

        recorded = d.db_get_recorded_stage1_mode(conn)
        has_papers = conn.execute("SELECT 1 FROM papers LIMIT 1").fetchone() is not None
        existing_mode: str | None = recorded
        if existing_mode is None and has_papers:
            existing_mode = DEFAULT_STAGE1_MODE
        if existing_mode is None and args.embed_producer:
            main_path = Path(os.environ.get("LITKIT_MERGED_DB", SQLITE_DIR / "litkit.sqlite3"))
            if main_path.is_file():
                existing_mode = _read_workspace_stage1_mode(main_path)
                if existing_mode is None:
                    # Check if an older main DB already has papers without workspace_meta.
                    import sqlite3

                    from litkit.db.handoff import readable_database

                    with readable_database(main_path) as mdb:
                        try:
                            if mdb.execute("SELECT 1 FROM papers LIMIT 1").fetchone():
                                existing_mode = DEFAULT_STAGE1_MODE
                        except sqlite3.OperationalError as err:
                            if "no such table" not in str(err).lower():
                                raise

        if existing_mode is not None:
            if requested is not None and requested != existing_mode:
                conn.close()
                raise SystemExit(
                    f"[stage1] ERROR: workspace uses stage1_mode={existing_mode!r}; "
                    f"cannot switch to {requested!r} without --rebuild."
                )
            effective = existing_mode
        else:
            effective = requested or DEFAULT_STAGE1_MODE

        if persist and recorded != effective:
            d.db_set_stage1_mode(conn, effective)
            conn.commit()
        return effective

    if args.init_indices_only:
        stage1_mode = _resolve_build_stage1_mode(persist=True)
        checked_tables = (
            (("chunks", CHUNK_INDEX_PATH),)
            if stage1_mode == "none"
            else (("papers", PAPER_INDEX_PATH), ("chunks", CHUNK_INDEX_PATH))
        )
        for table, path in checked_tables:
            if (
                not path.exists()
                and conn.execute(f"SELECT 1 FROM {table} WHERE in_index=1 LIMIT 1").fetchone()
            ):
                conn.close()
                raise SystemExit(
                    f"[bootstrap] {path} is missing but SQLite records indexed {table}. "
                    "Restore the index or run a writer update with the original archives to recover its vectors."
                )
        # Build a minimal config for the module function
        cfg = BuildConfig(
            faiss_writer=args.faiss_writer,
            papers_index=args.papers_index,
            chunks_index=args.chunks_index,
            hnsw_m=args.hnsw_m,
            efconstruction=args.efconstruction,
            efsearch=args.efsearch,
            ivf_nlist=args.ivf_nlist,
            pq_m=args.pq_m,
            stage1_mode=stage1_mode,
            paper_index_path=PAPER_INDEX_PATH,
            chunk_index_path=CHUNK_INDEX_PATH,
            faiss_lock=FAISS_LOCK,
        )
        build_init_empty_indices(cfg, FileLock=FileLock)
        conn.close()
        return

    if args.consume_only:
        if not args.faiss_writer:
            raise ValueError("--consume-only requires --faiss-writer")

        requested = getattr(args, "stage1_mode", None)
        if requested is not None:
            recorded = d.db_get_recorded_stage1_mode(conn)
            has_papers = conn.execute("SELECT 1 FROM papers LIMIT 1").fetchone() is not None
            existing_mode = (
                recorded if recorded is not None else (DEFAULT_STAGE1_MODE if has_papers else None)
            )
            if existing_mode is not None and requested != existing_mode:
                conn.close()
                raise SystemExit(
                    f"[stage1] ERROR: workspace uses stage1_mode={existing_mode!r}; "
                    f"cannot consume with {requested!r}."
                )
            if recorded is None:
                d.db_set_stage1_mode(conn, requested)
                conn.commit()

        seg_dir = args.embed_outdir or EMBED_SEGMENTS_DIR
        completed = build_run_consume_only_mode(
            conn,
            seg_dir=seg_dir,
            num_shards=args.num_shards,
            paper_index_path=PAPER_INDEX_PATH,
            chunk_index_path=CHUNK_INDEX_PATH,
            faiss_lock_path=FAISS_LOCK,
            db_lock_path=DB_LOCK,
            FileLock=FileLock,
        )
        conn.close()
        if not completed:
            # Nothing was ingested; a zero exit would report the job as successful (#40).
            sys.exit(1)
        return  # Success - end consume-only mode

    stage1_mode = _resolve_build_stage1_mode(persist=not args.rebuild)

    # Embedders
    chunk_embedder, _chunk_cfg = d.make_chunk_embedder(
        devices=args.embed_devices,
        workers=args.embed_workers,
        force_devices=args.force_embed_devices,
    )
    if stage1_mode == "specter2":
        paper_embedder, _paper_cfg = d.make_paper_embedder()
    elif stage1_mode == "mpnet":
        paper_embedder = chunk_embedder
    else:
        paper_embedder = None

    paper_dim = (getattr(paper_embedder, "dim", None) or 768) if paper_embedder is not None else 768
    chunk_dim = chunk_embedder.dim

    # Prepare / open FAISS indices
    if args.rebuild:
        # Guard: --rebuild with unconsumed segments or active producers can corrupt data
        # This check is here (not in main()) because it requires heavy deps for segment functions
        if not getattr(args, "force_rebuild", False):
            seg_dir = args.embed_outdir or EMBED_SEGMENTS_DIR
            conflict_reasons = []

            # Check for unconsumed segment files
            if d.seg_has_segment_files(seg_dir):
                conflict_reasons.append(
                    f"Segment directory {seg_dir} contains unconsumed segment files"
                )

            from litkit.db.publication import unpublished_shards
            from litkit.db.sharding import list_shard_dbs

            pending = unpublished_shards(list_shard_dbs(SQLITE_DIR))
            if pending:
                names = ", ".join(shard.name for shard in pending)
                raise SystemExit(
                    f"[rebuild] BLOCKED: {names} has a committed batch awaiting publication. "
                    "Rerun the interrupted producer with its original workspace and segment directory, "
                    "then consume the completed shards before rebuilding."
                )

            # Check for producer completion markers (indicates multi-node run)
            # Use shard count from build_meta.json (if exists) to correctly interpret markers.
            meta = d.seg_read_build_meta(seg_dir)
            effective_num_shards = (
                meta.get("num_shards", args.num_shards) if meta else args.num_shards
            )

            coordinator = d.SegConsumerCoordinator(seg_dir, effective_num_shards)
            completed = coordinator.completed_shards()
            if completed:
                if len(completed) < effective_num_shards:
                    conflict_reasons.append(
                        f"Prior multi-node run (incomplete): {len(completed)}/{effective_num_shards} producer shards marked done"
                    )
                else:
                    conflict_reasons.append(
                        f"Prior multi-node run (not consumed): all {effective_num_shards} producer shards done"
                    )

            if conflict_reasons:
                reasons_str = "\n  • ".join(conflict_reasons)
                raise SystemExit(
                    f"[rebuild] BLOCKED: Unconsumed multi-node artifacts detected:\n  • {reasons_str}\n\n"
                    "A rebuild would discard these pending segments/markers.\n"
                    "Options:\n"
                    "  • First consume pending segments: --faiss-writer --consume-only\n"
                    f"  • Or clean up manually: rm -rf {seg_dir}/*\n"
                    "  • Or force (DATA LOSS WARNING): --force-rebuild"
                )

        # Confirm before destructive actions
        _confirm_rebuild(conn)
        _eprint(
            f"[rebuild] hard reset (stage1_mode={stage1_mode}): "
            "deleting FAISS indices, clearing DB tables, removing checkpoint"
        )
        # wipe tables (DELETE in transaction, VACUUM outside)
        from litkit.build.publication import reset_publication

        with conn:
            conn.execute("BEGIN")
            reset_publication(conn, SQLITE_DIR, seg_dir)
            for table in ("chunks", "papers", "files"):
                cur.execute(f"DELETE FROM {table}")
            d.db_set_stage1_mode(conn, stage1_mode)
            for path in (PAPER_INDEX_PATH, CHUNK_INDEX_PATH, CHUNK_TRAINED_FLAG, CKPT_PATH):
                path.unlink(missing_ok=True)

        # VACUUM must run outside any transaction (autocommit mode)
        # Without this, sqlite3.OperationalError: cannot VACUUM from within a transaction
        old_isolation = conn.isolation_level
        conn.isolation_level = None  # autocommit
        try:
            conn.execute("VACUUM")
        finally:
            conn.isolation_level = old_isolation  # restore
        _eprint("[rebuild] done")

    # ═══════════════════════════════════════════════════════════════════════════
    # FAISS INDEX LOADING: Skip for producers (they write segments, not FAISS)
    # ═══════════════════════════════════════════════════════════════════════════
    # Producers have LITKIT_WORKSPACE set to local SSD (/local_stage), so
    # PAPER_INDEX_PATH and CHUNK_INDEX_PATH point to /local_stage/indices/*.
    # But bootstrap created indices on NFS at /workspace/indices/.
    # Producers don't need indices at all - they only write embedding segments.
    # ═══════════════════════════════════════════════════════════════════════════
    if args.embed_producer:
        paper_index = None
        chunk_index = None
        needs_training = False
    else:
        # PAPER index (load existing or create new; skipped when stage1_mode='none')
        if stage1_mode == "none":
            paper_index = None
        else:
            paper_index = build_load_or_create_paper_index(
                paper_index_path=PAPER_INDEX_PATH,
                faiss_lock_path=FAISS_LOCK,
                db_lock_path=DB_LOCK,
                FileLock=FileLock,
                paper_dim=paper_dim,
                papers_index=args.papers_index,
                hnsw_m=args.hnsw_m,
                efconstruction=args.efconstruction,
                efsearch=args.efsearch,
                is_faiss_writer=args.faiss_writer,
            )

        # CHUNK index - load existing or create new
        chunk_index, needs_training = build_load_or_create_chunk_index(
            chunk_index_path=CHUNK_INDEX_PATH,
            chunk_trained_flag=CHUNK_TRAINED_FLAG,
            faiss_lock_path=FAISS_LOCK,
            db_lock_path=DB_LOCK,
            FileLock=FileLock,
            chunk_dim=chunk_dim,
            chunks_index=args.chunks_index,
            ivf_nlist=args.ivf_nlist,
            pq_m=args.pq_m,
            is_faiss_writer=args.faiss_writer,
        )

    include_tables = bool(getattr(args, "include_tables", False))
    max_table_chars = int(getattr(args, "max_table_chars", MAX_TABLE_CHARS_DEFAULT))
    include_figures = bool(getattr(args, "include_figures", False))
    max_figure_chars = int(getattr(args, "max_figure_chars", MAX_FIGURE_CHARS_DEFAULT))

    # If IVF-PQ needs training, run training pass (one-time)
    if needs_training:
        if not args.faiss_writer:
            _eprint(
                "[train] ERROR: chunks index requires training; "
                "start a writer with --faiss-writer."
            )
            sys.exit(2)

        chunk_index = build_train_ivfpq_index(
            chunk_dim=chunk_dim,
            chunk_embedder=chunk_embedder,
            tar_dir=args.tar_dir,
            tar_manifest=args.tar_manifest,
            ivf_nlist=args.ivf_nlist,
            pq_m=args.pq_m,
            nprobe=args.nprobe,
            ivf_nlist_forced=getattr(args, "_ivf_nlist_forced", False),
            chunk_target_chars=int(getattr(args, "chunk_target_chars", CHUNK_TARGET_CHARS)),
            chunk_min_chars=int(getattr(args, "chunk_min_chars", BODY_MIN_CHARS)),
            chunk_overlap=int(getattr(args, "chunk_overlap", CHUNK_OVERLAP_CHARS)),
            include_tables=include_tables,
            max_table_chars=max_table_chars,
            include_figures=include_figures,
            max_figure_chars=max_figure_chars,
            chunk_embed_bs=args.chunk_embed_bs,
            train_samples=TRAIN_CHUNK_SAMPLES,
            batch_train_flush=BATCH_TRAIN_FLUSH,
            chunk_index_path=CHUNK_INDEX_PATH,
            chunk_trained_flag=CHUNK_TRAINED_FLAG,
            faiss_lock_path=FAISS_LOCK,
            db_lock_path=DB_LOCK,
            FileLock=FileLock,
            is_faiss_writer=args.faiss_writer,
        )

    # ----- TAR SHARD PATH (NO EXTRACTION) -----
    # NOTE: We materialize the tar_paths iterator into a list here for two reasons:
    # 1. Progress reporting needs len(tar_paths) for "N of M tars processed"
    # 2. Checkpoint resume logic benefits from knowing total shard count
    #
    # Memory impact is negligible: even 10,000 Path objects ≈ 2MB, compared to
    # FAISS indices (1-10GB), embedding batches (100-500MB), SQLite (10-50MB).
    # PMC-OA corpus has ~600-2000 shard files, so ~200-400KB total.
    tar_paths = list(
        d.shard_filter(
            d.iter_tar_paths(args.tar_dir, args.tar_manifest), args.shard_id, args.num_shards
        )
    )

    _eprint(f"[scan] found {len(tar_paths)} tar shards in shard {args.shard_id}/{args.num_shards}")

    # NOTE: The global --rebuild handling already reset DB/indices/checkpoint
    # near the start of build_or_update_indices(). No extra resets here.

    # Use per-shard checkpoint for producers (multi-process safe)
    # Single-node and consumer use shared checkpoint (backward compatible)
    ckpt_shard_id = args.shard_id if args.embed_producer else None

    # Process all tar files using the extracted module function
    active_paper_seg_writer = None if stage1_mode == "none" else paper_seg_writer
    paper_index, chunk_index, papers_added_total, chunks_added_total = build_process_tar_files(
        tar_paths=tar_paths,
        conn=conn,
        paper_embedder=paper_embedder,
        chunk_embedder=chunk_embedder,
        paper_index=paper_index,
        chunk_index=chunk_index,
        paper_seg_writer=active_paper_seg_writer,
        chunk_seg_writer=chunk_seg_writer,
        ckpt_path=CKPT_PATH,
        ckpt_lock=CKPT_LOCK,
        faiss_lock=FAISS_LOCK,
        db_lock=DB_LOCK,
        paper_index_path=PAPER_INDEX_PATH,
        chunk_index_path=CHUNK_INDEX_PATH,
        sqlite_dir=SQLITE_DIR,
        FileLock=FileLock,
        rebuild=args.rebuild,
        embed_producer=args.embed_producer,
        faiss_writer=args.faiss_writer,
        strict_ingest=getattr(args, "strict_ingest", False),
        paper_batch=PAPER_BATCH,
        chunk_batch=CHUNK_BATCH,
        ckpt_every=CKPT_EVERY,
        paper_embed_bs=args.paper_embed_bs,
        chunk_embed_bs=args.chunk_embed_bs,
        chunk_target_chars=int(getattr(args, "chunk_target_chars", CHUNK_TARGET_CHARS)),
        chunk_min_chars=int(getattr(args, "chunk_min_chars", BODY_MIN_CHARS)),
        chunk_overlap=int(getattr(args, "chunk_overlap", CHUNK_OVERLAP_CHARS)),
        ckpt_shard_id=ckpt_shard_id,
        publication_manifest=getattr(args, "publication_manifest", None),
        _producer_locked=args.embed_producer,
        parse_workers=args.parse_workers,
        include_tables=include_tables,
        max_table_chars=max_table_chars,
        include_figures=include_figures,
        max_figure_chars=max_figure_chars,
    )

    # Final commit + ensure on-disk indices are current *before* sanity
    conn.commit()

    # Write completion marker for producer
    if args.embed_producer:
        seg_dir = args.embed_outdir or EMBED_SEGMENTS_DIR
        producer_coordinator = d.SegProducerCoordinator(seg_dir, args.shard_id, args.num_shards)
        producer_coordinator.mark_complete()
        _eprint(f"[producer] Shard {args.shard_id}/{args.num_shards} marked complete")

    if args.faiss_writer and not args.consume_only:
        seg_dir = args.embed_outdir or EMBED_SEGMENTS_DIR
        segment_errors = []

        if args.consume_segments and seg_dir and Path(seg_dir).exists():
            # Ingest segments - functions handle IDMap2 wrapping and return the (possibly wrapped) index
            if stage1_mode == "none" or paper_index is None:
                p_added = 0
            else:
                paper_index, p_added = d.seg_ingest_paper_segments(
                    conn,
                    paper_index,
                    seg_dir,
                    FAISS_LOCK,
                    PAPER_INDEX_PATH,
                    DB_LOCK,
                    FileLock=FileLock,
                    errors=segment_errors,
                )
            chunk_index, c_added = d.seg_ingest_chunk_segments(
                conn,
                chunk_index,
                seg_dir,
                FAISS_LOCK,
                CHUNK_INDEX_PATH,
                DB_LOCK,
                FileLock=FileLock,
                errors=segment_errors,
            )
            if c_added or p_added:
                _eprint(
                    f"[segments] ingested {p_added} paper vectors and {c_added} chunk vectors from segments"
                )

        # ═══════════════════════════════════════════════════════════════════════════
        # SAFETY INVARIANT: reconcile+backfill runs on EVERY faiss_writer startup
        # ═══════════════════════════════════════════════════════════════════════════
        # This is the critical repair step that makes os._exit(1) in signal handlers
        # safe (see _create_writer_guard_or_exit). No matter how the previous run
        # terminated (normal exit, SIGINT, SIGTERM, crash, OOM kill), this sequence:
        #
        #   1. reconcile_sqlite_flags_with_faiss() - finds rows with in_index=1 that
        #      are NOT in FAISS (e.g., DB committed but FAISS not saved before kill)
        #      and resets their flags to in_index=0
        #
        #   2. backfill_unindexed_vectors() - re-embeds and re-adds any rows with
        #      in_index=0 to FAISS, then marks them in_index=1
        #
        # guarantees the vector store is consistent before any new work begins.
        #
        # This runs in ALL relevant modes:
        #   - --faiss-writer (normal build): here
        #   - --reconcile-only: explicitly runs reconcile+backfill, then exits
        #   - --consume-only: calls run_consume_only_mode() which has its own guards
        #
        # Producers (--embed-producer) don't touch FAISS, so no reconcile needed.
        # ═══════════════════════════════════════════════════════════════════════════

        # Reset any rows marked in_index=1 that are missing from FAISS
        p_reset, c_reset = reconcile_sqlite_flags_with_faiss(conn, paper_index, chunk_index)
        if p_reset or c_reset:
            _eprint(
                f"[reconcile] reset flags for missing vectors — papers={p_reset} chunks={c_reset}"
            )

        backfill_unindexed_vectors(
            conn,
            paper_embedder,
            chunk_embedder,
            paper_index,
            chunk_index,
            paper_bs=args.paper_embed_bs,
            chunk_bs=args.chunk_embed_bs,
        )

        # Respect lock order while forcing saves and flushing marks
        with FileLock(FAISS_LOCK):
            if paper_index is not None:
                faiss_save_force(paper_index, PAPER_INDEX_PATH)
            faiss_save_force(chunk_index, CHUNK_INDEX_PATH)
        with FileLock(DB_LOCK):
            d.db_flush_pending_marks(conn.cursor())
            conn.commit()

        if segment_errors:
            conn.close()
            raise RuntimeError(
                "Segment ingestion stopped before completion. " + " / ".join(segment_errors)
            )

        if paper_index is not None:
            try:
                k, _ = kind_and_core(paper_index)
                if k == "hnsw":
                    _eprint(
                        f"[done] HNSW (papers): build complete — ntotal={int(getattr(paper_index, 'ntotal', 0) or 0)}"
                    )
            except Exception:
                pass

        if not args.quiet:
            _eprint("\n=== SUMMARY ================================================")
        _post_build_sanity_check(conn, args)
        if not args.quiet:
            _eprint("=================================================================")
    else:
        # Skip sanity check for producers - they don't have FAISS indices locally
        # (LITKIT_WORKSPACE=/local_stage but indices are on NFS at /workspace)
        if not args.embed_producer:
            if not args.quiet:
                _eprint("\n=== SUMMARY ================================================")
            _post_build_sanity_check(conn, args)
            if not args.quiet:
                _eprint("=================================================================")

    _eprint(
        f"[done] indexed {papers_added_total} papers and {chunks_added_total} chunks (this run)"
    )
    conn.close()
    return


# -------------------- Retrieval helpers --------------------


def reconcile_sqlite_flags_with_faiss(conn, paper_index, chunk_index) -> tuple[int, int]:
    """Thin wrapper: delegates to litkit.build.backfill."""
    _load_heavy_deps()  # litkit.build pulls in faiss/numpy
    from litkit.build import reconcile_sqlite_flags_with_faiss as build_reconcile_sqlite_flags

    return build_reconcile_sqlite_flags(conn, paper_index, chunk_index)


def shortlist_papers(
    question: str,
    k: int,
    efsearch: int = 128,
    *,
    embedder: "Embedder | None" = None,
) -> list[int]:
    """Thin wrapper: delegates to litkit.retrieval.shortlist_papers."""
    _require_faiss("retrieval")  # fail fast if FAISS missing (even if called directly)
    d = deps()  # ensures loaded + returns namespace (consistent pattern)
    from litkit.index import faiss_load_cached, faiss_present_ids
    from litkit.retrieval import shortlist_papers as retrieval_shortlist_papers

    get_runtime()
    if k <= 0:
        return []
    stage1_mode = _read_workspace_stage1_mode(DB_PATH) or DEFAULT_STAGE1_MODE
    if stage1_mode == "none":
        return []
    enc = embedder
    if enc is None:
        index = faiss_load_cached(PAPER_INDEX_PATH)
        ntotal = int(getattr(index, "ntotal", 0) or 0)
        if ntotal > k or (ntotal > 0 and faiss_present_ids(index) is None):
            if stage1_mode == "mpnet":
                enc = d.make_chunk_embedder()[0]
            else:
                enc = d.make_paper_embedder()[0]
    return retrieval_shortlist_papers(
        question,
        k,
        paper_index_path=PAPER_INDEX_PATH,
        embedder=enc,
        efsearch=efsearch,
    )


def search_chunks_constrained(
    question: str,
    candidate_papers: list[int],
    k: int,
    overshoot: int = 20,
    nprobe: int | None = None,
    min_chunks_per_paper: float | None = None,
    lexical_cap: int | None = None,
    lexical_limit: int = 200,
    allow_global_lexical: bool | None = None,
    embedder: "Embedder | None" = None,
    per_paper_cap: int = 0,
) -> tuple[list[int], dict[str, int]]:
    """Thin wrapper: delegates to litkit.retrieval.search_chunks_constrained."""
    _require_faiss("retrieval")  # fail fast if FAISS missing (even if called directly)
    d = deps()  # ensures loaded + returns namespace (consistent pattern)
    from litkit.retrieval import search_chunks_constrained as retrieval_search_chunks_constrained

    get_runtime()
    enc = embedder or d.make_chunk_embedder()[0]
    return retrieval_search_chunks_constrained(
        question=question,
        candidate_papers=candidate_papers,
        k=k,
        chunk_index_path=CHUNK_INDEX_PATH,
        db_path=DB_PATH,
        embedder=enc,
        connect_db=d.db_connect_db,
        load_temp_candidates=d.db_load_temp_candidates,
        chunk_ids_to_paper_ids=d.db_chunk_ids_to_paper_ids,
        overshoot=overshoot,
        nprobe=nprobe,
        min_chunks_per_paper=min_chunks_per_paper,
        lexical_cap=lexical_cap,
        lexical_limit=lexical_limit,
        allow_global_lexical=allow_global_lexical,
        per_paper_cap=per_paper_cap,
    )


def get_chunks(conn, ids: list[int]) -> list[dict[str, Any]]:
    """Thin wrapper: delegates to litkit.retrieval.get_chunks."""
    _load_heavy_deps()  # litkit.retrieval pulls in faiss/numpy
    from litkit.retrieval import get_chunks as retrieval_get_chunks

    return retrieval_get_chunks(conn, ids)


# -------------------- Main --------------------
def main():
    """CLI entry point."""
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    # Windows pipes default to the ANSI code page, which can lose scientific text.
    if (
        os.name == "nt"
        and sys.stdout is not None
        and sys.stdout is sys.__stdout__
        and not sys.stdout.isatty()
        and not os.environ.get("PYTHONIOENCODING")
    ):
        sys.stdout.reconfigure(encoding="utf-8", errors=sys.stdout.errors)

    if sys.argv[1:2] and sys.argv[1] in {
        "export-vectors",
        "rebuild-from-vectors",
        "search-vectors",
    }:
        from litkit.portable.cli import main as portable_main

        portable_main(sys.argv[1:])
        return

    if sys.argv[1:2] == ["build-fts"]:
        import sqlite3
        from contextlib import closing

        from litkit.config.paths import WorkspacePaths
        from litkit.retrieval.progressive import build_chunks_fts

        parser = argparse.ArgumentParser(
            prog="litkit build-fts", description="Index passage text for exact search"
        )
        parser.add_argument(
            "--workspace", type=Path, help="Workspace containing sqlite/ and indices/"
        )
        paths = WorkspacePaths.from_env_or_default(
            workspace_override=parser.parse_args(sys.argv[2:]).workspace
        )
        if not paths.db_path.is_file():
            parser.error(f"Workspace database missing: {paths.db_path}")
        with closing(
            sqlite3.connect(paths.db_path.as_uri() + "?mode=rw", uri=True, timeout=120)
        ) as conn:
            try:
                # Ingest acquires its advisory lock after writing SQLite. Wait
                # for SQLite alone here so a publishing writer can finish.
                conn.execute("BEGIN IMMEDIATE")
                count = build_chunks_fts(conn)
                conn.commit()
            except sqlite3.Error as error:
                parser.exit(1, f"Could not build passage index: {error}\n")
        print(f"Indexed {count} passages for exact search.")
        return

    # Dispatch progressive retrieval subcommands before loading heavy dependencies.
    _progressive_cmds = frozenset(
        {
            "search-papers",
            "search-passages",
            "retrieve",
            "chunk-context",
            "context",
            "get-paper",
            "paper",
        }
    )
    if len(sys.argv) > 1 and sys.argv[1] in _progressive_cmds:
        from litkit.retrieval.cli_commands import maybe_dispatch_progressive_cli

        sub_rc = maybe_dispatch_progressive_cli(sys.argv[1:])
        if sub_rc is not None:
            if sub_rc != 0:
                sys.exit(sub_rc)
            return

    # NOTE: get_runtime() is called AFTER --offline handling so that HF_HUB_OFFLINE
    # is set before setup_environment() runs. See below after parse_args().

    # declare BEFORE any references to these names in this function (to satisfy Python rule)
    global PAPER_BATCH, CHUNK_BATCH, CKPT_EVERY
    global DEFAULT_BUSY_TIMEOUT_MS
    global paper_seg_writer, chunk_seg_writer

    ap = argparse.ArgumentParser(
        description="An air-gapped HPC two-stage RAG pipeline for the PMC-OA corpus",
        epilog=(
            "  litkit export-vectors DIR   Export vectors and a text-free passage mapping\n"
            "  litkit rebuild-from-vectors Restore a workspace from a vector release\n"
            "  litkit search-vectors       Fetch verified passages from a vector release\n"
            "  litkit build-fts [--workspace DIR]  Index passage text for exact search\n"
            "Progressive retrieval subcommands (all support --json, --limit, --max-chars):\n"
            "  litkit search-papers [query]   Stage-1 / metadata search with filters\n"
            "  litkit search-passages <query> Hybrid, semantic, or exact lexical/FTS5 search\n"
            "  litkit chunk-context <id> <ord> Neighboring chunks [ord - window .. ord + window]\n"
            "  litkit get-paper <identifier>  Full metadata, abstract, and ordered sections/chunks"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    ap.add_argument(
        "--quiet",
        action="store_true",
        help="Squelch startup banners and section headers for batch logs. "
        "Tip: set LITKIT_QUIET=1 to also silence earliest pre-arg prints.",
    )

    # Allow fractional threshold and honor env if provided
    min_cpp_env = os.environ.get("LITKIT_MIN_CHUNKS_PER_PAPER")
    try:
        MIN_CPP_DEFAULT = float(min_cpp_env) if min_cpp_env is not None else 2.0
    except ValueError:
        MIN_CPP_DEFAULT = 2.0
        # logging deferred to main(); use stderr for early warnings
        sys.stderr.write(
            f"[args] WARNING: Ignoring invalid LITKIT_MIN_CHUNKS_PER_PAPER={min_cpp_env!r}; using 2.0\n"
        )
    ap.add_argument(
        "--min-chunks-per-paper",
        type=float,
        default=MIN_CPP_DEFAULT,
        help="If the Stage-1 shortlist is too sparse (avg chunks/paper below this), "
        "Stage-2 falls back to global chunk search. Default: env LITKIT_MIN_CHUNKS_PER_PAPER or 2.",
    )

    ap.add_argument(
        "--version",
        action="version",
        version=_version_banner(),
        help="Print version and exit",
    )

    ap.add_argument("question", nargs="?", help='Question to ask, e.g. "What is HIV?"')
    ap.add_argument(
        "--question-file",
        type=Path,
        help="Read the question from a text file; use '-' to read from stdin.",
    )

    ap.add_argument(
        "--hnsw-recall",
        choices=["normal", "high"],
        default="normal",
        help="Preset to bump HNSW recall: 'high' sets M=48, efConstruction=300, efSearch=256.",
    )

    ap.add_argument(
        "--chunk-target-chars",
        type=int,
        default=CHUNK_TARGET_CHARS,
        help="Approx target characters per chunk (default 1200).",
    )
    ap.add_argument(
        "--chunk-min-chars",
        type=int,
        default=BODY_MIN_CHARS,
        help="Minimum characters per chunk (default 300).",
    )
    ap.add_argument(
        "--chunk-overlap",
        type=int,
        default=CHUNK_OVERLAP_CHARS,
        help="Character overlap between consecutive chunks (default 200).",
    )
    include_tables_env = os.environ.get("LITKIT_INCLUDE_TABLES", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    ap.add_argument(
        "--publication-manifest",
        type=Path,
        help="text-fetch .text-fetch/workspace.json for the input archives",
    )
    ap.add_argument(
        "--include-tables",
        action=argparse.BooleanOptionalAction,
        default=include_tables_env,
        help="Linearize JATS <table-wrap> elements into indexable chunks (default: off to "
        "protect PMC OA cluster memory/build budgets; also respects LITKIT_INCLUDE_TABLES=1).",
    )
    max_table_env = os.environ.get("LITKIT_MAX_TABLE_CHARS")
    try:
        max_table_default = (
            int(max_table_env) if max_table_env is not None else MAX_TABLE_CHARS_DEFAULT
        )
    except ValueError:
        max_table_default = MAX_TABLE_CHARS_DEFAULT
        sys.stderr.write(
            f"[args] WARNING: Ignoring invalid LITKIT_MAX_TABLE_CHARS={max_table_env!r}; "
            f"using {MAX_TABLE_CHARS_DEFAULT}\n"
        )
    ap.add_argument(
        "--max-table-chars",
        type=int,
        default=max_table_default,
        help=f"Maximum characters emitted per <table-wrap> when --include-tables is enabled "
        f"(default {MAX_TABLE_CHARS_DEFAULT}).",
    )

    ap.add_argument(
        "--include-figures",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("LITKIT_INCLUDE_FIGURES", "0").strip().lower()
        in ("1", "true", "yes"),
        help="Index each JATS figure label and caption as a separate passage "
        "(default off, or set LITKIT_INCLUDE_FIGURES=1).",
    )
    ap.add_argument(
        "--max-figure-chars",
        type=int,
        default=os.environ.get("LITKIT_MAX_FIGURE_CHARS", MAX_FIGURE_CHARS_DEFAULT),
        help=f"Maximum characters per figure including its label (default {MAX_FIGURE_CHARS_DEFAULT}).",
    )

    ap.add_argument(
        "--max-out-tokens",
        type=int,
        default=None,
        help="Cap on LLM output tokens. If omitted, defaults to 3000.",
    )

    ap.add_argument(
        "--per-paper-cap",
        type=int,
        default=3,
        help="Max number of chunks per paper in the final context (default: 3)",
    )

    ap.add_argument(
        "--reconcile-only",
        action="store_true",
        help="Do not scan corpus; only reconcile SQLite in_index flags with FAISS and backfill any missing vectors.",
    )

    ap.add_argument(
        "--lexical-cap",
        type=int,
        default=None,
        help="Max lexical-boost items to interleave into top-k (default = max(5, k//3)).",
    )
    ap.add_argument(
        "--allow-global-lexical",
        action="store_true",
        default=None,
        help="Allow lexical boost without a candidate-paper filter (also respects LITKIT_ALLOW_GLOBAL_LEXICAL=1).",
    )
    ap.add_argument(
        "--lexical-limit",
        type=int,
        default=200,
        help="SQL LIMIT for lexical candidate scan (default 200).",
    )

    # stream NXMLs from tar shards (without extraction)
    ap.add_argument(
        "--tar-dir",
        type=Path,
        default=None,
        help="Directory containing tar shards; streamed without extracting. ",
    )
    ap.add_argument(
        "--tar-manifest",
        type=Path,
        default=None,
        help="Optional newline file of absolute tar paths (one per line). Overrides --tar-dir.",
    )

    # run fully offline for HuggingFace (sets HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 for this process)
    ap.add_argument(
        "--offline",
        action="store_true",
        help="Run in offline mode for HuggingFace (no network); equivalent to HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1.",
    )

    # control SQLite journal mode explicitly (TRUNCATE is best on Lustre/NFS)
    ap.add_argument(
        "--sqlite-journal-mode",
        choices=["TRUNCATE", "WAL"],
        default="TRUNCATE",
        help="SQLite journal mode; TRUNCATE recommended for shared filesystems.",
    )

    ap.add_argument(
        "--sqlite-busy-timeout-ms",
        type=int,
        default=DEFAULT_BUSY_TIMEOUT_MS,
        help="SQLite busy timeout in milliseconds (both Python connect() and PRAGMA busy_timeout). "
        "Use higher values (e.g., 120000–300000) on NFS/Lustre with shared writers.",
    )

    ap.add_argument(
        "--build-only", action="store_true", help="Only (re)build indexes; do not run a query"
    )
    ap.add_argument(
        "--init-indices-only",
        action="store_true",
        help="Create missing FAISS indices and exit immediately (for multi-node bootstrap). "
        "Requires --faiss-writer. Does not process any documents.",
    )
    ap.add_argument("--update", action="store_true", help="Append-only update (skip seen files)")
    ap.add_argument(
        "--rebuild",
        action="store_true",
        help="Wipe DB & indices; full rebuild (asks for confirmation in TTY)",
    )
    ap.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Force --rebuild even if unconsumed segments or active producers exist. "
        "WARNING: This can cause data corruption if producers are still active.",
    )
    # NOTE: --yes only takes effect AFTER parse_args() returns. If you ever add
    # pre-parse prompts (before argparse runs), check "-y" in sys.argv directly
    # instead of relying on os.environ["LITKIT_ASSUME_YES"].
    ap.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip confirmation prompts (for automation). Equivalent to LITKIT_ASSUME_YES=1.",
    )
    ap.add_argument(
        "--strict-ingest",
        action="store_true",
        help=(
            "Fail fast on ingest errors instead of mark-and-skip (default: skip failed members "
            "and continue, unless SQLite rolled back the batch, e.g. when the disk is full)"
        ),
    )

    # index types / params
    ap.add_argument("--papers-index", choices=["hnsw", "flat"], default="hnsw")
    ap.add_argument("--hnsw-m", type=int, default=32)
    ap.add_argument("--efsearch", type=int, default=128)
    ap.add_argument(
        "--efconstruction",
        type=int,
        default=200,
        help="HNSW build-time efConstruction (higher improves recall at build time)",
    )

    ap.add_argument("--chunks-index", choices=["ivfpq", "flat"], default="ivfpq")
    ap.add_argument("--ivf-nlist", type=int, default=16384)
    ap.add_argument("--pq-m", type=int, default=64)
    ap.add_argument(
        "--nprobe",
        type=int,
        default=None,  # None means: auto = ~sqrt(nlist) at search-time
        help="IVF probe count. If omitted, set dynamically to ~sqrt(nlist) (clamped to [8,512]).",
    )

    # batching / limits
    ap.add_argument("--paper-batch", type=int, default=PAPER_BATCH)
    ap.add_argument("--chunk-batch", type=int, default=CHUNK_BATCH)
    ap.add_argument(
        "--ckpt-every", type=int, default=CKPT_EVERY, help="Checkpoint scan progress every N files"
    )

    ap.add_argument(
        "--force-embed-devices",
        action="store_true",
        help="Allow loose device tokens (e.g., 'cuda:1'); otherwise invalid tokens error out.",
    )

    # retrieval sizes
    ap.add_argument(
        "--stage1-mode",
        choices=list(STAGE1_MODES),
        default=None,
        help="Workspace Stage-1 paper shortlisting mode: 'specter2' (default for academic corpora), "
        "'mpnet' (general-domain embedder for policy/non-academic collections), or 'none' "
        "(skip paper index and search chunks directly). Stored in workspace metadata on build "
        "and inherited automatically on --update and queries.",
    )
    ap.add_argument(
        "--top-papers",
        type=int,
        default=None,  # adaptive if not provided
        help=f"Stage-1 shortlist size (papers). Default {TOP_PAPERS_DEFAULT} if omitted.",
    )
    ap.add_argument(
        "--top-chunks",
        type=int,
        default=TOP_CHUNKS_DEFAULT,
        help=f"Stage-2 final chunk count passed to LLM (default {TOP_CHUNKS_DEFAULT}).",
    )
    ap.add_argument(
        "--overshoot",
        type=int,
        default=OVERSHOOT_DEFAULT,
        help=f"Stage-2 ANN overshoot multiplier before filtering by candidate papers (default {OVERSHOOT_DEFAULT}).",
    )

    # shard fanout (for builders/readers)
    ap.add_argument("--shard-id", type=int, default=0, help="This process' shard id (0-indexed).")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of shards.")

    # writer / producer role
    ap.add_argument(
        "--faiss-writer",
        action="store_true",
        help="This process is allowed to mutate and save FAISS indices. "
        "NOTE: Writer sessions use hard-exit (os._exit) on SIGINT/SIGTERM to avoid "
        "deadlocks; partial state is repaired by reconcile+backfill on next startup.",
    )
    ap.add_argument(
        "--embed-producer",
        action="store_true",
        help="Producer mode: embed chunks to on-disk segments instead of mutating FAISS.",
    )
    ap.add_argument(
        "--consume-segments",
        action="store_true",
        help="Writer: also consume any pending segment files at the end of a build.",
    )
    ap.add_argument(
        "--consume-only",
        action="store_true",
        help="Consumer-only mode: skip tar scanning and embedding, only ingest segments in a polling loop. "
        "Requires --faiss-writer. Typically used on a dedicated consumer node in multi-node setups.",
    )
    ap.add_argument(
        "--embed-outdir",
        type=Path,
        default=None,
        help="Directory for chunk embedding segments (producer output / writer input). "
        "Defaults to WORKSPACE/emb_segments if omitted.",
    )

    # embedder knobs
    ap.add_argument(
        "--embed-devices",
        type=str,
        default="auto",
        help='Devices for SBERT (e.g. "auto", "cpu", "mps", "cuda:0,cuda:1").',
    )
    ap.add_argument(
        "--embed-workers",
        type=int,
        default=1,
        help="Number of worker processes for multi-GPU SBERT (one typically per CUDA device).",
    )
    ap.add_argument(
        "--paper-embed-bs", type=int, default=16, help="Batch size for SPECTER2 (papers)."
    )
    ap.add_argument("--chunk-embed-bs", type=int, default=64, help="Batch size for SBERT (chunks).")
    ap.add_argument(
        "--parse-workers",
        type=int,
        default=8,
        help="Number of parallel XML parsing workers (default: 8). "
        "Higher values improve tar scanning throughput on multi-core systems.",
    )

    # LLM options
    ap.add_argument(
        "--llm-model",
        type=str,
        default=DEFAULT_LLM_MODEL,
        help=f"LLM to use (default {DEFAULT_LLM_MODEL}).",
    )
    ap.add_argument(
        "--openai-base-url", type=str, default=None, help="Override OpenAI-compatible base URL."
    )
    ap.add_argument(
        "--openai-api-key",
        type=str,
        default=None,
        help="Override OpenAI API key (or local endpoint token).",
    )
    ap.add_argument(
        "--no-llm",
        action="store_true",
        help="Run retrieval only and print selected context; do not call an LLM.",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output on stdout for retrieval-only queries (implies --no-llm when querying).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of passages to return (overrides --top-chunks when set).",
    )
    ap.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Maximum total text characters in the returned retrieval payload.",
    )

    # ═══════════════════════════════════════════════════════════════════════════
    # INVARIANT: parse_args() MUST come before _load_heavy_deps()
    # ═══════════════════════════════════════════════════════════════════════════
    # argparse automatically exits on --version, -h, --help BEFORE returning.
    # This guarantees fast --help/--version even if heavy dependencies (faiss,
    # torch, transformers) are missing or broken.
    #
    # DO NOT move _load_heavy_deps() or any heavy import above this line.
    # ═══════════════════════════════════════════════════════════════════════════
    args = ap.parse_args()

    if args.max_table_chars <= 0:
        sys.exit("[args] ERROR: --max-table-chars must be a positive integer.")
    if args.max_figure_chars <= 0:
        sys.exit("[args] ERROR: --max-figure-chars must be a positive integer.")
    if args.limit is not None and args.limit < 0:
        if args.json:
            from litkit.retrieval.cli_commands import emit_cli_error

            emit_cli_error("invalid_argument", "--limit must be >= 0.", as_json=True)
        sys.exit("[args] ERROR: --limit must be >= 0.")
    if args.max_chars is not None and args.max_chars <= 0:
        if args.json:
            from litkit.retrieval.cli_commands import emit_cli_error

            emit_cli_error(
                "invalid_argument", "--max-chars must be a positive integer.", as_json=True
            )
        sys.exit("[args] ERROR: --max-chars must be a positive integer.")
    if args.json:
        args.quiet = True
        args.no_llm = True

    # ivf_nlist_forced = "--ivf-nlist" in sys.argv
    seen_flags = {s.split("=", 1)[0] for s in sys.argv}
    args._ivf_nlist_forced = "--ivf-nlist" in seen_flags

    # Honor --offline FIRST (before any heavy imports that touch transformers/HF)
    # Transformers checks HF_HUB_OFFLINE at import time, so this MUST come before _load_heavy_deps()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # ═══════════════════════════════════════════════════════════════════════════
    # DEFERRED HEAVY IMPORTS: _load_heavy_deps() is NOT called here!
    # ═══════════════════════════════════════════════════════════════════════════
    # Heavy dependencies (faiss, torch, transformers) are loaded ONLY when needed:
    # - build_or_update_indices() calls _load_heavy_deps() internally
    # - --reconcile-only calls _require_faiss() which loads deps
    # - Retrieval pipeline calls _require_faiss() which loads deps
    #
    # This ensures fast exits for validation errors (missing tar shards, flag
    # conflicts, etc.) without paying the 2-5 second import penalty.
    # ═══════════════════════════════════════════════════════════════════════════

    # Trigger lazy runtime initialization - populates path globals like WORKSPACE, DB_PATH, etc.
    # This must happen before any code that uses path globals (e.g., _vector_store_exists).
    get_runtime()

    # Do we have a vector store?
    def _vector_store_exists() -> bool:
        """Return True if all required store files exist for the workspace's Stage-1 mode."""
        try:
            return _vector_store_ready()
        except OSError as e:
            # Permission denied, path too long, etc. - fail fast with clear message
            _eprint(
                f"[error] cannot access vector store paths: {e.__class__.__name__}: {e}\n"
                f"  DB_PATH: {DB_PATH}\n"
                f"  PAPER_INDEX_PATH: {PAPER_INDEX_PATH}\n"
                f"  CHUNK_INDEX_PATH: {CHUNK_INDEX_PATH}"
            )
            raise SystemExit(2) from e

    # Early guard for --consume-only with missing indices
    if args.consume_only and not _vector_store_exists():
        raise SystemExit(
            "[consumer] FAISS indices/DB not found. Run an initial build "
            "or --init-indices-only first before using --consume-only."
        )

    # Make all later db_connect_db() calls honor the user's timeout setting
    # by setting the env var that litkit.db.connection reads.
    #
    # NOTE: This works because litkit.db.connection reads the env var at CALL TIME
    # (via _get_busy_timeout() inside connect_db()), not at import time. Importing
    # the module just loads function definitions; the env var isn't read until
    # connect_db() is actually invoked. Safe to set here after parse_args().
    os.environ["LITKIT_SQLITE_BUSY_TIMEOUT_MS"] = str(args.sqlite_busy_timeout_ms)

    # Do we need tar shards?
    # Note: --consume-only doesn't need corpus (it only ingests pre-computed segments)
    # Note: --reconcile-only doesn't need corpus (it only fixes in_index flags)
    # Note: --faiss-writer is a role flag (may mutate indices), not "must scan tars"
    needs_corpus = (
        not args.consume_only
        and not args.reconcile_only
        and (
            args.rebuild
            or args.update
            or args.build_only
            or args.embed_producer
            or (not _vector_store_exists())
        )
    ) and not args.init_indices_only  # Bootstrap doesn't need corpus

    # --- helper: determine if a directory contains .tar.gz files ---
    def _has_tars(p: Path) -> bool:
        try:
            return p.exists() and (
                any(p.glob("*.tar"))
                or any(p.glob("*.tar.*"))  # catches .tar.gz, .tar.bz2, etc.
                or any(p.glob("*.tgz"))
                or any(p.glob("*.xml.gz"))
            )
        except Exception:
            return False

    # --- resolve path to tar shards (CLI > ENV > defaults) ---
    env_tar = os.getenv("LITKIT_TAR_DIR")

    # Track provenance of tar shard source setting for clarity in logs.
    tar_dir_origin: str | None = None

    if args.tar_manifest is not None:
        effective_tar_dir = None
    elif args.tar_dir is not None:
        effective_tar_dir = Path(args.tar_dir).expanduser().resolve()
    elif env_tar:
        effective_tar_dir = Path(env_tar).expanduser().resolve()
        tar_dir_origin = "(from LITKIT_TAR_DIR)"
    else:
        # Only accept defaults that actually contain tar shards.
        candidates: list[Path] = [
            (ROOT.parent / "litkit_input" / "tar_shards"),
            (WORKSPACE / "tar_shards"),
        ]

        def _pick(cands: list[Path]) -> Path | None:
            for c in cands:
                if _has_tars(c):
                    return c
            return None

        effective_tar_dir = _pick(candidates)
        if effective_tar_dir is not None:
            tar_dir_origin = "(default)"

    args.tar_dir = effective_tar_dir
    args.tar_dir_origin = tar_dir_origin

    if needs_corpus and args.tar_manifest is not None and not args.tar_manifest.exists():
        raise SystemExit(f"Manifest not found: {args.tar_manifest}")

    # Guard: building from scratch requires a writer/producer role
    # Without this, we'd create in-memory indices, do all the DB work, but never persist FAISS.
    if (
        needs_corpus
        and not args.faiss_writer
        and not args.embed_producer
        and not _vector_store_exists()
    ):
        raise SystemExit(
            "[build] No vector store found. A fresh build requires one of:\n"
            "  • --faiss-writer           (single-node build, or writer node in multi-node)\n"
            "  • --embed-producer         (producer node in multi-node setup)\n"
            "  • --init-indices-only --faiss-writer (bootstrap empty indices first)\n\n"
            "For query-only usage, first run a build with one of the above flags."
        )

    # No source error
    if needs_corpus and args.tar_dir is None and args.tar_manifest is None:
        raise SystemExit(
            "No source specified for tar shards.\n"
            "Provide --tar-dir or set env LITKIT_TAR_DIR.\n"
            "You can also pass a file with absolute shard paths via --tar-manifest.\n"
            f"Defaults checked: {ROOT.parent / 'litkit_input' / 'tar_shards'} and {WORKSPACE / 'tar_shards'}."
        )

    # If a directory was resolved but has no tar files, exit with error message.
    if (
        needs_corpus
        and args.tar_manifest is None
        and args.tar_dir is not None
        and not _has_tars(args.tar_dir)
    ):
        raise SystemExit(
            f"No tar shards found in {args.tar_dir}\n"
            "Expected one of: *.tar, *.tar.gz, *.tar.*, *.tgz, or PubMed *.xml.gz.\n"
            "Specify a directory containing shards via --tar-dir or LITKIT_TAR_DIR, "
            "or pass a file with absolute shard paths via --tar-manifest.\n"
            f"Defaults: {ROOT.parent / 'litkit_input' / 'tar_shards'} or {WORKSPACE / 'tar_shards'}."
        )

    # Report paths
    if not args.quiet:
        if needs_corpus:
            _report_paths(args.tar_dir, WORKSPACE, args.tar_manifest, args.tar_dir_origin)
        else:
            # Report the specific reason why tar shards are being skipped
            if args.reconcile_only:
                _eprint("[paths] skipping tar shards: --reconcile-only mode")
            elif args.consume_only:
                _eprint("[paths] skipping tar shards: --consume-only mode")
            elif args.init_indices_only:
                _eprint("[paths] skipping tar shards: --init-indices-only mode")
            elif _vector_store_exists():
                _eprint("[paths] skipping tar shards: existing vector store found")
            else:
                _eprint("[paths] skipping tar shards: no build action requested")
            _eprint(f"[paths] using {WORKSPACE} as writable directory for job artifacts/outputs")

    # Wire CLI --quiet into the early env-based guard for the rest of the run
    if args.quiet:
        os.environ["LITKIT_QUIET"] = "1"

    # Enforce documented default for max output tokens
    if args.max_out_tokens is None:
        args.max_out_tokens = 3000

    PAPER_BATCH = int(args.paper_batch)
    CHUNK_BATCH = int(args.chunk_batch)
    CKPT_EVERY = int(args.ckpt_every)

    # ---- Validate mutually exclusive flag combinations ----
    if args.embed_producer and args.faiss_writer:
        sys.exit(
            "[args] ERROR: --embed-producer and --faiss-writer are mutually exclusive.\n"
            "  • Producers write embedding segments to disk (not FAISS).\n"
            "  • Writers mutate FAISS indices directly (or ingest segments with --consume-only).\n"
            "Use --embed-producer for producer nodes, --faiss-writer for the single writer/consumer."
        )
    if args.consume_only and args.embed_producer:
        sys.exit(
            "[args] ERROR: --consume-only and --embed-producer are mutually exclusive.\n"
            "  • Consumers ingest pre-computed segments; they don't produce embeddings.\n"
            "Use --embed-producer on producer nodes, --consume-only on the writer node."
        )
    if args.init_indices_only and args.embed_producer:
        sys.exit(
            "[args] ERROR: --init-indices-only and --embed-producer are mutually exclusive.\n"
            "  • --init-indices-only only creates empty FAISS indices (bootstrap step).\n"
            "Run --init-indices-only first, then start producers separately."
        )

    # Destructive / store-defining operations require writer role
    if args.rebuild and not args.faiss_writer:
        sys.exit(
            "[args] ERROR: --rebuild requires --faiss-writer.\n"
            "  • --rebuild wipes DB and indices; only a writer can rebuild them.\n"
            "  • Without --faiss-writer, you'd have a wiped store with no rebuilt indices."
        )
    if args.rebuild and args.consume_only:
        sys.exit(
            "[args] ERROR: --rebuild and --consume-only are mutually exclusive.\n"
            "  • --rebuild performs a full wipe-and-rebuild from tar shards.\n"
            "  • --consume-only only ingests pre-computed segments."
        )
    if args.init_indices_only and not args.faiss_writer:
        sys.exit(
            "[args] ERROR: --init-indices-only requires --faiss-writer.\n"
            "  • --init-indices-only creates empty FAISS indices.\n"
            "  • Only a writer can create/save FAISS index files."
        )

    # NOTE: Segment conflict check for --rebuild moved to build_or_update_indices()
    # where _load_heavy_deps() is already called. This allows fast exits for other
    # validation errors without paying the import penalty.

    # Reconciliation backfills and saves both indices, even without --faiss-writer.
    if args.faiss_writer or args.reconcile_only:
        _create_writer_guard_or_exit()

    if args.hnsw_recall == "high" and args.papers_index == "hnsw":
        args.hnsw_m = max(args.hnsw_m, 48)
        args.efconstruction = max(args.efconstruction, 300)
        args.efsearch = max(args.efsearch, 256)

    if args.reconcile_only:
        _require_faiss("reconcile-only mode")
        d = deps()  # ensures loaded + returns namespace (consistent pattern)
        # Lazy import for reconcile-only path
        from litkit.index import faiss_load, faiss_save_force

        conn = d.db_connect_db(DB_PATH)
        try:
            _recover_writer_batch(conn)
            stage1_mode = d.db_get_stage1_mode(conn)
            if args.stage1_mode is not None and args.stage1_mode != stage1_mode:
                raise SystemExit(
                    f"[stage1] ERROR: workspace uses stage1_mode={stage1_mode!r}; "
                    f"cannot reconcile with {args.stage1_mode!r}."
                )
            try:
                paper_index = None if stage1_mode == "none" else faiss_load(PAPER_INDEX_PATH)
                chunk_index = faiss_load(CHUNK_INDEX_PATH)
            except FileNotFoundError:
                sys.stderr.write(
                    "[reconcile] FAISS index files not found; run a build first (e.g., --faiss-writer --build-only)\n"
                )
                return
            p_reset, c_reset = reconcile_sqlite_flags_with_faiss(conn, paper_index, chunk_index)
            if p_reset or c_reset:
                _eprint(f"[reconcile] reset flags — papers={p_reset} chunks={c_reset}")
            # backfill (uses current embedders matching workspace stage1_mode)
            chunk_embedder, _ = d.make_chunk_embedder(
                devices=args.embed_devices,
                workers=args.embed_workers,
                force_devices=args.force_embed_devices,
            )
            if stage1_mode == "specter2":
                paper_embedder, _ = d.make_paper_embedder()
            elif stage1_mode == "mpnet":
                paper_embedder = chunk_embedder
            else:
                paper_embedder = None
            backfill_unindexed_vectors(
                conn,
                paper_embedder,
                chunk_embedder,
                paper_index,
                chunk_index,
                paper_bs=args.paper_embed_bs,
                chunk_bs=args.chunk_embed_bs,
            )
            with FileLock(FAISS_LOCK):
                if paper_index is not None:
                    faiss_save_force(paper_index, PAPER_INDEX_PATH)
                faiss_save_force(chunk_index, CHUNK_INDEX_PATH)
        finally:
            conn.close()
        return

    if args.embed_producer:
        d = deps()  # <-- ensures heavy deps are loaded before accessing writers
        outdir = args.embed_outdir or EMBED_SEGMENTS_DIR

        paper_seg_writer = d.SegmentWriter(
            outdir=outdir,
            segment_size=DEFAULT_EMBED_SEGMENT_SIZE,
            dtype=DEFAULT_EMBED_SEGMENT_DTYPE,
            shard_id=args.shard_id,
            kind="papers",
        )
        chunk_seg_writer = d.ChunkSegmentWriter(
            outdir=outdir,
            segment_size=DEFAULT_EMBED_SEGMENT_SIZE,
            dtype=DEFAULT_EMBED_SEGMENT_DTYPE,
            shard_id=args.shard_id,
        )

    # If user asked to build (explicitly) or a rebuild/update is needed, do that first
    # Honor --yes by setting the env so _confirm_rebuild doesn't prompt.
    if args.yes:
        os.environ["LITKIT_ASSUME_YES"] = "1"
    build_or_update_indices(args)
    # True "build-only": stop after indexing even if a question was provided
    if args.build_only or args.init_indices_only:
        return

    # Resolve question (positional arg or --question-file)
    question = _resolve_question(args)
    if not question:
        # No query: we're done if this was build-only, else print a hint
        if args.build_only or args.update or args.rebuild:
            return
        _eprint('No question provided. Example:\n  python -m litkit "What is BioNetGen?"')
        return

    # -------- Retrieval pipeline --------
    _require_faiss("retrieval")
    workspace_mode = _read_workspace_stage1_mode(DB_PATH) or DEFAULT_STAGE1_MODE
    if args.stage1_mode is None:
        query_mode = workspace_mode
    elif args.stage1_mode == "none":
        query_mode = "none"
    elif args.stage1_mode != workspace_mode:
        raise SystemExit(
            f"[stage1] ERROR: workspace was built with stage1_mode={workspace_mode!r}; "
            f"cannot query Stage 1 with {args.stage1_mode!r}."
        )
    else:
        query_mode = args.stage1_mode

    shared_chunk_embedder = None
    allow_global_lexical = args.allow_global_lexical
    if query_mode == "none":
        papers: list[int] = []
        if allow_global_lexical is None:
            allow_global_lexical = os.environ.get("LITKIT_ALLOW_GLOBAL_LEXICAL", "1") == "1"
    else:
        # Stage 1: shortlist candidate papers (or pass all documents when corpus <= top_papers)
        k_papers = args.top_papers if args.top_papers is not None else _auto_top_papers()
        if query_mode == "mpnet" and int(k_papers) > 0:
            d = deps()
            from litkit.index import faiss_load_cached, faiss_present_ids

            p_index = faiss_load_cached(PAPER_INDEX_PATH)
            p_ntotal = int(getattr(p_index, "ntotal", 0) or 0)
            if p_ntotal > int(k_papers) or (p_ntotal > 0 and faiss_present_ids(p_index) is None):
                shared_chunk_embedder, _ = d.make_chunk_embedder(
                    devices=args.embed_devices,
                    workers=args.embed_workers,
                    force_devices=args.force_embed_devices,
                )
        papers = shortlist_papers(
            question=question,
            k=int(k_papers),
            efsearch=int(args.efsearch or 128),
            embedder=shared_chunk_embedder,
        )

        if not papers:
            if args.json:
                import json

                print(
                    json.dumps(
                        {
                            "query": question,
                            "count": 0,
                            "meta": {},
                            "results": [],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return
            _eprint(
                "[info] no candidate papers found; consider enabling --allow-global-lexical or lowering --min-chunks-per-paper"
            )
            return

    effective_top_chunks = int(args.limit) if args.limit is not None else int(args.top_chunks)
    if effective_top_chunks <= 0:
        chunk_ids, meta = [], {}
    else:
        chunk_ids, meta = search_chunks_constrained(
            question=question,
            candidate_papers=papers,
            k=effective_top_chunks,
            overshoot=int(args.overshoot),
            nprobe=(int(args.nprobe) if args.nprobe is not None else None),
            min_chunks_per_paper=args.min_chunks_per_paper,
            lexical_cap=args.lexical_cap,
            lexical_limit=args.lexical_limit,
            allow_global_lexical=allow_global_lexical,
            embedder=shared_chunk_embedder,
            per_paper_cap=args.per_paper_cap,
        )

    if not chunk_ids:
        if args.json:
            import json

            print(
                json.dumps(
                    {
                        "query": question,
                        "count": 0,
                        "meta": meta,
                        "results": [],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        _eprint(
            "[info] no chunks found; consider lowering --min-chunks-per-paper or enabling --allow-global-lexical"
        )
        return

    d = deps()  # ensures loaded + returns namespace (consistent pattern)
    conn = d.db_connect_db(DB_PATH)
    try:
        chunks = get_chunks(conn, chunk_ids)
    finally:
        conn.close()

    if args.json:
        import json

        from litkit.retrieval.progressive import (
            _apply_max_chars_to_passages,
            format_citation_handle,
        )

        enriched = []
        for ch in chunks:
            item = dict(ch)
            item["chunk_id"] = item["id"]
            item["citation_handle"] = format_citation_handle(
                item["paper_id"],
                item["ord"],
                pmcid=item.get("pmcid"),
                pmid=item.get("pmid"),
                doi=item.get("doi"),
                source_path=item.get("source_path"),
                page=item.get("page"),
            )
            enriched.append(item)
        enriched = _apply_max_chars_to_passages(enriched, args.max_chars)
        print(
            json.dumps(
                {
                    "query": question,
                    "count": len(enriched),
                    "meta": meta,
                    "results": enriched,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    # If the user asked for retrieval only, print the context and exit
    if args.no_llm:
        from litkit.llm import LLMConfig
        from litkit.llm import pack_context as llm_pack_context

        if args.max_chars is not None:
            from litkit.retrieval.progressive import _apply_max_chars_to_passages

            chunks = _apply_max_chars_to_passages(chunks, args.max_chars)
        llm_cfg = LLMConfig.from_env_and_args(
            model=args.llm_model,
            base_url=args.openai_base_url,
            api_key=args.openai_api_key,
        )
        ctx_text, used_idx, token_meta = llm_pack_context(
            chunks, question, llm_cfg, max_out_tokens=args.max_out_tokens
        )
        print("CONTEXT")
        print("=" * 80)
        print(ctx_text)
        print("=" * 80)
        if not args.quiet:
            _eprint(
                f"[context] packed ~{token_meta['approx_tokens']} tokens "
                f"(budget={token_meta['budget']}, "
                f"input_budget={token_meta['input_budget']})"
            )
        _eprint(f"[info] used {len(used_idx)} chunks; meta={meta}")
        return

    # Fail fast for o-series when no API key available (unless retrieval-only)
    # Only enforce on OpenAI cloud; local endpoints may not need auth.
    base_url = args.openai_base_url or _default_base_url_for(args.llm_model)
    api_key = (
        args.openai_api_key
        if args.openai_api_key is not None
        else _default_api_key_for(args.llm_model)
    )
    if args.llm_model.lower().startswith("o3") and _is_openai_cloud(base_url) and not api_key:
        raise SystemExit(
            "[llm] o-series on OpenAI cloud requires an API key. "
            "Either pass --openai-api-key, set OPENAI_API_KEY, "
            "or point --openai-base-url at your on-prem endpoint."
        )

    # -------- LLM call (using litkit.llm module) --------
    from litkit.formatting import normalize_citations
    from litkit.llm import LLMConfig, LLMError, answer_question

    llm_cfg = LLMConfig.from_env_and_args(
        model=args.llm_model,
        base_url=base_url,
        api_key=api_key,
    )

    try:
        # answer_question returns (answer_text, final_chunks_sent, token_meta)
        # to avoid citation desync when overflow retry trims chunks internally
        answer, final_chunks, token_meta = answer_question(
            question=question,
            ranked_chunks=chunks,
            config=llm_cfg,
            max_out_tokens=args.max_out_tokens,
        )
        if not args.quiet:
            _eprint(
                f"[context] packed ~{token_meta['approx_tokens']} tokens "
                f"(budget={token_meta['budget']}, "
                f"input_budget={token_meta['input_budget']})"
            )
    except LLMError as e:
        sys.stderr.write(str(e).rstrip() + "\n")
        # Fall back to printing context to unblock usage
        _eprint("\n[llm] Falling back to retrieval-only output.\n")
        answer = ""
        final_chunks = chunks  # fallback uses all chunks

    if answer:
        # Normalize oddball citation shapes the model may emit
        answer = normalize_citations(answer)
        # Collapse chunk-level citations to doc-level and render bibliography
        # CRITICAL: Use final_chunks (what was actually sent after any overflow
        # trimming), not chunks, to avoid citation/bibliography desync bugs.
        answer, doc_refs = d.normalize_answer_and_build_refs(answer, final_chunks)
        print(answer)
        print()
        print(d.render_references(doc_refs))
        print()
    else:
        # No model output -> print the context
        from litkit.llm import pack_context as llm_pack_context

        ctx_text, used_idx, _ = llm_pack_context(
            chunks, question, llm_cfg, max_out_tokens=args.max_out_tokens
        )
        print("CONTEXT")
        print("=" * 80)
        print(ctx_text)
        print("=" * 80)
        _eprint(f"[info] used {len(used_idx)} chunks; meta={meta}")


if __name__ == "__main__":
    main()

# EOF
