# src/litkit/retrieval/cli_commands.py
"""CLI subcommands for progressive retrieval (`search-papers`, `search-passages`,
`chunk-context`, `get-paper`) with structured `--json` output and payload bounds.

Kept separate from `litkit.cli` so pure-SQLite retrieval commands (`exact`,
`chunk-context`, `get-paper`, `search-papers --mode lexical`) avoid importing
FAISS, PyTorch, or Transformers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, NoReturn

from litkit.config.paths import WorkspacePaths
from litkit.db.handoff import readable_database
from litkit.db.schema import DEFAULT_STAGE1_MODE, get_stage1_mode
from litkit.retrieval.evidence import StaleHandleError
from litkit.retrieval.progressive import (
    VALID_PAPER_MODES,
    VALID_PASSAGE_MODES,
    AmbiguousIdentifierError,
    get_chunk_context,
    get_paper,
    search_papers,
    search_passages,
)

PROGRESSIVE_SUBCOMMANDS: dict[str, str] = {
    "search-papers": "search-papers",
    "search-passages": "search-passages",
    "retrieve": "search-passages",
    "chunk-context": "chunk-context",
    "context": "chunk-context",
    "get-paper": "get-paper",
    "paper": "get-paper",
}

# Error codes and the exit status of each. Both are part of the interface,
# and the statuses are shared with chatty and text-fetch: an error code exits
# with the same status in every tool of the suite. Add codes, but don't
# renumber them, and give a new code a status the other tools don't use for
# something else.
EXIT_CODES: dict[str, int] = {
    "invalid_argument": 2,
    "not_found": 3,
    "index_not_built": 4,
    "ambiguous_identifier": 5,
    "stale_handle": 5,
}


def emit_cli_error(
    code: str,
    message: str,
    *,
    as_json: bool,
    exit_code: int | None = None,
    details: dict[str, Any] | None = None,
    remedies: list[dict[str, Any]] | None = None,
) -> NoReturn:
    """Emit a plain or structured JSON error to stderr and exit.

    The exit status is the code's status in `EXIT_CODES` unless `exit_code` is given.
    """
    if as_json:
        error: dict[str, Any] = {"code": code, "message": message}
        if details is not None:
            error["details"] = details
        if remedies:
            error["remedies"] = remedies
        sys.stderr.write(json.dumps({"error": error}) + "\n")
    else:
        sys.stderr.write(f"[error] {message}\n")
    sys.exit(EXIT_CODES.get(code, 2) if exit_code is None else exit_code)


def _emit_ambiguous_error(
    exc: AmbiguousIdentifierError, identifier: str, as_json: bool
) -> NoReturn:
    emit_cli_error(
        "ambiguous_identifier",
        str(exc),
        as_json=as_json,
        details={"identifier": identifier, "candidates": exc.candidates},
    )


def _emit_stale_error(exc: StaleHandleError, as_json: bool) -> NoReturn:
    remedies = [{"kind": "use_handle", "handle": exc.replacement}] if exc.replacement else []
    emit_cli_error(
        "stale_handle",
        str(exc),
        as_json=as_json,
        details={"handle": exc.handle},
        remedies=remedies,
    )


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _resolve_readonly_paths(workspace_override: Path | None) -> WorkspacePaths:
    """Resolve workspace paths without creating directories (safe for read-only mounts)."""
    paths = WorkspacePaths.from_env_or_default(workspace_override=workspace_override)
    paths.setup_environment()
    return paths


def _read_stage1_mode_readonly(db_path: Path) -> str:
    with readable_database(db_path) as conn:
        return get_stage1_mode(conn, default=DEFAULT_STAGE1_MODE)


def _needs_paper_embedder(paper_index_path: Path, top_papers: int) -> bool:
    if top_papers <= 0 or not paper_index_path.is_file():
        return False
    from litkit.index import faiss_load_cached, faiss_present_ids

    index = faiss_load_cached(paper_index_path)
    ntotal = int(getattr(index, "ntotal", 0) or 0)
    if ntotal == 0:
        return False
    return ntotal > top_papers or faiss_present_ids(index) is None


def _add_common_retrieval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Workspace directory containing sqlite/ and indices/ (overrides LITKIT_WORKSPACE).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON on stdout (and structured JSON errors on stderr).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=None,
        help="Maximum total text characters in the returned payload.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run in offline mode for HuggingFace (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress diagnostic messages on stderr.",
    )


def _add_paper_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--year-from", type=int, default=None, help="Minimum publication year (inclusive)."
    )
    parser.add_argument(
        "--year-to", type=int, default=None, help="Maximum publication year (inclusive)."
    )
    parser.add_argument("--author", type=str, default=None, help="Filter by author name.")
    parser.add_argument("--doi", type=str, default=None, help="Filter by exact DOI.")
    parser.add_argument("--pmcid", type=str, default=None, help="Filter by exact PMCID.")
    parser.add_argument("--pmid", type=str, default=None, help="Filter by exact PMID.")
    parser.add_argument(
        "--type",
        dest="types",
        action="append",
        help="Include papers with any listed publication type (repeatable).",
    )
    parser.add_argument(
        "--exclude-type",
        dest="exclude_types",
        action="append",
        help="Exclude papers with a listed publication type (repeatable).",
    )
    parser.add_argument("--journal", type=str, default=None, help="Filter by journal name.")


def _add_embedder_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--embed-devices", type=str, default="auto", help="Devices for chunk embedder."
    )
    parser.add_argument(
        "--embed-workers", type=int, default=1, help="Worker count for chunk embedder."
    )
    parser.add_argument(
        "--force-embed-devices",
        action="store_true",
        help="Allow loose device tokens (e.g., 'cuda:1').",
    )


def _print_publication_types(row):
    if row.get("types"):
        print("    Publication types: " + ", ".join(row["types"]))
    if row.get("retracted"):
        print("    RETRACTED")


def _collect_filters(args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        "year_from",
        "year_to",
        "author",
        "doi",
        "pmcid",
        "pmid",
        "journal",
        "types",
        "exclude_types",
    ):
        val = getattr(args, key, None)
        if val is not None and val != "":
            out[key] = val
    return out


def _apply_env_flags(args: argparse.Namespace) -> None:
    if getattr(args, "offline", False):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if getattr(args, "quiet", False) or getattr(args, "json", False):
        os.environ["LITKIT_QUIET"] = "1"


def _run_search_papers(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="litkit search-papers",
        description="Search papers via Stage-1 embeddings and/or SQLite metadata filters.",
    )
    ap.add_argument("query", nargs="?", default=None, help="Optional search query.")
    _add_paper_filter_args(ap)
    ap.add_argument(
        "--mode",
        choices=list(VALID_PAPER_MODES),
        default="auto",
        help="Retrieval mode: auto (default), semantic, lexical, or hybrid.",
    )
    ap.add_argument("--limit", type=int, default=20, help="Maximum papers to return (default: 20).")
    ap.add_argument("--efsearch", type=int, default=128, help="HNSW efSearch parameter.")
    _add_embedder_args(ap)
    _add_common_retrieval_args(ap)
    args = ap.parse_args(argv)

    _apply_env_flags(args)
    if args.limit < 0:
        emit_cli_error("invalid_argument", "--limit must be >= 0.", as_json=args.json)
    if args.max_chars is not None and args.max_chars <= 0:
        emit_cli_error(
            "invalid_argument", "--max-chars must be a positive integer.", as_json=args.json
        )

    paths = _resolve_readonly_paths(args.workspace)
    if not paths.db_path.is_file():
        emit_cli_error(
            "index_not_built",
            f"SQLite database not found: {paths.db_path}",
            as_json=args.json,
        )

    result_warnings = []
    filters = _collect_filters(args)
    query_s = (args.query or "").strip()
    stage1_mode = _read_stage1_mode_readonly(paths.db_path)

    paper_embedder = None
    paper_index_path: Path | None = None
    want_semantic = bool(query_s) and args.mode in ("semantic", "hybrid", "auto")

    if want_semantic:
        has_index = stage1_mode != "none" and paths.paper_index_path.is_file()
        if args.mode in ("semantic", "hybrid") and not has_index:
            reason = (
                "workspace uses stage1_mode='none' (no paper index)"
                if stage1_mode == "none"
                else f"Paper FAISS index not found: {paths.paper_index_path}"
            )
            emit_cli_error("index_not_built", reason, as_json=args.json)
        if has_index:
            from litkit.embeddings.factory import make_chunk_embedder, make_paper_embedder

            paper_index_path = paths.paper_index_path
            if stage1_mode == "mpnet":
                paper_embedder, _ = make_chunk_embedder(
                    devices=args.embed_devices,
                    workers=args.embed_workers,
                    force_devices=args.force_embed_devices,
                    db_path=paths.db_path,
                )
            else:
                paper_embedder, _ = make_paper_embedder(db_path=paths.db_path)

    try:
        results = search_papers(
            query=query_s or None,
            filters=filters,
            result_warnings=result_warnings,
            limit=args.limit,
            db_path=paths.db_path,
            paper_index_path=paper_index_path,
            embedder=paper_embedder,
            efsearch=args.efsearch,
            mode=args.mode,
            max_chars=args.max_chars,
        )
    except ValueError as err:
        emit_cli_error("invalid_argument", str(err), as_json=args.json)

    effective_mode = args.mode
    if effective_mode == "auto":
        effective_mode = "hybrid" if paper_embedder is not None else "lexical"

    if args.json:
        print(
            _json_dumps(
                {
                    "query": query_s,
                    "mode": effective_mode,
                    "filters": filters,
                    **({"warnings": result_warnings} if result_warnings else {}),
                    "count": len(results),
                    "results": results,
                }
            )
        )
        return 0

    for message in result_warnings:
        print(message, file=sys.stderr)
    if not results:
        print("No matching papers found.")
        return 0

    for idx, p in enumerate(results, start=1):
        year_s = f" ({p['year']})" if p.get("year") else ""
        handle = p.get("citation_handle", f"paper:{p['paper_id']}")
        print(f"[{idx}] {p['title'] or 'untitled'}{year_s} — {handle} (chunks={p['chunk_count']})")
        _print_publication_types(p)
        if p.get("authors"):
            print(f"    Authors: {p['authors']}")
        if p.get("journal"):
            print(f"    Journal: {p['journal']}")
        if p.get("abstract"):
            snippet = p["abstract"][:300] + ("..." if len(p["abstract"]) > 300 else "")
            print(f"    {snippet}")
    return 0


def _run_search_passages(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="litkit search-passages",
        description="Search passages via hybrid, semantic, or exact lexical/FTS5 retrieval.",
    )
    ap.add_argument("query", help="Search query or exact token(s) (e.g. 'G12C', 'k_off', 'Kd').")
    ap.add_argument(
        "--mode",
        choices=list(VALID_PASSAGE_MODES),
        default="hybrid",
        help=(
            "Search mode: hybrid (default; exact matches are limited to the Stage-1 paper "
            "shortlist), semantic, or exact (every passage; pure SQLite/FTS5)."
        ),
    )
    ap.add_argument(
        "--section",
        action="append",
        default=None,
        help="Filter passages by section name (repeatable, e.g. --section Methods --section 'Table 2').",
    )
    _add_paper_filter_args(ap)
    ap.add_argument(
        "--limit", type=int, default=10, help="Maximum passages to return (default: 10)."
    )
    ap.add_argument("--top-papers", type=int, default=500, help="Stage-1 paper shortlist size.")
    ap.add_argument("--overshoot", type=int, default=20, help="Stage-2 ANN overshoot multiplier.")
    ap.add_argument("--efsearch", type=int, default=128, help="Stage-1 HNSW efSearch.")
    ap.add_argument("--nprobe", type=int, default=None, help="Stage-2 IVF nprobe.")
    ap.add_argument(
        "--min-chunks-per-paper", type=float, default=None, help="Stage-2 fallback threshold."
    )
    ap.add_argument(
        "--per-paper-cap",
        type=int,
        default=0,
        help="Max passages per paper (0 = unlimited).",
    )
    _add_embedder_args(ap)
    _add_common_retrieval_args(ap)
    args = ap.parse_args(argv)

    _apply_env_flags(args)
    if args.limit < 0:
        emit_cli_error("invalid_argument", "--limit must be >= 0.", as_json=args.json)
    if args.max_chars is not None and args.max_chars <= 0:
        emit_cli_error(
            "invalid_argument", "--max-chars must be a positive integer.", as_json=args.json
        )

    paths = _resolve_readonly_paths(args.workspace)
    if not paths.db_path.is_file():
        emit_cli_error(
            "index_not_built",
            f"SQLite database not found: {paths.db_path}",
            as_json=args.json,
        )

    result_warnings = []
    filters = _collect_filters(args)
    sections = args.section if args.section else None
    section_arg: str | list[str] | None = (
        sections[0] if sections and len(sections) == 1 else sections
    )

    paper_embedder = None
    chunk_embedder = None
    paper_index_path: Path | None = None
    chunk_index_path: Path | None = None

    if args.mode in ("hybrid", "semantic"):
        if not paths.chunk_index_path.is_file():
            emit_cli_error(
                "index_not_built",
                f"Chunk FAISS index not found: {paths.chunk_index_path}",
                as_json=args.json,
            )
        chunk_index_path = paths.chunk_index_path
        stage1_mode = _read_stage1_mode_readonly(paths.db_path)

        from litkit.embeddings.factory import make_chunk_embedder, make_paper_embedder

        chunk_embedder, _ = make_chunk_embedder(
            devices=args.embed_devices,
            workers=args.embed_workers,
            force_devices=args.force_embed_devices,
            db_path=paths.db_path,
        )
        if stage1_mode != "none" and paths.paper_index_path.is_file():
            paper_index_path = paths.paper_index_path
            if not filters and _needs_paper_embedder(paths.paper_index_path, args.top_papers):
                if stage1_mode == "mpnet":
                    paper_embedder = chunk_embedder
                else:
                    paper_embedder, _ = make_paper_embedder(db_path=paths.db_path)

    try:
        results = search_passages(
            args.query,
            mode=args.mode,
            section=section_arg,
            limit=args.limit,
            max_chars=args.max_chars,
            db_path=paths.db_path,
            paper_index_path=paper_index_path,
            chunk_index_path=chunk_index_path,
            paper_embedder=paper_embedder,
            chunk_embedder=chunk_embedder,
            top_papers=args.top_papers,
            overshoot=args.overshoot,
            efsearch=args.efsearch,
            nprobe=args.nprobe,
            min_chunks_per_paper=args.min_chunks_per_paper,
            per_paper_cap=args.per_paper_cap,
            filters=filters,
            result_warnings=result_warnings,
        )
    except ValueError as err:
        emit_cli_error("invalid_argument", str(err), as_json=args.json)
    except FileNotFoundError as err:
        emit_cli_error("index_not_built", str(err), as_json=args.json)

    if args.json:
        print(
            _json_dumps(
                {
                    "query": args.query,
                    "mode": args.mode,
                    "section": section_arg,
                    "filters": filters,
                    **({"warnings": result_warnings} if result_warnings else {}),
                    "count": len(results),
                    "results": results,
                }
            )
        )
        return 0

    for message in result_warnings:
        print(message, file=sys.stderr)
    if not results:
        print("No matching passages found.")
        return 0

    for idx, ch in enumerate(results, start=1):
        sec = f" [{ch['section']}]" if ch.get("section") else ""
        print(f"[{idx}] {ch['citation_handle']}{sec} (score={ch['score']:.4f}, {ch['match_type']})")
        _print_publication_types(ch)
        if ch.get("paper_title"):
            print(f"    {ch['paper_title']}")
        print(f"    {ch['text']}")
    return 0


def _run_chunk_context(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="litkit chunk-context",
        description="Fetch neighboring chunks [ord - window .. ord + window] for a paper.",
    )
    ap.add_argument("paper_id", help="Paper ID, PMCID, PMID, DOI, or source path.")
    ap.add_argument("ord", type=int, help="Target chunk ordinal.")
    ap.add_argument(
        "--window", type=int, default=2, help="Number of chunks before and after ord (default: 2)."
    )
    _add_common_retrieval_args(ap)
    args = ap.parse_args(argv)

    _apply_env_flags(args)
    if args.window < 0:
        emit_cli_error("invalid_argument", "--window must be >= 0.", as_json=args.json)
    if args.max_chars is not None and args.max_chars <= 0:
        emit_cli_error(
            "invalid_argument", "--max-chars must be a positive integer.", as_json=args.json
        )

    paths = _resolve_readonly_paths(args.workspace)
    if not paths.db_path.is_file():
        emit_cli_error(
            "index_not_built",
            f"SQLite database not found: {paths.db_path}",
            as_json=args.json,
        )

    pid: int | str = int(args.paper_id) if args.paper_id.isdigit() else args.paper_id
    try:
        ctx = get_chunk_context(
            pid,
            args.ord,
            window=args.window,
            db_path=paths.db_path,
            max_chars=args.max_chars,
        )
    except AmbiguousIdentifierError as exc:
        _emit_ambiguous_error(exc, args.paper_id, args.json)
    except StaleHandleError as exc:
        _emit_stale_error(exc, args.json)
    except ValueError as exc:
        emit_cli_error("invalid_argument", str(exc), as_json=args.json)
    if ctx is None:
        emit_cli_error(
            "not_found",
            f"Chunk context not found for paper={args.paper_id!r}, ord={args.ord}.",
            as_json=args.json,
        )

    if args.json:
        print(_json_dumps(ctx))
        return 0

    print(f"{ctx['title'] or 'untitled'} ({ctx['citation_handle']})")
    _print_publication_types(ctx)
    for ch in ctx["chunks"]:
        marker = ">>>" if ch["is_target"] else "   "
        sec = f" [{ch['section']}]" if ch.get("section") else ""
        print(f"{marker} ord={ch['ord']}{sec} ({ch['citation_handle']}):")
        print(f"    {ch['text']}")
    return 0


def _run_get_paper(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="litkit get-paper",
        description="Retrieve full metadata, abstract, and ordered sections/chunks for a paper.",
    )
    ap.add_argument("identifier", help="Paper ID, PMCID, PMID, DOI, or source path.")
    ap.add_argument(
        "--section",
        action="append",
        default=None,
        help="Section(s) to include (repeatable, e.g. --section Methods --section Results).",
    )
    ap.add_argument(
        "--include-tables",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include linearized table chunks (default: enabled).",
    )
    ap.add_argument("--limit", type=int, default=None, help="Maximum chunks to return.")
    _add_common_retrieval_args(ap)
    args = ap.parse_args(argv)

    _apply_env_flags(args)
    if args.limit is not None and args.limit < 0:
        emit_cli_error("invalid_argument", "--limit must be >= 0.", as_json=args.json)
    if args.max_chars is not None and args.max_chars <= 0:
        emit_cli_error(
            "invalid_argument", "--max-chars must be a positive integer.", as_json=args.json
        )

    paths = _resolve_readonly_paths(args.workspace)
    if not paths.db_path.is_file():
        emit_cli_error(
            "index_not_built",
            f"SQLite database not found: {paths.db_path}",
            as_json=args.json,
        )

    ident: int | str = int(args.identifier) if args.identifier.isdigit() else args.identifier
    try:
        paper = get_paper(
            ident,
            sections=args.section,
            include_tables=args.include_tables,
            db_path=paths.db_path,
            limit=args.limit,
            max_chars=args.max_chars,
        )
    except AmbiguousIdentifierError as exc:
        _emit_ambiguous_error(exc, args.identifier, args.json)
    except StaleHandleError as exc:
        _emit_stale_error(exc, args.json)
    except ValueError as exc:
        emit_cli_error("invalid_argument", str(exc), as_json=args.json)
    if paper is None:
        emit_cli_error(
            "not_found",
            f"Paper not found: {args.identifier!r}",
            as_json=args.json,
        )

    if args.json:
        print(_json_dumps(paper))
        return 0

    year_s = f" ({paper['year']})" if paper.get("year") else ""
    print(f"{paper['title'] or 'untitled'}{year_s} — {paper['citation_handle']}")
    _print_publication_types(paper)
    if paper.get("authors"):
        print(f"Authors: {paper['authors']}")
    if paper.get("journal"):
        print(f"Journal: {paper['journal']}")
    if paper.get("doi"):
        print(f"DOI: {paper['doi']}")
    if paper.get("available_sections"):
        print(f"Sections: {', '.join(paper['available_sections'])}")
    if paper.get("abstract"):
        print(f"\nAbstract:\n{paper['abstract']}")
    for ch in paper["chunks"]:
        sec = f" [{ch['section']}]" if ch.get("section") else ""
        print(f"\n--- ord={ch['ord']}{sec} ({ch['citation_handle']}) ---")
        print(ch["text"])
    return 0


def maybe_dispatch_progressive_cli(argv: list[str]) -> int | None:
    """If `argv` invokes a progressive retrieval subcommand, run it and return its exit code.

    Returns `None` when `argv` should be handled by the standard build/query CLI.
    """
    if not argv:
        return None
    cmd = PROGRESSIVE_SUBCOMMANDS.get(argv[0])
    if cmd is None:
        return None
    rest = argv[1:]
    if cmd == "search-papers":
        return _run_search_papers(rest)
    if cmd == "search-passages":
        return _run_search_passages(rest)
    if cmd == "chunk-context":
        return _run_chunk_context(rest)
    if cmd == "get-paper":
        return _run_get_paper(rest)
    return None
