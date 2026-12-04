"""Command-line interface to portable LitKit vector releases."""

import argparse
import json
import sqlite3
from pathlib import Path

from litkit.config.paths import WorkspacePaths


def main(argv):
    parser = argparse.ArgumentParser(prog="litkit " + argv[0])
    if argv[0] != "export-vectors":
        parser.add_argument("release", type=Path)
        parser.add_argument(
            "--cache", type=Path, default=Path.home() / ".cache" / "litkit" / "articles"
        )
        parser.add_argument(
            "--hf-home", type=Path, help="Hugging Face cache with the recorded model snapshot"
        )
        if argv[0] == "rebuild-from-vectors":
            parser.add_argument(
                "--sources",
                type=Path,
                required=True,
                help="Directory of downloaded source archives",
            )
            parser.add_argument(
                "--workspace", type=Path, required=True, help="New workspace to create"
            )
        else:
            parser.add_argument("query")
            parser.add_argument("--mode", choices=("semantic", "hybrid"), default="semantic")
            parser.add_argument("--limit", type=int, default=10)
        args = parser.parse_args(argv[1:])
        try:
            import os

            if args.hf_home:
                os.environ["HF_HOME"] = str(args.hf_home.expanduser().resolve())
            else:
                WorkspacePaths.from_env_or_default().setup_environment()
            if argv[0] == "search-vectors":
                from litkit.portable.search import search_vectors

                result = search_vectors(
                    args.release, args.query, cache=args.cache, limit=args.limit, mode=args.mode
                )
            else:
                from litkit.portable.restore import rebuild_from_vectors

                result = rebuild_from_vectors(
                    args.release, args.sources, args.workspace, cache=args.cache
                )
            print(json.dumps(result, ensure_ascii=False))
        except (OSError, sqlite3.Error, ValueError, RuntimeError, KeyError) as error:
            parser.exit(1, f"{parser.prog}: {error}\n")
        return
    from litkit.portable.release import export_vectors

    parser.add_argument("output", type=Path, help="New directory for the release")
    parser.add_argument("--workspace", type=Path, help="Completed LitKit workspace")
    parser.add_argument(
        "--license",
        dest="licenses",
        action="append",
        default=[],
        help="Include this exact license label (repeatable)",
    )
    parser.add_argument("--settings", type=Path, help="JSON build settings for legacy workspaces")
    parser.add_argument("--source-root", type=Path, help="Location of relocated legacy archives")
    args = parser.parse_args(argv[1:])
    try:
        paths = WorkspacePaths.from_env_or_default(workspace_override=args.workspace)
        settings = json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else None
        result = export_vectors(
            paths.workspace,
            args.output,
            licenses=args.licenses,
            settings=settings,
            source_root=args.source_root,
        )
        print(json.dumps(result))
    except (OSError, sqlite3.Error, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
