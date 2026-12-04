"""Command-line interface to portable LitKit vector releases."""

import argparse
import json
import sqlite3
from pathlib import Path

from litkit.config.paths import WorkspacePaths


def main(argv):
    from litkit.portable.release import export_vectors

    parser = argparse.ArgumentParser(prog="litkit " + argv[0])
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
