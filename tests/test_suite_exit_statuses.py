"""Check this CLI against the exit statuses published in Chatty's agent guide."""

import os
import re
from pathlib import Path

import pytest

from litkit.retrieval.cli_commands import EXIT_CODES


def test_codes_match_shared_suite_table() -> None:
    guide = os.environ.get("CHATTY_SUITE_GUIDE")
    if guide is None:
        pytest.skip("Set CHATTY_SUITE_GUIDE to Chatty's docs/agent-skill/SKILL.md")

    text = Path(guide).read_text(encoding="utf-8")
    table = text.split("### Suite exit statuses", 1)[1].split("\n##", 1)[0]
    suite = {
        code: int(status)
        for status, codes in re.findall(r"^\| (\d+) \| (.+?) \|", table, flags=re.MULTILINE)
        for code in re.findall(r"`([a-z_]+)`", codes)
    }
    assert {code: suite.get(code) for code in EXIT_CODES} == EXIT_CODES
