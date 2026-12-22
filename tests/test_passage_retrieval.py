"""Locate misses for known passages on one small index (LitKit #66).

    LITKIT_TEST_HF_HOME=/path/to/hf_cache uv run pytest -m slow -s tests/test_passage_retrieval.py

Use the cached SPECTER2 and MPNet snapshots. Three of four documents is a
diagnostic shortlist, small enough to exercise selection. Each contributes
a title/abstract chunk and three separate body passages, so even the shortlist
contains more than ten passages. No language model judges the results.
"""

import io
import json
import sqlite3
import subprocess
import sys
from contextlib import closing, redirect_stdout
from typing import NamedTuple
from unittest.mock import patch

import pytest

from conftest import REAL_HF_HOME, jats, write_tar
from litkit.retrieval import progressive
from litkit.retrieval.cli_commands import maybe_dispatch_progressive_cli

LIMIT = 10
TOP_PAPERS = 3


class Case(NamedTuple):
    pmcid: str
    expected: str
    distractor: str
    direct: str
    paraphrase: str


SPECTRUM = Case(
    "PMC101",
    "The stronger sodium emission line peaked at 589.0 nm in the flame spectrum.",
    "The strongest potassium emission line peaked at 766.5 nm in the flame spectrum.",
    "sodium emission line",
    "At what wavelength did sodium give off the brightest yellow light?",
)
LOANS = Case(
    "PMC102",
    "The loan period for notebook computers is fourteen days from checkout.",
    "The loan period for portable projectors is three days from checkout.",
    "loan period for notebook computers",
    "How long can a student keep a borrowed laptop?",
)

# Synthetic JATS records. The identifiers are local to the temporary workspace.
PAPERS = {
    SPECTRUM.pmcid: (
        "Flame emission spectra of sodium and potassium",
        "We measured the wavelengths of visible and near infrared lines in a flame.",
        (
            SPECTRUM.distractor,
            SPECTRUM.expected,
            "The spectrometer was calibrated with a reference lamp before each scan.",
        ),
    ),
    LOANS.pmcid: (
        "University library equipment lending policy",
        "A student can borrow a laptop or projector with a current library card.",
        (
            LOANS.expected,
            "Equipment must be returned to the circulation desk during library hours.",
            LOANS.distractor,
        ),
    ),
    "PMC103": (
        "Absorption of yellow light by sodium vapor",
        "We compared transmission through two cells at different vapor pressures.",
        (
            "The incident light passed through a narrow slit before entering the cell.",
            "Transmission decreased as the density of sodium atoms increased.",
            "A second detector recorded the intensity of the reference beam.",
        ),
    ),
    "PMC104": (
        "Campus laptop repair service",
        "Students can request repairs to a personal computer at the campus help desk.",
        (
            "A student must present proof of ownership before leaving a laptop.",
            "Repair times depend on the availability of replacement parts.",
            "The service desk sends a message when a computer is ready for pickup.",
        ),
    ),
}


def _build(corpus):
    corpus.mkdir()
    articles = {
        f"{pmcid}.xml": jats(pmcid=pmcid, title=title, abstract=abstract, paragraphs=paragraphs)
        for pmcid, (title, abstract, paragraphs) in PAPERS.items()
    }
    write_tar(corpus / "examples.tar", articles)
    # Keep the answer and distractor separate, without text repeated by overlap.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "litkit",
            "--build-only",
            "--faiss-writer",
            "--tar-dir",
            str(corpus),
            "--stage1-mode",
            "specter2",
            "--papers-index",
            "flat",
            "--chunks-index",
            "flat",
            "--chunk-target-chars",
            "80",
            "--chunk-min-chars",
            "1",
            "--chunk-overlap",
            "0",
            "--embed-devices",
            "cpu",
        ],
        check=True,
    )


def _search(query, mode):
    args = ["search-passages", query, "--mode", mode, "--limit", str(LIMIT), "--json"]
    if mode == "hybrid":
        args.extend(["--top-papers", str(TOP_PAPERS), "--embed-devices", "cpu"])

    # Observe the actual shortlist after the sparse-index fallback. A document
    # missing from the final ten hits may still have passed paper selection.
    shortlist, semantic_ids = None, set()
    original = progressive._semantic_passage_search

    def observe(*args, **kwargs):
        nonlocal shortlist, semantic_ids
        hits, shortlist = original(*args, **kwargs)
        semantic_ids = {cid for cid, _, _ in hits}
        return hits, shortlist

    with (
        patch.object(progressive, "_semantic_passage_search", observe),
        redirect_stdout(io.StringIO()) as output,
    ):
        assert maybe_dispatch_progressive_cli(args) == 0
    return json.loads(output.getvalue())["results"], shortlist, semantic_ids


def _miss(query, expected, paper_id, chunk_id, mode, shortlist, semantic_ids):
    if mode == "exact":
        terms = progressive.extract_exact_terms(query)
        matches, _ = progressive._score_exact_text(expected, terms)
        return "no exact term overlap" if not matches else "unknown"
    if shortlist is None:
        return "unknown"
    if paper_id not in shortlist:
        return "document excluded"
    if chunk_id in semantic_ids:
        return "passage ranking"
    return "unknown"


@pytest.mark.slow
@pytest.mark.skipif(not REAL_HF_HOME, reason="set LITKIT_TEST_HF_HOME to the offline model cache")
def test_known_passage_retrieval(isolated_env, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("HF_HOME", REAL_HF_HOME)
    monkeypatch.setenv("LITKIT_FORCE_DEVICE", "cpu")
    monkeypatch.setenv("LITKIT_QUIET", "1")
    _build(tmp_path / "corpus")
    with closing(sqlite3.connect(isolated_env / "sqlite/litkit.sqlite3")) as db:
        papers = dict(db.execute("SELECT pmcid, id FROM papers"))
        chunks = {
            (pid, text): cid
            for pid, text, cid in db.execute(
                "SELECT paper_id, text, id FROM chunks WHERE in_index=1"
            )
        }
        print(db.execute("SELECT settings FROM build_sources").fetchone()[0])

    print(
        f"Documents={len(papers)} chunks={len(chunks)} limit={LIMIT} diagnostic top_papers={TOP_PAPERS}"
    )
    assert TOP_PAPERS < len(papers) == len(PAPERS)
    for case in (SPECTRUM, LOANS):
        pid = papers[case.pmcid]
        target = chunks.get((pid, case.expected))
        other = chunks.get((pid, case.distractor))
        assert target is not None, f"Missing indexed passage for {case.pmcid}: {case.expected}"
        assert (
            other is not None and target != other
        ), f"Missing separate distractor for {case.pmcid}"
        for query in (case.direct, case.paraphrase):
            for mode in ("exact", "hybrid"):
                hits, shortlist, semantic_ids = _search(query, mode)
                ranks = {hit["chunk_id"]: rank for rank, hit in enumerate(hits, 1)}
                candidate = (
                    "n/a"
                    if mode == "exact"
                    else (pid in shortlist if shortlist is not None else "unknown")
                )
                outcome = ranks.get(target) or _miss(
                    query, case.expected, pid, target, mode, shortlist, semantic_ids
                )
                print(
                    f"{case.pmcid} {query!r} {mode} candidate={candidate} "
                    f"paper_returned={any(hit['paper_id'] == pid for hit in hits)} "
                    f"target={outcome} distractor={ranks.get(other, 'miss')}"
                )
                if mode == "hybrid":
                    assert shortlist is not None and len(shortlist) == TOP_PAPERS
                    assert candidate is True, outcome
                # Check passage identity without pinning model-dependent ranks.
                if mode == "hybrid" or query == case.direct:
                    assert target in ranks, outcome
                if query == case.direct:
                    assert ranks[target] < ranks.get(other, LIMIT + 1)
    assert len(chunks) == 4 * len(papers)
