"""Tests for ADR 0006 progressive retrieval APIs and legacy read-only compatibility."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import faiss
import pytest

from conftest import SCHEMA_0_3_33, FakeEmbedder
from litkit.db import init_db
from litkit.index import flat_ip_index
from litkit.retrieval import (
    AmbiguousIdentifierError,
    StaleHandleError,
    build_chunks_fts,
    extract_exact_terms,
    format_citation_handle,
    get_chunk_context,
    get_chunks,
    get_paper,
    search_papers,
    search_passages,
)


def _populate_rich_corpus(tmp_path: Path):
    """Create a populated SQLite DB + flat FAISS paper/chunk indexes for testing."""
    db_path = tmp_path / "sqlite" / "litkit.sqlite3"
    paper_idx_path = tmp_path / "indices" / "papers.faiss"
    chunk_idx_path = tmp_path / "indices" / "chunks.faiss"
    paper_idx_path.parent.mkdir(parents=True, exist_ok=True)

    conn = init_db(db_path)
    papers_data = [
        (
            "doc-kras",
            "10001",
            "PMC200001",
            "10.1038/s41586-021-00001-1",
            2021,
            "Hlavacek, William S.; Chylek, Lily A.",
            "Nature",
            "KRAS G12C covalent inhibition kinetics",
            "We quantify KRAS G12C binding and SOS1 exchange kinetics including k_off and Kd.",
            None,
        ),
        (
            "doc-shp2",
            "10002",
            "PMC200002",
            "10.1016/j.cell.2023.02.005",
            2023,
            "Smith, Jane; Doe, Alex",
            "Cell",
            "Allosteric SHP-2 inhibition in RTK signaling",
            "SHP–2 phosphatase regulation via pTyr motifs in receptor tyrosine kinase pathways.",
            None,
        ),
        (
            "doc-pdf",
            "",
            "",
            None,
            2019,
            "Consortium, Biophysics",
            None,
            "Internal Assay Protocol",
            "Standard operating procedure for surface plasmon resonance assays.",
            "protocols/spr_guide.pdf",
        ),
    ]

    paper_ids: list[int] = []
    paper_texts: list[str] = []
    for row in papers_data:
        cur = conn.execute(
            "INSERT INTO papers(doc_id, pmid, pmcid, doi, year, authors, journal, title, abstract, source_path, in_index) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,1)",
            row,
        )
        paper_ids.append(cur.lastrowid)
        paper_texts.append(f"{row[7]} {row[8]}")

    p_kras, p_shp2, p_pdf = paper_ids

    chunks_data = [
        # KRAS paper (ords -1..4)
        (p_kras, -1, "KRAS G12C covalent inhibition kinetics. Abstract summary.", None, "Abstract"),
        (
            p_kras,
            0,
            "Mutant KRAS G12C drives oncogenesis via constitutive GTP loading.",
            None,
            "Introduction",
        ),
        (
            p_kras,
            1,
            "SPR assays measured Kd = 12 nM and k_off = 0.004 s^-1 for the G12C inhibitor.",
            None,
            "Methods > SPR Assay",
        ),
        (
            p_kras,
            2,
            "SOS1 guanine nucleotide exchange activity was inhibited in G12C cells.",
            None,
            "Results",
        ),
        (
            p_kras,
            3,
            "Table 2: Kinetic Parameters\n| Variant | Kd (nM) | k_off (s^-1) |\n| --- | --- | --- |\n| G12C | 12 | 0.004 |",
            None,
            "Table 2",
        ),
        (
            p_kras,
            4,
            "Discussion of metabolic breakdown and 21 kDa GTPase mass without dissociation constant.",
            None,
            "Discussion",
        ),
        # SHP-2 paper (ords -1..2)
        (p_shp2, -1, "Allosteric SHP-2 inhibition in RTK signaling.", None, "Abstract"),
        (
            p_shp2,
            0,
            "SHP–2 binds pTyr peptides with high specificity; kick_off controls showed no drift.",
            None,
            "Methods",
        ),
        (
            p_shp2,
            1,
            "Dual inhibition of SHP-2 and SOS1 synergistically suppresses MAPK phosphorylation.",
            None,
            "Results",
        ),
        # PDF protocol (ords -1..2)
        (p_pdf, -1, "Internal Assay Protocol for SPR.", None, "Abstract"),
        (
            p_pdf,
            0,
            "Buffer preparation on page 3 for receptor binding rate constant measurements.",
            3,
            "Methods",
        ),
        (p_pdf, 1, "Calibration table on page 6 summarizing instrument drift.", 6, "Table 1"),
    ]

    chunk_ids: list[int] = []
    chunk_texts: list[str] = []
    for pid, ord_i, text, page, section in chunks_data:
        cur = conn.execute(
            "INSERT INTO chunks(paper_id, ord, text, page, section, in_index) VALUES (?,?,?,?,?,1)",
            (pid, ord_i, text, page, section),
        )
        chunk_ids.append(cur.lastrowid)
        chunk_texts.append(text)

    conn.commit()
    conn.close()

    embedder = FakeEmbedder(dim=32)

    p_idx = faiss.IndexIDMap2(flat_ip_index(32))
    xp = embedder.encode(paper_texts)
    faiss.normalize_L2(xp)
    import numpy as np

    p_idx.add_with_ids(xp, np.asarray(paper_ids, dtype="int64"))
    faiss.write_index(p_idx, str(paper_idx_path))

    c_idx = faiss.IndexIDMap2(flat_ip_index(32))
    xc = embedder.encode(chunk_texts)
    faiss.normalize_L2(xc)
    c_idx.add_with_ids(xc, np.asarray(chunk_ids, dtype="int64"))
    faiss.write_index(c_idx, str(chunk_idx_path))

    return {
        "db_path": db_path,
        "paper_index_path": paper_idx_path,
        "chunk_index_path": chunk_idx_path,
        "embedder": embedder,
        "paper_ids": {"kras": p_kras, "shp2": p_shp2, "pdf": p_pdf},
    }


# --------------------------------------------------------------------------- exact tokens


def test_extract_exact_terms_preserves_biochemical_tokens_and_phrases():
    assert extract_exact_terms("G12C SOS1 SHP-2 k_off Kd pTyr") == [
        "g12c",
        "sos1",
        "shp-2",
        "k_off",
        "kd",
        "ptyr",
    ]
    assert extract_exact_terms('"rate constant" for Kd and SHP–2') == [
        "rate constant",
        "kd",
        "shp-2",
    ]
    # Stopwords are dropped when specific tokens exist, but a sole short query stays.
    assert extract_exact_terms("what is Kd") == ["kd"]
    assert extract_exact_terms("in") == ["in"]


# --------------------------------------------------------------------------- search_papers


def test_search_papers_metadata_filters_and_modes(tmp_path):
    env = _populate_rich_corpus(tmp_path)
    db_path = env["db_path"]

    # Unfiltered listing returns all papers ordered by year DESC.
    all_papers = search_papers(db_path=db_path, limit=10)
    assert [p["year"] for p in all_papers] == [2023, 2021, 2019]
    assert all_papers[0]["chunk_count"] == 3
    assert all_papers[1]["chunk_count"] == 6
    assert all_papers[2]["citation_handle"] == "file:protocols/spr_guide.pdf"

    # Year range filter
    recent = search_papers(filters={"year_from": 2021, "year_to": 2022}, db_path=db_path)
    assert [p["pmcid"] for p in recent] == ["PMC200001"]

    # Author filter matches surname, given+surname, and surname+given
    for author_q in ("Hlavacek", "William Hlavacek", "Hlavacek, William"):
        hits = search_papers(filters={"author": author_q}, db_path=db_path)
        assert [p["pmcid"] for p in hits] == ["PMC200001"]

    # DOI filter accepts bare DOI and doi.org URL (case-insensitive)
    for doi_q in (
        "10.1038/s41586-021-00001-1",
        "https://doi.org/10.1038/S41586-021-00001-1",
        "doi:10.1038/s41586-021-00001-1",
    ):
        hits = search_papers(filters={"doi": doi_q}, db_path=db_path)
        assert [p["pmcid"] for p in hits] == ["PMC200001"]

    # PMCID filter
    hits = search_papers(filters={"pmcid": "pmc200002"}, db_path=db_path)
    assert [p["pmid"] for p in hits] == ["10002"]

    # Lexical query search
    lex = search_papers("KRAS G12C", db_path=db_path, mode="lexical")
    assert [p["pmcid"] for p in lex] == ["PMC200001"]
    assert lex[0]["score"] > 0

    # Semantic & hybrid Stage-1 query search with filters
    sem = search_papers(
        "SHP-2 phosphatase",
        db_path=db_path,
        paper_index_path=env["paper_index_path"],
        embedder=env["embedder"],
        mode="semantic",
        limit=2,
    )
    assert sem[0]["pmcid"] == "PMC200002"

    hyb = search_papers(
        "KRAS G12C kinetics",
        filters={"year_from": 2020},
        db_path=db_path,
        paper_index_path=env["paper_index_path"],
        embedder=env["embedder"],
        mode="hybrid",
        limit=5,
    )
    assert hyb[0]["pmcid"] == "PMC200001"
    assert all(p["year"] >= 2020 for p in hyb)

    # Unknown filter key fails loudly
    with pytest.raises(ValueError, match="Unknown filter"):
        search_papers(filters={"bogus": 1}, db_path=db_path)

    # max_chars bounds payload
    bounded = search_papers(db_path=db_path, max_chars=40)
    assert len(bounded) == 1
    assert bounded[0].get("truncated") is True
    assert len(bounded[0]["title"]) + len(bounded[0]["abstract"]) <= 40


# --------------------------------------------------------------------------- search_passages


@pytest.mark.parametrize("use_fts5", [False, True])
def test_search_passages_exact_biochemical_tokens_and_boundaries(tmp_path, use_fts5):
    env = _populate_rich_corpus(tmp_path)
    db_path = env["db_path"]

    if use_fts5:
        with sqlite3.connect(db_path) as conn:
            count = build_chunks_fts(conn)
            conn.commit()
        assert count == 12

    # Kd must match "Kd = 12 nM" and table "Kd (nM)", NOT "breakdown" or "kDa"!
    kd_hits = search_passages("Kd", mode="exact", db_path=db_path, limit=10)
    assert len(kd_hits) == 2
    assert all("breakdown" not in h["text"] and "kDa" not in h["text"] for h in kd_hits)
    assert {h["section"] for h in kd_hits} == {"Methods > SPR Assay", "Table 2"}

    # k_off must match "k_off", NOT "kick_off"!
    koff_hits = search_passages("k_off", mode="exact", db_path=db_path, limit=10)
    assert len(koff_hits) == 2
    assert all("kick_off" not in h["text"] for h in koff_hits)

    # SHP-2 matches both ASCII hyphen and en-dash SHP–2!
    shp_hits = search_passages("SHP-2", mode="exact", db_path=db_path, limit=10)
    assert len(shp_hits) == 3
    assert any("SHP–2" in h["text"] for h in shp_hits)

    # pTyr matches mixed-case 4-char token
    ptyr_hits = search_passages("pTyr", mode="exact", db_path=db_path, limit=10)
    assert len(ptyr_hits) == 1
    assert ptyr_hits[0]["section"] == "Methods"

    # Multi-token query ranks chunks matching ALL tokens first
    multi = search_passages("G12C k_off Kd", mode="exact", db_path=db_path, limit=10)
    assert {multi[0]["section"], multi[1]["section"]} == {"Methods > SPR Assay", "Table 2"}

    # Quoted phrase search
    phrase = search_passages('"rate constant"', mode="exact", db_path=db_path, limit=10)
    assert len(phrase) == 1
    assert phrase[0]["citation_handle"] == "file:protocols/spr_guide.pdf#p:3"


def test_search_passages_section_filter_modes_and_bounds(tmp_path):
    env = _populate_rich_corpus(tmp_path)
    db_path = env["db_path"]

    # Section filtering in exact mode ("Methods" matches both "Methods" and "Methods > SPR Assay")
    methods_only = search_passages("G12C", mode="exact", section="Methods", db_path=db_path)
    assert len(methods_only) == 1
    assert methods_only[0]["section"] == "Methods > SPR Assay"
    assert methods_only[0]["citation_handle"] == "pmcid:PMC200001#chunk:1"

    table_only = search_passages("G12C", mode="exact", section="Table 2", db_path=db_path)
    assert len(table_only) == 1
    assert table_only[0]["section"] == "Table 2"

    # Semantic mode (with section filter)
    sem = search_passages(
        "SOS1 MAPK phosphorylation",
        mode="semantic",
        section="Results",
        db_path=db_path,
        paper_index_path=env["paper_index_path"],
        chunk_index_path=env["chunk_index_path"],
        paper_embedder=env["embedder"],
        chunk_embedder=env["embedder"],
        limit=5,
    )
    assert sem
    assert all(h["section"] == "Results" for h in sem)
    assert all(h["match_type"] == "semantic" for h in sem)

    # Hybrid mode fuses semantic + exact
    hyb = search_passages(
        "KRAS G12C k_off",
        mode="hybrid",
        db_path=db_path,
        paper_index_path=env["paper_index_path"],
        chunk_index_path=env["chunk_index_path"],
        paper_embedder=env["embedder"],
        chunk_embedder=env["embedder"],
        limit=5,
    )
    assert hyb
    assert hyb[0]["paper_id"] == env["paper_ids"]["kras"]
    assert any(h["match_type"] == "hybrid" for h in hyb)

    # max_chars strictly bounds returned text length
    bounded = search_passages("G12C", mode="exact", db_path=db_path, limit=10, max_chars=90)
    assert len(bounded) >= 1
    assert sum(len(h["text"]) for h in bounded) <= 90


def test_hybrid_exact_half_searches_the_stage1_shortlist(tmp_path):
    """Hybrid matches exact tokens only in shortlisted papers; exact mode searches all.

    Without the shortlist, every hybrid query scans every chunk in the corpus.
    """
    env = _populate_rich_corpus(tmp_path)
    p_kras, p_shp2 = env["paper_ids"]["kras"], env["paper_ids"]["shp2"]
    query = "KRAS G12C covalent inhibition kinetics SHP-2"
    common = dict(
        db_path=env["db_path"],
        paper_index_path=env["paper_index_path"],
        chunk_index_path=env["chunk_index_path"],
        paper_embedder=env["embedder"],
        chunk_embedder=env["embedder"],
        min_chunks_per_paper=0,
        limit=10,
    )

    shortlisted = search_passages(query, mode="hybrid", top_papers=1, **common)
    assert shortlisted
    assert {h["paper_id"] for h in shortlisted} == {p_kras}

    # With no shortlist (top_papers=0) the exact half covers the whole corpus.
    unrestricted = search_passages(query, mode="hybrid", top_papers=0, **common)
    assert any(h["paper_id"] == p_shp2 and h["match_type"] != "semantic" for h in unrestricted)

    exact = search_passages(query, mode="exact", db_path=env["db_path"], limit=10)
    assert p_shp2 in {h["paper_id"] for h in exact}


def test_hybrid_paper_search_reranks_a_semantic_shortlist(tmp_path, monkeypatch):
    """Hybrid search_papers runs the lexical match on the semantic shortlist only.

    A lexical scan of every paper costs about a minute per query at PMC-OA scale.
    """
    import litkit.retrieval.progressive as progressive

    env = _populate_rich_corpus(tmp_path)
    semantic, lexical = [], []
    real_semantic = progressive._semantic_paper_search
    real_lexical = progressive._lexical_paper_search

    def semantic_spy(*args, **kwargs):
        hits = real_semantic(*args, **kwargs)
        semantic.append({pid for pid, _ in hits})
        return hits

    def lexical_spy(*args, **kwargs):
        lexical.append(kwargs.get("paper_ids"))
        return real_lexical(*args, **kwargs)

    monkeypatch.setattr(progressive, "_semantic_paper_search", semantic_spy)
    monkeypatch.setattr(progressive, "_lexical_paper_search", lexical_spy)
    hits = search_papers(
        "KRAS G12C covalent inhibition kinetics",
        mode="hybrid",
        db_path=env["db_path"],
        paper_index_path=env["paper_index_path"],
        embedder=env["embedder"],
    )
    assert hits and hits[0]["paper_id"] == env["paper_ids"]["kras"]
    assert len(semantic) == 1 and semantic[0]
    assert lexical == [semantic[0]]

    # Lexical mode still searches every paper.
    lexical.clear()
    search_papers("SHP-2", mode="lexical", db_path=env["db_path"])
    assert lexical == [None]

    # A filter bounds the scan itself: a narrow one may match no paper among the
    # nearest neighbours, so the lexical half searches every filtered paper.
    lexical.clear()
    hits = search_papers(
        "SHP-2",
        mode="hybrid",
        author="Smith",
        db_path=env["db_path"],
        paper_index_path=env["paper_index_path"],
        embedder=env["embedder"],
    )
    assert lexical == [None]
    assert [h["paper_id"] for h in hits] == [env["paper_ids"]["shp2"]]


@pytest.mark.parametrize(
    "identifier",
    [
        "PMC200001",
        "pmcid:pmc200001",
        "pmid:10001",
        "10.1038/S41586-021-00001-1",
        "doi:10.1038/s41586-021-00001-1",
    ],
)
def test_identifier_lookups_use_paper_indexes(tmp_path, identifier):
    """PMCID, PMID and DOI lookups must not scan the papers table (millions of rows)."""
    env = _populate_rich_corpus(tmp_path)
    conn = sqlite3.connect(env["db_path"])
    statements: list[str] = []
    conn.set_trace_callback(statements.append)
    try:
        paper = get_paper(identifier, conn=conn, limit=0)
        assert paper is not None and paper["paper_id"] == env["paper_ids"]["kras"]
        conn.set_trace_callback(None)
        lookups = [sql for sql in statements if "FROM papers p WHERE" in sql]
        assert lookups
        for sql in lookups:
            plan = " ".join(row[-1] for row in conn.execute("EXPLAIN QUERY PLAN " + sql))
            assert "SCAN p" not in plan, (sql, plan)
    finally:
        conn.close()


# --------------------------------------------------------------------------- get_chunk_context


def test_get_chunk_context_windowing_bounds_and_identifiers(tmp_path):
    env = _populate_rich_corpus(tmp_path)
    db_path = env["db_path"]
    p_kras = env["paper_ids"]["kras"]

    # Middle chunk with window=2 -> ords 0, 1, 2, 3, 4
    ctx = get_chunk_context(p_kras, 2, window=2, db_path=db_path)
    assert ctx is not None
    assert [c["ord"] for c in ctx["chunks"]] == [0, 1, 2, 3, 4]
    assert [c["is_target"] for c in ctx["chunks"]] == [False, False, True, False, False]
    assert ctx["has_prev"] is True  # ord -1 exists before 0
    assert ctx["has_next"] is False  # ord 4 is max_ord
    assert ctx["doi"] == "10.1038/s41586-021-00001-1"

    # Lookup by PMCID string with window=1 at boundary ord=-1
    ctx_edge = get_chunk_context("PMC200001", -1, window=1, db_path=db_path)
    assert ctx_edge is not None
    assert [c["ord"] for c in ctx_edge["chunks"]] == [-1, 0]
    assert ctx_edge["has_prev"] is False
    assert ctx_edge["has_next"] is True

    # max_chars keeps target chunk first and drops distant neighbors
    ctx_small = get_chunk_context(p_kras, 2, window=2, db_path=db_path, max_chars=120)
    assert ctx_small is not None
    assert any(c["is_target"] for c in ctx_small["chunks"])
    assert sum(len(c["text"]) for c in ctx_small["chunks"]) <= 120
    assert ctx_small.get("truncated") is True

    # Missing paper or missing ord returns None
    assert get_chunk_context(999999, 0, db_path=db_path) is None
    assert get_chunk_context(p_kras, 99, db_path=db_path) is None


# --------------------------------------------------------------------------- get_paper


def test_get_paper_identifiers_sections_and_tables(tmp_path):
    env = _populate_rich_corpus(tmp_path)
    db_path = env["db_path"]
    p_kras = env["paper_ids"]["kras"]

    # Resolve by paper_id, pmcid, pmid, doi (bare + URL), and citation handle
    for ident in (
        p_kras,
        str(p_kras),
        "PMC200001",
        "pmcid:PMC200001#chunk:2",
        "10001",
        "10.1038/s41586-021-00001-1",
        "https://doi.org/10.1038/s41586-021-00001-1",
    ):
        paper = get_paper(ident, db_path=db_path)
        assert paper is not None
        assert paper["paper_id"] == p_kras
        assert paper["year"] == 2021
        assert paper["journal"] == "Nature"
        assert "Hlavacek" in paper["authors"]
        assert paper["available_sections"] == [
            "Abstract",
            "Introduction",
            "Methods > SPR Assay",
            "Results",
            "Table 2",
            "Discussion",
        ]
        assert [c["ord"] for c in paper["chunks"]] == [-1, 0, 1, 2, 3, 4]

    # Resolve by source_path (full and basename)
    for ident in ("protocols/spr_guide.pdf", "spr_guide.pdf", "file:protocols/spr_guide.pdf#p:3"):
        pdf = get_paper(ident, db_path=db_path)
        assert pdf is not None
        assert pdf["source_path"] == "protocols/spr_guide.pdf"

    # Section filtering
    methods = get_paper("PMC200001", sections="Methods", db_path=db_path)
    assert methods is not None
    assert [c["section"] for c in methods["chunks"]] == ["Methods > SPR Assay"]

    multi_sec = get_paper("PMC200001", sections=["Introduction", "Results"], db_path=db_path)
    assert multi_sec is not None
    assert [c["section"] for c in multi_sec["chunks"]] == ["Introduction", "Results"]

    # include_tables=False excludes table chunks
    no_tables = get_paper("PMC200001", include_tables=False, db_path=db_path)
    assert no_tables is not None
    assert all(not c["is_table"] for c in no_tables["chunks"])
    assert "Table 2" not in [c["section"] for c in no_tables["chunks"]]

    # limit and max_chars
    limited = get_paper("PMC200001", limit=2, db_path=db_path)
    assert limited is not None
    assert len(limited["chunks"]) == 2
    assert limited.get("truncated") is True

    assert get_paper("PMC999999", db_path=db_path) is None


def test_checked_handle_tracks_full_source_across_reindex(tmp_path, capsys):
    from litkit.retrieval.cli_commands import maybe_dispatch_progressive_cli

    path = _populate_rich_corpus(tmp_path)["db_path"]
    hits = search_passages("G12C", mode="exact", db_path=path, max_chars=8)
    hit = hits[0]
    saved = hit["evidence_handle"]
    center = get_chunk_context(saved, hit["ord"], window=0, db_path=path)["chunks"][0]
    assert center["evidence_handle"] == saved and len(center["text"]) > 8
    with pytest.raises(ValueError, match="ordinal"):
        get_chunk_context(saved, hit["ord"] + 1, db_path=path)
    conn = sqlite3.connect(path)
    try:
        conn.execute("UPDATE chunks SET ord=80 WHERE id=?", (hit["chunk_id"],))
        with pytest.raises(StaleHandleError) as moved:
            get_paper(saved, conn=conn)
        assert conn.in_transaction
        conn.commit()
        replacement = moved.value.replacement
        assert (
            replacement
            and get_chunk_context(replacement, 80, conn=conn)["chunks"][0]["text"] == center["text"]
        )
        assert not conn.in_transaction
        capsys.readouterr()
        with pytest.raises(SystemExit) as exited:
            maybe_dispatch_progressive_cli(
                ["get-paper", saved, "--workspace", str(tmp_path), "--json"]
            )
        assert exited.value.code == 5
        error = json.loads(capsys.readouterr().err)["error"]
        assert error["code"] == "stale_handle" and error["remedies"] == [
            {"kind": "use_handle", "handle": replacement}
        ]
        conn.execute("UPDATE chunks SET text='different' WHERE id=?", (hit["chunk_id"],))
        with pytest.raises(StaleHandleError) as changed:
            get_paper(saved, conn=conn)
        assert changed.value.replacement is None
    finally:
        conn.close()


# --------------------------------------------------------------------------- legacy read-only DB


def test_progressive_apis_work_on_readonly_legacy_db_without_new_columns(tmp_path):
    """Legacy pre-0.3.34 DB opened read-only must work cleanly without schema mutation."""
    db_path = tmp_path / "legacy.sqlite3"
    raw = sqlite3.connect(db_path)
    raw.executescript(
        SCHEMA_0_3_33
        + """
        INSERT INTO papers(pmid, pmcid, title, abstract, in_index)
        VALUES ('900001', 'PMC100001', 'Legacy KRAS study', 'G12C mutant analysis.', 1);
        INSERT INTO chunks(paper_id, ord, text, in_index)
        VALUES (1, -1, 'Legacy KRAS study G12C mutant analysis.', 1);
        INSERT INTO chunks(paper_id, ord, text, in_index)
        VALUES (1, 0, 'Measured k_off = 0.01 and Kd = 5 nM for G12C.', 1);
        INSERT INTO chunks(paper_id, ord, text, in_index)
        VALUES (1, 1, 'Follow-up experiment with SOS1.', 1);
        """
    )
    raw.commit()
    raw.close()

    # Open strictly read-only
    with sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True) as ro:
        chunks = get_chunks(ro, [2])
        assert chunks[0]["doi"] is None
        assert chunks[0]["year"] is None
        assert chunks[0]["section"] is None

        papers = search_papers("G12C", conn=ro)
        assert len(papers) == 1
        assert papers[0]["pmcid"] == "PMC100001"
        assert papers[0]["doi"] is None
        assert papers[0]["year"] is None

        # Filtering on missing columns returns empty cleanly (no OperationalError)
        with pytest.warns(UserWarning, match="lacks publication types"):
            assert search_papers(types="review", conn=ro) == []
        warnings = []
        assert (
            search_passages(
                "KRAS", exclude_types="review", mode="exact", conn=ro, result_warnings=warnings
            )
            == []
        )
        assert len(warnings) == 1 and "publication types" in warnings[0]
        assert search_papers(filters={"year_from": 2020}, conn=ro) == []
        assert search_papers(filters={"author": "Smith"}, conn=ro) == []
        assert search_papers(filters={"doi": "10.1/a"}, conn=ro) == []

        hits = search_passages("k_off", mode="exact", conn=ro)
        assert len(hits) == 1
        assert hits[0]["ord"] == 0
        assert hits[0]["section"] is None
        assert hits[0]["citation_handle"] == "pmcid:PMC100001#chunk:0"

        # Section filter on legacy DB returns empty cleanly
        assert search_passages("k_off", mode="exact", section="Methods", conn=ro) == []

        ctx = get_chunk_context(1, 0, window=1, conn=ro)
        assert ctx is not None
        assert [c["ord"] for c in ctx["chunks"]] == [-1, 0, 1]

        paper = get_paper("PMC100001", conn=ro)
        assert paper is not None
        assert paper["title"] == "Legacy KRAS study"
        assert len(paper["chunks"]) == 3
        assert json.dumps(paper)

    # Confirm migration upgrades legacy DB in place without losing data or in_index flags
    migrated = init_db(db_path)
    try:
        paper_cols = {r[1] for r in migrated.execute("PRAGMA table_info(papers)")}
        chunk_cols = {r[1] for r in migrated.execute("PRAGMA table_info(chunks)")}
        assert {"doi", "year", "authors", "journal"} <= paper_cols
        assert "section" in chunk_cols
        assert migrated.execute("SELECT title, in_index FROM papers WHERE id = 1").fetchone() == (
            "Legacy KRAS study",
            1,
        )
    finally:
        migrated.close()


def test_format_citation_handle_precedence():
    assert (
        format_citation_handle(1, 14, pmcid="PMC12345", doi="10.1/x") == "pmcid:PMC12345#chunk:14"
    )
    assert format_citation_handle(1, 4, doi="10.1/x", pmid="99") == "pmid:99#chunk:4"
    # A DOI can belong to two papers, so it never forms a handle.
    assert format_citation_handle(5, 4, doi="10.1/x") == "paper:5#chunk:4"
    assert format_citation_handle(1, 2, pmid="99") == "pmid:99#chunk:2"
    assert format_citation_handle(1, 2, source_path="paper.pdf", page=6) == "file:paper.pdf#p:6"
    assert format_citation_handle(1, 2, source_path="notes.md") == "file:notes.md#chunk:2"
    assert format_citation_handle(7, 0) == "paper:7#chunk:0"


def test_handles_resolve_to_their_own_paper_when_papers_share_a_doi(tmp_path):
    """A PMC article and its PubMed record can share a DOI but are separate rows."""
    db_path = tmp_path / "litkit.sqlite3"
    conn = init_db(db_path)
    conn.execute(
        "INSERT INTO papers(id, doc_id, pmid, pmcid, doi, title) "
        "VALUES (1, 'a', '', 'PMC1', '10.1/shared', 'PMC article')"
    )
    conn.execute(
        "INSERT INTO papers(id, doc_id, pmid, pmcid, doi, title) "
        "VALUES (2, 'b', '900006', '', '10.1/shared', 'PubMed record')"
    )
    conn.execute(
        "INSERT INTO papers(id, doc_id, pmid, pmcid, doi, title) "
        "VALUES (3, 'c', '', '', '10.1/shared', 'Untracked copy')"
    )
    for pid in (1, 2, 3):
        conn.execute(
            "INSERT INTO chunks(paper_id, ord, text) VALUES (?, 0, ?)", (pid, f"text of {pid}")
        )
    conn.commit()
    conn.close()

    hits = search_passages("text", mode="exact", db_path=db_path, limit=10)
    assert len(hits) == 3
    for hit in hits:
        ctx = get_chunk_context(hit["citation_handle"], 0, window=0, db_path=db_path)
        assert ctx is not None and ctx["paper_id"] == hit["paper_id"], hit["citation_handle"]
        assert ctx["chunks"][0]["text"] == hit["text"]
        paper = get_paper(hit["citation_handle"], db_path=db_path)
        assert paper is not None and paper["paper_id"] == hit["paper_id"]


def test_ambiguous_lookup_and_literal_hash_in_source(tmp_path, capsys):
    from litkit.retrieval.cli_commands import maybe_dispatch_progressive_cli

    workspace = tmp_path
    db_path = workspace / "sqlite" / "litkit.sqlite3"
    db_path.parent.mkdir()
    conn = init_db(db_path)
    for pid, path in enumerate(("a/notes#1.txt", "b/notes#1.txt"), start=1):
        conn.execute(
            "INSERT INTO papers(id, doc_id, doi, source_path) VALUES (?, ?, '10.1/shared', ?)",
            (pid, path, path),
        )
        conn.execute("INSERT INTO chunks(paper_id, ord, text) VALUES (?, -1, ?)", (pid, path))
    conn.commit()
    conn.close()
    ctx = get_chunk_context("file:b/notes#1.txt#chunk:-1", -1, db_path=db_path)
    assert ctx["paper_id"] == 2 and ctx["chunks"][0]["text"] == "b/notes#1.txt"
    for identifier in ("doi:10.1/shared", "file:notes#1.txt", "notes#1.txt"):
        with pytest.raises(AmbiguousIdentifierError) as raised:
            get_paper(identifier, db_path=db_path)
        assert raised.value.candidates == ["paper:1", "paper:2"]
    capsys.readouterr()  # Discard SQLite's initialization message from fixture setup.
    for command in (["chunk-context", "file:notes#1.txt", "-1"], ["get-paper", "doi:10.1/shared"]):
        with pytest.raises(SystemExit) as exited:
            maybe_dispatch_progressive_cli([*command, "--workspace", str(workspace), "--json"])
        assert exited.value.code == 5
        out, err = capsys.readouterr()
        assert out == ""
        error = json.loads(err)["error"]
        assert error["code"] == "ambiguous_identifier"
        assert error["details"] == {"identifier": command[1], "candidates": ["paper:1", "paper:2"]}

    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE papers SET source_path='reports/report.pdf'")
    conn.execute("UPDATE chunks SET page=2")
    conn.commit()
    conn.close()
    papers = search_papers(db_path=db_path)
    assert {r["citation_handle"] for r in papers} == {"paper:1", "paper:2"}
    hits = search_passages("notes", mode="exact", db_path=db_path)
    assert len(hits) == 2
    for hit in hits:
        pid = hit["paper_id"]
        saved = hit["evidence_handle"]
        assert get_paper(saved, db_path=db_path)["paper_id"] == pid
        assert hit["source_path"] == "reports/report.pdf" and hit["page"] == 2
        assert hit["citation_handle"] == f"paper:{pid}#chunk:-1"
        paper = get_paper(hit["citation_handle"], db_path=db_path)
        assert paper["citation_handle"] == f"paper:{pid}"
        assert paper["chunks"][0]["citation_handle"] == hit["citation_handle"]
        ctx = get_chunk_context(hit["citation_handle"], -1, window=0, db_path=db_path)
        assert ctx["citation_handle"] == f"paper:{pid}"
        assert (
            ctx["chunks"][0]["text"] == hit["text"]
            and ctx["chunks"][0]["citation_handle"] == hit["citation_handle"]
        )

    with sqlite3.connect(db_path) as db:
        db.execute("UPDATE papers SET doc_id='replacement' WHERE id=?", (pid,))
        with pytest.raises(StaleHandleError):
            get_paper(saved, conn=db)


def test_build_fts_command_tracks_replacements_and_rollback(tmp_path, monkeypatch, capsys):
    import sys
    from contextlib import closing

    from litkit.cli import main
    from litkit.db.connection import connect_db

    db_path = _populate_rich_corpus(tmp_path)["db_path"]
    monkeypatch.setattr(sys, "argv", ["litkit", "build-fts", "--workspace", str(tmp_path)])
    main()
    assert "Indexed 12 passages" in capsys.readouterr().out
    with closing(connect_db(db_path)) as conn:
        row_id, paper_id = conn.execute("SELECT id,paper_id FROM chunks LIMIT 1").fetchone()
        conn.execute(
            "UPDATE chunks SET text='βＧ１２Ｃγ test-one rate\u2028constant' WHERE id=?", (row_id,)
        )
        conn.commit()

        def hits(query):
            return {row["chunk_id"] for row in search_passages(query, mode="exact", conn=conn)}

        assert row_id in hits("G12C")
        assert row_id in hits("one")
        assert row_id in hits('"rate constant"')
        conn.execute("DELETE FROM chunks WHERE id=?", (row_id,))
        new_id = conn.execute(
            "INSERT INTO chunks(paper_id,ord,text) VALUES (?,150,'othermarker')", (paper_id,)
        ).lastrowid
        assert row_id not in hits("G12C")
        assert hits("othermarker") == {new_id}
        conn.rollback()
        assert row_id in hits("G12C")
        assert hits("othermarker") == set()
        from litkit.retrieval.progressive import _exact_passage_search

        sql = []
        conn.set_trace_callback(sql.append)
        scoped = _exact_passage_search(
            conn,
            "G12C",
            requested_sections=[],
            filter_clauses=[],
            filter_params={},
            limit=3,
            paper_ids={paper_id},
        )
        conn.set_trace_callback(None)
        assert row_id in [hit[0] for hit in scoped]
        assert all("chunks_fts MATCH" not in statement for statement in sql)
        # Simulate a reader whose SQLite build lacks the optional module.
        conn.execute("CREATE TEMP TABLE pragma_module_list(name TEXT)")
        assert row_id in hits("G12C")
        from litkit.retrieval.progressive import _has_synced_chunks_fts

        assert not _has_synced_chunks_fts(conn)
        conn.execute("DROP TABLE temp.pragma_module_list")
        # A stale same-count index from the earlier implementation must fall back.
        conn.execute("DROP TRIGGER litkit_fts_update")
        conn.execute("UPDATE chunks SET text='replacementmarker' WHERE id=?", (row_id,))
        assert hits("replacementmarker") == {row_id}


def test_fts_build_allows_an_active_writer_to_publish(tmp_path, monkeypatch):
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from threading import Event

    from litkit.cli import main
    from litkit.concurrent.locking import FileLock

    path = _populate_rich_corpus(tmp_path)["db_path"]
    waiting = Event()
    connect = sqlite3.connect

    def connecting(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(lambda statement: waiting.set())
        return conn

    monkeypatch.setattr(sys, "argv", ["litkit", "build-fts", "--workspace", str(tmp_path)])
    with ThreadPoolExecutor(max_workers=1) as executor, closing(connect(path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        monkeypatch.setattr(sqlite3, "connect", connecting)
        job = executor.submit(main)
        try:
            assert waiting.wait(10)
            with FileLock(path.parent / "db.writer.lock", blocking=False):
                writer.commit()
        finally:
            writer.rollback()
        job.result(timeout=10)


def test_cli_errors_exit_with_the_suite_status_of_their_code(tmp_path, capsys):
    """Each error code exits with the status chatty and text-fetch give the same code."""
    import ast
    from importlib.util import find_spec

    from litkit.retrieval.cli_commands import EXIT_CODES, maybe_dispatch_progressive_cli

    # Every code passed to emit_cli_error has a status in the table.
    sources = [
        Path(find_spec(name).origin) for name in ("litkit.cli", "litkit.retrieval.cli_commands")
    ]
    emitted = {
        call.args[0].value
        for source in sources
        for call in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
        if isinstance(call, ast.Call)
        and getattr(call.func, "id", None) == "emit_cli_error"
        and call.args
        and isinstance(call.args[0], ast.Constant)
    }
    assert emitted and emitted <= set(EXIT_CODES)
    assert EXIT_CODES == {
        "invalid_argument": 2,
        "not_found": 3,
        "index_not_built": 4,
        "ambiguous_identifier": 5,
        "stale_handle": 5,
    }
    unbuilt = tmp_path / "unbuilt"
    db_path = tmp_path / "sqlite" / "litkit.sqlite3"
    db_path.parent.mkdir()
    init_db(db_path).close()
    capsys.readouterr()  # Discard SQLite's initialization message.
    cases = [
        (
            ["search-passages", "x", "--mode", "exact", "--limit", "-1"],
            tmp_path,
            "invalid_argument",
        ),
        (["get-paper", "PMC999999"], tmp_path, "not_found"),
        (["chunk-context", "PMC999999", "0"], tmp_path, "not_found"),
        (["search-passages", "x", "--mode", "exact"], unbuilt, "index_not_built"),
    ]
    for command, workspace, code in cases:
        with pytest.raises(SystemExit) as exited:
            maybe_dispatch_progressive_cli([*command, "--workspace", str(workspace), "--json"])
        assert json.loads(capsys.readouterr().err)["error"]["code"] == code
        assert exited.value.code == EXIT_CODES[code]
