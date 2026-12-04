"""Tests for retrieval helpers: query terms, text normalization, LIKE escaping,
lexical search, ANN/lexical merging, the per-paper cap and nprobe selection."""

import json
import sqlite3
from unittest.mock import Mock, patch

import faiss
import numpy as np
import pytest

from litkit.db import chunk_ids_to_paper_ids, connect_db, init_db, load_temp_candidates
from litkit.frontload.cap import cap_chunks_per_paper
from litkit.index import flat_ip_index
from litkit.index.search import pick_nprobe
from litkit.retrieval import faiss_search, search_chunks_constrained
from litkit.retrieval.helpers import (
    escape_like,
    normalize_for_search_py,
    query_terms,
    sqlite_norm_expr,
)
from litkit.retrieval.lexical import (
    LexicalConfig,
    LexicalResult,
    SqliteLexicalBackend,
    find_rare_terms,
    merge_lexical_and_ann,
)

# ------------------------------------------------------------------- query terms


def test_query_terms_keeps_long_digit_and_hyphen_terms_in_order():
    q = "What does IL-6 do to methyltransferase activity in CD4 cells, and il-6 again?"
    # 'what', 'does', 'do', 'to', 'in', 'and' are stopwords or too short; 'cells' and
    # 'again' are 5+ letters; duplicates ('il-6') are dropped.
    assert query_terms(q) == ["il-6", "methyltransferase", "activity", "cd4", "cells", "again"]


def test_query_terms_keeps_short_hyphen_and_underscore_terms():
    # 'p-gp' and 'a_b' are under 5 characters with no digits: kept for the '-' and '_'.
    assert query_terms("Does P-gp efflux a_b drugs?") == ["p-gp", "efflux", "a_b", "drugs"]


def test_query_terms_keeps_uppercase_acronyms():
    assert query_terms("Does HIV bind CD4 via EGFR?") == ["hiv", "cd4", "egfr"]
    # Uppercase stopwords are still filtered; title/lowercase short words are dropped;
    # uppercase acronyms are lowercased and deduplicated regardless of order.
    assert query_terms("HOW DOES HIV AND EGFR act in the body?") == ["hiv", "egfr"]
    assert query_terms("Can hiv and HIV bind RNA or rna?") == ["hiv", "rna"]
    assert query_terms("HIV and hiv; METHYLTRANSFERASE and methyltransferase") == [
        "hiv",
        "methyltransferase",
    ]
    # ALL (acute lymphoblastic leukemia) is an acronym, not a stopword.
    assert query_terms("ALL") == ["all"]
    # Plural acronyms keep their 3-4 letter stem, so they also match singular forms.
    assert query_terms("Do TLRs, RCTs and GPCRs agree?") == ["tlr", "rct", "gpcr", "agree"]
    assert query_terms("HIV and HIVs") == ["hiv"]


def test_query_terms_handles_edge_cases_and_unicode():
    assert query_terms("") == []
    assert query_terms("   ") == []
    assert query_terms("HOW DOES THE") == []
    # Mixed-case 3-4 letter terms are not treated as all-uppercase acronyms.
    assert query_terms("Does mRNA or IgG bind Hiv?") == []
    # All-caps prose does not turn ordinary 3-4 letter words into acronyms.
    assert query_terms("HOW DOES HIV AND EGFR ACT IN THE BODY?") == []
    assert query_terms("WHAT IS THE ROLE OF RNA IN CELL SIGNALING?") == ["signaling"]
    # A Greek variant suffix preserves the underlying acronym.
    assert query_terms("--- ___ TNF-α") == ["tnf"]
    # Em dashes and spaced en dashes separate words; non-spaced en dashes join compounds.
    assert query_terms("What causes fibrosis\u2014specifically methyltransferase?") == [
        "causes",
        "fibrosis",
        "specifically",
        "methyltransferase",
    ]
    assert query_terms("HIV\u2014a retrovirus") == ["hiv", "retrovirus"]
    assert query_terms("Michaelis\u2013Menten and cells \u2013 specifically") == [
        "michaelis-menten",
        "cells",
        "specifically",
    ]
    # Hyphens and subscripts normalize. Signed exponents and charges do not become rare terms.
    assert query_terms("Is IL\u20116 and IC\u2085\u2080 of CO\u2082 raised?") == [
        "il-6",
        "ic50",
        "co2",
        "raised",
    ]
    assert query_terms("concentration 10\u207b\u00b3 M") == ["concentration"]
    assert query_terms("Ca\u00b2\u207a signaling") == ["signaling"]


def test_query_terms_normalize_unicode_before_selecting_rare_terms():
    question = "Do ＥＧＦＲ and CD４ change ﬁbrosis-associated Épidémie markers?"
    assert query_terms(question) == [
        "egfr",
        "cd4",
        "change",
        "fibrosis-associated",
        "épidémie",
        "markers",
    ]
    assert find_rare_terms(question, LexicalConfig()) == ["cd4", "fibrosis-associated", "egfr"]
    assert find_rare_terms("Épide\u0301miologie", LexicalConfig()) == ["épidémiologie"]
    assert find_rare_terms("marker²", LexicalConfig()) == ["marker2"]
    assert query_terms("Michaelis\u00ad–Menten") == ["michaelis-menten"]


def test_mixed_script_names_keep_acronyms_and_accented_words():
    assert find_rare_terms("Does αSMA bind IFNγR in HIV感染?", LexicalConfig()) == [
        "sma",
        "ifn",
        "hiv",
    ]
    assert query_terms("ÉPIDÉMIE") == ["épidémie"]
    assert find_rare_terms("β-catenin", LexicalConfig()) == ["β-catenin"]
    assert find_rare_terms("β-catenin研究", LexicalConfig()) == ["β-catenin"]
    assert find_rare_terms("NF-κB and α2β1", LexicalConfig()) == ["nf-κb", "α2β1"]


def test_find_rare_terms_prefers_digits_and_hyphens():
    cfg = LexicalConfig()
    assert find_rare_terms("Does IL-6 bind CD4 in methyltransferase pathways?", cfg) == [
        "il-6",
        "cd4",
    ]


def test_find_rare_terms_keeps_uppercase_acronyms():
    cfg = LexicalConfig()
    # Tier 1 (digits/hyphens) precedes tier 2 (3-4 char acronyms) before max_terms.
    assert find_rare_terms("Does HIV bind CD4 via EGFR?", cfg) == ["cd4", "hiv", "egfr"]
    assert find_rare_terms("How does HIV infect cells?", cfg) == ["hiv"]
    assert find_rare_terms("HOW DOES HIV AND EGFR act in the body?", cfg) == ["hiv", "egfr"]
    # Acronyms do not push digit/hyphen terms past max_terms.
    assert find_rare_terms(
        "Do TNF, IFN, VEGF, EGFR, KRAS, BRAF, PTEN, MYC and IL-6 interact?", cfg
    ) == ["il-6", "tnf", "ifn", "vegf", "egfr", "kras", "braf", "pten"]
    # Acronyms do not suppress the long-term fallback when no tier-1 terms exist.
    assert find_rare_terms("How does HIV integrase use methyltransferase activity?", cfg) == [
        "integrase",
        "methyltransferase",
        "hiv",
    ]
    assert find_rare_terms("Does ACE inhibition reduce fibrosis?", cfg) == ["inhibition", "ace"]
    # All-caps prose and headings do not turn ordinary 3-4 letter words into acronyms.
    assert find_rare_terms("HOW DOES HIV AND EGFR ACT IN THE BODY?", cfg) == []
    assert find_rare_terms("WHAT IS THE ROLE OF RNA IN CELL SIGNALING?", cfg) == ["signaling"]
    assert find_rare_terms("WHAT IS THE ROLE OF TNF\u03b1 IN CELL SIGNALING?", cfg) == ["signaling"]
    assert find_rare_terms("CAN HIV BIND EGFR?", cfg) == []
    assert find_rare_terms("B CELL LYMPHOMA", cfg) == []
    # All-caps keyword queries keep their acronyms: long acronyms are vowel-poor
    # (NSCLC, VEGFR, CRISPR), so unlike LYMPHOMA they do not mark the text as prose.
    assert find_rare_terms("EGFR NSCLC", cfg) == ["egfr"]
    assert find_rare_terms("VEGFR HCC", cfg) == ["hcc"]
    assert find_rare_terms("HIV CRISPR", cfg) == ["hiv"]
    # A plural acronym's lowercase "s" does not make all-caps prose look mixed-case.
    assert find_rare_terms("WHAT IS THE ROLE OF TLRs IN SEPSIS?", cfg) == []
    assert find_rare_terms("Roles of PROTEIN KINASE in CANCER", cfg) == []
    assert find_rare_terms("CANCER and cancer", cfg) == []
    assert find_rare_terms("cancer and CANCER", cfg) == []
    # Mixed-case queries starting with "A "/"I " or with 5+ char acronyms still keep acronyms.
    assert find_rare_terms("A DNA/RNA assay", cfg) == ["dna", "rna"]
    assert find_rare_terms("A JAK/STAT pathway", cfg) == ["jak", "stat"]
    assert find_rare_terms("I study HIV and RNA", cfg) == ["hiv", "rna"]
    assert find_rare_terms("CRISPR ELISA HIV assay", cfg) == ["hiv"]
    # ALL (acute lymphoblastic leukemia) is searched like any other acronym.
    assert find_rare_terms("What is the prognosis of pediatric ALL?", cfg) == [
        "prognosis",
        "pediatric",
        "all",
    ]
    assert find_rare_terms("ALL vs AML outcomes", cfg) == ["all", "aml"]
    # Plural acronyms in the question are searched by their stem.
    assert find_rare_terms("Do TLRs sense RNA viruses?", cfg) == ["tlr", "rna"]
    assert find_rare_terms("What is the ROLE of HIV?", cfg) == ["hiv"]
    assert find_rare_terms("Is the DOSE of TNF critical?", cfg) == ["tnf"]
    assert find_rare_terms("Can a diet LOW in salt help?", cfg) == []
    assert query_terms("Does HIGH RISK ALL need ACE?") == ["all", "ace"]
    # Em dashes and superscripts do not create bogus rare terms that kill fallback.
    assert find_rare_terms(
        "What causes fibrosis\u2014specifically methyltransferase dysregulation?", cfg
    ) == ["specifically", "methyltransferase", "dysregulation"]
    assert find_rare_terms("HIV\u2014a retrovirus", cfg) == ["retrovirus", "hiv"]
    assert find_rare_terms("concentration 10\u207b\u00b3 M", cfg) == ["concentration"]
    assert find_rare_terms("Ca\u00b2\u207a signaling", cfg) == ["signaling"]


def test_find_rare_terms_falls_back_to_long_terms_and_caps():
    # No digits, hyphens, or acronyms: terms of min_term_length (9) or more are used.
    assert find_rare_terms("explain methyltransferase pathways", LexicalConfig()) == [
        "methyltransferase"
    ]
    many = " ".join(f"t{i}x" for i in range(20))
    assert len(find_rare_terms(many, LexicalConfig(max_terms=3))) == 3


# -------------------------------------------------------------- normalization


@pytest.fixture
def sql_norm(tmp_path):
    """Evaluate sqlite_norm_expr on a connection opened the way retrieval opens it,
    so a fix that registers a SQL function on litkit's connections still works here."""
    db = tmp_path / "norm.sqlite3"
    init_db(db).close()
    conn = connect_db(db)

    def norm(s):
        return conn.execute(f"SELECT {sqlite_norm_expr('?')}", (s,)).fetchone()[0]

    yield norm
    conn.close()


@pytest.mark.parametrize(
    "s",
    [
        "IL‐6",  # hyphen
        "IL‑6",  # non-breaking hyphen
        "IL‒6",  # figure dash
        "IL–6",  # en dash
        "IL—6",  # em dash
        "A−B",  # minus sign
        "soft­hyphen",
        "CO₂ and H₂O",  # subscript digits
        "MiXeD CaSe",
    ],
)
def test_python_and_sql_normalization_agree(s, sql_norm):
    """The two implementations must normalize the same way, or terms never match."""
    assert normalize_for_search_py(s) == sql_norm(s)


def test_normalization_expected_values():
    assert normalize_for_search_py("IL–6 CO₂ soft­hyphen") == "il-6 co2 softhyphen"


@pytest.mark.parametrize(
    ("s", "expected"),
    [
        ("ﬁbrosis", "fibrosis"),
        ("CD４", "cd4"),
        ("x²", "x2"),
        ("Épidémie", "épidémie"),
    ],
)
def test_python_and_sql_normalization_agree_beyond_ascii(s, expected, sql_norm):
    assert normalize_for_search_py(s=s) == sql_norm(s) == expected


def test_sql_normalization_preserves_null_and_text_affinity(sql_norm):
    assert sql_norm(None) is None
    assert sql_norm(42) == "42"


def test_register_search_normalizer_on_a_raw_connection():
    from litkit.retrieval import register_search_normalizer

    conn = sqlite3.connect(":memory:")
    try:
        register_search_normalizer(conn)
        assert conn.execute(f"SELECT {sqlite_norm_expr('?')}", ("ﬁbrosis",)).fetchone() == (
            "fibrosis",
        )
    finally:
        conn.close()


@pytest.mark.parametrize(
    ("term", "matches", "non_matches"),
    [
        ("50%", ["dose 50% higher"], ["dose 500 higher"]),
        ("a_b", ["xa_bx"], ["xaXbx"]),
        ("c\\d", ["c\\d"], ["cd", "c/d"]),
    ],
)
def test_escape_like_matches_literally(term, matches, non_matches):
    """Oracle: SQLite itself. An escaped pattern must match only the literal text."""
    conn = sqlite3.connect(":memory:")
    pattern = f"%{escape_like(term)}%"

    def hit(text):
        return conn.execute("SELECT ? LIKE ? ESCAPE '\\'", (text, pattern)).fetchone()[0]

    assert all(hit(t) for t in matches)
    assert not any(hit(t) for t in non_matches)


# ------------------------------------------------------------- lexical backend


@pytest.fixture
def lexical_db(tmp_path):
    conn = init_db(tmp_path / "lex.sqlite3")
    conn.executemany(
        "INSERT INTO papers(id, doc_id, pmid, pmcid, title) VALUES (?, ?, ?, ?, ?)",
        [
            (1, "d1", "1", "PMC1", "Unrelated title"),
            (2, "d2", "2", "PMC2", "IL-6 in fibrosis"),
            (3, "d3", "3", "PMC3", "Another paper"),
        ],
    )
    conn.executemany(
        "INSERT INTO chunks(id, paper_id, ord, text) VALUES (?, ?, ?, ?)",
        [
            (10, 1, 0, "body mentions IL–6 with a Unicode hyphen"),
            (11, 2, 0, "body mentions il-6 in plain ASCII"),
            (12, 2, -1, "abstract chunk about IL-6"),
            (13, 3, 0, "nothing relevant here"),
            (14, 3, 1, "IL-6 again, in paper 3"),
            (15, 1, 1, "IL-60 is a different term but contains the substring"),
        ],
    )
    conn.commit()
    yield conn
    conn.close()


def test_lexical_search_ordering_and_normalization(lexical_db):
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    res = backend.search(["il-6"], None, LexicalConfig())
    # Order: abstract chunk (ord -1) first, then chunks of the paper whose title
    # matches, then by chunk id. 13 has no match. 15 matches as a substring.
    assert res.chunk_ids == [12, 11, 10, 14, 15]
    assert res.scope == "global"


def test_lexical_search_scoped_to_candidates(lexical_db):
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    res = backend.search(["il-6"], {3}, LexicalConfig())
    assert res.chunk_ids == [14]
    assert res.scope == "candidates"


def test_lexical_search_respects_limit_and_disable(lexical_db):
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    assert len(backend.search(["il-6"], None, LexicalConfig(limit=2)).chunk_ids) == 2
    assert backend.search(["il-6"], None, LexicalConfig(enabled=False)).chunk_ids == []
    assert backend.search([], None, LexicalConfig()).chunk_ids == []


@pytest.mark.parametrize(
    ("question", "passage"),
    [
        ("BRCA1突变", "Pathogenic variants of BRCA1 increase susceptibility."),
        ("SARS-CoV-2感染", "A study of SARS-CoV-2 transmission."),
        ("PD-L1陽性", "PD-L1 staining in tissue."),
        ("p53突变", "Loss of p53 activity."),
        ("研究methyltransferase", "Characterizing a methyltransferase."),
        ("研究β-galactosidase活性", "Assay of β-galactosidase activity."),
        ("研究β-lactamase", "Expression of β-lactamase."),
        ("研究α2β1活性", "Binding of integrin α2β1."),
    ],
)
def test_mixed_script_query_frontloads_the_latin_term(lexical_db, question, passage):
    lexical_db.execute("INSERT INTO chunks(id,paper_id,ord,text) VALUES (20,1,20,?)", (passage,))
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    config = LexicalConfig()
    terms = find_rare_terms(question, config)
    assert backend.search(terms, None, config).chunk_ids == [20]


def test_measurements_do_not_displace_the_query_subject(lexical_db):
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,1,?,?)",
        [(20, 20, "At 10 µM, methyltransferase activity doubled."), (21, 21, "A 10μm distance.")],
    )
    config = LexicalConfig()
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    terms = find_rare_terms("How does 10µM affect methyltransferase activity?", config)
    assert backend.search(terms, None, config).chunk_ids == [20]
    assert find_rare_terms("25㎎ of 5-FU", config) == ["5-fu"]
    assert find_rare_terms("HIV at 10µM", config) == ["hiv"]
    assert find_rare_terms("0.25µA stimulation", config) == ["stimulation"]
    assert find_rare_terms("10µM", config) == ["10μm"]
    assert find_rare_terms("100µM methyltransferase activity", config) == ["methyltransferase"]
    assert find_rare_terms("100µM", config) == ["100μm"]


@pytest.mark.parametrize(
    "sample",
    [
        "10⁶ cells",
        "10⁶cells",
        "3×10⁵ cells",
        "1.25 × 10⁶ cells",
        "5–10⁶ cells",
        "10⁻³ M",
        "10 cm²",
        "2µm³",
    ],
)
def test_numeric_powers_do_not_match_unrelated_integers(lexical_db, sample):
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,1,?,?)",
        [(20, 20, "Methyltransferase expression increased."), (21, 21, "105 or 106 controls.")],
    )
    config = LexicalConfig()
    terms = find_rare_terms(f"How does methyltransferase expression change in {sample}?", config)
    assert terms == ["methyltransferase", "expression"]
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    assert backend.search(terms, None, config).chunk_ids == [20]


@pytest.mark.parametrize(
    ("formatted", "plain"),
    [("m⁶A", "m6A"), ("m¹A", "m1A"), ("m³C", "m3C"), ("m⁶Am", "m6Am"), ("H₂¹⁸O", "H218O")],
)
def test_internal_superscript_is_part_of_a_scientific_identifier(lexical_db, formatted, plain):
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,1,?,?)",
        [(20, 20, f"Detection of {plain}."), (21, 21, f"Detection of {formatted}.")],
    )
    config = LexicalConfig()
    terms = find_rare_terms(f"What is {formatted}?", config)
    assert terms == find_rare_terms(f"What is {plain}?", config) == [plain.lower()]
    assert SqliteLexicalBackend(lexical_db, load_temp_candidates).search(
        terms, None, config
    ).chunk_ids == [20, 21]


def test_numbered_scientific_identifiers_keep_priority(lexical_db):
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,1,?,?)",
        [(20, 20, "Comparisons of 16S rRNA amplicons."), (21, 21, "Whole-genome sequencing.")],
    )
    config = LexicalConfig()
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    for query in ("16S rRNA sequencing", "16s rRNA sequencing", "16S RRNA SEQUENCING"):
        terms = find_rare_terms(query, config)
        assert backend.search(terms, None, config).chunk_ids == [20]
    assert find_rare_terms("2HG and mitochondrial metabolism", config) == ["2hg"]
    assert find_rare_terms("137Cs accumulation", config) == ["137cs"]
    assert find_rare_terms("25Mg accumulation", config) == ["25mg"]
    assert find_rare_terms("25mg of 25Mg tracer, accumulation", config) == ["25mg"]
    assert find_rare_terms("What is the role of 231Pa in sedimentation?", config) == ["231pa"]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How does IL-6¹ change?", "il-6"),
        ("How does IL‑6¹ change?", "il-6"),
        ("What about SARS-CoV-2¹?", "sars-cov-2"),
        ("What about CD₄¹?", "cd4"),
    ],
)
def test_superscript_reference_preserves_the_numbered_identifier(lexical_db, question, expected):
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,1,?,?)",
        [(20, 20, "SARS-CoV-2 and CD4."), (21, 21, "SARS-CoV-1.")],
    )
    config = LexicalConfig()
    terms = find_rare_terms(question, config)
    assert terms == [expected]
    ids = (
        SqliteLexicalBackend(lexical_db, load_temp_candidates).search(terms, None, config).chunk_ids
    )
    assert ids == ([12, 11, 10, 14, 15] if expected == "il-6" else [20])


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Does EGFR¹–³ affect tumors?", "egfr"),
        ("How is methyltransferase¹,² measured?", "methyltransferase"),
        ("Does EGFR [¹, ²–⁴] affect tumors?", "egfr"),
    ],
)
def test_superscript_citation_lists_keep_the_cited_term(lexical_db, question, expected):
    lexical_db.execute(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (20,1,20,'EGFR and methyltransferase.')"
    )
    config = LexicalConfig()
    terms = find_rare_terms(question, config)
    assert terms == [expected]
    assert SqliteLexicalBackend(lexical_db, load_temp_candidates).search(
        terms, None, config
    ).chunk_ids == [20]


@pytest.mark.parametrize(
    ("question", "ids"),
    [
        ("How is methyltransferase measured [¹²³]?", [20]),
        ("What is known about methyltransferase in patients¹?", [20]),
        ("Does EGFR¹ affect tumors?", [22, 23]),
        ("What about marker²?", [24]),
        ("What about marker² and EGFR?", [22, 23, 24]),
        ("What about ¹⁴C?", [25]),
    ],
)
def test_single_superscripts_preserve_query_subject_and_identifier(lexical_db, question, ids):
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,1,?,?)",
        [
            (20, 20, "Methyltransferase activity doubled."),
            (21, 21, "The study enrolled 123 participants."),
            (22, 22, "EGFR expression in tumors."),
            (23, 23, "The numbered identifier EGFR1."),
            (24, 24, "Expression of marker2."),
            (25, 25, "We used a 14C tracer."),
        ],
    )
    config = LexicalConfig()
    terms = find_rare_terms(question, config)
    assert (
        SqliteLexicalBackend(lexical_db, load_temp_candidates).search(terms, None, config).chunk_ids
        == ids
    )


def test_number_query_does_not_retrieve_a_flattened_power_or_citation(lexical_db):
    lexical_db.executemany(
        "INSERT INTO papers(id,title) VALUES (?,?)", [(4, "10⁶ cells"), (5, "１０６ participants")]
    )
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,?,0,?)",
        [
            (20, 4, "Aliquots contained 10⁶ cells."),
            (21, 4, "Findings in 106 participants."),
            (22, 5, "Results for １０６ subjects."),
            (23, 4, "Gene expression [¹⁰⁶]."),
        ],
    )
    config = LexicalConfig()
    terms = find_rare_terms("What are the findings in 106 participants?", config)
    assert terms == ["106"]
    assert SqliteLexicalBackend(lexical_db, load_temp_candidates).search(
        terms, None, config
    ).chunk_ids == [22, 21]


def test_leading_isotope_mass_does_not_match_the_unlabelled_compound(lexical_db):
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,1,?,?)",
        [(20, 20, "Concentrations of CH4."), (21, 21, "We measured the rare isotope 13CH4.")],
    )
    config = LexicalConfig()
    terms = find_rare_terms("How is ¹³CH₄ detected?", config)
    assert terms == find_rare_terms("How is 13CH4 detected?", config) == ["13ch4"]
    assert SqliteLexicalBackend(lexical_db, load_temp_candidates).search(
        terms, None, config
    ).chunk_ids == [21]


def test_leading_footnote_preserves_query_and_stored_acronym_boundaries(lexical_db):
    lexical_db.executemany(
        "INSERT INTO papers(id,title) VALUES (?,?)", [(4, "Control"), (5, "¹EGFR")]
    )
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,?,0,?)",
        [(20, 4, "EGFR expression."), (21, 5, "¹EGFR was measured at baseline.")],
    )
    config = LexicalConfig()
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    for query in ("How was EGFR measured?", "How was ¹EGFR measured?"):
        terms = find_rare_terms(query, config)
        assert backend.search(terms, None, config).chunk_ids == [21, 20]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("How was ¹HIV diagnosed?", 20),
        ("How was ¹COPD diagnosed?", 21),
        ("How was ²HIV diagnosed?", 20),
        ("How was ¹³COPD diagnosed?", 21),
        ("How was ²HPV diagnosed?", 27),
        ("How were ¹CD4 counts measured?", 25),
        ("What were ¹COVID-19 outcomes?", 26),
        ("¹We studied methyltransferase activity.", 22),
        ("¹In methyltransferase assays, what changed?", 22),
        ("¹Methods to quantify methyltransferase activity.", 22),
        ("How is ¹¹⁵In detected?", 23),
    ],
)
@pytest.mark.parametrize("max_terms", [1, 8])
def test_leading_notes_keep_acronyms_and_prose_subjects(lexical_db, question, expected, max_terms):
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,1,?,?)",
        [
            (20, 20, "HIV diagnosis."),
            (21, 21, "COPD diagnosis."),
            (22, 22, "Methyltransferase activity."),
            (23, 23, "A rare 115In isotope."),
            (24, 24, "Unrelated specimen codes 1we, 1methods and 1in."),
            (25, 25, "We measured CD4 counts."),
            (26, 26, "Long-term outcomes after COVID-19."),
            (27, 27, "HPV diagnosis."),
        ],
    )
    config = LexicalConfig(max_terms=max_terms)
    terms = find_rare_terms(question, config)
    result = SqliteLexicalBackend(lexical_db, load_temp_candidates).search(terms, None, config)
    assert result.chunk_ids == [expected]


def test_literal_numbered_acronym_keeps_its_priority():
    config = LexicalConfig(max_terms=1)
    assert find_rare_terms("How was 1HIV diagnosed in HIV cases with marker²?", config) == ["1hiv"]


@pytest.mark.parametrize(
    ("marked", "plain"), [("²HSV", "HSV"), ("³HSP", "HSP"), ("¹⁰CNS", "CNS"), ("⁷CKD", "CKD")]
)
def test_ambiguous_mass_uses_acronym_only_if_the_scope_lacks_a_label(lexical_db, marked, plain):
    lexical_db.execute(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (20,1,20,?)", (f"{plain} testing.",)
    )
    config = LexicalConfig(max_terms=1, limit=1)
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    terms = find_rare_terms(f"How was {marked} measured?", config)
    assert backend.search(terms, None, config).chunk_ids == [20]
    literal = normalize_for_search_py(marked)
    assert backend.search([literal], None, config).chunk_ids == []
    lexical_db.execute(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (22,1,22,?)",
        (f"A longer specimen identifier 1{literal}code.",),
    )
    assert backend.search(terms, None, config).chunk_ids == [20]
    lexical_db.execute(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (21,2,21,?)", (f"Measured {literal}.",)
    )
    assert backend.search(terms, None, config).chunk_ids == [21]
    assert backend.search(terms, {1}, config).chunk_ids == [20]
    assert backend.search(terms, {2}, config).chunk_ids == [21]


def test_ambiguous_acronyms_resolve_independently_in_one_question(lexical_db):
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,1,?,?)",
        [(20, 20, "The 2HSV code."), (21, 21, "CNS function."), (22, 22, "HSV testing.")],
    )
    config = LexicalConfig(max_terms=2)
    terms = find_rare_terms("How were ²HSV and ¹⁰CNS measured?", config)
    assert SqliteLexicalBackend(lexical_db, load_temp_candidates).search(
        terms, None, config
    ).chunk_ids == [20, 21]


@pytest.mark.parametrize("limit", [1, 8])
def test_labelled_group_inside_a_molecule_wins_over_plain_acronym(lexical_db, limit):
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,?,0,?)",
        [(20, 1, "A COOH molecule."), (21, 2, "We measured CH₃¹³COOH.")],
    )
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    config = LexicalConfig(limit=limit)
    for spelling in ("¹³COOH", "13COOH"):
        assert backend.search(find_rare_terms(spelling, config), None, config).chunk_ids == [21]
        terms = query_terms(spelling)
        # The public helper exposes both normalized readings of a marked
        # acronym. Asking SQLite for both readings retains both hits.
        expected = [21, 20] if spelling == "¹³COOH" else [21]
        for tokens in (terms, json.loads(json.dumps(terms))):
            assert backend.search(tokens, None, config).chunk_ids == expected[:limit]
            assert backend.search(tokens, {2}, config).chunk_ids == [21]


def test_public_query_terms_expose_normalized_acronym_readings(lexical_db):
    lexical_db.execute("INSERT INTO chunks(id,paper_id,ord,text) VALUES (20,1,20,'HSV testing.')")
    terms = query_terms("How was ²HSV detected?")
    assert "2hsv" in terms and "hsv" in terms
    assert SqliteLexicalBackend(lexical_db, load_temp_candidates).search(
        list(terms), None, LexicalConfig()
    ).chunk_ids == [20]
    lexical_db.execute("INSERT INTO chunks(id,paper_id,ord,text) VALUES (21,2,21,'The 2HSV code.')")
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    assert backend.search(terms, None, LexicalConfig()).chunk_ids == [21, 20]
    assert backend.search(["hsv"], None, LexicalConfig()).chunk_ids == [20]
    for tokens in (query_terms("²HSV"), query_terms("²HSV and HSV"), ["2hsv", "hsv"]):
        assert tokens == ["2hsv", "hsv"]
        assert backend.search(tokens, None, LexicalConfig(limit=1)).chunk_ids == [21]


@pytest.mark.parametrize(("formatted", "plain"), [("¹³CD₄", "13CD4"), ("¹⁸F-FDG", "18F-FDG")])
def test_isotope_specificity_for_a_formula_or_named_tracer(lexical_db, formatted, plain):
    unlabelled = plain.lstrip("0123456789")
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,1,?,?)",
        [(20, 20, f"Measured {plain} uptake."), (21, 21, f"Measured {unlabelled} uptake.")],
    )
    config = LexicalConfig()
    terms = find_rare_terms(f"How was {formatted} detected?", config)
    assert terms == [plain.lower()]
    assert SqliteLexicalBackend(lexical_db, load_temp_candidates).search(
        terms, None, config
    ).chunk_ids == [20]


@pytest.mark.parametrize(
    ("formatted", "plain", "other"),
    [
        ("¹³C¹⁸O₂", "13C18O2", "¹²C¹⁸O₂"),
        ("¹³C₆¹⁵N₂-lysine", "13C615N2-lysine", "¹²C₆¹⁵N₂-lysine"),
        (
            "¹⁸F-2-fluoro-2-deoxy-D-glucose",
            "18F-2-fluoro-2-deoxy-D-glucose",
            "¹⁹F-2-fluoro-2-deoxy-D-glucose",
        ),
        ("⁹⁹ᵐTc-DTPA", "99mTc-DTPA", "99Tc-DTPA"),
        ("¹³COOH", "13COOH", "COOH"),
    ],
)
def test_labelled_compounds_distinguish_the_first_isotope(lexical_db, formatted, plain, other):
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,1,?,?)",
        [(20, 20, f"We measured {other}."), (21, 21, f"We measured {formatted}.")],
    )
    config = LexicalConfig(limit=1)
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    for spelling in (formatted, plain):
        terms = find_rare_terms(f"How was {spelling} detected?", config)
        assert [normalize_for_search_py(term) for term in terms] == [plain.lower()]
        assert backend.search(terms, None, config).chunk_ids == [21]


@pytest.mark.parametrize("spelling", ["EGFRᵃ", "EGFR™", "ＥＧＦＲᵇ"])
def test_alphabetic_superscripts_are_searchable_in_questions_bodies_and_titles(
    lexical_db, spelling
):
    lexical_db.executemany(
        "INSERT INTO papers(id,title) VALUES (?,?)", [(4, "Control"), (5, spelling)]
    )
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,?,0,?)",
        [
            (20, 4, "EGFR signaling."),
            (21, 5, f"We measured {spelling}."),
            (22, 4, "EGFRactive is a longer word."),
        ],
    )
    config = LexicalConfig()
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    for query in ("Does EGFR affect tumors?", f"Does {spelling} affect tumors?"):
        terms = find_rare_terms(query, config)
        assert backend.search(terms, None, config).chunk_ids == [21, 20]
    assert "methyltransferase" in find_rare_terms("How is methyltransferaseᵇ measured?", config)


@pytest.mark.parametrize(
    ("question", "limit"),
    [
        ("marker² and EGFR", 1),
        ("marker² and EGFR", 8),
        ("marker² in TNF IFN VEGF EGFR KRAS BRAF PTEN MYC", 8),
    ],
)
def test_ambiguous_superscript_respects_term_priority_across_readings(lexical_db, question, limit):
    lexical_db.executemany(
        "INSERT INTO papers(id,title) VALUES (?,?)", [(4, "marker2"), (5, "EGFR")]
    )
    lexical_db.executemany(
        "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,?,0,?)",
        [(20, 4, "marker2 was expressed."), (21, 5, "EGFR was expressed.")],
    )
    config = LexicalConfig(max_terms=limit)
    terms = find_rare_terms(question, config)
    assert terms == find_rare_terms(question.replace("²", "2"), config)
    assert terms[0] == "marker2"
    backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
    assert backend.search(terms, None, config).chunk_ids[0] == 20


def test_unused_denied_sql_function_does_not_block_lexical_search(lexical_db):
    def authorize(action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_FUNCTION and arg2 == "litkit_word_match":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    lexical_db.set_authorizer(authorize)
    for _ in range(2):
        backend = SqliteLexicalBackend(lexical_db, load_temp_candidates)
        assert backend.search(["IL-6"], None, LexicalConfig()).chunk_ids == [12, 11, 10, 14, 15]
        assert backend.search(["RNA"], None, LexicalConfig()).chunk_ids == []


def test_locked_lexical_db_can_retry_after_unlock(lexical_db, tmp_path, caplog):
    reader = connect_db(tmp_path / "lex.sqlite3", busy_timeout_ms=1)
    try:
        lexical_db.execute("BEGIN EXCLUSIVE")
        backend = SqliteLexicalBackend(reader, load_temp_candidates)
        assert backend.search(["IL-6"], None, LexicalConfig()).chunk_ids == []
        assert "database is locked" in caplog.text
        lexical_db.rollback()
        assert backend.search(["IL-6"], None, LexicalConfig()).chunk_ids == [12, 11, 10, 14, 15]
    finally:
        reader.close()


def test_unicode_match_and_title_order_on_client_connection(tmp_path):
    # An existing database opened by a read-only client has no LitKit SQL functions.
    path = tmp_path / "unicode.db"
    with init_db(path) as writer:
        writer.executemany(
            "INSERT INTO papers(id,title) VALUES (?,?)",
            [(1, None), (2, "ＨＩＶ screening"), (3, "Controls")],
        )
        writer.executemany(
            "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,?,0,?)",
            [
                (1, 1, "HIV"),
                (2, 2, "ＨＩＶs"),
                (3, 3, "arcＨＩＶed"),
                (4, 3, "HIV３alpha"),
            ],
        )
    writer.close()
    db = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        # A client may allow SELECTs and functions while denying PRAGMA introspection.
        db.set_authorizer(
            lambda action, *_: (
                sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_PRAGMA else sqlite3.SQLITE_OK
            )
        )
        db.create_function("litkit_word_match", 1, lambda text: 0)
        backend = SqliteLexicalBackend(db, load_temp_candidates)
        assert backend.search(["HIV"], None, LexicalConfig()).chunk_ids == [2, 1]
        cursor = db.execute("SELECT id FROM chunks ORDER BY id")
        assert cursor.fetchone() == (1,)
        second = SqliteLexicalBackend(db, load_temp_candidates)
        assert second.search(["ＨＩＶ"], {1, 3}, LexicalConfig()).chunk_ids == [1]
        assert cursor.fetchall() == [(2,), (3,), (4,)]
    finally:
        db.close()


def test_lexical_search_word_boundaries_for_short_acronyms(tmp_path):
    """Short alphabetic terms must match on word boundaries, not inside other words."""
    conn = init_db(tmp_path / "acronyms.sqlite3")
    conn.executemany(
        "INSERT INTO papers(id, doc_id, pmid, pmcid, title) VALUES (?, ?, ?, ?, ?)",
        [
            (1, "d1", "1", "PMC1", "Journal of Internal Medicine"),
            (2, "d2", "2", "PMC2", "RNA splicing mechanisms"),
        ],
    )
    conn.executemany(
        "INSERT INTO chunks(id, paper_id, ord, text) VALUES (?, ?, ?, ?)",
        [
            (10, 1, -1, "Published in this journal as an internal alternative control."),
            (11, 1, 0, "Carcinoma and cardiac carbon statistics on archived surface data."),
            (12, 2, 0, "RNA-seq confirms RNA splicing in CAR T cells."),
            (13, 2, 1, "ACE inhibition blocks (HIV) and HIV-1 entry."),
            (14, 2, 2, "TNF\u03b1 and IFN\u03b3 regulate signaling."),
            # Plural, numbered, and inhibitor forms of an acronym still match.
            (15, 2, 3, "JAK2/STAT3 and TLR4 signaling drive CARs."),
            (16, 2, 4, "Long noncoding RNAs, RNAi, HIV1 isolates and ACEi therapy."),
            # A soft hyphen inside the acronym is ignored, as in sqlite_norm_expr();
            # a lowercase prefix ("mRNA") is a different word.
            (17, 2, 5, "mRNA vaccines elicit anti\u2011H\u00adIV responses."),
        ],
    )
    conn.commit()
    try:
        backend = SqliteLexicalBackend(conn, load_temp_candidates)

        def ids(term):
            return backend.search([term], None, LexicalConfig()).chunk_ids

        assert ids("rna") == [12, 16]
        assert ids("car") == [12, 15]
        assert ids("hiv") == [13, 16, 17]
        assert ids("ace") == [13, 16]
        assert ids("tnf") == [14]
        assert ids("ifn") == [14]
        assert ids("jak") == [15]
        assert ids("stat") == [15]
        assert ids("tlr") == [15]
    finally:
        conn.close()


def test_stage2_lexical_frontloads_uppercase_acronyms(tmp_path):
    """Acronym queries front-load true word matches, not substring false positives."""
    db_path = tmp_path / "stage2.sqlite3"
    conn = init_db(db_path)
    conn.execute(
        "INSERT INTO papers(id, doc_id, pmid, pmcid, title) VALUES (?, ?, ?, ?, ?)",
        (1, "d1", "1", "PMC1", "Retrovirus interactions"),
    )
    conn.executemany(
        "INSERT INTO chunks(id, paper_id, ord, text) VALUES (?, ?, ?, ?)",
        [
            (10, 1, 0, "unrelated background text"),
            (11, 1, 1, "HIV binds EGFR on target cells"),
            (12, 1, 2, "published in an internal journal with archived records"),
        ],
    )
    conn.commit()
    conn.close()

    index_path = tmp_path / "chunks.index"
    index = faiss.IndexIDMap2(flat_ip_index(4))
    # Chunk 10 aligns with the query vector; chunks 11 and 12 are orthogonal so ANN puts 10 first.
    vecs = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    index.add_with_ids(vecs, np.array([10, 11, 12], dtype=np.int64))
    faiss.write_index(index, str(index_path))

    class _QueryEmbedder:
        def encode(self, texts):
            return np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    # Positive case: HIV/EGFR chunk (11) is front-loaded ahead of ANN winner (10);
    # "archived" in chunk 12 does not match "hiv".
    chunk_ids, _ = search_chunks_constrained(
        "Does HIV bind EGFR?",
        candidate_papers=[1],
        k=2,
        chunk_index_path=index_path,
        db_path=db_path,
        embedder=_QueryEmbedder(),
        connect_db=connect_db,
        load_temp_candidates=load_temp_candidates,
        chunk_ids_to_paper_ids=chunk_ids_to_paper_ids,
        min_chunks_per_paper=1.0,
    )
    assert chunk_ids == [11, 10]

    # Negative case: "journal"/"internal" in chunk 12 must not be front-loaded for "RNA".
    rna_ids, _ = search_chunks_constrained(
        "How does RNA work?",
        candidate_papers=[1],
        k=1,
        chunk_index_path=index_path,
        db_path=db_path,
        embedder=_QueryEmbedder(),
        connect_db=connect_db,
        load_temp_candidates=load_temp_candidates,
        chunk_ids_to_paper_ids=chunk_ids_to_paper_ids,
        min_chunks_per_paper=1.0,
    )
    assert rna_ids == [10]


# ------------------------------------------------------------- Stage 2 scope


def _search_widening_index(
    tmp_path,
    shortlist,
    minimum,
    global_lexical,
    duplicate_window=False,
    *,
    chunk_mapper=chunk_ids_to_paper_ids,
    index_prefix=(),
):
    db_path = tmp_path / "stage2.db"
    db = init_db(db_path)
    with db:
        db.executemany("INSERT INTO papers(id) VALUES (?)", [(1,), (2,), (9,)])
        db.executemany(
            "INSERT INTO chunks(id,paper_id,ord,text) VALUES (?,?,?,?)",
            [(1, 1, 0, "background"), (2, 9, -1, "fibrosis-associated")]
            + [(i, 9, i, "outside shortlist") for i in range(3, 201)]
            + [
                (201, 2, 0, "first passage"),
                (202, 2, 1, "second passage"),
                (203, 1, 1, "ﬁbrosis-associated"),
            ],
        )
    db.close()

    # The first widening (ranks 101–200) sees only outsiders. The second
    # reaches paper 2, including a repeated ID as can occur in older indexes.
    index_ids = [*index_prefix, *range(1, 202), 201, 202, 203]
    if duplicate_window:
        index_ids[100:100] = range(1, 101)
    scores = np.linspace(1.0, 0.0, len(index_ids), dtype=np.float32)
    vectors = np.column_stack((scores, np.sqrt(1 - scores**2)))
    index = faiss.IndexIDMap2(flat_ip_index(2))
    index.add_with_ids(vectors, np.array(index_ids, dtype=np.int64))
    index_path = tmp_path / "chunks.faiss"
    with index_path.open("wb") as stream:
        faiss.write_index(index, faiss.PyCallbackIOWriter(stream.write))

    class QueryEmbedder:
        def encode(self, texts):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    return search_chunks_constrained(
        "Is this fibrosis-associated?",
        shortlist,
        4,
        chunk_index_path=index_path,
        db_path=db_path,
        embedder=QueryEmbedder(),
        connect_db=connect_db,
        load_temp_candidates=load_temp_candidates,
        chunk_ids_to_paper_ids=chunk_mapper,
        overshoot=1,
        min_chunks_per_paper=minimum,
        allow_global_lexical=global_lexical,
        per_paper_cap=2,
    )


@pytest.mark.parametrize(
    ("shortlist", "minimum", "global_lexical", "duplicate_window", "expected", "fallback"),
    [
        ([1, 2], 2.0, False, False, [203, 1, 201, 202], False),
        ([1, 1, 2], 2.0, False, False, [203, 1, 201, 202], False),
        ([1, 2], 2.0, False, True, [203, 1, 201, 202], False),
        ([1, 2], 2.0, True, False, [2, 1, 203, 201], False),
        ([1, 2], 2.1, False, False, [2, 1, 203, 3], True),
    ],
    ids=[
        "constrained",
        "duplicate-paper",
        "duplicate-window",
        "global-lexical-only",
        "sparse-fallback",
    ],
)
def test_stage2_unicode_frontload_and_widening(
    tmp_path, capsys, shortlist, minimum, global_lexical, duplicate_window, expected, fallback
):
    ids, _ = _search_widening_index(tmp_path, shortlist, minimum, global_lexical, duplicate_window)
    assert ids == expected
    assert ("global Stage-2 fallback" in capsys.readouterr().err) == fallback


@pytest.mark.parametrize(("global_lexical", "expected"), [(False, [203, 1]), (True, [2, 1, 203])])
def test_saturated_shortlist_stops_ann_widening(tmp_path, global_lexical, expected):
    # The initial results already fill paper 1's two slots. A global keyword hit
    # can occupy a third slot, but a larger ANN window cannot supply a fourth.
    with patch("litkit.retrieval.stages.faiss_search", wraps=faiss_search) as search:
        ids, _ = _search_widening_index(tmp_path, [1], 2.0, global_lexical)
    assert ids == expected
    search.assert_called_once()


def test_global_fallback_only_maps_the_needed_ann_prefix(tmp_path):
    mapper = Mock(wraps=chunk_ids_to_paper_ids)
    ids, _ = _search_widening_index(tmp_path, [1, 2], 2.1, False, chunk_mapper=mapper)
    assert ids == [2, 1, 203, 3]
    # Four ANN results plus the front-loaded keyword hit suffice to fill k.
    looked_up = {cid for call in mapper.call_args_list for cid in call.args[1]}
    assert looked_up <= {1, 2, 3, 4, 203}


@pytest.mark.parametrize("prefix", [(2, 3, 4, 5), (999, 2, 2, 3, 4, 5)])
def test_global_fallback_continues_past_capped_or_stale_prefix(tmp_path, prefix):
    # Paper 9 fills its two slots before the ANN search reaches paper 1.
    # 999 has no row, and repeated ID 2 must still occupy just one slot.
    ids, _ = _search_widening_index(tmp_path, [1, 2], 2.1, False, index_prefix=prefix)
    assert ids == [2, 203, 3, 1]


# ------------------------------------------------------------------- merging


def test_merge_alternates_dedupes_and_caps_lexical():
    lexical = LexicalResult(chunk_ids=[1, 2, 3, 4])
    ann = [(2, 0.9), (5, 0.8), (6, 0.7), (1, 0.6)]
    # Lexical capped to [1, 2]. Alternate: L1, A2, (L2 dup), A5, A6, (A1 dup).
    assert merge_lexical_and_ann(lexical, ann, k=5, lexical_cap=2) == [1, 2, 5, 6]


def test_merge_stops_at_k():
    lexical = LexicalResult(chunk_ids=[1, 2, 3])
    ann = [(7, 0.9), (8, 0.8), (9, 0.7)]
    assert merge_lexical_and_ann(lexical, ann, k=4, lexical_cap=3) == [1, 7, 2, 8]


def test_merge_with_no_lexical_is_ann_order():
    ann = [(7, 0.9), (8, 0.8), (9, 0.7)]
    assert merge_lexical_and_ann(LexicalResult(), ann, k=10, lexical_cap=5) == [7, 8, 9]


# ------------------------------------------------------------------ per-paper cap


def test_cap_chunks_per_paper_keeps_rank_order():
    ranked = [1, 2, 3, 4, 5, 6]
    paper = {1: "a", 2: "a", 3: "b", 4: "a", 5: "b", 6: "c"}
    assert cap_chunks_per_paper(ranked, paper, max_per_paper=2) == [1, 2, 3, 5, 6]
    assert cap_chunks_per_paper(ranked, paper, max_per_paper=1) == [1, 3, 6]
    assert cap_chunks_per_paper([], paper) == []


# -------------------------------------------------------------------- nprobe


@pytest.mark.parametrize(
    ("nlist", "user", "expected"),
    [
        (100, None, 10),  # sqrt(100)
        (64, None, 8),  # sqrt(64) = 8, the floor for small indexes
        (4, None, 4),  # never more than nlist
        (16384, None, 128),  # sqrt; floor rises to 32 at 16384
        (16384, 4, 32),  # user value below the floor is raised
        (65536, None, 256),
        (1_000_000, None, 1000),  # cap rises to 1024 at 65536
        (100, 1000, 100),  # user value above nlist is clamped
        (100, 3, 8),
    ],
)
def test_pick_nprobe(nlist, user, expected):
    assert pick_nprobe(nlist, user) == expected


# ---------------------------------------------------------- Stage 1 non-academic handling


def test_shortlist_papers_passes_all_documents_when_corpus_fits_top_papers(
    tmp_path, make_index, unit_vectors
):
    from litkit.retrieval import shortlist_papers

    n_papers = 25
    ids = np.arange(100, 100 + n_papers, dtype=np.int64)
    index = make_index("hnsw", unit_vectors(n_papers, dim=16), ids=ids)
    index_path = tmp_path / "papers.faiss"
    faiss.write_index(index, str(index_path))

    # Even with embedder=None and small efsearch < n_papers, all papers pass through cleanly.
    got = shortlist_papers(
        "policy threshold",
        k=500,
        paper_index_path=index_path,
        embedder=None,
        efsearch=8,
    )
    assert got == sorted(ids.tolist())

    # Exact boundary (n_papers == k) also passes every paper through.
    assert (
        shortlist_papers("policy threshold", k=n_papers, paper_index_path=index_path, embedder=None)
        == sorted(ids.tolist())
    )

    # When n_papers > k, embedder is required and normal ranking runs.
    with pytest.raises(ValueError, match="embedder is required"):
        shortlist_papers("policy threshold", k=5, paper_index_path=index_path, embedder=None)

    class _ConstantEmbedder:
        def encode(self, texts):
            return np.ones((len(texts), 16), dtype=np.float32)

    ranked = shortlist_papers(
        "policy threshold",
        k=5,
        paper_index_path=index_path,
        embedder=_ConstantEmbedder(),
    )
    assert len(ranked) == 5
    assert set(ranked) <= set(ids.tolist())


def test_shortlist_papers_skips_paper_index_when_stage1_mode_is_none(tmp_path):
    from litkit.db import set_stage1_mode
    from litkit.retrieval import shortlist_papers

    db_path = tmp_path / "litkit.sqlite3"
    conn = init_db(db_path)
    set_stage1_mode(conn, "none")
    conn.commit()
    conn.close()

    # Missing paper index path is never opened when stage1_mode == "none".
    got = shortlist_papers(
        "any question",
        k=500,
        paper_index_path=tmp_path / "missing_papers.faiss",
        embedder=None,
        db_path=db_path,
        connect_db=connect_db,
    )
    assert got == []


def test_cli_shortlist_papers_handles_legacy_unwrapped_index_when_small(
    isolated_env, monkeypatch, unit_vectors
):
    from conftest import FakeEmbedder
    from litkit import cli

    ws = isolated_env
    index_path = ws / "indices" / "papers.faiss"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    raw = flat_ip_index(16)
    raw.add(unit_vectors(4, dim=16))
    faiss.write_index(raw, str(index_path))

    # Reset lazy runtime so cli binds to isolated_env.
    monkeypatch.setattr(cli, "_runtime", None)
    d = cli.deps()
    monkeypatch.setattr(d, "make_paper_embedder", lambda: (FakeEmbedder(16), {"dim": 16}))

    # Unwrapped legacy index lacks id_map; cli.shortlist_papers must load the embedder
    # and search rather than failing with ValueError when ntotal <= k.
    got = cli.shortlist_papers("query", k=500)
    assert len(got) == 4
    assert set(got) == {0, 1, 2, 3}
