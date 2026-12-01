# src/litkit/retrieval/helpers.py
"""Helper functions for retrieval operations.

Contains query term extraction, text normalization, and SQL helpers.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from itertools import groupby, pairwise
from pathlib import Path

from litkit.db.normalization import fold_search_dashes
from litkit.db.normalization import normalize_for_search_py as normalize_for_search_py
from litkit.db.normalization import sqlite_norm_expr as sqlite_norm_expr

# Stopwords for query term filtering
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "your",
    "about", "does", "what", "when", "where", "which", "who", "whom",
    "whose", "why", "how", "are", "is", "was", "were", "be", "been",
    "being", "of", "on", "in", "to", "a", "an", "as", "by", "at", "it",
    "its", "their", "them", "we", "you", "i", "can", "did", "not", "may",
    "has", "had", "but", "one", "use", "will",
}
# "all" is deliberately absent: as "ALL" it is acute lymphoblastic leukemia.

_ACRONYM_MAX_LEN = 4
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
# Lowercase plural "s" on an all-caps token ("TLRs", "RCTs", "CD4s").
_CAPS_PLURAL_S_RE = re.compile(r"(?<=[A-Z0-9])s\b")
# In all-caps text, a word this long with 2+ vowels reads as ordinary prose
# (LYMPHOMA, SIGNALING, CANCER), while long acronyms are usually vowel-poor
# (CRISPR, NSCLC, VEGFR). Five-letter words are ambiguous (COVID vs TUMOR), so
# they are not evidence either way.
_PROSE_WORD_MIN_LEN = 6
_VOWELS = frozenset("AEIOU")
_TOKEN_RE = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*")
_EN_FIGURE_DASH_BETWEEN_ALNUM_RE = re.compile(r"(?<=[^\W_])[‒–](?=[^\W_])")
_SUPERSCRIPT_DIGITS = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_RAISED_DIGITS_RE = re.compile(rf"[{_SUPERSCRIPT_DIGITS}]+")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7f]")
_ELEMENT_RE = re.compile(r"[A-Z][a-z]?")
_FORMULA_RE = re.compile(r"(?:[A-Z][a-z]?\d*)+")
_ISOTOPE_MASS_RE = re.compile(r"([0-9]{1,3})(?:m[0-9]*)?")
_RAISED_ACRONYM_RE = re.compile(
    rf"([{_SUPERSCRIPT_DIGITS}]+)([A-Z]{{3,4}})", re.ASCII | re.IGNORECASE
)
_ATOMIC_NUMBERS = {
    symbol: number
    for number, symbol in enumerate(
        (
            "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
            "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
            "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At "
            "Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn "
            "Nh Fl Mc Lv Ts Og"
        ).split(),
        start=1,
    )
}
_ATOMIC_NUMBERS.update(D=1, T=1)
# Separate numerical powers from identifiers before NFKC flattens their
# typography. A numeric exponent is not an ordinary integer (10⁶ ≠ 106).
_DECIMAL = r"\d+(?:[.,]\d+)?"
_LENGTH_UNIT = r"[fpnuµμmck]?m"
_EXPONENT = rf"[⁺⁻]?[{_SUPERSCRIPT_DIGITS}]+"
_QUANTITY_POWER_RE = re.compile(
    rf"(?<!\w)(?<!\w-)(?:{_DECIMAL}\s*[×·⋅xX-]\s*)?"
    rf"(?:{_DECIMAL}{_EXPONENT}|(?:{_DECIMAL}\s*)?{_LENGTH_UNIT}{_EXPONENT}(?!\w))"
)
# Both micromolar (µM) and micrometres (µm) become μm in a search. Recognize
# common units before lowercasing. A bare letter is ambiguous (16S rRNA, 14C).
_MEASUREMENT_RE = re.compile(
    r"\d+(?:-\d+)?(?:μ[^\W\d_]*|[fpnumk][mglLMs]|cm|[fpnumk](?:mol|Hz|Pa|Gy|Sv|Da)|mol|Å)"
)


def _superscript_pattern(s: str) -> str | None:
    """Match runs of characters present in this text with Unicode's <super> decomposition."""
    marks = {
        ch for ch in _NON_ASCII_RE.findall(s) if unicodedata.decomposition(ch).startswith("<super>")
    }
    return f"[{re.escape(''.join(sorted(marks)))}]+" if marks else None


def _leading_number(match: re.Match[str], *, cited: bool) -> str:
    """Interpret a leading note or mass, preserving typography for ambiguous acronyms."""
    following = _TOKEN_RE.match(match.string, match.end())
    if not following:
        return " "
    word = unicodedata.normalize("NFKC", following[0])
    acronym = word.isalpha() and word.lower() not in _STOPWORDS and bool(_acronym_stem(word))
    normalized = unicodedata.normalize("NFKC", match[0])
    mass = _ISOTOPE_MASS_RE.fullmatch(normalized)
    if not mass:
        return " "
    # A mass can prefix a formula or a named tracer such as ¹⁸F-FDG. For
    # ¹CD4 the mass is below carbon's atomic number, so it is a table note.
    formula, _, suffix = word.partition("-")
    if _FORMULA_RE.fullmatch(formula) and (not suffix.isdecimal() or formula in _ATOMIC_NUMBERS):
        elements = _ELEMENT_RE.findall(formula)
        number = int(mass[1])
        if all(symbol in _ATOMIC_NUMBERS for symbol in elements) and (
            number >= _ATOMIC_NUMBERS[elements[0]]
        ):
            # Keep the distinction between ²HSV and literal 2HSV until the
            # lexical backend can check for the labelled form inside the scope.
            if acronym and number > 1 and match[0].isdigit():
                return match[0]
            if not acronym or number > 1:
                return normalized
    return normalized if acronym and not cited else " "


def _query_superscript(match: re.Match[str]) -> str:
    if "⁺" in match[0] or "⁻" in match[0]:
        return " "
    # Standalone powers have been removed. After an identifier's final digit,
    # a pasted citation (IL-6¹, CD4¹) must leave the identifier searchable.
    before = match.string[match.start() - 1] if match.start() else ""
    after = match.string[match.end() : match.end() + 1]
    if not after.isalnum() and (before.isdecimal() or not before.isalnum()):
        return " "
    if not before.isalnum() and match[0][0].isdigit():
        return _leading_number(match, cited=False)
    return unicodedata.normalize("NFKC", match[0])


def _cited_reading(s: str, pattern: str, *, keep_isotope_labels: bool = False) -> str:
    def replace(match: re.Match[str]) -> str:
        before = s[match.start() - 1] if match.start() else ""
        after = s[match.end() : match.end() + 1]
        if before.isalnum() and after.isalnum():
            return _query_superscript(match)
        if keep_isotope_labels and not before.isalnum() and match[0][0].isdigit():
            return _leading_number(match, cited=True)
        return " "

    return re.sub(pattern, replace, s)


def _query_spellings(s: str) -> tuple[str, ...]:
    """Normalize a query, retaining both readings of an ambiguous superscript."""
    if s.isascii():
        return (s,)
    # Normalize the context first so e.g. IL‑6 and CD₄ are recognizable while
    # the superscript itself still carries its typographic information.
    raised = _superscript_pattern(s)
    if raised:
        parts = re.split(f"({raised})", s)
        parts[::2] = [unicodedata.normalize("NFKC", part) for part in parts[::2]]
        s = "".join(parts)
        s = re.sub(rf"{raised}(?:\s*[,;‐‒–—−⁻-]\s*{raised})+", " ", s)
    else:
        s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u00ad", "")
    s = _EN_FIGURE_DASH_BETWEEN_ALNUM_RE.sub("-", s)
    s = fold_search_dashes(s.replace("‒", " ").replace("–", " ").replace("—", " "))
    s = _QUANTITY_POWER_RE.sub(" ", s)
    if not raised:
        return (s,)
    numbered = re.sub(raised, _query_superscript, s)
    cited = _cited_reading(s, raised, keep_isotope_labels=True)
    return (numbered,) if numbered == cited else (numbered, cited)


def _is_prose_word(word: str) -> bool:
    """Whether an all-caps word reads as ordinary prose rather than an acronym."""
    lowered = word.lower()
    if lowered in _STOPWORDS and lowered != "and":
        return True
    return len(word) >= _PROSE_WORD_MIN_LEN and sum(ch in _VOWELS for ch in word.upper()) >= 2


def _is_all_caps_prose(s: str) -> bool:
    """Detect all-caps sentences/headings where uppercase does not mark acronyms.

    True only when the text has no lowercase ASCII letters (ignoring the plural
    "s" of tokens like "TLRs") and contains a stopword or a long, vowel-rich word:
    "WHAT IS THE ROLE OF RNA" and "B CELL LYMPHOMA" are prose, while keyword
    queries such as "EGFR NSCLC" or "HIV CRISPR" keep their acronyms.
    """
    if any(ch.isascii() and ch.islower() for ch in _CAPS_PLURAL_S_RE.sub("", s)):
        return False
    return any(_is_prose_word(w) for w in _ALPHA_WORD_RE.findall(s) if len(w) >= 2)


def _acronym_stem(token: str) -> str | None:
    """Return the 3-4 character all-caps acronym in a token, or None.

    A lowercase plural "s" is dropped ("TLRs" -> "TLR") so the term also matches
    the singular and numbered forms in the corpus.
    """
    # A mass number and element symbol (137Cs, 75As) is not a plural acronym.
    stem = token
    if len(token) > 3 and token.endswith("s") and not token[:-2].isdigit():
        stem = token[:-1]
    if 3 <= len(stem) <= _ACRONYM_MAX_LEN and stem.isascii() and stem.isupper():
        return stem
    return None


def _non_latin_letter(ch: str) -> bool:
    return not ch.isascii() and ch.isalpha() and not unicodedata.name(ch, "").startswith("LATIN ")


def _identifier_character(ch: str) -> bool:
    return ch.isascii() or not ch.isalpha() or unicodedata.name(ch, "").startswith(("LATIN ", "GREEK "))


def _identifier_spans(word: str) -> Iterator[str]:
    # Latin and Greek letters can belong to the same scientific name, as in
    # β-galactosidase and α2β1. Unspaced prose can occur on either side.
    if not any(ch.isalpha() and _identifier_character(ch) for ch in word):
        yield word
        return
    for _, chars in groupby(word, key=_identifier_character):
        if span := "".join(chars).strip("-_"):
            yield span


def _has_digit_or_joiner(term: str) -> bool:
    return "-" in term or "_" in term or any(ch.isdigit() for ch in term)


def _split_at_script_change(left: str, right: str) -> bool:
    # A Latin run can stand on its own when pasted beside another script.
    # Keep an explicit join in β-catenin, but retain the acronym in TNF-α.
    latin = right if _non_latin_letter(left[0]) else left
    term = latin.strip("-_")
    if len(term) < 3:
        return False
    if _acronym_stem(term) or _has_digit_or_joiner(term):
        return True
    return len(term) >= 5 and left[-1] not in "-_" and right[0] not in "-_"


def _query_words(text: str) -> Iterator[str]:
    for word in _TOKEN_RE.findall(text):
        if word.isascii():
            yield word
            continue
        for span in _identifier_spans(word):
            if span.isascii() or _MEASUREMENT_RE.fullmatch(span):
                yield span
                continue
            runs = ["".join(chars) for _, chars in groupby(span, key=_non_latin_letter)]
            start = end = 0
            for left, right in pairwise(runs):
                end += len(left)
                if _split_at_script_change(left, right):
                    yield span[start:end].strip("-_")
                    start = end
            yield span[start:].strip("-_")


def _extract_query_terms(normalized: str) -> Iterator[tuple[str, bool]]:
    """Extract case-preserved query terms and acronym flags from a normalized spelling.

    Tokenize alphanumeric/hyphen/underscore words of at least 3
    characters, checking uppercase status before lowercasing. All-uppercase
    3-4 character tokens, and their lowercase-"s" plurals, are flagged as
    acronyms unless the input is all-caps prose.
    """
    allow_acronyms = not _is_all_caps_prose(normalized)
    for w in _query_words(normalized):
        if len(w) < 3:
            continue
        if w.endswith("s") and not w.isascii() and _RAISED_ACRONYM_RE.fullmatch(w[:-1]):
            w = w[:-1]
        stem = _acronym_stem(w) if allow_acronyms else None
        term = stem or w
        if term.lower() in _STOPWORDS:
            continue
        is_acronym = stem is not None
        if len(w) >= 5 or is_acronym or _has_digit_or_joiner(w):
            yield term, is_acronym


class _AcronymAlternative(str):
    """A normalized bare acronym and the numbered forms it can stand in for."""

    labels: tuple[str, ...]

    def __new__(cls, acronym: str, labels: tuple[str, ...] = ()):
        value = super().__new__(cls, acronym)
        value.labels = labels
        return value


def query_terms(s: str) -> list[str]:
    """Extract meaningful query terms from a string.

    Applies NFKC and dash normalization, extracts hyphen/underscore-joined
    alphanumeric tokens of 3+ characters,
    filters out stopwords, and lowercases kept terms while preserving order.
    Keeps tokens that are:
    - 5+ characters long
    - 3-4 character all-uppercase acronyms, plural "s" dropped (unless input
      is all-caps prose)
    - Contain digits
    - Contain underscores or hyphens

    Args:
        s: Input string (typically a question)

    Returns:
        Unique query terms in original order, followed by alternate readings of
        ambiguous superscripts
    """
    terms = []
    labels_by_acronym: dict[str, list[str]] = {}
    for spelling in _query_spellings(s):
        for term, _ in _extract_query_terms(spelling):
            normalized = normalize_for_search_py(term)
            terms.append(normalized)
            if marked := _RAISED_ACRONYM_RE.fullmatch(term):
                labels_by_acronym.setdefault(marked[2].lower(), []).append(normalized)
    unique = list(dict.fromkeys(terms))
    # Every reader gets normalized strings for both interpretations. The SQL
    # backend also knows which bare acronyms were added solely as alternatives.
    unique.extend(
        _AcronymAlternative(acronym, tuple(labels))
        for acronym, labels in labels_by_acronym.items()
        if acronym not in terms
    )
    return unique


def escape_like(s: str, esc: str = "\\") -> str:
    """Escape special characters for SQL LIKE patterns.
    
    Args:
        s: Input string
        esc: Escape character (default backslash)
    
    Returns:
        Escaped string safe for LIKE
    """
    # Order matters: escape the escape char first
    s = s.replace(esc, esc + esc)
    s = s.replace("%", esc + "%")
    s = s.replace("_", esc + "_")
    return s


def avg_chunks_for_papers(
    pids: list[int],
    *,
    db_path: Path,
    connect_db,
    load_temp_candidates,
) -> float:
    """Calculate average chunks per paper for a list of paper IDs.
    
    Args:
        pids: List of paper IDs
        db_path: Path to SQLite database
        connect_db: Function to connect to DB
        load_temp_candidates: Function to load temp candidates table
    
    Returns:
        Average number of chunks per paper (0.0 if no papers)
    """
    if not pids:
        return 0.0
    conn = connect_db(db_path)
    try:
        load_temp_candidates(conn, pids)
        rows = conn.execute(
            """
            SELECT cp.id, COUNT(c.id)
            FROM cand_papers cp
            LEFT JOIN chunks c ON c.paper_id = cp.id
            GROUP BY cp.id
            """
        ).fetchall()
        return sum(n for _, n in rows) / len(rows) if rows else 0.0
    finally:
        conn.close()
