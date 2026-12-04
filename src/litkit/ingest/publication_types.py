"""Publication categories shared by archive ingestion and retrieval filters."""

import hashlib
import json
import re

PUBLICATION_TYPES = frozenset({
    "research", "review", "systematic-review", "meta-analysis", "editorial",
    "comment", "perspective", "letter", "case-report", "correction", "retraction", "other",
})
_ALIASES = {
    "research-article": "research", "original-research": "research",
    "research-articles": "research", "original-article": "research",
    "review-article": "review", "reviews": "review", "systematic-reviews": "systematic-review",
    "meta-analyses": "meta-analysis", "article-commentary": "comment", "commentary": "comment",
    "perspectives": "perspective", "opinion": "perspective", "case-reports": "case-report",
    "published-erratum": "correction", "erratum": "correction", "retraction-of-publication": "retraction",
    "clinical-trial": "research", "randomized-controlled-trial": "research", "observational-study": "research",
}


def classify(labels):
    types = set()
    retracted = False
    for label in labels:
        key = re.sub(r"[\s_]+", "-", label.strip().casefold())
        if key in {"retracted", "retracted-article", "retracted-publication"}:
            retracted = True
        category = _ALIASES.get(key, key)
        if category in PUBLICATION_TYPES and category != "other":
            types.add(category)
    return sorted(types or {"other"}), retracted


def publication_source(path, member, meta):
    """Identify the exact member revision that supplied a paper's publication metadata."""
    identity = [path, member.size, float(member.mtime), meta.get("pmid"), meta.get("pmcid"),
                meta["title"], meta["abstract"]]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).digest()


def publication_fields(meta, manifest_article):
    """Return the stored raw type, normalized types and retraction flag."""
    types = meta.get("publication_types", ["other"])
    retracted = bool(meta.get("retracted"))
    if manifest_article is not None:
        evidence = manifest_article.get("source_types")
        if meta.get("article_type") is not None and evidence is not None and "jats" not in evidence:
            # text-fetch's PDF converter supplies a generic research-article
            # wrapper even for technical reports. Only the publisher can assign
            # its category. Preserve the wrapper's raw attribute for inspection.
            types = []
            retracted = False
        types, marked = classify([*types, *manifest_article.get("publication_types", [])])
        retracted = retracted or marked or manifest_article.get("retracted") is True
    return meta.get("article_type"), json.dumps(types), int(retracted)


def result_fields(raw, types, retracted):
    """Represent SQL NULL as unknown for papers built with older schemas."""
    return {
        "article_type": raw,
        "types": json.loads(types) if types else [],
        "retracted": bool(retracted) if retracted is not None else None,
    }
