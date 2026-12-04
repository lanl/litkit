"""Publication categories shared by archive ingestion and retrieval filters."""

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
