"""Fetch and verify only the articles selected by a vector query."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from litkit.db.handoff import readable_database
from litkit.portable import articles
from litkit.portable.release import digest, read_manifest
from litkit.portable.record import file_hash
from litkit.retrieval.progressive import _score_exact_text, extract_exact_terms
from litkit.retrieval.search import faiss_search


def fetch_pmc(pmcid):
    if not re.fullmatch(r"PMC[0-9]+", pmcid or ""):
        raise ValueError("No fetchable PMCID")
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    request = Request(url, headers={"User-Agent": "LitKit (https://github.com/lanl/litkit)"})
    with urlopen(request, timeout=30) as response:
        return response.read()


def verified_manifest(release, cache):
    """Reuse file verification across CLI calls while file identity and timestamps match."""
    manifest = read_manifest(release, verify=False)
    record = Path(cache) / "releases" / (digest(str(release.resolve())) + ".json")
    try:
        prior = json.loads(record.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        prior = {}
    checked = {}
    for name, expected in manifest["checksums"].items():
        path = release / name
        stat = path.stat()
        identity = [
            expected,
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        ]
        if prior.get(name) != identity and file_hash(path) != expected:
            raise ValueError(f"Release checksum mismatch for {name}")
        checked[name] = identity
    if checked != prior:
        articles.write_cache(record, json.dumps(checked).encode())
    return manifest


def search_vectors(release, query, *, cache, limit=10, mode="semantic", fetch=None):
    if not query.strip() or limit < 1 or mode not in ("semantic", "hybrid"):
        raise ValueError("Supply a query, positive limit and semantic or hybrid mode")
    release = Path(release)
    manifest = verified_manifest(release, cache)
    count = manifest["indices"]["chunks"]["count"]
    result = {"passages": [], "unavailable": []}
    if not count:
        return result
    model = articles.load_model(
        "chunks", manifest["stage1_mode"], articles.model_settings(manifest, "chunks")
    )
    ids, scores, _ = faiss_search(
        release / "chunks.faiss",
        model.encode([query]),
        min(count, limit * (3 if mode == "hybrid" else 1)),
    )
    configs = {s["name"]: s["settings"] for s in manifest["sources"]}
    by_paper = {}
    with readable_database(release / "mapping.sqlite3") as mapping:
        for rank, (cid, score) in enumerate(zip(ids, scores, strict=True)):
            row = mapping.execute(
                """SELECT p.paper_id,p.ord,p.digest,a.metadata FROM passages p
                JOIN articles a ON a.id=p.paper_id WHERE p.id=?""",
                (cid,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unmapped chunk vector {cid}")
            pid, ordinal, checksum, metadata = row
            hits = by_paper.setdefault(pid, [])
            hits.append((rank, cid, ordinal, checksum, score, metadata))
        available = []
        retry_after = 0.0
        for pid, hits in by_paper.items():
            metadata = json.loads(hits[0][-1])
            settings = articles.settings_for_article(mapping, pid, configs)
            path = articles.cache_path(cache, manifest, pid)
            try:
                if path.is_file():
                    raw = path.read_bytes()
                else:
                    if fetch is None:
                        time.sleep(max(0, retry_after - time.monotonic()))
                        retry_after = time.monotonic() + 0.35
                    raw = (fetch or fetch_pmc)(metadata.get("pmcid"))
                meta = articles.parse_cached(raw, metadata, settings)
                if not articles.license_allowed(meta, manifest):
                    raise ValueError("Article license differs from the selected release licenses")
                if not path.exists():
                    articles.write_cache(path, raw)
                by_ord = {
                    o: (text, page, section)
                    for o, text, page, section, _ in articles.passages(meta, settings)
                }
            except (OSError, URLError, ValueError) as error:
                result["unavailable"].append(
                    {
                        "paper_id": pid,
                        "pmcid": metadata.get("pmcid"),
                        "title": metadata.get("title"),
                        "reason": str(error),
                    }
                )
                continue
            for rank, cid, ordinal, expected, score, _ in hits:
                passage = by_ord.get(ordinal)
                if not passage or digest(passage[0]) != expected:
                    result["unavailable"].append(
                        {
                            "paper_id": pid,
                            "chunk_id": cid,
                            "ord": ordinal,
                            "pmcid": metadata.get("pmcid"),
                            "title": metadata.get("title"),
                            "reason": "Passage text hash differs from the release",
                        }
                    )
                    continue
                text, page, section = passage
                available.append(
                    (
                        rank,
                        dict(
                            paper_id=pid,
                            chunk_id=cid,
                            ord=ordinal,
                            text=text,
                            page=page,
                            section=section,
                            score=score,
                            **metadata,
                        ),
                    )
                )
    available.sort(key=lambda item: item[0])
    ranked = [hit for _, hit in available]
    if mode == "hybrid":
        terms = extract_exact_terms(query)
        lexical = [
            (i, _score_exact_text(hit["text"], terms, title=hit.get("title") or ""))
            for i, hit in enumerate(ranked)
        ]
        lexical.sort(key=lambda pair: pair[1], reverse=True)
        for rank, hit in enumerate(ranked, start=1):
            hit["score"] = 1 / (60 + rank)
        for rank, (i, (matches, _)) in enumerate(lexical, start=1):
            if matches:
                ranked[i]["score"] += 1 / (60 + rank)
        ranked.sort(key=lambda hit: hit["score"], reverse=True)
    result["passages"] = ranked[:limit]
    return result
