"""Fetch and verify only the articles selected by a vector query."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from litkit.db.handoff import readable_database
from litkit.index.io import faiss_load_cached
from litkit.portable import articles
from litkit.portable.record import file_hash
from litkit.portable.release import check_index_metadata, digest, read_manifest
from litkit.retrieval.progressive import _score_exact_text, extract_exact_terms
from litkit.retrieval.search import faiss_search


def fetch_article(identifier):
    if re.fullmatch(r"PMC[0-9]+", identifier):
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{identifier}/fullTextXML"
    elif re.fullmatch(r"[0-9]+", identifier):
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={identifier}&retmode=xml"
    else:
        raise ValueError("No fetchable PMCID or PMID")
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
    if not isinstance(prior, dict):
        prior = {}
    checked = {}
    # Keep the searched chunks index last so the first query reuses its loaded handle.
    for name in sorted(manifest["checksums"], key=lambda name: name == "chunks.faiss"):
        expected = manifest["checksums"][name]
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
        descriptor = manifest["indices"].get(name.removesuffix(".faiss"))
        if descriptor is not None:
            identity.append(descriptor)
        if prior.get(name) != identity:
            if file_hash(path) != expected:
                raise ValueError(f"Release checksum mismatch for {name}")
            if descriptor is not None:
                check_index_metadata(faiss_load_cached(path), descriptor, name)
        checked[name] = identity
    if checked != prior:
        articles.write_cache(record, json.dumps(checked).encode())
    return manifest


def verified_hits(fetch, mapping, pid, metadata, settings, manifest, cache, hits):
    """Keep each verified ordinal with the metadata of the XML that supplied it."""
    expected = {ordinal: checksum for _, _, ordinal, checksum, *_ in hits}
    matches = {}
    member = hits[0][-2]
    available = False
    error = ValueError("No fetchable PMCID or PMID")

    def collect(raw, meta, identifier):
        nonlocal available
        if not articles.license_allowed(meta, manifest):
            raise ValueError("Article license differs from the selected release licenses")
        available = True
        attribution = dict(metadata)
        attribution.pop("publication_source", None)
        attribution.update(
            articles.status_fields(meta, hashlib.sha256(raw).digest(), member, metadata)
        )
        attribution.update(
            source_identifier=identifier,
            license=meta.get("license"),
            license_url=meta.get("license_url"),
        )
        for ordinal, text, page, section, _ in articles.passages(meta, settings):
            if ordinal not in matches and ordinal in expected and digest(text) == expected[ordinal]:
                matches[ordinal] = (text, page, section, attribution)

    pending = []
    path = articles.cache_path(cache, manifest, pid)
    for identifier, candidate in articles.cache_sources(path, metadata):
        try:
            raw, meta = articles.read_cached_article(candidate, mapping, pid, metadata, settings)
            collect(raw, meta, identifier)
        except (OSError, ValueError) as exc:
            if identifier:
                pending.append((identifier, candidate))
            elif not isinstance(exc, FileNotFoundError):
                error = exc
        if len(matches) == len(expected):
            return matches
    for identifier, candidate in pending:
        try:
            raw = fetch(identifier)
            meta = articles.parse_cached(raw, metadata, settings)
            collect(raw, meta, identifier)
            articles.write_cached_article(candidate, raw)
        except (OSError, ValueError) as exc:
            error = exc
        if len(matches) == len(expected):
            break
    if not available:
        raise error
    return matches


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
    retry_after = 0.0

    def download(identifier):
        nonlocal retry_after
        if fetch:
            return fetch(identifier)
        time.sleep(max(0, retry_after - time.monotonic()))
        retry_after = time.monotonic() + 0.35
        return fetch_article(identifier)

    with readable_database(release / "mapping.sqlite3") as mapping:
        articles.prepare_shared_editions(mapping)
        for rank, (cid, score) in enumerate(zip(ids, scores, strict=True)):
            row = mapping.execute(
                """SELECT p.paper_id,p.ord,p.digest,a.current_file,a.metadata FROM passages p
                JOIN articles a ON a.id=p.paper_id WHERE p.id=?""",
                (cid,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unmapped chunk vector {cid}")
            pid, ordinal, checksum, member, metadata = row
            hits = by_paper.setdefault(pid, [])
            hits.append((rank, cid, ordinal, checksum, score, member, metadata))
        available = []
        for pid, hits in by_paper.items():
            metadata = json.loads(hits[0][-1])
            settings = articles.settings_for_article(
                pid, articles.article_sources(mapping, pid), configs
            )
            try:
                by_ord = verified_hits(
                    download, mapping, pid, metadata, settings, manifest, cache, hits
                )
            except (OSError, URLError, ValueError) as error:
                result["unavailable"].append(
                    {
                        "paper_id": pid,
                        "pmcid": metadata.get("pmcid"),
                        "pmid": metadata.get("pmid"),
                        "title": metadata.get("title"),
                        "reason": str(error),
                    }
                )
                continue
            for rank, cid, ordinal, _, score, _, _ in hits:
                passage = by_ord.get(ordinal)
                if passage is None:
                    result["unavailable"].append(
                        {
                            "paper_id": pid,
                            "chunk_id": cid,
                            "ord": ordinal,
                            "pmcid": metadata.get("pmcid"),
                            "pmid": metadata.get("pmid"),
                            "title": metadata.get("title"),
                            "reason": "Passage text hash differs from the release",
                        }
                    )
                    continue
                text, page, section, provenance = passage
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
                            **provenance,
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
