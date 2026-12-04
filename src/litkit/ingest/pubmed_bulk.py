"""Stream independently identified citations from NLM PubMed XML distributions."""

from __future__ import annotations

import io
import re
from types import SimpleNamespace

from lxml import etree


def is_article_set(stream):
    """Read the XML root without consuming ordinary JATS member data."""
    parser = etree.XMLPullParser(
        events=("start",),
        resolve_entities=False,
        load_dtd=False,
        no_network=True,
        recover=True,
        huge_tree=True,
    )
    # Tar and gzip streams buffer lookahead. A long prolog is uncommon and may need a rewind.
    prefix = stream.peek(8192)
    try:
        parser.feed(prefix)
        event = next(parser.read_events(), None)
        if event is None:
            stream.read(len(prefix))
            try:
                while (block := stream.read(8192)) and event is None:
                    parser.feed(block)
                    event = next(parser.read_events(), None)
            finally:
                stream.seek(0)
        return event is not None and etree.QName(event[1]).localname == "PubmedArticleSet"
    except etree.XMLSyntaxError:
        return False


def _records(stream):
    context = etree.iterparse(
        stream,
        events=("end",),
        resolve_entities=False,
        load_dtd=False,
        no_network=True,
        huge_tree=True,
    )
    for _, element in context:
        parent = element.getparent()
        if parent is None or parent.getparent() is not None:
            continue
        if etree.QName(parent).localname != "PubmedArticleSet":
            raise ValueError("Expected a PubmedArticleSet in the PubMed distribution")
        tag = etree.QName(element).localname
        if tag == "DeleteCitation":
            raise ValueError(
                "PubMed DeleteCitation requires a deletion update. Use the annual baseline for a fresh build."
            )
        if tag in {"PubmedArticle", "PubmedBookArticle"}:
            pmid = element.xpath(
                "string(./*[local-name()='MedlineCitation' or local-name()='BookDocument']/*[local-name()='PMID'][1])"
            ).strip()
            if not re.fullmatch(r"[0-9]+", pmid):
                raise ValueError("PubMed bulk record has no valid PMID")
            yield pmid, etree.tostring(element, encoding="utf-8", with_tail=False)
        element.clear()
        while element.getprevious() is not None:
            del parent[0]


def member_records(member, stream, *, distribution=False, open_legacy=None):
    """Keep single tar members compatible and give compound records stable PMID keys."""
    if not distribution and not is_article_set(stream):
        yield member, stream
        return
    if open_legacy is not None and (original := open_legacy(member, stream)) is not None:
        # Releases built before per-PMID keys refer to the whole physical member.
        # Read its original bytes for the publisher fingerprint and sidecar metadata.
        with original:
            yield member, original
    # Common one-record tar members retain their exact original bytes and name.
    # A large official distribution never needs to be buffered in memory.
    if not distribution and member.size <= 1024 * 1024:
        stream = io.BytesIO(stream.read())
    records = _records(stream)
    first = next(records, None)
    if first is None:
        return
    second = next(records, None)
    if second is None and not distribution:
        stream.seek(0)
        yield (
            SimpleNamespace(
                name=member.name, size=member.size, mtime=member.mtime, bulk_record=True
            ),
            stream,
        )
        return
    from itertools import chain

    for pmid, data in chain((first,), (second,) if second else (), records):
        item = SimpleNamespace(
            name=f"{member.name}#pmid={pmid}", size=len(data), mtime=member.mtime, bulk_record=True
        )
        yield item, io.BytesIO(data)


def record_name(member, meta):
    """Name the logical input consistently, including when a set changes its record count."""
    if getattr(member, "bulk_record", False):
        suffix = "#pmid=" + meta["pmid"]
        if not member.name.endswith(suffix):
            return member.name + suffix
    return member.name
