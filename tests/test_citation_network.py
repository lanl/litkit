"""Verify the JATS bibliography, marker positions and reverse index through revisions."""

import json

from lxml import etree

from litkit.build.helpers import pack_body
from litkit.db.schema import init_db
from litkit.ingest.ingest import parse_jats


def test_reference_markers_follow_the_rendered_passage_and_table():
    source = """
    <article><front><article-meta><article-title>Gauge calibration</article-title>
      <abstract><p>Calibration used <xref ref-type="bibr" rid="r1">[1]</xref>.</p></abstract>
    </article-meta></front><body><sec><p>Measurements in the early paragraph
      cited <xref ref-type="bibr" rid="r1">[1]</xref> before the recorder was installed.</p>
      <p>Check reading <xref ref-type="bibr" rid="r2">[2]</xref>.</p>
      <table-wrap><label>Table 1</label><table><tbody><tr><td>A|B
        <xref ref-type="bibr" rid="r2">[2]</xref></td></tr></tbody></table></table-wrap>
      </sec></body><back><ref-list>
        <ref id="r1"><label>1</label><element-citation><article-title>Rain gauge setup</article-title>
        <year>2017</year><pub-id pub-id-type="pmc">345</pub-id></element-citation></ref>
        <ref id="r2"><mixed-citation>Field notes. <pub-id pub-id-type="doi">https://doi.org/10.123/example</pub-id></mixed-citation></ref>
      </ref-list></back></article>"""
    meta = parse_jats(etree.ElementTree(etree.fromstring(source)), include_tables=True)
    assert meta["references"][0]["pmcid"] == "PMC345"
    assert meta["references"][1]["doi"] == "10.123/example"
    for index, spans in meta["paragraph_citations"].items():
        for a, b, rid in spans:
            assert meta["paragraphs"][index][a:b] == ("[1]" if rid == "r1" else "[2]")
    assert [(chunk.citations) for chunk in pack_body(meta, 45, 0, 5)] == [("r1",), ("r2",), ("r2",)]
    assert (
        meta["abstract"][meta["abstract_citations"][0][0] : meta["abstract_citations"][0][1]]
        == "[1]"
    )


def test_reverse_lookup_tracks_insert_update_delete_and_rollback(tmp_path):
    conn = init_db(tmp_path / "index.sqlite")

    def refs(doi):
        return json.dumps([{"id": "r1", "doi": doi}])

    with conn:
        conn.execute("INSERT INTO papers(id,references_json) VALUES(7,?)", (refs("10.9/one"),))
    assert conn.execute("SELECT identifier,paper_id FROM citation_targets").fetchall() == [
        ("doi:10.9/one", 7)
    ]
    conn.execute("UPDATE papers SET references_json=?", (refs("10.9/two"),))
    assert conn.execute("SELECT identifier FROM citation_targets").fetchone()[0] == "doi:10.9/two"
    conn.rollback()
    assert conn.execute("SELECT identifier FROM citation_targets").fetchone()[0] == "doi:10.9/one"
    conn.execute("DELETE FROM papers")
    assert not conn.execute("SELECT identifier FROM citation_targets").fetchall()
    conn.close()


def test_section_bibliography_links_books_and_article_identifiers():
    ids = '<article-id pub-id-type="pmc">123</article-id><article-id pub-id-type="doi">DOI: 10.123/article</article-id>'
    body = """<body><sec><ref-list>
      <ref id="book"><element-citation publication-type="book"><source>Field Gauges</source></element-citation></ref>
      <ref id="paper"><mixed-citation><ext-link xmlns:xlink="http://www.w3.org/1999/xlink"
       xlink:href="https://dx.doi.org/10.123/paper">full text</ext-link></mixed-citation></ref>
    </ref-list></sec></body>"""
    for header in (ids, f"<front><article-meta>{ids}</article-meta></front>"):
        article = parse_jats(etree.ElementTree(etree.fromstring(f"<article>{header}{body}</article>")))
        assert (article["pmcid"], article["doi"]) == ("PMC123", "10.123/article")
        assert article["references"][0]["title"] == "Field Gauges"
        assert article["references"][1]["doi"] == "10.123/paper"
