"""JATS figure passages across parsing, packing and a real CLI rebuild."""

import io
import json
from contextlib import closing

import pytest
from test_build_and_query import FLAT, _db, _ok, litkit
from test_portable_vectors import MODELS

from conftest import write_tar
from litkit.build.helpers import pack_body
from litkit.ingest import parse_xml_fileobj
from litkit.portable.articles import parser_options
from litkit.portable.release import export_vectors, validate_settings
from litkit.portable.restore import rebuild_from_vectors

ARTICLE = b"""<article xmlns="urn:jats">
  <front><article-meta>
    <article-id pub-id-type="publisher-id" specific-use="corpus-source">gauge.pdf</article-id>
    <title-group><article-title>Calibration</article-title></title-group>
  </article-meta></front>
  <body><sec sec-type="page" id="page-5"><label>5</label>
    <p>Before.</p>
    <fig><label>Figure 2.</label>
      <caption><title>Sensor <italic>response</italic>.</title>
        <p>Quartzite traces <xref ref-type="bibr" rid="r1">[1]</xref>.</p>
        <p>Earlier work <xref ref-type="bibr" rid="r2">[2]</xref>.</p></caption>
      <graphic>Image data</graphic>
    </fig>
    <p>After.</p>
  </sec></body>
  <back><ref-list>
    <ref id="r1"><mixed-citation>Calibration methods</mixed-citation></ref>
    <ref id="r2"><mixed-citation>Earlier work</mixed-citation></ref>
  </ref-list></back>
</article>"""


def test_nested_and_floated_captions_have_independent_passages():
    xml = b"""<article><body><sec><title>Figure</title>
      <p>See <fig><caption><p>Nested.</p></caption></fig>details.</p>
      <fig><caption><title>Next.</title></caption></fig>
      <fig><label>Image only</label><graphic/></fig>
      <supplementary-material><fig><caption><p>Supplement.</p></caption></fig></supplementary-material>
      <boxed-text><caption><p>Box.</p></caption></boxed-text>
      <table-wrap><caption><p>Table caption.</p></caption></table-wrap>
    </sec></body>
    <floats-group><fig-group><fig><label>Fig. 3</label>
      <caption><p>Floated.</p></caption></fig></fig-group></floats-group></article>"""
    meta = parse_xml_fileobj(io.BytesIO(xml), include_figures=True)
    assert meta is not None
    chunks = pack_body(meta, 1200, 300, 200)
    assert [(c.section, c[0]) for c in chunks] == [
        ("Figure", "See details."),
        ("Figure", "Nested."),
        ("Figure", "Next."),
        ("Fig. 3", "Fig. 3: Floated."),
    ]


def test_group_caption_and_individual_panels_are_separate():
    xml = b"""<article><body><p>See <fig-group><label>Figure 4</label>
      <caption><p>Quartzite <xref ref-type="bibr" rid="r1">[1]</xref>.</p></caption>
      <fig><label>A</label><graphic/></fig>
      <fig><label>B</label><caption><p>Close-up.</p></caption></fig>
    </fig-group>below.</p></body></article>"""
    meta = parse_xml_fileobj(io.BytesIO(xml), include_figures=True)
    chunks = pack_body(meta, 1200, 300, 200)
    assert [(c.section, c[0], c.citations) for c in chunks] == [
        (None, "See below.", ()),
        ("Figure 4", "Figure 4: Quartzite [1].", ("r1",)),
        ("B", "B: Close-up.", ()),
    ]
    # Unchanged text is required to verify passage hashes in older releases.
    legacy = parse_xml_fileobj(io.BytesIO(xml))
    assert legacy["paragraphs"] == ["See Figure 4 below."]


@pytest.mark.parametrize("figures", [False, True])
def test_inline_supplement_labels_and_tables_survive(figures):
    xml = b"""<article><body>
      <p>See <supplementary-material><label>Appendix S1</label></supplementary-material> for details.</p>
      <supplementary-material>
        <fig><caption><p>Supplementary figure.</p></caption></fig>
        <table-wrap><label>Table S1</label><caption><p>Amplification.</p></caption>
          <table><tbody><tr><td>1.207</td></tr></tbody></table>
        </table-wrap>
      </supplementary-material>
    </body></article>"""
    meta = parse_xml_fileobj(io.BytesIO(xml), include_figures=figures, include_tables=True)
    assert meta["paragraphs"] == [
        "See Appendix S1 for details.",
        "Table S1: Amplification.\n| 1.207 |",
    ]


def test_figure_and_table_flags_are_independent():
    xml = b"""<article><body><p>Body.
        <fig><label>Fig 1</label><caption><p>Caption.</p></caption></fig>
        <table-wrap><label>Table 1</label><caption><p>Data.</p></caption></table-wrap>
    </p></body></article>"""
    tables = parse_xml_fileobj(io.BytesIO(xml), include_tables=True)
    both = parse_xml_fileobj(io.BytesIO(xml), include_tables=True, include_figures=True)
    assert tables["paragraphs"] == ["Body.", "Table 1: Data."]
    assert both["paragraphs"] == ["Body.", "Fig 1: Caption.", "Table 1: Data."]


def test_caption_citations_require_the_whole_marker():
    meta = parse_xml_fileobj(io.BytesIO(ARTICLE), include_figures=True)
    assert meta is not None
    text = meta["paragraphs"][1]
    assert text == "Figure 2. Sensor response. Quartzite traces [1]. Earlier work [2]."
    assert [(text[a:b], rid) for a, b, rid in meta["paragraph_citations"][1]] == [
        ("[1]", "r1"),
        ("[2]", "r2"),
    ]
    for limit in (1, 3, text.index("[1]") + 4):
        short = parse_xml_fileobj(io.BytesIO(ARTICLE), include_figures=True, max_figure_chars=limit)
        assert short is not None
        assert len(short["paragraphs"][1]) <= limit
        assert not short.get("paragraph_citations")


@pytest.mark.parametrize("suffix", [".tar", ".tar.gz"])
def test_rebuild_indexes_searchable_caption_with_its_page_and_reference(
    isolated_env, tmp_path, suffix
):
    tars = tmp_path / "tars"
    tars.mkdir()
    write_tar(tars / ("data" + suffix), {"gauge.xml": ARTICLE.decode()})
    build = [
        "--build-only",
        "--faiss-writer",
        "--tar-dir",
        str(tars),
        "--rebuild",
        "--parse-workers",
        "2",
        *FLAT,
    ]
    _ok(litkit(isolated_env, *build))
    with closing(_db(isolated_env)) as conn:
        assert not conn.execute("SELECT id FROM chunks WHERE text LIKE '%Quartzite%'").fetchall()

    _ok(litkit(isolated_env, *build, "--include-figures", "--max-figure-chars", "54"))
    with closing(_db(isolated_env)) as conn:
        before, caption, after = conn.execute(
            "SELECT text, section, page, cited_refs FROM chunks WHERE ord >= 0 ORDER BY ord"
        )
        assert before == ("Before.", None, 5, None)
        assert after == ("After.", None, 5, None)
        assert caption[0].startswith("Figure 2. Sensor response. Quartzite traces [1].")
        assert len(caption[0]) <= 54
        assert "[2]" not in caption[0]
        assert caption[1:3] == ("Figure 2", 5)
        assert json.loads(caption[3]) == ["r1"]
        refs = json.loads(conn.execute("SELECT references_json FROM papers").fetchone()[0])
        assert refs[0]["id"] == "r1"

    proc = _ok(litkit(isolated_env, "search-passages", "Quartzite", "--mode", "exact", "--json"))
    (hit,) = json.loads(proc.stdout)["results"]
    assert hit["section"] == "Figure 2"
    assert hit["citation_handle"] == "file:gauge.pdf#p:5"

    release = tmp_path / "release"
    restored = tmp_path / "restored"
    manifest = export_vectors(isolated_env, release, settings=MODELS)
    settings = manifest["sources"][0]["settings"]
    assert settings["include_figures"] is True
    assert settings["max_figure_chars"] == 54
    assert not any(rebuild_from_vectors(release, tars, restored).values())
    with closing(_db(restored)) as conn:
        assert (
            conn.execute(
                "SELECT text, section, page, cited_refs FROM chunks WHERE ord = 1"
            ).fetchone()
            == caption
        )


def test_legacy_releases_skip_figures_and_invalid_settings_are_rejected():
    legacy = dict(
        litkit_version="0.6.0",
        chunk_target_chars=1200,
        chunk_min_chars=300,
        chunk_overlap=200,
        include_tables=False,
        max_table_chars=4000,
        **MODELS,
    )
    validate_settings(legacy, "specter2")
    meta = parse_xml_fileobj(io.BytesIO(ARTICLE), **parser_options(legacy))
    assert meta["paragraphs"] == ["Before.", "After."]
    for changes in (
        {"include_figures": "false"},
        {"include_figures": True},
        {"max_figure_chars": 0},
    ):
        with pytest.raises(ValueError, match="figure"):
            validate_settings(legacy | changes, "specter2")


def test_invalid_caption_limit_fails_before_build(isolated_env):
    result = litkit(isolated_env, "--include-figures", "--max-figure-chars", "0")
    assert result.returncode != 0
    assert "--max-figure-chars must be a positive integer" in result.stderr
