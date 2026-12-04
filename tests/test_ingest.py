"""Tests for litkit.ingest: JATS/PubMed parsing, chunk packing, tar and manifest handling."""

import errno
import io
import tarfile
from contextlib import closing
from pathlib import Path
from threading import Event

import pytest

from conftest import CORPUS, jats, pubmed_xml, write_tar
from litkit.build.helpers import pack_paragraphs as build_pack_paragraphs
from litkit.ingest import (
    count_tar_xml_members,
    is_uncompressed_tar,
    iter_tar_paths,
    iter_tar_xml_streams,
    pack_paragraphs,
    parallel_iter_tar_articles,
    parse_xml_fileobj,
    shard_filter,
)


def _parse(text):
    return parse_xml_fileobj(io.BytesIO(text.encode("utf-8")))


# ---------------------------------------------------------------------------- parsing


def test_parse_jats_fields():
    meta = _parse(jats(**CORPUS["hiv"]))
    assert meta["pmcid"] == "PMC100001"  # not the pmcid-ver or pmcaid ids
    assert meta["pmid"] == "900001"
    assert meta["title"] == "HIV entry requires CD4"
    assert meta["abstract"] == "HIV binds CD4 and CCR5 on T cells."
    assert meta["paragraphs"] == CORPUS["hiv"]["paragraphs"]  # ref-list text excluded


def test_parse_jats_keeps_nonempty_body_paragraphs_in_order():
    xml = """<article><body><sec>
        <p>Level  the <italic>base.</italic></p>
        <p/><p>   </p>
        <table-wrap><p>Table text.</p></table-wrap>
        <fig><p>Figure text.</p></fig>
        <boxed-text><caption><p>Caption text.</p></caption></boxed-text>
        <ref-list><p>Reference text.</p></ref-list>
        <p>Record the pressure reading in the log before proceeding.</p>
        <p>✓</p>
    </sec></body></article>"""
    assert _parse(xml)["paragraphs"] == [
        "Level the base.",
        "Record the pressure reading in the log before proceeding.",
        "✓",
    ]


def test_corpus_source_marker_precedes_legacy_publisher_id():
    ids = '<article-id pub-id-type="publisher-id">vendor.pdf</article-id>'
    marked = '<article-id pub-id-type="publisher-id" specific-use="{}">{}</article-id>'

    def parse(ids):
        xml = f"<article><front><article-meta>{ids}</article-meta></front><body><p>Text.</p></body></article>"
        return parse_xml_fileobj(io.BytesIO(xml.encode()), "vendor.pdf.xml")

    assert parse(ids + marked.format("corpus-source", "manuals/gauge.pdf"))["source_path"] == "manuals/gauge.pdf"
    assert "source_path" not in parse(marked.format("other", "vendor.pdf"))
    for path in ["/home/user/manual.pdf", "../manual.pdf", r"..\manual.pdf", "C:/manual.pdf"]:
        assert "source_path" not in parse(marked.format("corpus-source", path))


def test_parse_jats_whitespace_is_collapsed():
    xml = jats(title="A\n   split\ttitle", abstract="one\n\n two", pmcid="PMC1")
    meta = _parse(xml)
    assert meta["abstract"] == "one two"
    # The title comes from string(), which keeps internal whitespace as written.
    assert meta["title"] == "A\n   split\ttitle"


def test_parse_pubmed_record():
    meta = _parse(pubmed_xml("900005", "A PubMed record", "Only an abstract."))
    assert meta == {
        "pmid": "900005",
        "pmcid": "",
        "text_source": "pubmed",
        "title": "A PubMed record",
        "abstract": "Only an abstract.",
        "paragraphs": [],
        "publication_types": ["other"],
        "retracted": False,
    }


@pytest.mark.parametrize("data", [b"", b"\x00\x01binary", b'<?xml version="1.0"?><article/>'])
def test_parse_returns_none_for_unusable_input(data):
    assert parse_xml_fileobj(io.BytesIO(data)) is None


@pytest.mark.parametrize("data", [b"   \n", b"not xml at all", b'<?xml version="1.0"?><!--end-->'])
def test_parse_returns_none_for_text_without_a_root(data):
    assert parse_xml_fileobj(io.BytesIO(data)) is None


# --------------------------------------------------------------------------- chunking


@pytest.fixture(params=["ingest", "build"])
def packer(request):
    """litkit has two copies of pack_paragraphs; the build loop uses the second."""
    return pack_paragraphs if request.param == "ingest" else build_pack_paragraphs


def test_pack_greedy_without_overlap(packer):
    a, b, c = "a" * 500, "b" * 500, "c" * 500
    # a+b = 1002 chars (two 501-char slots) fits 1200; adding c would make 1503.
    assert packer([a, b, c], max_chars=1200, min_chars=300, overlap_chars=0) == [f"{a} {b}", c]


def test_pack_boundary_at_exactly_max_chars(packer):
    # The packer counts len(p) + 1 per paragraph, so 599 + 599 counts 1200 and fits
    # max_chars=1200 (joined chunk 1199 chars); 600 + 600 counts 1202 and doesn't.
    a, b = "a" * 599, "b" * 599
    assert packer([a, b], max_chars=1200, min_chars=0, overlap_chars=0) == [f"{a} {b}"]
    a, b = "a" * 600, "b" * 600
    assert packer([a, b], max_chars=1200, min_chars=0, overlap_chars=0) == [a, b]


def test_pack_short_tail_merges_into_previous_chunk(packer):
    a, b, c = "a" * 500, "b" * 500, "c" * 100
    # a+b take 1002 of 1100; c would make 1103, so c starts a new chunk. That chunk
    # is 100 chars, under min_chars=300, so it joins the previous chunk instead.
    out = packer([a, b, c], max_chars=1100, min_chars=300, overlap_chars=0)
    assert out == [f"{a} {b} {c}"]


def test_pack_first_short_chunk_is_kept(packer):
    assert packer(["short"], max_chars=1200, min_chars=300, overlap_chars=0) == ["short"]


def test_pack_overlap_prefixes_tail_of_previous_chunk(packer):
    a, b, c = "a" * 500, "b" * 500, "c" * 500
    out = packer([a, b, c], max_chars=1200, min_chars=300, overlap_chars=10)
    assert out == [f"{a} {b}", "b" * 10 + " " + c]


def test_pack_chunks_never_exceed_max_chars_unless_one_paragraph_does(packer):
    paras = [
        c * n
        for c, n in zip("abcdefghij", [300, 899, 1, 450, 450, 1199, 600, 600, 2, 5], strict=True)
    ]
    for chunk in packer(paras, max_chars=1200, min_chars=0, overlap_chars=0):
        assert len(chunk) <= 1200 or " " not in chunk


def test_pack_oversized_paragraph_is_not_split(packer):
    big = "x" * 5000
    assert packer([big], max_chars=1200, min_chars=300, overlap_chars=0) == [big]


def test_pack_empty(packer):
    assert packer([]) == []


# ------------------------------------------------------------------------ tar members


def test_count_and_stream_only_xml_members(tiny_corpus):
    tar = tiny_corpus / "corpus_a.tar"
    names = [m.name for m, _ in iter_tar_xml_streams(tar)]
    # 3 CORPUS articles + empty + noabstract + pubmed.xml; readme.txt is skipped.
    assert names == [
        "hiv/PMC100001.nxml",
        "egfr/PMC100002.nxml",
        "malaria/PMC100003.nxml",
        "edge/empty.nxml",
        "edge/noabstract.nxml",
        "edge/pubmed.xml",
    ]
    assert count_tar_xml_members(tar) == 6


def test_tar_prescan_releases_headers_as_it_goes(tmp_path, monkeypatch):
    tar = write_tar(tmp_path / "many.tar", {f"{i}.xml": "" for i in range(64)})
    cached = []
    next_header = tarfile.TarFile.next

    def track_headers(tf):
        member = next_header(tf)
        cached.append(len(tf.members))
        return member

    monkeypatch.setattr(tarfile.TarFile, "next", track_headers)
    assert count_tar_xml_members(tar) == 64
    assert max(cached) <= 1


def test_extension_match_is_case_insensitive(tmp_path):
    tar = write_tar(tmp_path / "x.tar", {"A.NXML": jats(pmcid="PMC1", title="T")})
    assert count_tar_xml_members(tar) == 1


def test_unreadable_tar_yields_nothing(tmp_path):
    bad = tmp_path / "bad.tar"
    bad.write_bytes(b"not a tar" * 100)
    assert count_tar_xml_members(bad) == 0
    assert list(iter_tar_xml_streams(bad)) == []


def test_truncated_gzip_header_is_skipped(tmp_path, caplog):
    archive = write_tar(tmp_path / "incomplete.tar.gz", {"a.xml": jats(title="A")})
    archive.write_bytes(archive.read_bytes()[:10])
    assert count_tar_xml_members(archive) == 0
    assert list(iter_tar_xml_streams(archive)) == []
    assert archive.name in caplog.text


def test_parallel_parse_matches_sequential_parse(tiny_corpus):
    """Two implementations of the same job: they must agree, in tar order."""
    tar = tiny_corpus / "corpus_a.tar"
    sequential = []
    for m, f in iter_tar_xml_streams(tar):
        meta = parse_xml_fileobj(f)
        if meta is not None:
            sequential.append((m.name, meta))
    parallel = [(m.name, meta) for m, meta in parallel_iter_tar_articles(tar, workers=4)]
    assert parallel == sequential
    # The empty <article> parses to nothing; the other five are kept.
    assert len(parallel) == 5


def test_parallel_member_meta_has_size_and_mtime(tiny_corpus):
    tar = tiny_corpus / "corpus_a.tar"
    with tarfile.open(tar) as tf:
        sizes = {m.name: m.size for m in tf.getmembers()}
    for m, _ in parallel_iter_tar_articles(tar, workers=2):
        assert m.size == sizes[m.name]
        assert m.mtime == 1_700_000_000


def test_ordered_parser_resumes_streaming_after_empty_member(tmp_path, monkeypatch):
    good = {f"{i}.xml": jats(title=f"Article {i}") for i in range(30)}
    tar = write_tar(tmp_path / "mixed.tar", {"empty.xml": "<article/>", **good})
    reads = []
    extractfile = tarfile.TarFile.extractfile

    def track_read(tf, member):
        reads.append(member.name)
        return extractfile(tf, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", track_read)
    with closing(parallel_iter_tar_articles(tar, workers=2)) as articles:
        for consumed, expected in enumerate(good, start=2):
            member, article = next(articles)
            assert member.name == expected
            assert article["title"] == f"Article {consumed - 2}"
            assert len(reads) - consumed < 2 * 4
        assert next(articles, None) is None


def test_unordered_parser_can_yield_while_first_parse_is_blocked(tmp_path, monkeypatch):
    from litkit.ingest import ingest

    tar = write_tar(
        tmp_path / "mixed.tar",
        {
            "slow.xml": jats(title="Slow"),
            "empty.xml": "<article/>",
            "ready.xml": jats(title="Ready"),
        },
    )
    release = Event()
    parse = ingest._parse_xml_bytes

    def parse_member(data, name):
        if name == "slow.xml" and not release.wait(timeout=10):
            raise RuntimeError("first parse was never released")
        return parse(data, name)

    monkeypatch.setattr(ingest, "_parse_xml_bytes", parse_member)
    with closing(parallel_iter_tar_articles(tar, workers=2, yield_in_order=False)) as articles:
        try:
            assert next(articles)[0].name == "ready.xml"
        finally:
            release.set()
        assert [m.name for m, _ in articles] == ["slow.xml"]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("a.tar", True),
        ("A.TAR", True),
        ("a.tar.gz", False),
        ("a.tgz", False),
        ("a.tar.bz2", False),
        ("a.tbz2", False),
        ("a.tar.xz", False),
        ("a.txz", False),
        ("a.zip", False),
        ("notes.txt", False),
    ],
)
def test_is_uncompressed_tar(tmp_path, name, expected):
    assert is_uncompressed_tar(tmp_path / name) is expected


# ------------------------------------------------------------------ manifests and dirs


@pytest.fixture
def tar_dir(tmp_path):
    d = tmp_path / "shards"
    d.mkdir()
    for name in ["b.tar", "a.tar.gz", "c.tgz", "notes.txt", "a.tar.gz.partial"]:
        (d / name).write_bytes(b"")
    (d / "sub").mkdir()
    (d / "sub" / "deep.tar").write_bytes(b"")
    return d


def test_directory_scan_is_sorted_top_level_tars_only(tar_dir):
    assert [p.name for p in iter_tar_paths(tar_dir)] == ["a.tar.gz", "b.tar", "c.tgz"]


def test_manifest_entries(tar_dir, tmp_path):
    manifest = tar_dir / "corpus.manifest"
    manifest.write_text(
        "# comment line\n"
        "\n"
        "b.tar   # inline comment\n"
        "a\n"  # no extension: tries .tar, .tar.gz, ...
        f"{tar_dir / 'c.tgz'}\n"  # absolute
        "./b.tar\n"  # same file again: de-duplicated
        "missing.tar\n"  # unresolved: skipped
        "notes.txt\n"  # not a tar: skipped
        "sub/deep.tar\n"  # relative with a directory
    )
    got = list(iter_tar_paths(None, manifest))
    expected = [tar_dir / n for n in ["b.tar", "a.tar.gz", "c.tgz", "sub/deep.tar"]]
    assert got == [p.resolve() for p in expected]


def test_manifest_relative_entries_use_tar_dir_when_given(tar_dir, tmp_path):
    manifest = tmp_path / "elsewhere.manifest"
    manifest.write_text("b.tar\n")
    assert [p.name for p in iter_tar_paths(tar_dir, manifest)] == ["b.tar"]
    assert list(iter_tar_paths(None, manifest)) == []  # resolved next to the manifest


@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute"])
def test_manifest_dotted_name_without_extension(tmp_path, absolute):
    stem = "oa_comm_xml.PMC000xxxxxx.baseline.2025-06-26"
    archive = tmp_path / f"{stem}.tar.gz"
    archive.touch()
    manifest = tmp_path / "m.manifest"
    manifest.write_text(f"{tmp_path / stem if absolute else stem}\n")
    assert list(iter_tar_paths(None, manifest)) == [archive.resolve()]


def test_manifest_requires_a_file_and_respects_explicit_tar_suffix(tmp_path):
    (tmp_path / "dir.tar").mkdir()
    (tmp_path / "missing.tgz.tar").touch()
    manifest = tmp_path / "m.manifest"
    manifest.write_text("dir\ndir.tar\nmissing.tgz\n")
    assert list(iter_tar_paths(None, manifest)) == []


def test_manifest_tries_shorter_suffix_after_overlong_candidate(tmp_path, monkeypatch, caplog):
    stem = "baseline.2025"
    archive = tmp_path / f"{stem}.tgz"
    archive.touch()
    manifest = tmp_path / "m.manifest"
    manifest.write_text(f"missing.tar\n{stem}\n")
    is_file = Path.is_file

    def check_path(path):
        # Filesystem name limits vary. Model a stem for which .tgz fits but .tar.gz does not.
        if path.name in {"missing.tar", f"{stem}.tar.gz"}:
            raise OSError(errno.ENAMETOOLONG, "File name too long")
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", check_path)
    assert list(iter_tar_paths(None, manifest)) == [archive.resolve()]
    assert "missing.tar" in caplog.text


def test_manifest_continues_after_inaccessible_entries_and_suffixes(tmp_path, monkeypatch, caplog):
    archive = tmp_path / "baseline.2025.tgz"
    archive.touch()
    manifest = tmp_path / "m.manifest"
    manifest.write_text("locked/shard.tar\nbaseline.2025\n")
    is_file = Path.is_file

    def check_path(path):
        if path.name in {"shard.tar", "baseline.2025.tar"}:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", check_path)
    assert list(iter_tar_paths(None, manifest)) == [archive.resolve()]
    assert "locked/shard.tar" in caplog.text
    assert "Permission denied" in caplog.text


def test_no_dir_and_no_manifest_is_an_error():
    with pytest.raises(ValueError, match="--tar-dir or --tar-manifest"):
        list(iter_tar_paths(None))


# ------------------------------------------------------------------------- sharding


def _sized_files(tmp_path, sizes):
    paths = []
    for i, n in enumerate(sizes):
        p = tmp_path / f"t{i:02d}.tar"
        p.write_bytes(b"\0" * n)
        paths.append(p)
    return paths


@pytest.mark.parametrize("num_shards", [2, 3, 7, 12])
def test_every_file_goes_to_exactly_one_shard(tmp_path, num_shards):
    # Repeated sizes exercise tie-breaking; 12 shards > 10 exercises two-digit ids.
    paths = _sized_files(tmp_path, [5, 5, 5, 1, 9, 9, 2, 7, 3, 3, 8, 4, 6, 1])
    shards = [list(shard_filter(paths, s, num_shards)) for s in range(num_shards)]
    flat = [p for shard in shards for p in shard]
    assert sorted(flat) == sorted(paths)
    assert len(flat) == len(set(flat))


def test_sharding_balances_bytes(tmp_path):
    # Shuffled, so the result depends on shard_filter sorting largest-first.
    sizes = [10, 100, 30, 90, 20, 80, 40, 70, 50, 60]
    paths = _sized_files(tmp_path, sizes)
    loads = [sum(p.stat().st_size for p in shard_filter(paths, s, 3)) for s in range(3)]
    assert sum(loads) == 550
    # Hand-run of greedy largest-first into the least-loaded shard (lowest index on ties):
    # 100->0, 90->1, 80->2, 70->2, 60->1, 50->0, 40->0, 30->1, 20->2, 10->2 = 190, 180, 180.
    # In the given order instead, it would be 200, 170, 180.
    assert loads == [190, 180, 180]


def test_single_shard_passes_paths_through_without_stat(tmp_path):
    missing = [tmp_path / "nope.tar"]
    assert list(shard_filter(missing, 0, 1)) == missing


def test_missing_file_fails_loudly_when_sharding(tmp_path):
    with pytest.raises(RuntimeError, match="Cannot stat tar file"):
        list(shard_filter([tmp_path / "nope.tar"], 0, 2))


# ------------------------------------------------------- equations, tables & PMC OA checks


def test_parse_jats_extracts_inline_and_display_tex_math():
    xml = """<article>
      <front><article-meta>
        <title-group><article-title>Relativistic Dynamics</article-title></title-group>
        <abstract><p>Mass-energy relation <inline-formula><tex-math>$E = mc^2$</tex-math></inline-formula>.</p></abstract>
      </article-meta></front>
      <body><sec>
        <p>Inline math with delimiters <inline-formula><tex-math>$\\alpha + \\beta$</tex-math></inline-formula>
           and bare math <inline-formula><tex-math>\\gamma = 1/\\sqrt{1-v^2/c^2}</tex-math></inline-formula>.</p>
        <disp-formula id="eq1"><label>(1)</label><tex-math>$$E^2 = (pc)^2 + (mc^2)^2$$</tex-math></disp-formula>
        <p>Where <inline-formula><tex-math>p</tex-math></inline-formula> is momentum.</p>
      </sec></body>
    </article>"""
    meta = _parse(xml)
    assert meta["abstract"] == "Mass-energy relation $E = mc^2$."
    # Small display equation attaches to preceding prose rather than forming a tiny orphan chunk.
    assert len(meta["paragraphs"]) == 2
    assert meta["paragraphs"][0] == (
        "Inline math with delimiters $\\alpha + \\beta$ "
        "and bare math $\\gamma = 1/\\sqrt{1-v^2/c^2}$. "
        "$$E^2 = (pc)^2 + (mc^2)^2$$ (1)"
    )
    assert meta["paragraphs"][1] == "Where $p$ is momentum."


def test_parse_jats_strips_latex_preamble_and_avoids_mathml_duplication():
    xml = """<article xmlns:mml="http://www.w3.org/1998/Math/MathML" xmlns:xlink="http://www.w3.org/1999/xlink">
      <front><article-meta>
        <title-group><article-title>PMC Math</article-title></title-group>
      </article-meta></front>
      <body><sec>
        <p>We define
          <inline-formula><alternatives>
            <tex-math id="M1">\\documentclass[12pt]{minimal}
              \\usepackage{amsmath}
              \\begin{document}
              $$\\nabla \\cdot \\mathbf{E} = \\rho / \\varepsilon_0$$
              \\end{document}
            </tex-math>
            <mml:math><mml:mi>E</mml:mi><mml:mo>=</mml:mo><mml:mi>dup</mml:mi></mml:math>
            <inline-graphic xlink:href="eq1.gif"/>
          </alternatives></inline-formula>
          and legacy MathML <inline-formula><mml:math><mml:mi>x</mml:mi><mml:mo>+</mml:mo><mml:mn>1</mml:mn></mml:math></inline-formula>.
        </p>
        <disp-formula><label>(2)</label><graphic xlink:href="img_only.png"/></disp-formula>
        <disp-formula><tex-math>F = ma</tex-math></disp-formula>
      </sec></body>
    </article>"""
    meta = _parse(xml)
    assert len(meta["paragraphs"]) == 1
    p = meta["paragraphs"][0]
    assert "$$\\nabla \\cdot \\mathbf{E} = \\rho / \\varepsilon_0$$" in p
    assert "\\documentclass" not in p
    assert "dup" not in p
    assert "x + 1" in p
    assert "$$F = ma$$" in p
    # Graphic-only disp-formula must not emit a stray "(2)" label.
    assert "(2)" not in p


def test_parse_jats_large_and_page_boundary_display_equations():
    from litkit.build.helpers import pack_body

    big_eq = r"\begin{align}" + " + ".join(f"x_{i}" for i in range(60)) + r"\end{align}"
    xml = f"""<article>
      <front><article-meta>
        <article-id pub-id-type="publisher-id" specific-use="corpus-source">physics/notes.pdf</article-id>
        <title-group><article-title>Physics Notes</article-title></title-group>
      </article-meta></front>
      <body>
        <sec sec-type="page" id="page-1"><label>1</label>
          <p>Page one intro.</p>
        </sec>
        <sec sec-type="page" id="page-2"><label>2</label>
          <disp-formula><tex-math>$$a^2 + b^2 = c^2$$</tex-math></disp-formula>
          <p>Page two explanation.</p>
          <disp-formula><tex-math>{big_eq}</tex-math></disp-formula>
        </sec>
        <sec sec-type="page" id="page-3"><label>3</label>
          <disp-formula><tex-math>$$\\hbar \\omega = h \\nu$$</tex-math></disp-formula>
        </sec>
      </body>
    </article>"""
    meta = parse_xml_fileobj(io.BytesIO(xml.encode("utf-8")), "notes.xml")
    assert meta is not None
    assert meta["source_path"] == "physics/notes.pdf"
    # Page 2's leading small equation attaches to Page 2 prose, never Page 1!
    # Page 2's large equation stays standalone. Page 3's sole equation is preserved.
    assert meta["paragraphs"] == [
        "Page one intro.",
        "$$a^2 + b^2 = c^2$$ Page two explanation.",
        big_eq,
        "$$\\hbar \\omega = h \\nu$$",
    ]
    assert meta["paragraph_pages"] == [1, 2, 2, 3]
    chunks = pack_body(meta, max_chars=1200, min_chars=300, overlap_chars=50)
    assert [(page, "$$a^2 + b^2 = c^2$$" in text) for text, page in chunks if page == 2][0] == (2, True)
    assert any(page == 3 and "$$\\hbar \\omega = h \\nu$$" in text for text, page in chunks)


def test_parse_jats_linearizes_table_wrap_when_enabled_with_page_attribution():
    xml = """<article>
      <front><article-meta>
        <article-id pub-id-type="publisher-id" specific-use="corpus-source">policy/safety.pdf</article-id>
        <title-group><article-title>Radiation Safety Policy</article-title></title-group>
      </article-meta></front>
      <body>
        <sec sec-type="page" id="page-4"><label>4</label>
          <p>Exposure thresholds are summarized below.</p>
          <table-wrap id="tab1">
            <label>Table 1</label>
            <caption><title>Annual Dose Limits</title><p>Values in mSv.</p></caption>
            <table>
              <thead>
                <tr><th>Worker Class</th><th>Limit | Unit</th></tr>
              </thead>
              <tbody>
                <tr><td>Occupational</td><td>50 mSv</td></tr>
                <tr><td>Public</td><td>1 mSv</td></tr>
              </tbody>
            </table>
            <table-wrap-foot><p>Source: 10 CFR 835.</p></table-wrap-foot>
          </table-wrap>
          <disp-formula><tex-math>$$D = H \\cdot w_T$$</tex-math></disp-formula>
          <p>Where w_T is the tissue weighting factor.</p>
        </sec>
        <sec sec-type="page" id="page-5"><label>5</label>
          <table-wrap id="tab2">
            <caption><title>Pre-linearized Summary</title></caption>
            <alternatives>
              <preformat>Metric: Threshold
Max Temp: 350 K</preformat>
              <graphic xlink:href="tab2.png" xmlns:xlink="http://www.w3.org/1999/xlink"/>
            </alternatives>
          </table-wrap>
          <ref-list><p>Excluded reference.</p><table-wrap><p>Excluded ref table.</p></table-wrap></ref-list>
        </sec>
      </body>
    </article>"""

    # Default (PMC OA guardrail): tables excluded.
    default_meta = parse_xml_fileobj(io.BytesIO(xml.encode("utf-8")), "safety.xml")
    assert default_meta is not None
    assert all("Occupational" not in p for p in default_meta["paragraphs"])
    assert all("Max Temp" not in p for p in default_meta["paragraphs"])
    assert any("$$D = H \\cdot w_T$$" in p for p in default_meta["paragraphs"])

    # Enabled: tables linearized cleanly with physical page attribution.
    meta = parse_xml_fileobj(
        io.BytesIO(xml.encode("utf-8")),
        "safety.xml",
        include_tables=True,
    )
    assert meta is not None
    assert len(meta["paragraphs"]) == len(meta["paragraph_pages"]) == 4
    assert meta["paragraph_pages"] == [4, 4, 4, 5]
    assert meta["paragraphs"][0] == "Exposure thresholds are summarized below."
    table1 = meta["paragraphs"][1]
    assert "Table 1: Annual Dose Limits Values in mSv." in table1
    assert "| Worker Class | Limit \\| Unit |" in table1
    assert "| --- | --- |" in table1
    assert "| Occupational | 50 mSv |" in table1
    assert "| Public | 1 mSv |" in table1
    assert "Source: 10 CFR 835." in table1
    # Display formula after table must attach to the following prose, not corrupt the table!
    assert "$$D = H \\cdot w_T$$" not in table1
    assert meta["paragraphs"][2] == "$$D = H \\cdot w_T$$ Where w_T is the tissue weighting factor."
    table2 = meta["paragraphs"][3]
    assert "Pre-linearized Summary" in table2
    assert "Metric: Threshold" in table2
    assert "Max Temp: 350 K" in table2
    assert all("Excluded" not in p for p in meta["paragraphs"])


@pytest.mark.parametrize("max_table_chars", [120, 600, 2500])
def test_parse_jats_bounds_large_table_wrap_and_splits_with_headers(max_table_chars):
    rows = "".join(
        f"<tr><td>Gene_{i:04d}</td><td>{i * 0.25:.2f}</td><td>Pathway alpha beta gamma {i}</td></tr>"
        for i in range(400)
    )
    xml = f"""<article>
      <front><article-meta>
        <article-id pub-id-type="publisher-id" specific-use="corpus-source">supp/data.pdf</article-id>
        <title-group><article-title>Big Table</article-title></title-group>
      </article-meta></front>
      <body><sec sec-type="page"><label>7</label>
        <table-wrap>
          <label>Table S1</label>
          <caption><title>Expression Matrix</title></caption>
          <table>
            <thead><tr><th>Gene</th><th>Fold</th><th>Notes</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </table-wrap>
      </sec></body>
    </article>"""
    meta = parse_xml_fileobj(
        io.BytesIO(xml.encode("utf-8")),
        "data.xml",
        include_tables=True,
        max_table_chars=max_table_chars,
    )
    assert meta is not None
    segs = meta["paragraphs"]
    assert segs
    assert sum(len(s) for s in segs) <= max_table_chars
    assert meta["paragraph_pages"] == [7] * len(segs)
    assert segs[-1].endswith("...")
    if max_table_chars >= 2500:
        # Larger tables split into chunk-sized row groups, repeating caption/header.
        assert len(segs) >= 2
        assert all("| Gene | Fold | Notes |" in s for s in segs)


def test_parallel_iter_tar_articles_respects_include_tables(tmp_path):
    xml = """<article>
      <front><article-meta><title-group><article-title>T</article-title></title-group></article-meta></front>
      <body><sec>
        <p>Intro.</p>
        <table-wrap><table><tr><th>K</th><th>V</th></tr><tr><td>A</td><td>1</td></tr></table></table-wrap>
      </sec></body>
    </article>"""
    tar = write_tar(tmp_path / "tables.tar", {"doc.xml": xml})
    without = list(parallel_iter_tar_articles(tar, workers=2))
    with_tables = list(parallel_iter_tar_articles(tar, workers=2, include_tables=True, max_table_chars=500))
    assert without[0][1]["paragraphs"] == ["Intro."]
    assert len(with_tables[0][1]["paragraphs"]) == 2
    assert "| A | 1 |" in with_tables[0][1]["paragraphs"][1]


def test_parse_jats_single_pass_no_xpath_and_pmc_oa_performance(monkeypatch):
    import time

    from lxml import etree

    from litkit.ingest import parse_jats

    rows = "".join(f"<tr><td>R{i}</td><td>{i}</td><td>{i * 2}</td></tr>" for i in range(500))
    refs = "".join(
        f"<ref id='r{i}'><mixed-citation>Author {i}. Paper title {i}. 2020.</mixed-citation></ref>"
        for i in range(100)
    )
    xml = f"""<article xmlns:mml="http://www.w3.org/1998/Math/MathML">
      <front><article-meta>
        <article-id pub-id-type="pmcid">PMC555555</article-id>
        <article-id pub-id-type="pmid">555555</article-id>
        <title-group><article-title>PMC OA Benchmark Article</article-title></title-group>
        <abstract><p>Abstract text with <inline-formula><tex-math>$k_B T$</tex-math></inline-formula>.</p></abstract>
      </article-meta></front>
      <body>
        <sec><title>Methods</title>
          <p>First paragraph of body text.</p>
          <disp-formula><tex-math>$$\\Delta G = \\Delta H - T \\Delta S$$</tex-math></disp-formula>
          <table-wrap><table><thead><tr><th>A</th><th>B</th><th>C</th></tr></thead><tbody>{rows}</tbody></table></table-wrap>
          <fig><caption><p>Figure caption ignored.</p></caption></fig>
          <p>Second paragraph of body text.</p>
        </sec>
      </body>
      <back><ref-list>{refs}</ref-list></back>
    </article>""".encode()

    tree = etree.parse(io.BytesIO(xml))

    # Guardrail: parse_jats() must not invoke XPath queries per article.
    class _NoXPathTree:
        def getroot(self):
            return tree.getroot()

        def xpath(self, *args, **kwargs):
            raise AssertionError("parse_jats() must use single-pass lxml traversal, not XPath")

    meta = parse_jats(_NoXPathTree())  # type: ignore[arg-type]
    assert meta["pmcid"] == "PMC555555"
    assert meta["pmid"] == "555555"
    assert meta["abstract"] == "Abstract text with $k_B T$."
    assert len(meta["paragraphs"]) == 2
    assert "$$\\Delta G = \\Delta H - T \\Delta S$$" in meta["paragraphs"][0]
    assert all("R499" not in p and "Author 99" not in p for p in meta["paragraphs"])

    # Performance regression check: 100 full PMC-sized articles parse quickly.
    t0 = time.monotonic()
    for _ in range(100):
        res = parse_jats(tree, include_tables=False)
        assert len(res["paragraphs"]) == 2
    elapsed_default = time.monotonic() - t0
    assert elapsed_default < 5.0

    # Early-stop table guardrail check: even a 500-row table with a 600-char cap parses fast.
    t1 = time.monotonic()
    for _ in range(100):
        res = parse_jats(tree, include_tables=True, max_table_chars=600)
        assert len(res["paragraphs"]) == 3
        assert len(res["paragraphs"][1]) <= 600
    elapsed_tables = time.monotonic() - t1
    assert elapsed_tables < 5.0


def test_parse_jats_floats_group_tables_and_nested_elements():
    xml = """<article xmlns:mml="http://www.w3.org/1998/Math/MathML">
      <front><article-meta>
        <title-group><article-title>Floats and Nesting</article-title></title-group>
      </article-meta></front>
      <body><sec>
        <p>Empty math placeholders
          <inline-formula><alternatives><tex-math>$$</tex-math><mml:math>fallback</mml:math></alternatives></inline-formula>,
          <inline-formula><tex-math>$$$$</tex-math></inline-formula>,
          <inline-formula><tex-math>\\(\\)</tex-math></inline-formula>,
          <inline-formula><tex-math>\\[\\]</tex-math></inline-formula>,
          <inline-formula><tex-math>$</tex-math></inline-formula>,
          inline display <disp-formula><tex-math>a = b</tex-math></disp-formula>,
          <boxed-text><caption><p>Ignored nested caption.</p></caption></boxed-text>
          and nested table <table-wrap><table><tr><th colspan=" 2 ">Span</th></tr><tr><td>X</td><td>Y</td></tr></table></table-wrap>.
        </p>
      </sec></body>
      <floats-group>
        <table-wrap-group>
          <abstract><p>Must not hijack article abstract.</p></abstract>
          <table-wrap>
            <label>Table F1</label>
            <caption><title>Floated Results</title></caption>
            <table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody><tr><td>AUC</td><td>0.98</td></tr></tbody></table>
          </table-wrap>
        </table-wrap-group>
        <fig><caption><p>Floated figure ignored.</p></caption></fig>
      </floats-group>
    </article>"""

    # Default: floats-group and nested tables excluded; no garbage repeated '$'.
    meta_off = _parse(xml)
    assert meta_off is not None
    assert meta_off["abstract"] == ""
    assert len(meta_off["paragraphs"]) == 1
    p = meta_off["paragraphs"][0]
    assert "fallback" in p
    assert "$$a = b$$" in p
    assert "$$$" not in p
    assert r"\(\)" not in p
    assert r"\[\]" not in p
    assert "Ignored nested caption" not in p
    assert "Floated Results" not in p
    assert "Span" not in p

    # With include_tables=True: both nested table-wrap and floats-group table-wrap are linearized.
    meta_on = parse_xml_fileobj(io.BytesIO(xml.encode("utf-8")), include_tables=True)
    assert meta_on is not None
    assert meta_on["abstract"] == ""
    assert len(meta_on["paragraphs"]) == 3
    assert "| Span |  |" in meta_on["paragraphs"][1]
    assert "| X | Y |" in meta_on["paragraphs"][1]
    assert "Table F1: Floated Results" in meta_on["paragraphs"][2]
    assert "| AUC | 0.98 |" in meta_on["paragraphs"][2]
    assert all("Floated figure ignored" not in para for para in meta_on["paragraphs"])


def test_parse_jats_extracts_metadata_and_chunk_sections():
    from litkit.build.helpers import pack_body

    xml = """<article>
      <front>
        <journal-meta>
          <journal-title-group>
            <journal-title>Biophysical Journal</journal-title>
          </journal-title-group>
        </journal-meta>
        <article-meta>
          <article-id pub-id-type="pmid">34567890</article-id>
          <article-id pub-id-type="pmcid">PMC8765432</article-id>
          <article-id pub-id-type="doi">10.1016/j.bpj.2022.05.012</article-id>
          <title-group><article-title>KRAS G12C kinetics</article-title></title-group>
          <contrib-group>
            <contrib contrib-type="author">
              <name><surname>Hlavacek</surname><given-names>William S.</given-names></name>
            </contrib>
            <contrib contrib-type="author">
              <collab>Signaling Consortium</collab>
            </contrib>
            <contrib contrib-type="editor">
              <name><surname>Ignored</surname><given-names>Ed</given-names></name>
            </contrib>
          </contrib-group>
          <pub-date pub-type="pmc-release"><year>2024</year></pub-date>
          <pub-date pub-type="epub"><year>2022</year></pub-date>
          <pub-date pub-type="ppub"><year>2023</year></pub-date>
          <abstract><p>Summary of G12C and SOS1 interactions.</p></abstract>
        </article-meta>
      </front>
      <body>
        <sec><title>Introduction</title><p>Intro paragraph about KRAS.</p></sec>
        <sec><title>Methods</title>
          <p>General methods text.</p>
          <sec><title>SPR Assay</title><p>Measured Kd and k_off values.</p></sec>
        </sec>
        <sec sec-type="results">
          <p>Results paragraph with sec-type fallback.</p>
          <table-wrap>
            <label>Table 2.</label>
            <caption><title>Kinetic constants</title></caption>
            <table><thead><tr><th>Mutant</th><th>Kd</th></tr></thead><tbody><tr><td>G12C</td><td>12 nM</td></tr></tbody></table>
          </table-wrap>
        </sec>
      </body>
    </article>"""

    meta = parse_xml_fileobj(io.BytesIO(xml.encode("utf-8")), "kras.nxml", include_tables=True)
    assert meta is not None
    assert meta["doi"] == "10.1016/j.bpj.2022.05.012"
    # ppub (2023) takes precedence over epub (2022) and pmc-release (2024)
    assert meta["year"] == 2023
    assert meta["authors"] == "Hlavacek, William S.; Signaling Consortium"
    assert meta["journal"] == "Biophysical Journal"
    assert meta["paragraph_sections"] == [
        "Introduction",
        "Methods",
        "Methods > SPR Assay",
        "Results",
        "Table 2",
    ]

    packed = pack_body(meta, max_chars=1200, min_chars=300, overlap_chars=50)
    # Section boundaries are preserved so short sections never merge across headings or tables.
    assert [c.section for c in packed] == [
        "Introduction",
        "Methods",
        "Methods > SPR Assay",
        "Results",
        "Table 2",
    ]
    # Backward-compatible 2-tuple unpacking still works.
    assert [(text, page) for text, page in packed][0][1] is None


def test_parse_pubmed_extracts_optional_metadata():
    xml = """<?xml version="1.0"?>
    <PubmedArticleSet><PubmedArticle>
      <MedlineCitation>
        <PMID>990011</PMID>
        <Article>
          <Journal>
            <JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue>
            <Title>Journal of Biological Chemistry</Title>
          </Journal>
          <ArticleTitle>SHP-2 phosphatase dynamics</ArticleTitle>
          <Abstract><AbstractText>SHP-2 binds pTyr.</AbstractText></Abstract>
          <AuthorList>
            <Author><LastName>Doe</LastName><ForeName>Jane</ForeName></Author>
          </AuthorList>
        </Article>
      </MedlineCitation>
      <PubmedData>
        <ArticleIdList>
          <ArticleId IdType="doi">10.1074/jbc.2020.12345</ArticleId>
        </ArticleIdList>
      </PubmedData>
    </PubmedArticle></PubmedArticleSet>"""
    meta = _parse(xml)
    assert meta is not None
    assert meta["pmid"] == "990011"
    assert meta["doi"] == "10.1074/jbc.2020.12345"
    assert meta["year"] == 2020
    assert meta["authors"] == "Doe, Jane"
    assert meta["journal"] == "Journal of Biological Chemistry"


def test_parse_pubmed_ignores_doi_of_cited_reference():
    xml = """<?xml version="1.0"?>
    <PubmedArticleSet><PubmedArticle>
      <MedlineCitation>
        <PMID>30000001</PMID>
        <Article>
          <ArticleTitle>Citing</ArticleTitle>
          <ELocationID EIdType="doi">10.9999/own.2018.1</ELocationID>
          <Abstract><AbstractText>A.</AbstractText></Abstract>
        </Article>
      </MedlineCitation>
      <PubmedData>
        <ArticleIdList><ArticleId IdType="pubmed">30000001</ArticleId></ArticleIdList>
        <ReferenceList><Reference><Citation>x</Citation>
          <ArticleIdList><ArticleId IdType="doi">10.1111/cited.2010.7</ArticleId></ArticleIdList>
        </Reference></ReferenceList>
      </PubmedData>
    </PubmedArticle></PubmedArticleSet>"""
    meta = _parse(xml)
    assert meta is not None
    assert meta["doi"] == "10.9999/own.2018.1"

def test_pubmed_publication_types_distinguish_notice_from_target():
    for label, expected, retracted in [
        ("Retraction of Publication", ["retraction"], False),
        ("Retracted Publication", ["other"], True),
        ("Meta-Analysis", ["meta-analysis"], False),
    ]:
        xml = pubmed_xml("123", "Record", "Summary").replace(
            "</Article>", f"<PublicationTypeList><PublicationType>{label}</PublicationType>"
            "</PublicationTypeList></Article>")
        meta = _parse(xml)
        assert (meta["publication_types"], meta["retracted"]) == (expected, retracted)


def test_pubmed_set_does_not_assign_another_records_retraction():
    first = pubmed_xml("1", "First", "First abstract")
    second = pubmed_xml("2", "Retracted", "Second abstract").split("<PubmedArticleSet>")[1]
    second = second.replace(
        "</Article>",
        "<PublicationTypeList><PublicationType>Retracted Publication</PublicationType>"
        "</PublicationTypeList></Article>",
    ).replace("</MedlineCitation>", '<CommentsCorrections RefType="RetractionIn"/></MedlineCitation>')
    record = _parse(first.replace("</PubmedArticleSet>", second))
    assert (record["pmid"], record["abstract"], record["retracted"]) == ("1", "First abstract", False)


@pytest.mark.parametrize(
    ("relationship", "expected"),
    [("retraction-forward", True), ("retraction-in", True), ("retracted-article", False)],
)
def test_publisher_retraction_links_are_directional(relationship, expected):
    xml = jats(pmcid="PMC42", title="A paper").replace(
        "</article-meta>", f'<related-article related-article-type="{relationship}"/></article-meta>'
    )
    assert _parse(xml)["retracted"] is expected
