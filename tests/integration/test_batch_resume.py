"""Interrupted tar batches, from SQLite savepoints to the consumer's FAISS IDs."""

import os
import shutil
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from functools import partial
from pathlib import Path
from threading import Event

import faiss
import numpy as np
import pytest

from conftest import FakeEmbedder, jats, write_tar
from litkit.build.ingest_loop import process_tar_files
from litkit.concurrent.locking import FileLock
from litkit.db import connect_db, init_db, init_shard_db, merge_shard_databases, shard_db_path
from litkit.index import faiss_load, flat_ip_index
from litkit.segments import ChunkSegmentWriter, SegmentWriter, load_checkpoint
from litkit.segments.ingest import _glob_segment_files, ingest_chunk_segments, ingest_paper_segments


@pytest.mark.parametrize("old_marker", [False, True])
def test_consumer_timeout_while_producer_holds_handoff(tmp_path, old_marker):
    from litkit.build.consume import run_consume_only_mode
    from litkit.db.sharding import producer_shard_lock

    segments = tmp_path / "emb_segments"
    segments.mkdir()
    if old_marker:
        (segments / "producer_0.done").touch()
    index_path = tmp_path / "empty.faiss"
    faiss.write_index(flat_ip_index(32), str(index_path))
    db_path = tmp_path / "litkit.sqlite3"

    def consume():
        with closing(init_db(db_path)) as db:
            return run_consume_only_mode(
                db,
                seg_dir=segments,
                num_shards=1,
                paper_index_path=index_path,
                chunk_index_path=index_path,
                faiss_lock_path=segments / "faiss.lock",
                db_lock_path=segments / "db.lock",
                FileLock=FileLock,
                timeout=0.1,
                poll_interval=8,
            )

    with ThreadPoolExecutor() as workers, producer_shard_lock(tmp_path, 0):
        stage = tmp_path / ".litkit-handoff-0"
        stage.mkdir()
        # On a regression the assertion releases the producer before joining the thread.
        assert workers.submit(consume).result(timeout=3) is False
        assert stage.is_dir()


@pytest.fixture
def archive(tmp_path):
    tar = tmp_path / "articles.tar"
    write_tar(
        tar,
        {
            f"{i}.xml": jats(title=f"Article {i}", paragraphs=[f"Body of article {i}."])
            for i in range(3)
        },
    )
    return tar


def test_producer_resolves_equivalent_output_directories(tmp_path, archive):
    build = Build(tmp_path / "producer", archive)
    build.segments.mkdir(parents=True)
    alias = tmp_path / "segment-link"
    try:
        alias.symlink_to(build.segments, target_is_directory=True)
    except OSError:
        alias = build.segments / ".." / build.segments.name
    assert build.run(chunk_seg_writer=ChunkSegmentWriter(alias))[2:] == (3, 6)
    assert build.progress() == 3
    assert [len(ids) for ids, _ in build.consume()] == [3, 6]
    assert not list(build.segments.glob(".litkit-batch-*"))


@pytest.mark.parametrize("before_member", [0, 1])
def test_build_rejects_archive_replaced_between_parse_and_publication(
    tmp_path, archive, monkeypatch, before_member
):
    from litkit.build import ingest_loop

    build = Build(tmp_path / "producer", archive)
    original = ingest_loop.iter_tar_articles
    replacement = write_tar(tmp_path / "new.tar", {"0.xml": jats(title="Different bytes")})

    def replace_during_batch(*args, **kwargs):
        # Buffering models completed parser workers still serving the old generation.
        articles = list(original(*args, **kwargs))
        for i, article in enumerate(articles):
            if i == before_member:
                replacement.replace(archive)
            yield article

    monkeypatch.setattr(ingest_loop, "iter_tar_articles", replace_during_batch)
    with pytest.raises(ValueError, match="Source changed while"):
        build.run()
    assert build.rows() == (0, 0, 0)
    assert build.progress() == 0


class Build:
    def __init__(self, root, tar, *, producer=True, shard_id=0):
        self.root = root
        self.tar = tar
        self.producer = producer
        self.shard = shard_id if producer else None
        self.segments = root / "segments"
        self.db = shard_db_path(root, shard_id) if producer else root / "main.sqlite3"
        self.checkpoint = root / "checkpoint.json"
        self.db_lock = root / "db.lock"
        self.index_lock = root / "faiss.lock"
        self.lock = partial(FileLock, db_lock_path=self.db_lock, faiss_lock_path=self.index_lock)
        self.paper_path = root / "papers.faiss"
        self.chunk_path = root / "chunks.faiss"

    def run(self, *, conn=None, **overrides):
        def open_index(path):
            if self.producer:
                return None
            return faiss_load(path) if path.exists() else flat_ip_index(32)

        connection = (
            nullcontext(conn)
            if conn is not None
            else closing(init_shard_db(self.db, self.shard) if self.producer else init_db(self.db))
        )
        with connection as conn:
            options = dict(
                tar_paths=[self.tar],
                conn=conn,
                paper_embedder=FakeEmbedder(),
                chunk_embedder=FakeEmbedder(),
                paper_index=open_index(self.paper_path),
                chunk_index=open_index(self.chunk_path),
                paper_seg_writer=(
                    SegmentWriter(self.segments, shard_id=self.shard) if self.producer else None
                ),
                chunk_seg_writer=(
                    ChunkSegmentWriter(self.segments, shard_id=self.shard)
                    if self.producer
                    else None
                ),
                ckpt_path=self.checkpoint,
                ckpt_lock=self.root / "ckpt.lock",
                db_lock=self.db_lock,
                faiss_lock=self.index_lock,
                paper_index_path=self.paper_path,
                chunk_index_path=self.chunk_path,
                sqlite_dir=self.root,
                FileLock=self.lock,
                rebuild=False,
                embed_producer=self.producer,
                faiss_writer=not self.producer,
                strict_ingest=True,
                paper_batch=2,
                chunk_batch=100,
                ckpt_every=100,
                paper_embed_bs=8,
                chunk_embed_bs=8,
                chunk_target_chars=1200,
                chunk_min_chars=300,
                chunk_overlap=0,
                ckpt_shard_id=self.shard,
                parse_workers=1,
            )
            return process_tar_files(**(options | overrides))

    def rows(self):
        with closing(sqlite3.connect(self.db, timeout=1)) as conn:
            return tuple(
                conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("papers", "chunks", "files")
            )

    def progress(self):
        return (
            load_checkpoint(self.checkpoint, self.shard)
            .get("build_stream", {})
            .get(str(self.tar), 0)
        )

    def consume(self):
        with closing(init_db(self.root / "consumer.sqlite3")) as conn:
            assert merge_shard_databases(conn, delete_after_merge=False)["shards"] == 1
            for table, ingest, path in (
                ("papers", ingest_paper_segments, self.paper_path),
                ("chunks", ingest_chunk_segments, self.chunk_path),
            ):
                index, _ = ingest(
                    conn,
                    flat_ip_index(32),
                    self.segments,
                    self.index_lock,
                    path,
                    self.db_lock,
                    FileLock=self.lock,
                )
                ids = sorted(faiss.vector_to_array(index.id_map).tolist())
                assert ids == [r[0] for r in conn.execute(f"SELECT id FROM {table} ORDER BY id")]
                yield ids, np.stack([index.reconstruct(i) for i in ids])

    def ingest_merged(self, conn):
        """Run the writer on already-merged rows while retaining the test's source shards."""
        for ingest, path in (
            (ingest_paper_segments, self.paper_path),
            (ingest_chunk_segments, self.chunk_path),
        ):
            index = faiss_load(path) if path.exists() else faiss.IndexIDMap2(flat_ip_index(32))
            ingest(
                conn, index, self.segments, self.index_lock, path, self.db_lock, FileLock=self.lock
            )


class InjectedFailure(Exception):
    pass


def test_retained_shard_restores_its_earlier_text_after_another_shards_revision(tmp_path):
    embedder = FakeEmbedder()
    a = Build(tmp_path, tmp_path / "a.tar", shard_id=0)
    b = Build(tmp_path, tmp_path / "b.tar", shard_id=1)
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        for number, (build, title) in enumerate(((a, "Alpha"), (b, "Bravo"), (a, "Alpha"))):
            tar = tmp_path / f"{number}.tar"
            members = (
                {"first.xml": jats(pmcid="PMC42", title="Earlier paper")} if number == 0 else {}
            )
            members["alias.xml"] = jats(pmcid="PMC42", title=title)
            write_tar(tar, members)
            build.run(tar_paths=[tar])
            merge_shard_databases(db, delete_after_merge=False, segment_dir=a.segments)
            a.ingest_merged(db)
            for table, path in (("papers", a.paper_path), ("chunks", a.chunk_path)):
                index = faiss_load(path)
                row = db.execute(f"SELECT id, in_index FROM {table}").fetchone()
                assert row[1] == 1 and index.ntotal == 1
                np.testing.assert_allclose(
                    index.reconstruct(row[0]), embedder.encode([title])[0], atol=3e-4
                )


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("field", ["pmcid", "pmid"])
def test_independent_shards_resolve_the_same_citation_before_first_merge(tmp_path, retain, field):
    first = Build(tmp_path, tmp_path / "a.tar", shard_id=0)
    other = Build(tmp_path, tmp_path / "b.tar", shard_id=1)
    identifier = {field: "PMC42" if field == "pmcid" else "42"}
    for build, title in ((first, "First"), (other, "Second")):
        write_tar(build.tar, {"paper.xml": jats(title=title, **identifier)})
        build.run()
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        for n, title in enumerate(["Second", "Second", "Third", "Fourth"]):
            if n >= 2:
                revision = first if n == 2 else other
                tar = tmp_path / f"revision-{n}.tar"
                write_tar(tar, {"new.xml": jats(title=title, **identifier)})
                revision.run(tar_paths=[tar])
            merge_shard_databases(db, delete_after_merge=not retain, segment_dir=first.segments)
            first.ingest_merged(db)
            assert db.execute("SELECT title, in_index FROM papers").fetchall() == [(title, 1)]
            assert db.execute(
                "SELECT COUNT(*), COUNT(DISTINCT paper_id) FROM files"
            ).fetchone() == (max(2, n + 1), 1)
            for table, path in (("papers", first.paper_path), ("chunks", first.chunk_path)):
                index = faiss_load(path)
                [(row_id, flagged)] = db.execute(f"SELECT id, in_index FROM {table}").fetchall()
                assert flagged and faiss.vector_to_array(index.id_map).tolist() == [row_id]
                np.testing.assert_allclose(
                    index.reconstruct(row_id), FakeEmbedder().encode([title])[0], atol=3e-4
                )
            assert not list(first.segments.glob("*.unresolved.*"))


@pytest.mark.parametrize("titles", [("Earlier", "Middle", "Last"), ("Same", "Same", "Same")])
def test_parallel_citation_aliases_keep_the_last_input_and_one_vector(tmp_path, titles):
    first = Build(tmp_path, tmp_path / "a.tar", shard_id=0)
    second = Build(tmp_path, tmp_path / "b.tar", shard_id=1)
    write_tar(first.tar, {"both.xml": jats(title="Initial", pmid="123", pmcid="PMC42")})
    write_tar(
        second.tar,
        [
            ("one.xml", jats(title=titles[0], pmid="123")),
            ("two.xml", jats(title=titles[1], pmcid="PMC42")),
            ("three.xml", jats(title=titles[2], pmid="123")),
        ],
    )
    first.run()
    second.run(paper_batch=10)
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        merge_shard_databases(db, segment_dir=first.segments)
        first.ingest_merged(db)
        assert db.execute("SELECT title FROM papers").fetchall() == [(titles[-1],)]
        assert db.execute("SELECT text FROM chunks").fetchall() == [(titles[-1],)]
        for table, path in (("papers", first.paper_path), ("chunks", first.chunk_path)):
            [(row_id,)] = db.execute(f"SELECT id FROM {table}").fetchall()
            index = faiss_load(path)
            assert faiss.vector_to_array(index.id_map).tolist() == [row_id]
            np.testing.assert_allclose(
                index.reconstruct(row_id), FakeEmbedder().encode([titles[-1]])[0], atol=3e-4
            )


@pytest.mark.parametrize("retain", [False, True])
def test_revision_under_linked_citation_reuses_a_shards_original_alias(tmp_path, retain):
    first = Build(tmp_path, tmp_path / "a.tar", shard_id=0)
    second = Build(tmp_path, tmp_path / "b.tar", shard_id=1)
    write_tar(first.tar, {"a.xml": jats(title="First", pmid="123", pmcid="PMC42")})
    write_tar(second.tar, {"b.xml": jats(title="Second", pmid="123")})
    first.run()
    second.run()
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        merge_shard_databases(db, delete_after_merge=not retain, segment_dir=first.segments)
        first.ingest_merged(db)
        tar = tmp_path / "both.tar"
        write_tar(
            tar,
            [
                ("pmc.xml", jats(title="Third", pmcid="PMC42")),
                ("pmid.xml", jats(title="Fourth", pmid="123")),
            ],
        )
        second.run(tar_paths=[tar])
        with closing(sqlite3.connect(second.db)) as shard:
            assert shard.execute("SELECT COUNT(*) FROM papers").fetchone() == (1,)
        merge_shard_databases(db, delete_after_merge=not retain, segment_dir=first.segments)
        first.ingest_merged(db)
        assert db.execute("SELECT title, pmid, pmcid FROM papers").fetchall() == [
            ("Fourth", "123", "PMC42")
        ]
        assert db.execute("SELECT text FROM chunks").fetchall() == [("Fourth",)]
        assert db.execute("SELECT COUNT(*), COUNT(DISTINCT paper_id) FROM files").fetchone() == (
            4,
            1,
        )
        for table, path in (("papers", first.paper_path), ("chunks", first.chunk_path)):
            [(row_id, flag)] = db.execute(f"SELECT id, in_index FROM {table}").fetchall()
            index = faiss_load(path)
            assert flag and faiss.vector_to_array(index.id_map).tolist() == [row_id]
            np.testing.assert_allclose(
                index.reconstruct(row_id), FakeEmbedder().encode(["Fourth"])[0], atol=3e-4
            )


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("first_id", ["pmid", "pmcid"])
def test_producer_enriches_citation_ids_and_replaces_duplicate_ordinal(tmp_path, retain, first_id):
    build = Build(tmp_path, tmp_path / "original.tar")
    both = {"pmid": "123", "pmcid": "PMC42"}
    second_id = "pmcid" if first_id == "pmid" else "pmid"
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        for n, fields in enumerate(
            ({first_id: both[first_id]}, both, {second_id: both[second_id]})
        ):
            title = f"Version {n}"
            tar = tmp_path / f"{n}.tar"
            write_tar(tar, {"article.xml": jats(title=title, **fields)})
            build.run(tar_paths=[tar])
            merge_shard_databases(db, delete_after_merge=not retain, segment_dir=build.segments)
            build.ingest_merged(db)
            metadata = fields if n == 0 else both
            papers = db.execute("SELECT id, pmid, pmcid, title, in_index FROM papers").fetchall()
            assert papers == [(1, metadata.get("pmid", ""), metadata.get("pmcid", ""), title, 1)]
            chunks = db.execute("SELECT id, ord, text, in_index FROM chunks").fetchall()
            assert [(ordinal, text, indexed) for _, ordinal, text, indexed in chunks] == [
                (-1, title, 1)
            ]
            for path, row_id in ((build.paper_path, 1), (build.chunk_path, chunks[0][0])):
                index = faiss_load(path)
                assert faiss.vector_to_array(index.id_map).tolist() == [row_id]
                np.testing.assert_allclose(
                    index.reconstruct(row_id), FakeEmbedder().encode([title])[0], atol=3e-4
                )
            if n == 0:
                # Older builds could have two independently indexed rows for this ordinal.
                duplicate = db.execute(
                    "INSERT INTO chunks(paper_id,ord,text,in_index) VALUES (1,-1,?,1)", (title,)
                ).lastrowid
                db.commit()
                index = faiss_load(build.chunk_path)
                index.add_with_ids(
                    index.reconstruct(chunks[0][0]).reshape(1, -1),
                    np.array([duplicate], dtype=np.int64),
                )
                faiss.write_index(index, str(build.chunk_path))


@pytest.mark.parametrize("retain", [False, True])
def test_link_between_two_existing_papers_consolidates_identifier_owners(
    tmp_path, retain, capsys
):
    build = Build(tmp_path, tmp_path / "a.tar")
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        for n, fields in enumerate(
            ({"pmid": "123"}, {"pmcid": "PMC42"}, {"pmid": "123", "pmcid": "PMC42"})
        ):
            tar = tmp_path / f"{n}.tar"
            write_tar(tar, {"article.xml": jats(title=f"Edition {n}", **fields)})
            build.run(tar_paths=[tar])
            merge_shard_databases(db, delete_after_merge=not retain, segment_dir=build.segments)
            build.ingest_merged(db)
        assert "PMID 123 is already assigned" not in capsys.readouterr().err
        assert db.execute(
            "SELECT pmid, pmcid, title, in_index FROM papers ORDER BY id"
        ).fetchall() == [("123", "PMC42", "Edition 2", 1)]
        assert db.execute("SELECT COUNT(*) FROM files").fetchone() == (3,)
        assert db.execute("SELECT COUNT(DISTINCT paper_id) FROM files").fetchone() == (1,)
        assert faiss_load(build.paper_path).ntotal == faiss_load(build.chunk_path).ntotal == 1


def test_throttled_backfill_embeds_each_row_once_and_recovers_unsaved_batches(
    tmp_path, monkeypatch
):
    from litkit.build import backfill
    from litkit.index import hnsw_index

    build = Build(tmp_path, tmp_path / "unused.tar", producer=False)
    paper = faiss.IndexIDMap2(hnsw_index(32))
    chunk = faiss.IndexIDMap2(flat_ip_index(32))
    with closing(init_db(build.db)) as db:
        for i in range(1, 5):
            db.execute(
                "INSERT INTO papers(id, doc_id, title, embedding_text, in_index) VALUES (?,?,?,?,?)",
                (i, str(i), f"paper {i}", f"paper {i}", int(i == 1)),
            )
            db.execute(
                "INSERT INTO chunks(id, paper_id, ord, text, in_index) VALUES (?,?,?,?,?)",
                (i, i, -1, f"chunk {i}", int(i == 1)),
            )
        db.commit()
        for index, path, text in (
            (paper, build.paper_path, "paper"),
            (chunk, build.chunk_path, "chunk"),
        ):
            index.add_with_ids(
                FakeEmbedder().encode([f"{text} 1", "obsolete"]), np.array([1, 2], dtype=np.int64)
            )
            faiss.write_index(index, str(path))
        seen = []

        class TrackingEmbedder(FakeEmbedder):
            def encode(self, texts, **kwargs):
                assert not set(texts).intersection(seen), "backfill repeated an unsaved batch"
                seen.extend(texts)
                return super().encode(texts, **kwargs)

        embedder = TrackingEmbedder()
        run = partial(
            backfill.backfill_unindexed_vectors,
            db,
            embedder,
            embedder,
            paper_index_path=build.paper_path,
            chunk_index_path=build.chunk_path,
            faiss_lock_path=build.index_lock,
            db_lock_path=build.db_lock,
            FileLock=build.lock,
            batch=1,
        )
        monkeypatch.setattr(backfill, "faiss_save", lambda *args: False)
        force = backfill.faiss_save_force

        def fail_chunk(index, path):
            if path == build.chunk_path:
                raise InjectedFailure
            return force(index, path)

        with monkeypatch.context() as fault:
            fault.setattr(backfill, "faiss_save_force", fail_chunk)
            with pytest.raises(InjectedFailure):
                run(paper, chunk)
        assert seen == ["paper 2", "paper 3", "paper 4", "chunk 2", "chunk 3", "chunk 4"]
        assert db.execute("SELECT SUM(in_index) FROM chunks").fetchone() == (1,)
        seen.clear()
        run(faiss_load(build.paper_path), faiss_load(build.chunk_path))
        assert seen == ["chunk 2", "chunk 3", "chunk 4"]
        for table, path in (("papers", build.paper_path), ("chunks", build.chunk_path)):
            index = faiss_load(path)
            assert sorted(faiss.vector_to_array(index.id_map)) == [1, 2, 3, 4]
            assert db.execute(f"SELECT SUM(in_index) FROM {table}").fetchone() == (4,)
            for i in range(1, 5):
                np.testing.assert_allclose(
                    index.reconstruct(i), FakeEmbedder().encode([f"{table[:-1]} {i}"])[0], atol=1e-7
                )


@pytest.mark.parametrize("retain, first_shard", [(True, 0), (True, 1), (False, 1)])
def test_shard_remerge_and_late_segments_keep_current_revision(tmp_path, retain, first_shard):
    from litkit.build.consume import run_consume_only_mode

    older = Build(tmp_path, tmp_path / "old.tar", shard_id=first_shard)
    newer = Build(tmp_path, tmp_path / "new.tar", shard_id=1 - first_shard)
    write_tar(
        older.tar,
        {"old.xml": jats(pmcid="PMC42", title="Original title", paragraphs=["Obsolete passage."])},
    )
    write_tar(newer.tar, {"new.xml": jats(pmcid="PMC42", title="Revised heading")})
    extra = tmp_path / "extra.tar"
    write_tar(extra, {"extra.xml": jats(title="Unrelated paper")})
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        older.run()
        merge_shard_databases(db, not retain, segment_dir=older.segments)
        # The first merge committed, but the older segments have yet to be ingested.
        newer.run()
        merge_shard_databases(db, not retain, segment_dir=older.segments)
        assert db.execute("SELECT text FROM chunks").fetchall() == [("Revised heading",)]
        older.run(tar_paths=[extra])
        merge_shard_databases(db, not retain, segment_dir=older.segments)
        for shard in (0, 1):
            (older.segments / f"producer_{shard}.done").touch()
        for path in (older.paper_path, older.chunk_path):
            faiss.write_index(faiss.IndexIDMap2(flat_ip_index(32)), str(path))
        assert run_consume_only_mode(
            db,
            seg_dir=older.segments,
            num_shards=2,
            paper_index_path=older.paper_path,
            chunk_index_path=older.chunk_path,
            db_lock_path=older.db_lock,
            faiss_lock_path=older.index_lock,
            FileLock=older.lock,
        )
        for table, field, path in (
            ("papers", "title", older.paper_path),
            ("chunks", "text", older.chunk_path),
        ):
            rows = db.execute(f"SELECT id, {field}, in_index FROM {table} ORDER BY id").fetchall()
            assert [(text, flag) for _, text, flag in rows] == [
                ("Revised heading", 1),
                ("Unrelated paper", 1),
            ]
            index = faiss_load(path)
            assert sorted(faiss.vector_to_array(index.id_map)) == [i for i, _, _ in rows]
            for i, text, _ in rows:
                np.testing.assert_allclose(
                    index.reconstruct(i), FakeEmbedder().encode([text])[0], atol=3e-4
                )
        assert not list(older.segments.glob("*.unresolved.*"))


class FailOnRevisedText(FakeEmbedder):
    def encode(self, texts, **kwargs):
        if "Revised article title" in texts:
            raise InjectedFailure
        return super().encode(texts, **kwargs)


def test_resumed_producer_consumes_paper_and_chunk_revisions_in_commit_order(tmp_path):
    archive = tmp_path / "revisions.tar"
    members = [(f"{i}.xml", jats(title=f"Filler {i}")) for i in range(9)]
    for title in ("Original", "Revised article title"):
        members.append(("repeat.xml", jats(pmcid="PMC42", title=title)))
    write_tar(archive, members)
    interrupted = Build(tmp_path / "interrupted", archive)
    reference = Build(tmp_path / "uninterrupted", archive)
    with pytest.raises(InjectedFailure):
        interrupted.run(paper_batch=1, paper_embedder=FailOnRevisedText())
    assert interrupted.progress() == 10
    interrupted.run(paper_batch=1)
    reference.run(paper_batch=1)
    expected = FakeEmbedder().encode(["Revised article title"])[0]
    for (ids, vectors), (other_ids, other_vectors) in zip(
        interrupted.consume(), reference.consume(), strict=True
    ):
        assert len(ids) == 10
        assert ids == other_ids
        np.testing.assert_array_equal(vectors, other_vectors)
        np.testing.assert_allclose(vectors[-1], expected, atol=3e-4)


@pytest.mark.parametrize("table,prefix", [("papers", "paper_seg_"), ("chunks", "chunk_seg_")])
def test_consumer_read_error_preserves_revision_order_on_retry(
    tmp_path, table, prefix, monkeypatch
):
    from litkit.build.consume import run_consume_only_mode
    from litkit.index import faiss_save_force

    archive = tmp_path / "revisions.tar"
    write_tar(
        archive,
        [
            ("filler.xml", jats(title="Filler")),
            ("same.xml", jats(pmcid="PMC42", title="Original")),
            ("same.xml", jats(pmcid="PMC42", title="Revised article title")),
        ],
    )
    build = Build(tmp_path / "producer", archive)
    build.run(paper_batch=1)
    (build.segments / "producer_0.done").touch()
    with build.lock(build.index_lock):
        for path in [build.paper_path, build.chunk_path]:
            faiss_save_force(flat_ip_index(32), path)
    load = np.load
    first_revision = _glob_segment_files(build.segments, table)[1]

    def fail_read(path, *args, **kwargs):
        if Path(path).name == first_revision.name + ".ingesting":
            raise OSError("interrupted read")
        return load(path, *args, **kwargs)

    with closing(init_db(build.root / "consumer.sqlite3")) as conn:
        consume = partial(
            run_consume_only_mode,
            conn,
            seg_dir=build.segments,
            num_shards=1,
            paper_index_path=build.paper_path,
            chunk_index_path=build.chunk_path,
            faiss_lock_path=build.index_lock,
            db_lock_path=build.db_lock,
            FileLock=build.lock,
        )
        with monkeypatch.context() as fault:
            fault.setattr(np, "load", fail_read)
            with pytest.raises(RuntimeError, match="stopped before completion"):
                consume()
        assert len(list(build.segments.glob(prefix + "*.npz"))) == 2
        assert consume()
        expected = FakeEmbedder().encode(["Revised article title"])[0]
        for path in (build.paper_path, build.chunk_path):
            saved = faiss_load(path)
            assert saved.ntotal == 2
            np.testing.assert_allclose(saved.reconstruct(2), expected, atol=3e-4)


@pytest.mark.parametrize("same_tar", [True, False])
def test_resumed_writer_embeds_the_latest_rebuild_revision(tmp_path, same_tar):
    first = tmp_path / "a.tar"
    first_member = ("original.xml", jats(pmcid="PMC42", title="Original"))
    revision = ("revision.xml", jats(pmcid="PMC42", title="Revised article title"))
    paths = [first]
    if same_tar:
        write_tar(first, [first_member, revision])
    else:
        paths.append(tmp_path / "b.tar")
        write_tar(first, [first_member])
        write_tar(paths[1], [revision])
    build = Build(tmp_path / "writer", first, producer=False)
    with pytest.raises(InjectedFailure):
        build.run(tar_paths=paths, rebuild=True, paper_batch=1, chunk_embedder=FailOnRevisedText())
    assert build.progress() == 1
    paper, _, added, _ = build.run(tar_paths=paths, paper_batch=1)
    assert added == 1
    np.testing.assert_allclose(
        paper.reconstruct(1), FakeEmbedder().encode(["Revised article title"])[0], atol=1e-7
    )
    assert "rebuild_tars" not in load_checkpoint(build.checkpoint)


def test_resumed_rebuild_reads_later_member_with_identical_file_metadata(tmp_path):
    archive = tmp_path / "revisions.tar"
    titles = ["Initial article title", "Revised article title"]
    members = [("same.xml", jats(pmcid="PMC42", title=title)) for title in titles]
    assert len(members[0][1]) == len(members[1][1])
    write_tar(archive, members)
    build = Build(tmp_path / "writer", archive, producer=False)
    with pytest.raises(InjectedFailure):
        build.run(rebuild=True, paper_batch=1, paper_embedder=FailOnRevisedText())
    assert build.progress() == 1
    papers, chunks, _, _ = build.run(paper_batch=1)
    with closing(connect_db(build.db)) as db:
        [(cid, text)] = db.execute("SELECT id, text FROM chunks")
    assert text == titles[1]
    expected = FakeEmbedder().encode([text])[0]
    np.testing.assert_allclose(papers.reconstruct(1), expected, atol=1e-7)
    np.testing.assert_allclose(chunks.reconstruct(cid), expected, atol=1e-7)


@pytest.mark.parametrize("autocommit", [sqlite3.LEGACY_TRANSACTION_CONTROL, False, True])
def test_ingest_and_merge_through_existing_pre_embedding_text_connections(tmp_path, autocommit):
    archive = tmp_path / "revisions.tar"
    write_tar(
        archive,
        {
            "original.xml": jats(pmcid="PMC42", title="Original"),
            "revised.xml": jats(pmcid="PMC42", title="Revised"),
        },
    )
    build = Build(tmp_path / "workspace", archive)
    main_db = build.root / "main.sqlite3"
    for path in (build.db, main_db):
        with closing(init_db(path)) as conn:
            conn.execute("ALTER TABLE papers DROP COLUMN embedding_text")
    with closing(connect_db(build.db)) as producer:
        producer.autocommit = autocommit
        # Both aliases are in the same batch, so only the final chunk is published.
        assert build.run(conn=producer)[2:] == (1, 1)
        assert producer.execute("SELECT embedding_text FROM papers").fetchall() == [("Revised",)]
    with closing(connect_db(main_db)) as main:
        main.autocommit = autocommit
        stats = merge_shard_databases(main)
        assert stats["papers"] == 1
        assert main.execute("SELECT embedding_text FROM papers").fetchall() == [("Revised",)]
    with closing(connect_db(main_db)) as reopened:
        assert reopened.execute("SELECT embedding_text FROM papers").fetchall() == [("Revised",)]


@pytest.mark.parametrize(
    "legacy_files", ["ready", "pending", "missing", "stale_revision", "changed_alias"]
)
@pytest.mark.parametrize("has_checkpoint", [True, False])
def test_upgrade_verifies_old_producer_checkpoint_before_resume_or_merge(
    tmp_path, archive, legacy_files, has_checkpoint, monkeypatch
):
    from litkit.segments import save_checkpoint, shard_ckpt_path

    build = Build(tmp_path / "producer", archive)
    build.run(paper_batch=1)
    with closing(connect_db(build.db)) as old:
        old.execute("DROP TABLE ingest_publication")
        old.execute("DROP TABLE ingest_checkpoint")
        old.execute("ALTER TABLE papers DROP COLUMN embedding_text")
        if legacy_files in {"stale_revision", "changed_alias"}:
            if legacy_files == "stale_revision":
                old.execute("DELETE FROM chunks WHERE paper_id=1 AND ord=-1")
            old.execute(
                "INSERT INTO chunks(paper_id, ord, text) VALUES (1, -1, 'Changed after the save')"
            )
            old.commit()
    if has_checkpoint:
        save_checkpoint(
            {"build_stream": {str(archive): 3}}, build.checkpoint, build.root / "ckpt.lock", 0
        )
    else:
        shard_ckpt_path(build.root, 0).unlink()
    for kind, prefix in [("papers", "paper_seg"), ("chunks", "chunk_seg")]:
        for i, current in enumerate(_glob_segment_files(build.segments, kind)):
            old = current.rename(build.segments / f"{prefix}_0_{i}_legacy.npz")
            if i == 2 and legacy_files == "pending":
                old.rename(old.with_name(old.stem + "_pending.npz"))
            elif i == 2 and legacy_files == "missing" and kind == "chunks":
                old.unlink()
    # Older done markers can survive a later interrupted run.
    (build.segments / "producer_0.done").touch()
    with closing(init_db(build.root / "litkit.sqlite3")) as main:
        if legacy_files == "ready":
            assert build.run()[2:] == (0, 0)
            assert merge_shard_databases(main, False, segment_dir=build.segments)["papers"] == 3
            monkeypatch.setattr("litkit.index.io._SAVE_MIN_SEC", 0)
            for ingest, target in [
                (ingest_paper_segments, build.paper_path),
                (ingest_chunk_segments, build.chunk_path),
            ]:
                ingest(
                    main,
                    flat_ip_index(32),
                    build.segments,
                    build.index_lock,
                    target,
                    build.db_lock,
                    FileLock=build.lock,
                )
            assert build.run()[2:] == (0, 0)
            assert merge_shard_databases(main, segment_dir=build.segments)["papers"] == 0
        else:
            with pytest.raises(RuntimeError, match="fresh workspace"):
                build.run()
            with pytest.raises(RuntimeError, match="fresh workspace"):
                merge_shard_databases(main, segment_dir=build.segments)
            assert build.db.is_file()
            assert build.progress() == (3 if has_checkpoint else 0)
            assert main.execute("SELECT COUNT(*) FROM papers").fetchone() == (0,)


@pytest.mark.parametrize("process_exit", [False, True])
def test_caller_transaction_rollback_reclaims_staged_files(tmp_path, archive, process_exit):
    build = Build(tmp_path / "producer", archive)
    # Exit after writing the paper segment while SQLite still holds the
    # caller's transaction. On restart the reservation row itself is gone.
    script = """
import os, sys
from pathlib import Path
from unittest.mock import patch
from test_batch_resume import Build
from litkit.db import init_db
from litkit.segments import ChunkSegmentWriter
root, tar, failure = sys.argv[1:]
build = Build(Path(root), Path(tar))
conn = init_db(build.db)
conn.execute("INSERT INTO papers(title) VALUES ('caller')")
def interrupt(*args, **kwargs):
    if failure == "exit":
        os._exit(86)
    raise OSError("disk full")
with patch.object(ChunkSegmentWriter, "stage", interrupt):
    try:
        build.run(conn=conn)
    except OSError as error:
        assert str(error) == "disk full"
        sys.exit(87)
"""
    test_paths = [Path(__file__).parent, Path(__file__).parents[1]]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, test_paths)))
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(build.root),
            str(archive),
            "exit" if process_exit else "raise",
        ],
        env=env,
        timeout=30,
    )
    assert proc.returncode == (86 if process_exit else 87)
    assert build.rows() == (0, 0, 0)
    assert build.progress() == 0
    assert bool(list(build.segments.glob(".litkit-batch-*"))) == process_exit
    assert build.run()[2:] == (3, 6)
    assert not list(build.segments.glob(".litkit-batch-*"))
    assert "batch_reservation" not in load_checkpoint(build.checkpoint, build.shard)
    assert [len(ids) for ids, _ in build.consume()] == [3, 6]


@pytest.mark.parametrize("paper_batch,chunk_batch", [(2, 100), (100, 4)])
def test_failed_batch_resumes_through_consumption(tmp_path, archive, paper_batch, chunk_batch):
    build = Build(tmp_path / "interrupted", archive)
    limits = dict(paper_batch=paper_batch, chunk_batch=chunk_batch)
    observations = []

    class FailOnFinalChunkBatch(FakeEmbedder):
        def encode(self, texts, **kwargs):
            observations.append((build.rows(), build.progress()))
            if any("Article 2" in text for text in texts):
                raise InjectedFailure
            return super().encode(texts, **kwargs)

    with pytest.raises(InjectedFailure):
        build.run(chunk_embedder=FailOnFinalChunkBatch(), **limits)
    assert observations == [((0, 0, 0), 0), ((2, 4, 2), 2)]
    assert build.rows() == (2, 4, 2)
    assert build.progress() == 2
    assert build.run(**limits)[2:] == (1, 2)
    assert build.rows() == (3, 6, 3)
    assert build.progress() == 3

    reference = Build(tmp_path / "uninterrupted", archive)
    reference.run(**limits)
    for (ids, vectors), (expected_ids, expected_vectors) in zip(
        build.consume(), reference.consume(), strict=True
    ):
        assert ids == expected_ids
        np.testing.assert_array_equal(vectors, expected_vectors)


@pytest.mark.parametrize("producer", [True, False], ids=["producer", "writer"])
@pytest.mark.parametrize("failure", ["rename", "checkpoint"])
def test_resume_finishes_committed_publication(tmp_path, archive, monkeypatch, producer, failure):
    # Inspect the persisted snapshots after every writer batch in this test.
    monkeypatch.setattr("litkit.index.io._SAVE_MIN_SEC", 0)
    build = Build(tmp_path / "build", archive, producer=producer)
    with monkeypatch.context() as fault:
        if failure == "rename":
            replace = Path.replace

            def fail_chunk_rename(path, target):
                if path.name.startswith("chunk"):
                    raise InjectedFailure
                return replace(path, target)

            fault.setattr(Path, "replace", fail_chunk_rename)
        else:
            from litkit.build import publication

            def fail_checkpoint(*args, **kwargs):
                raise InjectedFailure

            fault.setattr(publication, "save_checkpoint", fail_checkpoint)
        with pytest.raises(InjectedFailure):
            build.run()
    assert build.rows() == (2, 4, 2)
    assert build.progress() == 0
    if producer:
        assert len(_glob_segment_files(build.segments, "papers")) == 1
        assert len(_glob_segment_files(build.segments, "chunks")) == int(failure == "checkpoint")
        with closing(init_db(build.root / "consumer.sqlite3")) as main:
            with pytest.raises(RuntimeError, match="unfinished batch publication or cleanup"):
                merge_shard_databases(main)
            assert main.execute("SELECT COUNT(*) FROM papers").fetchone() == (0,)
        assert build.db.is_file()
    assert build.run()[2:] == (1, 2)
    assert build.progress() == 3
    if producer:
        assert [len(ids) for ids, _ in build.consume()] == [3, 6]
    else:
        for path, n in [(build.paper_path, 3), (build.chunk_path, 6)]:
            index = faiss_load(path)
            assert sorted(faiss.vector_to_array(index.id_map)) == list(range(1, n + 1))


def test_two_starts_of_the_same_shard_serialize_publication(tmp_path, archive, monkeypatch):
    from litkit.db.sharding import producer_shard_lock

    build = Build(tmp_path / "producer", archive)
    staged = Event()
    second_attempt = Event()
    independent_shard = Event()
    write = SegmentWriter.stage

    def wait_for_second_start(writer, *args, **kwargs):
        path = write(writer, *args, **kwargs)
        staged.set()
        assert independent_shard.wait(10), "a queued producer blocked an independent shard"
        return path

    class SecondLock(FileLock):
        def __enter__(self):
            if self.path.name == "producer_0.queue":
                second_attempt.set()
            return super().__enter__()

    def start_independent_shard():
        with producer_shard_lock(build.root, 1):
            independent_shard.set()

    monkeypatch.setattr(SegmentWriter, "stage", wait_for_second_start)
    with ThreadPoolExecutor(max_workers=3) as workers:
        first = workers.submit(build.run)
        assert staged.wait(10), "first producer did not stage its batch"
        second = workers.submit(build.run, FileLock=SecondLock)
        assert second_attempt.wait(10), "duplicate producer did not reach its shard queue"
        workers.submit(start_independent_shard).result(timeout=10)
        assert first.result(timeout=15)[2:] == (3, 6)
        assert second.result(timeout=15)[2:] == (0, 0)
    assert [len(ids) for ids, _ in build.consume()] == [3, 6]


def test_workspace_copy_cannot_discard_another_producers_committed_segments(
    tmp_path, archive, monkeypatch
):
    first = Build(tmp_path / "first", archive)
    second = Build(tmp_path / "second", archive)
    first.run(tar_paths=[])
    second.root.mkdir()
    shutil.copy(first.db, second.db)
    second.segments = first.segments
    with monkeypatch.context() as fault:

        def fail_rename(*args):
            raise InjectedFailure

        fault.setattr(Path, "replace", fail_rename)
        with pytest.raises(InjectedFailure):
            first.run()

    # A fresh database for the same shard can share --embed-outdir.
    second.run(tar_paths=[])
    assert first.run()[2:] == (1, 2)
    assert [len(ids) for ids, _ in first.consume()] == [3, 6]


@pytest.mark.parametrize("strict", [True, False])
def test_member_savepoint_preserves_only_successful_members(tmp_path, archive, monkeypatch, strict):
    from litkit.build import ingest_loop

    real_pack = ingest_loop.article_passages

    def fail_middle(meta, *args):
        if meta["title"] == "Article 1":
            raise InjectedFailure
        return real_pack(meta, *args)

    build = Build(tmp_path / "producer", archive)
    with monkeypatch.context() as fault:
        fault.setattr(ingest_loop, "article_passages", fail_middle)
        if strict:
            with pytest.raises(InjectedFailure):
                build.run()
            assert build.rows() == (0, 0, 0)
            assert build.progress() == 0
        else:
            assert build.run(strict_ingest=False)[2:] == (2, 4)
            assert build.rows() == (2, 4, 2)
            assert build.progress() == 3
            with closing(sqlite3.connect(build.db)) as conn:
                assert conn.execute("SELECT title FROM papers ORDER BY id").fetchall() == [
                    ("Article 0",),
                    ("Article 2",),
                ]
            assert [len(ids) for ids, _ in build.consume()] == [2, 4]
    if strict:
        assert build.run()[2:] == (3, 6)


def test_failed_writer_save_rolls_back_both_indexes_and_rows(tmp_path, archive, monkeypatch):
    from litkit.build import ingest_loop

    build = Build(tmp_path / "writer", archive, producer=False)
    save = ingest_loop.faiss_save_force

    def fail_chunk_save(index, path):
        assert build.rows() == (0, 0, 0)
        if path.name.startswith("chunks"):
            raise InjectedFailure
        return save(index, path)

    with monkeypatch.context() as fault:
        fault.setattr(ingest_loop, "faiss_save_force", fail_chunk_save)
        with pytest.raises(InjectedFailure):
            build.run()
    assert build.rows() == (0, 0, 0)
    assert build.progress() == 0
    assert not build.paper_path.exists()
    assert not build.chunk_path.exists()
    assert build.run()[2:] == (3, 6)


@pytest.mark.parametrize("existing", [False, True])
def test_failed_writer_handles_cannot_duplicate_a_new_hnsw_id(tmp_path, monkeypatch, existing):
    from litkit.build import ingest_loop

    monkeypatch.setattr("litkit.index.io._SAVE_MIN_SEC", 0)
    archive = tmp_path / "new.tar"
    write_tar(archive, {"new.xml": jats(title="New paper")})
    build = Build(tmp_path / "writer", archive, producer=False)
    handles = dict(
        paper_index=faiss.IndexIDMap2(faiss.IndexHNSWFlat(32, 8)),
        chunk_index=faiss.IndexIDMap2(flat_ip_index(32)),
    )
    if existing:
        first = tmp_path / "first.tar"
        write_tar(first, {"first.xml": jats(title="First paper")})
        build.run(tar_paths=[first], **handles)
    save = ingest_loop.faiss_save_force

    def fail_chunk(index, path):
        if path.name.startswith("chunks"):
            raise OSError("disk full")
        return save(index, path)

    with monkeypatch.context() as fault:
        fault.setattr(ingest_loop, "faiss_save_force", fail_chunk)
        fault.setattr(ingest_loop, "faiss_save", fail_chunk)
        with pytest.raises(OSError, match="disk full"):
            build.run(**handles)
    assert build.progress() == 0
    if existing:
        with pytest.raises(ValueError, match="Reopen the saved indexes"):
            build.run(**handles)
        build.run()
    else:
        assert all(index.ntotal == 0 for index in handles.values())
        build.run(**handles)
    for path in (build.paper_path, build.chunk_path):
        index = faiss_load(path)
        assert sorted(faiss.vector_to_array(index.id_map)) == ([1, 2] if existing else [1])


@pytest.mark.parametrize("entry", ["rebuild", "producer", "node-local"])
def test_readers_recover_hot_rollback_journals(tmp_path, archive, entry):
    from litkit.db.handoff import prepare_local_shard
    from litkit.db.publication import unpublished_shards

    shared = tmp_path / "shared"
    build = Build(shared / "sqlite", archive)
    db = build.db if entry == "rebuild" else build.root / "litkit.sqlite3"
    init_db(db).close()
    script = """
import os, sqlite3, sys
conn = sqlite3.connect(sys.argv[1])
conn.execute("PRAGMA cache_size=4")
conn.executemany("INSERT INTO papers(title) VALUES (?)", [("x" * 12288,)] * 200)
os._exit(86)
"""
    proc = subprocess.run([sys.executable, "-c", script, str(db)], timeout=30)
    assert proc.returncode == 86
    assert db.with_name(db.name + "-journal").stat().st_size > 0
    if entry == "rebuild":
        assert unpublished_shards([db]) == []
    elif entry == "producer":
        assert build.run()[2:] == (3, 6)
    else:
        local = tmp_path / "fresh-node"
        (local / "sqlite").mkdir(parents=True)
        (local / "emb_segments").mkdir()
        assert prepare_local_shard(local, shared, 0)
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM papers").fetchone() == (0,)


@pytest.mark.parametrize("interrupted", ["main", "shard"])
def test_producer_resumes_after_interrupted_schema_initialization(tmp_path, archive, interrupted):
    from litkit.db.handoff import prepare_local_shard

    shared = tmp_path / "shared"
    build = Build(shared / "sqlite", archive)
    db = build.db if interrupted == "shard" else build.root / "litkit.sqlite3"
    script = """
import os, sqlite3, sys
from pathlib import Path
from litkit.db import init_db, init_shard_db
connect = sqlite3.connect
def stop_before_files(*args, **kwargs):
    db = connect(*args, **kwargs)
    def authorize(action, name, *unused):
        if action == sqlite3.SQLITE_CREATE_TABLE and name == "files":
            os._exit(86)
        return sqlite3.SQLITE_OK
    db.set_authorizer(authorize)
    return db
sqlite3.connect = stop_before_files
path = Path(sys.argv[1])
init_shard_db(path, 0) if sys.argv[2] == "shard" else init_db(path)
"""
    result = subprocess.run([sys.executable, "-c", script, str(db), interrupted], timeout=30)
    assert result.returncode == 86
    with closing(sqlite3.connect(db)) as partial_db:
        tables = {
            r[0] for r in partial_db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "papers" in tables and "files" not in tables
    if interrupted == "shard":
        local = tmp_path / "next-node"
        (local / "sqlite").mkdir(parents=True)
        (local / "emb_segments").mkdir()
        assert not prepare_local_shard(local, shared, 0)
    assert build.run()[2:] == (3, 6)
    assert build.rows() == (3, 6, 3)


@pytest.mark.parametrize("staging", ["shared", "complete", "incomplete"])
def test_committed_database_copy_requires_independent_staging(
    tmp_path, archive, monkeypatch, staging
):
    first = Build(tmp_path / "original", archive)
    copy = Build(tmp_path / "copy", archive)
    with monkeypatch.context() as fault:

        def fail_rename(*args):
            raise InjectedFailure

        fault.setattr(Path, "replace", fail_rename)
        with pytest.raises(InjectedFailure):
            first.run()
    copy.root.mkdir()
    with closing(sqlite3.connect(first.db)) as source, closing(sqlite3.connect(copy.db)) as target:
        source.backup(target)
    if staging == "shared":
        copy.segments = first.segments
        with pytest.raises(RuntimeError, match="matching copy"):
            copy.run()
    else:
        shutil.copytree(first.segments, copy.segments)
        if staging == "incomplete":
            next(copy.segments.glob(".litkit-batch-*-chunks/*.npz")).unlink()
            with pytest.raises(FileNotFoundError, match="copied staging directory"):
                copy.run()
            assert copy.progress() == 0
            assert not _glob_segment_files(copy.segments, "papers")
        else:
            assert copy.run()[2:] == (1, 2)
            assert [len(ids) for ids, _ in copy.consume()] == [3, 6]
    assert first.run()[2:] == (1, 2)
    assert [len(ids) for ids, _ in first.consume()] == [3, 6]


@pytest.mark.parametrize("location", ["original", "shared", "copy"])
def test_swapped_output_roots_preserve_committed_files(tmp_path, archive, monkeypatch, location):
    production = Build(tmp_path / "original", archive)
    paper_root = production.segments
    chunk_root = production.root / "chunks"

    def run(build, paper, chunk):
        return build.run(
            paper_seg_writer=SegmentWriter(paper), chunk_seg_writer=ChunkSegmentWriter(chunk)
        )

    def crash(*args):
        raise InjectedFailure

    with monkeypatch.context() as fault:
        fault.setattr(Path, "replace", crash)
        with pytest.raises(InjectedFailure):
            run(production, paper_root, chunk_root)

    candidate = production
    papers, chunks = paper_root, chunk_root
    if location != "original":
        candidate = Build(tmp_path / "backup", archive)
        candidate.root.mkdir()
        with (
            closing(sqlite3.connect(production.db)) as src,
            closing(sqlite3.connect(candidate.db)) as dst,
        ):
            src.backup(dst)
        if location == "copy":
            papers = shutil.copytree(paper_root, candidate.segments)
            chunks = shutil.copytree(chunk_root, candidate.root / "chunks")
    for _ in range(2):
        with pytest.raises((RuntimeError, FileNotFoundError), match="original|staging directory"):
            run(candidate, chunks, papers)
        assert candidate.progress() == 0
    assert len(list(papers.glob(".litkit-batch-*/*.npz"))) == 1
    assert len(list(chunks.glob(".litkit-batch-*/*.npz"))) == 1
    assert run(production, paper_root, chunk_root)[2:] == (1, 2)
    for directory, kind, count in [(paper_root, "papers", 3), (chunk_root, "chunks", 6)]:
        vectors = []
        for path in _glob_segment_files(directory, kind):
            with np.load(path) as segment:
                vectors.extend(segment["vecs"])
        assert len(vectors) == count


def test_checkpoint_requires_matching_output_after_interruption_or_move(
    tmp_path, archive, monkeypatch
):
    build = Build(tmp_path / "original", archive)
    stage = ChunkSegmentWriter.stage
    calls = 0

    def crash_on_second(writer, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise InjectedFailure
        return stage(writer, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(ChunkSegmentWriter, "stage", crash_on_second)
        with pytest.raises(InjectedFailure):
            build.run(paper_batch=1)
    assert build.progress() == 1
    wrong = tmp_path / "new-output"
    with pytest.raises(RuntimeError, match="original paper and chunk output"):
        build.run(paper_seg_writer=SegmentWriter(wrong), chunk_seg_writer=ChunkSegmentWriter(wrong))
    with closing(init_db(build.root / "litkit.sqlite3")) as main:
        with pytest.raises(RuntimeError, match="original paper and chunk output"):
            merge_shard_databases(main, segment_dir=wrong)
    assert build.db.is_file() and build.progress() == 1
    moved = Build(tmp_path / "moved", archive)
    build.root.rename(moved.root)
    assert moved.run()[2:] == (2, 4)
    assert [len(ids) for ids, _ in moved.consume()] == [3, 6]


@pytest.mark.parametrize("legacy", [False, True])
def test_merge_only_supports_separate_segment_directories(tmp_path, archive, legacy):
    build = Build(tmp_path / "sqlite", archive)
    papers, chunks = tmp_path / "paper-output", tmp_path / "chunk-output"
    build.run(paper_seg_writer=SegmentWriter(papers), chunk_seg_writer=ChunkSegmentWriter(chunks))
    if legacy:
        from litkit.segments import save_checkpoint

        with closing(connect_db(build.db)) as old:
            old.execute("DROP TABLE ingest_checkpoint")
            old.execute("DROP TABLE ingest_publication")
            old.commit()
        save_checkpoint(
            {"build_stream": {str(archive): 3}}, build.checkpoint, build.root / "ckpt.lock", 0
        )
    with closing(init_db(build.root / "litkit.sqlite3")) as main:
        assert (
            merge_shard_databases(main, segment_dir=(papers, chunks) if legacy else None)["papers"]
            == 3
        )
        for source, ingest, path, total in [
            (papers, ingest_paper_segments, build.paper_path, 3),
            (chunks, ingest_chunk_segments, build.chunk_path, 6),
        ]:
            index, added = ingest(
                main,
                flat_ip_index(32),
                source,
                build.index_lock,
                path,
                build.db_lock,
                FileLock=build.lock,
            )
            assert added == index.ntotal == total


def test_first_failed_batch_backup_cannot_claim_completed_rows(tmp_path, archive, monkeypatch):
    build = Build(tmp_path / "producer", archive)

    def crash(*args, **kwargs):
        raise InjectedFailure

    with monkeypatch.context() as fault:
        fault.setattr(ChunkSegmentWriter, "stage", crash)
        with pytest.raises(InjectedFailure):
            build.run()
    backup = tmp_path / "rolled-back.sqlite3"
    with closing(sqlite3.connect(build.db)) as src, closing(sqlite3.connect(backup)) as dst:
        src.backup(dst)
    assert build.run()[2:] == (3, 6)
    backup.replace(build.db)
    with pytest.raises(RuntimeError, match="different batches"):
        build.run()
    with closing(init_db(build.root / "litkit.sqlite3")) as main:
        with pytest.raises(RuntimeError, match="different batches"):
            merge_shard_databases(main, segment_dir=build.segments)
    assert build.db.is_file()
    assert build.rows() == (0, 0, 0)


def test_a_complete_old_shard_cannot_revert_its_merged_successor(tmp_path):
    from litkit.segments import shard_ckpt_path

    a, b = tmp_path / "a.tar", tmp_path / "b.tar"
    write_tar(a, {"a.xml": jats(title="A")})
    write_tar(b, {"b.xml": jats(title="B")})
    build = Build(tmp_path / "source", a)
    build.run()
    old = tmp_path / "older"
    shutil.copytree(build.root, old)
    main_path = build.root / "litkit.sqlite3"
    # A retained shard may legitimately advance beyond the last merged batch.
    with closing(init_db(main_path)) as main:
        assert merge_shard_databases(main, False, segment_dir=build.segments)["papers"] == 1
    build.run(tar_paths=[a, b])
    with closing(init_db(main_path)) as main:
        assert merge_shard_databases(main, segment_dir=build.segments)["papers"] == 1
    shutil.copyfile(old / build.db.name, build.db)
    shutil.rmtree(build.segments)
    shutil.copytree(old / build.segments.name, build.segments)
    shard_ckpt_path(build.root, 0).unlink()
    with pytest.raises(RuntimeError, match="does not descend"):
        build.run(tar_paths=[a, b])
    with closing(init_db(main_path)) as main:
        with pytest.raises(RuntimeError, match="does not descend"):
            merge_shard_databases(main, segment_dir=build.segments)
        assert main.execute("SELECT title FROM papers ORDER BY title").fetchall() == [
            ("A",),
            ("B",),
        ]
    assert build.db.is_file()


def test_failed_legacy_upgrade_checks_inherited_rows_again(tmp_path, monkeypatch):
    from litkit.segments import save_checkpoint

    a, b = tmp_path / "a.tar", tmp_path / "b.tar"
    write_tar(a, {"a.xml": jats(title="Legacy")})
    write_tar(b, {"b.xml": jats(title="New")})
    build = Build(tmp_path / "sqlite", a)
    build.run()
    with closing(connect_db(build.db)) as old:
        old.execute("DROP TABLE ingest_checkpoint")
        old.execute("DROP TABLE ingest_publication")
        old.commit()
    save_checkpoint({"build_stream": {str(a): 1}}, build.checkpoint, build.root / "ckpt.lock", 0)

    def crash(*args, **kwargs):
        raise InjectedFailure

    with monkeypatch.context() as fault:
        fault.setattr(ChunkSegmentWriter, "stage", crash)
        with pytest.raises(InjectedFailure):
            build.run(tar_paths=[b])
    wrong = tmp_path / "empty"
    with pytest.raises(RuntimeError, match="fresh workspace"):
        build.run(
            tar_paths=[a, b],
            paper_seg_writer=SegmentWriter(wrong),
            chunk_seg_writer=ChunkSegmentWriter(wrong),
        )
    with closing(init_db(build.root / "litkit.sqlite3")) as main:
        with pytest.raises(RuntimeError, match="fresh workspace"):
            merge_shard_databases(main, segment_dir=wrong)
    assert build.run(tar_paths=[a, b])[2:] == (1, 1)
    assert [len(ids) for ids, _ in build.consume()] == [2, 2]


def test_restart_finishes_an_interrupted_output_revision(tmp_path, archive, monkeypatch):
    build = Build(tmp_path / "producer", archive)
    replace = os.replace
    revisions = []

    def interrupt(src, dst):
        path = Path(dst)
        if path.name.startswith(".litkit-output-") and path.name.endswith("-chunks"):
            revisions.append(Path(src).read_text())
            if len(revisions) == 2:
                raise InjectedFailure
        return replace(src, dst)

    with monkeypatch.context() as fault:
        fault.setattr(os, "replace", interrupt)
        with pytest.raises(InjectedFailure):
            build.run(paper_batch=1)
    assert build.progress() == 1 and revisions[0] != revisions[1]
    assert build.run(paper_batch=1)[2:] == (1, 2)
    assert [len(ids) for ids, _ in build.consume()] == [3, 6]


def test_writer_backfill_uses_the_original_body_only_paper_text(tmp_path):
    from litkit.build.backfill import backfill_unindexed_vectors

    archive = tmp_path / "body.tar"
    text = "Keep the inlet covered and record the pressure before opening the outlet. " * 15
    write_tar(archive, {"body.xml": jats(paragraphs=[text])})
    build = Build(tmp_path / "writer", archive, producer=False)
    paper_idx, chunk_idx, papers, _ = build.run()
    assert papers == 1
    original = paper_idx.reconstruct(1)
    with closing(init_db(build.db)) as conn:
        conn.execute("UPDATE papers SET in_index=0")
        conn.commit()
        reopened = faiss.IndexIDMap2(flat_ip_index(32))
        embedder = FakeEmbedder()
        backfill_unindexed_vectors(
            conn,
            embedder,
            FakeEmbedder(),
            reopened,
            chunk_idx,
            paper_index_path=build.paper_path,
            chunk_index_path=build.chunk_path,
            faiss_lock_path=build.index_lock,
            db_lock_path=build.db_lock,
            FileLock=build.lock,
        )
        assert conn.execute("SELECT in_index FROM papers").fetchone() == (1,)
    np.testing.assert_array_equal(reopened.reconstruct(1), original)


def test_update_aliases_follow_the_last_embedded_text(tmp_path, monkeypatch):
    monkeypatch.setattr("litkit.index.io._SAVE_MIN_SEC", 0)
    embedder = FakeEmbedder()
    build = Build(tmp_path / "writer", tmp_path / "a.tar", producer=False)
    for i, title in enumerate(["First revision", "Second revision", "First revision"]):
        archive = tmp_path / f"{i}.tar"
        write_tar(archive, {"paper.xml": jats(pmcid="PMC1001", title=title)})
        paper, _, papers_added, _ = build.run(tar_paths=[archive])
        assert papers_added == 1
        assert paper.ntotal == 1
        np.testing.assert_allclose(paper.reconstruct(1), embedder.encode([title])[0], atol=1e-7)
        if i == 1:
            # A writer restart after throttling must reproduce the second version.
            from litkit.build.backfill import backfill_unindexed_vectors

            with closing(init_db(build.db)) as conn:
                conn.execute("UPDATE papers SET in_index=0")
                conn.commit()
                reopened = faiss.IndexIDMap2(flat_ip_index(32))
                backfill_unindexed_vectors(
                    conn,
                    embedder,
                    FakeEmbedder(),
                    reopened,
                    faiss_load(build.chunk_path),
                    paper_index_path=build.paper_path,
                    chunk_index_path=build.chunk_path,
                    faiss_lock_path=build.index_lock,
                    db_lock_path=build.db_lock,
                    FileLock=build.lock,
                )
                np.testing.assert_array_equal(reopened.reconstruct(1), paper.reconstruct(1))


def test_revision_persists_before_restarting_with_an_identical_alias(tmp_path, monkeypatch):
    monkeypatch.setattr("litkit.index.io._SAVE_MIN_SEC", 3600)
    build = Build(tmp_path / "writer", tmp_path / "first.tar", producer=False)
    for i, (title, expected_added) in enumerate([("A", 1), ("B", 1), ("B", 0)]):
        archive = tmp_path / f"{i}.tar"
        write_tar(archive, {"paper.xml": jats(pmcid="PMC1001", title=title)})
        _, _, papers_added, _ = build.run(tar_paths=[archive])
        assert papers_added == expected_added
        saved = faiss_load(build.paper_path)
        assert saved.ntotal == 1
        np.testing.assert_allclose(
            saved.reconstruct(1), FakeEmbedder().encode([title])[0], atol=1e-7
        )


def test_resume_retries_interrupted_staging_cleanup(tmp_path, archive, monkeypatch):
    build = Build(tmp_path / "producer", archive)
    with monkeypatch.context() as fault:

        def fail_cleanup(path):
            raise OSError("cleanup interrupted")

        fault.setattr(Path, "rmdir", fail_cleanup)
        with pytest.raises(OSError, match="cleanup interrupted"):
            build.run()
    assert build.progress() == 2
    assert build.run()[2:] == (1, 2)
    assert not list(build.segments.glob(".litkit-batch-*"))
    assert [len(ids) for ids, _ in build.consume()] == [3, 6]


@pytest.mark.parametrize("producer", [False, True])
def test_publication_types_update_across_archives(tmp_path, producer):
    from litkit.retrieval import get_chunk_context, get_paper, search_papers, search_passages
    import json

    archive = tmp_path / "initial.tar"
    build = Build(tmp_path / "sqlite", archive, producer=producer)
    path = build.root / "litkit.sqlite3" if producer else build.db
    source = tmp_path / "workspace.json"
    source.write_text(json.dumps({"articles": {
        "valid/notice.xml": {"publication_types": ["retraction-of-publication"]},
        "valid/revised.xml": {"publication_types": ["retracted-publication"], "retracted": True},
    }}))
    title = "Cohort analysis"
    original = jats(pmcid="PMC42", title=title).replace(
        "research-article", "review-article").replace(
        "<title-group>", "<article-categories><subj-group><subject>Systematic Review</subject>"
        "</subj-group></article-categories><title-group>")
    notice = jats(pmcid="PMC43", title="Cohort notice").replace("research-article", "retraction")
    write_tar(archive, {"valid/original.xml": original, "valid/notice.xml": notice})
    with closing(init_db(path)) as db:
        for n in (0, 1):
            if n:
                archive = tmp_path / "later.tar"
                write_tar(archive, {"valid/revised.xml": original})
            build.run(tar_paths=[archive], publication_manifest=source)
            if producer:
                merge_shard_databases(db, delete_after_merge=False, segment_dir=build.segments)
                build.ingest_merged(db)
            paper = get_paper("PMC42", conn=db)
            assert paper["article_type"] == "review-article"
            assert paper["types"] == ["review", "systematic-review"]
            assert paper["retracted"] is bool(n)
            assert get_paper("PMC43", conn=db)["retracted"] is False
            for hit in (get_chunk_context("PMC42", -1, conn=db),
                        search_papers(types="review", exclude_types=["retraction"], conn=db)[0],
                        search_passages("cohort", types="systematic-review", mode="exact", conn=db)[0]):
                assert hit["retracted"] is bool(n)
                assert hit["pmcid"] == "PMC42"


@pytest.mark.parametrize("build_mode", ["writer", "retained-producer", "detached-producer"])
def test_refresh_known_member_from_changed_text_fetch_manifest(tmp_path, build_mode):
    import json
    from litkit.retrieval import get_paper

    producer = build_mode != "writer"
    archive = tmp_path / "articles.tar"
    build = Build(tmp_path / "sqlite", archive, producer=producer)
    db_path = build.root / "litkit.sqlite3" if producer else build.db
    member = "valid/report.xml"
    write_tar(archive, {member: jats(pmcid="PMC42", title="Technical report")})
    sidecar = tmp_path / "workspace.json"
    with closing(init_db(db_path)) as db:
        for i, (labels, types, retracted) in enumerate([
            (["Technical Report"], ["other"], False),
            (["Systematic Review", "Retracted Publication"], ["systematic-review"], True),
            (["Review"], ["review"], False),
        ]):
            info = {"source_types": {"osti": labels}, "publication_types": labels, "retracted": retracted}
            sidecar.write_text(json.dumps({"articles": {member: info}}))
            counts = build.run(publication_manifest=sidecar)[2:]
            if i:
                assert counts == (0, 0)
            if producer:
                merge_shard_databases(db, delete_after_merge=build_mode == "detached-producer",
                                      segment_dir=build.segments)
                build.ingest_merged(db)
            paper = get_paper("PMC42", conn=db)
            assert paper["article_type"] == "research-article"  # synthetic GROBID XML wrapper
            assert paper["types"] == types
            assert paper["retracted"] is retracted
            chunk_ids = [c["chunk_id"] for c in paper["chunks"]]
            if i:
                assert chunk_ids == original_ids
            else:
                original_ids = chunk_ids


def test_unconsumed_manifest_change_can_be_reversed_on_a_detached_producer(tmp_path):
    import json
    from litkit.retrieval import get_paper

    archive = write_tar(tmp_path / "a.tar", {"valid/x.xml": jats(pmcid="PMC42", title="Report")})
    build = Build(tmp_path / "sqlite", archive)
    sidecar = tmp_path / "workspace.json"
    with closing(init_db(build.root / "litkit.sqlite3")) as main:
        build.run()
        merge_shard_databases(main, delete_after_merge=True, segment_dir=build.segments)
        build.ingest_merged(main)
        for flag in (True, False):
            sidecar.write_text(json.dumps({"articles": {"valid/x.xml": {"retracted": flag}}}))
            assert build.run(publication_manifest=sidecar)[2:] == (0, 0)
        merge_shard_databases(main, delete_after_merge=True, segment_dir=build.segments)
        assert get_paper("PMC42", conn=main)["retracted"] is False


def test_manifest_refresh_cannot_retract_a_different_paper_at_a_reused_path(tmp_path):
    from litkit.retrieval import get_paper

    archive = tmp_path / "changed.tar"
    build = Build(tmp_path / "sqlite", archive, producer=False)
    member = "valid/paper.xml"
    write_tar(archive, {member: jats(pmcid="PMC41", title="Report A")})
    build.run()
    # Identical member size and timestamp alone cannot establish identity.
    write_tar(archive, {member: jats(pmcid="PMC42", title="Report B")})
    sidecar = tmp_path / "workspace.json"
    sidecar.write_text('{"articles":{"valid/paper.xml":{"retracted":true}}}')
    assert build.run(publication_manifest=sidecar)[2:] == (0, 0)
    with closing(init_db(build.db)) as conn:
        assert get_paper("PMC41", conn=conn)["retracted"] is False


@pytest.mark.parametrize("writer_workers", [1, 2])
@pytest.mark.parametrize("changed", ["body", "native_status"])
def test_queued_manifest_refresh_cannot_replace_a_newer_archive_revision(tmp_path, writer_workers, changed):
    from litkit.retrieval import get_paper

    archive = tmp_path / "changed.tar"
    member = "valid/paper.xml"
    xml = jats(pmcid="PMC41", title="Report", paragraphs=["Revision A"])
    if changed == "native_status":
        initial = xml.replace("</article-meta>", '<related-article related-article-type="retraction-forward"/></article-meta>')
        updated = initial.replace("retraction-forward", "unrelated-relation")
    else:
        initial = xml
        updated = xml.replace("Revision A", "Revision B")
    assert len(initial) == len(updated)
    write_tar(archive, {member: initial})
    root = tmp_path / "sqlite"
    producer = Build(root, archive)
    writer = Build(root, archive, producer=False)
    with closing(init_db(root / "litkit.sqlite3")) as main:
        producer.run(parse_workers=2)
        merge_shard_databases(main, delete_after_merge=True, segment_dir=producer.segments)
        producer.ingest_merged(main)
        sidecar = tmp_path / "workspace.json"
        # Force a queued status change even when the old XML was itself retracted.
        sidecar.write_text('{"articles":{"valid/paper.xml":{"publication_types":["review"],"retracted":true}}}')
        assert producer.run(publication_manifest=sidecar)[2:] == (0, 0)
        # A newer version took ownership of the same path before the consumer
        # could apply the queued status for Report A.
        write_tar(archive, {member: updated})
        writer.run(conn=main, rebuild=True, parse_workers=writer_workers)
        merge_shard_databases(main, delete_after_merge=True, segment_dir=producer.segments)
        paper = get_paper("PMC41", conn=main)
        assert (paper["types"], paper["retracted"]) == (["research"], False)


@pytest.mark.parametrize("bridge_shard", [0, 1], ids=["bridge-first", "refresh-first"])
def test_legacy_bridge_does_not_inherit_older_members_queued_retraction(tmp_path, bridge_shard):
    from litkit.retrieval import get_paper

    member = "article.xml"
    old = Build(tmp_path, tmp_path / "original.tar", shard_id=1 - bridge_shard)
    bridge = Build(tmp_path, tmp_path / "revision.tar", shard_id=bridge_shard)
    write_tar(old.tar, {member: jats(pmid="123", title="Original report")})
    write_tar(bridge.tar, {member: jats(pmid="123", pmcid="PMC42", title="Revised report")})
    with closing(init_db(tmp_path / "litkit.sqlite3")) as main:
        old.run()
        merge_shard_databases(main, delete_after_merge=True, segment_dir=old.segments)
        old.ingest_merged(main)
        sidecar = tmp_path / "workspace.json"
        sidecar.write_text('{"articles":{"article.xml":{"retracted":true}}}')
        assert old.run(publication_manifest=sidecar)[2:] == (0, 0)
        bridge.run()
        # A queued producer shard from before article-status provenance was recorded.
        with closing(sqlite3.connect(bridge.db)) as shard:
            for field in ("publication_source", "article_type", "publication_types", "retracted"):
                shard.execute(f"ALTER TABLE papers DROP COLUMN {field}")
            shard.commit()
        for _ in range(2):
            merge_shard_databases(main, delete_after_merge=False, segment_dir=bridge.segments)
            paper = get_paper("PMC42", conn=main)
            assert (paper["title"], paper["article_type"], paper["types"], paper["retracted"]) == (
                "Revised report", None, [], None
            )
            assert main.execute("SELECT publication_source FROM papers").fetchall() == [(None,)]


def test_failed_manifest_publication_rolls_back_an_autocommit_connection(tmp_path, monkeypatch):
    from litkit.build.publication import BatchPublication
    from litkit.retrieval import get_paper

    member = "valid/paper.xml"
    archive = write_tar(tmp_path / "a.tar", {member: jats(pmcid="PMC41", title="Report")})
    producer = Build(tmp_path / "sqlite", archive)
    producer.run()
    sidecar = tmp_path / "workspace.json"
    sidecar.write_text('{"articles":{"valid/paper.xml":{"retracted":true}}}')

    def interrupt(*args):
        raise OSError("interrupted before publication")

    with closing(sqlite3.connect(producer.db, autocommit=True)) as db:
        with monkeypatch.context() as fault:
            fault.setattr(BatchPublication, "publish", interrupt)
            with pytest.raises(OSError, match="interrupted before publication"):
                producer.run(conn=db, publication_manifest=sidecar)
        assert get_paper("PMC41", conn=db)["retracted"] is False
        assert producer.run(conn=db, publication_manifest=sidecar)[2:] == (0, 0)
        assert get_paper("PMC41", conn=db)["retracted"] is True


def test_linked_identifiers_replace_buffered_rows_and_retry_after_failure(tmp_path, monkeypatch):
    archive = tmp_path / "together.tar"
    write_tar(archive, [
        ("first.xml", jats(pmid="17", title="Earlier row")),
        ("second.xml", jats(pmcid="PMC23", title="Independent row")),
        ("both.xml", jats(pmid="17", pmcid="PMC23", title="Verified revision")),
    ])
    build = Build(tmp_path / "writer", archive, producer=False)
    with monkeypatch.context() as fault:
        def interrupt(*args, **kw):
            raise InjectedFailure
        fault.setattr("litkit.build.ingest_loop._stage_index", interrupt)
        with pytest.raises(InjectedFailure):
            build.run(paper_batch=10)
    papers, chunks, *_ = build.run(paper_batch=10)
    with closing(init_db(build.db)) as db:
        assert db.execute("SELECT pmid,pmcid FROM papers").fetchall() == [("17", "PMC23")]
        assert db.execute("SELECT COUNT(*),COUNT(DISTINCT paper_id) FROM files").fetchone() == (3, 1)
        for table, index in [("papers", papers), ("chunks", chunks)]:
            [(row_id,)] = db.execute(f"SELECT id FROM {table}").fetchall()
            assert faiss.vector_to_array(index.id_map).tolist() == [row_id]
            np.testing.assert_allclose(index.reconstruct(row_id), FakeEmbedder().encode(["Verified revision"])[0], atol=1e-6)


def test_conflicting_dois_do_not_consolidate_existing_papers(tmp_path):
    archive = tmp_path / "initial.tar"
    def article(doi, **fields):
        return jats(title=doi, **fields).replace(
            "<article-meta>", f'<article-meta><article-id pub-id-type="doi">{doi}</article-id>')
    write_tar(archive, {"a.xml": article("10.1/one", pmid="17"),
                        "b.xml": article("10.1/two", pmcid="PMC23")})
    build = Build(tmp_path / "writer", archive, producer=False)
    build.run()
    new = tmp_path / "bridge.tar"
    write_tar(new, {"link.xml": article("10.1/two", pmid="17", pmcid="PMC23")})
    with pytest.raises(ValueError, match="Conflicting citation metadata.*PMID 17, PMCID PMC23"):
        build.run(tar_paths=[new], strict_ingest=True)
    with closing(init_db(build.db)) as db:
        assert db.execute("SELECT pmid,pmcid,doi FROM papers ORDER BY id").fetchall() == [
            ("17", "", "10.1/one"), ("", "PMC23", "10.1/two")]
        assert db.execute("SELECT COUNT(*) FROM files").fetchone() == (2,)


@pytest.mark.parametrize("merged_field", ["pmid", "pmcid"])
def test_bridge_across_unmerged_and_published_owners_validates_queued_vectors(tmp_path, merged_field):
    published = Build(tmp_path, tmp_path / "published.tar", shard_id=0)
    pending = Build(tmp_path, tmp_path / "pending.tar", shard_id=1)
    identifiers = {"pmid": "123", "pmcid": "PMC42"}
    pending_field = "pmid" if merged_field == "pmcid" else "pmcid"
    write_tar(published.tar, {"a.xml": jats(title="Published", **{merged_field: identifiers[merged_field]})})
    write_tar(pending.tar, {"b.xml": jats(title="Pending", **{pending_field: identifiers[pending_field]})})
    bridge = tmp_path / "bridge.tar"
    article = jats(title="Latest", **identifiers).replace(
        "<article-meta>", '<article-meta><article-id pub-id-type="doi">10.1/study</article-id>'
    )
    write_tar(bridge, {"linked.xml": article})
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        published.run()
        # Leave both producers' old segments queued through consolidation.
        merge_shard_databases(db, delete_after_merge=False, segment_dir=published.segments)
        # Earlier releases preserved resolver URLs instead of bare DOI identifiers.
        db.execute("UPDATE papers SET doi='https://doi.org/10.1/STUDY'")
        db.commit()
        pending.run()
        pending.run(tar_paths=[bridge])
        for _ in range(2):
            merge_shard_databases(db, delete_after_merge=False, segment_dir=published.segments)
            published.ingest_merged(db)
            assert db.execute("SELECT title,pmid,pmcid FROM papers").fetchall() == [
                ("Latest", "123", "PMC42")
            ]
            assert db.execute("SELECT COUNT(*),COUNT(DISTINCT paper_id) FROM files").fetchone() == (3, 1)
            for table, path in (("papers", published.paper_path), ("chunks", published.chunk_path)):
                [(row_id,)] = db.execute(f"SELECT id FROM {table}").fetchall()
                index = faiss_load(path)
                assert faiss.vector_to_array(index.id_map).tolist() == [row_id]
                np.testing.assert_allclose(index.reconstruct(row_id), FakeEmbedder().encode(["Latest"])[0], atol=3e-4)
        assert not list(published.segments.glob("*.unresolved.*"))


@pytest.mark.parametrize("identifier_conflict", [True, False], ids=["pmcid", "doi"])
def test_conflicting_independent_shards_preserve_source_for_adjudication(tmp_path, identifier_conflict):
    first = Build(tmp_path, tmp_path / "a.tar", shard_id=0)
    other = Build(tmp_path, tmp_path / "b.tar", shard_id=1)
    for n, build in enumerate((first, other)):
        pmcid = ("PMC42" if n == 0 else "PMC71") if identifier_conflict else ("" if n == 0 else "PMC71")
        article = jats(title=f"Study {n}", pmid="123", pmcid=pmcid).replace(
            "<article-meta>", f'<article-meta><article-id pub-id-type="doi">10.1/study{n}</article-id>'
        )
        write_tar(build.tar, {"study.xml": article})
        build.run()
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        for _ in range(2):
            with pytest.raises(ValueError, match="Conflicting citation metadata for PMID 123, PMCID PMC71"):
                merge_shard_databases(db, segment_dir=first.segments)
            assert db.execute("SELECT title,doi FROM papers").fetchall() == [("Study 0", "10.1/study0")]
            assert db.execute("SELECT COUNT(*) FROM files").fetchone() == (1,)
            assert other.db.is_file()


@pytest.mark.parametrize("bridge_shard", [0, 1])
@pytest.mark.parametrize("conflict", [False, True], ids=["matching-doi", "conflicting-doi"])
def test_queued_partial_and_bridge_merge_in_either_order(tmp_path, bridge_shard, conflict):
    def article(title, doi, **identifiers):
        return jats(title=title, **identifiers).replace(
            "<article-meta>", f'<article-meta><article-id pub-id-type="doi">{doi}</article-id>'
        )

    bridge = Build(tmp_path, tmp_path / "one.tar", shard_id=bridge_shard)
    partial = Build(tmp_path, tmp_path / "two.tar", shard_id=1 - bridge_shard)
    write_tar(bridge.tar, {"pmid.xml": article("Original", "10.1/a", pmid="123")})
    write_tar(partial.tar, {"pmc.xml": article("Older", "10.1/b" if conflict else "10.1/a", pmcid="PMC42")})
    link = tmp_path / "three.tar"
    write_tar(link, {"bridge.xml": article("Linked revision", "10.1/a", pmid="123", pmcid="PMC42")})
    bridge.run()
    partial.run()
    bridge.run(tar_paths=[link])

    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        if conflict:
            for _ in range(2):
                with pytest.raises(ValueError, match="Conflicting citation metadata for PMID 123, PMCID PMC42"):
                    merge_shard_databases(db, segment_dir=bridge.segments)
                # Previously published data is untouched and the conflicting
                # shard remains available for adjudication after a retry.
                title = "Linked revision" if bridge_shard == 0 else "Older"
                assert db.execute("SELECT title FROM papers").fetchall() == [(title,)]
            return
        for title in ("Linked revision", "Newer partial"):
            if title == "Newer partial":
                update = tmp_path / "four.tar"
                write_tar(update, {"revised.xml": article(title, "10.1/a", pmcid="PMC42")})
                partial.run(tar_paths=[update])
            for _ in range(2):
                merge_shard_databases(db, delete_after_merge=False, segment_dir=bridge.segments)
                bridge.ingest_merged(db)
                assert db.execute("SELECT title,pmid,pmcid,doi FROM papers").fetchall() == [
                    (title, "123", "PMC42", "10.1/a")
                ]
                assert db.execute("SELECT text FROM chunks").fetchall() == [(title,)]
                assert db.execute("SELECT COUNT(DISTINCT paper_id) FROM files").fetchone() == (1,)
                for table, path in (("papers", bridge.paper_path), ("chunks", bridge.chunk_path)):
                    [(row_id,)] = db.execute(f"SELECT id FROM {table}").fetchall()
                    index = faiss_load(path)
                    assert faiss.vector_to_array(index.id_map).tolist() == [row_id]
                    np.testing.assert_allclose(index.reconstruct(row_id), FakeEmbedder().encode([title])[0], atol=3e-4)


def test_two_queued_dois_cannot_fill_a_linked_papers_missing_doi(tmp_path):
    paired = Build(tmp_path, tmp_path / "paired.tar", shard_id=0)
    queued = Build(tmp_path, tmp_path / "queued.tar", shard_id=1)
    write_tar(paired.tar, {
        "pmid.xml": jats(title="First", pmid="123"),
        "linked.xml": jats(title="Linked", pmid="123", pmcid="PMC42"),
    })
    members = {}
    for n, ids in enumerate(({"pmid": "123"}, {"pmcid": "PMC42"})):
        members[f"{n}.xml"] = jats(title=f"Historical {n}", **ids).replace(
            "<article-meta>", f'<article-meta><article-id pub-id-type="doi">10.1/d{n}</article-id>'
        )
    write_tar(queued.tar, members)
    paired.run()
    queued.run()
    with closing(init_db(tmp_path / "litkit.sqlite3")) as db:
        with pytest.raises(ValueError, match="Conflicting citation metadata for PMID 123, PMCID PMC42"):
            merge_shard_databases(db, segment_dir=paired.segments)
        assert db.execute("SELECT title,doi FROM papers").fetchall() == [("Linked", None)]
        assert queued.db.is_file()
