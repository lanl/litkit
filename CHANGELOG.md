# Changelog

Notable changes to LitKit, in [Keep a Changelog](https://keepachangelog.com) format.
Versions before the open-source release were internal and were not tagged; earlier
internal versions are summarized under 0.3.33.

## [Unreleased]

### Added
- Use `--include-figures` to search JATS figure captions as separate passages with figure labels, page numbers when available and citation links. Set `--max-figure-chars` to change the 4000-character limit. To add captions to previously indexed papers, rebuild from the original archives with `--rebuild --include-figures`. (#82)

### Changed
- The Python distribution is now `chatty-litkit`. The command remains `litkit` and the Python import remains `litkit`.

## [0.6.0] - 2026-12-12

### Added
- Linux x86_64 CPU installations with `uv sync`. (#18)
- Python 3.13 and 3.14. LitKit no longer caps `requires-python` below 3.13. On those Pythons it installs NumPy 2 and the newer FAISS, lxml and PyTorch releases that publish wheels for them; Python 3.12 keeps NumPy 1, FAISS 1.8 and lxml 5. `uv sync` still uses Python 3.12 unless `UV_PYTHON` names another. On those Pythons, the locked wheels need macOS 15 or later on a Mac and glibc 2.28 or later on Linux. (#84)

### Changed
- **Breaking:** the retrieval commands' `not_found` error now exits with status 3 instead of 1, and `index_not_built` with 4 instead of 2, so that each error code exits with the same status in LitKit, chatty and text-fetch. The error codes and the other statuses are unchanged. A script that branches on the old numbers should read `error.code` from the JSON error on stderr instead. (#81)

## [0.5.0] - 2026-12-04

### Added
- Index individual PMID records in PubMed baseline XML gzip files and multi-record tar members. Abstract-only papers are searchable alongside PMC OA full text. (#73)
- `litkit rebuild-from-vectors` restores a searchable workspace from a vector release on CPU, keeping the released vectors for unchanged text and re-embedding only changed or new inputs. `litkit search-vectors` searches a release before the archives are downloaded, fetching matching PMC full text and PubMed abstracts on demand and checking each passage against its recorded hash. (#65)
- `litkit export-vectors` writes FAISS indexes, text hashes, source checksums, model revisions and per-paper attribution. Use `--license` to select licenses. (#65)
- Paper and passage results report publication type and retraction status. Search with repeatable `--type` and `--exclude-type` filters. Builds read types from JATS and PubMed records, and from a text-fetch workspace manifest given with `--publication-manifest`. (#58)
- `litkit build-fts` indexes passage text for exact search. The optional index stays current through updates, rebuilds and shard merges. (#56)
- LitKit indexes JATS bibliographies and links passage-level citation markers to their original references. (#63)
- Each retrieved passage carries an `evidence_handle` derived from the passage's complete stored text. `chunk-context` and `get-paper` check a saved handle and return `stale_handle` (exit 5) when the text changed, with a replacement handle when the passage moved. The Python APIs raise `StaleHandleError`. (#62)
- With `TRANSFORMERS_USE_SAFE_TENSORS=1`, both embedding loaders and pooled workers require local safetensors weights. The pool reports worker startup failures and unexpected exits. (#64)
- `scripts/verify_index.py` checks a workspace's FAISS indexes against its SQLite database without changing anything, and reports duplicate or missing vectors, duplicate chunks and papers that share a DOI. (#68)

### Changed
- On macOS, LitKit pins OpenMP and MKL to one thread before loading FAISS and torch, and sets torch and FAISS to one thread when imported into a running program, including when the shell requests more. In 0.4.0 a thread count set in the environment took precedence. (#53)
- Rebuild an existing workspace to record publication types, licenses and citation links for papers indexed earlier. An exact-search index built by 0.4.0's `build_chunks_fts()` is no longer used; run `litkit build-fts` to replace it, and until then exact search scans the passages. (#56, #58, #63)

### Fixed
- Concurrent SQLite opens wait for a WAL mode switch up to the configured busy timeout. (#52)
- Lexical retrieval skips common words capitalized for emphasis, including ROLE, DOSE and LOW. (#39)
- Reappearing papers retain one current metadata record, set of passages and FAISS vector across writer builds, updates and restarts. (#7)
- A later archive linking a PMID and PMCID consolidates the paper records and their file history. Conflicting identifiers or DOIs are reported for review. (#42)
- A DOI or filename shared by several records returns `ambiguous_identifier` (exit 5) with two candidate `paper:N` handles instead of opening one of them. The Python APIs raise `AmbiguousIdentifierError`. Search results fall back to a numeric paper handle when a file handle would match several records. (#61)

## [0.4.0] - 2026-12-03

### Added
- Papers record `doi`, `year`, `authors` and `journal`, and chunks record their `section`, taken from JATS and PubMed records. Existing databases gain the columns on the next build or update; rebuild to fill them in for papers indexed earlier. Read-only use of older databases still works. (#46)
- Read-only `search-papers`, `search-passages` (hybrid, semantic, or exact token search), `chunk-context` and `get-paper` commands with `--json`, `--limit` and `--max-chars`, and matching Python APIs. Queries also accept `--json`, `--limit` and `--max-chars`. (#46)
- `parse_jats()` now uses a single-pass `lxml` traversal that extracts `<tex-math>` equations from `<inline-formula>` and `<disp-formula>` (keeping small display equations attached to surrounding prose) and optionally linearizes `<table-wrap>` tables with physical page attribution via `--include-tables` / `--max-table-chars` (default off for PMC OA cluster scale). (#45)
- Workspace-level `--stage1-mode {specter2,mpnet,none}` stored in SQLite `workspace_meta` for non-academic/policy corpora, plus automatic small-corpus Stage-1 pass-through when document count is at most `top_papers`. (#45)

### Fixed
- Backfill embeds each missing paper and passage once per pass when index saves are throttled. Reconciliation checks revised vectors before marking them indexed. (#6)
- Removing or replacing chunks in an IVF-PQ index preserves search IDs and scores for the remaining passages.
- Resubmitting a cluster build preserves populated FAISS indexes. A writer rebuild also retires detached shard checkpoints so producers can add new archives afterward.
- Node-local transfers publish the checkpoint, database, segments and completion marker from a recoverable copy on shared storage.
- Completed consumers now mark every saved paper and chunk as indexed when FAISS saves are throttled. Incremental producers embed files recorded by SQLite-only workers and keep revised documents, passages and vectors together after a shard merge.
- Tar builds commit articles in batches. An interrupted producer resumes from the last batch for which it published both paper and chunk segments. Without `--strict-ingest`, an error after which SQLite has rolled back the batch, such as a full disk, now stops the build instead of skipping the article. If a shard interrupted on an older release has unverifiable or missing embeddings, rebuild from the original archives in a fresh workspace. (#13, #3, #4)
- When a revised article's new segments are missing or can't be verified, `--consume-only` removes its old vectors and stops with an error that names `--reconcile-only`. It used to report success while the old vectors answered queries under the new text. Revisions spread over many segments rebuild the HNSW paper index once per run, not once per segment. Once a consumer has indexed everything from a segment directory, producers can continue in a new or emptied one.
- Keyword search now matches Unicode forms such as `ﬁbrosis`, `CD４`, and `marker²` in existing indexes. Applications executing `sqlite_norm_expr()` on their own SQLite connections can call `litkit.retrieval.register_search_normalizer(conn)` once. LitKit handles registration for its own searches. (#20)
- Capped Stage-2 searches keep newly fetched chunks inside the paper shortlist. Sparse-shortlist fallback and explicit global lexical searches can still return other papers. (#25)
- Corpus manifests accept dotted shard names without a tar extension. The CLI reports entries it cannot resolve. (#19)
- Archive scans release processed headers. Parallel parsing keeps a bounded window and continues in order after empty articles. Compressed archives can contain rootless XML members without stopping the build. (#12, #24)
- IVF-PQ training saves a flat chunk index when the corpus has no training text. Builds also recognize untrained indexes created by `--init-indices-only` and persist the training result before updating its marker. (#11)
- `query_terms()`, `find_rare_terms()`, and Stage-2 lexical front-loading now retain 3–4 character all-uppercase acronyms (such as `HIV`, `EGFR`, and `ALL`, plus plurals like `TLRs`) with word-boundary matching that still accepts plural, numbered, and inhibitor forms (`RNAs`, `TLR4`, `ACEi`), prioritize digit/hyphen and long-term matches ahead of acronyms, and normalize SQLite-compatible dashes and subscripts before tokenizing. All-caps prose such as `WHAT IS THE ROLE OF RNA` does not turn ordinary words into acronyms, while all-caps keyword queries such as `EGFR NSCLC` keep theirs. (#9)
- Multi-node consumers merge every producer's shard database. The merge stopped after 10 shards, losing the rows of producers 10 and up while reporting success; a shard that can't be detached now stops the merge with an error. (#1)
- `--consume-only` deletes a segment file only after a saved index covers its vectors, so a job killed between throttled saves can be rerun, also with `vector_resume_consumer.sbatch`, without losing vectors or adding duplicates to the HNSW paper index. (#2)
- A producer's checkpoint advances only after both paper and passage segments for its batch are finalized. It used to count articles whose segments were still pending, which a failed tar-boundary flush deletes. (#3)
- The consumer and `--rebuild` ignore unfinished `*_pending.npz` segments. (#4)
- A successful `--consume-only` run removes the producers' `producer_N.done` markers, and `vector_build_multi.sbatch` and each producer remove old ones when they start, so the next multi-node job waits for its producers and `--rebuild` is no longer blocked. (#5)
- `vector_resume_consumer.sbatch` no longer starts a consumer that waits 10 hours for producers that crashed: it wrote `.shard_NN_complete` files, which the consumer never read. It now takes the job's producer shard count, `sbatch vector_resume_consumer.sbatch num_shards=3`. When producer markers are missing it lists what each of those shards left and stops; confirm them with `confirm=1,2` (or `confirm=all`) and it writes their markers. A `--consume-only` run that times out waiting for producers now exits 1 instead of 0. (#40)
- The batch scripts and the cluster guide remove the writer guard litkit creates, `workspace/sqlite/faiss_writer.guard`, instead of `workspace/.writer_guard`. (#15)
- Removing vectors from a FAISS index before re-adding them (`--update`, backfill, segment ingestion) takes time proportional to the index size instead of index size times IDs removed. Removing 20,000 IDs from 1M vectors took 10.3 s and now takes 0.03 s. (#14)
- Workspaces created before 0.3.34 open again. Every build and update failed on them with `no such column: doc_id`. The upgrade sets each existing paper's `doc_id` to the archive member it was first read from, as a build does, so multi-node builds can find those papers. (#10)
- On macOS, importing litkit sets `KMP_DUPLICATE_LIB_OK=TRUE`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` unless they're already set, and warns when the environment gives torch or faiss more than one thread. torch and faiss-cpu each bundle libomp, and with both loaded a process aborted (`OMP: Error #15`), segfaulted or hung unless scikit-learn had happened to set `KMP_DUPLICATE_LIB_OK`. Child processes inherit the setting, and so does numpy's OpenBLAS when litkit is imported before numpy. (#16)

## [0.3.36] - 2026-11-30

### Added
- Retrieved chunks from text-fetch corpus imports carry the source filename and, for PDF body text,
  the physical page. Rebuild an older index from its original archives to populate these fields.
- Windows x64 CPU builds and queries on Python 3.12, with native locking for writers.
- Open-source release under the MIT license (LANL O5068).
- macOS (Apple Silicon) support in `uv.lock`, so `uv sync` installs on a Mac; `install_mac.sh`.

### Changed
- macOS requires torch ≥ 2.6, which fixes CVE-2025-32434; Linux stays on 2.5.1.
- torch is loaded only when a model is, so `litkit --version`, `--help` and
  argument errors return in about 0.1 s instead of 0.5 s.
- `uv sync` installs the development tools (now a `dev` dependency group), and
  `uv run pytest` runs the new test suite.

### Fixed
- Stage-2 retrieval now includes JATS body paragraphs shorter than 40 characters, even when
  one line is the entire body. Rebuild existing indexes from their source archives to include these passages. (#32)
- References no longer add a second period before a DOI, PMCID or PMID, or after
  a yearless title that already ends in a period. (#23)
- Builds slowed down as the index grew, because every batch scanned the whole FAISS
  index twice to remove IDs. `--rebuild` now skips the scan, and updates scan once.
- `normalize_citations()` no longer reads bracketed prose that merely starts with a
  number ("[3 patients]", "[95% CI 1.3–3.4]", "[2a]") as a citation, which had been
  inventing references and renumbering the real ones. Numeric lists may now also be
  separated by `;` and include ranges ("[1; 2-3]") or location tails ("[1–3†L3-L6]").
  Range expansion is limited to the selected chunks. (#22, #8)

## [0.3.35] - 2025-12-24

### Added
- `--strict-ingest`. By default, an XML member that fails to ingest is now skipped
  and the build continues, instead of being retried on every run.
- Batch scripts stage producer output on node-local SSD (`USE_LOCAL_STAGING`) and
  cancel the whole job when any producer fails.

### Changed
- Multi-node builds: each producer now writes its own SQLite shard database, which
  the consumer merges. Segment files use content-derived IDs, so they stay valid
  after the merge.
- `cli.py` split into `build`, `concurrent`, `config`, `db`, `index`, `llm`,
  `pipeline`, `retrieval`, and `segments` packages; LLM calls go through a
  provider-agnostic `litkit.llm` module.
- The writer guard no longer expires after 24 hours by default, so a long build is
  never evicted while it is still running. Set `LITKIT_WRITER_GUARD_TTL` (in
  seconds) to restore automatic expiry.

### Fixed
- Citations in answers could point to the wrong papers after a context-overflow
  retry dropped chunks.
- `--parse-workers` had no effect; uncompressed tar files are now parsed in parallel.
- macOS: crash at startup with FAISS + MPS, and on `faiss-cpu` builds without
  `faiss.cvar.seed`.

## [0.3.34] - 2025-12-12

### Added
- `doc_id` column on `papers` (PMC ID, then PMID, then a content hash) for
  deduplication across producers.
- Multi-node build options `--embed-producer`, `--consume-only`, and
  `--init-indices-only`, with tar files spread across shards by size.
- Charliecloud container builds (`Dockerfile.lean`, `justfile`) and Slurm batch
  scripts.
- `.nxml` files are ingested alongside `.xml`.

### Fixed
- With several GPUs, a fast-starting worker could take all the work while the others
  sat idle.

## [0.3.33] - 2025-10-27

### Added
- Package layout under `src/litkit`, with the `litkit` command-line entry point.
- Embedding backends: SPECTER2 for papers, SBERT MPNet for chunks, and a
  multi-device embedding pool.
