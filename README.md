![LitKit — great horned owl with a gold heartline](docs/assets/litkit-card.svg)

# LitKit

[![PyPI chatty-litkit](https://img.shields.io/pypi/v/chatty-litkit?label=PyPI%20chatty-litkit)](https://pypi.org/project/chatty-litkit/)
[![PyPI chatty-suite](https://img.shields.io/pypi/v/chatty-suite?label=PyPI%20chatty-suite)](https://pypi.org/project/chatty-suite/)

Index scientific papers and other documents, then search for passages you
can cite. LitKit reads JATS XML from [text-fetch](https://github.com/lanl/text-fetch)
or other sources. Use its command line or Python API directly, or search a
named collection through Chatty.

## Install from PyPI

For LitKit alone, run these commands in a fresh Python 3.12+ virtual environment.
The [distribution](https://pypi.org/project/chatty-litkit/) is `chatty-litkit`.
Use `litkit` at the terminal and `import litkit` in Python.

```sh
python -m pip install chatty-litkit
litkit --version
```

To get `litkit`, `text-fetch` and `chatty` together, run
`python -m pip install chatty-suite` instead. On Linux, pip may download CUDA
libraries. The [managed suite installer](https://github.com/lanl/chatty#installation)
includes a private Python and CPU builds. Try the
[offline example](https://lanl.github.io/chatty/laptop-quickstart/) with the
suite or [build your own index](#build-index) with LitKit.

## For AI agents

For a named collection, run `chatty skill` in a suite installation. If you
already have a LitKit workspace, search it directly without a chat model.
Replace `./workspace` with the directory containing your index.

```sh
litkit search-passages "hotplates" --mode exact --workspace ./workspace --max-chars 2000 --json
```

Give `litkit chunk-context` the result’s `evidence_handle` and `ord` to
read the surrounding passages before quoting. See [progressive retrieval](#progressive-retrieval)
for identifiers, error codes and the equivalent Python calls.

## Key Features

- **Two-stage retrieval** — SPECTER2 for paper-level search, SBERT for passage-level search
- **Streaming tar ingestion** — process tar archives without extraction
- **Resumable builds** — checkpoint-based recovery from interruption
- **Multi-node support** — producer/consumer architecture for HPC clusters
- **Air-gapped operation** — works offline with cached HuggingFace models
- **Token-budgeted prompts** — automatic context trimming for LLM limits

## How It Works

LitKit uses a **two-stage retrieval** approach:

1. **Stage 1 (Papers):** SPECTER2 embeddings index titles and abstracts for fast paper-level similarity search
2. **Stage 2 (Chunks):** SBERT embeddings index body text chunks for passage-level retrieval
3. **LLM Synthesis:** Top chunks are passed to an LLM which generates an answer with citations

## Platform Guides

| Platform | Guide | Description |
|----------|-------|-------------|
| **HPC Cluster** | [LITKIT_CLUSTER_GUIDE.md](LITKIT_CLUSTER_GUIDE.md) | HPC deployment with Charliecloud, multi-node builds, GPU passthrough |
| **macOS** | [LITKIT_MAC_GUIDE.md](LITKIT_MAC_GUIDE.md) | Local development on MacBook (Apple Silicon or Intel) |

## Quick Start

### Prerequisites

With a [PyPI installation](#install-from-pypi), keep your virtual environment
active and skip to [Build Index](#build-index). The following setup is for a
source checkout.

- **Python 3.12 or later.** `uv sync` and `uv run` use Python 3.12, which the HPC
  container also uses, because the checkout's `.python-version` says so. To use
  3.13 or 3.14, set `UV_PYTHON=3.14` (or 3.13) in the shell before running them:
  a `--python` flag on one command is undone by the next `uv run` without it.
  On those Pythons LitKit installs NumPy 2 and newer FAISS, lxml and PyTorch
  releases, because the versions locked for 3.12 publish no wheels for 3.13 or
  later. Those wheels need macOS 15 or later on a Mac (for FAISS) and glibc 2.28
  or later on Linux (for PyTorch on x86_64). `pip install` ignores `.python-version` and uses the Python
  it runs on.
- **uv** package manager

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Install

```bash
git clone https://github.com/lanl/litkit.git
cd litkit
uv sync
```

On Linux x86_64, `uv sync` installs the CPU build of PyTorch from the official
PyTorch wheel index. Run `uv run litkit` to use that environment.

On Windows x64, run the same install commands in PowerShell, and use
`uv run litkit` to invoke the CPU build in the project environment. When you pipe
query output to another program, read it as UTF-8 unless you set `PYTHONIOENCODING`.

### Build Index

LitKit reads embedding models from a local cache. Choose a writable workspace
and a cache in the same shell you'll use for the build and query. In a new
terminal, set these paths again. From a source checkout, prefix the `python`
and `litkit` commands below with `uv run`.

**Linux or macOS**

```bash
export LITKIT_WORKSPACE="$PWD/workspace"
export HF_HOME="$HOME/.cache/chatty-suite/hf_cache"
```

**Windows PowerShell**

```powershell
$env:LITKIT_WORKSPACE = Join-Path $PWD 'workspace'
$env:HF_HOME = Join-Path $HOME '.cache\chatty-suite\hf_cache'
```

**All platforms**

Before the first build, download SPECTER2 and all-MPNet-base-v2 from
Hugging Face (about 880 MB). Skip this step if both models are already
in the cache. With Chatty Suite, you can run `chatty models --download`
in place of these two commands.

```sh
python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('allenai/specter2_base'); AutoModel.from_pretrained('allenai/specter2_base')"
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-mpnet-base-v2')"
```

Put tar archives containing JATS XML in a folder called `tar_shards` in
the current directory. For a small collection, build flat indexes.

```sh
litkit --build-only --faiss-writer --tar-dir ./tar_shards --papers-index flat --chunks-index flat
```

### Query

Retrieve passages from the index without sending them to a chat model.

```bash
litkit --no-llm "What mechanisms are described in these papers?"
```

## ⚠️ Important: Data Preparation

**LitKit does not deduplicate papers.** Each XML file in your tar archives is treated as a unique document.

- **Your responsibility:** Ensure tar files do not contain duplicate XML files
- **If duplicates exist:** The same paper will be indexed multiple times
- **Recommended:** Use uncompressed `.tar` files (not `.tar.gz`) for parallel processing

## CLI Reference

### Build Options

| Option | Description |
|--------|-------------|
| `--build-only` | Build indices without running a query |
| `--faiss-writer` | Enable FAISS index writes (required for builds) |
| `--rebuild` | Wipe and rebuild from scratch |
| `--update` | Append new files only |
| `--tar-dir DIR` | Directory containing tar shards |
| `--tar-manifest FILE` | File listing tar paths (one per line) |
| `--include-figures` | Index each JATS figure caption as a separate passage (off by default) |
| `--max-figure-chars N` | Limit each figure passage to N characters, including the label (default 4000) |

To add captions to previously indexed papers, rerun your build with
`--rebuild --include-figures` and the full set of source archives. This
replaces the existing index. An `--update` skips papers already indexed.

Caption passages use the figure label as their section (or `Figure` if
unlabeled) and keep the physical page when available. LitKit reads the JATS
caption text, including citations. It does not read images or supplementary
files. You can also set `LITKIT_INCLUDE_FIGURES=1` and `LITKIT_MAX_FIGURE_CHARS`.

### Query Options

| Option | Description |
|--------|-------------|
| `--llm-model MODEL` | LLM model name (default: `gpt-oss:20b`) |
| `--top-papers N` | Stage 1 shortlist size (default: 500) |
| `--top-chunks N` | Chunks for LLM context (default: 30) |
| `--no-llm` | Retrieval only, skip LLM call |
| `--per-paper-cap N` | Max chunks per paper in context (default: 3) |
| `--json` | Print retrieved passages as JSON (implies `--no-llm`) |
| `--limit N` | Passages to return (overrides `--top-chunks`) |
| `--max-chars N` | Cap on total passage text returned |

### Progressive Retrieval

Use the Chatty CLI and its installed guide (`chatty skill`) for a suite-managed named corpus. The LitKit commands below open a workspace directly. Python applications can call the same retrieval engine in process. Each takes `--json` (errors go to
stderr as JSON with a `code` such as `not_found` or `index_not_built`), `--max-chars`
and `--workspace`; see `litkit <command> --help`. Branch on `error.code`. The [suite exit statuses](https://github.com/lanl/chatty/blob/main/docs/agent-skill/SKILL.md#suite-exit-statuses) cover Chatty, text-fetch and LitKit.

| Command | Description |
|--------|-------------|
| `litkit search-papers [QUERY]` | Rank papers, or list them by metadata (repeatable `--type` and `--exclude-type`, `--year-from`, `--year-to`, `--author`, `--journal`, `--doi`, `--pmcid`, `--pmid`) |
| `litkit search-passages QUERY` | `--mode hybrid` (default), `semantic`, or `exact` token search (`G12C`, `SHP-2`, `k_off`); `--section Methods` |
| `litkit chunk-context PAPER ORD` | Chunks `ORD - window .. ORD + window` of one paper (`--window`, default 2) |
| `litkit get-paper PAPER` | Metadata, abstract and ordered chunks (`--section`, `--no-include-tables`) |

`PAPER` is a paper ID, PMCID, PMID, DOI, source path, or a citation handle such as
`pmcid:PMC1234567#chunk:14`. `search-passages --mode exact` can use an optional FTS5 index. Run `litkit build-fts --workspace DIR` once
to create it. Allow extra disk space for the postings. Ingest, rebuild and shard
merge maintain the index as they write passages. A custom SQLite writer can call
`litkit.retrieval.register_search_normalizer(conn)` before changing chunks.
Without FTS5, exact mode scans the passages. Lexical paper search scans paper
metadata. Hybrid search matches exact tokens within the Stage 1 shortlist.
A DOI or a filename shared by multiple records returns `ambiguous_identifier` with two candidate `paper:N` handles. Use the exact handle from search results, or inspect the candidates to choose a record.
Save a passage’s `evidence_handle` to check its full source text on later reads. Its `evidence:v1:` prefix prevents legacy readers from silently opening an unchecked location. It combines the paper, ordinal and a 96-bit prefix of SHA-256. After a content change, `chunk-context` and `get-paper` return `stale_handle` (exit 5). If the original text moved to exactly one other ordinal in the paper, the error includes a replacement handle. The Python APIs raise `StaleHandleError`. A numeric paper ID also carries a fingerprint of its document metadata so a reassigned row cannot silently change sources. Existing location handles still refer to the current index.
Paper and passage results include the raw JATS `article_type`, normalized `types`
and a `retracted` flag. A retraction notice has type `retraction`; the affected
paper carries the flag. For archives from a text-fetch workspace, pass
`--publication-manifest /path/to/.text-fetch/workspace.json` during ingest to
include source publication types by exact archive member path. After a text-fetch
metadata refresh, rerun the update with the same archive and manifest to refresh
its publication status while reusing the existing embeddings. Rebuild existing
workspaces to populate these fields for previously indexed papers.
The same operations are available in Python as `litkit.retrieval.search_papers`,
`search_passages`, `get_chunk_context` and `get_paper`.

### Performance Options

| Option | Description |
|--------|-------------|
| `--embed-devices SPEC` | Device selection: `auto`, `cpu`, `mps`, `cuda:0,cuda:1` |
| `--paper-embed-bs N` | Paper embedding batch size (default: 16) |
| `--chunk-embed-bs N` | Chunk embedding batch size (default: 64) |
| `--parse-workers N` | Parallel XML parsing threads (default: 8) |

### Other Options

| Option | Description |
|--------|-------------|
| `--quiet` | Suppress progress output |
| `-y, --yes` | Skip confirmation prompts |
| `--offline` | Force HuggingFace offline mode |
| `--version` | Print version and exit |

For the complete list, run `litkit --help`.

## Checking an Index

`scripts/verify_index.py` checks a workspace's FAISS indexes against its SQLite database without changing anything. It reports:

- vectors whose ID appears more than once;
- vectors without a database row, and rows marked as indexed without a vector;
- chunks that share a paper and ordinal, and chunks whose paper is missing;
- papers that share a DOI;
- obsolete vectors not yet removed.

It needs only `numpy` and `faiss`, so it runs in LitKit's environment or in any environment with those two packages. On a machine without a LitKit checkout, download the script by itself:

```bash
curl -fsSLO https://raw.githubusercontent.com/lanl/litkit/main/scripts/verify_index.py
```

Then point it at a workspace (the directory that contains `sqlite/` and `indices/`):

```bash
python verify_index.py /path/to/workspace                 # summary
python verify_index.py /path/to/workspace --json > report.json   # every count, with examples
python verify_index.py /path/to/workspace --skip-chunks   # papers only: fast, little memory
```

`--db`, `--papers-index` and `--chunks-index` give the files' paths when they are not in the usual layout. Pause index builders before comparing SQLite with the two FAISS files so all three describe the same build. The exit status is 0 when no problem is found, 1 when problems are found and 2 when the workspace cannot be checked.

For a database using SQLite's write-ahead log (WAL), the checker copies the database and its WAL into the system temporary directory and reads committed changes there. Allow temporary disk space for those files. For an inactive, fully checkpointed database, `--immutable` reads it directly without locking or making a copy. If a nonempty WAL or a rollback journal with a live header remains, use the default check. If SQLite needs to recover an interrupted write, recover a separate writable copy and check that copy.

For a large index, such as one built from all of PMC OA, run it on a compute or interactive node: it reads every chunk ID and loads the chunk index, which needs several gigabytes of memory and can take some minutes.

## Environment Variables

| Variable | Description |
|----------|-------------|
| `LITKIT_WORKSPACE` | Output directory for indices and database |
| `LITKIT_TAR_DIR` | Default tar shard directory |
| `HF_HOME` | HuggingFace model cache location |
| `HF_HUB_OFFLINE=1` | Force offline mode |
| `TRANSFORMERS_USE_SAFE_TENSORS=1` | Require local safetensors weights in both paper and passage embedding loaders, including pooled workers |
| `LITKIT_QUIET=1` | Suppress output (like `--quiet`) |
| `LITKIT_DEBUG=1` | Enable verbose debugging |

## Documentation

- [Chatty Suite documentation](https://lanl.github.io/chatty/)
- **Platform Guides:** See [LITKIT_CLUSTER_GUIDE.md](LITKIT_CLUSTER_GUIDE.md) and [LITKIT_MAC_GUIDE.md](LITKIT_MAC_GUIDE.md)
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and the [contributor list](CONTRIBUTORS.md). Release notes are in [CHANGELOG.md](CHANGELOG.md).

### Generating PDF Documentation

```bash
# Install prerequisites (macOS)
brew install pandoc
brew install --cask basictex

# Generate combined PDF
pandoc README.md LITKIT_MAC_GUIDE.md LITKIT_CLUSTER_GUIDE.md \
  --pdf-engine=xelatex \
  --toc --number-sections \
  -V geometry:margin=1in \
  -o litkit_documentation.pdf
```

## License

LitKit is released under the MIT License; see [LICENSE](LICENSE).

© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos
National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S.
Department of Energy/National Nuclear Security Administration. All rights in the program are
reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear
Security Administration. The Government is granted for itself and others acting on its behalf a
nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare
derivative works, distribute copies to the public, perform publicly and display publicly, and to permit
others to do so.

LANL software release O5068.

## Vector releases

`litkit export-vectors RELEASE --workspace WORKSPACE` writes the FAISS files,
a SQLite mapping from vector IDs to documents and hashed passages, source
checksums and build settings in `manifest.json`, and paper citations and
licenses in `attribution.jsonl`. The release omits abstracts and passage text.
Pass `--license CC-BY-4.0` to include papers with that license. Repeat the
option for more licenses. Articles without a license have the label `unknown`.

New builds record each archive's SHA-256, chunk, table and figure settings, LitKit
version and model snapshot revisions. For a legacy workspace, supply a JSON
file with `--settings` and make its source archives available. The file uses
the fields below. Substitute the actual model revisions and build options.

```json
{"litkit_version":"0.4.0","chunk_target_chars":1200,"chunk_min_chars":300,
 "chunk_overlap":200,"include_tables":false,"max_table_chars":4000,
 "paper_model":{"name":"allenai/specter2_base","revision":"PAPER_COMMIT"},
 "chunk_model":{"name":"sentence-transformers/all-mpnet-base-v2","revision":"CHUNK_COMMIT"}}
```

Releases without `include_figures` and `max_figure_chars` default to skipping figures.
If archives used different settings, put shared fields in a `defaults` object
and archive-specific fields in a `sources` object keyed by relative archive
name. For example, `{"sources":{"old.tar":{"chunk_overlap":100}}}` fills that
archive's missing overlap setting. Supply all unrecorded fields for legacy
archives. Recorded settings must agree with the values supplied for that archive.
Use `--source-root DIR` when the legacy archives have moved.

Restore the normal searchable workspace on CPU with
`litkit rebuild-from-vectors RELEASE --sources ARCHIVE_DIR --workspace NEW_WORKSPACE`.
Use the relative archive names in the manifest. The JSON report lists changed,
new and missing sources, papers and chunk IDs. Matching text retains its
original vector. When all rows match, the FAISS files are copied unchanged
and no embedding model is loaded. Re-embedding changed or new inputs uses the
recorded model snapshots in the Hugging Face cache (`--hf-home`).

To retrieve passages before downloading the bulk archives, run
`litkit search-vectors RELEASE "query" --mode semantic --limit 10 --cache DIR`.
LitKit searches the chunk index and checks each requested passage against its
recorded text hash. It can recover an abstract from PubMed and body passages
from Europe PMC for the same paper. Each hit includes the license and
publication status of its source XML. Its `source_identifier` gives the PMCID
or PMID used for the request, or `null` for an older cache with unknown origin.
The JSON output includes identifiers and titles for unavailable or changed passages.
Hybrid mode reranks the fetched candidates using lexical and semantic ranks.
Queries require the recorded chunk embedding model. Subsequent queries reuse
the cached XML. Pass the same `--cache DIR` to a rebuild to recover verified
articles that are missing from the bulk sources.

### Building a combined PubMed and PMC corpus

Put the NLM annual PubMed baseline files (`pubmed*.xml.gz`) and PMC OA JATS tar
archives in the directory passed to `--tar-dir`, or list them in a tar
manifest. LitKit streams each PubMed citation using its own PMID. Papers with
an abstract and no PMCID are indexed and searchable. If a PMC article has the
same PMID, the index retains the full text and its body passages whichever
source is processed first. Many PubMed citations have no abstract from NLM.

Use an unfiltered vector export to retain every indexed abstract. PubMed
records often have no machine-readable license, so an export restricted to
named Creative Commons licenses omits them. A receiver can restore from the
same files or fetch matching abstracts by PMID during on-demand search.
The baseline reader stops if it encounters a daily-update `DeleteCitation`
notice. Deletion synchronization is separate from a fresh annual-baseline build.
