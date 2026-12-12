# Contributing to LitKit

Thanks for your interest in improving LitKit. Bug reports, questions, and pull
requests are welcome on [GitHub](https://github.com/lanl/litkit/issues).

## Certificate of origin

Contributions are accepted under the project's [MIT license](LICENSE), the same
terms LitKit is distributed under.

Please sign off on your commits, certifying that you wrote the contribution or
otherwise have the right to submit it under that license — the
[Developer Certificate of Origin](https://developercertificate.org). Add `-s`
when you commit:

```sh
git commit -s -m "your message"
```

which appends a `Signed-off-by:` line using the name and email from your
`git config`.

## Credit

On the pull request that brings someone's first contribution, the contributor
or a maintainer adds them to [CONTRIBUTORS.md](CONTRIBUTORS.md). Use one line
per person, in family-name order, such as `- Ada Lovelace (@alovelace)`.
Use `- @alovelace` if only a handle is public or the contributor prefers it.
Use the name the contributor gives on their commits, profile, or pull request.
Contributors can request a correction, a handle-only entry, or removal on a
pull request or issue. Maintainers should honor that preference when reviewing
the check.

The advisory **contributors listed** check reads each PR's commit authors from
GitHub and looks for their handles in the list. For commits GitHub cannot link
to an account, it checks the recorded name against listed names and handles.
It skips bots. If someone is missing, add their entry on the same PR. If the
branch cannot be edited, a maintainer can add the entry immediately after merge.

With an authenticated GitHub CLI, run `python3 ci/contributors.py check --pr 27`
for a PR (substitute its number), or `python3 ci/contributors.py check --all`
to audit the default branch against your local copy of the list. GitHub's PR
endpoint returns up to 250 commits. Check additional commits and
`Co-authored-by` trailers manually when assigning credit.

## Development setup

LitKit uses [uv](https://docs.astral.sh/uv/) and supports Python 3.12 through
3.14 on macOS (Apple Silicon), Linux (aarch64 and x86_64), and Windows x64.
`.python-version` makes `uv sync` use 3.12; set `UV_PYTHON` to work on another.
CI also tests 3.13 on Linux x86_64 and 3.14 on every platform. Install LitKit with the development tools (ruff, black,
mypy, pytest):

```sh
git clone https://github.com/lanl/litkit.git
cd litkit
uv sync
```

The development tools are in the `dev` dependency group, which `uv sync` and
`uv run` install by default. `uv sync --no-dev` leaves them out.

If you change dependencies in `pyproject.toml`, run `uv lock` and commit
`uv.lock` in the same pull request. `uv lock --check` confirms the lock file is
current.

## Checks

Every pull request and push to `main` runs Ruff and Black on each changed
`.py` and `.pyi` file. Both tools check the whole file using `pyproject.toml`.
To run the same checks locally on your committed branch changes:

```sh
uv run python ci/lint_changed.py "$(git merge-base origin/main HEAD)"
```

The four `Tests` jobs (Linux ARM64, Linux x86_64, macOS ARM64 and Windows x64)
each check the lockfile with `uv sync --locked`, lint the changed files, and
run the default suite. All four are required checks for `main`.

## Testing

```sh
uv run pytest
```

runs the default suite: a few seconds, with no GPU, network access, model files
or corpus data. Every test gets a fresh workspace under a temporary directory,
with `LITKIT_*`, `HF_*` and `OPENAI_*` environment variables cleared, so the
suite never touches a real workspace.

CI checks the CLI's error codes against the pinned Chatty agent guide. To run
the same check offline with a local Chatty checkout:

```sh
CHATTY_SUITE_GUIDE=../chatty/docs/agent-skill/SKILL.md uv run pytest tests/test_suite_exit_statuses.py
```

Tests that need more are marked and excluded by default:

| Marker | Needs | Run with |
|---|---|---|
| `slow` | real models | `LITKIT_TEST_HF_HOME=/path/to/hf_cache uv run pytest -m slow` |
| `gpu` | real models and a CUDA or Apple MPS device | `LITKIT_TEST_HF_HOME=/path/to/hf_cache uv run pytest -m gpu` |
| `network` | network access or an API key | none yet |

`LITKIT_TEST_HF_HOME=/path/to/hf_cache uv run pytest -m ""` runs everything. The `slow` tests load SPECTER2 and
`all-mpnet-base-v2` from `LITKIT_TEST_HF_HOME`, a Hugging Face cache that holds
`hub/models--allenai--specter2_base` and
`hub/models--sentence-transformers--all-mpnet-base-v2`, and skip when it isn't
set, as they do where torch isn't installed. Markers are strict: a misspelled
marker is an error.

`tests/conftest.py` has the shared pieces:

- `FakeEmbedder`, with the same `encode()` contract as the real embedders.
  It returns bag-of-words vectors, so texts that share words score higher, and
  a retrieval test can have a known right answer without a model.
- `jats()` and `pubmed_xml()`, which build small article records, and
  `tiny_corpus`, two tars with edge cases (an empty `<article>`, a missing
  abstract, a PubMed record, a non-XML member, the same PMCID in both tars).
- `make_index`, `unit_vectors` and a seeded `rng` for FAISS tests.

`tests/integration/` runs the real CLI in a subprocess with the fake embedders
(`run_litkit_fake.py`): a build of the tiny corpus, `--update`, and a query.
The Windows and Linux x86_64 CI jobs also run `uv run pytest -m slow tests/integration/test_cpu_install.py`.
It builds and queries through the installed CLI with tiny local transformer weights on CPU.

A test for a known, unfixed bug is marked
`@pytest.mark.xfail(strict=True, raises=AssertionError, reason="#N: ...")` with
the issue number. It then fails as soon as the bug is fixed: remove the marker in
the fix's pull request. `raises=AssertionError` keeps an unrelated crash from
counting as the expected failure, so inside such a test, check for anything other
than the bug itself without `assert` (the integration tests' `_ok()` raises
`CliFailed` when the CLI exits nonzero, and `_check()` raises `WrongResult`). A bug fix needs a test that fails
without the fix.

To test a change end to end with real models, build a small index and validate it:

```sh
uv run ./test_build.sh --clean
```

This builds from the tar files listed in `workspace/mac_test.manifest` and then
runs `validate_build.sh` on the result. The tar files aren't part of the
repository: edit the manifest to list absolute paths to a few tar files of
JATS/NXML articles, such as some from the
[PMC Open Access Subset](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/).

If you change multi-node builds, run a multi-node build too
(`vector_build_multi.sbatch`; see [LITKIT_CLUSTER_GUIDE.md](LITKIT_CLUSTER_GUIDE.md)).

## Concurrency

LitKit allows exactly one writer per SQLite database and FAISS index set. In a
multi-node build, each producer (`--embed-producer`) writes its own shard
database and segment files, and a single consumer (`--consume-only --faiss-writer`)
merges them. Don't add code paths in which several processes write to the main
database: SQLite writers on a network filesystem fail with `SQLITE_BUSY` or
corrupt data.

## Changelog

For a change a user would notice, add an entry under `[Unreleased]` in
[CHANGELOG.md](CHANGELOG.md). Use one or two lines that say what changed and what
users need to do differently, if anything. Refactors, internal fixes, and
documentation changes don't need an entry.

## Releasing

To bump the version, update the version string in all of these:

- `pyproject.toml` (`version = "X.Y.Z"`), then run `uv lock` to update `uv.lock`
- `justfile` (`tag := "vX.Y.Z-" ...`)
- the `IMG=` lines in `vector_build_single.sbatch`, `vector_build_multi.sbatch`,
  and `vector_resume_consumer.sbatch`
- the version in `LITKIT_CLUSTER_GUIDE.md` and `LITKIT_MAC_GUIDE.md`

`git grep -n "<old version>"` finds any you missed. Then move the
`[Unreleased]` entries in `CHANGELOG.md` under a new version heading, commit, and
tag the commit `vX.Y.Z`.
