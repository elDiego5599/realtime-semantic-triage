# Real-Time Semantic Triage

Semantic deduplication and hybrid retrieval for security advisories across heterogeneous feeds.

Security teams receive overlapping vulnerability reports from feeds that write very differently. The National Vulnerability Database (NVD) publishes short, structured paragraphs, while GitHub Security Advisories (GHSA) publish long Markdown write-ups with reproduction details and patch notes. I built this pipeline to strip shared identifiers before embedding, test semantic deduplication against naive baselines, and benchmark temporal retrieval with Qdrant and cross-encoder reranking. The repository today runs the historical backfill, dataset sanitization, Phase 1 deduplication, and the full 7-configuration Phase 2 retrieval ablation on a fixed 3-month snapshot; it does not yet expose a live polling daemon.

## Status

| Area | State | Notes |
|---|---|---|
| Backfill and dataset builder | Implemented | Resumable NVD + reviewed GHSA JSONL backfill, normalization, fail-closed identifier stripping |
| Phase 1 deduplication | Evaluated | `bge-m3` fp16 + `mutual-best` vs `single-link` and `hashing-256` baselines across 3 text modes |
| Phase 2 retrieval + rerank | Evaluated | All 7 configs (`dense`, `bm25`, `hybrid`, `hybrid+cwe`, `m3-sparse`, `m3-hybrid`, `hybrid+rerank`) on Qdrant |
| Software checks | Passing | `766` passed (`uv run --group retrieval pytest`), `703` passed / `3` skipped core-only (`uv run pytest`), `ruff` clean |
| Phase 3 live serving path | Planned | Upsert, decoupled RRF depth, and p50/p95 replay latency benchmark tracked in Issue #24 |

## Verified Results at a Glance

Evaluation scope: offline 3-month snapshot (`2026-08-01` to `2026-10-31`) containing `47,031` sanitized events (`44,231` NVD, `2,800` reviewed GHSA), `2,240` cross-source CVE pairs, `290` GHSA events without a CVE, and a `4.2 h` median GHSA-NVD publication lag.

Denominator rule: Phase 1 holdout metrics cover all `13,882` test-split events; Phase 2 retrieval `R@1`/`R@5`/`R@10`/`MRR` cover the `532` test queries that have a CVE-relevant candidate; graded `nDCG@10` covers the `4,014` test queries that have a graded-relevant candidate.

| Stage / Config | Result | Denominator / Caveat |
|---|---|---|
| Snapshot (`stats.json`) | `47,031` events (`2,240` cross-source CVE pairs, `4.2 h` median lag) | `2026-08-01` to `2026-10-31` NVD + reviewed GHSA |
| Phase 1 (`bge-m3` fp16, `mutual-best`, `truncate:1000`, `t=0.72`) | `0.924` test pairwise F1 (`0.967` P / `0.885` R) | `13,882` test events; vs `0.715` `single-link` (`t=0.81`) |
| Phase 2 default (`hybrid`, `truncate:1000`) | `0.773` R@1, `0.900` R@5, `0.908` R@10, `0.831` MRR, `0.696` nDCG@10 | `532` CVE-exact queries; `4,014` graded queries |
| Phase 2 reranked (`hybrid+rerank`, `bge-reranker-v2-m3`, depth 50) | `0.735` R@1, `0.895` R@5, `0.925` R@10, `0.807` MRR, `0.654` nDCG@10 | +1.7 pp R@10 over `hybrid`, lower R@1/MRR/nDCG@10; kept optional |
| Phase 2 diagnostic (`hybrid+cwe`) | `0.838` R@1, `0.927` R@5, `0.945` R@10, `0.880` MRR, `0.932*` nDCG@10 | *Circularly inflated: CWE filter and graded qrels both use CWE |

See [docs/evaluation.md](docs/evaluation.md) for full methodology, data accounting, negative results, and threats to validity.

## What Runs Today

| Command | Purpose | Primary Output |
|---|---|---|
| `semtriage-backfill` (`semtriage.backfill:cli`) | Fetch NVD and reviewed GHSA records over a UTC date range | Resumable bronze JSONL |
| `semtriage-dataset` (`semtriage.dataset:cli`) | Select latest per-source records, normalize, strip identifiers, fail closed on leaks | `events.jsonl` and `stats.json` |
| `python -m semtriage.baseline` | Sweep thresholds (`hashing` or `bge-m3`, `single-link` or `mutual-best`) | Markdown table, optional `.npz` dense cache |
| `python -m semtriage.holdout` | Temporal `tune`/`test` split by CVE with threshold transfer and test oracle | Markdown table |
| `python -m semtriage.errors` | Inspect direct false edges, false merges, metadata overlap, quantiles, samples | Markdown error report |
| `python -m semtriage.ablation` | Run Qdrant retrieval ablation across dense, sparse, hybrid, CWE, and M3 configs | Markdown table, optional runs JSON |
| `python -m semtriage.sparse_cache` | Encode and save BGE-M3 lexical sparse weights aligned with an event order | Sparse `.npz` cache |
| `python -m semtriage.rerank` | Score top-k saved retrieval runs with `BAAI/bge-reranker-v2-m3` | Reranked runs JSON |

Note: `python -m semtriage.baseline` defaults to `--embedder hashing` and `--rule single-link` for dependency-free smoke checks. Headline Phase 1 numbers use `--embedder bge-m3 --fp16 --rule mutual-best --text-mode truncate --max-chars 1000`.

## Architecture & Stack

The core invariant is the anti-leakage boundary between text representation and evaluation metadata:

```mermaid
flowchart LR
    NVD[NVD CVE 2.0 API] --> Backfill[semtriage-backfill]
    GHSA[GHSA Reviewed API] --> Backfill
    Backfill --> Bronze[Bronze JSONL]
    Bronze --> Builder[semtriage-dataset]
    Builder --> Events[Sanitized events.jsonl]

    Events -->|Sanitized text only| Rep[BGE-M3 Dense + Sparse / BM25]
    Rep --> Dedup[Phase 1 Deduplication]
    Rep --> Qdrant[Qdrant Index]

    Events -->|CVE, CWE, products, published| EvalMeta[Temporal Split & Qrels]
    EvalMeta -->|published_us <= query & id != query| Qdrant
    Qdrant --> Ablation[Phase 2 Retrieval]
    Ablation --> Rerank[bge-reranker-v2-m3]
    Dedup --> Reports[Evaluation Reports]
    Rerank --> Reports
```

Retrieval queries filter Qdrant payloads using integer microsecond timestamps (`published_us <= query`) and exclude the query point ID. `hybrid+cwe` adds a `cwe_ids` match filter only when the query advisory carries CWE labels.

Stack from [pyproject.toml](pyproject.toml):
- Core: Python `>= 3.12`, `uv`, `hatchling`, `httpx`, `numpy`, `pydantic`
- Optional `[embed]`: `flagembedding` (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`)
- Optional `[retrieval]`: `fastembed` (`Qdrant/bm25`), `qdrant-client` (tested against Qdrant `v1.20.2`)
- Checks: `pytest`, `ruff`
- Source-selection rationale: [docs/adr/0001-data-source.md](docs/adr/0001-data-source.md)

## Technical Trade-offs

| Decision | Alternative Rejected | Why I Chose It | Accepted Cost / Limitation |
|---|---|---|---|
| NVD + reviewed GHSA | Including OSV or unreviewed GHSA | Heterogeneous wording (`0.07` difflib median similarity) with free CVE labels; avoids near-copy inflation (`0.94` median similarity in OSV) | Excludes `290` CVE-less GHSA records from CVE-supervised scoring; inherits feed metadata noise |
| Strip IDs, URLs, `aliases`, `related` before embedding | Embedding raw advisories | Prevents trivial string/ID matching and measures semantic transfer | Cannot exploit copied identifiers when they are present in real feeds |
| `mutual-best` linking | `single-link` clustering | Lifts test pairwise F1 from `0.715` to `0.924` (`truncate:1000`) by eliminating transitive chaining | Caps predicted cluster size at `2` and cannot link same-source duplicates |
| `truncate:1000` default | `full` or `lead:1000` | `full` BM25 drops to `0.523` R@1 / `0.609` MRR from long GHSA write-ups; Phase 1 matches `full` (`0.924` vs `0.923`) | May drop details late in long advisories; `lead:1000` loses Phase 1 recall (`0.905`) |
| Pairwise F1 as primary dedup metric | B-cubed alone | Under NVD singleton skew, `bge-m3` single-link at `t=0.75` already gets `0.976` B3 vs `0.975` all-singletons while pairwise F1 exposes the failure at `0.119` | Pairwise recall counts gold pairs even if constrained by clustering assumptions |
| Keep `hybrid` default over `hybrid+rerank` and `m3-hybrid` | Reranking every query or deploying M3 hybrid | `hybrid` beats `m3-hybrid` on R@1 (`0.773` vs `0.746`) and MRR (`0.831` vs `0.815`); `hybrid+rerank` improves R@10 (`0.925`) but lowers R@1 (`0.735`), MRR (`0.807`), and graded nDCG@10 (`0.654`) | Gives up +1.7 pp R@10 available from cross-encoder reranking |
| Label `hybrid+cwe` diagnostic | Reporting `hybrid+cwe` as fair winner | Graded qrels reward CWE+product overlap, so filtering on CWE circularly inflates nDCG@10 to `0.932` | Does not isolate unbiased CWE filtering value without non-CWE relevance labels |
| Latest-version selection per `source_id` | Reconstructing historical as-of-time revisions | Deterministic build with one clean record per advisory | Post-publication edits can appear in text even when `published` is older |

## Benchmarks & Evaluation

### Phase 1: Cross-Source Deduplication (`holdout`, `bge-m3` fp16)

Split by CVE: `32,859` tune events (`31,151` CVEs) and `13,882` test events (`13,350` CVEs).

| Text Mode | Rule | Threshold | Tune Pairwise F1 | Size-Matched Tune F1 | Test Pairwise F1 | Test B3 F1 |
|---|---|---:|---:|---:|---:|---:|
| `truncate:1000` | `single-link` | `0.81` | `0.603` | `0.604` | `0.715` | `0.992` |
| `truncate:1000` | `mutual-best` | `0.72` | `0.933` | `0.944` | `0.924` | `0.997` |
| `full` | `single-link` | `0.81` | `0.607` | `0.603` | `0.722` | `0.992` |
| `full` | `mutual-best` | `0.73` | `0.940` | `0.947` | `0.923` | `0.997` |
| `lead:1000` | `single-link` | `0.81` | `0.499` | `0.539` | `0.590` | `0.989` |
| `lead:1000` | `mutual-best` | `0.71` | `0.901` | `0.901` | `0.905` | `0.997` |

Reference baselines on the full `46,741` single-CVE pool: `all-singletons` gets `0.000` pairwise F1 / `0.975` B3 F1; `hashing-256` (`single-link`, thresholds `0.50` to `0.95`) peaks at `0.001` pairwise F1 (`t=0.95`, `0.901` B3 F1).

### Phase 2: Temporal Retrieval Ablation (`truncate:1000`, Qdrant `v1.20.2`)

Corpus: `46,741` single-CVE events. Queries: `13,882` test events (`532` with a CVE-relevant candidate; `4,014` with a graded-relevant candidate).

| Config | R@1 (`n=532`) | R@5 (`n=532`) | R@10 (`n=532`) | MRR (`n=532`) | nDCG@10 graded (`n=4,014`) |
|---|---:|---:|---:|---:|---:|
| `dense` | `0.729` | `0.891` | `0.904` | `0.803` | `0.716` |
| `bm25` | `0.778` | `0.889` | `0.895` | `0.828` | `0.643` |
| `hybrid` | `0.773` | `0.900` | `0.908` | `0.831` | `0.696` |
| `hybrid+cwe*` | `0.838` | `0.927` | `0.945` | `0.880` | `0.932*` |
| `m3-sparse` | `0.774` | `0.895` | `0.902` | `0.825` | `0.695` |
| `m3-hybrid` | `0.746` | `0.900` | `0.906` | `0.815` | `0.716` |
| `hybrid+rerank` | `0.735` | `0.895` | `0.925` | `0.807` | `0.654` |

`*` Diagnostic config only (CWE filter matches the CWE signal in graded qrels). Measured resource usage on RTX 5070 12 GB + Qdrant `v1.20.2`: `5m29s` wall time (`1.84 GiB` max RSS) for the 6 Qdrant retrieval modes combined, and `44m57s` (`5.14 GiB` max RSS, `5,438 MiB` peak VRAM) to rerank `13,882` queries at depth `50`. On `full` text mode, `bm25` drops to `0.523` R@1 / `0.609` MRR, while `dense` reaches `0.703` R@1 / `0.784` MRR.

## Quickstart

Install core dependencies, or include optional embedding and retrieval groups:

```bash
uv sync
uv sync --group embed --group retrieval
```

Raw bronze advisories, caches, and Qdrant volumes are not committed to the repository. To run against your own snapshot:

```bash
# Optional API credentials for higher backfill rate limits
export NVD_API_KEY=...
export GITHUB_TOKEN=...

# 1. Fetch historical advisories and build sanitized dataset
uv run semtriage-backfill --start 2026-08-01 --end 2026-10-31 --data-dir data/bronze
uv run semtriage-dataset --bronze-dir data/bronze --out-dir data/dataset

# 2. Fast dependency-free wiring smoke check (hashing + single-link)
uv run python -m semtriage.baseline --events data/dataset/events.jsonl

# 3. Phase 1 BGE-M3 deduplication + holdout evaluation
uv run --group embed python -m semtriage.baseline \
  --events data/dataset/events.jsonl \
  --embedder bge-m3 --fp16 --rule mutual-best \
  --text-mode truncate --max-chars 1000 \
  --save-embeddings data/dataset/bge-m3-truncate.npz

uv run python -m semtriage.holdout \
  --events data/dataset/events.jsonl \
  --embeddings data/dataset/bge-m3-truncate.npz

# 4. Phase 2 Qdrant retrieval ablation + cross-encoder rerank + final table
uv run --group embed python -m semtriage.sparse_cache \
  --events data/dataset/events.jsonl \
  --embeddings data/dataset/bge-m3-truncate.npz \
  --fp16 \
  --out data/dataset/bge-m3-sparse-truncate.npz

uv run --group retrieval python -m semtriage.ablation \
  --events data/dataset/events.jsonl \
  --embeddings data/dataset/bge-m3-truncate.npz \
  --sparse-cache data/dataset/bge-m3-sparse-truncate.npz \
  --configs dense,bm25,hybrid,hybrid+cwe,m3-sparse,m3-hybrid \
  --qdrant-url http://127.0.0.1:6333 \
  --save-runs data/dataset/ablation-runs-truncate.json

uv run --group embed python -m semtriage.rerank \
  --events data/dataset/events.jsonl \
  --embeddings data/dataset/bge-m3-truncate.npz \
  --runs data/dataset/ablation-runs-truncate.json \
  --config hybrid --depth 50 \
  --out data/dataset/rerank-runs-truncate.json

uv run --group retrieval python -m semtriage.ablation \
  --events data/dataset/events.jsonl \
  --configs "" \
  --load-runs data/dataset/ablation-runs-truncate.json \
  --load-runs data/dataset/rerank-runs-truncate.json
```

Note: live API results shift over time as advisories are modified or newly reviewed after `2026-10-31`.

## Verification

Software verification checks code invariants and pipeline wiring; it does not establish empirical retrieval quality on unseen data.

```bash
uv run pytest
uv run --group retrieval pytest
uv run ruff check .
uv run ruff format --check .
```

`uv run --group retrieval pytest` passes all `766` unit and integration tests (`uv run pytest` passes `703` with `3` optional retrieval tests skipped), and `ruff check` and `ruff format --check` pass cleanly.
