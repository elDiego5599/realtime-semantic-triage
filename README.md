# Real-Time Semantic Triage

Semantic deduplication and hybrid retrieval for security advisories across heterogeneous feeds.

Security teams receive overlapping vulnerability reports from feeds that write very differently. The National Vulnerability Database (NVD) publishes short, structured paragraphs, while GitHub Security Advisories (GHSA) publish long Markdown write-ups with reproduction details and patch notes. I built this pipeline to strip shared identifiers before embedding, test semantic deduplication against naive baselines, benchmark temporal retrieval with Qdrant and cross-encoder reranking, serve causal streaming triage over FastAPI, and generate citation-verified local diagnoses with Ollama. The repository today runs the historical backfill, dataset sanitization, Phase 1 deduplication, the 7-configuration Phase 2 retrieval ablation, the Phase 3 serving layer (deterministic Qdrant upsert/query, causal streaming dedup, replay latency benchmark, FastAPI service, and incremental bronze-to-Qdrant poller), and the Phase 4 local LLM diagnosis path (`POST /diagnose` and deterministic `semtriage.diagnose_eval`).

## Live Example (Input -> Output)

Real `POST /diagnose` capture from the `532`-event GPU evaluation (`hybrid` retrieval with `BAAI/bge-m3` fp16 + `Qdrant/bm25` over `46,741` events, plus local Ollama `qwen3:8b`). `cve_ids` are carried only as evaluation metadata (stripped from text before embedding), and returned citations are fail-closed against retrieved hit IDs.

**Request (`ghsa:GHSA-6wfj-92cw-88vg`):**

```json
{
  "event": {
    "event_id": "ghsa:GHSA-6wfj-92cw-88vg",
    "source": "ghsa",
    "source_id": "GHSA-6wfj-92cw-88vg",
    "published": "2026-10-14T15:32:27Z",
    "modified": "2026-10-27T16:09:36Z",
    "text": "git-diff: OS command injection vulnerability via crafted strings to the gitDiff API\n\ngit-diff before 2.0.7 contains an OS command injection vulnerability that allows attackers to execute shell commands by supplying crafted strings to the gitDiff API. Attackers who control a diffed document string can embed $(cmd) or backtick substitutions that shelljs.exec evaluates, running commands with Node.js process privileges.",
    "cve_ids": [
      "CVE-2026-110634"
    ],
    "cwe_ids": [
      "CWE-78"
    ],
    "ecosystems": [
      "npm"
    ],
    "packages": [
      "git-diff"
    ],
    "products": [
      "git-diff"
    ],
    "cna": null,
    "severity": "CRITICAL"
  },
  "config": "hybrid",
  "limit": 10
}
```

**Response (`hits` trimmed to top 2 of 10 returned candidates for readability):**

```json
{
  "event_id": "ghsa:GHSA-6wfj-92cw-88vg",
  "hits": [
    {
      "event_id": "nvd:CVE-2026-110634",
      "score": 1.0,
      "text": "git-diff before 2.0.7 contains an OS command injection vulnerability that allows attackers to execute shell commands by supplying crafted strings to the gitDiff API. Attackers who control a diffed document string can embed $(cmd) or backtick substitutions that shelljs.exec evaluates, running commands with Node.js process privileges."
    },
    {
      "event_id": "nvd:CVE-2026-110640",
      "score": 0.45833334,
      "text": "Whisper-node through 1.1.1 contains an OS command injection vulnerability that allows attackers to execute commands by supplying crafted filePath or whisperOptions.language values to whisper(). Attackers can inject shell metacharacters or $() substitution into the command string built by createCppCommand() and run via shelljs exec() to execute commands with Node.js process privileges."
    }
  ],
  "diagnosis": {
    "summary": "git-diff before 2.0.7 has an OS command injection vulnerability via crafted strings to the gitDiff API.",
    "likely_cause": "The gitDiff API does not properly sanitize input strings, allowing attackers to inject shell commands via $(cmd) or backtick substitutions.",
    "severity": "HIGH",
    "recommended_actions": [
      "Upgrade git-diff to version 2.0.7 or later.",
      "Validate and sanitize all user-provided inputs to the gitDiff API."
    ],
    "confidence": "high",
    "citations": [
      "nvd:CVE-2026-110634"
    ]
  },
  "degraded": false,
  "reason": null,
  "model": "qwen3:8b",
  "timings": {
    "retrieve_ms": 56.530048,
    "diagnose_ms": 1474.6717200014245,
    "total_ms": 1531.2017680014246
  }
}
```

## Status

| Area | State | Notes |
|---|---|---|
| Backfill and dataset builder | Implemented | Resumable NVD + reviewed GHSA JSONL backfill, normalization, fail-closed identifier stripping |
| Phase 1 deduplication | Evaluated | `bge-m3` fp16 + `mutual-best` vs `single-link` and `hashing-256` baselines across 3 text modes |
| Phase 2 retrieval + rerank | Evaluated | All 7 configs (`dense`, `bm25`, `hybrid`, `hybrid+cwe`, `m3-sparse`, `m3-hybrid`, `hybrid+rerank`) on Qdrant |
| Phase 3 live serving path | Implemented & evaluated | Deterministic UUIDv5 Qdrant serving (`semtriage.serve`), causal streaming dedup (`0.909` test pairwise F1), GPU replay latency benchmark (`49.1 ms` p50 `hybrid`), FastAPI service (`semtriage-api`), incremental poller (`semtriage-poller`) |
| Software checks | Passing | `854` passed (`uv run --group serve pytest`), `835` passed / `2` skipped (`uv run --isolated --group retrieval pytest`), `739` passed / `17` skipped core-only (`uv run --isolated pytest`), `ruff` clean |
| Phase 4 local LLM diagnosis | Implemented & evaluated | Local Ollama `qwen3:8b` diagnosis (`semtriage.diagnose`), read-only `POST /diagnose`, deterministic `semtriage.diagnose_eval` (`100.0%` schema valid, `483/483` (`100.0%`) CVE-overlap grounding, `1.58 s` / `1.81 s` warm p50, `8.98 GiB` peak VRAM) |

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
| Phase 3 causal dedup (`greedy unclaimed-once`, `bge-m3` fp16, `t=0.72`) | `0.909` test pairwise F1 (`0.935` P / `0.885` R, `0.997` B3 F1) | `13,882` test events (`-0.015` vs offline `mutual-best`); `0.880` on full `46,741` stream |
| Phase 3 replay latency (`hybrid`, default) | `49.1 ms` p50 / `67.3 ms` p95 (`2,316 MiB` peak VRAM) | RTX 5070 12 GB, `32,859` seed events, `200` replayed, `5` warmup, `upsert=True`; offline replay baseline, not a production SLA |
| Phase 3 replay latency (`hybrid+rerank`, depth 50) | `434.8 ms` p50 / `614.8 ms` p95 (`5,253 MiB` peak VRAM) | `rerank` adds `392.9 ms` p50 / `566.1 ms` p95 (~8.8x slower total p50) |
| Phase 4 local diagnosis (`hybrid` + Ollama `qwen3:8b`) | `100.0%` schema valid (`200/200`), `0.5%` degraded (`1/200`), `1.58 s` warm p50 / `2.01 s` p95 (`9,173 MiB` peak VRAM) | `200` chronological test events, RTX 5070 12 GB, `52.0 ms` retrieval-only p50, `0/0` CVE-sharing grounding pairs in slice |
| Phase 4 CVE-overlap grounding (`hybrid` + Ollama `qwen3:8b`) | `100.0%` schema valid (`532/532`), `0.0%` degraded, `483/483` (`100.0%`) grounding CVE share, `1.81 s` warm p50 / `2.20 s` p95 (`9,193 MiB` peak VRAM) | All `532` test events with a causal prior CVE-sharing candidate (`483/532` = `90.8%` surfaced in top-10) |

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
| `python -m semtriage.replay` (`dedup` / `latency`) | Evaluate causal streaming dedup and benchmark chronological Qdrant replay p50/p95 stage latencies | Markdown table |
| `semtriage-api` (`semtriage.api:cli`) | FastAPI HTTP triage and diagnosis service (`GET /healthz`, API-key authenticated `POST /triage` and read-only `POST /diagnose` with fail-closed citations) | JSON triage hits, diagnosis, and stage timings |
| `semtriage-poller` (`semtriage.poller:cli`) | Incremental NVD + reviewed GHSA poller into bronze JSONL and Qdrant (`--once` or loop) | Updated bronze, Qdrant index, and watermark JSON |
| `python -m semtriage.diagnose_eval` | Evaluate local Ollama diagnosis (`qwen3:8b`) over chronological test events with optional `/triage` check | Markdown evaluation report |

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

    NVD --> Poller[semtriage-poller]
    GHSA --> Poller
    Poller --> Bronze
    Poller -->|UUIDv5 upsert / delete| Qdrant
    API["semtriage-api (FastAPI)"] -->|semtriage.serve| Qdrant
    API -->|POST /diagnose| Ollama["Ollama (qwen3:8b)"]
```

Retrieval queries filter Qdrant payloads using integer microsecond timestamps (`published_us <= query`) and exclude the query point ID. `hybrid+cwe` adds a `cwe_ids` match filter only when the query advisory carries CWE labels.

Stack from [pyproject.toml](pyproject.toml):
- Core: Python `>= 3.12`, `uv`, `hatchling`, `httpx`, `numpy`, `pydantic`
- Optional `[embed]`: `flagembedding` (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`)
- Optional `[retrieval]`: `fastembed` (`Qdrant/bm25`), `qdrant-client` (tested against Qdrant `v1.20.2`)
- Optional `[serve]`: `fastapi`, `uvicorn` (includes `[retrieval]`)
- Local LLM (Phase 4): Ollama (`127.0.0.1:11434`, tested with `qwen3:8b`, pure `httpx` client)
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
| Keep `hybrid` default over `hybrid+rerank` and `m3-hybrid` | Reranking every query or deploying M3 hybrid | `hybrid` beats `m3-hybrid` on R@1 (`0.773` vs `0.746`) and MRR (`0.831` vs `0.815`); `hybrid+rerank` adds +1.7 pp R@10 (`0.925`) but lowers R@1 (`0.735`), MRR (`0.807`), and graded nDCG@10 (`0.654`) at ~8.8x higher p50 latency (`434.8 ms` vs `49.1 ms`) and `5.13 GiB` vs `2.26 GiB` VRAM | Gives up +1.7 pp R@10 available from cross-encoder reranking |
| Label `hybrid+cwe` diagnostic | Reporting `hybrid+cwe` as fair winner | Graded qrels reward CWE+product overlap, so filtering on CWE circularly inflates nDCG@10 to `0.932` | Does not isolate unbiased CWE filtering value without non-CWE relevance labels |
| Latest-version selection per `source_id` | Reconstructing historical as-of-time revisions | Deterministic build with one clean record per advisory | Post-publication edits can appear in text even when `published` is older |
| Causal `greedy unclaimed-once` | Offline `mutual-best` | Single-pass online linking without future lookahead reaches `0.909` vs `0.924` test pairwise F1 (`-0.015`) | Cannot revise earlier match choices as later events arrive |
| Incremental poller + FastAPI | Kafka / message broker | Simple local operations with append-only bronze JSONL, atomic watermark JSON, and deterministic UUIDv5 Qdrant upserts/deletes | Single-node throughput ceiling |
| Read-only `POST /diagnose` via local Ollama with fail-closed citations | External LLM API or allowing upsert/rerank inside `/diagnose` | Avoids per-token API fees, fits inside `8.96 GiB` combined VRAM co-residency, releases service lock before LLM calls, and rejects ungrounded or out-of-range citations | Requires local GPU hardware/power (`32.9 s` cold start, `1.58 s` warm p50) |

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

### Phase 3: Causal Streaming Dedup and Live Replay Latency

Causal streaming dedup (`greedy unclaimed-once`, `bge-m3` fp16, `truncate:1000`, `t=0.72` transferred from `tune`) achieves `0.909` pairwise F1 (`0.935` P / `0.885` R, `0.997` B3 F1) on the `13,882` test events (`-0.015` vs offline `mutual-best` `0.924`) and `0.880` pairwise F1 (`0.874` P / `0.885` R, `0.994` B3 F1) across the full `46,741` chronological stream.

Replay stage latency measured on RTX 5070 12 GB (`sm_120`, PyTorch `2.15.0+cu132`, CUDA `13.2`, Qdrant `v1.20.2`, `BAAI/bge-m3` fp16, `truncate:1000`, `32,859` seed events, `200` chronological test events, `5` warmup calls, `upsert=True`; offline replay baseline, not a production SLA):

| Stage | `hybrid` p50 (ms) | `hybrid` p95 (ms) | `hybrid+rerank` p50 (ms) | `hybrid+rerank` p95 (ms) |
|---|---:|---:|---:|---:|
| `encode` | `20.172` | `21.749` | `19.364` | `21.498` |
| `retrieve` | `11.924` | `33.053` | `7.110` | `21.340` |
| `rerank` | `0.000` | `0.000` | `392.949` | `566.103` |
| `upsert` | `9.069` | `18.764` | `10.439` | `14.949` |
| `total` | `49.139` | `67.287` | `434.779` | `614.824` |

Resource usage across the `200`-event replay: `hybrid` finished in `45.57s` (`4.93 GiB` max RSS, `2,316 MiB` peak VRAM), while `hybrid+rerank` (`bge-reranker-v2-m3` fp16, depth `50`) took `2m04.24s` (`6.92 GiB` max RSS, `5,253 MiB` peak VRAM).

### Phase 4: Local LLM Diagnosis (Ollama `qwen3:8b`)

Evaluated `semtriage.diagnose_eval` (`hybrid`, `BAAI/bge-m3` fp16, `Qdrant/bm25`, `truncate:1000`) against a temporary `46,741`-event Qdrant `v1.20.2` collection (`IndexMeta` + stored `text`) and local Ollama `qwen3:8b` (`think=False`, `temperature=0`, `num_ctx=8192`, `num_predict=512`, `timeout=60s`) on RTX 5070 12 GB across two deterministic `test`-split slices: the first `200` chronological events (`--triage-check 20`) and all `532` `test` events that have a causal prior CVE-sharing candidate (`--cve-overlap-only`).

| Metric | Chronological Prefix (`N=200`) | CVE-Overlap Slice (`N=532`) | Notes |
|---|---:|---:|---|
| Events / Ollama calls | `200` / `200` | `532` / `532` | `0` (`0.0%`) `no_hits` in both runs |
| JSON/schema valid | `200` (`100.0%`) | `532` (`100.0%`) | Strict Pydantic schema + `<think>`/fence stripping |
| Degraded | `1` (`0.5%`) | `0` (`0.0%`) | `N=200` had `invalid_citation=1`; `N=532` had `none` |
| Raw / post-filter invalid citations | `0` / `0` | `0` / `0` | All citations verified against retrieved hit IDs |
| Grounding CVE share | `0/0` (`0.0%`) | `483/483` (`100.0%`) | Top-10 surfaced CVE match in `483/532` (`90.8%`) |
| Cold diagnose / total | `32.91 s` / `32.94 s` | `5.19 s` / `6.33 s` | `N=200` included initial model load (`32,909 ms` / `32,938 ms`) |
| Warm retrieve p50 / p95 | `32.8 ms` / `44.2 ms` | `33.9 ms` / `46.7 ms` | `32.837` / `44.231` ms vs `33.905` / `46.706` ms |
| Warm diagnose p50 / p95 | `1.55 s` / `1.97 s` | `1.78 s` / `2.17 s` | `1,553.075` / `1,971.704` ms vs `1,777.141` / `2,168.610` ms |
| Warm total p50 / p95 | `1.58 s` / `2.01 s` | `1.81 s` / `2.20 s` | `1,583.745` / `2,008.615` ms vs `1,814.343` / `2,202.805` ms |
| Retrieval-only p50 (`--triage-check 20`) | `52.0 ms` | `n/a` | `52.012 ms` vs `49.139 ms` Phase 3 baseline without Ollama |
| Wall clock / Max RSS / Peak VRAM | `6m07.65s` / `4.60 GiB` / `9,173 MiB` | `16m25.64s` / `4.60 GiB` / `9,193 MiB` | ~`8.96 GiB` / `8.98 GiB` combined GPU memory (within 12 GB budget) |

In the chronological `200`-event prefix, the single degraded event (`0.5%`) failed closed because the model returned `citations: []` rather than inventing an out-of-range index, and `0/200` queries repeated a prior CVE (`0/0` grounding denominator). In the `532`-event CVE-overlap slice (all `test` events with an earlier corpus event sharing a CVE), `hybrid` retrieval surfaced a CVE-sharing hit in the top-10 for `483/532` (`90.8%`, matching Phase 2 `hybrid` R@10 `0.908`), and `qwen3:8b` cited a CVE-sharing hit in `483/483` (`100.0%`) of those events with `0` degraded responses.

## Quickstart

### Docker Quickstart (CPU Demo)

Run Qdrant and `semtriage-api` locally with CPU-only `hashing-256` dense + `Qdrant/bm25` sparse embeddings, pre-seeded on startup with `50` sanitized public advisories from [demo/sample_events.jsonl](demo/sample_events.jsonl) (no GPU required):

```bash
docker compose up --build
```

Then open Swagger UI at `http://127.0.0.1:8000/docs` (click `Authorize` and enter `demo-local-key` for `X-API-Key`), or query `POST /triage`:

```bash
curl -sS -X POST http://127.0.0.1:8000/triage \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-local-key" \
  -d '{
    "event": {
      "event_id": "ghsa:GHSA-6wfj-92cw-88vg",
      "source": "ghsa",
      "source_id": "GHSA-6wfj-92cw-88vg",
      "published": "2026-10-14T15:32:27Z",
      "modified": "2026-10-27T16:09:36Z",
      "text": "git-diff before 2.0.7 contains an OS command injection vulnerability via crafted strings to the gitDiff API.",
      "cve_ids": ["CVE-2026-110634"],
      "cwe_ids": ["CWE-78"],
      "ecosystems": ["npm"],
      "packages": ["git-diff"],
      "products": ["git-diff"],
      "cna": null,
      "severity": "CRITICAL"
    },
    "config": "hybrid",
    "limit": 5
  }'
```

![FastAPI Swagger UI overview showing Authorize and triage/diagnose endpoints](docs/assets/swagger-docs.png)

![Live POST /triage response in Swagger UI returning nvd:CVE-2026-110634 as rank-1 hit](docs/assets/swagger-triage.jpg)

To enable `POST /diagnose` against a local Ollama daemon running on your host (`qwen3:8b`), start with:

```bash
OLLAMA_URL=http://host.docker.internal:11434 docker compose up --build
```

Note: the Docker demo uses `hashing-256` + `Qdrant/bm25` for fast, dependency-light CPU startup; all benchmark retrieval and deduplication results above use `BAAI/bge-m3`.

### Full Pipeline Setup (`uv`)

Install core dependencies, or include optional embedding, retrieval, and serving groups:

```bash
uv sync
uv sync --group embed --group retrieval
uv sync --group embed --group serve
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

# 5. Phase 3 causal dedup, replay latency, poller, and FastAPI service
uv run python -m semtriage.replay dedup \
  --events data/dataset/events.jsonl \
  --embeddings data/dataset/bge-m3-truncate.npz \
  --threshold 0.72 --split test --offline-baseline-f1 0.924

uv run --group retrieval --group embed python -m semtriage.replay latency \
  --events data/dataset/events.jsonl \
  --seed-embeddings data/dataset/bge-m3-truncate.npz \
  --embedder bge-m3 --fp16 --config hybrid \
  --max-events 200 --warmup 5 \
  --qdrant-url http://127.0.0.1:6333

uv run --group serve --group embed semtriage-poller --once --qdrant-url http://127.0.0.1:6333
SEMTRIAGE_API_KEY=... QDRANT_URL=http://127.0.0.1:6333 uv run --group serve --group embed semtriage-api

# 6. Phase 4 local Ollama diagnosis evaluation and API diagnosis
ollama pull qwen3:8b
uv run --group retrieval --group embed python -m semtriage.diagnose_eval \
  --events data/dataset/events.jsonl \
  --split test --max-events 200 --config hybrid \
  --embedder bge-m3 --fp16 \
  --qdrant-url http://127.0.0.1:6333 --collection events \
  --ollama-url http://127.0.0.1:11434 --ollama-model qwen3:8b \
  --triage-check 20 --out data/dataset/diagnose-eval-qwen3-8b.txt

uv run --group retrieval --group embed python -m semtriage.diagnose_eval \
  --events data/dataset/events.jsonl \
  --split test --max-events 600 --cve-overlap-only --config hybrid \
  --embedder bge-m3 --fp16 \
  --qdrant-url http://127.0.0.1:6333 --collection events \
  --ollama-url http://127.0.0.1:11434 --ollama-model qwen3:8b \
  --save-sample data/dataset/diagnose-sample-ghsa.json \
  --out data/dataset/diagnose-eval-cve-overlap-532.txt

SEMTRIAGE_API_KEY=... QDRANT_URL=http://127.0.0.1:6333 \
  OLLAMA_URL=http://127.0.0.1:11434 OLLAMA_MODEL=qwen3:8b \
  uv run --group serve --group embed semtriage-api
```

Note: live API results shift over time as advisories are modified or newly reviewed after `2026-10-31`.

## Verification

Software verification checks code invariants and pipeline wiring; it does not establish empirical retrieval quality on unseen data.

```bash
uv run --isolated pytest
uv run --isolated --group retrieval pytest
uv run --group serve pytest
uv run ruff check .
uv run ruff format --check .
```

`uv run --group serve pytest` passes all `854` unit and integration tests (`uv run --isolated --group retrieval pytest` passes `835` with `2` skipped optional `fastapi` tests, and `uv run --isolated pytest` passes `739` with `17` skipped optional items/modules), and `ruff check` and `ruff format --check` pass cleanly.
