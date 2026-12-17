# Evaluation Methodology

## 1. Scope and Non-Goals

This document records the evaluation protocol, data accounting, anti-leakage controls, full results, and threats to validity for `realtime-semantic-triage`.

- **Scope:** One bounded offline snapshot (`2026-08-01` to `2026-10-31` UTC), one temporal CVE split, `BAAI/bge-m3` (fp16), `Qdrant/bm25` via `fastembed`, `BAAI/bge-reranker-v2-m3` (fp16), a local Qdrant `v1.20.2` server, Phase 3 causal streaming dedup plus chronological Qdrant replay latency (`semtriage.replay`), and Phase 4 local Ollama `qwen3:8b` diagnosis evaluation (`semtriage.diagnose_eval`).
- **Non-goals:** No human relevance annotations outside CVE/CWE/product metadata, no human grading of LLM prose diagnoses, and the offline single-client replay latency baseline is not a production SLA.

## 2. Data Sources and Dataset Construction

Primary feeds are NVD (`services.nvd.nist.gov/rest/json/cves/2.0`) and reviewed GitHub Security Advisories (`api.github.com/advisories?type=reviewed`). OSV and unreviewed GHSA were excluded after sampling showed OSV records are near-copies of NVD/GHSA (`0.94` median difflib similarity vs `0.07` between NVD and reviewed GHSA); see [ADR 0001](adr/0001-data-source.md).

Pipeline stages in `semtriage-backfill` and `semtriage-dataset`:

1. **Bronze backfill:** Date-range fetch with content-hash deduplication into append-only JSONL.
2. **Latest-version selection:** Keep one record per `source_id` using the latest modification record.
3. **Normalization:** Drop NVD rejected CVEs and withdrawn GHSAs; filter out negated NVD configurations/nodes (including `children` subtrees) and `vulnerable: false` CPE matches; extract normalized `cve_ids`, `cwe_ids`, `products`, `published`, and `title`/`summary`/`body`.
4. **Sanitization:** Strip CVE IDs, GHSA IDs, advisory URLs, Markdown link URLs, `aliases`, and `related` before any truncation; dataset build fails closed if identifier patterns remain in sanitized text.
5. **Text modes:** `full`, `truncate:1000` (cap at `1000` characters), and `lead:1000`.

### Anti-Leakage Boundary

| Field / Signal | Enters Embedded Text | Enters Evaluation / Filters | Notes |
|---|---|---|---|
| Title, sanitized summary, sanitized body | Yes | No | Stripped of CVE/GHSA IDs, URLs, `aliases`, `related` |
| `cve_ids` | No (stripped) | Yes | Ground-truth cluster ID and CVE-exact qrels |
| `cwe_ids` | No | Yes | Graded qrels and `hybrid+cwe` diagnostic filter |
| `products` (normalized ecosystem/package or vulnerable CPE) | No | Yes | Graded qrels |
| `published` | No | Yes | Microsecond `published_us <= query` filter in Qdrant |
| `source` (`nvd` / `ghsa`) | No | Yes | Cross-source pair checks |

### Data Accounting (`data/dataset/stats.json`)

| Slice | Count | Notes |
|---|---:|---|
| Raw bronze NVD records | `45,274` | `1,043` dropped -> `44,231` events |
| Raw bronze GHSA records | `3,032` | `232` dropped -> `2,800` events |
| Total sanitized events | `47,031` | `44,231` NVD + `2,800` GHSA |
| GHSA events without a CVE | `290` | Excluded from single-CVE supervised evaluation |
| Single-CVE evaluation pool | `46,741` | `44,501` unique CVEs (`42,261` size-1 + `2,240` size-2 pairs) |
| Cross-source publication lag (`2,240` pairs) | `4.2 h` median | `1,549` NVD-first, `691` GHSA-first, `0` same-time |
| Temporal `tune` split | `32,859` | `31,151` CVEs (last CVE published `2026-10-10T17:17:00.437000+00:00`) |
| Temporal `test` split | `13,882` | `13,350` CVEs (first CVE published `2026-10-10T17:17:00.593000+00:00`) |
| Phase 2 test queries with CVE-relevant doc | `532` | `13,350` queries have no prior cross-source CVE doc |
| Phase 2 test queries with graded-relevant doc | `4,014` | `9,868` queries have no prior graded-relevant doc |

## 3. Data-Integrity Audits Before Freezing Metrics

Two pre-freeze audits changed Phase 2 scoring and prevented inflated or leaked results:

1. **Microsecond `published` timestamp filtering:** `40,989` of `47,031` events share an integer second with another event (up to `11` in the same second). Indexing `published` as whole seconds leaked same-second future documents into `retrieve` and depressed graded `nDCG@10` by ~`0.025`. Indexing exact integer microseconds (`published_us`) removed the leak and triggered a clean end-to-end re-run of retrieval and reranking.
2. **Non-vulnerable and negated NVD CPE filtering (Issue #23):** Including CPE entries inside negated nodes or with `vulnerable: false` produced spurious product overlap in graded qrels. Filtering them dropped graded-relevant test queries from `4,040` to `4,014` (`26` spurious queries removed) and shifted graded `nDCG@10` upward by `+0.004` to `+0.007` across configurations without altering `events` count (`47,031`) or saved retrieval runs.

## 4. Temporal Split Protocol

- **Split-by-CVE (`semtriage.holdout`):** Order single-CVE events by each CVE's earliest `published` timestamp. The earliest `70%` of CVEs (`31,151` CVEs, `32,859` events) form `tune`; the remaining `30%` (`13,350` CVEs, `13,882` events) form `test`. Keeping all events of a CVE on the same side avoids cross-split pair leakage.
- **Threshold transfer and pool-size control:** `holdout` sweeps thresholds `[0.60, 0.90]` at `0.01` steps on `tune` to maximize pairwise F1 (tie-break: lowest threshold), reports a `size-matched` tune slice (`14,146` events across the latest `13,350` tune CVEs) to control for pool size, and reports a non-deployable `test oracle`.
- **Retrieval eligibility (`semtriage.ablation`):** All `46,741` single-CVE events are indexed in Qdrant; queries are all `13,882` `test` events. Candidates must satisfy `published_us <= query.published_us` and `event_id != query.event_id`.
- **Split caveats:** Splitting by earliest CVE timestamp means late advisories belonging to `tune` CVEs can arrive after the `2026-10-10T17:17:00` boundary, and latest-version record selection can reflect post-publication text edits.

## 5. Metrics and Relevance Definitions

- **Deduplication (`Pairwise F1` and `B-cubed F1`):** Pairwise precision/recall/F1 evaluate unordered cross-source event pairs inside predicted clusters. `B-cubed F1` averages per-event precision and recall over all `46,741` events. Because `42,261` of `44,501` CVEs are singletons, `all-singletons` already scores `0.975` B3 F1 (`1.000` P, `0.952` R), and `bge-m3` `single-link` at `t=0.75` reaches `0.976` B3 F1 while scoring only `0.119` pairwise F1. Pairwise F1 is therefore the primary metric.
- **Retrieval (`R@1`, `R@5`, `R@10`, `MRR`, `nDCG@10`):**
  - **CVE-exact qrels (`n=532`):** Binary gain `1.0` for any candidate sharing a CVE (`published_us <= query`).
  - **Graded qrels (`n=4,014`):** Gain `2.0` for cross-source CVE match; gain `1.0` for any-source event sharing at least one `cwe_id` and one normalized `product` (`published_us <= query`).
  - Metrics average over queries with at least one relevant candidate (`532` for CVE-exact metrics, `4,014` for graded `nDCG@10`). Do not compare values across different denominators (`13,882`, `532`, `4,014`).

## 6. Phase 1: Semantic Deduplication Results

### Holdout Comparison (`BAAI/bge-m3` fp16, Cross-Source Pairs)

| Text Mode | Rule | Split | Threshold | Clusters | Pairwise P | Pairwise R | Pairwise F1 | B3 F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `truncate:1000` | `single-link` | `tune` | `0.81` | `31,499` | `0.535` | `0.691` | `0.603` | `0.988` |
| `truncate:1000` | `single-link` | `tune (size-matched)` | `0.81` | `13,513` | `0.526` | `0.710` | `0.604` | `0.988` |
| `truncate:1000` | `single-link` | `test` | `0.81` | `13,548` | `0.877` | `0.603` | `0.715` | `0.992` |
| `truncate:1000` | `single-link` | `test oracle` | `0.80` | `13,491` | `0.778` | `0.680` | `0.726` | `0.992` |
| `truncate:1000` | `mutual-best` | `tune` | `0.72` | `31,217` | `0.952` | `0.915` | `0.933` | `0.997` |
| `truncate:1000` | `mutual-best` | `tune (size-matched)` | `0.72` | `13,381` | `0.963` | `0.926` | `0.944` | `0.997` |
| `truncate:1000` | `mutual-best` | `test` | `0.72` | `13,395` | `0.967` | `0.885` | `0.924` | `0.997` |
| `truncate:1000` | `mutual-best` | `test oracle` | `0.73` | `13,403` | `0.977` | `0.880` | `0.926` | `0.997` |
| `full` | `single-link` | `test` | `0.81` | `13,532` | `0.852` | `0.626` | `0.722` | `0.992` |
| `full` | `mutual-best` | `test` | `0.73` | `13,404` | `0.975` | `0.876` | `0.923` | `0.997` |
| `lead:1000` | `single-link` | `test` | `0.81` | `13,607` | `0.772` | `0.477` | `0.590` | `0.989` |
| `lead:1000` | `mutual-best` | `test` | `0.71` | `13,408` | `0.960` | `0.855` | `0.905` | `0.997` |

### Reference Baselines on Full Pool (`46,741` Single-CVE Events)

| Baseline | Clusters | Pairwise P | Pairwise R | Pairwise F1 | B3 F1 |
|---|---:|---:|---:|---:|---:|
| `all-singletons` | `46,741` | `n/a` | `0.000` | `0.000` | `0.975` |
| `hashing-256` (`single-link`, best in sweep at `t=0.95`) | `39,852` | `0.001` | `0.036` | `0.001` | `0.901` |
| `bge-m3` (`single-link`, `full`, `t=0.75`) | `43,259` | `0.063` | `0.939` | `0.119` | `0.976` |
| `bge-m3` (`single-link`, `full`, `t=0.82`) | `45,275` | `0.622` | `0.583` | `0.602` | `0.987` |

### Error Analysis (`semtriage.errors`, `bge-m3` Single-Link `t=0.82`, Full Pool)

- `217` direct false edges produced `795` false merged pairs (largest predicted cluster: `22` events), alongside `1,306` true pairs and `934` missed duplicates.
- `71.4%` of direct false edges and `84.4%` of false merges share at least one metadata field, led by CWE (`71.4%` direct, `66.8%` merges) and CNA (`39.7%` merges), showing that boilerplate vulnerability descriptions drive transitive chaining under `single-link`.
- Replacing `single-link` with `mutual-best` eliminates transitive chains (`+0.209` test pairwise F1 on `truncate:1000`), at the cost of capping cluster size at `2`.

## 7. Phase 2: Hybrid Retrieval and Reranking

### Configuration Matrix

| Config | Dense Vector | Sparse Vector | Fusion / Stage 2 | CWE Payload Filter | Retrieval Limit |
|---|---|---|---|---|---|
| `dense` | `bge-m3` dense (1024-d) | None | Single-stage | No | `100` |
| `bm25` | None | `Qdrant/bm25` | Single-stage | No | `100` |
| `hybrid` | `bge-m3` dense | `Qdrant/bm25` | Qdrant RRF (`prefetch=100`) | No | `100` |
| `hybrid+cwe` | `bge-m3` dense | `Qdrant/bm25` | Qdrant RRF (`prefetch=100`) | Yes (when query has CWEs) | `100` |
| `m3-sparse` | None | `bge-m3` sparse lexical weights | Single-stage | No | `100` |
| `m3-hybrid` | `bge-m3` dense | `bge-m3` sparse lexical weights | Qdrant RRF (`prefetch=100`) | No | `100` |
| `hybrid+rerank` | `bge-m3` dense | `Qdrant/bm25` | Qdrant RRF + `BAAI/bge-reranker-v2-m3` fp16 top-50 rerank (`max_length=1024`) | No | `100` (top `50` reordered) |

### Full Ablation (`truncate:1000`, `46,741` Corpus, `13,882` Test Queries)

| Config | R@1 (`n=532`) | R@5 (`n=532`) | R@10 (`n=532`) | MRR (`n=532`) | nDCG@10 graded (`n=4,014`) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `dense` | `0.729` | `0.891` | `0.904` | `0.803` | `0.716` | Best standalone dense graded ranking |
| `bm25` | `0.778` | `0.889` | `0.895` | `0.828` | `0.643` | Highest R@1 among non-CWE configs; weak graded nDCG |
| `hybrid` | `0.773` | `0.900` | `0.908` | `0.831` | `0.696` | Default choice: best non-CWE MRR and balanced recall/graded quality |
| `hybrid+cwe*` | `0.838` | `0.927` | `0.945` | `0.880` | `0.932*` | `*` Circularly inflated graded nDCG (filter matches qrel CWE signal) |
| `m3-sparse` | `0.774` | `0.895` | `0.902` | `0.825` | `0.695` | Matches `hybrid` graded nDCG without `bm25` IDF |
| `m3-hybrid` | `0.746` | `0.900` | `0.906` | `0.815` | `0.716` | Lower R@1 and MRR than `hybrid` |
| `hybrid+rerank` | `0.735` | `0.895` | `0.925` | `0.807` | `0.654` | Best non-CWE R@10 (`+0.017` over `hybrid`), lower R@1/MRR/nDCG@10 |

### Text-Mode Sensitivity (`full` vs `truncate:1000`, Pre-Microsecond/Pre-#23 Diagnostic)

Evaluated on the same `13,882` test queries (`532` CVE-exact, `4,040` graded before Issue #23):

| Config | Mode | R@1 | R@5 | R@10 | MRR | nDCG@10 graded |
|---|---|---:|---:|---:|---:|---:|
| `dense` | `full` | `0.703` | `0.880` | `0.900` | `0.784` | `0.685` |
| `bm25` | `full` | `0.523` | `0.697` | `0.786` | `0.609` | `0.596` |
| `hybrid` | `full` | `0.613` | `0.891` | `0.902` | `0.733` | `0.659` |
| `hybrid+cwe*` | `full` | `0.722` | `0.917` | `0.932` | `0.813` | `0.892*` |

Long GHSA Markdown write-ups dilute BM25 term weighting in `full` mode (`0.523` R@1 / `0.609` MRR vs `0.778` / `0.828` under `truncate:1000`), which drags RRF `hybrid` down to `0.613` R@1. Phase 2 retrieval was not run on `lead:1000`.

### Compute & Resource Measurements

Measured on an RTX 5070 12 GB GPU host against local `qdrant/qdrant:v1.20.2` (`127.0.0.1:6333`):
- **6-config retrieval run (`semtriage.ablation`):** `5m28.87s` wall clock, `1.84 GiB` (`1,929,120` KB) max RSS.
- **Cross-encoder rerank (`semtriage.rerank --config hybrid --depth 50`, FP16 default):** `44m56.99s` wall clock for `13,882` queries, `5.14 GiB` (`5,388,652` KB) max RSS, `5,438 MiB` (`5.31 GiB`) peak VRAM.

## 8. Phase 3: Causal Streaming Deduplication and Replay Latency

### Causal Streaming Deduplication (`semtriage.replay dedup`)

Events are replayed in strict chronological `(published_us, event_id)` order with no future lookahead using the `greedy unclaimed-once` rule: each incoming event links to at most one earlier unclaimed cross-source event whose cosine similarity is at least `t=0.72` (transferred from `tune`).

| Split | Events | Clusters | Links | Pairwise P | Pairwise R | Pairwise F1 | B3 F1 | Delta vs Offline `mutual-best` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test` | `13,882` | `13,378` | `504` | `0.935` | `0.885` | `0.909` | `0.997` | `-0.015` (vs `0.924`) |
| `all` | `46,741` | `44,472` | `2,269` | `0.874` | `0.885` | `0.880` | `0.994` | `n/a` |

### Chronological Replay Stage Latency (`semtriage.replay latency`)

Protocol: `32,859` `tune`-split seed events pre-indexed into a dedicated clean Qdrant `v1.20.2` collection (`replay_bench_hybrid` or `replay_bench_rerank`), followed by `5` unmeasured warmup calls and `200` chronological `test` events with `upsert=True`, `BAAI/bge-m3` fp16, and `truncate:1000` on an RTX 5070 12 GB (`sm_120`, PyTorch `2.15.0+cu132`, CUDA `13.2`). Because `replay latency` runs sequentially from a single client against localhost Qdrant, these numbers measure an offline replay baseline rather than a production SLA.

| Stage | `hybrid` p50 (ms) | `hybrid` p95 (ms) | `hybrid+rerank` p50 (ms) | `hybrid+rerank` p95 (ms) |
|---|---:|---:|---:|---:|
| `encode` | `20.172` | `21.749` | `19.364` | `21.498` |
| `retrieve` | `11.924` | `33.053` | `7.110` | `21.340` |
| `rerank` | `0.000` | `0.000` | `392.949` | `566.103` |
| `upsert` | `9.069` | `18.764` | `10.439` | `14.949` |
| `total` | `49.139` | `67.287` | `434.779` | `614.824` |

Resource measurements across the `200`-event replay runs:
- **`hybrid`:** `45.57s` wall clock, `4.93 GiB` (`5,168,988` KB) max RSS, `2,316 MiB` (~`2.26 GiB`) peak VRAM.
- **`hybrid+rerank` (`bge-reranker-v2-m3` fp16, depth `50`):** `2m04.24s` wall clock, `6.92 GiB` (`7,253,432` KB) max RSS, `5,253 MiB` (~`5.13 GiB`) peak VRAM.

## 9. Phase 4: Local LLM Diagnosis Evaluation

### Protocol (`semtriage.diagnose_eval`)

- **Collection and corpus:** `46,741` single-CVE events indexed via `upsert_events` (including the `IndexMeta` sentinel point and stored `payload["text"]` under `truncate:1000`) into a temporary Qdrant `v1.20.2` collection (`events_phase4`, deleted after evaluation).
- **Retrieval & LLM stack:** `hybrid` (`BAAI/bge-m3` fp16 + `Qdrant/bm25`), opaque `[1]..[N]` prompt indices wrapping `<untrusted_query>` and `<untrusted_hit>` (capped at `600` chars), and local Ollama `qwen3:8b` (`127.0.0.1:11434`, `think=False`, `temperature=0`, `num_ctx=8192`, `num_predict=512`, `timeout=60s`, `keep_alive=10m`) on RTX 5070 12 GB (`sm_120`, PyTorch `2.15.0+cu132`, CUDA `13.2`).
- **Query slices:** First `200` chronological `test` events ordered by `(published_us, event_id)` without pre-filtering `hits >= 1` (`--triage-check 20` retrieval-only calls alongside Ollama co-residency), and all `532` `test` events with a causal prior CVE-sharing candidate (`--cve-overlap-only --max-events 600 --save-sample`).

### Outcomes and Latency (`N=200` Chronological Prefix vs `N=532` CVE-Overlap Slice)

| Metric | Chronological Prefix (`N=200`) | CVE-Overlap Slice (`N=532`) | Notes |
|---|---:|---:|---|
| Events / Ollama calls | `200` / `200` | `532` / `532` | `0` (`0.0%`) `no_hits` events in both slices |
| JSON/schema valid | `200` (`100.0%`) | `532` (`100.0%`) | Strict Pydantic validation after `<think>`/fence stripping |
| Degraded | `1` (`0.5%`) | `0` (`0.0%`) | `N=200`: `invalid_citation=1` (empty `citations: []`); `N=532`: `none` |
| Raw invalid citation events | `0` (`0.0%`) | `0` (`0.0%`) | `0` out-of-range or non-integer citation indices |
| Post-filter invalid citations | `0` | `0` | All returned citation IDs verified against retrieved `hit_cve_ids_by_id` |
| Grounding CVE share | `0/0` (`0.0%`) | `483/483` (`100.0%`) | Top-10 surfaced prior CVE hit in `483/532` (`90.8%`) |
| Cold diagnose / total | `32,909.002 ms` / `32,938.382 ms` | `5,192.275 ms` / `6,332.029 ms` | `N=200` included initial Ollama model load (`32.9 s`) |
| Warm retrieve p50 / p95 | `32.837 ms` / `44.231 ms` | `33.905 ms` / `46.706 ms` | Excluding cold call |
| Warm diagnose p50 / p95 | `1,553.075 ms` / `1,971.704 ms` | `1,777.141 ms` / `2,168.610 ms` | `1.55 s` / `1.97 s` vs `1.78 s` / `2.17 s` |
| Warm total p50 / p95 | `1,583.745 ms` / `2,008.615 ms` | `1,814.343 ms` / `2,202.805 ms` | `1.58 s` / `2.01 s` vs `1.81 s` / `2.20 s` |
| Retrieval-only p50 (`--triage-check 20`) | `52.012 ms` | `n/a` | Compares to `49.139 ms` Phase 3 baseline without Ollama |

Resource usage:
- **Chronological `N=200`:** `6m07.65s` wall clock, `4.60 GiB` (`4,820,968` KB) max RSS, and `9,173 MiB` (~`8.96 GiB`) peak VRAM (`nvidia-smi`), keeping `bge-m3` and `qwen3:8b` co-resident under the 12 GB budget while keeping retrieval-only latency at `52.0 ms`. Because only `532` of `13,882` test events (`3.8%`) repeat an earlier CVE, the deterministic chronological prefix of `200` test events had `0` eligible CVE-sharing pairs; the fail-closed check triggered once (`0.5%`) when the model emitted `citations: []`.
- **CVE-overlap `N=532`:** `16m25.64s` wall clock, `4.60 GiB` (`4,823,748` KB) max RSS, and `9,193 MiB` (~`8.98 GiB`) peak VRAM (`nvidia-smi`). Retrieval surfaced a prior CVE-sharing candidate in the top-10 for `483/532` queries (`90.8%`, consistent with Phase 2 `hybrid` R@10 `0.908`), and `qwen3:8b` cited a CVE-sharing candidate in `483/483` (`100.0%`) of those queries with `0` degraded responses. Representative real `POST /diagnose` capture: `ghsa:GHSA-6wfj-92cw-88vg` (`git-diff` OS command injection) retrieved `nvd:CVE-2026-110634` at rank 1 (score `1.0`) and cited `["nvd:CVE-2026-110634"]` in `1,531.20 ms` (`degraded: false`).

## 10. Reproducibility, Software Verification, and Threats to Validity

### Reproducibility Checklist

- Lockfile: `uv.lock` pinned (`Python >= 3.12`, `qdrant-client >= 1.20.0`, `fastembed >= 0.9.1`, `flagembedding >= 1.4.2`, `fastapi >= 0.115.0`, `uvicorn >= 0.34.0`; GPU replay measured with PyTorch `2.15.0+cu132`, CUDA `13.2`).
- Qdrant server: `qdrant/qdrant:v1.20.2`.
- Models: `BAAI/bge-m3` (`fp16`), `BAAI/bge-reranker-v2-m3` (`fp16`), `Qdrant/bm25`, `qwen3:8b` via Ollama (`127.0.0.1:11434`).
- Determinism: dataset builder sorts records deterministically; `semtriage.ablation --load-runs` rejects any candidate with `published_us > query.published_us` and refuses mismatched event snapshots.
- Software verification: `853` pytest tests pass under `uv run --group serve pytest` (`835` passed, `2` skipped under `uv run --isolated --group retrieval pytest`; `739` passed, `17` skipped under core-only `uv run --isolated pytest`), plus `ruff check .` and `ruff format --check .` pass cleanly; unit and integration tests validate code behavior, not external benchmark validity.

### Threats to Validity

| Threat | Category | Impact | Planned Mitigation |
|---|---|---|---|
| Latest-version text vs `published` filter | Internal | Post-publication edits can enter embedded text for older `published` timestamps | Reconstruct as-of-time text snapshots for longitudinal audit |
| Split-by-CVE date overlap | Internal | Later advisories of `tune` CVEs can cross the split boundary timestamp | Add strict wall-clock cutoff diagnostic |
| CWE circularity in `hybrid+cwe` | Construct | Inflates graded `nDCG@10` (`0.932`) because qrels also use CWE | Score graded relevance without CWE overlap or evaluate human labels |
| Missing confidence intervals | Statistical | Small differences (`bm25` `0.778` vs `hybrid` `0.773` R@1 on `532` queries) may not be significant | Add paired bootstrap CIs on `532` and `4,014` query sets |
| Single 3-month snapshot | External | NVD backlog, CNA phrasing, and GHSA cadence shift over time | Re-evaluate on a fresh window |
| Batch ablation runtime vs online SLA | External | Phase 3 measured single-client chronological replay latency (`49.1 ms` p50 `hybrid`), while concurrent load and network latency remain unmeasured | Benchmark concurrent FastAPI throughput under realistic request mixes |
| Unlabeled LLM diagnosis prose | Construct / Statistical | Phase 4 verifies JSON schema validity, fail-closed citations, and latency across `200` chronological test events (`100.0%` valid, `0.5%` degraded) and targeted CVE-overlap citation grounding across all `532` CVE-sharing test events (`483/483` = `100.0%` grounding CVE share, `0.0%` degraded), but does not measure human correctness of free-text `summary` or `recommended_actions` | Spot-check or human-label diagnosis summaries and remediation advice |
