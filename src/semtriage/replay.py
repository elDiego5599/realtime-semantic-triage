"""Causal streaming dedup and deterministic replay latency benchmarks."""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from semtriage.baseline import (
    gold_label,
    labeled_events,
    load_events,
    precision_cell,
    read_embeddings,
    read_text_mode,
)
from semtriage.holdout import split_by_cve
from semtriage.metrics import Scores, bcubed_scores, pairwise_scores
from semtriage.models import Event, Source
from semtriage.text_mode import (
    DEFAULT_MAX_CHARS,
    build_text,
    parse_text_mode_label,
    text_mode_label,
)

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from semtriage.embed import Embedder
    from semtriage.index import SparseEncoder
    from semtriage.rerank import Scorer

DEFAULT_DEDUP_THRESHOLD = 0.72
DEFAULT_TRAIN_FRACTION = 0.7
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def _published_us(dt: datetime) -> int:
    """Convert an aware datetime to exact integer microseconds since Unix epoch."""
    return (dt.astimezone(UTC) - _EPOCH) // timedelta(microseconds=1)


@dataclass(frozen=True, slots=True)
class DedupLink:
    """One causal link from an arriving event to a prior unclaimed event."""

    event_id: str
    matched_event_id: str
    similarity: float


@dataclass(frozen=True, slots=True)
class CausalDedupResult:
    """Result of one causal streaming deduplication pass."""

    clusters: dict[str, str]
    links: tuple[DedupLink, ...]
    threshold: float
    n_events: int
    n_clusters: int


@dataclass(frozen=True, slots=True)
class CausalDedupEval:
    """Scores of one causal dedup evaluation split."""

    split: str
    threshold: float
    n_events: int
    n_clusters: int
    n_links: int
    pairwise: Scores
    bcubed: Scores


class _Pool:
    """Unclaimed prior vectors for one source, in a growable float64 buffer."""

    def __init__(self, capacity: int, dim: int) -> None:
        self.buf = np.empty((capacity, dim), dtype=np.float64)
        self.ids: list[str] = []
        self.active = 0


def _finite_matrix(vectors: np.ndarray, n_events: int) -> np.ndarray:
    """Convert vectors to a finite 2-D float64 matrix with one row per event."""
    try:
        matrix = np.asarray(vectors, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("vectors must contain finite numbers") from exc
    if matrix.ndim != 2:
        raise ValueError("vectors must be a 2-D matrix")
    if len(matrix) != n_events:
        raise ValueError(f"vectors must have {n_events} rows, got {len(matrix)}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("vectors must contain finite numbers")
    return matrix


def causal_dedup(
    events: Sequence[Event],
    vectors: np.ndarray,
    *,
    threshold: float = DEFAULT_DEDUP_THRESHOLD,
) -> CausalDedupResult:
    """Link each arriving event to the most similar unclaimed cross-source prior event.

    Processes events in `(published_us, event_id)` chronological order using dot-product
    similarity (expecting L2-normalized vectors). Matched pairs are removed immediately so
    clusters never exceed size 2 or change retroactively; exact similarity ties select the
    lexicographically smallest `matched_event_id`.
    """
    if not events:
        raise ValueError("events must not be empty")
    if len({event.event_id for event in events}) != len(events):
        raise ValueError("event ids must be unique")
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    matrix = _finite_matrix(vectors, len(events))
    dim = matrix.shape[1]
    order = sorted(
        range(len(events)),
        key=lambda index: (_published_us(events[index].published), events[index].event_id),
    )

    pools: dict[Source, _Pool] = {}
    initial_capacity = min(len(events), 256)
    clusters: dict[str, str] = {}
    links: list[DedupLink] = []
    for index in order:
        event = events[index]
        vec = matrix[index]
        best_key: tuple[float, str] | None = None
        best: tuple[float, str, int, _Pool] | None = None
        for source, other in pools.items():
            if source == event.source or other.active == 0:
                continue
            sims = other.buf[: other.active] @ vec
            max_sim = float(np.max(sims))
            if max_sim < threshold:
                continue
            slots = np.flatnonzero(sims == max_sim)
            slot = min((int(candidate) for candidate in slots), key=lambda s: other.ids[s])
            candidate_id = other.ids[slot]
            key = (-max_sim, candidate_id)
            if best_key is None or key < best_key:
                best_key = key
                best = (max_sim, candidate_id, slot, other)

        if best is not None:
            best_sim, best_id, best_slot, pool = best
            new_active = pool.active - 1
            if best_slot != new_active:
                pool.buf[best_slot] = pool.buf[new_active]
                pool.ids[best_slot] = pool.ids[new_active]
            pool.ids.pop()
            pool.active = new_active
            cluster_id = min(event.event_id, best_id)
            clusters[event.event_id] = cluster_id
            clusters[best_id] = cluster_id
            links.append(
                DedupLink(
                    event_id=event.event_id,
                    matched_event_id=best_id,
                    similarity=best_sim,
                )
            )
            continue

        clusters[event.event_id] = event.event_id
        pool = pools.get(event.source)
        if pool is None:
            pool = _Pool(initial_capacity, dim)
            pools[event.source] = pool
        if pool.active == len(pool.buf):
            grown = np.empty((len(pool.buf) * 2, dim), dtype=np.float64)
            grown[: pool.active] = pool.buf[: pool.active]
            pool.buf = grown
        pool.buf[pool.active] = vec
        pool.ids.append(event.event_id)
        pool.active += 1

    return CausalDedupResult(
        clusters=clusters,
        links=tuple(links),
        threshold=threshold,
        n_events=len(events),
        n_clusters=len(events) - len(links),
    )


def evaluate_causal_dedup(
    events: Sequence[Event],
    vectors: np.ndarray,
    *,
    threshold: float = DEFAULT_DEDUP_THRESHOLD,
    split: str = "test",
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
) -> CausalDedupEval:
    """Score causal deduplication on the test split or over all events."""
    if split not in ("test", "all"):
        raise ValueError(f"split must be 'test' or 'all', got {split!r}")
    matrix = _finite_matrix(vectors, len(events))
    labels = [gold_label(event) for event in events]
    if any(label is None for label in labels):
        raise ValueError("every event must carry exactly one CVE id")
    gold = {
        event.event_id: label
        for event, label in zip(events, labels, strict=True)
        if label is not None
    }

    if split == "test":
        _, test_indices = split_by_cve(events, train_fraction)
        subset = [events[index] for index in test_indices]
        subset_vectors = matrix[test_indices]
    else:
        subset = list(events)
        subset_vectors = matrix
    result = causal_dedup(subset, subset_vectors, threshold=threshold)
    subset_gold = {event.event_id: gold[event.event_id] for event in subset}
    return CausalDedupEval(
        split=split,
        threshold=threshold,
        n_events=result.n_events,
        n_clusters=result.n_clusters,
        n_links=len(result.links),
        pairwise=pairwise_scores(result.clusters, subset_gold),
        bcubed=bcubed_scores(result.clusters, subset_gold),
    )


@dataclass(frozen=True, slots=True)
class StagePercentiles:
    """p50 and p95 latency for one stage, in milliseconds."""

    p50_ms: float
    p95_ms: float


@dataclass(frozen=True, slots=True)
class ReplayBenchmarkResult:
    """Latency percentiles for a deterministic replay of events through serve."""

    n_seed: int
    n_replayed: int
    warmup: int
    config: str
    text_mode: str
    embedder: str
    reranked: bool
    upserted: bool
    encode: StagePercentiles
    retrieve: StagePercentiles
    rerank: StagePercentiles
    upsert: StagePercentiles
    total: StagePercentiles


def _percentiles(values: Sequence[float]) -> StagePercentiles:
    """Return p50 and p95 stage latency in milliseconds."""
    return StagePercentiles(
        p50_ms=float(np.percentile(values, 50)),
        p95_ms=float(np.percentile(values, 95)),
    )


def replay_benchmark(
    client: QdrantClient,
    events: Sequence[Event],
    embedder: Embedder,
    sparse: SparseEncoder,
    *,
    text_mode: str = "truncate:1000",
    config: str = "hybrid",
    limit: int = 10,
    prefetch_limit: int = 100,
    reranker: Scorer | None = None,
    rerank_depth: int = 50,
    collection: str = "events",
    seed_events: Sequence[Event] = (),
    seed_dense: np.ndarray | None = None,
    warmup: int = 1,
    upsert: bool = True,
) -> ReplayBenchmarkResult:
    """Replay events in chronological order through query_event and report stage latency."""
    from semtriage.index import IndexMeta, ensure_collection, upsert_events
    from semtriage.retrieve import CONFIGS, M3_CONFIGS
    from semtriage.serve import query_event

    if not events:
        raise ValueError("events must not be empty")
    if warmup < 0:
        raise ValueError(f"warmup must be non-negative, got {warmup}")
    if limit < 1:
        raise ValueError(f"limit must be positive, got {limit}")
    if prefetch_limit < 1:
        raise ValueError(f"prefetch_limit must be positive, got {prefetch_limit}")
    if rerank_depth < 0:
        raise ValueError(f"rerank_depth must be non-negative, got {rerank_depth}")
    if config not in CONFIGS:
        raise ValueError(f"unknown retrieval config: {config}")
    if config in M3_CONFIGS:
        raise ValueError(f"config {config} is not supported without m3 sparse vectors")
    mode, max_chars = parse_text_mode_label(text_mode)
    seed_list = list(seed_events)
    seed_matrix: np.ndarray | None = None
    if seed_dense is not None:
        checked = _finite_matrix(seed_dense, len(seed_list))
        if checked.shape[1] != embedder.dim:
            expected = (len(seed_list), embedder.dim)
            raise ValueError(f"seed_dense must have shape {expected}, got {checked.shape}")
        seed_matrix = checked.astype(np.float32)

    meta = IndexMeta(embedder=embedder.name, dense_dim=embedder.dim, text_mode=text_mode)
    ensure_collection(client, meta, collection=collection)
    if seed_list:
        seed_texts = [build_text(event, mode, max_chars=max_chars) for event in seed_list]
        seed_vectors = seed_matrix if seed_matrix is not None else embedder.embed(seed_texts)
        upsert_events(
            client,
            seed_list,
            seed_vectors,
            seed_texts,
            sparse,
            meta=meta,
            collection=collection,
            wait=True,
        )

    ordered = sorted(
        events,
        key=lambda event: (_published_us(event.published), event.event_id),
    )
    if warmup > 0:
        reranker_warmed = False
        for _ in range(warmup):
            res = query_event(
                client,
                ordered[0],
                embedder,
                sparse,
                config=config,
                limit=limit,
                prefetch_limit=prefetch_limit,
                reranker=reranker,
                rerank_depth=rerank_depth,
                collection=collection,
                upsert=False,
                wait=True,
            )
            if res.reranked:
                reranker_warmed = True
        if reranker is not None and rerank_depth > 0 and not reranker_warmed:
            warm_text = build_text(ordered[0], mode, max_chars=max_chars)
            reranker([(warm_text, warm_text)])

    encode_ms: list[float] = []
    retrieve_ms: list[float] = []
    rerank_ms: list[float] = []
    upsert_ms: list[float] = []
    total_ms: list[float] = []
    for event in ordered:
        res = query_event(
            client,
            event,
            embedder,
            sparse,
            config=config,
            limit=limit,
            prefetch_limit=prefetch_limit,
            reranker=reranker,
            rerank_depth=rerank_depth,
            collection=collection,
            upsert=upsert,
            wait=True,
        )
        if res.timings is None:
            raise RuntimeError("query_event returned no stage timings")
        encode_ms.append(res.timings.encode_ms)
        retrieve_ms.append(res.timings.retrieve_ms)
        rerank_ms.append(res.timings.rerank_ms)
        upsert_ms.append(res.timings.upsert_ms)
        total_ms.append(res.timings.total_ms)

    return ReplayBenchmarkResult(
        n_seed=len(seed_list),
        n_replayed=len(ordered),
        warmup=warmup,
        config=config,
        text_mode=text_mode,
        embedder=embedder.name,
        reranked=reranker is not None and rerank_depth > 0,
        upserted=upsert,
        encode=_percentiles(encode_ms),
        retrieve=_percentiles(retrieve_ms),
        rerank=_percentiles(rerank_ms),
        upsert=_percentiles(upsert_ms),
        total=_percentiles(total_ms),
    )


def format_causal_dedup(
    result: CausalDedupEval,
    *,
    embedder: str,
    text_mode: str = "truncate:1000",
    offline_baseline_f1: float | None = None,
) -> str:
    """Format causal dedup evaluation as markdown lines."""
    lines = [
        f"Embedder: {embedder}",
        f"Text: {text_mode}",
        "Rule: greedy unclaimed-once (causal)",
        f"Split: {result.split}",
        f"Threshold: {result.threshold:.2f}",
        f"Events: {result.n_events}",
        f"Clusters: {result.n_clusters}",
        f"Links: {result.n_links}",
    ]
    if offline_baseline_f1 is not None:
        delta = result.pairwise.f1 - offline_baseline_f1
        lines.append(f"Offline mutual-best F1: {offline_baseline_f1:.3f} (delta: {delta:+.3f})")
    precision = precision_cell(
        result.pairwise,
        n_clusters=result.n_clusters,
        n_events=result.n_events,
    )
    lines += [
        "",
        "| pairwise P | pairwise R | pairwise F1 | B3 F1 |",
        "|---|---:|---:|---:|",
        f"| {precision} | {result.pairwise.recall:.3f} | {result.pairwise.f1:.3f} "
        f"| {result.bcubed.f1:.3f} |",
    ]
    return "\n".join(lines)


def format_replay_benchmark(result: ReplayBenchmarkResult) -> str:
    """Format replay benchmark results as markdown lines."""
    lines = [
        f"Embedder: {result.embedder}",
        f"Text: {result.text_mode}",
        f"Config: {result.config}",
        f"Reranked: {result.reranked}",
        f"Upserted: {result.upserted}",
        f"Seed events: {result.n_seed}",
        f"Replayed events: {result.n_replayed}",
        f"Warmup calls: {result.warmup}",
        "Note: offline replay baseline, not a production SLA.",
        "",
        "| Stage | p50 (ms) | p95 (ms) |",
        "|---|---:|---:|",
    ]
    for name, stage in (
        ("encode", result.encode),
        ("retrieve", result.retrieve),
        ("rerank", result.rerank),
        ("upsert", result.upsert),
        ("total", result.total),
    ):
        lines.append(f"| {name} | {stage.p50_ms:.3f} | {stage.p95_ms:.3f} |")
    return "\n".join(lines)


def _bounded_int(value: str, *, minimum: int, label: str) -> int:
    """Parse an integer command-line value >= `minimum`."""
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be {label}") from exc
    if number < minimum:
        raise argparse.ArgumentTypeError(f"must be {label}")
    return number


def _positive_int(value: str) -> int:
    """Parse a positive integer command-line value."""
    return _bounded_int(value, minimum=1, label="a positive integer")


def _non_negative_int(value: str) -> int:
    """Parse a non-negative integer command-line value."""
    return _bounded_int(value, minimum=0, label="a non-negative integer")


def _run_dedup(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Run the causal dedup subcommand."""
    if args.offline_baseline_f1 is not None and not math.isfinite(args.offline_baseline_f1):
        parser.error("--offline-baseline-f1 must be finite")
    try:
        kept, _, _ = labeled_events(load_events(args.events))
        text_label = read_text_mode(args.embeddings)
        mode, max_chars = parse_text_mode_label(text_label)
        texts = [build_text(event, mode, max_chars=max_chars) for event in kept]
        ids = [event.event_id for event in kept]
        vectors, embedder = read_embeddings(args.embeddings, ids, texts, text_mode=text_label)
        result = evaluate_causal_dedup(
            kept,
            vectors,
            threshold=args.threshold,
            split=args.split,
            train_fraction=args.train_fraction,
        )
        output = format_causal_dedup(
            result,
            embedder=embedder,
            text_mode=text_label,
            offline_baseline_f1=args.offline_baseline_f1,
        )
        print(output)
        if args.out is not None:
            args.out.write_text(output + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


def _run_latency(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Run the replay latency subcommand."""
    if args.seed_embeddings is not None:
        if args.text_mode is not None or args.max_chars is not None:
            parser.error(
                "--text-mode and --max-chars cannot be combined with --seed-embeddings; "
                "text mode comes from the embeddings cache"
            )
    else:
        resolved_mode = "truncate" if args.text_mode is None else args.text_mode
        if resolved_mode == "full" and args.max_chars is not None:
            parser.error("--max-chars is not used with --text-mode full")

    try:
        from semtriage.ablation import make_client
        from semtriage.embed import BgeM3Embedder, HashingEmbedder
        from semtriage.index import bm25_encoder
        from semtriage.rerank import bge_reranker

        expected_embedder = "BAAI/bge-m3" if args.embedder == "bge-m3" else f"hashing-{args.dim}"
        if args.seed_embeddings is not None:
            kept, _, _ = labeled_events(load_events(args.events))
            text_label = read_text_mode(args.seed_embeddings)
            mode, max_chars = parse_text_mode_label(text_label)
            ids = [event.event_id for event in kept]
            texts = [build_text(event, mode, max_chars=max_chars) for event in kept]
            vectors, seed_embedder = read_embeddings(
                args.seed_embeddings,
                ids,
                texts,
                text_mode=text_label,
            )
            if seed_embedder != expected_embedder:
                raise ValueError(
                    f"seed embeddings embedder {seed_embedder!r} does not match "
                    f"requested embedder {expected_embedder!r}"
                )
            tune_indices, test_indices = split_by_cve(kept, args.train_fraction)
            seed_events = [kept[index] for index in tune_indices]
            seed_dense = vectors[tune_indices]
            replay_events = sorted(
                (kept[index] for index in test_indices),
                key=lambda event: (_published_us(event.published), event.event_id),
            )[: args.max_events]
        else:
            resolved_mode = "truncate" if args.text_mode is None else args.text_mode
            resolved_max = DEFAULT_MAX_CHARS if args.max_chars is None else args.max_chars
            text_label = text_mode_label(resolved_mode, resolved_max)
            seed_events = []
            seed_dense = None
            replay_events = sorted(
                load_events(args.events),
                key=lambda event: (_published_us(event.published), event.event_id),
            )[: args.max_events]

        embedder = (
            BgeM3Embedder(use_fp16=args.fp16)
            if args.embedder == "bge-m3"
            else HashingEmbedder(dim=args.dim)
        )
        sparse = bm25_encoder()
        use_reranker = args.rerank and args.rerank_depth > 0
        reranker = bge_reranker(use_fp16=args.fp16) if use_reranker else None
        client = make_client(args.index_path, args.qdrant_url)
        if client is None:
            from qdrant_client import QdrantClient

            client = QdrantClient(":memory:")
        result = replay_benchmark(
            client,
            replay_events,
            embedder,
            sparse,
            text_mode=text_label,
            config=args.config,
            limit=args.limit,
            prefetch_limit=args.prefetch_limit,
            reranker=reranker,
            rerank_depth=args.rerank_depth,
            collection=args.collection,
            seed_events=seed_events,
            seed_dense=seed_dense,
            warmup=args.warmup,
            upsert=not args.no_upsert,
        )
        output = format_replay_benchmark(result)
        print(output)
        if args.out is not None:
            args.out.write_text(output + "\n", encoding="utf-8")
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the causal dedup or replay latency command-line interface."""
    parser = argparse.ArgumentParser(description="Causal dedup and replay latency benchmarks")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dedup = subparsers.add_parser("dedup", help="Evaluate causal streaming deduplication")
    dedup.add_argument("--events", required=True, type=Path, help="Path to Event JSONL")
    dedup.add_argument(
        "--embeddings",
        required=True,
        type=Path,
        help="Vectors saved by semtriage.baseline --save-embeddings",
    )
    dedup.add_argument("--threshold", type=float, default=DEFAULT_DEDUP_THRESHOLD)
    dedup.add_argument("--split", choices=("test", "all"), default="test")
    dedup.add_argument("--train-fraction", type=float, default=DEFAULT_TRAIN_FRACTION)
    dedup.add_argument("--offline-baseline-f1", type=float)
    dedup.add_argument("--out", type=Path)

    latency = subparsers.add_parser("latency", help="Benchmark deterministic replay latency")
    latency.add_argument("--events", required=True, type=Path, help="Path to Event JSONL")
    latency.add_argument("--embedder", choices=("hashing", "bge-m3"), default="hashing")
    latency.add_argument("--dim", type=_positive_int, default=256)
    latency.add_argument("--fp16", action="store_true")
    latency.add_argument("--text-mode", choices=("truncate", "lead", "full"))
    latency.add_argument("--max-chars", type=_positive_int)
    latency.add_argument(
        "--config",
        choices=("dense", "bm25", "hybrid", "hybrid+cwe"),
        default="hybrid",
    )
    latency.add_argument("--limit", type=_positive_int, default=10)
    latency.add_argument("--prefetch-limit", type=_positive_int, default=100)
    latency.add_argument("--rerank", action="store_true")
    latency.add_argument("--rerank-depth", type=_non_negative_int, default=50)
    latency.add_argument("--max-events", type=_positive_int, default=100)
    latency.add_argument("--warmup", type=_non_negative_int, default=1)
    latency.add_argument("--no-upsert", action="store_true")
    latency.add_argument("--seed-embeddings", type=Path)
    latency.add_argument("--train-fraction", type=float, default=DEFAULT_TRAIN_FRACTION)
    target = latency.add_mutually_exclusive_group()
    target.add_argument("--qdrant-url")
    target.add_argument("--index-path", type=Path)
    latency.add_argument("--collection", default="events")
    latency.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    if not args.events.is_file():
        parser.error(f"events file not found: {args.events}")
    if getattr(args, "embeddings", None) is not None and not args.embeddings.is_file():
        parser.error(f"embeddings file not found: {args.embeddings}")
    if getattr(args, "seed_embeddings", None) is not None and not args.seed_embeddings.is_file():
        parser.error(f"seed embeddings file not found: {args.seed_embeddings}")
    if args.out is not None and not args.out.parent.is_dir():
        parser.error(f"output directory does not exist: {args.out.parent}")
    if args.command == "dedup":
        return _run_dedup(args, parser)
    return _run_latency(args, parser)


__all__ = [
    "DEFAULT_DEDUP_THRESHOLD",
    "CausalDedupEval",
    "CausalDedupResult",
    "DedupLink",
    "ReplayBenchmarkResult",
    "StagePercentiles",
    "causal_dedup",
    "evaluate_causal_dedup",
    "format_causal_dedup",
    "format_replay_benchmark",
    "main",
    "replay_benchmark",
]


if __name__ == "__main__":
    raise SystemExit(main())
