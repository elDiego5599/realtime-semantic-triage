"""Online single-event triage against the local advisory index."""

import math
import time
from dataclasses import dataclass

from qdrant_client import QdrantClient

from semtriage.embed import Embedder
from semtriage.index import (
    SparseEncoder,
    event_point_id,
    read_collection_meta,
    upsert_events,
)
from semtriage.models import Event
from semtriage.rerank import Scorer
from semtriage.retrieve import (
    CONFIGS,
    M3_CONFIGS,
    SPARSE_FIELDS,
    Hit,
    retrieve_hits,
)
from semtriage.sparse_cache import Sparse
from semtriage.text_mode import build_text, parse_text_mode_label


@dataclass(frozen=True, slots=True)
class StageTimings:
    """Per-stage monotonic timings for one triage call, in milliseconds.

    `total_ms` covers the full call after argument validation, including
    collection metadata verification and all four execution stages.
    """

    encode_ms: float
    retrieve_ms: float
    rerank_ms: float
    upsert_ms: float
    total_ms: float


@dataclass(frozen=True, slots=True)
class TriageResult:
    """Outcome of triaging one event against the index."""

    event_id: str
    hits: tuple[Hit, ...]
    reranked: bool
    upserted: bool
    timings: StageTimings | None = None


def _encode_one(sparse: SparseEncoder, text: str) -> Sparse:
    """Encode one text, rejecting encoders that do not return exactly one vector."""
    encoded = sparse([text])
    if len(encoded) != 1:
        raise ValueError(f"sparse encoder returned {len(encoded)} vectors for one text")
    return encoded[0]


def query_event(
    client: QdrantClient,
    event: Event,
    embedder: Embedder,
    sparse: SparseEncoder,
    *,
    config: str = "hybrid",
    limit: int = 10,
    prefetch_limit: int = 100,
    reranker: Scorer | None = None,
    rerank_depth: int = 50,
    collection: str = "events",
    upsert: bool = False,
    m3_vector: Sparse | None = None,
    wait: bool = True,
) -> TriageResult:
    """Retrieve similar prior events for one event, optionally indexing it."""
    if limit < 1:
        raise ValueError(f"limit must be positive, got {limit}")
    if prefetch_limit < 1:
        raise ValueError(f"prefetch_limit must be positive, got {prefetch_limit}")
    if rerank_depth < 0:
        raise ValueError(f"rerank_depth must be non-negative, got {rerank_depth}")
    if config not in CONFIGS:
        raise ValueError(f"unknown retrieval config: {config}")

    t_total = time.perf_counter_ns()
    meta = read_collection_meta(client, collection=collection)
    if embedder.name != meta.embedder or embedder.dim != meta.dense_dim:
        raise ValueError(
            f"embedder {embedder.name}/{embedder.dim} does not match index "
            f"{meta.embedder}/{meta.dense_dim}"
        )
    if config in M3_CONFIGS:
        if not meta.include_m3:
            raise ValueError(f"config {config} requires an index with an m3 field")
        if m3_vector is None:
            raise ValueError(f"config {config} requires an m3 vector")
    if upsert:
        if meta.include_m3 and m3_vector is None:
            raise ValueError("index includes m3 vectors but no m3_vector was provided")
        if not meta.include_m3 and m3_vector is not None:
            raise ValueError("m3_vector provided but the index has no m3 field")

    t_encode = time.perf_counter_ns()
    text_mode, max_chars = parse_text_mode_label(meta.text_mode)
    query_text = build_text(event, text_mode, max_chars=max_chars)
    dense_vector = embedder.embed([query_text])[0]

    bm25_vector: Sparse | None = None
    if upsert or SPARSE_FIELDS.get(config) == "bm25":
        bm25_vector = _encode_one(sparse, query_text)
    query_sparse = m3_vector if config in M3_CONFIGS else bm25_vector or ([], [])
    encode_ms = (time.perf_counter_ns() - t_encode) / 1_000_000

    t_retrieve = time.perf_counter_ns()
    fetch_limit = max(limit, rerank_depth) if reranker is not None and rerank_depth > 0 else limit
    hits = retrieve_hits(
        client,
        event,
        dense_vector,
        query_sparse,
        config,
        limit=fetch_limit,
        prefetch_limit=prefetch_limit,
        collection=collection,
        point_id=event_point_id(event.event_id),
        with_text=True,
    )
    retrieve_ms = (time.perf_counter_ns() - t_retrieve) / 1_000_000

    final_hits = hits[:limit]
    reranked = False
    rerank_ms = 0.0
    if reranker is not None and rerank_depth > 0 and hits:
        t_rerank = time.perf_counter_ns()
        top = hits[:rerank_depth]
        pairs: list[tuple[str, str]] = []
        for hit in top:
            if hit.text is None:
                raise ValueError(f"payload text missing for rerank candidate: {hit.event_id}")
            pairs.append((query_text, hit.text))
        scores = reranker(pairs)
        if len(scores) != len(pairs):
            raise RuntimeError(f"reranker returned {len(scores)} scores for {len(pairs)} pairs")
        float_scores = [float(score) for score in scores]
        if not all(math.isfinite(score) for score in float_scores):
            raise RuntimeError("reranker returned a non-finite score")
        ordered = sorted(zip(top, float_scores, strict=True), key=lambda item: -item[1])
        final_hits = [
            Hit(event_id=hit.event_id, score=score, text=hit.text) for hit, score in ordered
        ] + hits[len(top) :]
        final_hits = final_hits[:limit]
        reranked = True
        rerank_ms = (time.perf_counter_ns() - t_rerank) / 1_000_000

    upsert_ms = 0.0
    if upsert:
        t_upsert = time.perf_counter_ns()
        assert bm25_vector is not None
        upsert_events(
            client,
            [event],
            dense_vector[None, :],
            [query_text],
            lambda _texts: [bm25_vector],
            meta=meta,
            collection=collection,
            m3=[m3_vector] if m3_vector is not None else None,
            wait=wait,
        )
        upsert_ms = (time.perf_counter_ns() - t_upsert) / 1_000_000

    total_ms = (time.perf_counter_ns() - t_total) / 1_000_000
    return TriageResult(
        event_id=event.event_id,
        hits=tuple(final_hits),
        reranked=reranked,
        upserted=upsert,
        timings=StageTimings(
            encode_ms=encode_ms,
            retrieve_ms=retrieve_ms,
            rerank_ms=rerank_ms,
            upsert_ms=upsert_ms,
            total_ms=total_ms,
        ),
    )
