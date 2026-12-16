"""Retrieval configurations for the local advisory index."""

from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    HasIdCondition,
    MatchAny,
    MatchValue,
    Prefetch,
    Range,
    SparseVector,
)

from semtriage.index import published_us
from semtriage.models import Event

CONFIGS = ("dense", "bm25", "hybrid", "hybrid+cwe", "m3-sparse", "m3-hybrid")
M3_CONFIGS = ("m3-sparse", "m3-hybrid")
SPARSE_FIELDS = {
    "bm25": "bm25",
    "hybrid": "bm25",
    "hybrid+cwe": "bm25",
    "m3-sparse": "m3",
    "m3-hybrid": "m3",
}


@dataclass(frozen=True, slots=True)
class Hit:
    """One retrieved event with its score and optional payload text."""

    event_id: str
    score: float
    text: str | None = None


def _effective_prefetch(limit: int, prefetch_limit: int | None) -> int:
    """Validate retrieval depths and return the prefetch depth to use."""
    if limit < 1:
        raise ValueError(f"limit must be positive, got {limit}")
    if prefetch_limit is not None and prefetch_limit < 1:
        raise ValueError(f"prefetch_limit must be positive, got {prefetch_limit}")
    return limit if prefetch_limit is None else prefetch_limit


def retrieve_hits(
    client: QdrantClient,
    query: Event,
    dense_vector: np.ndarray,
    sparse_vector: tuple[list[int], list[float]],
    config: str,
    *,
    limit: int = 100,
    prefetch_limit: int | None = None,
    collection: str = "events",
    point_id: int | str | None = None,
    with_text: bool = False,
) -> list[Hit]:
    """Retrieve scored events best first using the requested configuration."""
    if config not in CONFIGS:
        raise ValueError(f"unknown retrieval config: {config}")
    effective_prefetch = _effective_prefetch(limit, prefetch_limit)

    published_at = published_us(query.published)
    must = [FieldCondition(key="published", range=Range(lte=published_at))]
    if point_id is not None:
        must_not = [HasIdCondition(has_id=[point_id])]
    else:
        must_not = [FieldCondition(key="event_id", match=MatchValue(value=query.event_id))]

    if config == "hybrid+cwe" and query.cwe_ids:
        must.append(
            FieldCondition(
                key="cwe_ids",
                match=MatchAny(any=list(query.cwe_ids)),
            )
        )

    query_filter = Filter(must=must, must_not=must_not)
    payload_fields = ["event_id", "text"] if with_text else ["event_id"]

    def to_hits(result) -> list[Hit]:
        return [
            Hit(
                event_id=point.payload["event_id"],
                score=float(point.score),
                text=point.payload.get("text") if with_text else None,
            )
            for point in result.points
        ]

    if config == "dense":
        result = client.query_points(
            collection,
            query=dense_vector.tolist(),
            using="dense",
            query_filter=query_filter,
            limit=limit,
            with_payload=payload_fields,
        )
        return to_hits(result)

    sparse_field = SPARSE_FIELDS[config]
    sparse_indices, sparse_values = sparse_vector
    if not sparse_indices:
        if config in ("bm25", "m3-sparse"):
            return []
        prefetch = [
            Prefetch(
                query=dense_vector.tolist(),
                using="dense",
                filter=query_filter,
                limit=effective_prefetch,
            )
        ]
    else:
        sparse = SparseVector(indices=sparse_indices, values=sparse_values)
        if config in ("bm25", "m3-sparse"):
            result = client.query_points(
                collection,
                query=sparse,
                using=sparse_field,
                query_filter=query_filter,
                limit=limit,
                with_payload=payload_fields,
            )
            return to_hits(result)
        prefetch = [
            Prefetch(
                query=dense_vector.tolist(),
                using="dense",
                filter=query_filter,
                limit=effective_prefetch,
            ),
            Prefetch(
                query=sparse,
                using=sparse_field,
                filter=query_filter,
                limit=effective_prefetch,
            ),
        ]

    result = client.query_points(
        collection,
        prefetch=prefetch,
        query=FusionQuery(fusion=Fusion.RRF),
        query_filter=query_filter,
        limit=limit,
        with_payload=payload_fields,
    )
    return to_hits(result)


def retrieve(
    client: QdrantClient,
    query: Event,
    dense_vector: np.ndarray,
    sparse_vector: tuple[list[int], list[float]],
    config: str,
    *,
    limit: int = 100,
    prefetch_limit: int | None = None,
    collection: str = "events",
    point_id: int | str | None = None,
) -> list[str]:
    """Retrieve event ids best first using the requested configuration."""
    hits = retrieve_hits(
        client,
        query,
        dense_vector,
        sparse_vector,
        config,
        limit=limit,
        prefetch_limit=prefetch_limit,
        collection=collection,
        point_id=point_id,
        with_text=False,
    )
    return [hit.event_id for hit in hits]
