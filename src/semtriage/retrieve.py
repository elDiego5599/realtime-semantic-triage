"""Retrieval configurations for the local advisory index."""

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


def retrieve(
    client: QdrantClient,
    query: Event,
    dense_vector: np.ndarray,
    sparse_vector: tuple[list[int], list[float]],
    config: str,
    *,
    limit: int = 100,
    collection: str = "events",
    point_id: int | None = None,
) -> list[str]:
    """Retrieve event ids best first using the requested configuration."""
    if config not in CONFIGS:
        raise ValueError(f"unknown retrieval config: {config}")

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

    if config == "dense":
        result = client.query_points(
            collection,
            query=dense_vector.tolist(),
            using="dense",
            query_filter=query_filter,
            limit=limit,
            with_payload=["event_id"],
        )
        return [point.payload["event_id"] for point in result.points]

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
                limit=limit,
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
                with_payload=["event_id"],
            )
            return [point.payload["event_id"] for point in result.points]
        prefetch = [
            Prefetch(
                query=dense_vector.tolist(),
                using="dense",
                filter=query_filter,
                limit=limit,
            ),
            Prefetch(
                query=sparse,
                using=sparse_field,
                filter=query_filter,
                limit=limit,
            ),
        ]

    result = client.query_points(
        collection,
        prefetch=prefetch,
        query=FusionQuery(fusion=Fusion.RRF),
        query_filter=query_filter,
        limit=limit,
        with_payload=["event_id"],
    )
    return [point.payload["event_id"] for point in result.points]
