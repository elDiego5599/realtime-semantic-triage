"""Local Qdrant index over normalized advisory events."""

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from semtriage.models import Event
from semtriage.sparse_cache import Sparse
from semtriage.text_mode import parse_text_mode_label

SparseEncoder = Callable[[Sequence[str]], list[tuple[list[int], list[float]]]]

BATCH_SIZE = 1024

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

_MISSING_META = "collection metadata sentinel missing; rebuild collection"


def event_point_id(event_id: str) -> str:
    """Return the deterministic point id for an event."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"semtriage:{event_id}"))


META_POINT_ID: str = str(uuid.uuid5(uuid.NAMESPACE_URL, "semtriage:__meta__"))


def published_us(dt: datetime) -> int:
    """Convert an aware datetime to exact integer microseconds since Unix epoch."""
    return (dt.astimezone(UTC) - _EPOCH) // timedelta(microseconds=1)


@dataclass(frozen=True, slots=True)
class IndexMeta:
    """Identity of the index contents, recorded in the collection sentinel."""

    embedder: str
    dense_dim: int
    text_mode: str
    include_m3: bool = False

    def __post_init__(self) -> None:
        if not self.embedder:
            raise ValueError("embedder must be non-empty")
        if self.dense_dim < 1:
            raise ValueError("dense_dim must be positive")
        parse_text_mode_label(self.text_mode)


def bm25_encoder() -> SparseEncoder:
    """Return an encoder that maps texts to fastembed BM25 sparse vectors."""
    from fastembed import SparseTextEmbedding

    model = SparseTextEmbedding("Qdrant/bm25")

    def encode(texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
        return [(result.indices.tolist(), result.values.tolist()) for result in model.embed(texts)]

    return encode


def _create_collection(
    client: QdrantClient,
    collection: str,
    dense_dim: int,
    *,
    include_m3: bool,
) -> None:
    """Create a Qdrant collection with payload indexes for advisory events."""
    sparse_vectors_config = {"bm25": SparseVectorParams(modifier=Modifier.IDF)}
    if include_m3:
        sparse_vectors_config["m3"] = SparseVectorParams()
    client.create_collection(
        collection_name=collection,
        vectors_config={"dense": VectorParams(size=dense_dim, distance=Distance.COSINE)},
        sparse_vectors_config=sparse_vectors_config,
    )
    client.create_payload_index(collection, "published", PayloadSchemaType.INTEGER)
    client.create_payload_index(collection, "cwe_ids", PayloadSchemaType.KEYWORD)


def _upsert_batches(
    client: QdrantClient,
    collection: str,
    events: Sequence[Event],
    dense: np.ndarray,
    texts: Sequence[str],
    sparse: SparseEncoder,
    *,
    point_ids: Sequence[int | str],
    m3: Sequence[Sparse] | None = None,
    include_text: bool = False,
    wait: bool = False,
) -> None:
    """Encode sparse batches and upsert event points into Qdrant."""
    for start in range(0, len(events), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(events))
        sparse_vectors = sparse(texts[start:stop])
        if len(sparse_vectors) != stop - start:
            raise ValueError("sparse encoder returned a different number of vectors")
        points = []
        for row, (indices, values) in zip(range(start, stop), sparse_vectors, strict=True):
            vector: dict[str, list[float] | SparseVector] = {
                "dense": dense[row].tolist(),
                "bm25": SparseVector(indices=indices, values=values),
            }
            if m3 is not None:
                vector["m3"] = SparseVector(indices=m3[row][0], values=m3[row][1])
            payload = {
                "event_id": events[row].event_id,
                "source": events[row].source.value,
                "published": published_us(events[row].published),
                "cwe_ids": list(events[row].cwe_ids),
            }
            if include_text:
                payload["text"] = texts[row]
            points.append(PointStruct(id=point_ids[row], vector=vector, payload=payload))
        client.upsert(collection, points=points, wait=wait)


def build_index(
    client: QdrantClient,
    events: Sequence[Event],
    dense: np.ndarray,
    texts: Sequence[str],
    sparse: SparseEncoder,
    *,
    collection: str = "events",
    m3: Sequence[Sparse] | None = None,
) -> None:
    """Recreate the collection and upsert one point per event."""
    if not len(events) == dense.shape[0] == len(texts):
        raise ValueError(
            f"length mismatch: {len(events)} events, {dense.shape[0]} dense rows, "
            f"{len(texts)} texts"
        )
    if m3 is not None and len(m3) != len(events):
        raise ValueError(f"length mismatch: {len(events)} events, {len(m3)} m3 sparse rows")

    if client.collection_exists(collection):
        client.delete_collection(collection)
    _create_collection(client, collection, dense.shape[1], include_m3=m3 is not None)
    _upsert_batches(
        client,
        collection,
        events,
        dense,
        texts,
        sparse,
        point_ids=list(range(len(events))),
        m3=m3,
        include_text=False,
        wait=False,
    )


def read_collection_meta(client: QdrantClient, *, collection: str = "events") -> IndexMeta:
    """Read and validate the metadata sentinel and collection configuration."""
    if not client.collection_exists(collection):
        raise ValueError(f"collection {collection!r} does not exist")

    points = client.retrieve(collection, ids=[META_POINT_ID], with_payload=True)
    payload = points[0].payload if points else None
    if not payload:
        raise ValueError(_MISSING_META)

    try:
        embedder = payload["embedder"]
        dense_dim = payload["dense_dim"]
        text_mode = payload["text_mode"]
        include_m3 = payload.get("include_m3", False)
        if not isinstance(embedder, str) or not isinstance(text_mode, str):
            raise TypeError("bad metadata field types")
        if not isinstance(dense_dim, int) or isinstance(dense_dim, bool):
            raise TypeError("bad dense_dim type")
        if not isinstance(include_m3, bool):
            raise TypeError("bad include_m3 type")
        meta = IndexMeta(
            embedder=embedder,
            dense_dim=dense_dim,
            text_mode=text_mode,
            include_m3=include_m3,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(_MISSING_META) from exc

    params = client.get_collection(collection).config.params
    vectors = params.vectors if isinstance(params.vectors, dict) else {}
    dense = vectors.get("dense")
    if dense is None or dense.size != meta.dense_dim:
        raise ValueError(
            f"collection dense vector size does not match metadata "
            f"({dense.size if dense is not None else None} != {meta.dense_dim}); rebuild collection"
        )
    sparse_vectors = params.sparse_vectors or {}
    if "bm25" not in sparse_vectors:
        raise ValueError("collection bm25 sparse field is missing; rebuild collection")
    if ("m3" in sparse_vectors) != meta.include_m3:
        raise ValueError("collection m3 sparse field does not match metadata; rebuild collection")
    return meta


def ensure_collection(client: QdrantClient, meta: IndexMeta, *, collection: str = "events") -> None:
    """Create the collection with its metadata sentinel, or validate the existing one."""
    if client.collection_exists(collection):
        existing = read_collection_meta(client, collection=collection)
        if existing != meta:
            raise ValueError(
                f"index metadata mismatch: collection has {existing}, requested {meta}"
            )
        return

    _create_collection(client, collection, meta.dense_dim, include_m3=meta.include_m3)
    sentinel_vectors = {
        "dense": [0.0] * meta.dense_dim,
        "bm25": SparseVector(indices=[], values=[]),
    }
    if meta.include_m3:
        sentinel_vectors["m3"] = SparseVector(indices=[], values=[])
    client.upsert(
        collection,
        points=[
            PointStruct(
                id=META_POINT_ID,
                vector=sentinel_vectors,
                payload={
                    "embedder": meta.embedder,
                    "dense_dim": meta.dense_dim,
                    "text_mode": meta.text_mode,
                    "include_m3": meta.include_m3,
                },
            )
        ],
        wait=True,
    )


def upsert_events(
    client: QdrantClient,
    events: Sequence[Event],
    dense: np.ndarray,
    texts: Sequence[str],
    sparse: SparseEncoder,
    *,
    meta: IndexMeta,
    collection: str = "events",
    m3: Sequence[Sparse] | None = None,
    wait: bool = True,
) -> list[str]:
    """Incrementally upsert events and return their point ids in input order."""
    if dense.ndim != 2:
        raise ValueError("dense must be a 2-D array")
    if not len(events) == dense.shape[0] == len(texts):
        raise ValueError(
            f"length mismatch: {len(events)} events, {dense.shape[0]} dense rows, "
            f"{len(texts)} texts"
        )
    if dense.shape[1] != meta.dense_dim:
        raise ValueError(f"dense dimension {dense.shape[1]} does not match {meta.dense_dim}")
    if m3 is not None:
        if not meta.include_m3:
            raise ValueError("m3 vectors provided but the index has no m3 field")
        if len(m3) != len(events):
            raise ValueError(f"length mismatch: {len(events)} events, {len(m3)} m3 sparse rows")
    elif meta.include_m3 and events:
        raise ValueError("m3 vectors are required for an index with an m3 field")

    ensure_collection(client, meta, collection=collection)
    point_ids = [event_point_id(event.event_id) for event in events]
    _upsert_batches(
        client,
        collection,
        events,
        dense,
        texts,
        sparse,
        point_ids=point_ids,
        m3=m3,
        include_text=True,
        wait=wait,
    )
    return point_ids


def delete_events(
    client: QdrantClient,
    event_ids: Sequence[str],
    *,
    collection: str = "events",
    wait: bool = True,
) -> list[str]:
    """Delete event points by event id and return their point ids in input order."""
    if not event_ids:
        return []
    point_ids = [event_point_id(event_id) for event_id in event_ids]
    if META_POINT_ID in point_ids:
        raise ValueError("refusing to delete the metadata sentinel point")
    if not client.collection_exists(collection):
        raise ValueError(f"collection {collection!r} does not exist")
    client.delete(
        collection_name=collection,
        points_selector=PointIdsList(points=point_ids),
        wait=wait,
    )
    return point_ids
