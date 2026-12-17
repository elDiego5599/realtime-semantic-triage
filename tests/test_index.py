import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np
import pytest

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient  # noqa: E402

from semtriage.index import (  # noqa: E402
    META_POINT_ID,
    IndexMeta,
    build_index,
    delete_events,
    ensure_collection,
    event_point_id,
    published_us,
    read_collection_meta,
    upsert_events,
)
from semtriage.models import Event, Source  # noqa: E402


def make_event(
    source: Source,
    event_id: str,
    day: int,
    *,
    cwe: tuple[str, ...] = (),
    when: datetime | None = None,
) -> Event:
    when = when or datetime(2024, 1, day, tzinfo=UTC)
    return Event(
        event_id=f"{source.value}:{event_id}",
        source=source,
        source_id=event_id,
        published=when,
        modified=when,
        text="text",
        cve_ids=(),
        cwe_ids=cwe,
        ecosystems=(),
        packages=(),
        products=(),
        cna=None,
        severity=None,
    )


def fake_sparse(texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
    encoded = []
    for text in texts:
        indices = sorted({hash(token) % 1000 for token in text.split()})
        encoded.append((indices, [1.0] * len(indices)))
    return encoded


def make_events() -> list[Event]:
    return [
        make_event(Source.NVD, "one", 1, cwe=("CWE-79",)),
        make_event(Source.GHSA, "two", 2, cwe=("CWE-89", "CWE-79")),
        make_event(Source.NVD, "three", 3),
    ]


def make_dense(rows: int, dim: int = 4) -> np.ndarray:
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(rows, dim)).astype(np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def test_build_index_counts_points() -> None:
    client = QdrantClient(":memory:")
    events = make_events()
    build_index(client, events, make_dense(len(events)), ["a b", "b c", "d"], fake_sparse)
    assert client.count("events", exact=True).count == len(events)


def test_rebuild_recreates_collection() -> None:
    client = QdrantClient(":memory:")
    events = make_events()
    build_index(client, events, make_dense(len(events)), ["a b", "b c", "d"], fake_sparse)
    build_index(client, events[:1], make_dense(1), ["a"], fake_sparse)
    assert client.count("events", exact=True).count == 1


def test_payload_has_epoch_published() -> None:
    client = QdrantClient(":memory:")
    events = make_events()
    events[1] = make_event(
        Source.GHSA,
        "two",
        2,
        cwe=("CWE-89", "CWE-79"),
        when=datetime(2024, 1, 2, 0, 0, 0, 123456, tzinfo=UTC),
    )
    build_index(client, events, make_dense(len(events)), ["a b", "b c", "d"], fake_sparse)
    payload = client.retrieve("events", ids=[1])[0].payload
    assert payload == {
        "event_id": "ghsa:two",
        "source": "ghsa",
        "published": published_us(events[1].published),
        "cwe_ids": ["CWE-89", "CWE-79"],
    }
    assert payload["published"] % 1_000_000 == 123456


def test_stored_vectors_match_input() -> None:
    client = QdrantClient(":memory:")
    events = make_events()
    texts = ["a b", "b c", "d"]
    dense = make_dense(len(events))
    build_index(client, events, dense, texts, fake_sparse)
    vectors = client.retrieve("events", ids=[0], with_vectors=True)[0].vector
    np.testing.assert_allclose(vectors["dense"], dense[0], atol=1e-6)
    expected_indices, expected_values = fake_sparse([texts[0]])[0]
    assert vectors["bm25"].indices == expected_indices
    assert vectors["bm25"].values == expected_values


def test_length_mismatch_raises() -> None:
    client = QdrantClient(":memory:")
    events = make_events()
    with pytest.raises(ValueError):
        build_index(client, events, make_dense(2), ["a b", "b c", "d"], fake_sparse)
    with pytest.raises(ValueError):
        build_index(client, events, make_dense(3), ["a b", "b c"], fake_sparse)


def test_index_with_m3_stores_both_sparse_fields() -> None:
    client = QdrantClient(":memory:")
    events = make_events()
    m3 = [([1], [0.25]), ([2], [0.5]), ([1, 2], [0.3, 0.7])]
    build_index(
        client,
        events,
        make_dense(len(events)),
        ["a b", "b c", "d"],
        fake_sparse,
        m3=m3,
    )
    vectors = client.retrieve("events", ids=[0], with_vectors=True)[0].vector
    assert "bm25" in vectors
    assert vectors["m3"].indices == [1]
    assert vectors["m3"].values == [0.25]


def test_index_rejects_m3_length_mismatch() -> None:
    client = QdrantClient(":memory:")
    events = make_events()
    with pytest.raises(ValueError):
        build_index(
            client,
            events,
            make_dense(len(events)),
            ["a b", "b c", "d"],
            fake_sparse,
            m3=[([1], [0.25])],
        )


def test_event_point_id_is_deterministic_uuid5() -> None:
    first = event_point_id("nvd:CVE-2026-0001")
    second = event_point_id("nvd:CVE-2026-0001")
    other = event_point_id("ghsa:GHSA-aaaa-bbbb-cccc")
    assert first == second
    assert first != other
    assert uuid.UUID(first).version == 5
    assert str(uuid.UUID(first)) == first


def test_ensure_collection_creates_meta_sentinel_and_is_idempotent() -> None:
    client = QdrantClient(":memory:")
    meta = IndexMeta(embedder="hashing-4", dense_dim=4, text_mode="truncate:1000")
    ensure_collection(client, meta)

    loaded = read_collection_meta(client)
    assert loaded == meta

    sentinel = client.retrieve("events", ids=[META_POINT_ID])[0]
    assert "published" not in sentinel.payload

    events = make_events()[:1]
    upsert_events(client, events, make_dense(1), ["alpha"], fake_sparse, meta=meta)
    ensure_collection(client, meta)
    assert client.count("events", exact=True).count == 2  # 1 event + 1 sentinel


@pytest.mark.parametrize(
    "bad_meta",
    [
        IndexMeta(embedder="BAAI/bge-m3", dense_dim=4, text_mode="truncate:1000"),
        IndexMeta(embedder="hashing-4", dense_dim=8, text_mode="truncate:1000"),
        IndexMeta(embedder="hashing-4", dense_dim=4, text_mode="full"),
        IndexMeta(embedder="hashing-4", dense_dim=4, text_mode="truncate:1000", include_m3=True),
    ],
)
def test_ensure_collection_rejects_mismatched_meta(bad_meta: IndexMeta) -> None:
    client = QdrantClient(":memory:")
    meta = IndexMeta(embedder="hashing-4", dense_dim=4, text_mode="truncate:1000")
    ensure_collection(client, meta)
    with pytest.raises(ValueError):
        ensure_collection(client, bad_meta)


def test_ensure_collection_rejects_legacy_collection_without_sentinel() -> None:
    client = QdrantClient(":memory:")
    events = make_events()[:1]
    build_index(client, events, make_dense(1), ["a"], fake_sparse)
    meta = IndexMeta(embedder="hashing-4", dense_dim=4, text_mode="truncate:1000")
    with pytest.raises(ValueError):
        read_collection_meta(client)
    with pytest.raises(ValueError):
        ensure_collection(client, meta)


def test_upsert_events_is_incremental_and_idempotent() -> None:
    client = QdrantClient(":memory:")
    meta = IndexMeta(embedder="hashing-4", dense_dim=4, text_mode="truncate:1000")
    events = make_events()
    dense = make_dense(len(events))

    first_ids = upsert_events(
        client,
        events[:2],
        dense[:2],
        ["first text", "second text"],
        fake_sparse,
        meta=meta,
    )
    assert first_ids == [event_point_id(events[0].event_id), event_point_id(events[1].event_id)]
    assert client.count("events", exact=True).count == 3  # 2 events + 1 sentinel

    upsert_events(
        client,
        [events[1], events[2]],
        dense[1:],
        ["updated second", "third text"],
        fake_sparse,
        meta=meta,
    )
    assert client.count("events", exact=True).count == 4  # 3 events + 1 sentinel

    point = client.retrieve("events", ids=[event_point_id(events[1].event_id)])[0]
    assert point.payload == {
        "event_id": "ghsa:two",
        "source": "ghsa",
        "published": published_us(events[1].published),
        "cwe_ids": ["CWE-89", "CWE-79"],
        "text": "updated second",
    }


def test_upsert_events_handles_empty_and_validates_inputs() -> None:
    client = QdrantClient(":memory:")
    meta = IndexMeta(embedder="hashing-4", dense_dim=4, text_mode="truncate:1000")
    empty_ids = upsert_events(
        client, [], np.zeros((0, 4), dtype=np.float32), [], fake_sparse, meta=meta
    )
    assert empty_ids == []
    assert client.count("events", exact=True).count == 1  # sentinel only

    events = make_events()[:1]
    with pytest.raises(ValueError):
        upsert_events(client, events, make_dense(1, dim=8), ["a"], fake_sparse, meta=meta)
    with pytest.raises(ValueError):
        upsert_events(client, events, make_dense(1), ["a", "b"], fake_sparse, meta=meta)
    with pytest.raises(ValueError):
        upsert_events(
            client,
            events,
            make_dense(1),
            ["a"],
            fake_sparse,
            meta=meta,
            m3=[([1], [1.0])],
        )


def test_delete_events_removes_existing_points_and_preserves_sentinel() -> None:
    client = QdrantClient(":memory:")
    meta = IndexMeta(embedder="hashing-4", dense_dim=4, text_mode="truncate:1000")
    events = make_events()
    upsert_events(client, events, make_dense(len(events)), ["a", "b", "c"], fake_sparse, meta=meta)
    assert client.count("events", exact=True).count == 4

    deleted = delete_events(client, [events[0].event_id, "nvd:CVE-9999-0000"], wait=True)
    assert deleted == [event_point_id(events[0].event_id), event_point_id("nvd:CVE-9999-0000")]
    assert client.count("events", exact=True).count == 3
    assert client.retrieve("events", ids=[event_point_id(events[0].event_id)]) == []
    assert client.retrieve("events", ids=[event_point_id(events[1].event_id)]) != []
    assert client.retrieve("events", ids=[META_POINT_ID]) != []


def test_delete_events_empty_missing_collection_and_sentinel_guard() -> None:
    client = QdrantClient(":memory:")
    assert delete_events(client, [], collection="missing") == []

    with pytest.raises(ValueError):
        delete_events(client, ["nvd:CVE-2024-1"], collection="missing")

    meta = IndexMeta(embedder="hashing-4", dense_dim=4, text_mode="truncate:1000")
    ensure_collection(client, meta)
    with pytest.raises(ValueError):
        delete_events(client, ["__meta__"])
    assert client.retrieve("events", ids=[META_POINT_ID]) != []
