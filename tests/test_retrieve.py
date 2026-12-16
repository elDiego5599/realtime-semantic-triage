from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient  # noqa: E402

from semtriage.index import (  # noqa: E402
    META_POINT_ID,
    IndexMeta,
    build_index,
    event_point_id,
    upsert_events,
)
from semtriage.models import Event, Source  # noqa: E402
from semtriage.retrieve import CONFIGS, Hit, retrieve, retrieve_hits  # noqa: E402


def make_event(
    event_id: str,
    day: int,
    *,
    cwe_ids: tuple[str, ...] = (),
    hour: int = 0,
    when: datetime | None = None,
) -> Event:
    when = when or datetime(2024, 1, day, hour, tzinfo=UTC)
    return Event(
        event_id=event_id,
        source=Source.NVD,
        source_id=event_id,
        published=when,
        modified=when,
        text="text",
        cve_ids=(),
        cwe_ids=cwe_ids,
        ecosystems=(),
        packages=(),
        products=(),
        cna=None,
        severity=None,
    )


def fake_sparse(texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
    vocabulary = {"alpha": 1, "beta": 2, "gamma": 3}
    encoded = []
    for text in texts:
        indices = sorted({vocabulary[word] for word in text.lower().split() if word in vocabulary})
        encoded.append((indices, [1.0] * len(indices)))
    return encoded


@pytest.fixture
def retrieval_setup() -> tuple[QdrantClient, list[Event], np.ndarray]:
    events = [
        make_event("nvd:self", 3, cwe_ids=("CWE-79",)),
        make_event("nvd:dense", 2, cwe_ids=("CWE-79",)),
        make_event("nvd:sparse", 1, cwe_ids=("CWE-89",)),
        make_event("nvd:future", 4, cwe_ids=("CWE-79",)),
    ]
    dense = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.8, 0.2],
        ],
        dtype=np.float32,
    )
    client = QdrantClient(":memory:")
    build_index(
        client,
        events,
        dense,
        ["gamma", "beta", "alpha", "gamma"],
        fake_sparse,
    )
    return client, events, dense


def test_dense_ranks_nearest_first(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    hits = retrieve(client, events[0], dense[0], ([1], [1.0]), "dense", limit=10)
    assert hits == ["nvd:dense", "nvd:sparse"]


def test_bm25_ranks_token_overlap_first(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    hits = retrieve(client, events[0], dense[0], ([1], [1.0]), "bm25", limit=10)
    assert hits == ["nvd:sparse"]


def test_hybrid_contains_both_top_hits(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    hits = retrieve(client, events[0], dense[0], ([1], [1.0]), "hybrid", limit=10)
    assert "nvd:dense" in hits
    assert "nvd:sparse" in hits


def test_date_rule_allows_same_time_excludes_self(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    query = make_event("nvd:self", 3, hour=12)
    dense_query = np.array([1.0, 0.0], dtype=np.float32)
    hits = retrieve(client, query, dense_query, ([1], [1.0]), "dense", limit=10)
    assert "nvd:self" not in hits
    assert "nvd:dense" in hits
    assert "nvd:future" not in hits


def test_subsecond_published_filter_excludes_later_in_same_second() -> None:
    query_time = datetime(2024, 1, 3, 12, 0, 0, 250000, tzinfo=UTC)
    events = [
        make_event("nvd:earlier", 2, when=query_time - timedelta(milliseconds=250)),
        make_event("nvd:later", 4, when=query_time + timedelta(milliseconds=500)),
    ]
    dense = np.eye(len(events), dtype=np.float32)
    client = QdrantClient(":memory:")
    build_index(client, events, dense, ["alpha", "beta"], fake_sparse)
    query = make_event("nvd:query", 3, when=query_time)
    hits = retrieve(
        client,
        query,
        np.array([1.0, 0.0], dtype=np.float32),
        ([1], [1.0]),
        "dense",
        limit=10,
    )
    assert hits == ["nvd:earlier"]


def test_has_id_condition_excludes_point_id(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    query = make_event("nvd:query", 3)
    plain = retrieve(client, query, dense[0], ([1], [1.0]), "dense", limit=10)
    excluded = retrieve(client, query, dense[0], ([1], [1.0]), "dense", limit=10, point_id=0)
    assert "nvd:self" in plain
    assert "nvd:self" not in excluded
    assert excluded == [hit for hit in plain if hit != "nvd:self"]


def test_hybrid_rrf_order_differs_from_single_lists() -> None:
    events = [
        make_event("nvd:d1", 1),
        make_event("nvd:d2", 2),
        make_event("nvd:d4", 3),
        make_event("nvd:d5", 4),
        make_event("nvd:d6", 5),
        make_event("nvd:d3", 6),
    ]
    dense = np.array(
        [
            [1.0, 0.0],
            [0.95, 0.3],
            [0.9, 0.4],
            [0.85, 0.5],
            [0.8, 0.6],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    client = QdrantClient(":memory:")
    build_index(client, events, dense, ["", "beta", "gamma", "", "", "alpha"], fake_sparse)
    query = make_event("nvd:query", 7)
    sparse_query = ([1, 2, 3], [100.0, 2.0, 1.0])
    dense_hits = retrieve(client, query, dense[0], sparse_query, "dense", limit=10)
    bm25_hits = retrieve(client, query, dense[0], sparse_query, "bm25", limit=10)
    hybrid_hits = retrieve(client, query, dense[0], sparse_query, "hybrid", limit=10)
    assert dense_hits == ["nvd:d1", "nvd:d2", "nvd:d4", "nvd:d5", "nvd:d6", "nvd:d3"]
    assert bm25_hits == ["nvd:d3", "nvd:d2", "nvd:d4"]
    assert hybrid_hits == ["nvd:d2", "nvd:d3", "nvd:d1", "nvd:d4", "nvd:d5", "nvd:d6"]


def test_cwe_filter_keeps_only_shared_cwe(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    query = make_event("nvd:query", 3, cwe_ids=("CWE-89",))
    hits = retrieve(client, query, dense[0], ([1], [1.0]), "hybrid+cwe", limit=10)
    assert hits == ["nvd:sparse"]


def test_cwe_filter_skips_queries_without_cwe(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    query = make_event("nvd:query", 3)
    plain = retrieve(client, query, dense[0], ([1], [1.0]), "hybrid", limit=10)
    filtered = retrieve(client, query, dense[0], ([1], [1.0]), "hybrid+cwe", limit=10)
    assert filtered == plain


def test_unknown_config_raises(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    assert CONFIGS == (
        "dense",
        "bm25",
        "hybrid",
        "hybrid+cwe",
        "m3-sparse",
        "m3-hybrid",
    )
    with pytest.raises(ValueError):
        retrieve(client, events[0], dense[0], ([1], [1.0]), "unknown")


def test_bm25_empty_query_returns_empty(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    assert retrieve(client, events[0], dense[0], ([], []), "bm25", limit=10) == []


def test_hybrid_with_empty_sparse_equals_dense_order(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    dense_hits = retrieve(client, events[0], dense[0], ([], []), "dense", limit=10)
    hybrid_hits = retrieve(client, events[0], dense[0], ([], []), "hybrid", limit=10)
    assert hybrid_hits == dense_hits


def test_limit_caps_results(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    hits = retrieve(client, events[0], dense[0], ([1], [1.0]), "dense", limit=1)
    assert len(hits) == 1


def test_m3_config_without_m3_field_raises(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    with pytest.raises(Exception):  # noqa: B017
        retrieve(client, events[0], dense[0], ([1], [1.0]), "m3-sparse", limit=10)


def test_m3_sparse_ranks_weight_overlap_first(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    build_index(
        client,
        events,
        dense,
        ["gamma", "alpha", "alpha beta", "gamma"],
        fake_sparse,
        m3=[([1], [1.0]), ([2], [2.0]), ([1], [1.0]), ([1], [1.0])],
    )

    bm25_hits = retrieve(client, events[0], dense[0], ([1, 2], [1.0, 1.0]), "bm25", limit=10)
    m3_hits = retrieve(
        client,
        events[0],
        dense[0],
        ([1, 2], [1.0, 2.0]),
        "m3-sparse",
        limit=10,
    )

    assert bm25_hits == ["nvd:sparse", "nvd:dense"]
    assert m3_hits == ["nvd:dense", "nvd:sparse"]


def test_empty_m3_query_sparse_empty_and_hybrid_dense(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    build_index(
        client,
        events,
        dense,
        ["gamma", "beta", "alpha", "gamma"],
        fake_sparse,
        m3=[([], []), ([], []), ([], []), ([], [])],
    )

    dense_hits = retrieve(client, events[0], dense[0], ([], []), "dense", limit=10)
    assert retrieve(client, events[0], dense[0], ([], []), "m3-sparse", limit=10) == []
    assert retrieve(client, events[0], dense[0], ([], []), "m3-hybrid", limit=10) == dense_hits


def test_m3_sparse_and_hybrid_use_m3_field(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    build_index(
        client,
        events,
        dense,
        ["gamma", "beta", "alpha", "gamma"],
        fake_sparse,
        m3=[([1], [1.0]), ([2], [1.0]), ([1], [1.0]), ([1], [1.0])],
    )
    bm25 = retrieve(client, events[0], dense[0], ([1], [1.0]), "bm25", limit=10)
    hybrid = retrieve(client, events[0], dense[0], ([2], [1.0]), "m3-hybrid", limit=10)
    assert bm25 == ["nvd:sparse"]
    assert hybrid == ["nvd:dense", "nvd:sparse"]


def test_retrieve_hits_with_text_and_uuid5_self_exclusion_skips_sentinel() -> None:
    client = QdrantClient(":memory:")
    meta = IndexMeta(embedder="hashing-2", dense_dim=2, text_mode="truncate:1000")
    events = [
        make_event("nvd:self", 3, cwe_ids=("CWE-79",)),
        make_event("nvd:earlier", 2, cwe_ids=("CWE-79",)),
        make_event("nvd:future", 4, cwe_ids=("CWE-79",)),
    ]
    dense = np.array([[1.0, 0.0], [0.9, 0.1], [0.95, 0.05]], dtype=np.float32)
    upsert_events(client, events, dense, ["gamma", "beta text", "future"], fake_sparse, meta=meta)

    hits = retrieve_hits(
        client,
        events[0],
        dense[0],
        ([1], [1.0]),
        "hybrid",
        limit=10,
        point_id=event_point_id(events[0].event_id),
        with_text=True,
    )
    assert [hit.event_id for hit in hits] == ["nvd:earlier"]
    assert META_POINT_ID not in [hit.event_id for hit in hits]
    assert hits[0].text == "beta text"
    assert isinstance(hits[0].score, float)

    without_text = retrieve_hits(
        client,
        events[0],
        dense[0],
        ([1], [1.0]),
        "hybrid",
        limit=10,
        point_id=event_point_id(events[0].event_id),
        with_text=False,
    )
    assert without_text == [Hit(event_id="nvd:earlier", score=hits[0].score, text=None)]


def test_retrieve_decouples_prefetch_limit_from_final_limit() -> None:
    calls: list[dict[str, object]] = []

    class FakePoint:
        def __init__(self, event_id: str, score: float, text: str) -> None:
            self.payload = {"event_id": event_id, "text": text}
            self.score = score

    class FakeResult:
        points = [FakePoint("nvd:one", 0.5, "doc one")]

    class FakeClient:
        def query_points(self, collection: str, **kwargs: object) -> FakeResult:
            calls.append({"collection": collection, **kwargs})
            return FakeResult()

    query = make_event("nvd:q", 3)
    dense = np.array([1.0, 0.0], dtype=np.float32)
    hits = retrieve_hits(
        FakeClient(),
        query,
        dense,
        ([1], [1.0]),
        "hybrid",
        limit=5,
        prefetch_limit=100,
        with_text=True,
    )
    assert len(hits) == 1
    assert calls[0]["limit"] == 5
    prefetch = calls[0]["prefetch"]
    assert len(prefetch) == 2
    assert all(item.limit == 100 for item in prefetch)
    assert set(calls[0]["with_payload"]) == {"event_id", "text"}


def test_retrieve_rejects_non_positive_prefetch_limit(
    retrieval_setup: tuple[QdrantClient, list[Event], np.ndarray],
) -> None:
    client, events, dense = retrieval_setup
    with pytest.raises(ValueError):
        retrieve(client, events[0], dense[0], ([1], [1.0]), "hybrid", limit=5, prefetch_limit=0)
