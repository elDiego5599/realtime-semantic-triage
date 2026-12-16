from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient  # noqa: E402

from semtriage.embed import HashingEmbedder  # noqa: E402
from semtriage.index import IndexMeta, ensure_collection, event_point_id, upsert_events  # noqa: E402
from semtriage.models import Event, Source  # noqa: E402
from semtriage.serve import StageTimings, TriageResult, query_event  # noqa: E402
from semtriage.text_mode import build_text  # noqa: E402


def make_event(
    source: Source,
    source_id: str,
    when: datetime,
    *,
    text: str,
    cwe_ids: tuple[str, ...] = (),
) -> Event:
    return Event(
        event_id=f"{source.value}:{source_id}",
        source=source,
        source_id=source_id,
        published=when,
        modified=when,
        text=text,
        cve_ids=(),
        cwe_ids=cwe_ids,
        ecosystems=(),
        packages=(),
        products=(),
        cna=None,
        severity=None,
    )


def fake_sparse(texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
    encoded = []
    for text in texts:
        tokens = sorted({sum(ord(ch) for ch in tok) % 997 for tok in text.lower().split()})
        encoded.append((tokens, [1.0] * len(tokens)))
    return encoded


def seed_index(
    events: Sequence[Event],
    embedder: HashingEmbedder,
    *,
    text_mode: str = "truncate:1000",
    omit_text: bool = False,
) -> QdrantClient:
    client = QdrantClient(":memory:")
    meta = IndexMeta(embedder=embedder.name, dense_dim=embedder.dim, text_mode=text_mode)
    ensure_collection(client, meta)
    texts = [build_text(event, "truncate", max_chars=1000) for event in events]
    dense = embedder.embed(texts)
    upsert_events(client, events, dense, texts, fake_sparse, meta=meta)
    if omit_text:
        for event in events:
            client.delete_payload("events", keys=["text"], points=[event_point_id(event.event_id)])
    return client


def test_query_event_hybrid_temporal_and_self_exclusion() -> None:
    t0 = datetime(2026, 10, 10, 12, 0, 0, 500000, tzinfo=UTC)
    prior_match = make_event(
        Source.NVD,
        "CVE-2026-1001",
        t0 - timedelta(microseconds=1),
        text="Heap buffer overflow in widget parser allows remote crash",
    )
    later_subsecond = make_event(
        Source.NVD,
        "CVE-2026-1002",
        t0 + timedelta(microseconds=1),
        text="Heap buffer overflow in widget parser allows remote crash",
    )
    query = make_event(
        Source.GHSA,
        "GHSA-aaaa-bbbb-cccc",
        t0,
        text="CVE-2026-1001 heap buffer overflow in widget parser remote crash",
    )
    embedder = HashingEmbedder(dim=16)
    client = seed_index([prior_match, later_subsecond, query], embedder)

    result = query_event(client, query, embedder, fake_sparse, limit=5, prefetch_limit=20)
    assert isinstance(result, TriageResult)
    assert result.event_id == query.event_id
    assert result.reranked is False
    assert result.upserted is False
    assert [hit.event_id for hit in result.hits] == [prior_match.event_id]
    assert result.hits[0].text is not None


def test_query_event_fails_closed_on_embedder_mismatch() -> None:
    t0 = datetime(2026, 10, 10, 12, 0, 0, tzinfo=UTC)
    doc = make_event(Source.NVD, "CVE-2026-1001", t0, text="Buffer overflow in parser")
    client = seed_index([doc], HashingEmbedder(dim=16))

    with pytest.raises(ValueError):
        query_event(client, doc, HashingEmbedder(dim=32), fake_sparse)

    renamed = HashingEmbedder(dim=16)
    renamed.name = "other-embedder"
    with pytest.raises(ValueError):
        query_event(client, doc, renamed, fake_sparse)


def test_query_event_m3_checks_fail_before_encoding() -> None:
    t0 = datetime(2026, 10, 10, 12, 0, 0, tzinfo=UTC)
    doc = make_event(Source.NVD, "CVE-2026-1001", t0, text="Buffer overflow in parser")

    class SpyEmbedder(HashingEmbedder):
        def __init__(self, dim: int = 16) -> None:
            super().__init__(dim=dim)
            self.calls = 0

        def embed(self, texts: Sequence[str]):
            self.calls += 1
            return super().embed(texts)

    embedder = SpyEmbedder(dim=16)
    no_m3_client = seed_index([doc], embedder)
    embedder.calls = 0

    with pytest.raises(ValueError):
        query_event(
            no_m3_client, doc, embedder, fake_sparse, config="m3-hybrid", m3_vector=([1], [1.0])
        )
    with pytest.raises(ValueError):
        query_event(no_m3_client, doc, embedder, fake_sparse, upsert=True, m3_vector=([1], [1.0]))
    assert embedder.calls == 0

    m3_client = QdrantClient(":memory:")
    m3_meta = IndexMeta(
        embedder=embedder.name, dense_dim=16, text_mode="truncate:1000", include_m3=True
    )
    ensure_collection(m3_client, m3_meta)
    with pytest.raises(ValueError):
        query_event(m3_client, doc, embedder, fake_sparse, upsert=True, m3_vector=None)
    assert embedder.calls == 0


def test_query_event_rerank_reorders_and_caps_by_limit() -> None:
    t0 = datetime(2026, 10, 10, 12, 0, 0, tzinfo=UTC)
    d1 = make_event(Source.NVD, "CVE-2026-1001", t0 - timedelta(days=2), text="alpha shared term")
    d2 = make_event(Source.NVD, "CVE-2026-1002", t0 - timedelta(days=1), text="beta special target")
    d3 = make_event(Source.NVD, "CVE-2026-1003", t0 - timedelta(days=3), text="gamma other bug")
    query = make_event(Source.GHSA, "GHSA-1111-2222-3333", t0, text="alpha shared bug")
    embedder = HashingEmbedder(dim=16)
    client = seed_index([d1, d2, d3], embedder)

    seen_pairs: list[tuple[str, str]] = []

    def fake_reranker(pairs: Sequence[tuple[str, str]]) -> list[float]:
        seen_pairs.extend(pairs)
        return [10.0 if "special target" in doc else 1.0 for _, doc in pairs]

    result = query_event(
        client,
        query,
        embedder,
        fake_sparse,
        limit=2,
        prefetch_limit=10,
        reranker=fake_reranker,
        rerank_depth=3,
    )
    assert result.reranked is True
    assert len(seen_pairs) == 3
    assert len(result.hits) == 2
    assert result.hits[0].event_id == d2.event_id
    assert result.hits[0].score == 10.0


def test_query_event_rerank_validates_payload_text_and_scorer_output() -> None:
    t0 = datetime(2026, 10, 10, 12, 0, 0, tzinfo=UTC)
    doc = make_event(Source.NVD, "CVE-2026-1001", t0 - timedelta(days=1), text="alpha parser bug")
    query = make_event(Source.GHSA, "GHSA-1111-2222-3333", t0, text="alpha parser bug")
    embedder = HashingEmbedder(dim=16)

    missing_text_client = seed_index([doc], embedder, omit_text=True)
    with pytest.raises(ValueError):
        query_event(
            missing_text_client,
            query,
            embedder,
            fake_sparse,
            reranker=lambda pairs: [0.5] * len(pairs),
        )

    valid_client = seed_index([doc], embedder)
    with pytest.raises(RuntimeError):
        query_event(valid_client, query, embedder, fake_sparse, reranker=lambda _pairs: [])
    with pytest.raises(RuntimeError):
        query_event(
            valid_client,
            query,
            embedder,
            fake_sparse,
            reranker=lambda pairs: [float("nan")] * len(pairs),
        )


def test_query_event_upsert_is_idempotent_and_searchable_afterwards() -> None:
    t0 = datetime(2026, 10, 10, 12, 0, 0, tzinfo=UTC)
    first = make_event(Source.NVD, "CVE-2026-2001", t0, text="SQL injection in query builder")
    second = make_event(
        Source.GHSA,
        "GHSA-2222-3333-4444",
        t0 + timedelta(hours=1),
        text="SQL injection in query builder",
    )
    embedder = HashingEmbedder(dim=16)
    client = QdrantClient(":memory:")
    meta = IndexMeta(embedder=embedder.name, dense_dim=16, text_mode="truncate:1000")
    ensure_collection(client, meta)

    res1 = query_event(client, first, embedder, fake_sparse, upsert=True)
    assert res1.upserted is True
    assert res1.hits == ()

    res2 = query_event(client, second, embedder, fake_sparse, upsert=True)
    assert [hit.event_id for hit in res2.hits] == [first.event_id]

    res1_again = query_event(client, first, embedder, fake_sparse, upsert=True)
    assert first.event_id not in [hit.event_id for hit in res1_again.hits]
    assert client.count("events", exact=True).count == 3  # 2 events + 1 sentinel


def test_query_event_validates_arguments() -> None:
    t0 = datetime(2026, 10, 10, 12, 0, 0, tzinfo=UTC)
    doc = make_event(Source.NVD, "CVE-2026-1001", t0, text="alpha")
    embedder = HashingEmbedder(dim=16)
    client = seed_index([doc], embedder)

    with pytest.raises(ValueError):
        query_event(client, doc, embedder, fake_sparse, limit=0)
    with pytest.raises(ValueError):
        query_event(client, doc, embedder, fake_sparse, prefetch_limit=0)
    with pytest.raises(ValueError):
        query_event(client, doc, embedder, fake_sparse, rerank_depth=-1)
    with pytest.raises(ValueError):
        query_event(client, doc, embedder, fake_sparse, config="invalid")


def test_query_event_records_stage_timings() -> None:
    import math

    t0 = datetime(2026, 10, 10, 12, 0, 0, tzinfo=UTC)
    doc = make_event(Source.NVD, "CVE-2026-1001", t0 - timedelta(days=1), text="alpha parser bug")
    query = make_event(Source.GHSA, "GHSA-1111-2222-3333", t0, text="alpha parser bug")
    embedder = HashingEmbedder(dim=16)
    client = seed_index([doc], embedder)

    no_rerank = query_event(client, query, embedder, fake_sparse, upsert=False)
    assert isinstance(no_rerank.timings, StageTimings)
    t_plain = no_rerank.timings
    values_plain = (
        t_plain.encode_ms,
        t_plain.retrieve_ms,
        t_plain.rerank_ms,
        t_plain.upsert_ms,
        t_plain.total_ms,
    )
    assert all(math.isfinite(val) and val >= 0.0 for val in values_plain)
    assert t_plain.rerank_ms == 0.0
    assert t_plain.upsert_ms == 0.0
    assert t_plain.total_ms >= (
        t_plain.encode_ms + t_plain.retrieve_ms + t_plain.rerank_ms + t_plain.upsert_ms
    )

    rerank_upsert = query_event(
        client,
        query,
        embedder,
        fake_sparse,
        reranker=lambda pairs: [1.0 for _ in pairs],
        upsert=True,
    )
    assert isinstance(rerank_upsert.timings, StageTimings)
    t_full = rerank_upsert.timings
    values_full = (
        t_full.encode_ms,
        t_full.retrieve_ms,
        t_full.rerank_ms,
        t_full.upsert_ms,
        t_full.total_ms,
    )
    assert all(math.isfinite(val) and val >= 0.0 for val in values_full)
    assert t_full.rerank_ms >= 0.0
    assert t_full.upsert_ms >= 0.0
    assert t_full.total_ms >= (
        t_full.encode_ms + t_full.retrieve_ms + t_full.rerank_ms + t_full.upsert_ms
    )
