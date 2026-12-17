from __future__ import annotations

from pathlib import Path

import pytest

from semtriage.models import Event
from semtriage.seed_demo import load_sample_events, seed_demo_index, wait_for_qdrant

SAMPLE_EVENTS = Path(__file__).resolve().parents[1] / "demo" / "sample_events.jsonl"


class _FlakyClient:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def get_collections(self) -> object:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("qdrant unavailable")
        return []


def test_sample_events_fixture_valid() -> None:
    events = load_sample_events(SAMPLE_EVENTS)
    assert len(events) == 50
    assert all(isinstance(event, Event) for event in events)
    ids = {event.event_id for event in events}
    assert "nvd:CVE-2026-110634" in ids
    assert "ghsa:GHSA-6wfj-92cw-88vg" in ids


def test_wait_for_qdrant_retries_and_times_out() -> None:
    flaky = _FlakyClient(failures=2)
    wait_for_qdrant(flaky, timeout_s=1.0, interval_s=0.0)
    assert flaky.calls == 3

    always_down = _FlakyClient(failures=10**9)
    with pytest.raises(TimeoutError, match="Qdrant did not become ready"):
        wait_for_qdrant(always_down, timeout_s=0.005, interval_s=0.0)


def test_seed_demo_index_and_triage_end_to_end() -> None:
    pytest.importorskip("qdrant_client")
    pytest.importorskip("fastembed")
    pytest.importorskip("fastapi")

    from fastapi.testclient import TestClient
    from qdrant_client import QdrantClient

    from semtriage.api import create_app
    from semtriage.index import IndexMeta, read_collection_meta

    events = load_sample_events(SAMPLE_EVENTS)
    query_event = next(e for e in events if e.event_id == "ghsa:GHSA-6wfj-92cw-88vg")

    client = QdrantClient(":memory:")
    seeded = seed_demo_index(SAMPLE_EVENTS, client=client, collection="events")
    assert seeded == 50
    assert read_collection_meta(client, collection="events") == IndexMeta(
        embedder="hashing-256",
        dense_dim=256,
        text_mode="truncate:1000",
        include_m3=False,
    )
    assert seed_demo_index(SAMPLE_EVENTS, client=client, collection="events") == 50

    with TestClient(create_app(client=client, api_key="demo-local-key")) as test_client:
        health = test_client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        response = test_client.post(
            "/triage",
            headers={"X-API-Key": "demo-local-key"},
            json={
                "event": query_event.model_dump(mode="json"),
                "config": "hybrid",
                "limit": 10,
            },
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["event_id"] == "ghsa:GHSA-6wfj-92cw-88vg"
        assert "nvd:CVE-2026-110634" in [hit["event_id"] for hit in payload["hits"]]
