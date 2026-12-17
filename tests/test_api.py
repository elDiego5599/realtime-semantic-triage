import json
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("qdrant_client")

from fastapi.testclient import TestClient  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

import semtriage.api as api_mod  # noqa: E402
from semtriage.api import create_app, main  # noqa: E402
from semtriage.diagnose import OllamaConfig  # noqa: E402
from semtriage.embed import HashingEmbedder  # noqa: E402
from semtriage.index import IndexMeta, ensure_collection, upsert_events  # noqa: E402
from semtriage.models import Event, Source  # noqa: E402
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


def fake_m3(texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
    encoded = []
    for text in texts:
        tokens = sorted({(sum(ord(ch) for ch in tok) + 1) % 997 for tok in text.lower().split()})
        encoded.append((tokens, [0.5] * len(tokens)))
    return encoded


def seed_index(
    events: Sequence[Event],
    embedder: HashingEmbedder,
    *,
    collection: str = "events",
    include_m3: bool = False,
    path: Path | None = None,
) -> QdrantClient:
    client = QdrantClient(path=str(path)) if path is not None else QdrantClient(":memory:")
    meta = IndexMeta(
        embedder=embedder.name,
        dense_dim=embedder.dim,
        text_mode="truncate:1000",
        include_m3=include_m3,
    )
    ensure_collection(client, meta, collection=collection)
    texts = [build_text(event, "truncate", max_chars=1000) for event in events]
    dense = embedder.embed(texts)
    m3_vectors = fake_m3(texts) if include_m3 else None
    upsert_events(
        client,
        events,
        dense,
        texts,
        fake_sparse,
        meta=meta,
        collection=collection,
        m3=m3_vectors,
    )
    return client


def _event_payload(event: Event) -> dict:
    return event.model_dump(mode="json")


def test_healthz_is_public_and_minimal() -> None:
    embedder = HashingEmbedder(dim=16)
    client = seed_index([], embedder)
    app = create_app(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        api_key="test-secret-key",
    )
    with TestClient(app) as http:
        resp = http.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_startup_fails_closed_when_api_key_empty_or_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder = HashingEmbedder(dim=16)
    client = seed_index([], embedder)
    monkeypatch.delenv("SEMTRIAGE_API_KEY", raising=False)

    with pytest.raises((ValueError, RuntimeError)):
        create_app(client=client, embedder=embedder, sparse=fake_sparse, api_key="")
    with pytest.raises((ValueError, RuntimeError)):
        create_app(client=client, embedder=embedder, sparse=fake_sparse, api_key="   ")

    app = create_app(client=client, embedder=embedder, sparse=fake_sparse)
    with pytest.raises((ValueError, RuntimeError)):
        with TestClient(app):
            pass


def test_startup_fails_on_missing_collection_or_missing_m3_encoder() -> None:
    embedder = HashingEmbedder(dim=16)
    empty_client = QdrantClient(":memory:")
    app_missing = create_app(
        client=empty_client,
        embedder=embedder,
        sparse=fake_sparse,
        api_key="secret",
    )
    with pytest.raises((ValueError, RuntimeError)):
        with TestClient(app_missing):
            pass

    m3_client = seed_index([], embedder, include_m3=True)
    app_no_m3 = create_app(
        client=m3_client,
        embedder=embedder,
        sparse=fake_sparse,
        m3_sparse=None,
        api_key="secret",
    )
    with pytest.raises((ValueError, RuntimeError)):
        with TestClient(app_no_m3):
            pass


def test_triage_requires_valid_api_key() -> None:
    t0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    prior = make_event(Source.NVD, "CVE-2026-1001", t0 - timedelta(minutes=1), text="Buffer flaw")
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", t0, text="Buffer flaw advisory")
    embedder = HashingEmbedder(dim=16)
    client = seed_index([prior], embedder)
    app = create_app(client=client, embedder=embedder, sparse=fake_sparse, api_key="secret-123")

    body = {"event": _event_payload(query)}
    with TestClient(app) as http:
        assert http.post("/triage", json=body).status_code == 401
        assert http.post("/triage", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
        ok = http.post("/triage", json=body, headers={"X-API-Key": "secret-123"})
    assert ok.status_code == 200


def test_diagnose_requires_valid_api_key() -> None:
    when = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", when, text="Advisory text")
    embedder = HashingEmbedder(dim=16)
    client = seed_index([], embedder)
    app = create_app(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        api_key="secret",
        ollama_config=OllamaConfig(),
    )
    with TestClient(app) as http:
        assert http.post("/diagnose", json={"event": _event_payload(query)}).status_code == 401
        assert (
            http.post(
                "/diagnose", json={"event": _event_payload(query)}, headers={"X-API-Key": "secret"}
            ).status_code
            == 200
        )


def test_diagnose_rejects_triage_only_options_and_invalid_bounds() -> None:
    when = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", when, text="Advisory text")
    empty_query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-dddd", when, text="   ")
    embedder = HashingEmbedder(dim=16)
    client = seed_index([], embedder)
    app = create_app(client=client, embedder=embedder, sparse=fake_sparse, api_key="secret")
    headers = {"X-API-Key": "secret"}
    with TestClient(app) as http:
        for field in ("upsert", "rerank", "rerank_depth"):
            response = http.post(
                "/diagnose",
                headers=headers,
                json={"event": _event_payload(query), field: True},
            )
            assert response.status_code == 422
        for bad_body in (
            {"event": _event_payload(query), "limit": 0},
            {"event": _event_payload(query), "limit": 21},
            {"event": _event_payload(query), "config": "unknown"},
            {"event": _event_payload(query), "config": "m3-hybrid"},
            {"event": _event_payload(empty_query)},
        ):
            assert http.post("/diagnose", headers=headers, json=bad_body).status_code == 422


def test_diagnose_degraded_preserves_hits_and_backend_error_returns_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    when = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    prior = make_event(
        Source.NVD, "CVE-2026-1001", when - timedelta(minutes=1), text="Heap overflow flaw"
    )
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", when, text="Heap overflow flaw")
    embedder = HashingEmbedder(dim=16)
    client = seed_index([prior], embedder)
    headers = {"X-API-Key": "secret"}

    # Empty index -> no_hits without calling Ollama
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: pytest.fail("Ollama must not be called"))
    ) as no_call_client:
        empty_app = create_app(
            client=seed_index([], embedder),
            embedder=embedder,
            sparse=fake_sparse,
            api_key="secret",
            ollama_http_client=no_call_client,
        )
        with TestClient(empty_app) as http:
            res_empty = http.post(
                "/diagnose", headers=headers, json={"event": _event_payload(query)}
            )
    assert res_empty.status_code == 200
    assert res_empty.json()["degraded"] is True
    assert res_empty.json()["reason"] == "no_hits"
    assert res_empty.json()["hits"] == []

    # Timeout and Ollama unavailable preserve retrieved hits
    for handler, expected_reason in (
        (lambda req: (_ for _ in ()).throw(httpx.ReadTimeout("slow", request=req)), "timeout"),
        (lambda _req: httpx.Response(503, text="down"), "ollama_unavailable"),
    ):
        with httpx.Client(transport=httpx.MockTransport(handler)) as ollama_client:
            app = create_app(
                client=client,
                embedder=embedder,
                sparse=fake_sparse,
                api_key="secret",
                ollama_http_client=ollama_client,
            )
            with TestClient(app) as http:
                res = http.post("/diagnose", headers=headers, json={"event": _event_payload(query)})
        assert res.status_code == 200
        body = res.json()
        assert body["degraded"] is True
        assert body["reason"] == expected_reason
        assert body["diagnosis"] is None
        assert [hit["event_id"] for hit in body["hits"]] == [prior.event_id]

    # Unreachable Ollama URL does not prevent app startup or /triage
    app_no_ollama = create_app(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        api_key="secret",
        ollama_config=OllamaConfig(url="http://127.0.0.1:1"),
    )
    with TestClient(app_no_ollama) as http:
        triage_res = http.post("/triage", headers=headers, json={"event": _event_payload(query)})
        assert triage_res.status_code == 200

    # Qdrant failure returns 503 without leaking secrets
    monkeypatch.setattr(
        api_mod,
        "query_event",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("qdrant_secret=leak")),
    )
    app_boom = create_app(client=client, embedder=embedder, sparse=fake_sparse, api_key="secret")
    with TestClient(app_boom) as http:
        res_503 = http.post("/diagnose", headers=headers, json={"event": _event_payload(query)})
    assert res_503.status_code == 503
    assert "leak" not in res_503.text


def test_diagnose_keeps_hits_and_releases_lock_during_ollama() -> None:
    when = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    prior = make_event(
        Source.NVD, "CVE-2026-1001", when - timedelta(minutes=1), text="Buffer overflow advisory"
    )
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", when, text="Buffer overflow advisory")
    entered = threading.Event()
    release = threading.Event()
    content = json.dumps(
        {
            "summary": "summary",
            "likely_cause": "cause",
            "severity": "HIGH",
            "recommended_actions": [],
            "confidence": "high",
            "citations": [1],
        }
    )

    def ollama(_request: httpx.Request) -> httpx.Response:
        entered.set()
        assert release.wait(5)
        return httpx.Response(200, json={"message": {"content": content}})

    ollama_client = httpx.Client(transport=httpx.MockTransport(ollama))
    embedder = HashingEmbedder(dim=16)
    client = seed_index([prior], embedder)
    app = create_app(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        api_key="secret",
        ollama_config=OllamaConfig(),
        ollama_http_client=ollama_client,
    )
    headers = {"X-API-Key": "secret"}
    body = {"event": _event_payload(query)}
    try:
        with TestClient(app) as http, ThreadPoolExecutor(max_workers=2) as pool:
            diagnosis = pool.submit(http.post, "/diagnose", headers=headers, json=body)
            assert entered.wait(2)
            triage_done = threading.Event()

            def triage() -> None:
                response = http.post("/triage", headers=headers, json=body)
                assert response.status_code == 200
                triage_done.set()

            triage_future = pool.submit(triage)
            assert triage_done.wait(2), "triage blocked behind Ollama diagnosis"
            triage_future.result()
            release.set()
            response = diagnosis.result(timeout=5)
        assert response.status_code == 200
        assert response.json()["hits"][0]["event_id"] == prior.event_id
        assert response.json()["diagnosis"]["citations"] == [prior.event_id]
        assert set(response.json()["timings"]) == {"retrieve_ms", "diagnose_ms", "total_ms"}
    finally:
        release.set()
        ollama_client.close()


def test_triage_happy_path_upsert_and_rerank() -> None:
    t0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    first = make_event(
        Source.NVD,
        "CVE-2026-1001",
        t0 - timedelta(minutes=2),
        text="alpha widget overflow",
    )
    second = make_event(
        Source.NVD,
        "CVE-2026-1002",
        t0 - timedelta(minutes=1),
        text="beta gadget overflow",
    )
    query = make_event(
        Source.GHSA,
        "GHSA-aaaa-bbbb-cccc",
        t0,
        text="alpha widget overflow bug",
    )
    followup = make_event(
        Source.NVD,
        "CVE-2026-1003",
        t0 + timedelta(minutes=1),
        text="alpha widget overflow bug followup",
    )
    embedder = HashingEmbedder(dim=16)
    client = seed_index([first, second], embedder)

    def rerank(pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [1.0 if "beta" in doc else 0.1 for _, doc in pairs]

    app = create_app(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        reranker=rerank,
        api_key="secret",
    )
    headers = {"X-API-Key": "secret"}
    with TestClient(app) as http:
        res1 = http.post(
            "/triage",
            headers=headers,
            json={"event": _event_payload(query), "upsert": False},
        )
        assert res1.status_code == 200
        data1 = res1.json()
        assert data1["event_id"] == query.event_id
        assert data1["reranked"] is False
        assert data1["upserted"] is False
        assert data1["hits"][0]["event_id"] == first.event_id
        assert set(data1["timings"]) == {
            "encode_ms",
            "retrieve_ms",
            "rerank_ms",
            "upsert_ms",
            "total_ms",
        }

        res_rerank = http.post(
            "/triage",
            headers=headers,
            json={"event": _event_payload(query), "rerank": True, "upsert": True},
        )
        assert res_rerank.status_code == 200
        data_r = res_rerank.json()
        assert data_r["reranked"] is True
        assert data_r["upserted"] is True
        assert data_r["hits"][0]["event_id"] == second.event_id

        res2 = http.post(
            "/triage",
            headers=headers,
            json={"event": _event_payload(followup)},
        )
        assert res2.status_code == 200
        assert any(hit["event_id"] == query.event_id for hit in res2.json()["hits"])


def test_triage_rerank_without_reranker_returns_503() -> None:
    t0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", t0, text="Buffer flaw")
    embedder = HashingEmbedder(dim=16)
    client = seed_index([], embedder)
    app = create_app(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        reranker=None,
        api_key="secret",
    )
    with TestClient(app) as http:
        res = http.post(
            "/triage",
            headers={"X-API-Key": "secret"},
            json={"event": _event_payload(query), "rerank": True},
        )
    assert res.status_code == 503


def test_triage_m3_paths_and_validation_errors() -> None:
    t0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    prior = make_event(Source.NVD, "CVE-2026-1001", t0 - timedelta(minutes=1), text="heap bug")
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", t0, text="heap bug advisory")
    embedder = HashingEmbedder(dim=16)

    non_m3_client = seed_index([prior], embedder, include_m3=False)
    app_plain = create_app(
        client=non_m3_client,
        embedder=embedder,
        sparse=fake_sparse,
        api_key="secret",
    )
    headers = {"X-API-Key": "secret"}
    with TestClient(app_plain) as http:
        bad_m3 = http.post(
            "/triage",
            headers=headers,
            json={"event": _event_payload(query), "config": "m3-hybrid"},
        )
        assert bad_m3.status_code == 422

        bad_cfg = http.post(
            "/triage",
            headers=headers,
            json={"event": _event_payload(query), "config": "nope"},
        )
        assert bad_cfg.status_code == 422

        bad_limit = http.post(
            "/triage",
            headers=headers,
            json={"event": _event_payload(query), "limit": 0},
        )
        assert bad_limit.status_code == 422

        bad_extra = http.post(
            "/triage",
            headers=headers,
            json={"event": _event_payload(query), "extra_field": 1},
        )
        assert bad_extra.status_code == 422

        blank_after_sanitize = make_event(
            Source.NVD,
            "CVE-2026-2002",
            t0,
            text="CVE-2026-2002 https://nvd.nist.gov/vuln/detail/CVE-2026-2002",
        )
        bad_text = http.post(
            "/triage",
            headers=headers,
            json={"event": _event_payload(blank_after_sanitize)},
        )
        assert bad_text.status_code == 422

    m3_client = seed_index([prior], embedder, include_m3=True)
    app_m3 = create_app(
        client=m3_client,
        embedder=embedder,
        sparse=fake_sparse,
        m3_sparse=fake_m3,
        api_key="secret",
    )
    with TestClient(app_m3) as http:
        ok_m3 = http.post(
            "/triage",
            headers=headers,
            json={"event": _event_payload(query), "config": "m3-hybrid", "upsert": True},
        )
        assert ok_m3.status_code == 200
        assert ok_m3.json()["upserted"] is True


def test_triage_backend_error_returns_503_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", t0, text="Buffer flaw")
    embedder = HashingEmbedder(dim=16)
    client = seed_index([], embedder)

    def boom(*args, **kwargs):
        raise RuntimeError("internal_db_password=supersecret")

    monkeypatch.setattr(api_mod, "query_event", boom)
    app = create_app(client=client, embedder=embedder, sparse=fake_sparse, api_key="secret")
    with TestClient(app) as http:
        res = http.post(
            "/triage",
            headers={"X-API-Key": "secret"},
            json={"event": _event_payload(query)},
        )
    assert res.status_code == 503
    assert "supersecret" not in res.text


def test_triage_serializes_concurrent_query_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    t0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", t0, text="Buffer flaw")
    embedder = HashingEmbedder(dim=16)
    client = seed_index([], embedder)
    real_query = api_mod.query_event
    state_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    def wrapped_query(*args, **kwargs):
        nonlocal in_flight, max_in_flight
        with state_lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        try:
            time.sleep(0.05)
            return real_query(*args, **kwargs)
        finally:
            with state_lock:
                in_flight -= 1

    monkeypatch.setattr(api_mod, "query_event", wrapped_query)
    app = create_app(client=client, embedder=embedder, sparse=fake_sparse, api_key="secret")

    with TestClient(app) as http:

        def send() -> int:
            return http.post(
                "/triage",
                headers={"X-API-Key": "secret"},
                json={"event": _event_payload(query)},
            ).status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            statuses = list(pool.map(lambda _: send(), range(2)))

    assert statuses == [200, 200]
    assert max_in_flight == 1


def test_lifespan_reads_env_and_cli_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    index_path = tmp_path / "qdrant"
    embedder = HashingEmbedder(dim=16)
    t0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    doc = make_event(Source.NVD, "CVE-2026-1001", t0, text="heap overflow")
    seed_client = seed_index([doc], embedder, collection="custom_events", path=index_path)
    seed_client.close()

    monkeypatch.setenv("SEMTRIAGE_API_KEY", "env-secret-key")
    monkeypatch.setenv("QDRANT_PATH", str(index_path))
    monkeypatch.setenv("SEMTRIAGE_COLLECTION", "custom_events")
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.setattr(api_mod, "bm25_encoder", lambda: fake_sparse)

    app = create_app()
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", t0 + timedelta(seconds=1), text="heap")
    with TestClient(app) as http:
        assert http.get("/healthz").status_code == 200
        res = http.post(
            "/triage",
            headers={"X-API-Key": "env-secret-key"},
            json={"event": _event_payload(query)},
        )
        assert res.status_code == 200
        assert res.json()["hits"][0]["event_id"] == doc.event_id

    monkeypatch.delenv("SEMTRIAGE_API_KEY", raising=False)
    assert main([]) == 2
    captured = capsys.readouterr()
    assert "env-secret-key" not in captured.out
    assert "env-secret-key" not in captured.err

    monkeypatch.setenv("SEMTRIAGE_API_KEY", "cli-secret")
    recorded: dict[str, object] = {}
    monkeypatch.setattr(
        api_mod.uvicorn,
        "run",
        lambda app_obj, host, port: recorded.update({"host": host, "port": port}),
    )
    assert main([]) == 0
    assert recorded == {"host": "127.0.0.1", "port": 8000}


def test_startup_rejects_mismatched_embedder_and_env_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = HashingEmbedder(dim=16)
    client = seed_index([], embedder)
    app_bad_embedder = create_app(
        client=client,
        embedder=HashingEmbedder(dim=32),
        sparse=fake_sparse,
        api_key="secret",
    )
    with pytest.raises(RuntimeError):
        with TestClient(app_bad_embedder):
            pass

    monkeypatch.setenv("SEMTRIAGE_API_KEY", "secret")
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_PATH", raising=False)
    with pytest.raises(RuntimeError):
        with TestClient(create_app()):
            pass

    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    with pytest.raises(RuntimeError):
        with TestClient(create_app()):
            pass


def test_backend_value_error_returns_503_without_leaking_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", t0, text="Buffer flaw")
    embedder = HashingEmbedder(dim=16)
    client = seed_index([], embedder)

    def value_boom(*args, **kwargs):
        raise ValueError("internal_collection_name=secret_events")

    monkeypatch.setattr(api_mod, "query_event", value_boom)
    app = create_app(client=client, embedder=embedder, sparse=fake_sparse, api_key="secret")
    with TestClient(app) as http:
        res = http.post(
            "/triage",
            headers={"X-API-Key": "secret"},
            json={"event": _event_payload(query)},
        )
    assert res.status_code == 503
    assert "secret_events" not in res.text


def test_lifespan_closes_owned_client_and_resolves_reranker_and_m3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    prior = make_event(Source.NVD, "CVE-2026-1001", t0 - timedelta(minutes=1), text="alpha flaw")
    query = make_event(Source.GHSA, "GHSA-aaaa-bbbb-cccc", t0, text="alpha flaw advisory")

    class AutoSparseEmbedder(HashingEmbedder):
        def embed_sparse(self, texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
            return fake_m3(texts)

    embedder = AutoSparseEmbedder(dim=16)
    index_path = tmp_path / "qdrant"
    seed_client = seed_index([prior], embedder, include_m3=True, path=index_path)
    seed_client.close()

    closed = False
    real_qdrant_client = api_mod.QdrantClient

    class SpyQdrantClient(real_qdrant_client):
        def close(self, **kwargs):
            nonlocal closed
            closed = True
            return super().close(**kwargs)

    reranker_fp16_calls: list[bool] = []

    def fake_bge_reranker(*, use_fp16: bool = True):
        reranker_fp16_calls.append(use_fp16)
        return lambda pairs: [1.0 for _ in pairs]

    monkeypatch.setattr(api_mod, "QdrantClient", SpyQdrantClient)
    monkeypatch.setattr(api_mod, "bm25_encoder", lambda: fake_sparse)
    monkeypatch.setattr(api_mod, "resolve_embedder", lambda name, *, use_fp16=True: embedder)
    monkeypatch.setattr(api_mod, "bge_reranker", fake_bge_reranker)
    monkeypatch.setenv("SEMTRIAGE_API_KEY", "secret")
    monkeypatch.setenv("QDRANT_PATH", str(index_path))
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.setenv("SEMTRIAGE_RERANKER", "1")
    monkeypatch.setenv("SEMTRIAGE_FP16", "0")

    app = create_app()
    with TestClient(app) as http:
        res = http.post(
            "/triage",
            headers={"X-API-Key": "secret"},
            json={
                "event": _event_payload(query),
                "config": "hybrid",
                "upsert": True,
                "rerank": True,
            },
        )
        assert res.status_code == 200
        assert res.json()["upserted"] is True
        assert res.json()["reranked"] is True
    assert closed is True
    assert reranker_fp16_calls == [False]


def test_openapi_exposes_api_key_security_scheme() -> None:
    embedder = HashingEmbedder(dim=16)
    client = seed_index([], embedder)
    app = create_app(client=client, embedder=embedder, sparse=fake_sparse, api_key="secret")

    schema = app.openapi()
    schemes = schema.get("components", {}).get("securitySchemes", {})
    assert schemes == {
        "APIKeyHeader": {
            "type": "apiKey",
            "in": "header",
            "name": "X-API-Key",
        }
    }
    paths = schema["paths"]
    assert "security" not in paths["/healthz"]["get"]
    assert paths["/triage"]["post"]["security"] == [{"APIKeyHeader": []}]
    assert paths["/diagnose"]["post"]["security"] == [{"APIKeyHeader": []}]
