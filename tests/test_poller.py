import json
import threading
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from semtriage.bronze import BronzeWriter
from semtriage.models import Event, Source
from semtriage.poller import PollResult, load_state, main, poll_once, run_poller, save_state
from semtriage.text_mode import build_text


def _nvd_raw(
    cve_id: str,
    *,
    published: str,
    modified: str,
    description: str = "Buffer overflow in parser",
    status: str = "Analyzed",
) -> dict:
    return {
        "cve": {
            "id": cve_id,
            "published": published,
            "lastModified": modified,
            "vulnStatus": status,
            "descriptions": [{"lang": "en", "value": description}],
            "weaknesses": [],
            "configurations": [],
            "metrics": {},
        }
    }


def _ghsa_raw(
    ghsa_id: str,
    *,
    published: str,
    updated: str,
    summary: str = "Widget overflow",
    description: str = "Remote heap corruption in widget parser.",
    withdrawn_at: str | None = None,
) -> dict:
    record: dict = {
        "ghsa_id": ghsa_id,
        "published_at": published,
        "updated_at": updated,
        "summary": summary,
        "description": description,
        "cwes": [],
        "vulnerabilities": [],
        "identifiers": [],
    }
    if withdrawn_at is not None:
        record["withdrawn_at"] = withdrawn_at
    return record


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


def _setup_index(
    events: Sequence[Event] = (),
    *,
    include_m3: bool = False,
):
    from qdrant_client import QdrantClient

    from semtriage.embed import HashingEmbedder
    from semtriage.index import IndexMeta, ensure_collection, upsert_events

    client = QdrantClient(":memory:")
    embedder = HashingEmbedder(dim=16)
    meta = IndexMeta(
        embedder=embedder.name,
        dense_dim=embedder.dim,
        text_mode="truncate:1000",
        include_m3=include_m3,
    )
    ensure_collection(client, meta)
    if events:
        texts = [build_text(event, "truncate", max_chars=1000) for event in events]
        dense = embedder.embed(texts)
        m3_vectors = fake_m3(texts) if include_m3 else None
        upsert_events(client, events, dense, texts, fake_sparse, meta=meta, m3=m3_vectors)
    return client, embedder, meta


class FakeNvdClient:
    def __init__(
        self,
        batches: Sequence[Sequence[dict]] | None = None,
        *,
        error: Exception | None = None,
    ):
        self.batches = [list(batch) for batch in (batches or [[]])]
        self.error = error
        self.calls: list[tuple[datetime, datetime, str]] = []

    def iter_cves(self, start: datetime, end: datetime, *, field: str = "modified"):
        self.calls.append((start, end, field))
        if self.error is not None:
            raise self.error
        batch = self.batches.pop(0) if self.batches else []
        yield from batch


class FakeGhsaClient:
    def __init__(
        self,
        batches: Sequence[Sequence[dict]] | None = None,
        *,
        error: Exception | None = None,
    ):
        self.batches = [list(batch) for batch in (batches or [[]])]
        self.error = error
        self.calls: list[tuple[datetime, datetime, str]] = []

    def iter_advisories(self, start: datetime, end: datetime, *, field: str = "updated"):
        self.calls.append((start, end, field))
        if self.error is not None:
            raise self.error
        batch = self.batches.pop(0) if self.batches else []
        yield from batch


def test_load_and_save_state_atomic_and_validation(tmp_path: Path) -> None:
    state_path = tmp_path / "state" / "watermark.json"
    assert load_state(state_path) == {}

    ts_nvd = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    ts_ghsa = datetime(2026, 10, 10, 11, 30, tzinfo=UTC)
    save_state(state_path, {Source.NVD: ts_nvd, Source.GHSA: ts_ghsa})

    loaded = load_state(state_path)
    assert loaded == {Source.NVD: ts_nvd, Source.GHSA: ts_ghsa}
    assert sorted(p.name for p in state_path.parent.iterdir()) == ["watermark.json"]

    state_path.write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_state(state_path)

    state_path.write_text(json.dumps(["not", "dict"]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_state(state_path)

    state_path.write_text(json.dumps({"nvd": "not-a-timestamp"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_state(state_path)


def test_poll_once_windows_and_crash_recovery_reindexes_existing_bronze(tmp_path: Path) -> None:
    pytest.importorskip("qdrant_client")
    from semtriage.index import event_point_id

    now = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    overlap = timedelta(minutes=30)
    bronze_dir = tmp_path / "bronze"
    state_path = tmp_path / "watermark.json"
    writer = BronzeWriter(bronze_dir, clock=lambda: now)

    raw_existing = _nvd_raw(
        "CVE-2026-1001",
        published="2026-10-10T11:00:00Z",
        modified="2026-10-10T11:45:00Z",
        description="Pre-written bronze record missing from Qdrant",
    )
    assert writer.write(Source.NVD, raw_existing) is True

    client, embedder, _ = _setup_index()
    nvd = FakeNvdClient([[raw_existing]])
    ghsa = FakeGhsaClient([[]])

    result = poll_once(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        writer=writer,
        state_path=state_path,
        nvd=nvd,
        ghsa=ghsa,
        overlap=overlap,
        now=now,
    )
    assert isinstance(result, PollResult)
    assert nvd.calls == [(now - overlap, now, "modified")]
    assert ghsa.calls == [(now - overlap, now, "updated")]
    assert result.sources[Source.NVD].fetched == 1
    assert result.sources[Source.NVD].written == 0
    assert result.sources[Source.NVD].upserted == 1
    assert client.retrieve("events", ids=[event_point_id("nvd:CVE-2026-1001")]) != []
    assert load_state(state_path) == {Source.NVD: now, Source.GHSA: now}

    later = now + timedelta(minutes=5)
    nvd2 = FakeNvdClient([[]])
    ghsa2 = FakeGhsaClient([[]])
    poll_once(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        writer=writer,
        state_path=state_path,
        nvd=nvd2,
        ghsa=ghsa2,
        overlap=overlap,
        now=later,
    )
    assert nvd2.calls == [(now - overlap, later, "modified")]
    assert ghsa2.calls == [(now - overlap, later, "updated")]


def test_poll_once_resolves_revisions_orders_deterministically_and_deletes_withdrawn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("qdrant_client")
    import semtriage.index as index_mod
    import semtriage.poller as poller_mod
    from semtriage.index import event_point_id

    now = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    client, embedder, _ = _setup_index()
    writer = BronzeWriter(tmp_path / "bronze", clock=lambda: now)
    state_path = tmp_path / "watermark.json"

    # Seed events to test deletion when withdrawn/rejected
    seed_nvd = FakeNvdClient(
        [
            [
                _nvd_raw(
                    "CVE-2026-1002",
                    published="2026-10-10T10:00:00Z",
                    modified="2026-10-10T10:05:00Z",
                )
            ]
        ]
    )
    seed_ghsa = FakeGhsaClient(
        [
            [
                _ghsa_raw(
                    "GHSA-1111-2222-3333",
                    published="2026-10-10T10:00:00Z",
                    updated="2026-10-10T10:05:00Z",
                )
            ]
        ]
    )
    poll_once(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        writer=writer,
        state_path=state_path,
        nvd=seed_nvd,
        ghsa=seed_ghsa,
        now=now,
    )
    assert client.count("events", exact=True).count == 3  # 2 events + sentinel

    captured_upsert_orders: list[list[str]] = []
    real_upsert = index_mod.upsert_events

    def spy_upsert(*args, **kwargs):
        captured_upsert_orders.append([ev.event_id for ev in args[1]])
        return real_upsert(*args, **kwargs)

    monkeypatch.setattr(index_mod, "upsert_events", spy_upsert)
    assert not hasattr(poller_mod, "query_event")

    later = now + timedelta(minutes=10)
    # CVE-2026-1002 gets rejected; CVE-2026-1003 had older Rejected then newer Analyzed;
    # CVE-2026-1001 is older published than CVE-2026-1003.
    nvd_batch = [
        _nvd_raw(
            "CVE-2026-1003",
            published="2026-10-10T11:00:00Z",
            modified="2026-10-10T11:10:00Z",
            status="Rejected",
        ),
        _nvd_raw(
            "CVE-2026-1003",
            published="2026-10-10T11:00:00Z",
            modified="2026-10-10T11:20:00Z",
            description="Now analyzed vulnerability",
            status="Analyzed",
        ),
        _nvd_raw(
            "CVE-2026-1001",
            published="2026-10-10T10:30:00Z",
            modified="2026-10-10T11:30:00Z",
            description="Earlier published vulnerability",
        ),
        _nvd_raw(
            "CVE-2026-1002",
            published="2026-10-10T10:00:00Z",
            modified="2026-10-10T11:40:00Z",
            status="Rejected",
        ),
    ]
    # GHSA-1111 gets withdrawn; GHSA-4444 has older valid then newer withdrawn -> deleted.
    ghsa_batch = [
        _ghsa_raw(
            "GHSA-1111-2222-3333",
            published="2026-10-10T10:00:00Z",
            updated="2026-10-10T11:40:00Z",
            withdrawn_at="2026-10-10T11:40:00Z",
        ),
        _ghsa_raw(
            "GHSA-4444-5555-6666",
            published="2026-10-10T11:00:00Z",
            updated="2026-10-10T11:05:00Z",
        ),
        _ghsa_raw(
            "GHSA-4444-5555-6666",
            published="2026-10-10T11:00:00Z",
            updated="2026-10-10T11:15:00Z",
            withdrawn_at="2026-10-10T11:15:00Z",
        ),
    ]
    res = poll_once(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        writer=writer,
        state_path=state_path,
        nvd=FakeNvdClient([nvd_batch]),
        ghsa=FakeGhsaClient([ghsa_batch]),
        now=later,
    )

    assert captured_upsert_orders == [["nvd:CVE-2026-1001", "nvd:CVE-2026-1003"]]
    assert res.sources[Source.NVD].deleted == 1
    assert res.sources[Source.GHSA].deleted == 2
    assert client.retrieve("events", ids=[event_point_id("nvd:CVE-2026-1002")]) == []
    assert client.retrieve("events", ids=[event_point_id("ghsa:GHSA-1111-2222-3333")]) == []
    assert client.retrieve("events", ids=[event_point_id("ghsa:GHSA-4444-5555-6666")]) == []
    assert client.retrieve("events", ids=[event_point_id("nvd:CVE-2026-1001")]) != []
    assert client.retrieve("events", ids=[event_point_id("nvd:CVE-2026-1003")]) != []
    assert client.retrieve("events", ids=[index_mod.META_POINT_ID]) != []


def test_poll_once_m3_and_failure_keeps_watermark_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("qdrant_client")
    import httpx

    import semtriage.index as index_mod

    now = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    client, embedder, _ = _setup_index(include_m3=True)
    writer = BronzeWriter(tmp_path / "bronze", clock=lambda: now)
    state_path = tmp_path / "watermark.json"

    with pytest.raises(ValueError):
        poll_once(
            client=client,
            embedder=embedder,
            sparse=fake_sparse,
            m3_sparse=None,
            writer=writer,
            state_path=state_path,
            nvd=FakeNvdClient([[]]),
            ghsa=FakeGhsaClient([[]]),
            now=now,
        )

    raw = _nvd_raw(
        "CVE-2026-1001",
        published="2026-10-10T11:00:00Z",
        modified="2026-10-10T11:10:00Z",
    )
    res = poll_once(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        m3_sparse=fake_m3,
        writer=writer,
        state_path=state_path,
        nvd=FakeNvdClient([[raw]]),
        ghsa=FakeGhsaClient([[]]),
        now=now,
    )
    assert res.sources[Source.NVD].upserted == 1
    assert load_state(state_path) == {Source.NVD: now, Source.GHSA: now}

    later = now + timedelta(minutes=5)
    with pytest.raises(httpx.HTTPError):
        poll_once(
            client=client,
            embedder=embedder,
            sparse=fake_sparse,
            m3_sparse=fake_m3,
            writer=writer,
            state_path=state_path,
            nvd=FakeNvdClient(error=httpx.ConnectError("down")),
            ghsa=FakeGhsaClient([[]]),
            now=later,
        )
    assert load_state(state_path) == {Source.NVD: now, Source.GHSA: now}

    def qdrant_boom(*args, **kwargs):
        raise RuntimeError("qdrant failed")

    monkeypatch.setattr(index_mod, "upsert_events", qdrant_boom)
    with pytest.raises(RuntimeError):
        poll_once(
            client=client,
            embedder=embedder,
            sparse=fake_sparse,
            m3_sparse=fake_m3,
            writer=writer,
            state_path=state_path,
            nvd=FakeNvdClient([[raw]]),
            ghsa=FakeGhsaClient([[]]),
            now=later,
        )
    assert load_state(state_path) == {Source.NVD: now, Source.GHSA: now}


def test_run_poller_stops_cleanly_on_signal_event(tmp_path: Path) -> None:
    pytest.importorskip("qdrant_client")
    now = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    client, embedder, _ = _setup_index()
    writer = BronzeWriter(tmp_path / "bronze", clock=lambda: now)
    state_path = tmp_path / "watermark.json"
    stop_event = threading.Event()
    calls = 0

    def step() -> PollResult:
        nonlocal calls
        calls += 1
        stop_event.set()
        return poll_once(
            client=client,
            embedder=embedder,
            sparse=fake_sparse,
            writer=writer,
            state_path=state_path,
            nvd=FakeNvdClient([[]]),
            ghsa=FakeGhsaClient([[]]),
            now=now,
        )

    code = run_poller(step, interval=60.0, stop_event=stop_event)
    assert calls == 1
    assert code == 130


def test_poller_cli_validation_and_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("qdrant_client")
    import semtriage.index as index_mod
    import semtriage.poller as poller_mod

    index_path = tmp_path / "qdrant"
    client, embedder, _ = _setup_index()
    client.close()

    from qdrant_client import QdrantClient

    from semtriage.index import IndexMeta, ensure_collection

    disk_client = QdrantClient(path=str(index_path))
    ensure_collection(
        disk_client,
        IndexMeta(embedder=embedder.name, dense_dim=embedder.dim, text_mode="truncate:1000"),
    )
    disk_client.close()

    with pytest.raises(SystemExit) as exc_info:
        main(["--interval", "-1", "--index-path", str(index_path)])
    assert exc_info.value.code == 2

    with pytest.raises(SystemExit) as exc_info:
        main(["--overlap", "-5", "--index-path", str(index_path)])
    assert exc_info.value.code == 2

    with pytest.raises(SystemExit) as exc_info:
        main(["--qdrant-url", "http://127.0.0.1:6333", "--index-path", str(index_path)])
    assert exc_info.value.code == 2

    monkeypatch.setattr(index_mod, "bm25_encoder", lambda: fake_sparse)
    monkeypatch.setattr(poller_mod, "NvdClient", lambda *a, **kw: FakeNvdClient([[]]))
    monkeypatch.setattr(poller_mod, "GhsaClient", lambda *a, **kw: FakeGhsaClient([[]]))

    state_path = tmp_path / "state.json"
    bronze_dir = tmp_path / "bronze"
    exit_code = main(
        [
            "--once",
            "--index-path",
            str(index_path),
            "--data-dir",
            str(bronze_dir),
            "--state",
            str(state_path),
        ]
    )
    assert exit_code == 0
    assert set(load_state(state_path)) == {Source.NVD, Source.GHSA}


def test_poll_once_blank_text_deletes_overlap_zero_naive_now_and_partial_failure(
    tmp_path: Path,
) -> None:
    pytest.importorskip("qdrant_client")
    import httpx

    from semtriage.index import event_point_id

    now = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)
    client, embedder, _ = _setup_index()
    writer = BronzeWriter(tmp_path / "bronze", clock=lambda: now)
    state_path = tmp_path / "watermark.json"

    with pytest.raises(ValueError):
        poll_once(
            client=client,
            embedder=embedder,
            sparse=fake_sparse,
            writer=writer,
            state_path=state_path,
            nvd=FakeNvdClient([[]]),
            now=datetime(2026, 10, 10, 12, 0),
        )

    # Cold start + immediate second call at same now with overlap=0 should not crash
    nvd_zero = FakeNvdClient([[]])
    res0 = poll_once(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        writer=writer,
        state_path=state_path,
        nvd=nvd_zero,
        overlap=timedelta(0),
        now=now,
    )
    assert nvd_zero.calls == []
    assert res0.sources[Source.NVD].fetched == 0
    assert load_state(state_path) == {Source.NVD: now}

    nvd_same = FakeNvdClient([[]])
    poll_once(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        writer=writer,
        state_path=state_path,
        nvd=nvd_same,
        overlap=timedelta(0),
        now=now,
    )
    assert nvd_same.calls == []

    # Seed valid event, then poll revision whose sanitized text becomes blank -> deleted
    t1 = now + timedelta(minutes=5)
    valid_raw = _nvd_raw(
        "CVE-2026-5005",
        published="2026-10-10T11:00:00Z",
        modified="2026-10-10T12:01:00Z",
        description="Remote overflow",
    )
    poll_once(
        client=client,
        embedder=embedder,
        sparse=fake_sparse,
        writer=writer,
        state_path=state_path,
        nvd=FakeNvdClient([[valid_raw]]),
        now=t1,
    )
    assert client.retrieve("events", ids=[event_point_id("nvd:CVE-2026-5005")]) != []

    t2 = t1 + timedelta(minutes=5)
    blank_raw = _nvd_raw(
        "CVE-2026-5005",
        published="2026-10-10T11:00:00Z",
        modified="2026-10-10T12:06:00Z",
        description="CVE-2026-5005",
    )
    # NVD succeeds and saves watermark even if GHSA subsequently fails
    with pytest.raises(httpx.HTTPError):
        poll_once(
            client=client,
            embedder=embedder,
            sparse=fake_sparse,
            writer=writer,
            state_path=state_path,
            nvd=FakeNvdClient([[blank_raw]]),
            ghsa=FakeGhsaClient(error=httpx.ConnectError("ghsa down")),
            now=t2,
        )
    assert client.retrieve("events", ids=[event_point_id("nvd:CVE-2026-5005")]) == []
    assert load_state(state_path) == {Source.NVD: t2}


def test_poller_cli_signal_during_once_and_http_close_on_qdrant_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("qdrant_client")
    import os
    import signal

    import qdrant_client as qc_mod

    import semtriage.index as index_mod
    import semtriage.poller as poller_mod

    closed_http = False

    class SpyHttp:
        def close(self) -> None:
            nonlocal closed_http
            closed_http = True

    monkeypatch.setattr(poller_mod.httpx, "Client", lambda *a, **kw: SpyHttp())

    def fail_qdrant(*args, **kwargs):
        raise RuntimeError("qdrant init boom")

    monkeypatch.setattr(qc_mod, "QdrantClient", fail_qdrant)
    with pytest.raises(RuntimeError):
        main(["--once", "--qdrant-url", "http://127.0.0.1:6333"])
    assert closed_http is True

    monkeypatch.undo()
    index_path = tmp_path / "qdrant"
    client, embedder, _ = _setup_index()
    client.close()
    disk_client = qc_mod.QdrantClient(path=str(index_path))
    index_mod.ensure_collection(
        disk_client,
        index_mod.IndexMeta(
            embedder=embedder.name,
            dense_dim=embedder.dim,
            text_mode="truncate:1000",
        ),
    )
    disk_client.close()

    class InterruptingNvd(FakeNvdClient):
        def iter_cves(self, start: datetime, end: datetime, *, field: str = "modified"):
            os.kill(os.getpid(), signal.SIGINT)
            return super().iter_cves(start, end, field=field)

    monkeypatch.setattr(index_mod, "bm25_encoder", lambda: fake_sparse)
    monkeypatch.setattr(poller_mod, "NvdClient", lambda *a, **kw: InterruptingNvd([[]]))
    monkeypatch.setattr(poller_mod, "GhsaClient", lambda *a, **kw: FakeGhsaClient([[]]))

    code = main(
        [
            "--once",
            "--index-path",
            str(index_path),
            "--data-dir",
            str(tmp_path / "bronze"),
            "--state",
            str(tmp_path / "state.json"),
        ]
    )
    assert code == 130
