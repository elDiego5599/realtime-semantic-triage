from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from semtriage.baseline import write_embeddings
from semtriage.embed import HashingEmbedder
from semtriage.metrics import bcubed_scores, pairwise_scores
from semtriage.models import Event, Source
from semtriage.replay import (
    DEFAULT_DEDUP_THRESHOLD,
    CausalDedupEval,
    CausalDedupResult,
    DedupLink,
    ReplayBenchmarkResult,
    StagePercentiles,
    causal_dedup,
    evaluate_causal_dedup,
    format_causal_dedup,
    format_replay_benchmark,
    main,
    replay_benchmark,
)
from semtriage.text_mode import build_text


def make_event(
    source: Source,
    source_id: str,
    when: datetime,
    *,
    text: str = "buffer overflow in widget parser",
    cve_ids: tuple[str, ...] = ("CVE-2026-0001",),
) -> Event:
    return Event(
        event_id=f"{source.value}:{source_id}",
        source=source,
        source_id=source_id,
        published=when,
        modified=when,
        text=text,
        cve_ids=cve_ids,
        cwe_ids=(),
        ecosystems=(),
        packages=(),
        products=(),
        cna=None,
        severity=None,
    )


def unit(vec: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    return arr / np.linalg.norm(arr)


def fake_sparse(texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
    encoded = []
    for text in texts:
        tokens = sorted({sum(ord(ch) for ch in tok) % 997 for tok in text.lower().split()})
        encoded.append((tokens, [1.0] * len(tokens)))
    return encoded


def test_causal_dedup_chronological_order_and_subsecond_invariance() -> None:
    t0 = datetime(2026, 10, 1, 12, 0, 0, 500000, tzinfo=UTC)
    a = make_event(Source.NVD, "CVE-2026-0001", t0 - timedelta(microseconds=1))
    b = make_event(Source.GHSA, "GHSA-aaaa-bbbb-0001", t0)
    c = make_event(
        Source.GHSA,
        "GHSA-aaaa-bbbb-0002",
        t0 + timedelta(microseconds=1),
        cve_ids=("CVE-2026-0002",),
    )

    # b arrives before c by 1 microsecond; even though c has higher similarity to a,
    # b already claimed a at t0.
    v_a = unit([1.0, 0.0, 0.0])
    v_b = unit([0.8, 0.6, 0.0])  # cos(a, b) = 0.8 >= 0.72
    v_c = unit([0.99, 0.14106736, 0.0])  # cos(a, c) = 0.99

    res_in_order = causal_dedup([a, b, c], np.vstack([v_a, v_b, v_c]), threshold=0.72)
    res_shuffled = causal_dedup([c, b, a], np.vstack([v_c, v_b, v_a]), threshold=0.72)

    assert isinstance(res_in_order, CausalDedupResult)
    assert res_in_order.clusters == res_shuffled.clusters
    assert res_in_order.links == res_shuffled.links
    assert len(res_in_order.links) == 1
    assert res_in_order.links[0].event_id == b.event_id
    assert res_in_order.links[0].matched_event_id == a.event_id
    assert res_in_order.clusters[a.event_id] == res_in_order.clusters[b.event_id]
    assert res_in_order.clusters[c.event_id] != res_in_order.clusters[a.event_id]
    assert res_in_order.n_events == 3
    assert res_in_order.n_clusters == 2


def test_causal_dedup_strictly_causal_and_greedy_unclaimed_once() -> None:
    t0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)
    a = make_event(Source.NVD, "CVE-2026-0001", t0)
    b = make_event(Source.GHSA, "GHSA-aaaa-bbbb-0001", t0 + timedelta(hours=1))
    c = make_event(Source.GHSA, "GHSA-aaaa-bbbb-0002", t0 + timedelta(hours=2))
    d = make_event(Source.NVD, "CVE-2026-0002", t0 + timedelta(hours=3))

    # All vectors similar: a links with b (cluster size capped at 2), c stays unclaimed,
    # then d links with unclaimed c.
    vec = unit([1.0, 0.0])
    vectors = np.vstack([vec, vec, vec, vec])
    res = causal_dedup([a, b, c, d], vectors, threshold=0.72)

    assert res.links == (
        DedupLink(event_id=b.event_id, matched_event_id=a.event_id, similarity=pytest.approx(1.0)),
        DedupLink(event_id=d.event_id, matched_event_id=c.event_id, similarity=pytest.approx(1.0)),
    )
    assert res.n_clusters == 2
    assert res.clusters[a.event_id] == res.clusters[b.event_id]
    assert res.clusters[c.event_id] == res.clusters[d.event_id]
    assert res.clusters[a.event_id] != res.clusters[c.event_id]


def test_causal_dedup_cross_source_only_threshold_and_tiebreak() -> None:
    t0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)
    # Two identical same-source events must never link.
    nvd1 = make_event(Source.NVD, "CVE-2026-0001", t0)
    nvd2 = make_event(Source.NVD, "CVE-2026-0002", t0 + timedelta(seconds=1))
    same_src = causal_dedup([nvd1, nvd2], np.vstack([unit([1.0, 0.0]), unit([1.0, 0.0])]))
    assert same_src.links == ()
    assert same_src.n_clusters == 2

    # Threshold boundary: exact threshold links; strictly below does not.
    ghsa_exact = make_event(Source.GHSA, "GHSA-0000-0000-0001", t0 + timedelta(seconds=2))
    v_a = unit([1.0, 0.0])
    v_b = np.asarray([0.8, 0.6], dtype=np.float64)
    at_thresh = causal_dedup([nvd1, ghsa_exact], np.vstack([v_a, v_b]), threshold=0.8)
    below_thresh = causal_dedup([nvd1, ghsa_exact], np.vstack([v_a, v_b]), threshold=0.800001)
    assert len(at_thresh.links) == 1
    assert below_thresh.links == ()

    # Deterministic tie-break on identical similarity picks lexicographically smallest event_id.
    nvd_b = make_event(Source.NVD, "CVE-2026-0002", t0)
    nvd_a = make_event(Source.NVD, "CVE-2026-0001", t0 + timedelta(seconds=1))
    ghsa = make_event(Source.GHSA, "GHSA-1111-2222-3333", t0 + timedelta(seconds=2))
    tie_res = causal_dedup(
        [nvd_b, nvd_a, ghsa],
        np.vstack([v_a, v_a, v_a]),
        threshold=DEFAULT_DEDUP_THRESHOLD,
    )
    assert len(tie_res.links) == 1
    assert tie_res.links[0].matched_event_id == nvd_a.event_id


def test_causal_dedup_validation() -> None:
    t0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)
    ev = make_event(Source.NVD, "CVE-2026-0001", t0)
    vec = np.array([[1.0, 0.0]], dtype=np.float64)

    with pytest.raises(ValueError):
        causal_dedup([], np.empty((0, 2), dtype=np.float64))
    with pytest.raises(ValueError):
        causal_dedup([ev, ev], np.vstack([vec, vec]))
    with pytest.raises(ValueError):
        causal_dedup([ev], np.zeros((2, 2), dtype=np.float64))
    with pytest.raises(ValueError):
        causal_dedup([ev], np.array([1.0, 0.0], dtype=np.float64))
    with pytest.raises(ValueError):
        causal_dedup([ev], np.array([[float("nan"), 0.0]], dtype=np.float64))
    with pytest.raises(ValueError):
        causal_dedup([ev], vec, threshold=float("nan"))


def test_evaluate_causal_dedup_splits_and_formatting() -> None:
    t0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)
    # 2 oldest CVEs in tune (0.7 of 3 = 2), 1 CVE in test
    tune_1a = make_event(Source.NVD, "CVE-2026-0001", t0, cve_ids=("CVE-2026-0001",))
    tune_1b = make_event(
        Source.GHSA, "GHSA-0000-0000-0001", t0 + timedelta(hours=1), cve_ids=("CVE-2026-0001",)
    )
    tune_2a = make_event(
        Source.NVD, "CVE-2026-0002", t0 + timedelta(days=1), cve_ids=("CVE-2026-0002",)
    )
    test_3a = make_event(
        Source.NVD, "CVE-2026-0003", t0 + timedelta(days=2), cve_ids=("CVE-2026-0003",)
    )
    test_3b = make_event(
        Source.GHSA,
        "GHSA-0000-0000-0003",
        t0 + timedelta(days=2, hours=1),
        cve_ids=("CVE-2026-0003",),
    )

    events = [tune_1a, tune_1b, tune_2a, test_3a, test_3b]
    vectors = np.vstack(
        [
            unit([1.0, 0.0, 0.0]),
            unit([1.0, 0.0, 0.0]),
            unit([0.0, 1.0, 0.0]),
            unit([0.0, 0.0, 1.0]),
            unit([0.0, 0.0, 1.0]),
        ]
    )

    test_eval = evaluate_causal_dedup(events, vectors, split="test", threshold=0.72)
    assert isinstance(test_eval, CausalDedupEval)
    assert test_eval.split == "test"
    assert test_eval.n_events == 2
    assert test_eval.n_links == 1
    assert test_eval.n_clusters == 1
    assert test_eval.pairwise.f1 == pytest.approx(1.0)
    assert test_eval.bcubed.f1 == pytest.approx(1.0)

    all_eval = evaluate_causal_dedup(events, vectors, split="all", threshold=0.72)
    assert all_eval.n_events == 5
    expected_clusters = causal_dedup(events, vectors, threshold=0.72).clusters
    expected_gold = {e.event_id: e.cve_ids[0] for e in events}
    assert all_eval.pairwise == pairwise_scores(expected_clusters, expected_gold)
    assert all_eval.bcubed == bcubed_scores(expected_clusters, expected_gold)

    md = format_causal_dedup(
        test_eval, embedder="BAAI/bge-m3", text_mode="truncate:1000", offline_baseline_f1=0.924
    )
    assert "greedy unclaimed-once" in md
    assert "0.924" in md

    no_links = evaluate_causal_dedup([test_3a, test_3b], vectors[3:], split="all", threshold=1.1)
    assert "n/a" in format_causal_dedup(no_links, embedder="hashing-256")

    with pytest.raises(ValueError):
        evaluate_causal_dedup(events, vectors, split="bogus")

    bad_tune = vectors.copy()
    bad_tune[0, 0] = float("nan")
    with pytest.raises(ValueError):
        evaluate_causal_dedup(events, bad_tune, split="test")


def test_replay_benchmark_warmup_seeding_rerank_and_formatting() -> None:
    pytest.importorskip("qdrant_client")
    from qdrant_client import QdrantClient

    t0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)
    seed_ev = make_event(Source.NVD, "CVE-2026-0001", t0, text="heap overflow in parser")
    later_ev = make_event(
        Source.GHSA, "GHSA-0000-0000-0002", t0 + timedelta(minutes=2), text="heap overflow bug"
    )
    earlier_ev = make_event(
        Source.GHSA,
        "GHSA-0000-0000-0001",
        t0 + timedelta(minutes=1),
        text="heap overflow in parser",
    )

    embedder = HashingEmbedder(dim=16)

    # Track upsert order / query order without mutating during warmup.
    client_no_upsert = QdrantClient(":memory:")
    res_no_upsert = replay_benchmark(
        client_no_upsert,
        [later_ev, earlier_ev],
        embedder,
        fake_sparse,
        seed_events=[seed_ev],
        warmup=2,
        upsert=False,
    )
    assert isinstance(res_no_upsert, ReplayBenchmarkResult)
    assert res_no_upsert.n_seed == 1
    assert res_no_upsert.n_replayed == 2
    assert res_no_upsert.warmup == 2
    assert res_no_upsert.reranked is False
    assert res_no_upsert.upserted is False
    assert res_no_upsert.upsert.p50_ms == 0.0
    assert res_no_upsert.rerank.p50_ms == 0.0
    # Only 1 seed event + 1 sentinel point in collection (warmup & replay did not upsert)
    assert client_no_upsert.count("events", exact=True).count == 2

    # Upsert + rerank path with warmup on empty seed still warms reranker cleanly.
    rerank_calls: list[int] = []

    def spy_reranker(pairs: Sequence[tuple[str, str]]) -> list[float]:
        rerank_calls.append(len(pairs))
        return [1.0] * len(pairs)

    client_full = QdrantClient(":memory:")
    res_full = replay_benchmark(
        client_full,
        [later_ev, earlier_ev],
        embedder,
        fake_sparse,
        reranker=spy_reranker,
        rerank_depth=5,
        warmup=1,
        upsert=True,
    )
    assert res_full.reranked is True
    assert res_full.upserted is True
    assert res_full.n_seed == 0
    assert res_full.n_replayed == 2
    # Warmup call (1 pair on empty seed) + 1st replayed (0 prior docs) + 2nd replayed (1 prior doc)
    assert len(rerank_calls) == 2
    # 2 replayed events + 1 sentinel point
    assert client_full.count("events", exact=True).count == 3
    assert isinstance(res_full.total, StagePercentiles)
    assert res_full.total.p95_ms >= res_full.total.p50_ms >= 0.0

    md = format_replay_benchmark(res_full)
    assert "offline replay baseline, not a production SLA" in md
    for stage in ("encode", "retrieve", "rerank", "upsert", "total"):
        assert stage in md


def test_replay_benchmark_validation() -> None:
    pytest.importorskip("qdrant_client")
    from qdrant_client import QdrantClient

    t0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)
    ev = make_event(Source.NVD, "CVE-2026-0001", t0)
    embedder = HashingEmbedder(dim=16)
    client = QdrantClient(":memory:")

    with pytest.raises(ValueError):
        replay_benchmark(client, [], embedder, fake_sparse)
    with pytest.raises(ValueError):
        replay_benchmark(client, [ev], embedder, fake_sparse, warmup=-1)
    with pytest.raises(ValueError):
        replay_benchmark(
            client,
            [ev],
            embedder,
            fake_sparse,
            seed_events=[ev],
            seed_dense=np.zeros((2, 16), dtype=np.float32),
        )
    with pytest.raises(ValueError):
        replay_benchmark(
            client,
            [ev],
            embedder,
            fake_sparse,
            seed_events=[ev],
            seed_dense=np.array([[float("nan")] + [0.0] * 15], dtype=np.float32),
        )
    with pytest.raises(ValueError):
        replay_benchmark(
            client,
            [ev],
            embedder,
            fake_sparse,
            collection="never_created",
            config="m3-hybrid",
        )
    assert not client.collection_exists("never_created")


def test_replay_benchmark_chronological_upsert_warmup_zero_and_depth_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("qdrant_client")
    from qdrant_client import QdrantClient

    import semtriage.serve as serve_mod

    t0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)
    ev1 = make_event(Source.NVD, "CVE-2026-0001", t0, text="heap overflow widget")
    ev2 = make_event(
        Source.GHSA,
        "GHSA-0000-0000-0002",
        t0 + timedelta(minutes=5),
        text="heap overflow widget",
    )
    seen: list[tuple[str, tuple[str, ...]]] = []
    real_query = serve_mod.query_event

    def wrapped_query(*args, **kwargs):
        res = real_query(*args, **kwargs)
        seen.append((res.event_id, tuple(hit.event_id for hit in res.hits)))
        return res

    monkeypatch.setattr(serve_mod, "query_event", wrapped_query)
    rerank_calls = 0

    def counting_reranker(pairs: Sequence[tuple[str, str]]) -> list[float]:
        nonlocal rerank_calls
        rerank_calls += 1
        return [1.0] * len(pairs)

    client = QdrantClient(":memory:")
    res = replay_benchmark(
        client,
        [ev2, ev1],
        HashingEmbedder(dim=16),
        fake_sparse,
        reranker=counting_reranker,
        rerank_depth=0,
        warmup=0,
        upsert=True,
    )
    assert res.warmup == 0
    assert res.reranked is False
    assert rerank_calls == 0
    assert seen == [(ev1.event_id, ()), (ev2.event_id, (ev1.event_id,))]


def test_replay_module_lazy_imports_without_optional_deps() -> None:
    import subprocess
    import sys

    script = (
        "import sys\n"
        "for mod in ('qdrant_client', 'fastembed', 'FlagEmbedding'):\n"
        "    sys.modules[mod] = None\n"
        "import semtriage.replay as r\n"
        "assert hasattr(r, 'causal_dedup')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_replay_cli_dedup_and_latency(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    t0 = datetime(2026, 10, 1, 12, 0, 0, tzinfo=UTC)
    events = [
        make_event(Source.NVD, "CVE-2026-0001", t0, cve_ids=("CVE-2026-0001",)),
        make_event(
            Source.GHSA,
            "GHSA-0000-0000-0001",
            t0 + timedelta(minutes=1),
            cve_ids=("CVE-2026-0001",),
        ),
        make_event(Source.NVD, "CVE-2026-0002", t0 + timedelta(days=1), cve_ids=("CVE-2026-0002",)),
        make_event(
            Source.GHSA,
            "GHSA-0000-0000-0002",
            t0 + timedelta(days=1, minutes=1),
            cve_ids=("CVE-2026-0002",),
        ),
    ]
    events_path = tmp_path / "events.jsonl"
    jsonl = "".join(event.model_dump_json() + "\n" for event in events)
    events_path.write_text(jsonl, encoding="utf-8")

    embedder = HashingEmbedder(dim=16)
    texts = [build_text(event, "truncate", max_chars=1000) for event in events]
    vectors = embedder.embed(texts)
    emb_path = tmp_path / "emb.npz"
    write_embeddings(
        emb_path,
        [e.event_id for e in events],
        texts,
        vectors,
        embedder=embedder.name,
        text_mode="truncate:1000",
    )

    dedup_out = tmp_path / "dedup.md"
    rc = main(
        [
            "dedup",
            "--events",
            str(events_path),
            "--embeddings",
            str(emb_path),
            "--split",
            "test",
            "--out",
            str(dedup_out),
        ]
    )
    assert rc == 0
    assert dedup_out.exists()
    assert "greedy unclaimed-once" in dedup_out.read_text(encoding="utf-8")
    assert "pairwise F1" in capsys.readouterr().out

    pytest.importorskip("qdrant_client")
    pytest.importorskip("fastembed")
    latency_out = tmp_path / "latency.md"
    rc_lat = main(
        [
            "latency",
            "--events",
            str(events_path),
            "--embedder",
            "hashing",
            "--max-events",
            "3",
            "--warmup",
            "1",
            "--out",
            str(latency_out),
        ]
    )
    assert rc_lat == 0
    assert latency_out.exists()
    assert "offline replay baseline" in latency_out.read_text(encoding="utf-8")
    assert "p95 (ms)" in capsys.readouterr().out

    # CLI argument and mismatch guards
    missing_dir_out = tmp_path / "missing_dir" / "out.md"
    with pytest.raises(SystemExit):
        main(
            [
                "dedup",
                "--events",
                str(events_path),
                "--embeddings",
                str(emb_path),
                "--out",
                str(missing_dir_out),
            ]
        )
    with pytest.raises(SystemExit):
        main(
            [
                "latency",
                "--events",
                str(events_path),
                "--seed-embeddings",
                str(emb_path),
                "--embedder",
                "hashing",
                "--dim",
                "32",
            ]
        )
    with pytest.raises(SystemExit):
        main(
            [
                "latency",
                "--events",
                str(events_path),
                "--seed-embeddings",
                str(emb_path),
                "--text-mode",
                "full",
            ]
        )
    with pytest.raises(SystemExit):
        main(
            [
                "latency",
                "--events",
                str(events_path),
                "--text-mode",
                "full",
                "--max-chars",
                "500",
            ]
        )
    with pytest.raises(SystemExit):
        main(["latency", "--events", str(events_path), "--warmup", "-1"])
    with pytest.raises(SystemExit):
        main(["latency", "--events", str(events_path), "--rerank-depth", "-1"])
    with pytest.raises(SystemExit):
        main(
            [
                "latency",
                "--events",
                str(events_path),
                "--qdrant-url",
                "http://127.0.0.1:6333",
                "--index-path",
                str(tmp_path / "idx"),
            ]
        )
