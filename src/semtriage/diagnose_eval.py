"""Deterministic retrieval and local diagnosis evaluation runner."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from semtriage.baseline import labeled_events, load_events
from semtriage.diagnose import DegradeReason, DiagnosisOutcome, OllamaConfig, diagnose_event
from semtriage.holdout import split_by_cve
from semtriage.models import Event


def _published_us(value: datetime) -> int:
    # Keep this pure helper importable in the core tier, where index imports Qdrant.
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    return (value.astimezone(UTC) - epoch) // timedelta(microseconds=1)


def _percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * p))]


def select_eval_events(
    events: Sequence[Event],
    *,
    split: str = "test",
    train_fraction: float = 0.7,
    max_events: int = 200,
) -> list[Event]:
    if max_events < 0:
        raise ValueError("max_events must be non-negative")
    if split == "all":
        selected = list(events)
    elif split == "test":
        kept, _, _ = labeled_events(events)
        _, indices = split_by_cve(kept, train_fraction)
        selected = [kept[i] for i in indices]
    else:
        raise ValueError(f"unknown split: {split}")
    return sorted(selected, key=lambda e: (_published_us(e.published), e.event_id))[:max_events]


@dataclass(frozen=True, slots=True)
class EvalRecord:
    event_id: str
    query_cve_ids: frozenset[str]
    hit_cve_ids_by_id: dict[str, frozenset[str]]
    n_hits: int
    retrieve_ms: float
    outcome: DiagnosisOutcome
    total_ms: float


@dataclass(frozen=True, slots=True)
class DiagnoseEvalSummary:
    total_events: int
    no_hits_count: int
    no_hits_rate: float
    ollama_calls: int
    degraded_count: int
    degraded_rate: float
    degraded_by_reason: dict[DegradeReason, int]
    json_schema_valid_count: int
    json_schema_valid_rate: float
    raw_invalid_citation_events: int
    raw_invalid_citation_rate: float
    post_filter_invalid_citations: int
    grounding_eligible_count: int
    grounding_matched_count: int
    grounding_cve_share_rate: float
    cold_diagnose_ms: float | None
    cold_total_ms: float | None
    warm_retrieve_p50_ms: float | None
    warm_retrieve_p95_ms: float | None
    warm_diagnose_p50_ms: float | None
    warm_diagnose_p95_ms: float | None
    warm_total_p50_ms: float | None
    warm_total_p95_ms: float | None
    retrieve_p50_ms: float | None
    retrieve_p95_ms: float | None
    retrieval_only_p50_ms: float | None


def summarize_eval(
    records: Sequence[EvalRecord], *, retrieval_only_p50_ms: float | None = None
) -> DiagnoseEvalSummary:
    n = len(records)
    calls = [r for r in records if r.outcome.reason != "no_hits"]
    warm = calls[1:]
    no_hits = sum(r.outcome.reason == "no_hits" for r in records)
    degraded = sum(r.outcome.degraded for r in records)
    reasons = Counter(r.outcome.reason for r in records if r.outcome.degraded)
    schema_ok = sum(
        r.outcome.reason not in {"ollama_unavailable", "timeout", "invalid_output"} for r in calls
    )
    invalid = sum(r.outcome.raw_invalid_citations > 0 for r in calls)
    eligible = matched = 0
    for record in records:
        if record.outcome.degraded or record.outcome.diagnosis is None or not record.query_cve_ids:
            continue
        sharing = {
            event_id
            for event_id, cves in record.hit_cve_ids_by_id.items()
            if cves & record.query_cve_ids
        }
        if sharing:
            eligible += 1
            matched += bool(set(record.outcome.diagnosis.citations) & sharing)
    post_filter_invalid = sum(
        citation not in r.hit_cve_ids_by_id
        for r in records
        if r.outcome.diagnosis is not None
        for citation in r.outcome.diagnosis.citations
    )
    return DiagnoseEvalSummary(
        n,
        no_hits,
        no_hits / n if n else 0,
        len(calls),
        degraded,
        degraded / n if n else 0,
        dict(reasons),
        schema_ok,
        schema_ok / len(calls) if calls else 0,
        invalid,
        invalid / len(calls) if calls else 0,
        post_filter_invalid,
        eligible,
        matched,
        matched / eligible if eligible else 0,
        calls[0].outcome.diagnose_ms if calls else None,
        calls[0].total_ms if calls else None,
        _percentile([r.retrieve_ms for r in warm], 0.5),
        _percentile([r.retrieve_ms for r in warm], 0.95),
        _percentile([r.outcome.diagnose_ms for r in warm], 0.5),
        _percentile([r.outcome.diagnose_ms for r in warm], 0.95),
        _percentile([r.total_ms for r in warm], 0.5),
        _percentile([r.total_ms for r in warm], 0.95),
        _percentile([r.retrieve_ms for r in records], 0.5),
        _percentile([r.retrieve_ms for r in records], 0.95),
        retrieval_only_p50_ms,
    )


def format_eval_report(summary: DiagnoseEvalSummary, *, config: str, model: str) -> str:
    breakdown = ", ".join(
        f"{reason}={count}" for reason, count in sorted(summary.degraded_by_reason.items())
    )
    return "\n".join(
        [
            f"# Diagnosis evaluation: {config}",
            f"Model: {model}",
            "",
            "## Outcomes",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Events | {summary.total_events} |",
            f"| No hits | {summary.no_hits_count} ({summary.no_hits_rate:.1%}) |",
            f"| Ollama calls | {summary.ollama_calls} |",
            f"| Degraded | {summary.degraded_count} ({summary.degraded_rate:.1%}) |",
            f"| Degraded by reason | {breakdown or 'none'} |",
            f"| JSON/schema valid | {summary.json_schema_valid_count} "
            f"({summary.json_schema_valid_rate:.1%}) |",
            f"| Raw invalid citation events | {summary.raw_invalid_citation_events} "
            f"({summary.raw_invalid_citation_rate:.1%}) |",
            f"| Post-filter invalid citations | {summary.post_filter_invalid_citations} |",
            f"| Grounding CVE share | {summary.grounding_matched_count}/"
            f"{summary.grounding_eligible_count} ({summary.grounding_cve_share_rate:.1%}) |",
            "",
            "## Latency (ms)",
            "",
            f"Cold diagnose/total: {summary.cold_diagnose_ms}/{summary.cold_total_ms}",
            f"Warm retrieve p50/p95: {summary.warm_retrieve_p50_ms}/{summary.warm_retrieve_p95_ms}",
            f"Warm diagnose p50/p95: {summary.warm_diagnose_p50_ms}/{summary.warm_diagnose_p95_ms}",
            f"Warm total p50/p95: {summary.warm_total_p50_ms}/{summary.warm_total_p95_ms}",
            f"Retrieval only p50: {summary.retrieval_only_p50_ms}",
        ]
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate local Ollama diagnosis")
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--split", choices=("test", "all"), default="test")
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--max-events", type=int, default=200)
    parser.add_argument("--config", default="hybrid")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--prefetch-limit", type=int, default=100)
    parser.add_argument("--embedder", choices=("bge-m3", "hashing"), default="bge-m3")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--fp16", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--qdrant-url")
    group.add_argument("--index-path")
    parser.add_argument("--collection", default="events")
    parser.add_argument("--ollama-url")
    parser.add_argument("--ollama-model")
    parser.add_argument("--ollama-timeout", type=float)
    parser.add_argument("--triage-check", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.triage_check < 0:
        parser.error("--triage-check must be non-negative")
    if not args.qdrant_url and not args.index_path:
        parser.error("set --qdrant-url or --index-path")
    from qdrant_client import QdrantClient

    from semtriage.embed import BgeM3Embedder, HashingEmbedder
    from semtriage.index import bm25_encoder, read_collection_meta
    from semtriage.retrieve import M3_CONFIGS
    from semtriage.serve import query_event
    from semtriage.text_mode import build_text, parse_text_mode_label

    loaded_events = load_events(args.events)
    events = select_eval_events(
        loaded_events,
        split=args.split,
        train_fraction=args.train_fraction,
        max_events=args.max_events,
    )
    base_config = OllamaConfig.from_env()
    config = OllamaConfig(
        url=base_config.url if args.ollama_url is None else args.ollama_url,
        model=base_config.model if args.ollama_model is None else args.ollama_model,
        timeout=base_config.timeout if args.ollama_timeout is None else args.ollama_timeout,
        connect_timeout=base_config.connect_timeout,
        keep_alive=base_config.keep_alive,
        num_ctx=base_config.num_ctx,
        num_predict=base_config.num_predict,
    )
    client = (
        QdrantClient(url=args.qdrant_url) if args.qdrant_url else QdrantClient(path=args.index_path)
    )
    try:
        embedder = (
            HashingEmbedder(dim=args.dim)
            if args.embedder == "hashing"
            else BgeM3Embedder(use_fp16=args.fp16)
        )
        meta = read_collection_meta(client, collection=args.collection)
        text_mode, max_chars = parse_text_mode_label(meta.text_mode)
        sparse = bm25_encoder()
        m3_sparse = getattr(embedder, "embed_sparse", None)
        records = []
        retrieval_only = []
        for event in events[: args.triage_check]:
            query = build_text(event, text_mode, max_chars=max_chars)
            m3_vector = m3_sparse([query])[0] if args.config in M3_CONFIGS and m3_sparse else None
            checked = query_event(
                client,
                event,
                embedder,
                sparse,
                config=args.config,
                limit=args.limit,
                prefetch_limit=args.prefetch_limit,
                reranker=None,
                upsert=False,
                m3_vector=m3_vector,
                collection=args.collection,
            )
            retrieval_only.append(checked.timings.total_ms)
        by_id = {event.event_id: frozenset(event.cve_ids) for event in loaded_events}
        http_timeout = httpx.Timeout(config.timeout, connect=config.connect_timeout)
        with httpx.Client(timeout=http_timeout) as http_client:
            for event in events:
                query = build_text(event, text_mode, max_chars=max_chars)
                m3_vector = (
                    m3_sparse([query])[0] if args.config in M3_CONFIGS and m3_sparse else None
                )
                result = query_event(
                    client,
                    event,
                    embedder,
                    sparse,
                    config=args.config,
                    limit=args.limit,
                    prefetch_limit=args.prefetch_limit,
                    reranker=None,
                    upsert=False,
                    m3_vector=m3_vector,
                    collection=args.collection,
                )
                hits = result.hits
                outcome = diagnose_event(query, hits, config=config, http_client=http_client)
                records.append(
                    EvalRecord(
                        event.event_id,
                        frozenset(event.cve_ids),
                        {h.event_id: by_id.get(h.event_id, frozenset()) for h in hits},
                        len(hits),
                        result.timings.total_ms,
                        outcome,
                        result.timings.total_ms + outcome.diagnose_ms,
                    )
                )
    finally:
        client.close()
    report = format_eval_report(
        summarize_eval(records, retrieval_only_p50_ms=_percentile(retrieval_only, 0.5)),
        config=args.config,
        model=config.model,
    )
    print(report)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
