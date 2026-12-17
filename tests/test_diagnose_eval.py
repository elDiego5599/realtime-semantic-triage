import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from semtriage.diagnose import Diagnosis, DiagnosisOutcome
from semtriage.diagnose_eval import (
    EvalRecord,
    build_sample_payload,
    format_eval_report,
    pick_sample_priority,
    select_eval_events,
    summarize_eval,
)
from semtriage.models import Event, Source


def event(
    index: int,
    cve: str | None,
    *,
    source: Source = Source.NVD,
    when: datetime | None = None,
) -> Event:
    ts = when or (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=index))
    return Event(
        event_id=f"{source.value}:{index}",
        source=source,
        source_id=str(index),
        published=ts,
        modified=ts,
        text="advisory",
        cve_ids=(cve,) if cve else (),
        cwe_ids=(),
        ecosystems=(),
        packages=(),
        products=(),
        cna=None,
        severity=None,
    )


def test_select_all_is_sorted_and_sliced() -> None:
    events = [event(2, None), event(0, None), event(1, None)]
    assert [e.event_id for e in select_eval_events(events, split="all", max_events=2)] == [
        "nvd:0",
        "nvd:1",
    ]


def test_select_test_uses_cve_holdout_without_hit_prefilter() -> None:
    events = [event(i, f"CVE-{i}") for i in range(10)]
    selected = select_eval_events(events, split="test", train_fraction=0.5, max_events=2)
    assert [e.event_id for e in selected] == ["nvd:5", "nvd:6"]


def test_summary_metrics_and_report() -> None:
    diagnosis = Diagnosis(
        summary="s",
        likely_cause="c",
        severity="HIGH",
        recommended_actions=[],
        confidence="high",
        citations=["hit"],
    )
    records = [
        EvalRecord(
            "none", frozenset(), {}, 0, 1, DiagnosisOutcome(None, True, "no_hits", None, 0), 1
        ),
        EvalRecord(
            "bad",
            frozenset({"CVE-1"}),
            {"hit": frozenset({"CVE-1"})},
            1,
            2,
            DiagnosisOutcome(None, True, "invalid_citation", "m", 4, 1),
            6,
        ),
        EvalRecord(
            "ok",
            frozenset({"CVE-1"}),
            {"hit": frozenset({"CVE-1"})},
            1,
            3,
            DiagnosisOutcome(diagnosis, False, None, "m", 5),
            8,
        ),
    ]
    summary = summarize_eval(records, retrieval_only_p50_ms=2.5)
    assert summary.no_hits_count == 1 and summary.ollama_calls == 2
    assert summary.degraded_by_reason["invalid_citation"] == 1
    assert summary.json_schema_valid_rate == 1
    assert summary.raw_invalid_citation_rate == 0.5
    assert summary.post_filter_invalid_citations == 0
    assert summary.grounding_eligible_count == summary.grounding_matched_count == 1
    assert summary.cold_diagnose_ms == 4 and summary.warm_diagnose_p50_ms == 5
    assert summary.retrieval_only_p50_ms == 2.5
    report = format_eval_report(summary, config="hybrid", model="qwen")
    assert "Outcomes" in report and "Latency" in report and "CVE share" in report
    assert "invalid_citation=1" in report
    assert "Post-filter invalid citations | 0" in report


def test_post_filter_invalid_citations_counts_unretrieved_ids() -> None:
    bad_diag = Diagnosis(
        summary="s",
        likely_cause="c",
        severity="LOW",
        recommended_actions=[],
        confidence="low",
        citations=["not-retrieved"],
    )
    rec = EvalRecord(
        "q1",
        frozenset(),
        {"retrieved-hit": frozenset()},
        1,
        1.0,
        DiagnosisOutcome(bad_diag, False, None, "m", 2.0),
        3.0,
    )
    summary = summarize_eval([rec])
    assert summary.post_filter_invalid_citations == 1


def test_select_eval_events_cve_overlap_only_filters_prior_pairs() -> None:
    same_ts = datetime(2026, 1, 10, tzinfo=UTC)
    events = [
        # Tune side (earliest CVE-0, CVE-1, CVE-2)
        event(0, "CVE-0"),
        event(1, "CVE-1"),
        event(2, "CVE-2"),
        event(3, "CVE-3"),
        # Test side:
        # CVE-4 singleton -> excluded
        event(4, "CVE-4"),
        # CVE-5 cross-source pair at distinct timestamps: first excluded, second included
        event(5, "CVE-5", source=Source.NVD),
        event(6, "CVE-5", source=Source.GHSA),
        # CVE-6 same microsecond timestamp pair -> both included
        event(7, "CVE-6", source=Source.NVD, when=same_ts),
        event(8, "CVE-6", source=Source.GHSA, when=same_ts),
        # Unlabeled event in split="all" -> excluded under cve_overlap_only
        event(9, None),
    ]
    test_overlap = select_eval_events(
        events, split="test", train_fraction=0.5, max_events=10, cve_overlap_only=True
    )
    assert [e.event_id for e in test_overlap] == ["ghsa:6", "ghsa:8", "nvd:7"]

    all_overlap = select_eval_events(events, split="all", max_events=10, cve_overlap_only=True)
    assert [e.event_id for e in all_overlap] == ["ghsa:6", "ghsa:8", "nvd:7"]


@dataclass
class _StubHit:
    event_id: str
    score: float
    text: str | None


def test_build_sample_payload_and_priority() -> None:
    ev_ghsa = event(10, "CVE-10", source=Source.GHSA)
    ev_nvd = event(11, "CVE-10", source=Source.NVD)
    hits = [_StubHit("nvd:1", 0.91, "prior advisory text")]
    diag = Diagnosis(
        summary="Matched prior advisory",
        likely_cause="Buffer overflow",
        severity="HIGH",
        recommended_actions=["Upgrade package"],
        confidence="high",
        citations=["nvd:1"],
    )
    ok_outcome = DiagnosisOutcome(diag, False, None, "qwen3:8b", 123.4)
    degraded_outcome = DiagnosisOutcome(None, True, "invalid_citation", "qwen3:8b", 50.0, 1)

    assert pick_sample_priority(ev_ghsa, degraded_outcome, has_shared_citation=True) == 0
    assert pick_sample_priority(ev_ghsa, ok_outcome, has_shared_citation=False) == 1
    assert pick_sample_priority(ev_nvd, ok_outcome, has_shared_citation=True) == 2
    assert pick_sample_priority(ev_ghsa, ok_outcome, has_shared_citation=True) == 3

    payload = build_sample_payload(
        ev_ghsa,
        hits,
        ok_outcome,
        config="hybrid",
        limit=10,
        retrieve_ms=12.5,
        shared_cves=("CVE-10",),
    )
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["request"]["config"] == "hybrid"
    assert decoded["request"]["limit"] == 10
    assert decoded["request"]["event"]["event_id"] == "ghsa:10"
    assert decoded["response"]["event_id"] == "ghsa:10"
    assert decoded["response"]["hits"] == [
        {"event_id": "nvd:1", "score": 0.91, "text": "prior advisory text"}
    ]
    assert decoded["response"]["diagnosis"]["citations"] == ["nvd:1"]
    assert decoded["response"]["timings"] == {
        "retrieve_ms": 12.5,
        "diagnose_ms": 123.4,
        "total_ms": 135.9,
    }
    assert decoded["shared_cves"] == ["CVE-10"]
