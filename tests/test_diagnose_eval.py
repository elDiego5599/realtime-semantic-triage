from datetime import UTC, datetime, timedelta

from semtriage.diagnose import Diagnosis, DiagnosisOutcome
from semtriage.diagnose_eval import (
    EvalRecord,
    format_eval_report,
    select_eval_events,
    summarize_eval,
)
from semtriage.models import Event, Source


def event(index: int, cve: str | None) -> Event:
    when = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=index)
    return Event(
        event_id=f"nvd:{index}",
        source=Source.NVD,
        source_id=str(index),
        published=when,
        modified=when,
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
