import json
from dataclasses import dataclass

import httpx
import pytest

from semtriage.diagnose import OllamaConfig, build_messages, diagnose_event


@dataclass
class Hit:
    event_id: str
    score: float = 0.9
    text: str | None = "prior advisory"


def reply(content: str) -> httpx.Response:
    return httpx.Response(200, json={"message": {"content": content}})


def test_prompt_uses_untrusted_snippets_without_identifiers() -> None:
    messages = build_messages("Q" * 700, [Hit("nvd:CVE-2025-1234", text="A" * 700)])
    prompt = "\n".join(message["content"] for message in messages)
    assert "<untrusted_query>" in prompt and "<untrusted_hit>" in prompt
    assert "Q" * 600 in prompt and "Q" * 601 not in prompt
    assert "[1]" in prompt and "A" * 600 in prompt and "A" * 601 not in prompt
    assert "nvd:CVE-2025-1234" not in prompt and "CVE-2025-1234" not in prompt


def test_valid_response_verifies_and_deduplicates_citations() -> None:
    content = json.dumps(
        {
            "summary": " s ",
            "likely_cause": " c ",
            "severity": "HIGH",
            "recommended_actions": [" a ", " ", "b", "c", "d", "e", "f"],
            "confidence": "high",
            "citations": [2, 1, 2],
        }
    )
    client = httpx.Client(transport=httpx.MockTransport(lambda _: reply(content)))
    hits = [Hit("one"), Hit("two")]
    outcome = diagnose_event("query", hits, config=OllamaConfig(), http_client=client)
    assert outcome.degraded is False and outcome.diagnosis is not None
    assert outcome.diagnosis.summary == "s"
    assert outcome.diagnosis.likely_cause == "c"
    assert outcome.diagnosis.citations == ["two", "one"]
    assert outcome.diagnosis.recommended_actions == ["a", "b", "c", "d", "e"]
    client.close()


def test_empty_hits_do_not_call_transport() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("called")))
    outcome = diagnose_event("query", [], http_client=client)
    assert outcome.reason == "no_hits" and outcome.diagnosis is None and outcome.degraded
    client.close()


@pytest.mark.parametrize("indices", [[], [0], [3], [-1], [1, 99], [True], ["1"]])
def test_invalid_citations_fail_closed(indices) -> None:
    data = {
        "summary": "s",
        "likely_cause": "c",
        "severity": "LOW",
        "recommended_actions": [],
        "confidence": "low",
        "citations": indices,
    }
    client = httpx.Client(transport=httpx.MockTransport(lambda _: reply(json.dumps(data))))
    outcome = diagnose_event("query", [Hit("one"), Hit("two")], http_client=client)
    assert outcome.diagnosis is None
    assert outcome.reason in {"invalid_citation", "invalid_output"}
    client.close()


def test_think_and_markdown_wrappers_are_removed() -> None:
    data = {
        "summary": "s",
        "likely_cause": "c",
        "severity": "LOW",
        "recommended_actions": [],
        "confidence": "low",
        "citations": [1],
    }
    content = "<think>reasoning</think>```json\n" + json.dumps(data) + "\n```"
    client = httpx.Client(transport=httpx.MockTransport(lambda _: reply(content)))
    assert diagnose_event("q", [Hit("one")], http_client=client).diagnosis is not None
    client.close()


def test_ollama_config_reads_defaults_and_rejects_bad_timeout(monkeypatch) -> None:
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT", raising=False)
    assert OllamaConfig.from_env().model == "qwen3:8b"
    monkeypatch.setenv("OLLAMA_TIMEOUT", "nan")
    with pytest.raises(ValueError):
        OllamaConfig.from_env()


def test_ollama_request_payload_options_and_format() -> None:
    captured: list[tuple[str, dict]] = []
    valid = {
        "summary": "s",
        "likely_cause": "c",
        "severity": "MEDIUM",
        "recommended_actions": [],
        "confidence": "medium",
        "citations": [1],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request.url.path, json.loads(request.content.decode("utf-8"))))
        return reply(json.dumps(valid))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        outcome = diagnose_event("q", [Hit("one")], config=OllamaConfig(), http_client=client)
    assert outcome.diagnosis is not None
    assert len(captured) == 1
    path, payload = captured[0]
    assert path == "/api/chat"
    assert payload["model"] == "qwen3:8b"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["keep_alive"] == "10m"
    assert payload["options"] == {"temperature": 0, "num_ctx": 8192, "num_predict": 512}
    assert set(payload["format"]["properties"]) == {
        "summary",
        "likely_cause",
        "severity",
        "recommended_actions",
        "confidence",
        "citations",
    }


def test_transport_failures_map_to_timeout_or_ollama_unavailable() -> None:
    def raise_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    def raise_connect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(raise_timeout)) as timeout_client:
        out_timeout = diagnose_event("q", [Hit("one")], http_client=timeout_client)
    assert out_timeout.degraded and out_timeout.diagnosis is None
    assert out_timeout.reason == "timeout"

    with httpx.Client(transport=httpx.MockTransport(raise_connect)) as conn_client:
        out_conn = diagnose_event("q", [Hit("one")], http_client=conn_client)
    assert out_conn.degraded and out_conn.diagnosis is None
    assert out_conn.reason == "ollama_unavailable"

    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(502, text="bad gateway"))
    ) as http_err_client:
        out_502 = diagnose_event("q", [Hit("one")], http_client=http_err_client)
    assert out_502.degraded and out_502.diagnosis is None
    assert out_502.reason == "ollama_unavailable"


@pytest.mark.parametrize(
    "outer_response",
    [
        httpx.Response(200, text="not-json"),
        httpx.Response(200, json={"unexpected": 1}),
        reply("not-json"),
        reply(
            json.dumps(
                {
                    "summary": "   ",
                    "likely_cause": "c",
                    "severity": "LOW",
                    "recommended_actions": [],
                    "confidence": "low",
                    "citations": [1],
                }
            )
        ),
        reply(
            json.dumps(
                {
                    "summary": "s",
                    "likely_cause": "",
                    "severity": "LOW",
                    "recommended_actions": [],
                    "confidence": "low",
                    "citations": [1],
                }
            )
        ),
        reply(
            json.dumps(
                {
                    "summary": "s",
                    "likely_cause": "c",
                    "severity": "EXTREME",
                    "recommended_actions": [],
                    "confidence": "low",
                    "citations": [1],
                }
            )
        ),
        reply(
            json.dumps(
                {
                    "summary": "s",
                    "likely_cause": "c",
                    "severity": "LOW",
                    "recommended_actions": [],
                    "confidence": "low",
                    "citations": [1],
                    "extra": "nope",
                }
            )
        ),
    ],
)
def test_invalid_output_payloads_fail_closed(outer_response: httpx.Response) -> None:
    with httpx.Client(transport=httpx.MockTransport(lambda _: outer_response)) as client:
        outcome = diagnose_event("q", [Hit("one")], http_client=client)
    assert outcome.degraded and outcome.diagnosis is None and outcome.reason == "invalid_output"
