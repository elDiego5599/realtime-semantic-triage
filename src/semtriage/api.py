"""Authenticated HTTP API for online semantic triage."""

from __future__ import annotations

import argparse
import hmac
import logging
import os
import sys
import threading
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient

from semtriage.diagnose import (
    DegradeReason,
    Diagnosis,
    OllamaConfig,
    diagnose_event,
)
from semtriage.embed import Embedder, resolve_embedder
from semtriage.index import SparseEncoder, bm25_encoder, read_collection_meta
from semtriage.models import Event
from semtriage.rerank import Scorer, bge_reranker
from semtriage.retrieve import CONFIGS, M3_CONFIGS
from semtriage.serve import query_event
from semtriage.text_mode import build_text, parse_text_mode_label

logger = logging.getLogger(__name__)


class TriageRequest(BaseModel):
    """One event to triage against the index."""

    model_config = ConfigDict(extra="forbid")

    event: Event
    config: str = "hybrid"
    limit: int = Field(default=10, ge=1)
    prefetch_limit: int = Field(default=100, ge=1)
    upsert: bool = False
    rerank: bool = False
    rerank_depth: int = Field(default=50, ge=0)


class DiagnoseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event: Event
    config: str = "hybrid"
    limit: int = Field(default=10, ge=1, le=20)
    prefetch_limit: int = Field(default=100, ge=1)


class HitResponse(BaseModel):
    """One retrieved prior event."""

    event_id: str
    score: float
    text: str | None = None


class StageTimingsResponse(BaseModel):
    """Per-stage timings for one triage call, in milliseconds."""

    encode_ms: float
    retrieve_ms: float
    rerank_ms: float
    upsert_ms: float
    total_ms: float


class TriageResponse(BaseModel):
    """Outcome of triaging one event."""

    event_id: str
    hits: list[HitResponse]
    reranked: bool
    upserted: bool
    timings: StageTimingsResponse


class DiagnoseTimingsResponse(BaseModel):
    retrieve_ms: float
    diagnose_ms: float
    total_ms: float


class DiagnoseResponse(BaseModel):
    event_id: str
    hits: list[HitResponse]
    diagnosis: Diagnosis | None
    degraded: bool
    reason: DegradeReason | None
    model: str | None
    timings: DiagnoseTimingsResponse


def create_app(
    *,
    client: QdrantClient | None = None,
    embedder: Embedder | None = None,
    sparse: SparseEncoder | None = None,
    m3_sparse: SparseEncoder | None = None,
    reranker: Scorer | None = None,
    api_key: str | None = None,
    collection: str | None = None,
    ollama_config: OllamaConfig | None = None,
    ollama_http_client: httpx.Client | None = None,
) -> FastAPI:
    """Build the triage API, resolving and validating dependencies at startup."""
    if api_key is not None and not api_key.strip():
        raise ValueError("SEMTRIAGE_API_KEY must be non-empty")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved_api_key = (
            api_key if api_key is not None else os.environ.get("SEMTRIAGE_API_KEY", "")
        )
        if not resolved_api_key.strip():
            raise RuntimeError("SEMTRIAGE_API_KEY must be set and non-empty")
        resolved_collection = collection or os.environ.get("SEMTRIAGE_COLLECTION") or "events"

        owned_client = client is None
        if client is not None:
            resolved_client = client
        else:
            url = os.environ.get("QDRANT_URL")
            path = os.environ.get("QDRANT_PATH")
            if url and path:
                raise RuntimeError("QDRANT_URL and QDRANT_PATH are mutually exclusive")
            if url:
                resolved_client = QdrantClient(url=url)
            elif path:
                resolved_client = QdrantClient(path=path)
            else:
                raise RuntimeError("set QDRANT_URL or QDRANT_PATH to reach the index")

        resolved_ollama_client: httpx.Client | None = None
        try:
            resolved_ollama_config = ollama_config or OllamaConfig.from_env()
            resolved_ollama_client = ollama_http_client or httpx.Client(
                timeout=httpx.Timeout(
                    resolved_ollama_config.timeout, connect=resolved_ollama_config.connect_timeout
                )
            )
            meta = read_collection_meta(resolved_client, collection=resolved_collection)
            use_fp16 = os.environ.get("SEMTRIAGE_FP16", "1") != "0"
            resolved_embedder = (
                embedder
                if embedder is not None
                else resolve_embedder(meta.embedder, use_fp16=use_fp16)
            )
            if resolved_embedder.name != meta.embedder or resolved_embedder.dim != meta.dense_dim:
                raise RuntimeError(
                    f"embedder {resolved_embedder.name}/{resolved_embedder.dim} does not match "
                    f"index {meta.embedder}/{meta.dense_dim}"
                )
            resolved_sparse = sparse if sparse is not None else bm25_encoder()

            resolved_m3 = m3_sparse
            if resolved_m3 is None and meta.include_m3:
                embed_sparse = getattr(resolved_embedder, "embed_sparse", None)
                if embed_sparse is None:
                    raise RuntimeError(
                        "m3_sparse encoder is required for an index with include_m3=True"
                    )
                resolved_m3 = embed_sparse

            resolved_reranker = reranker
            if resolved_reranker is None and os.environ.get("SEMTRIAGE_RERANKER") == "1":
                resolved_reranker = bge_reranker(use_fp16=use_fp16)

            app.state.client = resolved_client
            app.state.embedder = resolved_embedder
            app.state.sparse = resolved_sparse
            app.state.m3_sparse = resolved_m3
            app.state.reranker = resolved_reranker
            app.state.meta = meta
            app.state.collection = resolved_collection
            app.state.api_key = resolved_api_key
            app.state.ollama_config = resolved_ollama_config
            app.state.ollama_http_client = resolved_ollama_client
            app.state.lock = threading.Lock()
            yield
        finally:
            if ollama_http_client is None and resolved_ollama_client is not None:
                resolved_ollama_client.close()
            if owned_client:
                resolved_client.close()

    app = FastAPI(title="semtriage", lifespan=lifespan)

    api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def _require_api_key(
        request: Request,
        provided: str | None = Security(api_key_header),
    ) -> None:
        expected: str = request.app.state.api_key
        if not hmac.compare_digest((provided or "").encode("utf-8"), expected.encode("utf-8")):
            raise HTTPException(status_code=401, detail="invalid API key")

    def _validate_request(body: TriageRequest | DiagnoseRequest, meta: object) -> str:
        if body.config not in CONFIGS:
            raise HTTPException(status_code=422, detail=f"unknown retrieval config: {body.config}")
        if body.config in M3_CONFIGS and not meta.include_m3:
            raise HTTPException(
                status_code=422,
                detail=f"config {body.config} requires an index with an m3 field",
            )
        text_mode, max_chars = parse_text_mode_label(meta.text_mode)
        query_text = build_text(body.event, text_mode, max_chars=max_chars)
        if not query_text.strip():
            raise HTTPException(status_code=422, detail="event text is empty after sanitization")
        return query_text

    def _run_retrieval(
        state: object,
        body: TriageRequest | DiagnoseRequest,
        query_text: str,
        *,
        reranker: Scorer | None,
        rerank_depth: int = 50,
        upsert: bool,
    ) -> tuple[object, list]:
        with state.lock:
            m3_vector = None
            if body.config in M3_CONFIGS or (state.meta.include_m3 and upsert):
                encoded = state.m3_sparse([query_text])
                if len(encoded) != 1:
                    raise RuntimeError("m3 encoder returned a different number of vectors")
                m3_vector = encoded[0]
            result = query_event(
                state.client,
                body.event,
                state.embedder,
                state.sparse,
                config=body.config,
                limit=body.limit,
                prefetch_limit=body.prefetch_limit,
                reranker=reranker,
                rerank_depth=rerank_depth,
                collection=state.collection,
                upsert=upsert,
                m3_vector=m3_vector,
            )
        if result.timings is None:
            raise RuntimeError("retrieval timings unavailable")
        # Fused scores can tie; order equal scores deterministically by event id.
        hits = sorted(result.hits, key=lambda hit: (-hit.score, hit.event_id))
        return result, hits

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """Report liveness without touching any backend."""
        return {"status": "ok"}

    @app.post("/triage", dependencies=[Depends(_require_api_key)])
    def triage(body: TriageRequest, request: Request) -> TriageResponse:
        """Retrieve similar prior events for one event, optionally indexing it."""
        state = request.app.state
        query_text = _validate_request(body, state.meta)

        reranker = state.reranker
        if body.rerank and reranker is None:
            raise HTTPException(status_code=503, detail="reranker is not configured")

        try:
            result, hits = _run_retrieval(
                state,
                body,
                query_text,
                reranker=reranker if body.rerank else None,
                rerank_depth=body.rerank_depth,
                upsert=body.upsert,
            )
        except Exception as exc:
            logger.exception("triage backend failure")
            raise HTTPException(status_code=503, detail="triage backend unavailable") from exc

        timings = result.timings
        return TriageResponse(
            event_id=result.event_id,
            hits=[
                HitResponse(event_id=hit.event_id, score=hit.score, text=hit.text) for hit in hits
            ],
            reranked=result.reranked,
            upserted=result.upserted,
            timings=StageTimingsResponse(
                encode_ms=timings.encode_ms,
                retrieve_ms=timings.retrieve_ms,
                rerank_ms=timings.rerank_ms,
                upsert_ms=timings.upsert_ms,
                total_ms=timings.total_ms,
            ),
        )

    @app.post(
        "/diagnose", response_model=DiagnoseResponse, dependencies=[Depends(_require_api_key)]
    )
    def diagnose(body: DiagnoseRequest, request: Request) -> DiagnoseResponse:
        """Retrieve similar prior advisories and ask local Ollama for a cited diagnosis."""
        state = request.app.state
        query_text = _validate_request(body, state.meta)
        started = time.perf_counter_ns()
        try:
            result, hits = _run_retrieval(
                state,
                body,
                query_text,
                reranker=None,
                upsert=False,
            )
        except Exception as exc:
            logger.exception("diagnose retrieval backend failure")
            raise HTTPException(status_code=503, detail="triage backend unavailable") from exc
        outcome = diagnose_event(
            query_text, hits, config=state.ollama_config, http_client=state.ollama_http_client
        )
        return DiagnoseResponse(
            event_id=result.event_id,
            hits=[HitResponse(event_id=h.event_id, score=h.score, text=h.text) for h in hits],
            diagnosis=outcome.diagnosis,
            degraded=outcome.degraded,
            reason=outcome.reason,
            model=outcome.model,
            timings=DiagnoseTimingsResponse(
                retrieve_ms=result.timings.total_ms,
                diagnose_ms=outcome.diagnose_ms,
                total_ms=(time.perf_counter_ns() - started) / 1_000_000,
            ),
        )

    return app


def main(argv: Sequence[str] | None = None) -> int:
    """Run the triage API server."""
    parser = argparse.ArgumentParser(description="Serve the semtriage HTTP API")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument(
        "--collection",
        default=os.environ.get("SEMTRIAGE_COLLECTION") or "events",
        help="Qdrant collection name",
    )
    args = parser.parse_args(argv)

    if not os.environ.get("SEMTRIAGE_API_KEY", "").strip():
        print("SEMTRIAGE_API_KEY must be set and non-empty", file=sys.stderr)
        return 2

    uvicorn.run(create_app(collection=args.collection), host=args.host, port=args.port)
    return 0


def cli() -> None:
    """Console entry point."""
    raise SystemExit(main())
