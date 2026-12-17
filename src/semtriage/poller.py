"""Incremental NVD and GHSA poller that keeps the local index in sync."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import tempfile
import threading
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from semtriage.bronze import BronzeWriter
from semtriage.clients import GhsaClient, NvdClient
from semtriage.embed import Embedder, resolve_embedder
from semtriage.models import Event, Source
from semtriage.normalize import normalize_ghsa, normalize_nvd
from semtriage.text_mode import build_text, parse_text_mode_label

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from semtriage.index import SparseEncoder
    from semtriage.sparse_cache import Sparse

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PollSourceStats:
    """Counts for one source during one poll step."""

    fetched: int = 0
    written: int = 0
    upserted: int = 0
    deleted: int = 0


@dataclass(frozen=True, slots=True)
class PollResult:
    """Per-source counts and updated watermarks from one poll step."""

    sources: dict[Source, PollSourceStats]
    state: dict[Source, datetime]


def load_state(path: Path | str) -> dict[Source, datetime]:
    """Load source watermarks from `path`, returning empty when the file is missing."""
    state_path = Path(path)
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"unable to read poller state {state_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("poller state must be a JSON object")

    state: dict[Source, datetime] = {}
    for key, value in data.items():
        try:
            source = Source(key)
            if not isinstance(value, str):
                raise ValueError("timestamp must be a string")
            parsed = datetime.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"bad poller state entry {key!r}: {exc}") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        state[source] = parsed.astimezone(UTC)
    return state


def save_state(path: Path | str, state: Mapping[Source, datetime]) -> None:
    """Atomically write source watermarks to `path` as UTC ISO 8601 strings."""
    state_path = Path(path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        source.value: watermark.astimezone(UTC).isoformat() for source, watermark in state.items()
    }
    text = json.dumps(payload, sort_keys=True) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        dir=state_path.parent,
        prefix=f".{state_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, state_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _parse_utc(value: str) -> datetime:
    """Parse an ISO 8601 timestamp and normalize it to UTC."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _nvd_revision(record: dict) -> tuple[str, datetime]:
    cve = record["cve"]
    return cve["id"], _parse_utc(cve["lastModified"])


def _ghsa_revision(record: dict) -> tuple[str, datetime]:
    return record["ghsa_id"], _parse_utc(record["updated_at"])


def poll_once(
    *,
    client: QdrantClient,
    embedder: Embedder,
    sparse: SparseEncoder,
    writer: BronzeWriter,
    state_path: Path | str,
    nvd: NvdClient | None = None,
    ghsa: GhsaClient | None = None,
    m3_sparse: SparseEncoder | None = None,
    collection: str = "events",
    overlap: timedelta = timedelta(seconds=3600),
    now: datetime | None = None,
) -> PollResult:
    """Fetch each enabled source since its watermark and sync the index."""
    if overlap < timedelta(0):
        raise ValueError(f"overlap must be non-negative, got {overlap}")
    from semtriage.index import (
        delete_events,
        published_us,
        read_collection_meta,
        upsert_events,
    )

    meta = read_collection_meta(client, collection=collection)
    if embedder.name != meta.embedder or embedder.dim != meta.dense_dim:
        raise ValueError(
            f"embedder {embedder.name}/{embedder.dim} does not match index "
            f"{meta.embedder}/{meta.dense_dim}"
        )
    if meta.include_m3 and m3_sparse is None:
        raise ValueError("m3_sparse is required for an index with include_m3=True")
    m3_encoder = m3_sparse if meta.include_m3 else None
    text_mode, max_chars = parse_text_mode_label(meta.text_mode)

    state = load_state(state_path)
    new_state = dict(state)
    if now is None:
        window_end = datetime.now(UTC)
    elif now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    else:
        window_end = now.astimezone(UTC)

    def window_start_for(source: Source) -> datetime:
        if source in state:
            return state[source] - overlap
        warnings.warn(
            f"no watermark for source {source.value!r}; polling the overlap window",
            stacklevel=3,
        )
        return window_end - overlap

    def poll_source(
        source: Source,
        fetch_records: Callable[[datetime, datetime], Iterable[dict]],
        revision: Callable[[dict], tuple[str, datetime]],
        normalize: Callable[[dict], Event | None],
    ) -> PollSourceStats:
        window_start = window_start_for(source)
        if window_start >= window_end:
            if source not in state:
                new_state[source] = window_end
                save_state(state_path, new_state)
            return PollSourceStats()

        fetched = 0
        written = 0
        latest: dict[str, dict] = {}
        latest_modified: dict[str, datetime] = {}
        for record in fetch_records(window_start, window_end):
            fetched += 1
            if writer.write(source, record):
                written += 1
            source_id, modified = revision(record)
            if source_id not in latest_modified or modified >= latest_modified[source_id]:
                latest[source_id] = record
                latest_modified[source_id] = modified

        to_delete: set[str] = set()
        to_upsert: list[tuple[Event, str]] = []
        for source_id, record in latest.items():
            event = normalize(record)
            if event is None:
                to_delete.add(f"{source.value}:{source_id}")
                continue
            text = build_text(event, text_mode, max_chars=max_chars)
            if not text.strip():
                to_delete.add(f"{source.value}:{source_id}")
                continue
            to_upsert.append((event, text))

        deleted = len(delete_events(client, sorted(to_delete), collection=collection, wait=True))
        to_upsert.sort(key=lambda item: (published_us(item[0].published), item[0].event_id))
        if to_upsert:
            events = [event for event, _ in to_upsert]
            texts = [text for _, text in to_upsert]
            dense = embedder.embed(texts)
            m3_vectors: Sequence[Sparse] | None = (
                m3_encoder(texts) if m3_encoder is not None else None
            )
            upsert_events(
                client,
                events,
                dense,
                texts,
                sparse,
                meta=meta,
                collection=collection,
                m3=m3_vectors,
                wait=True,
            )

        new_state[source] = window_end
        save_state(state_path, new_state)
        return PollSourceStats(
            fetched=fetched,
            written=written,
            upserted=len(to_upsert),
            deleted=deleted,
        )

    sources: dict[Source, PollSourceStats] = {}
    if nvd is not None:
        sources[Source.NVD] = poll_source(
            Source.NVD,
            lambda start, end: nvd.iter_cves(start, end, field="modified"),
            _nvd_revision,
            normalize_nvd,
        )
    if ghsa is not None:
        sources[Source.GHSA] = poll_source(
            Source.GHSA,
            lambda start, end: ghsa.iter_advisories(start, end, field="updated"),
            _ghsa_revision,
            normalize_ghsa,
        )
    return PollResult(sources=sources, state=new_state)


def run_poller(
    step_fn: Callable[[], PollResult],
    *,
    interval: float,
    stop_event: threading.Event | None = None,
) -> int:
    """Repeatedly run `step_fn` until `stop_event` is set, returning 130."""
    event = stop_event if stop_event is not None else threading.Event()
    while not event.is_set():
        step_fn()
        if event.is_set():
            return 130
        event.wait(interval)
    return 130


def main(argv: Sequence[str] | None = None, *, http: httpx.Client | None = None) -> int:
    """Run one poll or loop until interrupted."""
    parser = argparse.ArgumentParser(description="Poll NVD and GHSA into the advisory index")
    parser.add_argument("--once", action="store_true", help="Poll once and exit")
    parser.add_argument("--interval", type=float, default=300.0, help="Seconds between polls")
    parser.add_argument(
        "--overlap", type=float, default=3600.0, help="Seconds of window overlap per poll"
    )
    parser.add_argument("--state", type=Path, default=Path("data/poller-state.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/bronze"))
    parser.add_argument("--source", choices=("nvd", "ghsa", "all"), default="all")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--qdrant-url", help="Qdrant service URL")
    target.add_argument("--index-path", type=Path, help="Local Qdrant storage path")
    parser.add_argument("--collection", default="events")
    args = parser.parse_args(argv)

    if args.interval < 0:
        parser.error("--interval must be non-negative")
    if args.overlap < 0:
        parser.error("--overlap must be non-negative")

    from qdrant_client import QdrantClient

    from semtriage.index import bm25_encoder, read_collection_meta

    owned_http = http is None
    http_client = httpx.Client() if http is None else http
    client: QdrantClient | None = None
    try:
        client = (
            QdrantClient(path=str(args.index_path))
            if args.index_path is not None
            else QdrantClient(url=args.qdrant_url or "http://127.0.0.1:6333")
        )
        meta = read_collection_meta(client, collection=args.collection)
        use_fp16 = os.environ.get("SEMTRIAGE_FP16", "1") != "0"
        embedder = resolve_embedder(meta.embedder, use_fp16=use_fp16)
        m3_sparse = None
        if meta.include_m3:
            embed_sparse = getattr(embedder, "embed_sparse", None)
            if embed_sparse is None:
                raise ValueError("index includes m3 vectors but the embedder has no sparse encoder")
            m3_sparse = embed_sparse
        sparse = bm25_encoder()

        nvd: NvdClient | None = None
        ghsa: GhsaClient | None = None
        if args.source in ("nvd", "all"):
            nvd_api_key = os.environ.get("NVD_API_KEY") or None
            if nvd_api_key is None:
                logger.warning("NVD_API_KEY is not set; using the lower NVD rate limit")
            nvd = NvdClient(http_client, api_key=nvd_api_key)
        if args.source in ("ghsa", "all"):
            ghsa_token = os.environ.get("GITHUB_TOKEN") or None
            if ghsa_token is None:
                logger.warning("GITHUB_TOKEN is not set; using the lower GitHub rate limit")
            ghsa = GhsaClient(http_client, token=ghsa_token)

        writer = BronzeWriter(args.data_dir)
        stop_event = threading.Event()

        def handle_signal(signum: int, frame: object) -> None:
            stop_event.set()

        prior_handlers = {
            signum: signal.signal(signum, handle_signal)
            for signum in (signal.SIGINT, signal.SIGTERM)
        }
        try:

            def step() -> PollResult:
                return poll_once(
                    client=client,
                    embedder=embedder,
                    sparse=sparse,
                    writer=writer,
                    state_path=args.state,
                    nvd=nvd,
                    ghsa=ghsa,
                    m3_sparse=m3_sparse,
                    collection=args.collection,
                    overlap=timedelta(seconds=args.overlap),
                )

            if args.once:
                step()
                return 130 if stop_event.is_set() else 0
            return run_poller(step, interval=args.interval, stop_event=stop_event)
        finally:
            for signum, handler in prior_handlers.items():
                signal.signal(signum, handler)
    finally:
        if client is not None:
            client.close()
        if owned_http:
            http_client.close()


def cli() -> None:
    """Console entry point."""
    raise SystemExit(main())
