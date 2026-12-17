"""Seed a lightweight CPU demo Qdrant collection from sanitized sample advisories."""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from semtriage.embed import HashingEmbedder
from semtriage.models import Event
from semtriage.text_mode import build_text, parse_text_mode_label

DEFAULT_DEMO_EVENTS = Path("demo/sample_events.jsonl")
DEFAULT_TEXT_MODE = "truncate:1000"


class _CollectionsClient(Protocol):
    def get_collections(self) -> object: ...


def load_sample_events(path: Path) -> list[Event]:
    """Load sanitized demo events from a JSONL file."""
    return [
        Event.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def wait_for_qdrant(
    client: _CollectionsClient,
    *,
    timeout_s: float = 30.0,
    interval_s: float = 0.5,
) -> None:
    """Poll Qdrant until it responds or raise TimeoutError."""
    deadline = time.monotonic() + timeout_s
    last_exc: Exception | None = None
    while True:
        try:
            client.get_collections()
            return
        except Exception as exc:
            last_exc = exc
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Qdrant did not become ready within {timeout_s:.1f}s") from last_exc
        if interval_s > 0:
            time.sleep(interval_s)


def seed_demo_index(
    events_path: Path,
    *,
    client: object,
    collection: str = "events",
    text_mode: str = DEFAULT_TEXT_MODE,
) -> int:
    """Index demo events into Qdrant with HashingEmbedder and Qdrant/bm25."""
    from semtriage.index import IndexMeta, bm25_encoder, upsert_events

    events = load_sample_events(events_path)
    mode, max_chars = parse_text_mode_label(text_mode)
    texts = [build_text(event, mode, max_chars=max_chars) for event in events]
    embedder = HashingEmbedder(dim=256)
    dense = embedder.embed(texts)
    meta = IndexMeta(
        embedder=embedder.name,
        dense_dim=embedder.dim,
        text_mode=text_mode,
        include_m3=False,
    )
    upsert_events(
        client,  # type: ignore[arg-type]
        events,
        dense,
        texts,
        bm25_encoder(),
        meta=meta,
        collection=collection,
        wait=True,
    )
    return len(events)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for seeding the Docker CPU demo collection."""
    from qdrant_client import QdrantClient

    parser = argparse.ArgumentParser(description="Seed demo Qdrant collection")
    parser.add_argument("--events", type=Path, default=DEFAULT_DEMO_EVENTS)
    parser.add_argument(
        "--qdrant-url",
        default=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"),
    )
    parser.add_argument(
        "--collection",
        default=os.environ.get("SEMTRIAGE_COLLECTION", "events"),
    )
    parser.add_argument("--wait-seconds", type=float, default=30.0)
    args = parser.parse_args(argv)

    client = QdrantClient(url=args.qdrant_url)
    try:
        wait_for_qdrant(client, timeout_s=args.wait_seconds)
        count = seed_demo_index(
            args.events,
            client=client,
            collection=args.collection,
        )
        print(f"Seeded {count} demo events into collection {args.collection!r}")
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
