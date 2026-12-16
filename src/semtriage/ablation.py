"""Run retrieval ablations over cached dense vectors."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType

import numpy as np

from semtriage.baseline import (
    labeled_events,
    load_events,
    read_embeddings,
    read_text_mode,
)
from semtriage.holdout import split_by_cve
from semtriage.index import SparseEncoder, bm25_encoder, build_index
from semtriage.models import Event
from semtriage.qrels import build_qrels
from semtriage.rerank import load_runs
from semtriage.retrieval_metrics import RetrievalReport, evaluate
from semtriage.retrieve import CONFIGS, M3_CONFIGS, SPARSE_FIELDS, retrieve
from semtriage.sparse_cache import Sparse, read_sparse
from semtriage.text_mode import build_text, parse_text_mode_label

SERVER_TIMEOUT = 300
MAC_CONFIGS = tuple(config for config in CONFIGS if config not in M3_CONFIGS)


def _validate_configs(configs: Sequence[str]) -> tuple[str, ...]:
    requested = tuple(configs)
    for config in requested:
        if config not in CONFIGS:
            raise ValueError(f"unknown retrieval config: {config}")
    if not requested:
        raise ValueError("at least one retrieval config is required")
    return requested


def collect_runs(
    events: Sequence[Event],
    dense: np.ndarray,
    texts: Sequence[str],
    sparse: SparseEncoder,
    configs: Sequence[str],
    *,
    train_fraction: float = 0.7,
    client=None,
    m3: Sequence[Sparse] | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Build the local index once and collect every requested ranking."""
    requested = _validate_configs(configs)
    if any(config in M3_CONFIGS for config in requested) and m3 is None:
        raise ValueError("m3 retrieval configs require sparse cache vectors")
    _, test_indices = split_by_cve(events, train_fraction)
    query_indices = list(test_indices)
    queries = [events[index] for index in query_indices]

    if client is None:
        from qdrant_client import QdrantClient

        client = QdrantClient(":memory:")
    build_index(client, events, dense, texts, sparse, m3=m3)

    query_texts = [texts[index] for index in query_indices]
    sparse_vectors: list[tuple[list[int], list[float]]] = []
    if any(SPARSE_FIELDS.get(config) == "bm25" for config in requested):
        for start in range(0, len(query_texts), 1024):
            sparse_vectors.extend(sparse(query_texts[start : start + 1024]))
        if len(sparse_vectors) != len(queries):
            raise ValueError("sparse encoder returned a different number of vectors")

    runs: dict[str, dict[str, list[str]]] = {}
    for config in requested:
        query_runs: dict[str, list[str]] = {}
        for offset, (index, query) in enumerate(zip(query_indices, queries, strict=True)):
            if config in M3_CONFIGS:
                sparse_vector = m3[index]
            elif SPARSE_FIELDS.get(config) == "bm25":
                sparse_vector = sparse_vectors[offset]
            else:
                sparse_vector = ([], [])
            query_runs[query.event_id] = retrieve(
                client,
                query,
                dense[index],
                sparse_vector,
                config,
                limit=100,
                point_id=index,
            )
        runs[config] = query_runs
    return runs


def _safe_evaluate(
    runs: dict[str, list[str]],
    qrels: dict[str, set[str]] | dict[str, dict[str, float]],
) -> RetrievalReport:
    if not any(qrels[query_id] for query_id in qrels):
        skipped = sum(1 for query_id in runs if query_id not in qrels)
        return RetrievalReport(
            means=MappingProxyType({}),
            evaluated=0,
            skipped=skipped,
            no_relevant=len(qrels),
        )
    return evaluate(runs, qrels, ks=(1, 5, 10))


def _reports_from_runs(
    events: Sequence[Event],
    runs_by_config: dict[str, dict[str, list[str]]],
    query_ids: Sequence[str],
) -> dict[str, dict[str, RetrievalReport]]:
    cve_qrels, graded_qrels = build_qrels(events, query_ids)
    result: dict[str, dict[str, RetrievalReport]] = {}
    for config, runs in runs_by_config.items():
        result[config] = {
            "cve": _safe_evaluate(runs, cve_qrels),
            "graded": _safe_evaluate(runs, graded_qrels),
        }
    return result


def make_client(index_path: Path | None = None, url: str | None = None):
    """Return a Qdrant client for a server URL or a local path, or None for in-memory."""
    if index_path is None and url is None:
        return None
    from qdrant_client import QdrantClient

    if url is not None:
        return QdrantClient(url=url, timeout=SERVER_TIMEOUT)
    return QdrantClient(path=str(index_path))


def format_ablation(
    reports: dict[str, dict[str, RetrievalReport]],
    *,
    text_label: str,
    n_corpus: int,
    n_queries: int,
) -> str:
    """Format ablation header and markdown table."""
    cve_report = next(iter(reports.values()))["cve"]
    graded_report = next(iter(reports.values()))["graded"]
    lines = [
        f"Text: {text_label}",
        f"Corpus: {n_corpus} single-CVE events",
        f"Queries: {n_queries}",
        f"No relevant (cve): {cve_report.no_relevant}",
        f"No relevant (graded): {graded_report.no_relevant}",
        "",
        "| Config | R@1 | R@5 | R@10 | MRR | nDCG@10 (graded) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for config, report in reports.items():
        cve = report["cve"]
        graded = report["graded"]

        def cell(source: RetrievalReport, name: str) -> str:
            return "n/a" if source.evaluated == 0 else f"{source.means[name]:.3f}"

        lines.append(
            f"| {config} | {cell(cve, 'recall@1')} | {cell(cve, 'recall@5')} "
            f"| {cell(cve, 'recall@10')} | {cell(cve, 'mrr')} "
            f"| {cell(graded, 'ndcg@10')} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Run retrieval ablation on cached dense vectors."""
    parser = argparse.ArgumentParser(description="Compare offline retrieval configurations")
    parser.add_argument("--events", required=True, type=Path, help="Path to Event JSONL")
    parser.add_argument(
        "--embeddings",
        type=Path,
        help="Vectors saved by semtriage.baseline --save-embeddings "
        "(required when running retrieval configs)",
    )
    parser.add_argument(
        "--configs",
        default=",".join(MAC_CONFIGS),
        help="Comma-separated retrieval configs",
    )
    parser.add_argument(
        "--load-runs",
        action="append",
        type=Path,
        default=[],
        help="Load saved runs as additional table rows (repeatable)",
    )
    parser.add_argument("--sparse-cache", type=Path, help="BGE-M3 sparse vector cache")
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.7,
        help="Share of CVEs, oldest first, in the train split (default 0.7)",
    )
    parser.add_argument("--save-runs", type=Path, help="Write retrieved ids as JSON")
    location = parser.add_mutually_exclusive_group()
    location.add_argument(
        "--index-path",
        type=Path,
        help="Persist the local Qdrant index (small and test runs)",
    )
    location.add_argument(
        "--qdrant-url",
        help="Use a Qdrant server, e.g. http://127.0.0.1:6333 "
        "(the path for full data; recreates 'events')",
    )
    args = parser.parse_args(argv)

    if not args.events.is_file():
        parser.error(f"events file not found: {args.events}")

    parts = tuple(part.strip() for part in args.configs.split(",") if part.strip())
    try:
        configs = _validate_configs(parts) if parts else ()
    except ValueError as exc:
        parser.error(str(exc))
    if not configs and not args.load_runs:
        parser.error('--configs "" requires --load-runs')
    if configs and args.embeddings is None:
        parser.error("--embeddings is required when running retrieval configs")
    if args.embeddings is not None and not args.embeddings.is_file():
        parser.error(f"embeddings file not found: {args.embeddings}")
    if args.save_runs is not None and not args.save_runs.parent.is_dir():
        parser.error(f"save-runs parent directory not found: {args.save_runs.parent}")
    if any(config in M3_CONFIGS for config in configs) and args.sparse_cache is None:
        parser.error("m3 retrieval configs require --sparse-cache")

    try:
        kept, _, _ = labeled_events(load_events(args.events))
        _, test_indices = split_by_cve(kept, args.train_fraction)
        query_ids = [kept[index].event_id for index in test_indices]
        test_query_ids = set(query_ids)
        events_by_id = {event.event_id: event for event in kept}

        loaded_runs: dict[str, dict[str, list[str]]] = {}
        loaded_names: set[str] = set(configs)
        for path in args.load_runs:
            try:
                file_runs = load_runs(path)
            except ValueError as exc:
                parser.error(str(exc))
            for config, config_runs in file_runs.items():
                if config in loaded_names:
                    parser.error(
                        f"loaded config name conflicts with computed or earlier config: {config}"
                    )
                loaded_names.add(config)
                for query_id, doc_ids in config_runs.items():
                    if query_id not in test_query_ids:
                        parser.error(f"loaded run contains query id outside test split: {query_id}")
                    for doc_id in doc_ids:
                        if doc_id not in events_by_id:
                            parser.error(f"loaded run contains unknown doc id: {doc_id}")
                        if doc_id == query_id:
                            parser.error(f"loaded run contains the query itself as a doc: {doc_id}")
                        if events_by_id[doc_id].published > events_by_id[query_id].published:
                            parser.error(
                                f"loaded run contains a doc published after its query: {doc_id}"
                            )
                loaded_runs[config] = config_runs

        if not configs and not loaded_runs:
            parser.error("no runs to score")

        text_label = read_text_mode(args.embeddings) if args.embeddings is not None else "n/a"

        runs: dict[str, dict[str, list[str]]] = {}
        if configs:
            text_mode, max_chars = parse_text_mode_label(text_label)
            ids = [event.event_id for event in kept]
            texts = [build_text(event, text_mode, max_chars=max_chars) for event in kept]
            dense, _ = read_embeddings(args.embeddings, ids, texts, text_mode=text_label)
            m3 = (
                read_sparse(args.sparse_cache, ids, texts, text_mode=text_label)
                if any(config in M3_CONFIGS for config in configs)
                else None
            )
            sparse = bm25_encoder()
            client = make_client(args.index_path, args.qdrant_url)
            runs = collect_runs(
                kept,
                dense,
                texts,
                sparse,
                configs,
                train_fraction=args.train_fraction,
                client=client,
                m3=m3,
            )
            if args.save_runs is not None:
                try:
                    args.save_runs.write_text(
                        json.dumps(runs, indent=2) + "\n",
                        encoding="utf-8",
                    )
                except OSError as exc:
                    parser.error(str(exc))

        reports = _reports_from_runs(kept, runs, query_ids)
        if loaded_runs:
            reports.update(_reports_from_runs(kept, loaded_runs, query_ids))
    except ValueError as exc:
        parser.error(str(exc))

    print(
        format_ablation(
            reports,
            text_label=text_label,
            n_corpus=len(kept),
            n_queries=len(test_indices),
        )
    )
    return 0


__all__ = [
    "collect_runs",
    "format_ablation",
    "load_runs",
    "make_client",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
