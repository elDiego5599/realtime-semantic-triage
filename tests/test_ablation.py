from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qdrant_client")

from semtriage import ablation  # noqa: E402
from semtriage.baseline import write_embeddings  # noqa: E402
from semtriage.models import Event, Source  # noqa: E402
from semtriage.sparse_cache import write_sparse  # noqa: E402
from semtriage.text_mode import build_text, parse_text_mode_label  # noqa: E402


def make_event(
    source: Source,
    cve: str,
    day: int,
    *,
    cwe_ids: tuple[str, ...] = (),
    products: tuple[str, ...] = (),
    text: str = "alpha advisory",
    when: datetime | None = None,
) -> Event:
    when = when or datetime(2024, 1, day, tzinfo=UTC)
    return Event(
        event_id=f"{source.value}:{cve}",
        source=source,
        source_id=cve,
        published=when,
        modified=when,
        text=text,
        cve_ids=(cve,),
        cwe_ids=cwe_ids,
        ecosystems=(),
        packages=(),
        products=products,
        cna=None,
        severity=None,
    )


def fixture() -> tuple[list[Event], np.ndarray]:
    events = [
        make_event(Source.NVD, "CVE-1", 1, cwe_ids=("CWE-79",), products=("one",)),
        make_event(Source.GHSA, "CVE-1", 2, cwe_ids=("CWE-79",), products=("one",)),
        make_event(Source.NVD, "CVE-2", 3, cwe_ids=("CWE-89",), products=("two",)),
        make_event(Source.GHSA, "CVE-2", 4, cwe_ids=("CWE-89",), products=("two",)),
        make_event(Source.NVD, "CVE-3", 5, cwe_ids=("CWE-79",), products=("three",)),
        make_event(Source.GHSA, "CVE-3", 6, cwe_ids=("CWE-79",), products=("three",)),
        make_event(Source.NVD, "CVE-4", 7, cwe_ids=("CWE-79",), products=("four",)),
        make_event(Source.GHSA, "CVE-4", 8, cwe_ids=("CWE-79",), products=("four",)),
        make_event(Source.NVD, "CVE-5", 9, cwe_ids=("CWE-89",), products=("five",)),
        make_event(Source.GHSA, "CVE-5", 10, cwe_ids=("CWE-89",), products=("five",)),
        make_event(Source.NVD, "CVE-6", 11, cwe_ids=("CWE-79",), products=("six",)),
        make_event(Source.GHSA, "CVE-6", 12, cwe_ids=("CWE-79",), products=("six",)),
    ]
    dense = np.eye(len(events), dtype=np.float32)
    for index in range(0, len(events), 2):
        dense[index + 1] = dense[index]
    return events, dense


def write_mode_inputs(tmp_path: Path, label: str) -> tuple[str, str, list[Event], np.ndarray]:
    events, vectors = fixture()
    long_text = "First line of the advisory text.\n" + "word " * 60
    events = [event.model_copy(update={"text": long_text}) for event in events]
    mode, max_chars = parse_text_mode_label(label)
    texts = [build_text(event, mode, max_chars=max_chars) for event in events]
    events_path = tmp_path / "events.jsonl"
    events_path.write_text("".join(event.model_dump_json() + "\n" for event in events))
    embeddings_path = tmp_path / "vectors.npz"
    ids = [event.event_id for event in events]
    write_embeddings(
        embeddings_path,
        ids,
        texts,
        vectors,
        embedder="test-embedder",
        text_mode=label,
    )
    return str(events_path), str(embeddings_path), events, vectors


class FakeSparse:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
        batch = list(texts)
        self.calls.append(batch)
        encoded = []
        for text in batch:
            words = sorted(set(text.lower().split()))
            indices = [sum(ord(char) for char in word) % 1000 for word in words]
            encoded.append((indices, [1.0] * len(indices)))
        return encoded


def test_table_has_one_row_per_config(tmp_path: Path, monkeypatch, capsys) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "truncate:40")
    fake = FakeSparse()
    monkeypatch.setattr(ablation, "bm25_encoder", lambda: fake)
    assert ablation.main(["--events", events_path, "--embeddings", embeddings_path]) == 0
    out = capsys.readouterr().out
    assert "Text: truncate:40" in out
    assert "| dense |" in out
    assert "| bm25 |" in out
    assert "| hybrid |" in out
    assert "| hybrid+cwe |" in out


def test_table_header_shows_corpus_count(tmp_path: Path, monkeypatch, capsys) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    monkeypatch.setattr(ablation, "bm25_encoder", lambda: FakeSparse())
    assert ablation.main(["--events", events_path, "--embeddings", embeddings_path]) == 0
    out = capsys.readouterr().out
    assert "Corpus: 12 single-CVE events" in out
    assert out.index("Text: full") < out.index("Corpus: 12") < out.index("Queries:")


def test_perfect_dense_scores_one() -> None:
    events, dense = fixture()
    fake = FakeSparse()
    runs = ablation.collect_runs(
        events,
        dense,
        [event.text for event in events],
        fake,
        ("dense",),
    )
    _, test_indices = ablation.split_by_cve(events, 0.7)
    reports = ablation._reports_from_runs(
        events,
        runs,
        [events[index].event_id for index in test_indices],
    )
    assert reports["dense"]["cve"].means["recall@1"] == pytest.approx(1.0)


def test_save_runs_json_roundtrip(tmp_path: Path, monkeypatch, capsys) -> None:
    events, dense = fixture()
    fake = FakeSparse()
    monkeypatch.setattr(ablation, "bm25_encoder", lambda: fake)
    events_path = tmp_path / "events.jsonl"
    events_path.write_text("".join(event.model_dump_json() + "\n" for event in events))
    texts = [event.text for event in events]
    embeddings_path = tmp_path / "vectors.npz"
    write_embeddings(
        embeddings_path,
        [event.event_id for event in events],
        texts,
        dense,
        embedder="test",
    )
    saved = tmp_path / "runs.json"
    assert (
        ablation.main(
            [
                "--events",
                str(events_path),
                "--embeddings",
                str(embeddings_path),
                "--configs",
                "dense",
                "--save-runs",
                str(saved),
            ]
        )
        == 0
    )
    first_out = capsys.readouterr().out
    data = json.loads(saved.read_text())
    assert set(data) == {"dense"}
    assert all(isinstance(ids, list) for ids in data["dense"].values())

    assert (
        ablation.main(
            [
                "--events",
                str(events_path),
                "--embeddings",
                str(embeddings_path),
                "--configs",
                "",
                "--load-runs",
                str(saved),
            ]
        )
        == 0
    )
    second_out = capsys.readouterr().out
    computed = next(line for line in first_out.splitlines() if line.startswith("| dense |"))
    loaded = next(line for line in second_out.splitlines() if line.startswith("| dense |"))
    assert loaded == computed


def test_save_load_runs_roundtrip_with_subsecond_published(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    query_time = datetime(2024, 1, 3, 12, 0, 0, 250000, tzinfo=UTC)
    events = [
        make_event(Source.NVD, "CVE-1", 1),
        make_event(Source.NVD, "CVE-2", 2),
        make_event(Source.NVD, "CVE-3", 3, when=query_time),
        make_event(Source.GHSA, "CVE-1", 3, when=query_time - timedelta(milliseconds=250)),
        make_event(Source.GHSA, "CVE-2", 3, when=query_time + timedelta(milliseconds=500)),
    ]
    dense = np.eye(len(events), dtype=np.float32)
    monkeypatch.setattr(ablation, "bm25_encoder", lambda: FakeSparse())
    events_path = tmp_path / "events.jsonl"
    events_path.write_text("".join(event.model_dump_json() + "\n" for event in events))
    embeddings_path = tmp_path / "vectors.npz"
    write_embeddings(
        embeddings_path,
        [event.event_id for event in events],
        [event.text for event in events],
        dense,
        embedder="test",
    )
    saved = tmp_path / "runs.json"
    assert (
        ablation.main(
            [
                "--events",
                str(events_path),
                "--embeddings",
                str(embeddings_path),
                "--configs",
                "dense",
                "--save-runs",
                str(saved),
            ]
        )
        == 0
    )
    capsys.readouterr()
    saved_docs = json.loads(saved.read_text())["dense"]["nvd:CVE-3"]
    assert "ghsa:CVE-1" in saved_docs
    assert "ghsa:CVE-2" not in saved_docs

    assert (
        ablation.main(
            [
                "--events",
                str(events_path),
                "--embeddings",
                str(embeddings_path),
                "--configs",
                "",
                "--load-runs",
                str(saved),
            ]
        )
        == 0
    )


def test_save_runs_missing_parent_dir_rejected(tmp_path: Path, monkeypatch) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    monkeypatch.setattr(
        ablation,
        "collect_runs",
        lambda *args, **kwargs: pytest.fail("collect_runs must not be called"),
    )
    monkeypatch.setattr(
        ablation,
        "build_index",
        lambda *args, **kwargs: pytest.fail("build_index must not be called"),
    )
    with pytest.raises(SystemExit) as exc:
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--save-runs",
                str(tmp_path / "missing_dir" / "runs.json"),
            ]
        )
    assert exc.value.code == 2


def test_save_runs_writes_before_scoring_and_catches_oserror(tmp_path: Path, monkeypatch) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    monkeypatch.setattr(ablation, "bm25_encoder", lambda: FakeSparse())
    original = ablation._reports_from_runs

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(ablation, "_reports_from_runs", boom)
    saved = tmp_path / "runs.json"
    with pytest.raises(RuntimeError, match="boom"):
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "dense",
                "--save-runs",
                str(saved),
            ]
        )
    data = json.loads(saved.read_text())
    assert set(data) == {"dense"}
    assert all(isinstance(ids, list) for ids in data["dense"].values())

    monkeypatch.setattr(ablation, "_reports_from_runs", original)
    saved_dir = tmp_path / "runs_dir"
    saved_dir.mkdir()
    with pytest.raises(SystemExit) as exc:
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "dense",
                "--save-runs",
                str(saved_dir),
            ]
        )
    assert exc.value.code == 2


def test_load_runs_adds_rows(tmp_path: Path, monkeypatch, capsys) -> None:
    events_path, embeddings_path, events, _ = write_mode_inputs(tmp_path, "full")
    _, test_indices = ablation.split_by_cve(events, 0.7)
    tower_runs: dict[str, list[str]] = {}
    for index in test_indices:
        query = events[index]
        relevant = next(
            (
                event.event_id
                for event in events
                if event.event_id != query.event_id
                and event.source != query.source
                and event.published <= query.published
                and set(event.cve_ids) & set(query.cve_ids)
            ),
            None,
        )
        if relevant is not None:
            tower_runs[query.event_id] = [relevant]
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps({"tower": tower_runs}))
    monkeypatch.setattr(ablation, "bm25_encoder", lambda: FakeSparse())
    assert (
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "dense",
                "--load-runs",
                str(loaded),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    dense_row = out.index("| dense |")
    tower_row = out.index("| tower |")
    assert dense_row < tower_row
    assert "| tower | 1.000 " in out


def test_load_runs_only_skips_index(tmp_path: Path, monkeypatch, capsys) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps({"tower": {}}))
    monkeypatch.setattr(
        ablation,
        "build_index",
        lambda *args, **kwargs: pytest.fail("build_index must not be called"),
    )
    monkeypatch.setattr(
        ablation,
        "make_client",
        lambda *args, **kwargs: pytest.fail("make_client must not be called"),
    )
    monkeypatch.setattr(
        ablation,
        "bm25_encoder",
        lambda: pytest.fail("bm25_encoder must not be called"),
    )
    assert (
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "",
                "--load-runs",
                str(loaded),
            ]
        )
        == 0
    )
    assert "| tower |" in capsys.readouterr().out


def test_load_runs_rejects_unknown_query(tmp_path: Path, monkeypatch, capsys) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps({"tower": {"nvd:unknown": []}}))
    monkeypatch.setattr(
        ablation,
        "collect_runs",
        lambda *args, **kwargs: pytest.fail("collect_runs must not be called"),
    )
    monkeypatch.setattr(
        ablation,
        "make_client",
        lambda *args, **kwargs: pytest.fail("make_client must not be called"),
    )
    with pytest.raises(SystemExit) as exc:
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "",
                "--load-runs",
                str(loaded),
            ]
        )
    assert exc.value.code == 2
    assert "outside test split" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["unknown", "self", "future"])
def test_load_runs_rejects_bad_doc_ids(tmp_path: Path, monkeypatch, kind) -> None:
    events_path, embeddings_path, events, _ = write_mode_inputs(tmp_path, "full")
    _, test_indices = ablation.split_by_cve(events, 0.7)
    query = events[test_indices[0]]
    doc_id = {
        "unknown": "nvd:missing",
        "self": query.event_id,
        "future": "ghsa:CVE-5",
    }[kind]
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps({"tower": {query.event_id: [doc_id]}}))
    monkeypatch.setattr(
        ablation,
        "collect_runs",
        lambda *args, **kwargs: pytest.fail("collect_runs must not be called"),
    )
    monkeypatch.setattr(
        ablation,
        "make_client",
        lambda *args, **kwargs: pytest.fail("make_client must not be called"),
    )
    with pytest.raises(SystemExit) as exc:
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "",
                "--load-runs",
                str(loaded),
            ]
        )
    assert exc.value.code == 2


def test_scoring_only_skips_dense_and_sparse_caches(tmp_path: Path, monkeypatch) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps({"tower": {}}))

    def fail(*args, **kwargs):
        pytest.fail("cache must not be read")

    monkeypatch.setattr(ablation, "read_embeddings", fail)
    monkeypatch.setattr(ablation, "read_sparse", fail)
    assert (
        ablation.main(
            [
                "--events",
                events_path,
                "--configs",
                "",
                "--load-runs",
                str(loaded),
            ]
        )
        == 0
    )
    assert (
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "",
                "--load-runs",
                str(loaded),
                "--sparse-cache",
                str(tmp_path / "missing.npz"),
            ]
        )
        == 0
    )

    monkeypatch.undo()
    monkeypatch.setattr(ablation, "read_sparse", fail)
    monkeypatch.setattr(ablation, "bm25_encoder", lambda: FakeSparse())
    assert (
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "dense",
                "--sparse-cache",
                str(tmp_path / "missing.npz"),
            ]
        )
        == 0
    )


def test_load_runs_rejects_name_clash(tmp_path: Path, capsys) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps({"tower": {}}))
    second.write_text(json.dumps({"tower": {}}))
    with pytest.raises(SystemExit) as exc:
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "",
                "--load-runs",
                str(first),
                "--load-runs",
                str(second),
            ]
        )
    assert exc.value.code == 2
    assert "conflicts" in capsys.readouterr().err


def test_load_runs_rejects_computed_name_clash(tmp_path: Path, capsys) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps({"dense": {}}))
    with pytest.raises(SystemExit) as exc:
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "dense",
                "--load-runs",
                str(loaded),
            ]
        )
    assert exc.value.code == 2
    assert "conflicts" in capsys.readouterr().err


def test_load_runs_rejects_bad_json(tmp_path: Path, monkeypatch, capsys) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    loaded = tmp_path / "loaded.json"
    loaded.write_text("{bad")
    monkeypatch.setattr(
        ablation,
        "collect_runs",
        lambda *args, **kwargs: pytest.fail("collect_runs must not be called"),
    )
    monkeypatch.setattr(
        ablation,
        "make_client",
        lambda *args, **kwargs: pytest.fail("make_client must not be called"),
    )
    with pytest.raises(SystemExit) as exc:
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "",
                "--load-runs",
                str(loaded),
            ]
        )
    assert exc.value.code == 2
    assert "unable to read runs file" in capsys.readouterr().err


def test_load_runs_rejects_top_level_list(tmp_path: Path) -> None:
    loaded = tmp_path / "loaded.json"
    loaded.write_text("[]")
    with pytest.raises(ValueError, match="top level must be an object"):
        ablation.load_runs(loaded)


@pytest.mark.parametrize(
    "runs",
    [
        {"tower": ["nvd:CVE-5"]},
        {"tower": {"nvd:CVE-5": ["nvd:CVE-5", 7]}},
    ],
)
def test_load_runs_rejects_invalid_rankings(tmp_path: Path, runs) -> None:
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps(runs))
    with pytest.raises(ValueError):
        ablation.load_runs(loaded)


def test_partial_loaded_run_scores(tmp_path: Path, capsys) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps({"tower": {"ghsa:CVE-5": ["nvd:CVE-5"]}}))
    assert (
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "",
                "--load-runs",
                str(loaded),
            ]
        )
        == 0
    )
    assert "| tower | 0.500 |" in capsys.readouterr().out


def test_no_relevant_prints_na(tmp_path: Path, capsys) -> None:
    events = [
        make_event(Source.NVD, "CVE-1", 1, cwe_ids=("CWE-79",), products=("one",)),
        make_event(Source.GHSA, "CVE-2", 2, cwe_ids=("CWE-89",), products=("two",)),
        make_event(Source.NVD, "CVE-3", 3, cwe_ids=("CWE-79",), products=("three",)),
        make_event(Source.GHSA, "CVE-4", 4, cwe_ids=("CWE-89",), products=("four",)),
    ]
    events_path = tmp_path / "events.jsonl"
    events_path.write_text("".join(event.model_dump_json() + "\n" for event in events))
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps({"tower": {}}))
    assert (
        ablation.main(
            [
                "--events",
                str(events_path),
                "--configs",
                "",
                "--train-fraction",
                "0.5",
                "--load-runs",
                str(loaded),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "No relevant (cve): 2" in out
    assert "No relevant (graded): 2" in out
    assert "| n/a | n/a | n/a | n/a | n/a |" in out


def test_graded_ndcg_and_no_relevant_counts(tmp_path: Path, capsys) -> None:
    events = [
        make_event(Source.NVD, "CVE-1", 1, cwe_ids=("CWE-79",), products=("one",)),
        make_event(Source.GHSA, "CVE-1", 2, cwe_ids=("CWE-79",), products=("one",)),
        make_event(Source.NVD, "CVE-2", 3, cwe_ids=("CWE-79",), products=("two",)),
        make_event(Source.GHSA, "CVE-2", 4, cwe_ids=("CWE-79",), products=("two",)),
        make_event(Source.NVD, "CVE-3", 5, cwe_ids=("CWE-79",), products=("three",)),
        make_event(Source.GHSA, "CVE-3", 6, cwe_ids=("CWE-79",), products=("three",)),
        make_event(Source.NVD, "CVE-4", 7, cwe_ids=("CWE-89",), products=("five",)),
        make_event(Source.GHSA, "CVE-4", 8, cwe_ids=("CWE-89",), products=("five",)),
        make_event(Source.NVD, "CVE-5", 9, cwe_ids=("CWE-89",), products=("five",)),
        make_event(Source.GHSA, "CVE-5", 10, cwe_ids=("CWE-89",), products=("five",)),
        make_event(Source.NVD, "CVE-6", 11, cwe_ids=("CWE-79",), products=("six",)),
        make_event(Source.GHSA, "CVE-6", 12, cwe_ids=("CWE-79",), products=("six",)),
    ]
    events_path = tmp_path / "events.jsonl"
    events_path.write_text("".join(event.model_dump_json() + "\n" for event in events))
    runs = {
        "tower": {
            "ghsa:CVE-5": ["ghsa:CVE-4", "nvd:CVE-5", "nvd:CVE-4"],
            "nvd:CVE-5": ["nvd:CVE-4", "ghsa:CVE-4"],
            "ghsa:CVE-6": ["nvd:CVE-6"],
        }
    }
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps(runs))
    assert (
        ablation.main(
            [
                "--events",
                str(events_path),
                "--configs",
                "",
                "--load-runs",
                str(loaded),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "No relevant (cve): 2" in out
    assert "No relevant (graded): 1" in out
    row = next(line for line in out.splitlines() if line.startswith("| tower |"))
    assert row == "| tower | 0.500 | 1.000 | 1.000 | 0.750 | 0.961 |"


def test_save_runs_with_load_runs_saves_only_computed(tmp_path: Path, monkeypatch) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    monkeypatch.setattr(ablation, "bm25_encoder", lambda: FakeSparse())
    loaded = tmp_path / "loaded.json"
    loaded.write_text(json.dumps({"tower": {}}))
    saved = tmp_path / "saved.json"
    assert (
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "dense",
                "--load-runs",
                str(loaded),
                "--save-runs",
                str(saved),
            ]
        )
        == 0
    )
    assert set(json.loads(saved.read_text())) == {"dense"}


def test_empty_loaded_file_has_no_runs_to_score(tmp_path: Path, capsys) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    loaded = tmp_path / "loaded.json"
    loaded.write_text("{}")
    with pytest.raises(SystemExit) as exc:
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "",
                "--load-runs",
                str(loaded),
            ]
        )
    assert exc.value.code == 2
    assert "no runs to score" in capsys.readouterr().err


def test_empty_configs_without_load_runs_rejected(tmp_path: Path, capsys) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    with pytest.raises(SystemExit) as exc:
        ablation.main(["--events", events_path, "--embeddings", embeddings_path, "--configs", ""])
    assert exc.value.code == 2
    assert "requires --load-runs" in capsys.readouterr().err


def test_cli_rejects_unknown_config(tmp_path: Path) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    with pytest.raises(SystemExit) as exc:
        ablation.main(
            ["--events", events_path, "--embeddings", embeddings_path, "--configs", "bogus"]
        )
    assert exc.value.code == 2


def test_cli_rejects_mismatched_cache(tmp_path: Path) -> None:
    events_path, embeddings_path, events, vectors = write_mode_inputs(tmp_path, "full")
    write_embeddings(
        embeddings_path,
        [event.event_id for event in events[:-1]],
        [event.text for event in events[:-1]],
        vectors[:-1],
        embedder="test",
    )
    with pytest.raises(SystemExit) as exc:
        ablation.main(["--events", events_path, "--embeddings", embeddings_path])
    assert exc.value.code == 2


def test_cli_uses_cached_text_mode(tmp_path: Path, monkeypatch, capsys) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "truncate:40")
    fake = FakeSparse()
    monkeypatch.setattr(ablation, "bm25_encoder", lambda: fake)
    assert ablation.main(["--events", events_path, "--embeddings", embeddings_path]) == 0
    out = capsys.readouterr().out
    assert "Text: truncate:40" in out
    assert all(len(text) <= 40 for call in fake.calls for text in call)


def test_collect_runs_rejects_unknown_config() -> None:
    events, dense = fixture()
    with pytest.raises(ValueError, match="unknown"):
        ablation.collect_runs(
            events,
            dense,
            [event.text for event in events],
            FakeSparse(),
            ("bogus",),
        )


def test_collect_runs_m3_config_requires_m3() -> None:
    events, dense = fixture()
    with pytest.raises(ValueError, match="m3"):
        ablation.collect_runs(
            events,
            dense,
            [event.text for event in events],
            FakeSparse(),
            ("m3-sparse",),
        )


def test_collect_runs_rejects_m3_wrong_length() -> None:
    events, dense = fixture()
    with pytest.raises(ValueError, match="length mismatch"):
        ablation.collect_runs(
            events,
            dense,
            [event.text for event in events],
            FakeSparse(),
            ("m3-sparse",),
            m3=[([], []) for _ in range(len(events) - 1)],
        )


def test_collect_runs_m3_sparse_changes_top_hit() -> None:
    events = [
        make_event(Source.NVD, "CVE-1", 1, text="alpha"),
        make_event(Source.GHSA, "CVE-1", 2, text="beta"),
        make_event(Source.NVD, "CVE-2", 3, text="alpha"),
        make_event(Source.GHSA, "CVE-2", 4, text="beta"),
    ]
    dense = np.eye(len(events), dtype=np.float32)

    def sparse(texts: Sequence[str]) -> list[tuple[list[int], list[float]]]:
        return [([1], [1.0]) if "alpha" in text else ([2], [1.0]) for text in texts]

    m3 = [
        ([1], [1.0]),
        ([2], [1.0]),
        ([2], [1.0]),
        ([2], [1.0]),
    ]
    runs = ablation.collect_runs(
        events,
        dense,
        [event.text for event in events],
        sparse,
        ("bm25", "m3-sparse"),
        train_fraction=0.5,
        m3=m3,
    )
    bm25_run = next(iter(runs["bm25"].values()))
    m3_run = next(iter(runs["m3-sparse"].values()))

    assert bm25_run[0] == "nvd:CVE-1"
    assert m3_run[0] == "ghsa:CVE-1"


def test_cli_m3_config_requires_sparse_cache(tmp_path: Path) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    with pytest.raises(SystemExit) as exc:
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "m3-sparse",
            ]
        )
    assert exc.value.code == 2


def test_cli_rejects_stale_sparse_cache(tmp_path: Path) -> None:
    events_path, embeddings_path, events, _ = write_mode_inputs(tmp_path, "full")
    texts = [build_text(event, "full") for event in events]
    sparse_path = tmp_path / "sparse.npz"
    write_sparse(
        sparse_path,
        [event.event_id for event in events],
        texts,
        [([], []) for _ in events],
        embedder="test",
        text_mode="truncate:40",
    )
    with pytest.raises(SystemExit) as exc:
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "m3-sparse",
                "--sparse-cache",
                str(sparse_path),
            ]
        )
    assert exc.value.code == 2


def test_table_has_m3_rows_with_sparse_cache(tmp_path: Path, monkeypatch, capsys) -> None:
    events_path, embeddings_path, events, _ = write_mode_inputs(tmp_path, "full")
    texts = [build_text(event, "full") for event in events]
    sparse_path = tmp_path / "sparse.npz"
    write_sparse(
        sparse_path,
        [event.event_id for event in events],
        texts,
        [([index], [1.0]) for index in range(len(events))],
        embedder="test",
        text_mode="full",
    )
    fake = FakeSparse()
    monkeypatch.setattr(ablation, "bm25_encoder", lambda: fake)
    assert (
        ablation.main(
            [
                "--events",
                events_path,
                "--embeddings",
                embeddings_path,
                "--configs",
                "m3-sparse,m3-hybrid",
                "--sparse-cache",
                str(sparse_path),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "| m3-sparse |" in out
    assert "| m3-hybrid |" in out


def test_make_client_uses_server_url(monkeypatch) -> None:
    import qdrant_client

    seen = {}

    class FakeClient:
        def __init__(self, **kwargs) -> None:
            seen.update(kwargs)

    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeClient)
    ablation.make_client(url="http://127.0.0.1:6333")
    assert seen["url"] == "http://127.0.0.1:6333"
    assert seen["timeout"] >= 60


def test_make_client_defaults_to_memory() -> None:
    assert ablation.make_client() is None


def test_cli_rejects_index_path_with_url(tmp_path: Path) -> None:
    events_path, embeddings_path, _, _ = write_mode_inputs(tmp_path, "full")
    argv = ["--events", events_path, "--embeddings", embeddings_path]
    argv += ["--index-path", str(tmp_path / "idx"), "--qdrant-url", "http://127.0.0.1:6333"]
    with pytest.raises(SystemExit) as exc:
        ablation.main(argv)
    assert exc.value.code == 2
