import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hr_assistant_evals import review
from hr_assistant_evals.dataset import EvalSample
from hr_assistant_evals.generation import Chunk
from hr_assistant_evals.review import Item, ReviewError

HANDBOOK = "handbook.pdf"
HOLIDAYS = "holidays.pdf"
NOW = datetime(2026, 12, 30, 9, 0, 0, tzinfo=UTC)


def sample(
    id_: str,
    pages: tuple[tuple[str, int], ...] = ((HOLIDAYS, 1),),
    kind: str = "single_hop",
) -> EvalSample:
    answerable = kind in ("single_hop", "multi_hop")
    return EvalSample.model_validate(
        {
            "id": id_,
            "question": f"Question {id_}?",
            "question_type": kind,
            "reference_answer": f"Answer {id_}." if answerable else None,
            "relevant_pages": [{"source": s, "page": p} for s, p in pages],
            "provenance": "ragas/gpt-6.1-terra",
        }
    )


def item(id_: str, *pages: tuple[str, int], source: str = "run.jsonl") -> Item:
    return Item(source, sample(id_, pages or ((HOLIDAYS, 1),)))


def index() -> list[Chunk]:
    # Out of order on purpose: the review shows each page's chunks in order.
    return [
        Chunk("Holidays page 1, second chunk.", HOLIDAYS, 1, 2),
        Chunk("Holidays page 1, first chunk.", HOLIDAYS, 1, 1),
        Chunk("Holidays page 2.", HOLIDAYS, 2, 1),
        Chunk("Handbook page 5.", HANDBOOK, 5, 1),
    ]


def written(tmp_path: Path, items: list[Item], batch_size: int = 20) -> list[str]:
    files = review.write_review(items, index(), batch_size, tmp_path, NOW)
    return [
        (files.folder / f"batch-{n:02d}.md").read_text()
        for n in range(1, len(files.batch_sizes) + 1)
    ]


def test_order_is_one_document_then_several_then_none_by_pages() -> None:
    items = [
        Item("run.jsonl", sample("out-1", (), "out_of_scope")),
        item("cross", (HOLIDAYS, 1), (HANDBOOK, 5)),
        item("holidays-2", (HOLIDAYS, 2)),
        item("holidays-1b", (HOLIDAYS, 1)),
        item("handbook-5", (HANDBOOK, 5)),
        item("holidays-1a", (HOLIDAYS, 1)),
    ]

    ordered = review.review_order(items)

    assert [i.sample.id for i in ordered] == [
        "handbook-5",
        "holidays-1a",  # same pages: by file, then id
        "holidays-1b",
        "holidays-2",
        "cross",
        "out-1",
    ]


def test_each_cited_page_is_shown_once_per_batch_with_chunks_in_order(
    tmp_path: Path,
) -> None:
    items = [item("a", (HOLIDAYS, 1)), item("b", (HOLIDAYS, 1), (HOLIDAYS, 2))]

    (text,) = written(tmp_path, items)

    assert text.count("Holidays page 1, first chunk.") == 1
    assert text.count("Holidays page 2.") == 1
    first = text.index("Holidays page 1, first chunk.")
    assert first < text.index("Holidays page 1, second chunk.")
    assert "Handbook page 5." not in text  # not cited in this batch
    # Questions come before the pages.
    assert text.index("Question b?") < text.index("# Pages cited in this batch")


def test_every_question_is_shown_once_in_batches_of_the_given_size(
    tmp_path: Path,
) -> None:
    items = [item(f"q{n}") for n in range(5)]

    texts = written(tmp_path, items, batch_size=2)

    assert len(texts) == 3
    assert [t.startswith(f"# Batch {n}: ") for n, t in enumerate(texts, 1)] == [
        True
    ] * 3
    everything = "".join(texts)
    for n in range(5):
        assert everything.count(f"**Question:** Question q{n}?") == 1
    assert "questions 5–5 of 5" in texts[2]


def test_a_cited_page_missing_from_the_index_is_refused_before_writing(
    tmp_path: Path,
) -> None:
    items = [item("a"), item("gone", (HANDBOOK, 9))]

    with pytest.raises(ReviewError, match=r"handbook\.pdf, page 9"):
        review.write_review(items, index(), 20, tmp_path, NOW)

    assert list(tmp_path.iterdir()) == []


def test_the_same_id_in_two_files_is_shown_twice_with_its_file(
    tmp_path: Path,
) -> None:
    items = [item("ragas-001", source="pilot.jsonl"), item("ragas-001")]

    (text,) = written(tmp_path, items)

    assert "· pilot.jsonl · ragas-001" in text
    assert "· run.jsonl · ragas-001" in text


def test_unanswerable_questions_come_last_without_pages(tmp_path: Path) -> None:
    items = [Item("hand.jsonl", sample("out-1", (), "out_of_scope"))]

    (text,) = written(tmp_path, items)

    assert "- cited pages: (none)" in text
    assert "**Reference answer:** (none)" in text
    assert "kind: out_of_scope" in text


def test_pool_summary_counts_kinds_documents_and_shared_pages() -> None:
    items = [
        item("a", (HOLIDAYS, 1)),
        item("b", (HOLIDAYS, 1)),
        Item("run.jsonl", sample("m", ((HOLIDAYS, 2), (HANDBOOK, 5)), "multi_hop")),
    ]

    summary = review.render_summary(items)

    assert "# Question pool: 3 questions" in summary
    assert "| kind | handbook.pdf | holidays.pdf | cross-document | questions |" in (
        summary
    )
    assert "| single_hop | 0 | 2 | 0 | 2 |" in summary
    assert "| multi_hop (generator unknown) | 1 | 1 | 1 | 1 |" in summary
    assert "| all | 1 | 3 | 1 | 3 |" in summary
    assert "- holidays.pdf, page 1: 2 questions" in summary
    assert "handbook.pdf, page 5: " not in summary  # cited once only


def test_a_file_given_twice_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(sample("a").model_dump(mode="json")) + "\n")

    with pytest.raises(ReviewError, match="given twice"):
        review.load_items([path, path], tmp_path)


def test_an_existing_review_folder_is_never_written_into(tmp_path: Path) -> None:
    first = review.write_review([item("a")], index(), 20, tmp_path, NOW)
    before = (first.folder / "batch-01.md").read_text()

    with pytest.raises(FileExistsError):
        review.write_review([item("b")], index(), 20, tmp_path, NOW)

    assert (first.folder / "batch-01.md").read_text() == before


def test_cli_writes_a_new_folder_named_by_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    datasets = tmp_path / "datasets"
    (datasets / "candidates").mkdir(parents=True)
    path = datasets / "candidates" / "run.jsonl"
    path.write_text(json.dumps(sample("a").model_dump(mode="json")) + "\n")
    monkeypatch.setattr(review, "DATASETS_DIR", datasets)
    monkeypatch.setattr(review, "REVIEW_DIR", tmp_path / "review")
    monkeypatch.setattr(review, "read_index_chunks", index)

    assert review.main(["--dataset", str(path)]) == 0

    (folder,) = (tmp_path / "review").iterdir()
    assert sorted(p.name for p in folder.iterdir()) == [
        "batch-01.md",
        "pool-summary.md",
    ]
    # The file is named as in the decisions file: relative to the datasets folder.
    assert "· candidates/run.jsonl · a" in (folder / "batch-01.md").read_text()
    assert "1 questions in 1 batches" in capsys.readouterr().out
    datetime.strptime(folder.name, "%Y%m%dT%H%M%SZ")  # raises if not a UTC stamp


def test_cli_reports_errors_without_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps(sample("a", ((HANDBOOK, 9),)).model_dump(mode="json")))
    monkeypatch.setattr(review, "REVIEW_DIR", tmp_path / "review")
    monkeypatch.setattr(review, "read_index_chunks", index)

    assert review.main(["--dataset", str(path)]) == 1

    assert "handbook.pdf, page 9" in capsys.readouterr().err
    assert not (tmp_path / "review").exists()
