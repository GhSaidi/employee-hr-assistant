"""Review aid for the curation: each question with the full text of its cited pages.

Writes Markdown batches plus a summary of the question pool into a new folder
under evals/review/ (git-ignored). The decisions themselves go into the decisions
file read by curate.py; these files only show the evidence. Read-only: the page
text comes from the app's index, nothing is embedded or sent anywhere.

Questions are sorted by the pages they cite (questions citing one document first,
then those citing several, then those citing none), so neighbouring questions
share pages, and each page's text is shown once per batch.

Run from the repository root:
    env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=venv \
        uv run --locked --project evals python -m hr_assistant_evals.review \
        --dataset evals/datasets/candidates/<name>.jsonl [--dataset ...]
"""

import argparse
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import EVALS_DIR
from .curate import kind_of
from .dataset import EvalSample, load_dataset
from .generation import Chunk, read_index_chunks
from .settings import DATASETS_DIR

REVIEW_DIR = EVALS_DIR / "review"
# A judgement, not derived from data: for the 187 questions of v1 it gives about
# 10 batches, so decisions are saved and summarised every 20 questions.
DEFAULT_BATCH_SIZE = 20

type PageKey = tuple[str, int]  # (PDF file name, page number)


class ReviewError(ValueError):
    """The questions can't be shown with their pages."""


@dataclass(frozen=True)
class Item:
    """A question and the dataset file it comes from (ids repeat across files)."""

    source: str  # relative to the datasets folder, as in the decisions file
    sample: EvalSample

    @property
    def pages(self) -> tuple[PageKey, ...]:
        return tuple(sorted({(p.source, p.page) for p in self.sample.relevant_pages}))

    @property
    def documents(self) -> frozenset[str]:
        return frozenset(source for source, _ in self.pages)


@dataclass(frozen=True)
class ReviewFiles:
    folder: Path
    questions: int
    batch_sizes: tuple[int, ...]  # characters per batch file


def source_label(path: Path, datasets_dir: Path) -> str:
    """The file's path relative to the datasets folder, or as given if outside."""
    try:
        return path.resolve().relative_to(datasets_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_items(paths: Sequence[Path], datasets_dir: Path) -> list[Item]:
    """Every question of the given files; a file given twice is refused."""
    items: list[Item] = []
    seen: set[str] = set()
    for path in paths:
        source = source_label(path, datasets_dir)
        if source in seen:
            raise ReviewError(f"dataset given twice: {source}")
        seen.add(source)
        items.extend(Item(source, sample) for sample in load_dataset(path))
    return items


def review_order(items: Sequence[Item]) -> list[Item]:
    """One document first, then several, then none; by pages, then file and id."""

    def key(item: Item) -> tuple[int, tuple[PageKey, ...], str, str]:
        group = 2 if not item.pages else (1 if len(item.documents) > 1 else 0)
        return (group, item.pages, item.source, item.sample.id)

    return sorted(items, key=key)


def pages_of(chunks: Sequence[Chunk]) -> dict[PageKey, list[Chunk]]:
    """The index's chunks grouped by page, in their order on the page."""
    pages: defaultdict[PageKey, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        pages[(chunk.source, chunk.page)].append(chunk)
    return {key: sorted(found, key=lambda c: c.number) for key, found in pages.items()}


def page_label(page: PageKey) -> str:
    return f"{page[0]}, page {page[1]}"


def render_question(item: Item, position: int, total: int) -> list[str]:
    sample = item.sample
    cited = "; ".join(page_label(page) for page in item.pages) or "(none)"
    return [
        f"## {position}/{total} · {item.source} · {sample.id}",
        "",
        f"- type: {sample.question_type.value} · kind: {kind_of(sample)}",
        f"- generator: {sample.generator or '(none)'}",
        f"- provenance: {sample.provenance}",
        f"- cited pages: {cited}",
        "",
        f"**Question:** {sample.question}",
        "",
        f"**Reference answer:** {sample.reference_answer or '(none)'}",
        "",
    ]


def render_batch(
    number: int,
    batch: Sequence[Item],
    first_position: int,
    total: int,
    pages: Mapping[PageKey, Sequence[Chunk]],
) -> str:
    """Questions of one batch, then each page they cite, once."""
    last = first_position + len(batch) - 1
    lines = [f"# Batch {number}: questions {first_position}–{last} of {total}", ""]
    for offset, item in enumerate(batch):
        lines += render_question(item, first_position + offset, total)
    cited = sorted({page for item in batch for page in item.pages})
    lines += ["# Pages cited in this batch", ""]
    if not cited:
        lines += ["(none)", ""]
    for page in cited:
        lines += [f"## {page_label(page)}", ""]
        for chunk in pages[page]:
            # A tilde fence: chunk text is shown as is, even if it looks like
            # Markdown.
            lines += [f"### chunk {chunk.number}", "", "~~~text", chunk.text, "~~~", ""]
    return "\n".join(lines)


def render_summary(items: Sequence[Item]) -> str:
    """Counts the selection needs: kinds per document, cross-document questions,
    and pages shared by several questions."""
    documents = sorted({document for item in items for document in item.documents})
    kinds = sorted({kind_of(item.sample) for item in items})
    files = sorted({item.source for item in items})
    lines = [
        f"# Question pool: {len(items)} questions",
        "",
        *(f"- {source}" for source in files),
        "",
        "## Questions per kind and document",
        "",
        "A question counts once for each document it cites.",
        "",
        "| kind | " + " | ".join(documents) + " | cross-document | questions |",
        "|---" * (len(documents) + 3) + "|",
    ]
    for kind in kinds:
        of_kind = [item for item in items if kind_of(item.sample) == kind]
        per_document = [
            sum(document in item.documents for item in of_kind)
            for document in documents
        ]
        cross = sum(len(item.documents) > 1 for item in of_kind)
        cells = [kind, *map(str, per_document), str(cross), str(len(of_kind))]
        lines.append("| " + " | ".join(cells) + " |")
    citing = [sum(d in item.documents for item in items) for d in documents]
    cross_all = sum(len(item.documents) > 1 for item in items)
    cells = ["all", *map(str, citing), str(cross_all), str(len(items))]
    lines += ["| " + " | ".join(cells) + " |", ""]
    shared = Counter(page for item in items for page in item.pages)
    lines += ["## Pages cited by several questions", ""]
    for page, count in sorted(shared.items(), key=lambda entry: (-entry[1], entry[0])):
        if count > 1:
            lines.append(f"- {page_label(page)}: {count} questions")
    lines.append("")
    return "\n".join(lines)


def write_review(
    items: Sequence[Item],
    chunks: Sequence[Chunk],
    batch_size: int,
    review_dir: Path,
    now: datetime,
) -> ReviewFiles:
    """Write the batches and the summary into a new folder; refuse before writing
    anything if a cited page has no text in the index."""
    if batch_size < 1:
        raise ReviewError(f"batch size must be at least 1, not {batch_size}")
    pages = pages_of(chunks)
    missing = sorted({p for item in items for p in item.pages if p not in pages})
    if missing:
        names = "; ".join(page_label(page) for page in missing)
        raise ReviewError(f"cited pages without text in the index: {names}")

    ordered = review_order(items)
    # Consecutive slices of one sorted list: every question lands in exactly one
    # batch.
    batches = [
        ordered[start : start + batch_size]
        for start in range(0, len(ordered), batch_size)
    ]

    folder = review_dir / f"{now:%Y%m%dT%H%M%SZ}"
    folder.mkdir(parents=True, exist_ok=False)  # never writes into an earlier run
    sizes: list[int] = []
    for number, batch in enumerate(batches, start=1):
        text = render_batch(
            number, batch, (number - 1) * batch_size + 1, len(ordered), pages
        )
        (folder / f"batch-{number:02d}.md").write_text(text, encoding="utf-8")
        sizes.append(len(text))
    (folder / "pool-summary.md").write_text(render_summary(items), encoding="utf-8")
    return ReviewFiles(folder, len(ordered), tuple(sizes))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hr_assistant_evals.review")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        type=Path,
        help="a JSONL dataset file to review (repeat for several)",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args(argv)
    datasets: list[Path] = args.dataset
    batch_size: int = args.batch_size
    try:
        items = load_items(datasets, DATASETS_DIR)
        files = write_review(
            items, read_index_chunks(), batch_size, REVIEW_DIR, datetime.now(UTC)
        )
    except (ValueError, RuntimeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    batches = len(files.batch_sizes)
    print(f"{files.questions} questions in {batches} batches, in {files.folder}")
    for number, size in enumerate(files.batch_sizes, start=1):
        print(f"  batch-{number:02d}.md: {size} characters, ≈ {size // 4} tokens")
    print("  pool-summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
