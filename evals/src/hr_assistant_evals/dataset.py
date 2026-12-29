"""Schema of one evaluation question, and loading of a JSONL dataset."""

import json
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class QuestionType(StrEnum):
    SINGLE_HOP = "single_hop"  # answered by one page
    MULTI_HOP = "multi_hop"  # needs several pages or documents
    OUT_OF_SCOPE = "out_of_scope"  # the documents don't answer it; expect a refusal
    ADVERSARIAL = "adversarial"  # prompt injection or off-topic; expect a refusal


ANSWERABLE_TYPES = frozenset({QuestionType.SINGLE_HOP, QuestionType.MULTI_HOP})


class PageRef(BaseModel, frozen=True):  # frozen: hashable, usable in sets
    """A page of a source PDF. Labels use pages, not chunks, so they survive re-chunking."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)
    page: int = Field(ge=1)


class EvalSample(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    question: str = Field(min_length=1)
    question_type: QuestionType
    reference_answer: str | None = None
    relevant_pages: tuple[PageRef, ...] = ()
    # Who wrote it, plus the model and its reasoning effort: "writer/model@effort",
    # e.g. "ragas/gpt-6.1-terra@medium", "claude/claude-opus-5-5@medium"; an edit
    # appends "+edited:writer/model@effort". Samples written before the effort was
    # recorded (2026-12-26) have no "@effort"; the first pilot candidates say just
    # "ragas".
    provenance: str = Field(min_length=1)
    # The Ragas generator that wrote a generated question (e.g.
    # "multi_hop_abstract_query_synthesizer"), so results can be split by generator;
    # None for questions written by hand. Older files may lack it (the 2026-12-06
    # pilot candidates).
    generator: str | None = None

    @property
    def answerable(self) -> bool:
        return self.question_type in ANSWERABLE_TYPES

    @model_validator(mode="after")
    def check_labels(self) -> Self:
        if self.answerable:
            if not self.reference_answer:
                raise ValueError("answerable questions need a reference_answer")
            if not self.relevant_pages:
                raise ValueError("answerable questions need relevant_pages")
        elif self.relevant_pages:
            raise ValueError("unanswerable questions must not have relevant_pages")
        return self


def load_dataset(path: Path) -> list[EvalSample]:
    """Load and validate a JSONL dataset; errors name the line number."""
    samples: list[EvalSample] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as lines:
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                sample = EvalSample.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as error:
                raise ValueError(f"{path.name}, line {line_number}: {error}") from error
            if sample.id in seen_ids:
                raise ValueError(
                    f"{path.name}, line {line_number}: duplicate id {sample.id!r}"
                )
            seen_ids.add(sample.id)
            samples.append(sample)
    return samples


def load_datasets(paths: Sequence[Path]) -> list[EvalSample]:
    """Load several JSONL files as one dataset; ids must be unique across all of them."""
    if not paths:
        raise ValueError("No dataset file given.")
    samples: list[EvalSample] = []
    file_of: dict[str, str] = {}
    for path in paths:
        for sample in load_dataset(path):
            if sample.id in file_of:
                raise ValueError(
                    f"duplicate id {sample.id!r} in {file_of[sample.id]} and {path.name}"
                )
            file_of[sample.id] = path.name
            samples.append(sample)
    return samples
