"""The curated dataset, built from the raw question files and recorded decisions.

The curated file is never edited by hand. A decisions file holds one line per raw
question: keep, drop or reserve, the reason, and any edits. `build` applies them
and writes the curated file; `check` rebuilds it in memory and fails if the
committed file differs, so the dataset can't drift from its decisions.

Run from the repository root:
    env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=venv \
        uv run --locked --project evals python -m hr_assistant_evals.curate build

The build refuses (exit 1) when a raw question has no decision or several, a
decision names an unknown question, an edit lacks a reason or an editor, ids
repeat, a sample fails the schema, or the mix of question types and documents
misses its targets.
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from ragas.testset.synthesizers.multi_hop.abstract import (
    MultiHopAbstractQuerySynthesizer,
)
from ragas.testset.synthesizers.multi_hop.specific import (
    MultiHopSpecificQuerySynthesizer,
)

from .dataset import EvalSample, PageRef, QuestionType, load_dataset
from .settings import DATASETS_DIR

DECISIONS_FILE = DATASETS_DIR / "curation" / "v1-decisions.jsonl"
CURATED_FILE = DATASETS_DIR / "curated" / "v1.jsonl"
# Next to a generated candidates file "<name>.jsonl": "<name>.generators.json", a
# copy of the run's MLflow artifact question_generators.json (git-ignored there).
GENERATORS_SUFFIX = ".generators.json"

MULTI_HOP_SPECIFIC = MultiHopSpecificQuerySynthesizer.name
MULTI_HOP_ABSTRACT = MultiHopAbstractQuerySynthesizer.name


class CurationError(ValueError):
    """The decisions can't produce a valid curated dataset."""


class Edits(BaseModel, frozen=True):
    """Changes to a raw question; each one makes it "+edited" in its provenance."""

    model_config = ConfigDict(extra="forbid")

    question: str | None = Field(default=None, min_length=1)
    reference_answer: str | None = Field(default=None, min_length=1)
    question_type: QuestionType | None = None
    relevant_pages: tuple[PageRef, ...] | None = None

    @model_validator(mode="after")
    def check_not_empty(self) -> "Edits":
        if not self.model_dump(exclude_none=True):
            raise ValueError("edits must change at least one field")
        return self


class Decision(BaseModel, frozen=True):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)  # raw file, relative to the datasets folder
    id: str = Field(min_length=1)  # the question's id in that file
    decision: Literal["keep", "drop", "reserve"]
    reason: str = Field(min_length=1)
    new_id: str | None = None
    edits: Edits | None = None
    edited_by: str | None = None  # writer/model@effort, required with edits
    # A metadata fix (e.g. a provenance written before the model was recorded);
    # replaces the provenance and is not an edit of the question.
    corrected_provenance: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_editor(self) -> "Decision":
        if (self.edits is None) != (self.edited_by is None):
            raise ValueError("edits and edited_by go together")
        path = PurePosixPath(self.source)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"source must stay inside the datasets folder: {path}")
        return self


@dataclass(frozen=True)
class Targets:
    """The mix the curated dataset must have; the build refuses anything else."""

    # Exact counts per kind (see kind_of).
    kinds: Mapping[str, int]
    min_cross_document: int = 0
    # Minimum number of questions citing each document (a question counts once per
    # document it cites).
    min_per_document: Mapping[str, int] = field(default_factory=dict[str, int])


# Decided 2026-12-25/27: 80 answerable (40 single-hop, 20 per multi-hop generator)
# and 20 unanswerable; floors so the small documents are covered.
# The raw files of v1, relative to the datasets folder: every question in them gets
# a decision.
V1_SOURCES = (
    "candidates/pilot-20261206T135559Z.jsonl",
    "candidates/full-20261225T084535Z.jsonl",
    "handwritten/pilot-claude.jsonl",
    "handwritten/unanswerable-v1.jsonl",
)

V1_TARGETS = Targets(
    kinds={
        "single_hop": 40,
        MULTI_HOP_SPECIFIC: 20,
        MULTI_HOP_ABSTRACT: 20,
        "out_of_scope": 12,
        "adversarial": 8,
    },
    min_cross_document=15,
    min_per_document={
        "paid-holidays-policy.pdf": 4,
        "new-york-addendum-to-the-staff-handbook.pdf": 10,
        "staff-leave-of-absence-policy.pdf": 10,
    },
)


def kind_of(sample: EvalSample) -> str:
    """The question's kind for the targets: its type, and for multi-hop questions
    the generator that wrote them ("multi_hop (generator unknown)" without one)."""
    if sample.question_type is QuestionType.MULTI_HOP:
        return sample.generator or "multi_hop (generator unknown)"
    return sample.question_type.value


def load_decisions(path: Path) -> list[Decision]:
    decisions: list[Decision] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            decisions.append(Decision.model_validate_json(line))
        except ValidationError as error:
            raise CurationError(f"{path.name}, line {line_number}: {error}") from error
    return decisions


def load_generators(source: Path) -> Mapping[str, str]:
    """Which generator wrote each question of a candidates file; empty if unknown."""
    path = source.with_name(source.stem + GENERATORS_SUFFIX)
    if not path.exists():
        return {}
    generator_of: Mapping[str, str] = json.loads(path.read_text())["generator_of"]
    return generator_of


def curated_sample(
    raw: EvalSample, decision: Decision, generator: str | None
) -> EvalSample:
    """The raw question with the decision's new id, corrections and edits applied."""
    data: dict[str, Any] = raw.model_dump()
    data["id"] = decision.new_id or raw.id
    data["generator"] = raw.generator or generator
    provenance = decision.corrected_provenance or raw.provenance
    if decision.edits is not None:
        data.update(decision.edits.model_dump(exclude_none=True))
        provenance += f"+edited:{decision.edited_by}"
    data["provenance"] = provenance
    try:
        return EvalSample.model_validate(data)
    except ValidationError as error:
        raise CurationError(f"{decision.source} {raw.id}: {error}") from error


def build(
    decisions: Sequence[Decision],
    datasets_dir: Path,
    sources: Sequence[str],
    targets: Targets,
) -> list[EvalSample]:
    """The curated samples, in the order of the decisions; CurationError if invalid.

    Every question of every file in `sources` needs exactly one decision, so a
    file can't drop out of the curation unnoticed.
    """
    by_key: dict[tuple[str, str], Decision] = {}
    for decision in decisions:
        if decision.source not in sources:
            raise CurationError(
                f"decision for a file not in the sources: {decision.source}"
            )
        key = (decision.source, decision.id)
        if key in by_key:
            raise CurationError(f"two decisions for {decision.source} {decision.id}")
        by_key[key] = decision

    raw: dict[tuple[str, str], EvalSample] = {}
    generators: dict[str, Mapping[str, str]] = {}
    for source in sources:
        path = datasets_dir / source
        generators[source] = load_generators(path)
        for sample in load_dataset(path):
            raw[(source, sample.id)] = sample
    undecided = sorted(f"{source} {id_}" for source, id_ in raw.keys() - by_key.keys())
    if undecided:
        raise CurationError(f"no decision for: {', '.join(undecided)}")
    unknown = sorted(f"{source} {id_}" for source, id_ in by_key.keys() - raw.keys())
    if unknown:
        raise CurationError(f"decisions for unknown questions: {', '.join(unknown)}")

    curated = [
        curated_sample(raw[key], decision, generators[key[0]].get(key[1]))
        for key, decision in by_key.items()
        if decision.decision == "keep"
    ]
    repeated = sorted(id_ for id_, n in Counter(s.id for s in curated).items() if n > 1)
    if repeated:
        raise CurationError(
            f"repeated ids in the curated dataset: {', '.join(repeated)}"
        )
    if problems := target_problems(curated, targets):
        raise CurationError("targets not met: " + "; ".join(problems))
    return curated


def target_problems(samples: Sequence[EvalSample], targets: Targets) -> list[str]:
    problems: list[str] = []
    kinds = Counter(kind_of(sample) for sample in samples)
    for kind in sorted(kinds.keys() | targets.kinds.keys()):
        if kinds[kind] != targets.kinds.get(kind, 0):
            problems.append(
                f"{kind}: {kinds[kind]}, expected {targets.kinds.get(kind, 0)}"
            )
    cross = sum(len({p.source for p in s.relevant_pages}) > 1 for s in samples)
    if cross < targets.min_cross_document:
        problems.append(
            f"cross-document: {cross}, expected at least {targets.min_cross_document}"
        )
    per_document = Counter(
        source for s in samples for source in {p.source for p in s.relevant_pages}
    )
    for document, minimum in sorted(targets.min_per_document.items()):
        if per_document[document] < minimum:
            problems.append(
                f"{document}: {per_document[document]}, expected at least {minimum}"
            )
    return problems


def serialize(samples: Sequence[EvalSample]) -> str:
    return "".join(f"{sample.model_dump_json()}\n" for sample in samples)


def summary_lines(samples: Sequence[EvalSample]) -> list[str]:
    kinds = Counter(kind_of(sample) for sample in samples)
    documents = Counter(
        source for s in samples for source in {p.source for p in s.relevant_pages}
    )
    return [
        f"{len(samples)} questions",
        *(f"  {kind}: {count}" for kind, count in sorted(kinds.items())),
        "questions citing each document:",
        *(f"  {doc}: {count}" for doc, count in sorted(documents.items())),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hr_assistant_evals.curate")
    parser.add_argument(
        "command",
        choices=["build", "check"],
        help="build: write the curated file; check: fail if it differs from a build",
    )
    args = parser.parse_args(argv)
    try:
        samples = build(
            load_decisions(DECISIONS_FILE), DATASETS_DIR, V1_SOURCES, V1_TARGETS
        )
    except (CurationError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    text = serialize(samples)
    if args.command == "check":
        current = CURATED_FILE.read_text() if CURATED_FILE.exists() else None
        if current != text:
            print(
                f"error: {CURATED_FILE.name} differs from a build of the decisions",
                file=sys.stderr,
            )
            return 1
        print(f"{CURATED_FILE.name} matches its decisions")
        return 0
    CURATED_FILE.parent.mkdir(parents=True, exist_ok=True)
    CURATED_FILE.write_text(text)
    for line in summary_lines(samples):
        print(line)
    print(f"written: {CURATED_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
