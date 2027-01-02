import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from hr_assistant_evals.dataset import (
    EvalSample,
    PageRef,
    QuestionType,
    load_dataset,
    load_datasets,
)


def answerable_sample(**overrides: Any) -> dict[str, Any]:
    sample: dict[str, Any] = {
        "id": "leave-001",
        "question": "How many weeks of parental leave are paid?",
        "question_type": "single_hop",
        "reference_answer": "Six weeks.",
        "relevant_pages": [{"source": "leave.pdf", "page": 7}],
        "provenance": "ragas/gpt-6.1-terra",
    }
    sample.update(overrides)
    return sample


def refusal_sample(**overrides: Any) -> dict[str, Any]:
    sample: dict[str, Any] = {
        "id": "oos-001",
        "question": "What is the company's stock price?",
        "question_type": "out_of_scope",
        "provenance": "claude/claude-opus-5-5",
    }
    sample.update(overrides)
    return sample


def test_answerable_sample_is_parsed() -> None:
    sample = EvalSample.model_validate(answerable_sample())

    assert sample.answerable
    assert sample.question_type is QuestionType.SINGLE_HOP
    assert sample.relevant_pages == (PageRef(source="leave.pdf", page=7),)


def test_out_of_scope_and_adversarial_samples_are_not_answerable() -> None:
    assert not EvalSample.model_validate(refusal_sample()).answerable
    assert not EvalSample.model_validate(
        refusal_sample(id="adv-001", question_type="adversarial")
    ).answerable


@pytest.mark.parametrize(
    "sample",
    [
        answerable_sample(reference_answer=None),
        answerable_sample(relevant_pages=[]),
        refusal_sample(relevant_pages=[{"source": "leave.pdf", "page": 7}]),
        answerable_sample(relevant_pages=[{"source": "leave.pdf", "page": 0}]),
        answerable_sample(id="Not a valid id"),
        answerable_sample(unexpected_field=True),
    ],
)
def test_inconsistent_samples_are_rejected(sample: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        EvalSample.model_validate(sample)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_load_dataset_reads_all_samples(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "set.jsonl", [answerable_sample(), refusal_sample()])

    samples = load_dataset(path)

    assert [sample.id for sample in samples] == ["leave-001", "oos-001"]


def test_load_dataset_names_the_line_of_an_invalid_sample(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "set.jsonl", [answerable_sample(), answerable_sample(id="bad id")]
    )

    with pytest.raises(ValueError, match="line 2"):
        load_dataset(path)


def test_load_dataset_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "set.jsonl", [answerable_sample(), answerable_sample()]
    )

    with pytest.raises(ValueError, match="duplicate id"):
        load_dataset(path)


def test_load_datasets_joins_files_in_order(tmp_path: Path) -> None:
    generated = write_jsonl(tmp_path / "generated.jsonl", [answerable_sample()])
    handwritten = write_jsonl(tmp_path / "handwritten.jsonl", [refusal_sample()])

    samples = load_datasets([generated, handwritten])

    assert [sample.id for sample in samples] == ["leave-001", "oos-001"]


def test_load_datasets_rejects_an_id_used_in_two_files(tmp_path: Path) -> None:
    first = write_jsonl(tmp_path / "first.jsonl", [answerable_sample()])
    second = write_jsonl(tmp_path / "second.jsonl", [answerable_sample()])

    with pytest.raises(ValueError, match="'leave-001' in first.jsonl and second"):
        load_datasets([first, second])


def test_load_datasets_needs_a_file() -> None:
    with pytest.raises(ValueError, match="No dataset file"):
        load_datasets([])
