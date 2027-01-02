import json
from pathlib import Path

import pytest

from hr_assistant_evals import curate
from hr_assistant_evals.curate import (
    MULTI_HOP_ABSTRACT,
    MULTI_HOP_SPECIFIC,
    CurationError,
    Decision,
    Targets,
)
from hr_assistant_evals.dataset import EvalSample, QuestionType, load_dataset

GENERATED = "candidates/run.jsonl"
HANDWRITTEN = "handwritten/extra.jsonl"
SOURCES = (GENERATED, HANDWRITTEN)
EDITOR = "claude/claude-opus-5-5@medium"
HOLIDAYS = "holidays.pdf"
LEAVE = "leave.pdf"


def page(source: str, number: int = 1) -> dict[str, object]:
    return {"source": source, "page": number}


def raw_question(
    id_: str, kind: str = "single_hop", pages: tuple[str, ...] = (HOLIDAYS,)
) -> dict[str, object]:
    return {
        "id": id_,
        "question": f"Question {id_}?",
        "question_type": kind,
        "reference_answer": f"Answer {id_}.",
        "relevant_pages": [page(source) for source in pages],
        "provenance": "ragas/gpt-6.1-terra",
    }


def write_candidates(datasets: Path, *, with_generators: bool) -> None:
    """Three generated questions; without generators like the pilot candidates,
    which predate the field."""
    questions = [
        (raw_question("ragas-001"), "single_hop_specific_query_synthesizer"),
        (raw_question("ragas-002", "multi_hop", (HOLIDAYS, LEAVE)), MULTI_HOP_SPECIFIC),
        (raw_question("ragas-003", "multi_hop", (LEAVE,)), MULTI_HOP_ABSTRACT),
    ]
    lines = (
        json.dumps(
            {**question, "generator": generator} if with_generators else question
        )
        for question, generator in questions
    )
    (datasets / GENERATED).write_text("".join(line + "\n" for line in lines))


@pytest.fixture
def datasets(tmp_path: Path) -> Path:
    """A generated candidates file whose questions carry their generator, and a
    handwritten one."""
    (tmp_path / "candidates").mkdir()
    (tmp_path / "handwritten").mkdir()
    write_candidates(tmp_path, with_generators=True)
    unanswerable = {
        "id": "claude-001",
        "question": "Mileage rate?",
        "question_type": "out_of_scope",
        "provenance": EDITOR,
    }
    (tmp_path / HANDWRITTEN).write_text(json.dumps(unanswerable) + "\n")
    return tmp_path


def decide(source: str, id_: str, decision: str = "keep", **extra: object) -> Decision:
    return Decision.model_validate(
        {"source": source, "id": id_, "decision": decision, "reason": "test", **extra}
    )


def all_decided(**overrides: Decision) -> list[Decision]:
    decisions = {
        "ragas-001": decide(GENERATED, "ragas-001"),
        "ragas-002": decide(GENERATED, "ragas-002"),
        "ragas-003": decide(GENERATED, "ragas-003"),
        "claude-001": decide(HANDWRITTEN, "claude-001"),
    }
    decisions.update(overrides)
    return list(decisions.values())


ANY_MIX = Targets(
    kinds={
        "single_hop": 1,
        MULTI_HOP_SPECIFIC: 1,
        MULTI_HOP_ABSTRACT: 1,
        "out_of_scope": 1,
    }
)


def test_kept_questions_are_built_in_decision_order_with_their_generator(
    datasets: Path,
) -> None:
    samples = curate.build(all_decided(), datasets, SOURCES, ANY_MIX)

    assert [s.id for s in samples] == [
        "ragas-001",
        "ragas-002",
        "ragas-003",
        "claude-001",
    ]
    # Each generated question carries its generator into the curated dataset.
    assert [s.generator for s in samples] == [
        "single_hop_specific_query_synthesizer",
        MULTI_HOP_SPECIFIC,
        MULTI_HOP_ABSTRACT,
        None,  # handwritten
    ]
    assert samples[0].provenance == "ragas/gpt-6.1-terra"  # unchanged without edits


def test_dropped_and_reserved_questions_are_left_out(datasets: Path) -> None:
    decisions = all_decided(
        **{
            "ragas-002": decide(GENERATED, "ragas-002", "drop"),
            "ragas-003": decide(GENERATED, "ragas-003", "reserve"),
        }
    )
    targets = Targets(kinds={"single_hop": 1, "out_of_scope": 1})

    assert [s.id for s in curate.build(decisions, datasets, SOURCES, targets)] == [
        "ragas-001",
        "claude-001",
    ]


def test_every_raw_question_needs_a_decision(datasets: Path) -> None:
    # claude-001 undecided: its file has no decision at all, so a build that only
    # read the files named in the decisions would lose it without a word.
    decisions = all_decided()[:-1]

    with pytest.raises(
        CurationError, match="no decision for: handwritten/extra.jsonl claude-001"
    ):
        curate.build(decisions, datasets, SOURCES, ANY_MIX)


def test_a_decision_for_a_file_outside_the_sources_is_refused(datasets: Path) -> None:
    with pytest.raises(CurationError, match="not in the sources: handwritten/extra"):
        curate.build(all_decided(), datasets, (GENERATED,), ANY_MIX)


def test_two_decisions_for_one_question_are_refused(datasets: Path) -> None:
    decisions = [*all_decided(), decide(GENERATED, "ragas-001", "drop")]

    with pytest.raises(CurationError, match="two decisions"):
        curate.build(decisions, datasets, SOURCES, ANY_MIX)


def test_a_decision_for_an_unknown_question_is_refused(datasets: Path) -> None:
    decisions = [*all_decided(), decide(GENERATED, "ragas-999")]

    with pytest.raises(
        CurationError, match="unknown questions: candidates/run.jsonl ragas-999"
    ):
        curate.build(decisions, datasets, SOURCES, ANY_MIX)


def test_edits_need_a_reason_and_an_editor() -> None:
    with pytest.raises(ValueError, match="edits and edited_by go together"):
        decide(GENERATED, "ragas-001", edits={"question": "New?"})
    with pytest.raises(ValueError, match="reason"):
        Decision.model_validate(
            {"source": GENERATED, "id": "ragas-001", "decision": "keep", "reason": ""}
        )
    with pytest.raises(ValueError, match="at least one field"):
        decide(GENERATED, "ragas-001", edits={}, edited_by=EDITOR)


def test_an_edit_is_applied_and_marked_in_the_provenance(datasets: Path) -> None:
    edited = decide(
        GENERATED,
        "ragas-003",
        edits={"question": "Reworded?", "question_type": "single_hop"},
        edited_by=EDITOR,
    )
    targets = Targets(kinds={"single_hop": 2, MULTI_HOP_SPECIFIC: 1, "out_of_scope": 1})

    sample = curate.build(
        all_decided(**{"ragas-003": edited}), datasets, SOURCES, targets
    )[2]

    assert (sample.question, sample.question_type) == (
        "Reworded?",
        QuestionType.SINGLE_HOP,
    )
    assert sample.reference_answer == "Answer ragas-003."  # not edited: unchanged
    assert sample.provenance == f"ragas/gpt-6.1-terra+edited:{EDITOR}"


def test_corrected_provenance_and_new_id_are_not_edits(datasets: Path) -> None:
    corrected = decide(
        GENERATED,
        "ragas-001",
        new_id="pilot-ragas-001",
        corrected_provenance="ragas/gpt-6.1-terra-corrected",
    )

    sample = curate.build(
        all_decided(**{"ragas-001": corrected}), datasets, SOURCES, ANY_MIX
    )[0]

    assert sample.id == "pilot-ragas-001"
    assert sample.provenance == "ragas/gpt-6.1-terra-corrected"  # no "+edited"


def test_repeated_ids_are_refused(datasets: Path) -> None:
    clash = decide(GENERATED, "ragas-002", new_id="ragas-001")

    with pytest.raises(
        CurationError, match="repeated ids in the curated dataset: ragas-001"
    ):
        curate.build(all_decided(**{"ragas-002": clash}), datasets, SOURCES, ANY_MIX)


def test_an_edit_that_breaks_the_schema_is_refused(datasets: Path) -> None:
    # An answerable question needs pages; an empty list removes them.
    broken = decide(
        GENERATED, "ragas-001", edits={"relevant_pages": []}, edited_by=EDITOR
    )

    with pytest.raises(CurationError, match="relevant_pages"):
        curate.build(all_decided(**{"ragas-001": broken}), datasets, SOURCES, ANY_MIX)


def test_unmet_targets_are_refused(datasets: Path) -> None:
    targets = Targets(
        kinds={**ANY_MIX.kinds, "single_hop": 2},
        min_cross_document=2,
        min_per_document={LEAVE: 3},
    )

    with pytest.raises(CurationError) as error:
        curate.build(all_decided(), datasets, SOURCES, targets)

    message = str(error.value)
    assert "single_hop: 1, expected 2" in message
    assert "cross-document: 1, expected at least 2" in message
    assert "leave.pdf: 2, expected at least 3" in message


def test_multi_hop_without_a_known_generator_counts_as_its_own_kind(
    datasets: Path,
) -> None:
    write_candidates(datasets, with_generators=False)

    with pytest.raises(
        CurationError, match=r"multi_hop \(generator unknown\): 2, expected 0"
    ):
        curate.build(all_decided(), datasets, SOURCES, ANY_MIX)


def test_a_source_outside_the_datasets_folder_is_refused() -> None:
    with pytest.raises(ValueError, match="inside the datasets folder"):
        decide("../secrets.jsonl", "x")


def test_build_writes_a_loadable_dataset_and_check_detects_drift(
    datasets: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    decisions_file = datasets / "curation" / "v1-decisions.jsonl"
    decisions_file.parent.mkdir()
    decisions_file.write_text(
        "".join(d.model_dump_json(exclude_none=True) + "\n" for d in all_decided())
    )
    curated_file = datasets / "curated" / "v1.jsonl"
    monkeypatch.setattr(curate, "DATASETS_DIR", datasets)
    monkeypatch.setattr(curate, "DECISIONS_FILE", decisions_file)
    monkeypatch.setattr(curate, "CURATED_FILE", curated_file)
    monkeypatch.setattr(curate, "V1_SOURCES", SOURCES)
    monkeypatch.setattr(curate, "V1_TARGETS", ANY_MIX)

    assert curate.main(["check"]) == 1  # nothing built yet
    assert curate.main(["build"]) == 0
    assert [s.id for s in load_dataset(curated_file)] == [
        "ragas-001",
        "ragas-002",
        "ragas-003",
        "claude-001",
    ]
    assert curate.main(["check"]) == 0

    curated_file.write_text(curated_file.read_text().replace("Question", "Changed"))
    assert curate.main(["check"]) == 1
    assert "differs from a build" in capsys.readouterr().err


def test_generator_field_round_trips_and_old_files_still_load(tmp_path: Path) -> None:
    old = raw_question("ragas-001")  # written before the field existed
    path = tmp_path / "old.jsonl"
    path.write_text(json.dumps(old) + "\n")

    (sample,) = load_dataset(path)
    assert sample.generator is None
    again = EvalSample.model_validate_json(
        sample.model_copy(update={"generator": MULTI_HOP_ABSTRACT}).model_dump_json()
    )
    assert again.generator == MULTI_HOP_ABSTRACT


def test_v1_targets_add_up_to_the_agreed_dataset() -> None:
    kinds = curate.V1_TARGETS.kinds
    answerable = (
        kinds["single_hop"] + kinds[MULTI_HOP_SPECIFIC] + kinds[MULTI_HOP_ABSTRACT]
    )

    assert answerable == 80
    assert kinds["out_of_scope"] + kinds["adversarial"] == 20
