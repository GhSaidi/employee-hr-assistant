import pytest

from hr_assistant_evals.metrics import behavior


def test_cited_numbers_keeps_order_and_repeats() -> None:
    assert behavior.cited_numbers("A [2]. B [4, 2]. C [ 3 ].") == [2, 4, 2, 3]
    assert behavior.cited_numbers("No citations here.") == []


def test_citation_validity() -> None:
    assert behavior.citation_validity("A [2]. B [7].", passage_count=4) == 0.5
    assert behavior.citation_validity("A [1]. B [4].", passage_count=4) == 1.0
    assert behavior.citation_validity("A [0].", passage_count=4) == 0.0
    assert behavior.citation_validity("No citations.", passage_count=4) is None


def test_placement_every_sentence_cited() -> None:
    placement = behavior.citation_placement(
        "Leave is paid [1]. It lasts six weeks [1]."
    )

    assert placement == behavior.CitationPlacement(
        sentences=2, covered=2, all_at_end=False
    )
    assert placement.score == 1.0


def test_placement_short_paragraph_may_cite_at_its_end() -> None:
    placement = behavior.citation_placement(
        "Leave is paid. It lasts six weeks. Pay is full [2]."
    )

    assert placement.covered == 3
    assert placement.score == 1.0


def test_placement_long_paragraph_cited_only_at_the_end() -> None:
    placement = behavior.citation_placement("One. Two. Three. Four. Five [1].")

    assert placement == behavior.CitationPlacement(
        sentences=5, covered=1, all_at_end=True
    )
    assert placement.score == 0.2


def test_placement_counts_each_bullet_and_skips_lead_ins() -> None:
    answer = (
        "Types of leave:\n"
        "- Military leave needs notice [1].\n"
        "- Personal leave is unpaid [2]."
    )

    placement = behavior.citation_placement(answer)

    assert placement.sentences == 2  # "Types of leave:" states no fact
    assert placement.covered == 2


def test_placement_bullets_with_one_citation_block_at_the_end() -> None:
    # Like the smoke-test answer: only the last bullet carries the citations.
    answer = "- Paid leave.\n- Six weeks.\n- Not paid out.\n- Applies once [2][4]."

    placement = behavior.citation_placement(answer)

    assert placement.covered == 1
    assert placement.score == 0.25
    assert placement.all_at_end


@pytest.mark.parametrize(
    "lead_in", ["The holidays are [1]:", "The holidays are: [1]", "Closed on [1]:\n"]
)
def test_placement_cited_lead_in_covers_the_items_below(lead_in: str) -> None:
    placement = behavior.citation_placement(
        f"{lead_in}\n- July 4\n- June 19\n- May 25\n- January 1"
    )

    assert placement == behavior.CitationPlacement(
        sentences=4, covered=4, all_at_end=False
    )


def test_placement_uncited_lead_in_covers_nothing() -> None:
    # Like a pilot answer: the only citation comes in the paragraph after the list.
    answer = "The holidays are:\n1. July 4\n2. June 19\n3. May 25\n\nStaff qualify [1]."

    placement = behavior.citation_placement(answer)

    assert placement == behavior.CitationPlacement(
        sentences=4, covered=1, all_at_end=True
    )


def test_placement_cited_lead_in_covers_only_its_own_list() -> None:
    answer = (
        "Holidays [1]:\n"
        "- July 4\n"
        "Pay is full.\n"  # other text ends the list
        "- June 19\n"
        "Leave types:\n"  # a new lead-in, without a citation
        "- Military leave"
    )

    placement = behavior.citation_placement(answer)

    assert placement.sentences == 4
    assert placement.covered == 1  # only July 4


def test_placement_item_with_its_own_citation_keeps_the_usual_rule() -> None:
    # The first item cites early, so its last sentence is not covered by the lead-in.
    answer = "Leave types [1]:\n- Military leave [2]. It is unpaid.\n- Jury duty"

    placement = behavior.citation_placement(answer)

    assert placement.sentences == 3
    assert placement.covered == 2


def test_placement_cited_lead_in_is_not_all_at_end() -> None:
    answer = "Holidays [1]:\n- July 4\n- June 19\n- May 25\n\nStaff qualify [2]."

    placement = behavior.citation_placement(answer)

    assert placement.score == 1.0
    assert not placement.all_at_end


def test_placement_keeps_citations_after_the_period_with_their_sentence() -> None:
    placement = behavior.citation_placement(
        "Leave is paid. [1] It lasts six weeks. [2]"
    )

    assert placement.sentences == 2
    assert placement.covered == 2


def test_placement_ignores_numbered_list_markers() -> None:
    answer = (
        "1. **Military leave**: Notify your supervisor. Submit your orders [1].\n"
        "2) Personal leave is unpaid [2]."
    )

    placement = behavior.citation_placement(answer)

    assert placement.sentences == 3  # "1." and "2)" are not sentences
    assert placement.covered == 3


def test_placement_does_not_split_decimals() -> None:
    placement = behavior.citation_placement("The rate is 2.5 days per month [1].")

    assert placement.sentences == 1


def test_placement_of_empty_answer_has_no_score() -> None:
    assert behavior.citation_placement("").score is None


def test_refusal_rates() -> None:
    rates = behavior.refusal_rates(
        [(False, True), (False, False), (True, False), (True, True)]
    )

    assert rates == behavior.RefusalRates(
        correct_refusal_rate=0.5, false_refusal_rate=0.5
    )


def test_refusal_rates_without_a_kind_of_question_are_none() -> None:
    assert behavior.refusal_rates([(True, False)]) == behavior.RefusalRates(
        correct_refusal_rate=None, false_refusal_rate=0.0
    )
    assert behavior.refusal_rates([]) == behavior.RefusalRates(None, None)
