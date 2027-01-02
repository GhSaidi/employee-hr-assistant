import chromadb

from employee_hr_assistant.rag.citations import renumber_citations

HANDBOOK: chromadb.Metadata = {"source": "handbook.pdf", "page": 12}
LEAVE: chromadb.Metadata = {"source": "leave.pdf", "page": 3}
HANDBOOK_30: chromadb.Metadata = {"source": "handbook.pdf", "page": 30}
HOLIDAYS: chromadb.Metadata = {"source": "holidays.pdf", "page": 1}
SOURCES = [HANDBOOK, LEAVE, HANDBOOK_30, HOLIDAYS]


def test_numbers_sources_by_first_appearance() -> None:
    text, sources = renumber_citations(
        "You get 20 days [2]. Holidays are paid [4]. Carry-over is limited [2].",
        SOURCES,
    )

    assert (
        text == "You get 20 days [1]. Holidays are paid [2]. Carry-over is limited [1]."
    )
    assert sources == [LEAVE, HOLIDAYS]


def test_renumbers_grouped_citations() -> None:
    text, sources = renumber_citations("Both apply [4, 2].", SOURCES)

    assert text == "Both apply [1, 2]."
    assert sources == [HOLIDAYS, LEAVE]


def test_collapses_repeated_citations() -> None:
    text, sources = renumber_citations("Leave is unpaid [2][2] or [3] [3].", SOURCES)

    assert text == "Leave is unpaid [1] or [2]."
    assert sources == [LEAVE, HANDBOOK_30]


def test_removes_citations_to_missing_passages() -> None:
    text, sources = renumber_citations(
        "Unsupported claim [7]. Real claim [0][1].", SOURCES
    )

    assert text == "Unsupported claim. Real claim [1]."
    assert sources == [HANDBOOK]


def test_keeps_valid_numbers_of_a_partly_invalid_group() -> None:
    text, sources = renumber_citations("Mixed [3, 9].", SOURCES)

    assert text == "Mixed [1]."
    assert sources == [HANDBOOK_30]


def test_answer_without_citations_has_no_sources() -> None:
    text, sources = renumber_citations("Hello! How can I help you today?", SOURCES)

    assert text == "Hello! How can I help you today?"
    assert sources == []


def test_no_retrieved_passages_removes_all_citations() -> None:
    text, sources = renumber_citations("Something [1].", [])

    assert text == "Something."
    assert sources == []


def test_recognizes_spaces_inside_brackets() -> None:
    text, sources = renumber_citations(
        "Paid leave [ 2 ] and holidays [ 4 , 2 ].", SOURCES
    )

    assert text == "Paid leave [1] and holidays [2, 1]."
    assert sources == [LEAVE, HOLIDAYS]


def test_leaves_citation_ranges_unchanged() -> None:
    # Known limitation: ranges aren't recognized, so they get no sources.
    text, sources = renumber_citations("Several pages [1-3].", SOURCES)

    assert text == "Several pages [1-3]."
    assert sources == []
