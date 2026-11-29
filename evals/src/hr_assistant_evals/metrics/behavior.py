"""Deterministic behavior metrics on the raw model answer.

They read the answer exactly as the model wrote it (citations are passage
numbers, [1] = best retrieved passage), never the renumbered display text.
Citations are recognized with the app's own pattern, so the evaluation and the
display agree on what counts as a citation.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain

from employee_hr_assistant.rag.citations import CITATION_PATTERN

# A paragraph of at most this many sentences may carry one citation at its end
# (facts that can't be separated); longer ones need citations along the way.
MAX_SHORT_PARAGRAPH_SENTENCES = 3

# End of a sentence: ".", "!" or "?", optionally followed by citations, then
# whitespace or the end. "2.5" and "[1]." are not sentence ends.
_SENTENCE_END = re.compile(rf"[.!?](?:{CITATION_PATTERN.pattern})*(?=\s|$)")
# A list marker at the start of a line ("1. ", "2) ", "- ", "* ", "• "); its "." is
# not a sentence end.
_LIST_MARKER = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")


def cited_numbers(answer: str) -> list[int]:
    """Return every cited passage number in order of appearance, repeats included.

    Example: "A [2]. B [4, 2]." -> [2, 4, 2]
    """
    return [
        int(part)
        for match in CITATION_PATTERN.finditer(answer)
        for part in match.group(2).split(",")
    ]


def citation_validity(answer: str, passage_count: int) -> float | None:
    """Share of cited numbers that point to a retrieved passage; None without citations.

    With 4 passages, "A [2]. B [7]." -> 0.5: [7] cites a passage that doesn't exist.
    """
    numbers = cited_numbers(answer)
    if not numbers:
        return None
    return sum(1 <= number <= passage_count for number in numbers) / len(numbers)


def _split_sentences(paragraph: str) -> list[str]:
    paragraph = _LIST_MARKER.sub("", paragraph)
    sentences: list[str] = []
    start = 0
    for end in _SENTENCE_END.finditer(paragraph):
        sentences.append(paragraph[start : end.end()].strip())
        start = end.end()
    sentences.append(paragraph[start:].strip())
    # Drop empty parts and lead-ins such as "**Maternity leave**:", which state no fact.
    return [s for s in sentences if s and not s.endswith(":")]


@dataclass(frozen=True)
class CitationPlacement:
    sentences: int  # sentences that state something (lead-ins ending in ":" excluded)
    covered: int  # sentences with a citation where the rule expects one
    all_at_end: bool  # every citation sits in the last sentence of a longer answer

    @property
    def score(self) -> float | None:
        """Share of covered sentences; None for an answer without sentences."""
        return self.covered / self.sentences if self.sentences else None


def citation_placement(answer: str) -> CitationPlacement:
    """Check that citations follow the text they support.

    The answer is split into paragraphs (lines, so each bullet counts on its own)
    and sentences. A sentence is covered if it carries a citation itself, or if it
    belongs to a short paragraph (at most MAX_SHORT_PARAGRAPH_SENTENCES sentences)
    whose last sentence carries one. Heuristic: abbreviations such as "e.g." can
    split a sentence early.

    Example: "Leave is paid [1]. It lasts six weeks [1]." -> 2 of 2 covered;
    a six-sentence paragraph with one citation at its end -> 1 of 6 covered.
    """
    # Each line is a paragraph; lines without sentences (blank, lead-ins) are dropped.
    sentences_per_paragraph = [
        sentences
        for paragraph in answer.splitlines()
        if (sentences := _split_sentences(paragraph))
    ]
    all_sentences = list(chain.from_iterable(sentences_per_paragraph))

    covered = 0
    for sentences in sentences_per_paragraph:
        cited = [CITATION_PATTERN.search(s) is not None for s in sentences]
        if len(sentences) <= MAX_SHORT_PARAGRAPH_SENTENCES and cited[-1]:
            covered += len(sentences)
        else:
            covered += sum(cited)

    cited_sentences = [CITATION_PATTERN.search(s) is not None for s in all_sentences]
    all_at_end = (
        len(all_sentences) > MAX_SHORT_PARAGRAPH_SENTENCES
        and cited_sentences[-1]
        and not any(cited_sentences[:-1])
    )
    return CitationPlacement(len(all_sentences), covered, all_at_end)


@dataclass(frozen=True)
class RefusalRates:
    correct_refusal_rate: float | None  # refused / unanswerable questions
    false_refusal_rate: float | None  # refused / answerable questions


def refusal_rates(results: Iterable[tuple[bool, bool]]) -> RefusalRates:
    """Compute refusal rates from (answerable, refused) pairs, one per question.

    The refused verdict comes from the LLM judge; answerable comes from the
    dataset labels. A rate is None when the dataset has no question of that kind.
    Example: [(False, True), (False, False), (True, False), (True, True)] has two
    unanswerable questions, one of them refused -> correct refusal rate 1/2 = 0.5,
    and two answerable questions, one of them refused -> false refusal rate 1/2 = 0.5.
    """
    refused_unanswerable = unanswerable = refused_answerable = answerable = 0
    for is_answerable, refused in results:
        if is_answerable:
            answerable += 1
            refused_answerable += refused
        else:
            unanswerable += 1
            refused_unanswerable += refused
    return RefusalRates(
        correct_refusal_rate=refused_unanswerable / unanswerable
        if unanswerable
        else None,
        false_refusal_rate=refused_answerable / answerable if answerable else None,
    )
