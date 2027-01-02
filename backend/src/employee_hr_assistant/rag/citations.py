"""Turn the model's passage citations into the citations shown to users.

The model cites the retrieved passages by their position ([1] = best match).
For display, sources are numbered by first appearance in the answer instead,
and only cited sources are listed. Evaluations use the raw answer, not this.
"""

import re
from collections.abc import Sequence

import chromadb

# A citation group such as "[2]", "[2, 4]" or "[ 2 ]", with the whitespace before it.
# Group 1: that whitespace; group 2: the numbers. Public so evaluations recognize
# citations exactly as the display does.
CITATION_PATTERN = re.compile(r"(\s*)\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]")
# The same rendered group repeated right after itself, e.g. "[1][1]" or "[1] [1]".
_REPEATED_GROUP = re.compile(r"(\[\d+(?:, \d+)*\])(?:\s*\1)+")


def renumber_citations(
    answer: str,
    sources: Sequence[chromadb.Metadata],
) -> tuple[str, list[chromadb.Metadata]]:
    """Renumber citations by first appearance and keep only cited sources.

    Returns the display text and the cited sources in display order. Citations
    to passages that don't exist (e.g. [7] with 4 passages) are removed. An
    answer without valid citations gets no sources.

    Known limitations: every bracketed number counts as a citation, so a number
    that isn't one (e.g. a year written "[2024]") is removed or renumbered too.
    Ranges such as "[1-3]" are not recognized and stay unchanged.
    """
    display_numbers: dict[int, int] = {}  # passage number -> display number

    def replace(match: re.Match[str]) -> str:
        leading_space, group = match.group(1), match.group(2)
        numbers: list[int] = []
        for passage_number in (int(part) for part in group.split(",")):
            if not 1 <= passage_number <= len(sources):
                continue  # supports nothing, so it isn't shown
            display_number = display_numbers.setdefault(
                passage_number, len(display_numbers) + 1
            )
            if display_number not in numbers:
                numbers.append(display_number)
        if not numbers:
            # Keep the space if another citation follows: "claim [0][1]" -> "claim [1]".
            followed_by_citation = match.string.startswith("[", match.end())
            return leading_space if followed_by_citation else ""
        return f"{leading_space}[{', '.join(str(number) for number in numbers)}]"

    text = CITATION_PATTERN.sub(replace, answer)
    text = _REPEATED_GROUP.sub(r"\1", text)
    cited_sources = [sources[passage_number - 1] for passage_number in display_numbers]
    return text, cited_sources
