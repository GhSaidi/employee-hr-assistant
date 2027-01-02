"""Deterministic retrieval metrics on page-level labels.

`retrieved` is the ranked list of pages of the retrieved chunks, best first.
Several chunks can come from the same page, so a page can appear more than once:
- Precision@K counts chunks (share of the top K chunks that come from a relevant page).
- Recall@K, Hit@K, MRR and nDCG@K count each relevant page once, at its best rank,
  so repeated chunks of one page can't inflate them.

Examples below use retrieved = [X, A, X, A, C] and relevant = {A, C}.
"""

import math
from collections.abc import Sequence, Set

from ..dataset import PageRef


def _check(relevant: Set[PageRef], k: int) -> None:
    if not relevant:
        raise ValueError("retrieval metrics need at least one relevant page")
    if k < 1:
        raise ValueError("k must be at least 1")


def _first_relevant_ranks(
    retrieved: Sequence[PageRef], relevant: Set[PageRef], k: int
) -> list[int]:
    """Return the rank of each relevant page's first appearance in the top k.

    Ranks start at 1 for the best match. Later chunks from an already counted
    page are skipped, so each relevant page appears at most once. The result is
    in rank order, e.g. [2, 5] for retrieved [X, A, X, A, C] and relevant {A, C}.
    Recall, hit rate, reciprocal rank and nDCG build on it.
    """
    ranks: list[int] = []
    seen: set[PageRef] = set()
    for rank, page in enumerate(retrieved[:k], start=1):
        if page in relevant and page not in seen:
            seen.add(page)
            ranks.append(rank)
    return ranks


def hit_rate_at_k(
    retrieved: Sequence[PageRef], relevant: Set[PageRef], k: int
) -> float:
    """Whether any relevant page is in the top k: 1.0 if yes, 0.0 if not.

    Averaged over all questions, it is the share of questions for which the
    search found at least something useful.
    Example: k=1 -> 0.0 (only X); k=2 -> 1.0 (A at rank 2).
    """
    _check(relevant, k)
    return 1.0 if _first_relevant_ranks(retrieved, relevant, k) else 0.0


def recall_at_k(retrieved: Sequence[PageRef], relevant: Set[PageRef], k: int) -> float:
    """Share of the relevant pages that appear in the top k.

    Formula: relevant pages found in the top k / all relevant pages.
    Shows whether everything needed was found, which matters most for
    questions that need several pages.
    Example: k=4 -> 0.5 (A found, C not yet); k=5 -> 1.0 (A and C).
    """
    _check(relevant, k)
    return len(_first_relevant_ranks(retrieved, relevant, k)) / len(relevant)


def precision_at_k(
    retrieved: Sequence[PageRef], relevant: Set[PageRef], k: int
) -> float:
    """Share of the top k chunks that come from a relevant page.

    Formula: chunks from relevant pages among the top k / k. Counts chunks,
    not pages, because it measures how much of the context handed to the
    model is useful. It divides by k even if fewer chunks came back.
    Example: k=4 -> 0.5 (A, A out of 4); k=5 -> 0.6 (A, A, C out of 5).
    """
    _check(relevant, k)
    return sum(page in relevant for page in retrieved[:k]) / k


def reciprocal_rank(
    retrieved: Sequence[PageRef], relevant: Set[PageRef], k: int
) -> float:
    """1 / rank of the first relevant chunk in the top k, or 0.0 if there is none.

    Rewards finding a relevant page early. MRR (mean reciprocal rank) is its
    average over all questions.
    Example: k=5 -> 0.5 (first relevant at rank 2); k=1 -> 0.0.
    """
    _check(relevant, k)
    ranks = _first_relevant_ranks(retrieved, relevant, k)
    return 1 / ranks[0] if ranks else 0.0


def ndcg_at_k(retrieved: Sequence[PageRef], relevant: Set[PageRef], k: int) -> float:
    """Quality of the ranking in the top k, from 0.0 to 1.0 (perfect order).

    Formula: DCG / ideal DCG. DCG adds 1 / log2(rank + 1) for the first rank of
    each relevant page; the ideal DCG puts min(|relevant|, k) relevant pages at
    ranks 1, 2, ... Relevance is binary (relevant or not).
    Example: k=5 -> (1/log2(3) + 1/log2(6)) / (1 + 1/log2(3)) = 0.62
    (A at rank 2 and C at rank 5, instead of ranks 1 and 2).
    """
    _check(relevant, k)
    ranks = _first_relevant_ranks(retrieved, relevant, k)
    dcg = sum(1 / math.log2(rank + 1) for rank in ranks)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal
