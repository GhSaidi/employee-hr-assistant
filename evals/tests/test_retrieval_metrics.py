import math

import pytest

from hr_assistant_evals.dataset import PageRef
from hr_assistant_evals.metrics import retrieval

A = PageRef(source="handbook.pdf", page=1)
B = PageRef(source="handbook.pdf", page=2)
C = PageRef(source="leave.pdf", page=7)
X = PageRef(source="holidays.pdf", page=1)  # never relevant below

# Ranked pages of retrieved chunks: X, A, X, A (repeat), C.
RETRIEVED = [X, A, X, A, C]
RELEVANT = {A, C}


def test_hit_rate() -> None:
    assert retrieval.hit_rate_at_k(RETRIEVED, RELEVANT, 1) == 0.0
    assert retrieval.hit_rate_at_k(RETRIEVED, RELEVANT, 2) == 1.0


def test_recall_counts_each_relevant_page_once() -> None:
    assert retrieval.recall_at_k(RETRIEVED, RELEVANT, 4) == 0.5  # A twice, C missing
    assert retrieval.recall_at_k(RETRIEVED, RELEVANT, 5) == 1.0


def test_precision_counts_chunks() -> None:
    assert retrieval.precision_at_k(RETRIEVED, RELEVANT, 4) == 0.5  # A, A of 4 chunks
    assert retrieval.precision_at_k(RETRIEVED, RELEVANT, 5) == 0.6


def test_precision_divides_by_k_even_with_fewer_results() -> None:
    assert retrieval.precision_at_k([A], RELEVANT, 4) == 0.25


def test_reciprocal_rank() -> None:
    assert retrieval.reciprocal_rank(RETRIEVED, RELEVANT, 5) == 0.5
    assert retrieval.reciprocal_rank(RETRIEVED, RELEVANT, 1) == 0.0


def test_ndcg_ignores_repeated_pages() -> None:
    # Relevant pages first appear at ranks 2 (A) and 5 (C); ideal: ranks 1 and 2.
    expected = (1 / math.log2(3) + 1 / math.log2(6)) / (1 + 1 / math.log2(3))

    assert retrieval.ndcg_at_k(RETRIEVED, RELEVANT, 5) == pytest.approx(expected)


def test_perfect_ranking_scores_one() -> None:
    ranked = [A, C, X]

    assert retrieval.ndcg_at_k(ranked, RELEVANT, 3) == pytest.approx(1.0)
    assert retrieval.recall_at_k(ranked, RELEVANT, 2) == 1.0
    assert retrieval.reciprocal_rank(ranked, RELEVANT, 3) == 1.0


def test_ndcg_ideal_is_capped_at_k() -> None:
    # Three relevant pages but k = 1: a relevant first hit is already ideal.
    assert retrieval.ndcg_at_k([B], {A, B, C}, 1) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "metric",
    [
        retrieval.hit_rate_at_k,
        retrieval.recall_at_k,
        retrieval.precision_at_k,
        retrieval.reciprocal_rank,
        retrieval.ndcg_at_k,
    ],
)
def test_metrics_reject_missing_labels_and_bad_k(metric: object) -> None:
    assert callable(metric)
    with pytest.raises(ValueError):
        metric(RETRIEVED, set(), 3)
    with pytest.raises(ValueError):
        metric(RETRIEVED, RELEVANT, 0)
