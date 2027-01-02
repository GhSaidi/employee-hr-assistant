"""Smoke test: the locked packages work together, not just resolve.

A lock file only proves that version numbers fit; this test proves the libraries
the evaluations rely on can be imported. It caught Ragas 0.4.3 failing with
langchain-community 0.4.2.

Some libraries are imported by Ragas only at run time, inside a function: they're
listed here too, so a missing one fails these tests, not a paid run.
"""

import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "ragas",
        "ragas.llms",
        "ragas.metrics",
        "ragas.metrics.collections",
        "ragas.testset",
        "ragas.cache",
        "langchain_openai",
        "mlflow",
        "mlflow.openai",
        # Imported by Ragas' test-set generation only when it runs:
        "rapidfuzz.distance",  # entity-overlap links (OverlapScoreBuilder)
        "networkx",  # graph clusters (KnowledgeGraph.get_node_clusters)
        "sknetwork.clustering",  # the same clusters (Leiden)
    ],
)
def test_module_imports(module: str) -> None:
    importlib.import_module(module)


def test_ragas_metric_classes_import() -> None:
    from ragas.metrics import DiscreteMetric
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    assert all(
        callable(metric)
        for metric in (
            DiscreteMetric,
            AnswerCorrectness,
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    )
