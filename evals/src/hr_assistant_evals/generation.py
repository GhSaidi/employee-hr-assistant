"""Candidate questions from the app's own chunks, generated with Ragas.

Steps, in this order:
1. Load tiktoken's encoding (prepare_tokenizer), before any paid request.
2. Read the chunks from the app's Chroma index (free: nothing is embedded).
3. Build a knowledge graph from them, in spread order (spread_order): a summary,
   themes and entities per chunk (3 generator calls), plus an embedding of each
   summary.
4. Generate questions with reference answers from the graph.
5. Map each question back to the pages it came from, for the dataset's labels,
   and label a multi-hop question built from one passage as single-hop.

The graph phase and the question phase are metered separately (UsageTracker.since),
so a pilot gives the cost per chunk and the cost per question.
"""

import re
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from employee_hr_assistant.rag import direct
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings.base import BaseRagasEmbeddings
from ragas.llms.base import BaseRagasLLM
from ragas.run_config import RunConfig
from ragas.testset import TestsetGenerator
from ragas.testset.graph import KnowledgeGraph, Node, NodeType
from ragas.testset.synthesizers import (
    default_query_distribution,  # pyright: ignore[reportUnknownVariableType]  # returns BaseSynthesizer[Unknown]
)
from ragas.testset.synthesizers.base import BaseSynthesizer
from ragas.testset.synthesizers.multi_hop.abstract import (
    MultiHopAbstractQuerySynthesizer,
)
from ragas.testset.synthesizers.multi_hop.specific import (
    MultiHopSpecificQuerySynthesizer,
)
from ragas.testset.synthesizers.single_hop.specific import (
    SingleHopSpecificQuerySynthesizer,
)
from ragas.testset.synthesizers.testset_schema import Testset
from ragas.testset.synthesizers.utils import calculate_split_values
from ragas.testset.transforms import (
    Transforms,
    apply_transforms,
    default_transforms_for_prechunked,
)
from ragas.tokenizers import get_default_tokenizer

from .clients import ragas_run_config
from .dataset import EvalSample, PageRef, QuestionType
from .settings import GENERATOR_MODEL, GENERATOR_REASONING_EFFORT
from .usage import PhaseUsage, UsageTracker

# Who wrote a question, plus the model and its reasoning effort: each sample names
# its own origin, without a lookup in MLflow. Model and effort are the ones
# generator_llm() is built with.
WRITER = "ragas"
PROVENANCE = f"{WRITER}/{GENERATOR_MODEL}@{GENERATOR_REASONING_EFFORT}"

# Ragas' synthesizers, by the name it records on each sample.
QUESTION_TYPES: Mapping[str, QuestionType] = {
    SingleHopSpecificQuerySynthesizer.name: QuestionType.SINGLE_HOP,
    MultiHopAbstractQuerySynthesizer.name: QuestionType.MULTI_HOP,
    MultiHopSpecificQuerySynthesizer.name: QuestionType.MULTI_HOP,
}

# Multi-hop reference contexts start with "<1-hop>\n\n", "<2-hop>\n\n", ...
HOP_PREFIX = re.compile(r"<\d+-hop>\n\n")


def prepare_tokenizer() -> None:
    """Load the encoding Ragas counts tokens with; download it if it isn't cached.

    Call this before any paid request. Ragas would otherwise load it in the middle
    of building the graph, after some summaries are already paid for, and a failed
    download there would waste that money. tiktoken checks the file against a
    SHA-256 pinned in its code; the cache folder is set in __init__.py.
    """
    get_default_tokenizer()


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    page: int
    number: int  # position on its page, from 1


def chunks_from_index(
    documents: Sequence[str], metadatas: Sequence[Mapping[str, object]]
) -> list[Chunk]:
    """Chunks with the labels the app stores (source, page, chunk)."""
    if len(documents) != len(metadatas):
        raise ValueError("The index returned different numbers of texts and labels.")
    chunks: list[Chunk] = []
    for text, metadata in zip(documents, metadatas, strict=True):
        source, page, number = (
            metadata.get(key) for key in ("source", "page", "chunk")
        )
        if not (
            isinstance(source, str)
            and isinstance(page, int)
            and isinstance(number, int)
        ):
            raise ValueError(f"Index chunk without source, page or chunk: {metadata!r}")
        chunks.append(Chunk(text, source, page, number))
    return chunks


def read_index_chunks() -> list[Chunk]:
    """Every chunk of the app's index, read without embedding anything."""
    result = direct.get_indexed_collection().get(include=["documents", "metadatas"])
    documents, metadatas = result["documents"], result["metadatas"]
    if documents is None or metadatas is None:
        raise RuntimeError("The index returned no texts or labels.")
    return chunks_from_index(documents, metadatas)


def repeats_previous(chunk: Chunk, previous: Chunk | None) -> bool:
    """True if `chunk` only repeats the end of the chunk before it on its page.

    The app's chunks overlap; when a page ends inside the overlap, its last chunk
    holds nothing new (e.g. just "information; or,"). Compares words, not strings,
    so it doesn't depend on the whitespace the app puts between them (single spaces
    today, checked 2026-12-06).
    """
    if previous is None or (previous.source, previous.page) != (
        chunk.source,
        chunk.page,
    ):
        return False
    words = chunk.text.split()
    return (
        previous.number == chunk.number - 1
        and bool(words)
        and previous.text.split()[-len(words) :] == words
    )


def select_chunks(chunks: Sequence[Chunk], sources: Collection[str]) -> list[Chunk]:
    """The chunks of `sources`, in page order, without repeated ones.

    Fails if a requested source has no chunks (a typo would otherwise silently
    shrink the graph).
    """
    missing = set(sources) - {chunk.source for chunk in chunks}
    if missing:
        raise ValueError(f"No chunks in the index for: {', '.join(sorted(missing))}")
    selected: list[Chunk] = []
    previous: Chunk | None = None
    for chunk in sorted(chunks, key=lambda c: (c.source, c.page, c.number)):
        if chunk.source in sources and not repeats_previous(chunk, previous):
            selected.append(chunk)
        previous = chunk
    return selected


def spread_order(chunks: Sequence[Chunk]) -> list[Chunk]:
    """The chunks interleaved so that every first part of the list covers each
    document in proportion to its size, spread across its pages.

    Ragas' single-hop generator takes one question per chunk in graph order and
    stops once it has enough (ragas 0.4.3, single_hop/specific.py), and builds its
    personas from the first chunks (persona.py). In page order, the first
    documents would get every single-hop question. Each chunk is placed at its
    relative position in its own document ((rank + 0.5) / chunks in the document),
    so the order is deterministic: the same chunks always give the same order.
    """
    by_source: dict[str, list[Chunk]] = {}
    for chunk in sorted(chunks, key=lambda c: (c.source, c.page, c.number)):
        by_source.setdefault(chunk.source, []).append(chunk)
    positioned = [
        ((rank + 0.5) / len(document), source, chunk)
        for source, document in by_source.items()
        for rank, chunk in enumerate(document)
    ]
    positioned.sort(key=lambda item: (item[0], item[1]))
    return [chunk for _, _, chunk in positioned]


def page_index(chunks: Sequence[Chunk]) -> dict[str, PageRef]:
    """Each chunk text's page. Fails if one text appears on two pages (ambiguous)."""
    pages: dict[str, PageRef] = {}
    for chunk in chunks:
        page = PageRef(source=chunk.source, page=chunk.page)
        if pages.setdefault(chunk.text, page) != page:
            raise ValueError(
                f"The same chunk text is on {pages[chunk.text]} and {page}; "
                "questions built from it can't be labelled with one page."
            )
    return pages


def knowledge_graph(chunks: Sequence[Chunk]) -> KnowledgeGraph:
    return KnowledgeGraph(
        nodes=[
            Node(
                type=NodeType.CHUNK,
                properties={
                    "page_content": chunk.text,
                    "document_metadata": {"source": chunk.source, "page": chunk.page},
                },
            )
            for chunk in chunks
        ]
    )


def graph_transforms(llm: BaseRagasLLM, embeddings: BaseRagasEmbeddings) -> Transforms:
    """Ragas' steps for pre-chunked text. Building them is free and offline.

    Some steps import libraries only when they're built (e.g. rapidfuzz, which Ragas
    0.4.3 lists only as an optional extra), so a test builds them for real.
    """
    return default_transforms_for_prechunked(llm, embeddings)


def enrich(
    graph: KnowledgeGraph,
    llm: BaseRagasLLM,
    embeddings: BaseRagasEmbeddings,
    run_config: RunConfig,
) -> None:
    """Add summaries, themes, entities and the links between chunks (in place)."""
    apply_transforms(graph, graph_transforms(llm, embeddings), run_config)


# Question generators with their share of the questions (Ragas' QueryDistribution,
# typed here: Ragas leaves BaseSynthesizer's type parameter open).
type GeneratorPlan = list[tuple[BaseSynthesizer[Any], float]]


def question_plan(graph: KnowledgeGraph, llm: BaseRagasLLM) -> GeneratorPlan:
    """Ragas' default question generators that can work on this graph (free, local).

    Computed here and handed to Ragas, so the reported plan is the one it uses.
    """
    return cast(GeneratorPlan, default_query_distribution(llm, graph))


def planned_counts(plan: GeneratorPlan, size: int) -> dict[str, int]:
    """Questions Ragas will ask each generator for: ceil(size x share) each.

    Rounding up means the plan can exceed `size` (3 generators, size 10: 4+4+4).
    """
    splits, _ = calculate_split_values([share for _, share in plan], size)
    return {
        generator.name: count
        for (generator, _), count in zip(plan, splits, strict=True)
    }


def generate_testset(
    graph: KnowledgeGraph,
    llm: BaseRagasLLM,
    embeddings: BaseRagasEmbeddings,
    plan: GeneratorPlan,
    size: int,
    run_config: RunConfig,
) -> Testset:
    generator = TestsetGenerator(
        llm=llm, embedding_model=embeddings, knowledge_graph=graph
    )
    # Ragas types query_distribution with an unparameterized generic
    # (BaseSynthesizer[Unknown]); the result is checked just below.
    testset = generator.generate(  # pyright: ignore[reportUnknownMemberType]
        testset_size=size, query_distribution=list(plan), run_config=run_config
    )
    if not isinstance(testset, Testset):
        raise TypeError(f"Unexpected Ragas result: {type(testset).__name__}")
    return testset


def segment_text(context: str) -> str:
    """A reference context without its "<N-hop>" prefix: the chunk's own text."""
    prefix = HOP_PREFIX.match(context)
    return context[prefix.end() :] if prefix else context


def question_type_of(synthesizer: str, contexts: Sequence[str]) -> QuestionType:
    """The question's type: its generator's, except for a multi-hop question built
    from a single passage, which is single-hop.

    Ragas' multi-hop generators can return such questions (seen in the pilot:
    only a "<1-hop>" context). Passages are counted, not pages: a question that
    needs two chunks of the same page is still multi-hop. The generator stays
    recorded per sample (GenerationResult.generator_of).
    """
    question_type = QUESTION_TYPES.get(synthesizer)
    if question_type is None:
        raise ValueError(f"Unknown synthesizer {synthesizer!r}")
    if (
        question_type is QuestionType.MULTI_HOP
        and len(set(map(segment_text, contexts))) < 2
    ):
        return QuestionType.SINGLE_HOP
    return question_type


def relevant_pages(
    contexts: Sequence[str], pages: Mapping[str, PageRef]
) -> tuple[PageRef, ...]:
    """The pages of a question's reference contexts, in order, without repeats."""
    found: list[PageRef] = []
    for text in map(segment_text, contexts):
        page = pages.get(text)
        if page is None:
            raise ValueError(f"Reference context not in the chunks: {text[:80]!r}")
        if page not in found:
            found.append(page)
    return tuple(found)


def sample_id(number: int) -> str:
    """The dataset id of the number-th generated sample (from 1): ragas-001, ..."""
    return f"{WRITER}-{number:03d}"


def candidate(
    number: int,
    sample: SingleTurnSample,
    synthesizer: str,
    pages: Mapping[str, PageRef],
) -> EvalSample:
    """One generated question as a dataset sample; ValueError if it can't be one."""
    contexts = sample.reference_contexts or []
    return EvalSample(
        id=sample_id(number),
        question=sample.user_input or "",
        question_type=question_type_of(synthesizer, contexts),
        reference_answer=sample.reference,
        relevant_pages=relevant_pages(contexts, pages),
        provenance=PROVENANCE,
        generator=synthesizer,
    )


def candidates_from(
    testset: Testset, pages: Mapping[str, PageRef]
) -> tuple[list[EvalSample], list[dict[str, object]]]:
    """Valid samples, and the rejected ones with the reason (kept: they were paid for)."""
    accepted: list[EvalSample] = []
    rejected: list[dict[str, object]] = []
    for number, generated in enumerate(testset.samples, start=1):
        sample = generated.eval_sample
        try:
            if not isinstance(sample, SingleTurnSample):
                raise ValueError(f"Not a single-turn sample: {type(sample).__name__}")
            accepted.append(
                candidate(number, sample, generated.synthesizer_name, pages)
            )
        except ValueError as error:  # pydantic's ValidationError is a ValueError
            rejected.append(
                {
                    "number": number,
                    "synthesizer": generated.synthesizer_name,
                    "sample": sample.model_dump(mode="json"),
                    "error": str(error),
                }
            )
    return accepted, rejected


@dataclass(frozen=True)
class GenerationResult:
    graph: KnowledgeGraph
    generated: int  # samples Ragas returned, accepted or not
    candidates: list[EvalSample]
    rejected: list[dict[str, object]]
    graph_usage: PhaseUsage
    question_usage: PhaseUsage | None  # None: questions skipped (graph only)
    requested: int = 0  # questions asked for (testset size)
    # Questions Ragas planned per generator, and which generator made each sample (by
    # dataset id). Empty when the questions were skipped.
    planned: Mapping[str, int] = field(default_factory=dict[str, int])
    generator_of: Mapping[str, str] = field(default_factory=dict[str, str])

    def generated_by(self) -> dict[str, int]:
        """Samples Ragas returned per generator, accepted or not."""
        return dict(Counter(self.generator_of.values()))

    def accepted_by(self) -> dict[str, int]:
        return dict(Counter(self.generator_of[c.id] for c in self.candidates))

    def relabelled(self) -> list[str]:
        """Ids of accepted candidates whose type differs from their generator's
        (multi-hop questions built from one passage, see question_type_of)."""
        return [
            c.id
            for c in self.candidates
            if QUESTION_TYPES.get(self.generator_of[c.id]) != c.question_type
        ]


def run_generation(
    chunks: Sequence[Chunk],
    llm: BaseRagasLLM,
    embeddings: BaseRagasEmbeddings,
    tracker: UsageTracker,
    size: int,
    graph_only: bool = False,
) -> GenerationResult:
    """Graph, then questions; each phase metered on its own.

    graph_only stops after the graph. Run again on the same chunks, it shows whether
    Ragas' cache serves the graph's generator calls: the graph phase should then
    have no generator usage, only the summary embeddings (not cached).
    """
    pages = page_index(chunks)  # before paying: fails if the labels would be ambiguous
    graph = knowledge_graph(spread_order(chunks))

    start = tracker.snapshot()
    enrich(graph, llm, embeddings, ragas_run_config())
    graph_usage = tracker.since(start)
    if graph_only:
        return GenerationResult(graph, 0, [], [], graph_usage, None)

    plan = question_plan(graph, llm)
    start = tracker.snapshot()
    testset = generate_testset(graph, llm, embeddings, plan, size, ragas_run_config())
    question_usage = tracker.since(start)

    candidates, rejected = candidates_from(testset, pages)
    return GenerationResult(
        graph,
        len(testset.samples),
        candidates,
        rejected,
        graph_usage,
        question_usage,
        requested=size,
        planned=planned_counts(plan, size),
        generator_of={
            sample_id(number): sample.synthesizer_name
            for number, sample in enumerate(testset.samples, start=1)
        },
    )
