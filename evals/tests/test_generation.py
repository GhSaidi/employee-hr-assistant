import os
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from fake_openai import FakeOpenAI
from ragas.dataset_schema import SingleTurnSample
from ragas.testset.graph import KnowledgeGraph, NodeType
from ragas.testset.synthesizers import (
    default_query_distribution,  # pyright: ignore[reportUnknownVariableType]  # returns BaseSynthesizer[Unknown]
    testset_schema,  # module import: pytest would collect Test* names
)

import hr_assistant_evals
from hr_assistant_evals import clients, generation, runs
from hr_assistant_evals.dataset import PageRef, QuestionType, load_dataset
from hr_assistant_evals.generation import Chunk
from hr_assistant_evals.settings import (
    EMBEDDING_MODEL,
    EVALS_API_KEY_VARIABLE,
    GENERATOR_MODEL,
    GENERATOR_REASONING_EFFORT,
    PILOT_SOURCES,
    PRICES,
)
from hr_assistant_evals.usage import PhaseUsage, UsageTracker

NO_USAGE = PhaseUsage(usage_by_model={}, requests=0, cost_usd=Decimal(0))
SINGLE_HOP = "single_hop_specific_query_synthesizer"
MULTI_HOP = "multi_hop_abstract_query_synthesizer"

HOLIDAYS = "holidays.pdf"
LEAVE = "leave.pdf"


def chunk(text: str, source: str = HOLIDAYS, page: int = 1, number: int = 1) -> Chunk:
    return Chunk(text, source, page, number)


# --- tiktoken -------------------------------------------------------------------


def test_tiktoken_cache_is_in_the_project() -> None:
    cache = hr_assistant_evals.TIKTOKEN_CACHE_DIR

    assert os.environ["TIKTOKEN_CACHE_DIR"] == str(cache)
    assert cache.parent == hr_assistant_evals.EVALS_DIR


def test_generate_loads_the_tokenizer_before_anything_is_paid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(EVALS_API_KEY_VARIABLE, "test-key-not-real")

    def download_fails() -> None:
        raise OSError("download failed")

    def must_not_run(*args: object, **kwargs: object) -> None:
        pytest.fail("nothing may start before the tokenizer is ready")

    monkeypatch.setattr(runs, "require_identity", lambda: None)  # no git user needed
    monkeypatch.setattr(runs, "prepare_tokenizer", download_fails)
    monkeypatch.setattr(runs, "read_index_chunks", must_not_run)
    monkeypatch.setattr(runs, "mlflow_server", must_not_run)
    monkeypatch.setattr(runs, "generator_llm", must_not_run)

    with pytest.raises(OSError, match="download failed"):
        runs.main(["generate", "--budget", "1"])


def test_generate_requires_a_budget() -> None:
    with pytest.raises(SystemExit):
        runs.main(["generate"])


def test_all_sources_and_source_exclude_each_other(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        runs.main(["generate", "--budget", "1", "--all-sources", "--source", LEAVE])

    assert "not allowed with argument --all-sources" in capsys.readouterr().err


def test_generation_sources() -> None:
    index = [chunk("x", LEAVE), chunk("y", HOLIDAYS), chunk("z", HOLIDAYS, 2)]

    # Every source in the index, not a list kept by hand.
    assert runs.generation_sources(index, None, all_sources=True) == [
        HOLIDAYS,
        LEAVE,
    ]
    assert runs.generation_sources(index, [LEAVE], all_sources=False) == [LEAVE]
    assert runs.generation_sources(index, None, all_sources=False) == list(
        PILOT_SOURCES
    )


def test_full_runs_are_named_full() -> None:
    now = datetime(2026, 12, 23, 9, 5, 7, tzinfo=UTC)

    assert runs.generation_names(True, False, now) == (
        "full-20261223T090507Z",
        "full-generate",
    )
    assert runs.generation_names(True, True, now)[1] == "full-graph-only"
    assert runs.generation_names(False, False, now) == (
        "pilot-20261223T090507Z",
        "pilot-generate",
    )


def test_all_sources_selects_every_pdf_in_the_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(EVALS_API_KEY_VARIABLE, "test-key-not-real")
    index = [chunk("x", LEAVE), chunk("y", HOLIDAYS), chunk("z", "other.pdf")]
    selected: list[str] = []

    class Stop(Exception):
        pass

    def select(chunks: list[Chunk], sources: list[str]) -> list[Chunk]:
        selected.extend(sources)
        return generation.select_chunks(chunks, sources)

    def stop() -> None:
        raise Stop  # the free steps are done; nothing paid starts

    monkeypatch.setattr(runs, "require_identity", lambda: None)  # no git user needed
    monkeypatch.setattr(runs, "prepare_tokenizer", lambda: None)
    monkeypatch.setattr(runs, "read_index_chunks", lambda: index)
    monkeypatch.setattr(runs, "select_chunks", select)
    monkeypatch.setattr(runs, "mlflow_server", stop)

    with pytest.raises(Stop):
        runs.main(["generate", "--budget", "1", "--all-sources"])

    assert selected == [HOLIDAYS, LEAVE, "other.pdf"]


# --- chunks ---------------------------------------------------------------------


def test_chunks_keep_the_app_labels() -> None:
    chunks = generation.chunks_from_index(
        ["text"], [{"source": HOLIDAYS, "page": 2, "chunk": 3}]
    )

    assert chunks == [Chunk("text", HOLIDAYS, 2, 3)]


def test_chunks_without_labels_are_refused() -> None:
    with pytest.raises(ValueError, match="without source"):
        generation.chunks_from_index(["text"], [{"source": HOLIDAYS, "page": 2}])


def test_repeated_last_chunk_of_a_page_is_skipped() -> None:
    first = chunk("a b c information; or,", number=1)
    repeated = chunk("information; or,", number=2)  # only the end of `first`
    next_page = chunk("information; or,", page=2, number=1)  # another page: kept

    selected = generation.select_chunks([next_page, repeated, first], [HOLIDAYS])

    assert selected == [first, next_page]


def test_repeated_chunk_is_found_whatever_the_whitespace() -> None:
    # The app joins words with single spaces today; the check mustn't depend on it.
    first = chunk("a b\ninformation;\t or,", number=1)
    repeated = chunk("information; or,", number=2)

    assert generation.select_chunks([first, repeated], [HOLIDAYS]) == [first]


def test_short_chunk_with_new_words_is_kept() -> None:
    first = chunk("a b c d", number=1)
    last = chunk("c d e", number=2)  # starts in the overlap, ends with a new word
    partial_word = chunk("d", number=3)  # "c d e" ends with "e", not " d"

    assert generation.select_chunks([first, last, partial_word], [HOLIDAYS]) == [
        first,
        last,
        partial_word,
    ]


def test_select_chunks_keeps_only_the_requested_sources() -> None:
    holidays, leave = chunk("x", HOLIDAYS), chunk("y", LEAVE)

    assert generation.select_chunks([holidays, leave], [LEAVE]) == [leave]


def test_unknown_source_is_refused() -> None:
    with pytest.raises(ValueError, match="typo.pdf"):
        generation.select_chunks([chunk("x")], [HOLIDAYS, "typo.pdf"])


def test_spread_order_covers_every_document_in_proportion() -> None:
    big = [chunk(f"h{n}", HOLIDAYS, page=n, number=1) for n in range(1, 7)]
    small = [chunk(f"l{n}", LEAVE, page=n, number=1) for n in range(1, 3)]

    order = generation.spread_order(small + big[::-1])  # input order doesn't matter

    # Each chunk at (rank + 0.5) / document size: h1 .08, h2 .25, l1 .25, h3 .42,
    # h4 .58, h5 .75, l2 .75, h6 .92 (ties by source name).
    assert [c.text for c in order] == ["h1", "h2", "l1", "h3", "h4", "h5", "l2", "h6"]
    assert generation.spread_order(order) == order  # deterministic


def test_spread_order_keeps_pages_and_chunks_in_order_within_a_document() -> None:
    chunks = [chunk("p2c1", page=2), chunk("p1c2", number=2), chunk("p1c1")]

    assert [c.text for c in generation.spread_order(chunks)] == [
        "p1c1",
        "p1c2",
        "p2c1",
    ]


def test_graph_is_built_in_spread_order(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ragas' single-hop generator takes one question per chunk in graph order and
    # stops when it has enough: in page order the first document would get them all.
    texts: list[str] = []

    def enrich(graph: KnowledgeGraph, *args: object) -> None:
        for node in graph.nodes:
            texts.append(str(node.get_property("page_content")))

    monkeypatch.setattr(generation, "enrich", enrich)
    chunks = [chunk(f"h{n}", HOLIDAYS, page=n) for n in (1, 2, 3)] + [
        chunk("l1", LEAVE)
    ]

    generation.run_generation(
        chunks,
        None,  # pyright: ignore[reportArgumentType]  # models unused: the paid steps are replaced
        None,  # pyright: ignore[reportArgumentType]
        UsageTracker(PRICES, budget_usd=Decimal("1")),
        size=1,
        graph_only=True,
    )

    # Positions h1 .17, h2 .5, l1 .5, h3 .83; page order would be h1, h2, h3, l1.
    assert texts == ["h1", "h2", "l1", "h3"]


def test_same_text_on_two_pages_is_refused() -> None:
    with pytest.raises(ValueError, match="one page"):
        generation.page_index([chunk("same", page=1), chunk("same", page=2)])


def test_real_graph_steps_build_offline() -> None:
    # Building Ragas' steps imports what they need (rapidfuzz was missing once and
    # only showed up in a paid run); building them sends nothing.
    fake = FakeOpenAI()
    usage = UsageTracker(PRICES, budget_usd=Decimal("1"))
    llm = clients.generator_llm(
        usage,
        use_cache=False,
        api_key="test-key-not-real",
        async_transport=fake.transport(),
    )
    embeddings = clients.generator_embeddings(
        usage, api_key="test-key-not-real", transport=fake.transport()
    )

    steps = generation.graph_transforms(llm, embeddings)

    assert isinstance(steps, list)
    assert len(steps) == 4  # summary, filter, 3 extractors in parallel, 2 link builders
    assert fake.requests == []


def test_knowledge_graph_has_one_chunk_node_per_chunk() -> None:
    graph = generation.knowledge_graph([chunk("x"), chunk("y", LEAVE, 4)])

    assert [node.type for node in graph.nodes] == [NodeType.CHUNK] * 2
    assert graph.nodes[1].properties == {  # pyright: ignore[reportUnknownMemberType]  # Ragas types it as a bare dict
        "page_content": "y",
        "document_metadata": {"source": LEAVE, "page": 4},
    }


# --- mapping questions back to pages --------------------------------------------

PAGES = {
    "holiday text": PageRef(source=HOLIDAYS, page=1),
    "leave text": PageRef(source=LEAVE, page=3),
}


def test_multi_hop_contexts_map_to_their_pages() -> None:
    contexts = ["<1-hop>\n\nholiday text", "<2-hop>\n\nleave text", "holiday text"]

    assert generation.relevant_pages(contexts, PAGES) == (
        PageRef(source=HOLIDAYS, page=1),
        PageRef(source=LEAVE, page=3),
    )


def test_unknown_context_is_refused() -> None:
    with pytest.raises(ValueError, match="not in the chunks"):
        generation.relevant_pages(["invented text"], PAGES)


def test_question_types_cover_ragas_default_synthesizers() -> None:
    llm = clients.generator_llm(
        UsageTracker(PRICES, budget_usd=Decimal("1")),
        use_cache=False,
        api_key="test-key-not-real",
        async_transport=FakeOpenAI().transport(),
    )

    # Ragas returns BaseSynthesizer without its type parameter; only .name is used.
    distribution = default_query_distribution(llm)  # pyright: ignore[reportUnknownVariableType]
    names = {synthesizer.name for synthesizer, _ in distribution}  # pyright: ignore[reportUnknownVariableType]

    assert names == set(generation.QUESTION_TYPES)


def generated(
    question: str | None, reference: str | None, contexts: list[str], synthesizer: str
) -> testset_schema.TestsetSample:
    return testset_schema.TestsetSample(
        eval_sample=SingleTurnSample(
            user_input=question, reference=reference, reference_contexts=contexts
        ),
        synthesizer_name=synthesizer,
    )


def generated_testset() -> testset_schema.Testset:
    return testset_schema.Testset(
        samples=[
            generated("How many holidays?", "Ten.", ["holiday text"], SINGLE_HOP),
            generated(
                "Leave and holidays?",
                "Both apply.",
                ["<1-hop>\n\nleave text", "<2-hop>\n\nholiday text"],
                MULTI_HOP,
            ),
            generated("Made up?", "No.", ["invented text"], SINGLE_HOP),
            generated("No answer?", None, ["holiday text"], SINGLE_HOP),
        ]
    )


def test_candidates_are_labelled_and_bad_samples_kept_aside() -> None:
    accepted, rejected = generation.candidates_from(generated_testset(), PAGES)

    assert [(s.id, s.question_type) for s in accepted] == [
        ("ragas-001", QuestionType.SINGLE_HOP),
        ("ragas-002", QuestionType.MULTI_HOP),
    ]
    assert accepted[1].relevant_pages == (PAGES["leave text"], PAGES["holiday text"])
    # Each candidate names the generator that wrote it (results split by generator).
    assert [s.generator for s in accepted] == [SINGLE_HOP, MULTI_HOP]
    # Writer, model and effort, so each sample names its origin without a lookup.
    assert {s.provenance for s in accepted} == {
        f"ragas/{GENERATOR_MODEL}@{GENERATOR_REASONING_EFFORT}"
    }
    assert [row["number"] for row in rejected] == [3, 4]
    assert "not in the chunks" in str(rejected[0]["error"])
    assert "reference_answer" in str(rejected[1]["error"])


def test_multi_hop_question_from_one_passage_is_single_hop() -> None:
    pages = {**PAGES, "more holiday text": PageRef(source=HOLIDAYS, page=1)}
    testset = testset_schema.Testset(
        samples=[
            # Only one passage (as Ragas returned for pilot question ragas-007).
            generated("One?", "Yes.", ["<1-hop>\n\nleave text"], MULTI_HOP),
            # The same passage twice is still one passage.
            generated(
                "Twice?",
                "Yes.",
                ["<1-hop>\n\nleave text", "<2-hop>\n\nleave text"],
                MULTI_HOP,
            ),
            # Two passages of the same page: multi-hop, though one page.
            generated(
                "Same page?",
                "Yes.",
                ["<1-hop>\n\nholiday text", "<2-hop>\n\nmore holiday text"],
                MULTI_HOP,
            ),
        ]
    )

    accepted, rejected = generation.candidates_from(testset, pages)

    assert rejected == []
    assert [s.question_type for s in accepted] == [
        QuestionType.SINGLE_HOP,
        QuestionType.SINGLE_HOP,
        QuestionType.MULTI_HOP,
    ]
    assert accepted[2].relevant_pages == (PageRef(source=HOLIDAYS, page=1),)


def test_relabelled_questions_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_graph(*args: object) -> None:
        pass

    def generate(*args: object) -> testset_schema.Testset:
        return testset_schema.Testset(
            samples=[
                generated("One?", "Yes.", ["<1-hop>\n\nleave text"], MULTI_HOP),
                generated("Holidays?", "Ten.", ["holiday text"], SINGLE_HOP),
            ]
        )

    monkeypatch.setattr(generation, "enrich", no_graph)
    monkeypatch.setattr(generation, "question_plan", fake_plan)
    monkeypatch.setattr(generation, "generate_testset", generate)
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))
    chunks = [chunk("holiday text"), chunk("leave text", LEAVE, 3)]

    result = generation.run_generation(chunks, None, None, tracker, size=2)  # pyright: ignore[reportArgumentType]  # models unused: the paid steps are replaced

    assert result.relabelled() == ["ragas-001"]
    assert result.accepted_by() == {MULTI_HOP: 1, SINGLE_HOP: 1}  # by generator
    assert runs.generator_lines(result)[-1] == (
        "  relabelled single-hop (multi-hop from one passage): 1 (ragas-001)"
    )
    assert runs.generator_summary(result)["relabelled_single_hop"] == ["ragas-001"]
    assert runs.generator_metrics(result)["questions.relabelled_single_hop"] == 1


def test_saved_candidates_load_as_a_dataset(tmp_path: Path) -> None:
    accepted, rejected = generation.candidates_from(generated_testset(), PAGES)
    result = generation.GenerationResult(
        graph=KnowledgeGraph(),
        generated=4,
        candidates=accepted,
        rejected=rejected,
        graph_usage=NO_USAGE,
        question_usage=NO_USAGE,
    )

    paths = runs.save_generation(result, tmp_path, "run")

    assert [path.name for path in paths] == ["run.jsonl", "run.rejected.jsonl"]
    assert load_dataset(paths[0]) == accepted
    with pytest.raises(FileExistsError):  # an earlier run is never overwritten
        runs.save_generation(result, tmp_path, "run")


# --- the run ----------------------------------------------------------------------

USAGE_BODY = {"usage": {"prompt_tokens": 1000, "completion_tokens": 100}}


def test_graph_and_questions_are_metered_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))

    def enrich(*args: object) -> None:
        tracker.record(GENERATOR_MODEL, USAGE_BODY)
        tracker.record(GENERATOR_MODEL, USAGE_BODY)

    def generate(*args: object) -> testset_schema.Testset:
        tracker.record(GENERATOR_MODEL, USAGE_BODY)
        return generated_testset()

    monkeypatch.setattr(generation, "enrich", enrich)
    monkeypatch.setattr(generation, "question_plan", fake_plan)
    monkeypatch.setattr(generation, "generate_testset", generate)
    chunks = [chunk("holiday text"), chunk("leave text", LEAVE, 3)]

    result = generation.run_generation(chunks, None, None, tracker, size=4)  # pyright: ignore[reportArgumentType]  # models unused: the paid steps are replaced

    # gpt-6.1-terra: 1000 x $1.00 + 100 x $5.00 per 1M = $0.0015 per call
    assert result.graph_usage.requests == 2
    assert result.graph_usage.cost_usd == Decimal("0.003")
    assert result.question_usage is not None
    assert result.question_usage.requests == 1
    assert result.question_usage.cost_usd == Decimal("0.0015")
    assert (result.generated, len(result.candidates)) == (4, 2)
    assert runs.generation_report(result, len(chunks))[:2] == [
        "knowledge graph: 2 chunks, 2 requests, $0.003, $0.0015 per chunk",
        f"  {GENERATOR_MODEL}: 2000 input (0 cached, 0 written to cache), "
        "200 output tokens (0 reasoning, in 0 of 2 responses)",
    ]


def fake_plan(*args: object) -> list[tuple[SimpleNamespace, float]]:
    """Stands in for Ragas' plan: two generators sharing the questions equally."""
    return [
        (SimpleNamespace(name=SINGLE_HOP), 0.5),
        (SimpleNamespace(name=MULTI_HOP), 0.5),
    ]


def test_ragas_plan_rounds_up_per_generator() -> None:
    three = [(SimpleNamespace(name=n), 1 / 3) for n in ("a", "b", "c")]

    # ceil(10 / 3) = 4 each: Ragas plans 12 questions when 10 are requested.
    assert generation.planned_counts(three, 10) == {"a": 4, "b": 4, "c": 4}  # pyright: ignore[reportArgumentType]  # stand-ins with only .name


def test_questions_are_counted_per_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_graph(*args: object) -> None:
        pass

    def generate(*args: object) -> testset_schema.Testset:
        return generated_testset()

    monkeypatch.setattr(generation, "enrich", no_graph)
    monkeypatch.setattr(generation, "question_plan", fake_plan)
    monkeypatch.setattr(generation, "generate_testset", generate)
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))
    chunks = [chunk("holiday text"), chunk("leave text", LEAVE, 3)]

    result = generation.run_generation(chunks, None, None, tracker, size=4)  # pyright: ignore[reportArgumentType]  # models unused: the paid steps are replaced

    # generated_testset(): 3 single-hop samples (2 rejected) and 1 multi-hop (accepted)
    assert result.planned == {SINGLE_HOP: 2, MULTI_HOP: 2}
    assert result.generated_by() == {SINGLE_HOP: 3, MULTI_HOP: 1}
    assert result.accepted_by() == {SINGLE_HOP: 1, MULTI_HOP: 1}
    assert result.generator_of["ragas-002"] == MULTI_HOP
    assert runs.generator_lines(result) == [
        "questions by generator: 4 requested, Ragas planned 4 (rounded up per "
        "generator), 4 generated",
        f"  {MULTI_HOP}: planned 2, generated 1, accepted 1",
        f"  {SINGLE_HOP}: planned 2, generated 3, accepted 1",
    ]
    metrics = runs.generator_metrics(result)
    assert metrics[f"questions.{MULTI_HOP}.generated"] == 1
    assert metrics["questions.planned"] == 4


def test_graph_only_stops_before_the_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))

    def enrich(*args: object) -> None:
        tracker.record(EMBEDDING_MODEL, {"usage": {"prompt_tokens": 50}})

    def must_not_run(*args: object) -> None:
        pytest.fail("--graph-only must not generate questions")

    monkeypatch.setattr(generation, "enrich", enrich)
    monkeypatch.setattr(generation, "generate_testset", must_not_run)
    chunks = [chunk("holiday text")]

    result = generation.run_generation(chunks, None, None, tracker, 4, graph_only=True)  # pyright: ignore[reportArgumentType]  # models unused: the paid steps are replaced

    assert result.question_usage is None
    assert (result.generated, result.candidates, result.rejected) == (0, [], [])
    # A cache-hit check reads this: the graph phase used only the embeddings.
    assert set(result.graph_usage.usage_by_model) == {EMBEDDING_MODEL}
    assert runs.generation_report(result, len(chunks))[-1] == (
        "questions: skipped (--graph-only)"
    )


def test_phase_metrics_show_tokens_per_model() -> None:
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))
    start = tracker.snapshot()
    tracker.record(GENERATOR_MODEL, USAGE_BODY)

    metrics = runs.phase_metrics("graph", tracker.since(start), count=2)

    assert metrics == {
        "graph.requests": 1,
        "graph.cost_usd": 0.0015,
        "graph.cost_per_item_usd": 0.00075,
        f"graph.{GENERATOR_MODEL}.input_tokens": 1000,
        f"graph.{GENERATOR_MODEL}.cached_input_tokens": 0,
        f"graph.{GENERATOR_MODEL}.cache_write_tokens": 0,
        f"graph.{GENERATOR_MODEL}.output_tokens": 100,
        f"graph.{GENERATOR_MODEL}.reasoning_tokens": 0,
        f"graph.{GENERATOR_MODEL}.responses": 1,
        f"graph.{GENERATOR_MODEL}.responses_with_reasoning": 0,
    }


def test_ambiguous_chunks_stop_the_run_before_anything_is_paid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def must_not_run(*args: object) -> None:
        pytest.fail("the graph must not be built from ambiguous chunks")

    monkeypatch.setattr(generation, "enrich", must_not_run)
    chunks = [chunk("same", page=1), chunk("same", page=2)]

    with pytest.raises(ValueError, match="one page"):
        generation.run_generation(
            chunks,
            None,  # pyright: ignore[reportArgumentType]  # never reached
            None,  # pyright: ignore[reportArgumentType]  # never reached
            UsageTracker(PRICES, budget_usd=Decimal("1")),
            size=1,
        )
