import asyncio
import dataclasses
import json
from decimal import Decimal

import httpx2 as httpx  # the HTTP library openai 3.x is built on
import pytest
from openai import OpenAI

from hr_assistant_evals.settings import PRICES as REAL_PRICES
from hr_assistant_evals.settings import Price
from hr_assistant_evals.usage import (
    BudgetExceededError,
    Usage,
    UsageTracker,
    cost_usd,
    find_cause,
    labelled,
    parse_usage,
)

SOL = Price(
    input=Decimal("2.00"), cached_input=Decimal("0.10"), output=Decimal("10.00")
)
PRICES = {"judge-model": SOL}


def test_parse_usage_of_chat_completions() -> None:
    body = {
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 40},
            "completion_tokens_details": {"reasoning_tokens": 12},
        }
    }

    # Reasoning tokens are part of the 20 output tokens, counted again on their own.
    assert parse_usage(body) == Usage(
        100, 40, 20, reasoning_tokens=12, responses=1, responses_with_reasoning=1
    )


def test_parse_usage_of_responses_api() -> None:
    body = {
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "input_tokens_details": {"cached_tokens": 2},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
    }

    # A response without reasoning counts as a response, not as one that reasoned.
    assert parse_usage(body) == Usage(10, 2, 5, responses=1)


def test_parse_usage_of_embeddings_and_missing_usage() -> None:
    assert parse_usage({"usage": {"prompt_tokens": 8, "total_tokens": 8}}) == Usage(
        8, 0, 0, responses=1
    )
    assert parse_usage({}) == Usage()  # no usage reported: not counted as a response


def test_cost_prices_cached_input_separately() -> None:
    # 0.5M uncached * $2 + 0.5M cached * $0.10 + 0.1M output * $10 = $2.05
    usage = Usage(1_000_000, 500_000, 100_000)

    assert cost_usd(usage, SOL) == Decimal("2.05")


def test_cost_is_exact_without_float_noise() -> None:
    # As floats, 3 tokens at $0.05 per 1M give 1.5000000000000002e-07.
    price = Price(input=Decimal("0.05"), cached_input=Decimal("0"), output=Decimal("0"))

    assert cost_usd(Usage(3, 0, 0), price) == Decimal("0.00000015")


def test_tracker_adds_up_usage_per_model() -> None:
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))

    tracker.record("judge-model", {"usage": {"prompt_tokens": 1000}})
    tracker.record(
        "judge-model",
        {
            "usage": {
                "completion_tokens": 100,
                "completion_tokens_details": {"reasoning_tokens": 60},
            }
        },
    )

    assert tracker.usage_by_model["judge-model"] == Usage(
        1000, 0, 100, reasoning_tokens=60, responses=2, responses_with_reasoning=1
    )
    summary = tracker.summary()
    assert summary["judge-model.reasoning_tokens"] == 60
    assert summary["judge-model.responses_with_reasoning"] == 1
    assert summary["judge-model.responses"] == 2
    assert tracker.requests == 2
    assert tracker.spent_usd == Decimal("0.003")  # 1000*2/1e6 + 100*10/1e6
    assert tracker.summary()["judge-model.cost_usd"] == pytest.approx(0.003)  # float


def test_report_shows_every_digit() -> None:
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))
    tracker.record(
        "judge-model", {"usage": {"prompt_tokens": 3, "completion_tokens": 1}}
    )

    # 3*2/1e6 + 1*10/1e6 = 0.000016; 4 decimals would have printed $0.0000.
    assert tracker.report_lines() == [
        "judge-model: 3 input tokens (0 cached, 0 written to cache), 1 output "
        "tokens (0 reasoning, in 0 of 1 responses), $0.000016",
        "requests: 1, total cost: $0.000016",
    ]


def test_tracker_refuses_unpriced_models() -> None:
    with pytest.raises(BudgetExceededError, match="No price"):
        UsageTracker(PRICES, budget_usd=Decimal("1")).record("unknown-model", {})


def fake_api(calls: list[str]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["model"])
        return httpx.Response(200, json={"usage": {"prompt_tokens": 600_000}})

    return httpx.MockTransport(handle)


def test_budget_guard_stops_requests_once_spent() -> None:
    calls: list[str] = []
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))  # one call costs $1.20
    client = tracker.http_client(10, fake_api(calls))

    client.post("https://api.test/v1/chat/completions", json={"model": "judge-model"})
    with pytest.raises(BudgetExceededError):
        client.post(
            "https://api.test/v1/chat/completions", json={"model": "judge-model"}
        )

    assert calls == ["judge-model"]  # the second request was never sent


def test_unpriced_model_is_refused_before_sending() -> None:
    calls: list[str] = []
    client = UsageTracker(PRICES, budget_usd=Decimal("1")).http_client(
        10, fake_api(calls)
    )

    with pytest.raises(BudgetExceededError, match="No price"):
        client.post("https://api.test/v1/x", json={"model": "unknown-model"})

    assert calls == []  # nothing was sent, so nothing was billed


@pytest.mark.parametrize(
    "content", [b'{"input": "no model"}', b"not json", b'["a", "list"]']
)
def test_request_without_a_readable_model_is_refused(content: bytes) -> None:
    sent: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(handle)
    client = UsageTracker(PRICES, budget_usd=Decimal("1")).http_client(10, transport)

    with pytest.raises(BudgetExceededError, match="No price"):
        client.post("https://api.test/v1/x", content=content)

    assert sent == []


def test_async_hooks_record_usage_and_guard_the_budget() -> None:
    calls: list[str] = []
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))

    async def two_requests() -> None:
        async with tracker.async_http_client(10, fake_api(calls)) as client:
            await client.post("https://api.test/v1/x", json={"model": "judge-model"})
            with pytest.raises(BudgetExceededError):
                await client.post(
                    "https://api.test/v1/x", json={"model": "judge-model"}
                )

    asyncio.run(two_requests())

    assert calls == ["judge-model"]
    assert tracker.usage_by_model["judge-model"].input_tokens == 600_000


def test_async_hooks_refuse_unpriced_models_before_sending() -> None:
    calls: list[str] = []
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))

    async def one_request() -> None:
        async with tracker.async_http_client(10, fake_api(calls)) as client:
            await client.post("https://api.test/v1/x", json={"model": "unknown-model"})

    with pytest.raises(BudgetExceededError, match="No price"):
        asyncio.run(one_request())

    assert calls == []


def test_sdk_raises_budget_errors_as_they_are_without_retrying() -> None:
    calls: list[str] = []
    tracker = UsageTracker(PRICES, budget_usd=Decimal("0"))  # already spent
    client = OpenAI(
        api_key="test-key-not-real",
        base_url="https://api.test/v1",
        http_client=tracker.http_client(10, fake_api(calls)),
        max_retries=2,
    )

    # Without OpenAIError as base class: two retries, then APIConnectionError.
    with pytest.raises(BudgetExceededError, match="Budget"):
        client.embeddings.create(model="judge-model", input="x")

    assert calls == []


def test_find_cause_sees_through_wrapping() -> None:
    budget = BudgetExceededError("Budget reached")
    try:
        try:
            raise budget
        except BudgetExceededError as inner:
            raise RuntimeError("library wrapper") from inner
    except RuntimeError as wrapped:
        assert find_cause(wrapped, BudgetExceededError) is budget
        assert find_cause(wrapped, KeyError) is None


def test_find_cause_looks_inside_exception_groups() -> None:
    budget = BudgetExceededError("Budget reached")
    wrapped = RuntimeError("library wrapper")
    wrapped.__cause__ = budget
    # How asyncio.TaskGroup reports the errors of its tasks.
    group = ExceptionGroup("tasks failed", [ValueError("other"), wrapped])

    assert find_cause(group, BudgetExceededError) is budget
    assert find_cause(group, KeyError) is None


def test_every_sent_request_is_timed() -> None:
    ticks = iter([10.0, 12.5, 20.0, 20.25])  # sent, answered, sent, answered
    tracker = UsageTracker(PRICES, budget_usd=Decimal("10"), clock=lambda: next(ticks))
    answers = iter([200, 500])
    transport = httpx.MockTransport(
        lambda request: httpx.Response(next(answers), json={})
    )
    client = tracker.http_client(10, transport)

    client.post("https://api.test/v1/x", json={"model": "judge-model"})
    client.post("https://api.test/v1/x", json={"model": "judge-model"})

    assert [(t.model, t.seconds, t.status) for t in tracker.timings] == [
        ("judge-model", 2.5, 200),
        ("judge-model", 0.25, 500),  # failed answers take time too
    ]
    assert tracker.seconds_since(0) == 2.75
    assert tracker.seconds_since(1) == 0.25


def test_refused_requests_are_not_timed() -> None:
    tracker = UsageTracker(PRICES, budget_usd=Decimal("0"))  # already spent
    client = tracker.http_client(10, fake_api([]))

    with pytest.raises(BudgetExceededError):
        client.post("https://api.test/v1/x", json={"model": "judge-model"})

    assert tracker.timings == []


def test_async_requests_are_timed() -> None:
    tracker = UsageTracker(PRICES, budget_usd=Decimal("10"))

    async def one_request() -> None:
        async with tracker.async_http_client(10, fake_api([])) as client:
            await client.post("https://api.test/v1/x", json={"model": "judge-model"})

    asyncio.run(one_request())

    (timing,) = tracker.timings
    assert timing.model == "judge-model"
    assert timing.seconds >= 0


def test_usage_is_added_up_per_label_even_for_concurrent_tasks() -> None:
    tracker = UsageTracker(PRICES, budget_usd=Decimal("10"))

    async def labelled_requests(label: str, count: int) -> None:
        with labelled(label):
            async with tracker.async_http_client(10, fake_api([])) as client:
                for _ in range(count):
                    await client.post(
                        "https://api.test/v1/x", json={"model": "judge-model"}
                    )
                    await asyncio.sleep(0)  # let the other task run in between

    async def main() -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(labelled_requests("faithfulness", 2))
            group.create_task(labelled_requests("refusal", 1))
        async with tracker.async_http_client(10, fake_api([])) as client:
            await client.post("https://api.test/v1/x", json={"model": "judge-model"})

    asyncio.run(main())

    assert tracker.requests_by_label == {"faithfulness": 2, "refusal": 1}
    assert tracker.requests == 4  # the unlabelled request counts only overall
    assert tracker.usage_by_label["faithfulness"]["judge-model"].input_tokens == (
        1_200_000
    )
    assert tracker.label_cost("faithfulness") == Decimal("2.4")  # 1.2M x $2 per 1M
    assert tracker.label_cost("unknown") == 0


def test_parse_usage_reads_cache_writes_from_both_apis() -> None:
    chat = {"usage": {"prompt_tokens": 1261, "prompt_tokens_details": {
        "cached_tokens": 0, "cache_write_tokens": 1258}}}  # fmt: skip
    responses = {"usage": {"input_tokens": 1261, "input_tokens_details": {
        "cached_tokens": None, "cache_write_tokens": 1258}}}  # fmt: skip

    assert (
        parse_usage(chat)
        == parse_usage(responses)
        == Usage(input_tokens=1261, cache_write_tokens=1258, responses=1)
    )


def test_the_first_judged_run_costs_what_openai_billed() -> None:
    """Token counts of the first judged run (2026-12-19, read from its MLflow run).

    The tracker said $0.4823189 then: it billed the 96,525 written tokens at the
    input rate ($2.00 per 1M) instead of the write rate ($2.50).
    """
    tracker = UsageTracker(REAL_PRICES, budget_usd=Decimal("10"))
    sol = Usage(input_tokens=123_810, output_tokens=22_846, cache_write_tokens=96_525)
    tracker.usage_by_model = {
        "gpt-6.2-sol": sol,
        "gpt-4.1-mini": Usage(input_tokens=9_847, output_tokens=1_397),
        "text-embedding-3-small": Usage(input_tokens=3_245),
    }

    # sol: (27,285 x 2 + 96,525 x 2.50 + 22,846 x 10) / 1M = 0.5243425
    assert tracker.cost_of("gpt-6.2-sol") == Decimal("0.5243425")
    assert tracker.spent_usd == Decimal("0.5305814")


def test_unpriced_cache_writes_are_counted_high_and_stop_the_next_request() -> None:
    prices = {"no-write-price": SOL, "priced": dataclasses.replace(SOL, cache_write=Decimal("2.50"))}  # fmt: skip
    tracker = UsageTracker(prices, budget_usd=Decimal("100"))
    writes = {"prompt_tokens": 1_000_000, "prompt_tokens_details": {"cache_write_tokens": 1_000_000}}  # fmt: skip
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"usage": writes})
    )
    client = tracker.http_client(10, transport)

    # The paid answer is kept and counted, at 2.5x the input rate (errs high).
    response = client.post("https://api.test/v1/x", json={"model": "no-write-price"})
    assert response.status_code == 200
    assert tracker.cost_of("no-write-price") == Decimal("5.00")  # 1M x $2 x 2.5
    assert tracker.unpriced_cache_writes == {"no-write-price"}
    # The next request for that model is refused before sending; others still run.
    with pytest.raises(BudgetExceededError, match="no cache-write price"):
        client.post("https://api.test/v1/x", json={"model": "no-write-price"})
    client.post("https://api.test/v1/x", json={"model": "priced"})
    assert tracker.requests == 2
    assert tracker.cost_of("priced") == Decimal("2.50")  # its own write price
    assert any("estimate" in line for line in tracker.report_lines())


@pytest.mark.parametrize(
    "body",
    [
        {"prompt_cache_options": {"mode": "implicit", "ttl": "12h"}},
        {"prompt_cache_retention": "24h"},
        {"input": [{"content": "hi", "cache_breakpoint": {"ttl": "12h"}}]},
    ],
)
def test_unpriced_cache_retention_is_refused_before_sending(
    body: dict[str, object],
) -> None:
    calls: list[str] = []
    client = UsageTracker(PRICES, budget_usd=Decimal("1")).http_client(
        10, fake_api(calls)
    )

    with pytest.raises(BudgetExceededError, match="prompt-cache"):
        client.post("https://api.test/v1/x", json={"model": "judge-model", **body})

    assert calls == []


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"prompt_cache_options": {"mode": "explicit"}},  # no breakpoints: no writes
        {"prompt_cache_options": {"ttl": "30m"}},
        {"prompt_cache_retention": "in_memory"},
        {"messages": [{"role": "user", "content": "What is a ttl of 12h?"}]},
    ],
)
def test_priced_or_absent_cache_settings_are_sent(body: dict[str, object]) -> None:
    calls: list[str] = []
    client = UsageTracker(PRICES, budget_usd=Decimal("1")).http_client(
        10, fake_api(calls)
    )

    client.post("https://api.test/v1/x", json={"model": "judge-model", **body})

    assert calls == ["judge-model"]


def test_find_cause_stops_on_a_loop() -> None:
    first, second = ValueError("a"), ValueError("b")
    first.__cause__, second.__cause__ = second, first  # a chain that loops

    assert find_cause(first, KeyError) is None


def test_failed_responses_cost_nothing() -> None:
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))
    transport = httpx.MockTransport(lambda request: httpx.Response(400, json={}))

    tracker.http_client(10, transport).post(
        "https://api.test/v1/x", json={"model": "judge-model"}
    )

    assert tracker.requests == 0
    assert tracker.spent_usd == 0


def test_since_measures_one_phase_exactly() -> None:
    other = Price(
        input=Decimal("1.00"), cached_input=Decimal("0.05"), output=Decimal("5")
    )
    tracker = UsageTracker({**PRICES, "other-model": other}, budget_usd=Decimal("1"))
    body = {"usage": {"prompt_tokens": 100, "completion_tokens": 20}}
    tracker.record("judge-model", body)  # an earlier phase

    start = tracker.snapshot()
    tracker.record("judge-model", body)
    tracker.record("other-model", body)
    phase = tracker.since(start)

    assert phase.usage_by_model == {
        "judge-model": Usage(100, 0, 20, responses=1),  # the earlier one subtracted
        "other-model": Usage(100, 0, 20, responses=1),
    }
    assert phase.requests == 2
    # judge 100 x 2.00 + 20 x 10.00 = 400; other 100 x 1.00 + 20 x 5 = 200 (per 1M)
    assert phase.cost_usd == Decimal("0.0006")
    assert tracker.spent_usd == Decimal("0.0006") + Decimal("0.0004")


def test_since_leaves_out_models_unused_in_the_phase() -> None:
    tracker = UsageTracker(PRICES, budget_usd=Decimal("1"))
    tracker.record("judge-model", {"usage": {"prompt_tokens": 5}})

    phase = tracker.since(tracker.snapshot())

    assert phase.usage_by_model == {}
    assert phase.requests == 0
    assert phase.cost_usd == 0
