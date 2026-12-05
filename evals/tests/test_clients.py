import argparse
import asyncio
import json
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path

import pytest
from fake_openai import KEY_FRAGMENT, FakeOpenAI
from langchain_core.prompt_values import StringPromptValue
from pydantic import BaseModel
from ragas.cache import DiskCacheBackend

from hr_assistant_evals import clients, pilot
from hr_assistant_evals.settings import (
    EMBEDDING_MODEL,
    GENERATOR_MODEL,
    JUDGE_MODEL,
    MAX_COMPLETION_TOKENS,
    PRICES,
)
from hr_assistant_evals.usage import BudgetExceededError, UsageTracker

FAKE_KEY = "test-key-not-real"


class Ping(BaseModel):
    ok: bool


def tracker() -> UsageTracker:
    return UsageTracker(PRICES, budget_usd=Decimal("1"))


def test_judge_sends_only_its_request_settings() -> None:
    fake = FakeOpenAI()
    usage = tracker()
    llm = clients.judge_llm(
        usage, use_cache=False, api_key=FAKE_KEY, transport=fake.transport()
    )

    # instructor returns an instance of a generated copy of Ping, so compare fields.
    assert asyncio.run(llm.agenerate("Is it ok?", Ping)).ok is True

    request = fake.last(JUDGE_MODEL)
    assert request["max_completion_tokens"] == MAX_COMPLETION_TOKENS
    assert {"temperature", "top_p", "max_tokens"}.isdisjoint(request)
    sent = {key: request.get(key) for key in clients.JUDGE_REQUEST_SETTINGS}
    assert sent == clients.JUDGE_REQUEST_SETTINGS  # the dict the cache folder uses
    assert usage.usage_by_model[JUDGE_MODEL].input_tokens == 100


def test_generator_sends_no_temperature() -> None:
    fake = FakeOpenAI()
    usage = tracker()
    llm = clients.generator_llm(
        usage, use_cache=False, api_key=FAKE_KEY, async_transport=fake.transport()
    )

    asyncio.run(llm.agenerate_text(StringPromptValue(text="Reply ok")))

    request = fake.last(GENERATOR_MODEL)
    assert request["max_completion_tokens"] == MAX_COMPLETION_TOKENS
    assert {"temperature", "top_p", "max_tokens"}.isdisjoint(request)
    assert usage.usage_by_model[GENERATOR_MODEL].output_tokens == 20


def test_generator_refuses_sync_requests_before_sending() -> None:
    fake = FakeOpenAI()
    llm = clients.generator_llm(
        tracker(), use_cache=False, api_key=FAKE_KEY, async_transport=fake.transport()
    )

    # Ragas' sync path would send temperature=0.01 (it ignores bypass_temperature).
    with pytest.raises(clients.SyncRequestRefusedError, match="async API"):
        llm.generate_text(StringPromptValue(text="Reply ok"))

    assert fake.requests == []


def test_embeddings_use_the_app_embedding_model() -> None:
    fake = FakeOpenAI()
    usage = tracker()
    judge = clients.judge_embeddings(
        usage, api_key=FAKE_KEY, transport=fake.transport()
    )
    generator = clients.generator_embeddings(
        usage,
        api_key=FAKE_KEY,
        transport=fake.transport(),
        async_transport=fake.transport(),
    )

    asyncio.run(judge.aembed_text("ok"))
    generator.embed_query("ok")

    assert [r["model"] for r in fake.requests] == [EMBEDDING_MODEL, EMBEDDING_MODEL]
    assert usage.usage_by_model[EMBEDDING_MODEL].input_tokens == 16


def cache_folders(base: Path) -> set[Path]:
    return {settings.parent for settings in base.glob("*/*/settings.json")}


def test_each_model_gets_its_own_cache_folder(tmp_path: Path) -> None:
    settings = {"max_completion_tokens": 1}
    judge = clients.cache_for(JUDGE_MODEL, settings, tmp_path)
    generator = clients.cache_for(GENERATOR_MODEL, settings, tmp_path)

    judge.set("key", "judge answer")  # pyright: ignore[reportUnknownMemberType]  # untyped in Ragas

    assert generator.get("key") is None
    assert {folder.parent.name for folder in cache_folders(tmp_path)} == {
        JUDGE_MODEL,
        GENERATOR_MODEL,
    }


def test_changed_request_settings_start_a_fresh_cache(tmp_path: Path) -> None:
    before = clients.cache_for(JUDGE_MODEL, {"max_completion_tokens": 1}, tmp_path)
    before.set("key", "old answer")  # pyright: ignore[reportUnknownMemberType]  # untyped in Ragas

    after = clients.cache_for(JUDGE_MODEL, {"max_completion_tokens": 2}, tmp_path)
    back = clients.cache_for(JUDGE_MODEL, {"max_completion_tokens": 1}, tmp_path)

    assert after.get("key") is None
    assert back.get("key") == "old answer"  # same settings, same folder
    assert len(cache_folders(tmp_path)) == 2


def test_cache_folder_explains_its_fingerprint(tmp_path: Path) -> None:
    clients.cache_for(JUDGE_MODEL, {"max_completion_tokens": 1}, tmp_path)

    (folder,) = cache_folders(tmp_path)
    recorded = json.loads((folder / "settings.json").read_text())

    assert recorded["model"] == JUDGE_MODEL
    assert recorded["request_settings"] == {"max_completion_tokens": 1}
    assert set(recorded["library_versions"]) == set(clients.REQUEST_LIBRARIES)


def test_judge_cache_uses_the_settings_it_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    used: list[object] = []
    original = clients.cache_for

    def spy(model: str, request_settings: Mapping[str, object]) -> DiskCacheBackend:
        used.append(dict(request_settings))
        return original(model, request_settings, tmp_path)

    monkeypatch.setattr(clients, "cache_for", spy)
    clients.judge_llm(tracker(), api_key=FAKE_KEY, transport=FakeOpenAI().transport())

    # What is actually sent is checked in test_judge_sends_only_its_request_settings.
    assert used == [dict(clients.JUDGE_REQUEST_SETTINGS)]


def offline_clients(monkeypatch: pytest.MonkeyPatch, fake: FakeOpenAI) -> None:
    """Make the pilot build its clients against the fake API."""

    def judge(usage: UsageTracker, use_cache: bool) -> object:
        return clients.judge_llm(
            usage, use_cache=use_cache, api_key=FAKE_KEY, transport=fake.transport()
        )

    def generator(usage: UsageTracker, use_cache: bool) -> object:
        return clients.generator_llm(
            usage,
            use_cache=use_cache,
            api_key=FAKE_KEY,
            async_transport=fake.transport(),
        )

    def embeddings(usage: UsageTracker) -> object:
        return clients.judge_embeddings(
            usage, api_key=FAKE_KEY, transport=fake.transport()
        )

    monkeypatch.setattr(pilot, "judge_llm", judge)
    monkeypatch.setattr(pilot, "generator_llm", generator)
    monkeypatch.setattr(pilot, "judge_embeddings", embeddings)


def test_check_reports_ok_for_every_model(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeOpenAI()
    offline_clients(monkeypatch, fake)
    usage = tracker()

    results = asyncio.run(pilot.run_check(usage))

    assert results == {JUDGE_MODEL: "ok", GENERATOR_MODEL: "ok", EMBEDDING_MODEL: "ok"}
    assert usage.requests == 3


def test_check_stops_when_the_budget_refuses_the_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeOpenAI()
    offline_clients(monkeypatch, fake)
    built: list[str] = []
    offline_generator = pilot.generator_llm

    def recording_generator(usage: UsageTracker, use_cache: bool) -> object:
        built.append(GENERATOR_MODEL)
        return offline_generator(usage, use_cache=use_cache)

    monkeypatch.setattr(pilot, "generator_llm", recording_generator)

    # The judge's refusal arrives wrapped by instructor; it must still stop the check.
    with pytest.raises(BudgetExceededError):
        asyncio.run(pilot.run_check(UsageTracker(PRICES, budget_usd=Decimal("0"))))

    assert built == []  # stopped at the judge: the generator was never built
    assert fake.requests == []


def test_check_hides_authentication_error_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    offline_clients(monkeypatch, FakeOpenAI(unauthorized=True))

    results = asyncio.run(pilot.run_check(tracker()))

    assert set(results.values()) == {pilot.AUTHENTICATION_FAILED}
    assert not any(KEY_FRAGMENT in result for result in results.values())


def test_budget_option_is_an_exact_decimal() -> None:
    assert pilot.budget_usd("0.05") == Decimal("0.05")


@pytest.mark.parametrize("text", ["abc", "NaN", "Infinity", "-1"])
def test_budget_option_refuses_non_amounts(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        pilot.budget_usd(text)


def test_check_reports_a_rejected_model_and_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    offline_clients(monkeypatch, FakeOpenAI(fail_models=frozenset({GENERATOR_MODEL})))

    results = asyncio.run(pilot.run_check(tracker()))

    assert results[JUDGE_MODEL] == "ok"
    assert results[GENERATOR_MODEL].startswith("failed:")
    assert results[EMBEDDING_MODEL] == "ok"
