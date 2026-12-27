import argparse
import asyncio
import dataclasses
import json
from collections.abc import Callable, Coroutine, Mapping
from decimal import Decimal
from pathlib import Path

import dotenv
import dotenv.main
import httpx2 as httpx  # the HTTP library openai 3.x is built on
import pytest
from fake_openai import KEY_FRAGMENT, FakeOpenAI
from langchain_core.prompt_values import StringPromptValue
from openai import RateLimitError
from pydantic import BaseModel
from ragas.cache import DiskCacheBackend
from ragas.run_config import RunConfig, add_async_retry

from hr_assistant_evals import clients, pilot
from hr_assistant_evals.settings import (
    APP_MODEL,
    APP_REASONING_EFFORT,
    EMBEDDING_MODEL,
    EVALS_API_KEY_VARIABLE,
    GENERATOR_MODEL,
    GENERATOR_REASONING_EFFORT,
    JUDGE_MODEL,
    JUDGE_PARSE_RETRIES,
    JUDGE_REASONING_EFFORT,
    MAX_COMPLETION_TOKENS,
    PRICES,
    RAGAS_MAX_ATTEMPTS,
    RAGAS_MAX_WAIT_S,
    RAGAS_MAX_WORKERS,
)
from hr_assistant_evals.usage import BudgetExceededError, UsageTracker, find_cause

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
    # Set explicitly, never left to OpenAI's undocumented default.
    assert request["reasoning_effort"] == JUDGE_REASONING_EFFORT
    assert usage.usage_by_model[JUDGE_MODEL].input_tokens == 100
    # No prompt-cache writes: the field reaches the request body itself.
    assert request["prompt_cache_options"] == {"mode": "explicit"}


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
    assert request["prompt_cache_options"] == {"mode": "explicit"}  # no cache writes
    assert request["reasoning_effort"] == GENERATOR_REASONING_EFFORT


def test_generator_cache_uses_its_reasoning_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The effort can change the answers, so a cached answer from another effort
    # must never be reused: it is part of the cache folder's fingerprint.
    used: list[dict[str, object]] = []
    original = clients.cache_for

    def spy(
        model: str, request_settings: Mapping[str, object], base_dir: Path = tmp_path
    ) -> DiskCacheBackend:
        used.append(dict(request_settings))
        return original(model, request_settings, tmp_path)

    monkeypatch.setattr(clients, "cache_for", spy)
    clients.generator_llm(
        tracker(), api_key=FAKE_KEY, async_transport=FakeOpenAI().transport()
    )

    assert used[0]["reasoning_effort"] == GENERATOR_REASONING_EFFORT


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


def assert_our_limits(config: RunConfig) -> None:
    assert config.max_retries == RAGAS_MAX_ATTEMPTS
    assert config.max_wait == RAGAS_MAX_WAIT_S
    assert config.max_workers == RAGAS_MAX_WORKERS
    assert config.timeout == clients.REQUEST_TIMEOUT_S
    assert config.exception_types is RateLimitError


def test_generator_wrappers_keep_our_limits_not_ragas_defaults() -> None:
    fake = FakeOpenAI()
    llm = clients.generator_llm(
        tracker(), use_cache=False, api_key=FAKE_KEY, async_transport=fake.transport()
    )
    embeddings = clients.generator_embeddings(
        tracker(), api_key=FAKE_KEY, transport=fake.transport()
    )

    # apply_transforms never passes its config to the models: what they got when
    # created is what they use (Ragas' default: 10 attempts, 60 s waits, 180 s).
    assert_our_limits(llm.run_config)
    assert_our_limits(embeddings.run_config)
    # Ragas modifies the config it receives, so each wrapper needs its own.
    assert llm.run_config is not embeddings.run_config
    # Ragas copies the timeout into the LangChain model, overriding REQUEST_TIMEOUT_S
    # otherwise.
    assert llm.langchain_llm.request_timeout == clients.REQUEST_TIMEOUT_S  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]  # ChatOpenAI attribute, typed as BaseLanguageModel


def test_ragas_retries_rate_limits_but_not_other_errors() -> None:
    llm = clients.generator_llm(
        tracker(),
        use_cache=False,
        api_key=FAKE_KEY,
        async_transport=FakeOpenAI().transport(),
    )
    config = dataclasses.replace(llm.run_config, max_wait=0)  # no waiting in tests
    attempts: list[type[Exception]] = []

    def failing(error: Exception) -> Callable[[], Coroutine[None, None, None]]:
        async def call() -> None:
            attempts.append(type(error))
            raise error

        return call

    request = httpx.Request("POST", "https://api.test/v1/chat/completions")
    rate_limited = RateLimitError(
        "slow down", response=httpx.Response(429, request=request), body=None
    )
    with pytest.raises(RateLimitError):
        asyncio.run(add_async_retry(failing(rate_limited), config)())
    with pytest.raises(BudgetExceededError):
        asyncio.run(add_async_retry(failing(BudgetExceededError("spent")), config)())

    assert attempts == [RateLimitError] * RAGAS_MAX_ATTEMPTS + [BudgetExceededError]


def test_budget_refusal_is_not_retried_through_the_generator() -> None:
    fake = FakeOpenAI()
    no_budget = UsageTracker(PRICES, budget_usd=Decimal("0"))
    checks: list[str] = []
    original = no_budget.check_request

    def counting(model: str, body: Mapping[str, object]) -> None:
        checks.append(model)
        original(model, body)

    no_budget.check_request = counting
    llm = clients.generator_llm(
        no_budget, use_cache=False, api_key=FAKE_KEY, async_transport=fake.transport()
    )

    with pytest.raises(Exception) as caught:
        asyncio.run(llm.generate(StringPromptValue(text="Reply ok")))

    assert find_cause(caught.value, BudgetExceededError) is not None
    assert checks == [GENERATOR_MODEL]  # one attempt: neither Ragas nor the SDK retried
    assert fake.requests == []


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

    def spy(
        model: str, request_settings: Mapping[str, object], base_dir: Path
    ) -> DiskCacheBackend:
        used.append(dict(request_settings))
        return original(model, request_settings, tmp_path)

    monkeypatch.setattr(clients, "cache_for", spy)
    clients.judge_llm(tracker(), api_key=FAKE_KEY, transport=FakeOpenAI().transport())

    # What is actually sent is checked in test_judge_sends_only_its_request_settings.
    assert used == [dict(clients.JUDGE_REQUEST_SETTINGS)]


def offline_clients(monkeypatch: pytest.MonkeyPatch, fake: FakeOpenAI) -> list[str]:
    """Make the pilot build its clients against the fake API.

    Returns the list of API keys the pilot handed to each client, in order.
    """
    keys: list[str] = []

    def judge(usage: UsageTracker, use_cache: bool, api_key: str) -> object:
        keys.append(api_key)
        return clients.judge_llm(
            usage, use_cache=use_cache, api_key=api_key, transport=fake.transport()
        )

    def generator(usage: UsageTracker, use_cache: bool, api_key: str) -> object:
        keys.append(api_key)
        return clients.generator_llm(
            usage,
            use_cache=use_cache,
            api_key=api_key,
            async_transport=fake.transport(),
        )

    def embeddings(usage: UsageTracker, api_key: str) -> object:
        keys.append(api_key)
        return clients.judge_embeddings(
            usage, api_key=api_key, transport=fake.transport()
        )

    def app(usage: UsageTracker, api_key: str) -> object:
        keys.append(api_key)
        return clients.app_client(usage, api_key=api_key, transport=fake.transport())

    monkeypatch.setattr(pilot, "judge_llm", judge)
    monkeypatch.setattr(pilot, "generator_llm", generator)
    monkeypatch.setattr(pilot, "judge_embeddings", embeddings)
    monkeypatch.setattr(pilot, "app_client", app)
    return keys


def test_check_reports_ok_for_every_model(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeOpenAI()
    keys = offline_clients(monkeypatch, fake)
    usage = tracker()

    results = asyncio.run(pilot.run_check(usage, FAKE_KEY))

    assert results == {
        JUDGE_MODEL: "ok",
        GENERATOR_MODEL: "ok",
        EMBEDDING_MODEL: "ok",
        APP_MODEL: "ok",
    }
    assert usage.requests == 4
    assert keys == [FAKE_KEY] * 4  # every client got the evals' key explicitly
    # The app model is called like the app calls it: the Responses API.
    assert fake.paths[-1].endswith("/responses")
    assert fake.last(APP_MODEL)["store"] is False
    # The app is what's measured: its requests stay as in production.
    assert "prompt_cache_options" not in fake.last(APP_MODEL)
    assert {"reasoning", "reasoning_effort"}.isdisjoint(fake.last(APP_MODEL))
    assert APP_REASONING_EFFORT == "not sent"


def test_app_client_is_metered_with_the_evals_key() -> None:
    fake = FakeOpenAI()
    usage = tracker()
    client = clients.app_client(usage, api_key=FAKE_KEY, transport=fake.transport())

    response = client.responses.create(model=APP_MODEL, input="Hi", store=False)

    assert response.output_text == fake.answer
    assert client.api_key == FAKE_KEY
    assert usage.usage_by_model[APP_MODEL].input_tokens == 300


def test_judge_repeats_an_unparsable_answer_only_once() -> None:
    # The model answers with text that isn't the expected JSON structure.
    fake = FakeOpenAI(content="not json")
    llm = clients.judge_llm(
        tracker(), use_cache=False, api_key=FAKE_KEY, transport=fake.transport()
    )

    with pytest.raises(Exception):  # instructor's InstructorRetryException
        asyncio.run(llm.agenerate("Is it ok?", Ping))

    # Instructor's default would be 4 attempts (3 retries), each one paid.
    assert len(fake.requests) == JUDGE_PARSE_RETRIES + 1
    # The retry setting is instructor's own: it is not sent to OpenAI.
    assert all("max_retries" not in request for request in fake.requests)


def test_evals_key_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(EVALS_API_KEY_VARIABLE, " key-from-environment ")

    assert clients.evals_api_key() == "key-from-environment"


def test_missing_evals_key_never_falls_back_to_the_app_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(EVALS_API_KEY_VARIABLE, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "the-app-key")

    with pytest.raises(clients.MissingApiKeyError, match=EVALS_API_KEY_VARIABLE):
        clients.evals_api_key()


def test_evals_key_file_is_read_and_the_environment_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real loader on a temporary file (conftest blocks it for real secrets).
    monkeypatch.setattr(dotenv, "load_dotenv", dotenv.main.load_dotenv)
    env_file = tmp_path / "evals.env"
    env_file.write_text(f"{EVALS_API_KEY_VARIABLE}=key-from-file\n")
    monkeypatch.delenv(EVALS_API_KEY_VARIABLE, raising=False)

    assert clients.evals_api_key(env_file) == "key-from-file"

    monkeypatch.setenv(EVALS_API_KEY_VARIABLE, "key-from-environment")
    assert clients.evals_api_key(env_file) == "key-from-environment"


def test_check_without_a_key_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(EVALS_API_KEY_VARIABLE, raising=False)

    def no_server(*args: object, **kwargs: object) -> None:
        pytest.fail("the MLflow server must not start without a key")

    monkeypatch.setattr(pilot, "mlflow_server", no_server)

    assert pilot.main(["check"]) == 2
    assert EVALS_API_KEY_VARIABLE in capsys.readouterr().err


def test_check_stops_when_the_budget_refuses_the_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeOpenAI()
    offline_clients(monkeypatch, fake)
    built: list[str] = []
    offline_generator = pilot.generator_llm

    def recording_generator(
        usage: UsageTracker, use_cache: bool, api_key: str
    ) -> object:
        built.append(GENERATOR_MODEL)
        return offline_generator(usage, use_cache=use_cache, api_key=api_key)

    monkeypatch.setattr(pilot, "generator_llm", recording_generator)
    no_budget = UsageTracker(PRICES, budget_usd=Decimal("0"))

    # The judge's refusal arrives wrapped by instructor; it must still stop the check.
    with pytest.raises(BudgetExceededError):
        asyncio.run(pilot.run_check(no_budget, FAKE_KEY))

    assert built == []  # stopped at the judge: the generator was never built
    assert fake.requests == []


def test_check_hides_authentication_error_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    offline_clients(monkeypatch, FakeOpenAI(unauthorized=True))

    results = asyncio.run(pilot.run_check(tracker(), FAKE_KEY))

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

    results = asyncio.run(pilot.run_check(tracker(), FAKE_KEY))

    assert results[JUDGE_MODEL] == "ok"
    assert results[GENERATOR_MODEL].startswith("failed:")
    assert results[EMBEDDING_MODEL] == "ok"
    assert results[APP_MODEL] == "ok"
