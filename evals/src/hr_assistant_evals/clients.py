"""Model clients for the evaluations, all metered by one UsageTracker.

Every client gets the evals' own API key explicitly (see evals_api_key): none may
fall back to the app's OPENAI_API_KEY, which the OpenAI SDK and LangChain would
otherwise read from the environment. The key is never logged. Tests pass a fake key
and a fake transport instead.
"""

import hashlib
import json
import os
import warnings
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path

import dotenv
import httpx2 as httpx  # the HTTP library openai 3.x is built on (see usage.py)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import (
    AsyncOpenAI,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from pydantic import SecretStr
from ragas.cache import DiskCacheBackend

# The real classes; ragas.llms / ragas.embeddings export deprecation aliases.
from ragas.embeddings.base import (
    BaseRagasEmbedding,
    LangchainEmbeddingsWrapper,
    embedding_factory,
)
from ragas.llms import llm_factory
from ragas.llms.base import InstructorLLM, LangchainLLMWrapper
from ragas.run_config import RunConfig

from .settings import (
    EMBEDDING_MODEL,
    EVALS_API_KEY_VARIABLE,
    EVALS_ENV_FILE,
    GENERATOR_MODEL,
    GENERATOR_REASONING_EFFORT,
    JUDGE_MODEL,
    JUDGE_PARSE_RETRIES,
    JUDGE_REASONING_EFFORT,
    MAX_COMPLETION_TOKENS,
    RAGAS_CACHE_DIR,
    RAGAS_MAX_ATTEMPTS,
    RAGAS_MAX_WAIT_S,
    RAGAS_MAX_WORKERS,
)
from .usage import UsageTracker, find_cause

REQUEST_TIMEOUT_S = 120  # reasoning models can think for a while


def ragas_run_config() -> RunConfig:
    """A new Ragas run config with the limits from settings, for one wrapper or call.

    Always a new object: Ragas' LangChain wrappers modify the config they receive
    (they set exception_types and copy the timeout into the LangChain model).
    Wrappers need it when they're created: apply_transforms uses its own config only
    for max_workers and never passes it to the models, which otherwise keep Ragas'
    defaults (10 attempts, 60 s waits, 180 s timeout).

    Only RateLimitError is retried here (Ragas forces that for OpenAI models too).
    Every other error stops the call, including BudgetExceededError. The OpenAI
    SDK below already retries temporary errors (429, 5xx, timeouts) twice.
    """
    return RunConfig(
        timeout=REQUEST_TIMEOUT_S,
        max_retries=RAGAS_MAX_ATTEMPTS,  # attempts, despite the name
        max_wait=RAGAS_MAX_WAIT_S,
        max_workers=RAGAS_MAX_WORKERS,
        exception_types=RateLimitError,
    )


class MissingApiKeyError(RuntimeError):
    """The evals' own key isn't configured; nothing is sent."""


def evals_api_key(env_file: Path = EVALS_ENV_FILE) -> str:
    """The evals' OpenAI key, from the environment or else from evals/.env.

    A variable already set in the environment wins (how CI or another machine can
    provide it without a file). Never falls back to the app's OPENAI_API_KEY: if
    the evals' key is missing, refuse to start (fail closed).
    """
    dotenv.load_dotenv(env_file)  # override=False by default: the environment wins
    key = os.environ.get(EVALS_API_KEY_VARIABLE, "").strip()
    if not key:
        raise MissingApiKeyError(
            f"{EVALS_API_KEY_VARIABLE} is not set. Create evals/.env from "
            "evals/.env.example, or set the variable in the environment."
        )
    return key


# The judge's request settings. Ragas detects reasoning models by a whole-number
# version after "gpt-", so it misses "gpt-6.2-sol" and would send temperature, top_p
# and max_tokens. So the parameters are set here: the output cap, under the name
# reasoning models expect, and the reasoning effort (see settings).
JUDGE_REQUEST_SETTINGS: Mapping[str, object] = {
    "max_completion_tokens": MAX_COMPLETION_TOKENS,
    "reasoning_effort": JUDGE_REASONING_EFFORT,
}


def no_prompt_cache() -> dict[str, object]:
    """Request fields that keep OpenAI from writing the prompt to its cache.

    OpenAI caches long prompts by default and bills written tokens at 1.25x the
    input rate. The evaluation prompts are never sent twice (Ragas' disk cache
    answers repeats), so the writes are never read back: a paid test on 2026-12-22
    wrote 1,677 of 1,680 input tokens by default and none with this setting
    (explicit mode without cache breakpoints). Sent as extra body fields, since the
    OpenAI SDK has no named parameter for it. Not part of the cache fingerprint: it
    changes the bill, not what an answer says. The app's own requests don't get it.
    """
    return {"prompt_cache_options": {"mode": "explicit"}}


# Libraries that turn a prompt into the request actually sent; their versions are
# part of the cache fingerprint.
REQUEST_LIBRARIES = ("ragas", "instructor", "langchain-openai")


def cache_for(
    model: str,
    request_settings: Mapping[str, object],
    base_dir: Path = RAGAS_CACHE_DIR,
) -> DiskCacheBackend:
    """A cache folder per model and per everything else that shapes its answers.

    Ragas' cache key covers only the prompt and the call's arguments: not the model,
    the request settings or the library versions. So those pick the folder instead
    (<model>/<fingerprint>/, explained by its settings.json). Change any of them and
    the cache starts empty; change it back and the earlier answers are reused.
    """
    fingerprint = {
        "model": model,
        "request_settings": dict(request_settings),
        "library_versions": {name: version(name) for name in REQUEST_LIBRARIES},
    }
    text = json.dumps(fingerprint, sort_keys=True, indent=2)
    folder = base_dir / model / hashlib.sha256(text.encode()).hexdigest()[:12]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(text + "\n")
    return DiskCacheBackend(cache_dir=str(folder))


class SyncRequestRefusedError(OpenAIError):
    """The generator made a sync request, which is never sent (see SyncCallsRefused).

    An OpenAIError, so the OpenAI SDK raises it as it is: no retries, and no generic
    "Connection error" in its place.
    """


class SyncCallsRefused(httpx.BaseTransport):
    """The generator's sync network layer: refuses every request before it's sent.

    Ragas 0.4.3 bug: its sync generate_text ignores bypass_temperature (only the
    async agenerate_text honors it) and would send temperature=0.01, which reasoning
    models reject. Ragas' question generator only uses the async path, so a sync
    request means something changed: fail loudly and send nothing.
    """

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raise SyncRequestRefusedError(
            "Sync generator requests are disabled: Ragas' sync path sends a "
            "temperature reasoning models reject. Use the async API."
        )


def judge_llm(
    tracker: UsageTracker,
    *,
    use_cache: bool = True,
    api_key: str,
    transport: httpx.AsyncBaseTransport | None = None,
    cache_dir: Path = RAGAS_CACHE_DIR,  # tests use a temporary folder
) -> InstructorLLM:
    client = AsyncOpenAI(
        api_key=api_key,
        http_client=tracker.async_http_client(REQUEST_TIMEOUT_S, transport),
    )
    cache = (
        cache_for(JUDGE_MODEL, JUDGE_REQUEST_SETTINGS, cache_dir) if use_cache else None
    )
    llm = llm_factory(JUDGE_MODEL, client=client, cache=cache)
    if not isinstance(llm, InstructorLLM):
        raise TypeError(f"Unexpected Ragas LLM type: {type(llm).__name__}")
    # Replace Ragas' defaults entirely (see JUDGE_REQUEST_SETTINGS); a new dict, so
    # nothing Ragas does to it can change the constant. Ragas passes model_args as
    # keyword arguments to instructor's create(), which takes max_retries itself
    # and doesn't send it to OpenAI. It is not part of the cache fingerprint: it
    # changes how often a failed call is repeated, not what an answer says. Nor is
    # extra_body (see no_prompt_cache), which the OpenAI SDK merges into the request.
    llm.model_args = {
        **JUDGE_REQUEST_SETTINGS,
        "max_retries": JUDGE_PARSE_RETRIES,
        "extra_body": no_prompt_cache(),
    }
    return llm


def app_client(
    tracker: UsageTracker,
    *,
    api_key: str,
    transport: httpx.BaseTransport | None = None,
) -> OpenAI:
    """The client the app's own answer step runs with inside the evaluations.

    The app's functions take their client as an argument, so the evaluations hand
    them this metered one with the evals' key, never the app's get_openai_client().
    Sync, like the app's.
    """
    return OpenAI(
        api_key=api_key,
        http_client=tracker.http_client(REQUEST_TIMEOUT_S, transport),
    )


AUTHENTICATION_FAILED = (
    f"failed: authentication failed (check {EVALS_API_KEY_VARIABLE} "
    "and its permissions)"
)


def failure_text(error: Exception) -> str:
    """A short description of a failed call, safe to print and to log."""
    if find_cause(error, AuthenticationError) is not None:
        # Generic on purpose: OpenAI's message may quote part of the key.
        return AUTHENTICATION_FAILED
    return f"failed: {type(error).__name__}: {error}"[:500]


def judge_embeddings(
    tracker: UsageTracker,
    *,
    api_key: str,
    transport: httpx.AsyncBaseTransport | None = None,
) -> BaseRagasEmbedding:
    client = AsyncOpenAI(
        api_key=api_key,
        http_client=tracker.async_http_client(REQUEST_TIMEOUT_S, transport),
    )
    embeddings = embedding_factory("openai", model=EMBEDDING_MODEL, client=client)
    if not isinstance(embeddings, BaseRagasEmbedding):
        raise TypeError(
            f"Unexpected Ragas embeddings type: {type(embeddings).__name__}"
        )
    return embeddings


def generator_llm(
    tracker: UsageTracker,
    *,
    use_cache: bool = True,
    api_key: str,
    async_transport: httpx.AsyncBaseTransport | None = None,
) -> LangchainLLMWrapper:
    """The test set generator still takes LangChain models in Ragas 0.4.3."""
    bypass_temperature = True  # reasoning models reject custom temperatures
    bypass_n = True  # reasoning models reject n > 1: one completion per request
    chat = ChatOpenAI(
        model=GENERATOR_MODEL,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
        reasoning_effort=GENERATOR_REASONING_EFFORT,
        api_key=SecretStr(api_key),  # LangChain's type; shows as ****** if printed
        # Without these metered clients, LangChain would create unmetered ones.
        http_client=httpx.Client(transport=SyncCallsRefused()),
        http_async_client=tracker.async_http_client(REQUEST_TIMEOUT_S, async_transport),
        extra_body=no_prompt_cache(),  # not in the cache fingerprint (see there)
    )
    request_settings = {
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "reasoning_effort": GENERATOR_REASONING_EFFORT,
        "bypass_temperature": bypass_temperature,
        "bypass_n": bypass_n,
    }
    cache = cache_for(GENERATOR_MODEL, request_settings) if use_cache else None
    with warnings.catch_warnings():
        # Deprecated for metrics, but still the generator's interface in Ragas 0.4.3.
        warnings.simplefilter("ignore", DeprecationWarning)
        return LangchainLLMWrapper(
            chat,
            run_config=ragas_run_config(),
            cache=cache,
            bypass_temperature=bypass_temperature,
            bypass_n=bypass_n,
        )


def generator_embeddings(
    tracker: UsageTracker,
    *,
    api_key: str,
    transport: httpx.BaseTransport | None = None,
    async_transport: httpx.AsyncBaseTransport | None = None,
) -> LangchainEmbeddingsWrapper:
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=SecretStr(api_key),
        http_client=tracker.http_client(REQUEST_TIMEOUT_S, transport),
        http_async_client=tracker.async_http_client(REQUEST_TIMEOUT_S, async_transport),
        # Otherwise it downloads tiktoken's tokenizer files (a network call) to
        # split long texts; the app's chunks are far below the model's limit.
        check_embedding_ctx_length=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return LangchainEmbeddingsWrapper(embeddings, run_config=ragas_run_config())
