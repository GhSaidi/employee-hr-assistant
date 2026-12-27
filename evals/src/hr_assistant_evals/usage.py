"""Token usage, cost and a budget guard for every OpenAI request.

The tracker plugs into the HTTP clients the OpenAI SDK uses, so it sees every
request, whether it comes from this package, Ragas or LangChain:
- before a request: stop if its model has no price, if it asks for a prompt-cache
  retention without a price, if its model reported cache writes without a write
  price, or if the budget is already spent (fail closed);
- after a successful response: read its token usage and add up the cost. A
  response is never refused: it is already paid for, and refusing it would throw
  the answer away. A problem it reveals stops the next request instead.

The budget is a per-run limit chosen when a pilot command starts. Requests that
are already on their way when it is reached still finish and are billed, so a run
can overshoot by at most (requests in flight) x (cost of one call). One judge call
costs at most about $0.045 (4,096 output tokens at $10 per 1M plus its input), so
with RAGAS_MAX_WORKERS = 4 parallel requests the overshoot stays under about $0.18.
"""

import json
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, cast

# openai 3.x is built on httpx2 (not httpx): its retries and error handling catch
# httpx2's exception types, so the clients handed to it must be httpx2 clients.
import httpx2 as httpx
from openai import OpenAIError

from .settings import PRICED_CACHE_TTLS, UNPRICED_CACHE_WRITE_MULTIPLIER, Price

# Key under which the request hook stores when a request was sent (httpx's request
# extensions: a dict that travels with the request to its response).
_SENT_AT = "hr_assistant_evals.sent_at"

# What the current work is (e.g. a metric's name), so usage can be added up per
# label as well as per model. asyncio copies the context into each task it creates,
# so a label set inside a task covers that task's requests only, even when several
# tasks run at once. httpx runs the response hook in the caller's context.
usage_label: ContextVar[str | None] = ContextVar("usage_label", default=None)


@contextmanager
def labelled(label: str) -> Generator[None]:
    """Count the requests made inside this block under `label` too."""
    token = usage_label.set(label)
    try:
        yield
    finally:
        usage_label.reset(token)


class BudgetExceededError(OpenAIError):
    """Raised before a request once the run's budget is spent (or its model is unpriced).

    An OpenAIError, because it is raised inside the OpenAI SDK's request handling:
    the SDK re-raises its own errors as they are, but retries any other error and
    then reports it as a generic "Connection error".
    """


def find_cause[E: BaseException](error: BaseException, kind: type[E]) -> E | None:
    """Find an error of `kind` in `error`, the errors that caused it, or its group.

    Libraries re-raise errors inside their own types: through instructor (the
    judge), a budget refusal arrives as InstructorRetryException, with
    BudgetExceededError as its cause (checked 2026-12-05). Checking the type alone
    would miss it. An asyncio.TaskGroup reports its tasks' errors as an
    ExceptionGroup, so the errors inside a group are searched too.
    """
    seen: set[int] = set()  # guards against a chain that loops back on itself
    pending: list[BaseException] = [error]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, kind):
            return current
        if isinstance(current, BaseExceptionGroup):
            # isinstance leaves the group's type parameter open; its members are
            # exceptions by definition.
            group = cast(BaseExceptionGroup[BaseException], current)
            pending.extend(group.exceptions)
        cause = current.__cause__ or current.__context__
        if cause is not None:
            pending.append(cause)
    return None


@dataclass(frozen=True)
class RequestTiming:
    """How long one request took, from sending it to having read the whole answer.

    Measured in the HTTP hooks, inside the OpenAI SDK: MLflow's trace write happens
    after the SDK returns, so it is not included (a timer around the call would
    include it, because traces are written synchronously; see __init__.py).
    """

    model: str
    seconds: float
    status: int


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0  # including cached and cache-written input tokens
    cached_input_tokens: int = 0  # read from OpenAI's prompt cache
    output_tokens: int = 0  # including hidden reasoning tokens
    # Written to OpenAI's prompt cache. OpenAI turns the cache on by default and
    # bills written tokens at the write rate instead of the input rate.
    cache_write_tokens: int = 0
    # Hidden reasoning tokens, a part of output_tokens (billed as output). OpenAI
    # reports how many a response used, never which reasoning effort it applied, so
    # these counts are the visible evidence that the effort setting has an effect.
    reasoning_tokens: int = 0
    responses: int = 0  # responses that reported usage
    responses_with_reasoning: int = 0  # of those, the ones with reasoning tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            *(
                getattr(self, name) + getattr(other, name)
                for name in self.__dataclass_fields__
            )
        )

    def __sub__(self, other: "Usage") -> "Usage":
        return Usage(
            *(
                getattr(self, name) - getattr(other, name)
                for name in self.__dataclass_fields__
            )
        )


@dataclass(frozen=True)
class Snapshot:
    """The tracker's totals at one moment, to measure the phases of a run."""

    usage_by_model: Mapping[str, Usage]
    requests: int


@dataclass(frozen=True)
class PhaseUsage:
    """What one phase of a run used: the difference between two snapshots."""

    usage_by_model: Mapping[str, Usage]
    requests: int
    cost_usd: Decimal


def parse_usage(body: Mapping[str, Any]) -> Usage:
    """Read token usage from a Chat Completions, Responses or Embeddings body."""
    usage: Mapping[str, Any] = body.get("usage") or {}
    details: Mapping[str, Any] = (
        usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    )
    output_details: Mapping[str, Any] = (
        usage.get("completion_tokens_details")
        or usage.get("output_tokens_details")
        or {}
    )
    reasoning = int(output_details.get("reasoning_tokens") or 0)
    return Usage(
        input_tokens=int(usage.get("prompt_tokens", usage.get("input_tokens", 0))),
        cached_input_tokens=int(details.get("cached_tokens") or 0),
        output_tokens=int(
            usage.get("completion_tokens", usage.get("output_tokens", 0))
        ),
        cache_write_tokens=int(details.get("cache_write_tokens") or 0),
        reasoning_tokens=reasoning,
        responses=1 if usage else 0,
        responses_with_reasoning=1 if reasoning else 0,
    )


def token_metrics(prefix: str, usage: Usage) -> dict[str, float]:
    """A model's token counts as MLflow metrics named "<prefix>.<count>"."""
    return {
        f"{prefix}.{name}": getattr(usage, name) for name in usage.__dataclass_fields__
    }


def reasoning_text(usage: Usage) -> str:
    """Reasoning tokens and responses for a terminal line, e.g. " (12 reasoning,
    in 3 of 5 responses)"; empty without output tokens (embeddings)."""
    if not usage.output_tokens:
        return ""
    return (
        f" ({usage.reasoning_tokens} reasoning, in {usage.responses_with_reasoning} "
        f"of {usage.responses} responses)"
    )


# Request settings that choose how long OpenAI keeps written input in its prompt
# cache: "ttl" (in prompt_cache_options or on a cache breakpoint) and the older
# models' "prompt_cache_retention" ("in_memory" is the default, "24h" costs more).
_CACHE_RETENTION_KEYS = frozenset({"ttl", "prompt_cache_retention"})
_DEFAULT_RETENTION = "in_memory"


def _retention_settings(value: object) -> Generator[tuple[str, object]]:
    """Every cache-retention key in a JSON request body, at any depth.

    Only keys are matched, never text: a prompt mentioning "ttl" doesn't count.
    """
    if isinstance(value, dict):
        for key, item in cast(dict[str, object], value).items():
            if key in _CACHE_RETENTION_KEYS:
                yield key, item
            yield from _retention_settings(item)
    elif isinstance(value, list):
        for item in cast(list[object], value):
            yield from _retention_settings(item)


def check_cache_settings(body: Mapping[str, object]) -> None:
    """Refuse a request that asks for a cache retention without a configured price."""
    for key, value in _retention_settings(dict(body)):
        if value in PRICED_CACHE_TTLS or value == _DEFAULT_RETENTION:
            continue
        raise BudgetExceededError(
            f"Request asks for prompt-cache {key}={value!r}, which has no configured "
            "price; request not sent."
        )


def cache_write_rate(price: Price) -> Decimal:
    """The write rate, or an estimate that errs high when the model has none."""
    if price.cache_write is not None:
        return price.cache_write
    return price.input * UNPRICED_CACHE_WRITE_MULTIPLIER


def cost_usd(usage: Usage, price: Price) -> Decimal:
    """Exact cost (Decimal arithmetic: no binary rounding noise, see settings.Price).

    Cache writes are not an extra fee: written tokens are input tokens billed at
    the write rate instead of the input rate (OpenAI's prompt caching guide).
    """
    plain = usage.input_tokens - usage.cached_input_tokens - usage.cache_write_tokens
    return (
        plain * price.input
        + usage.cached_input_tokens * price.cached_input
        + usage.cache_write_tokens * cache_write_rate(price)
        + usage.output_tokens * price.output
    ) / 1_000_000


class UsageTracker:
    def __init__(
        self,
        prices: Mapping[str, Price],
        budget_usd: Decimal,
        clock: Callable[[], float] = time.perf_counter,  # tests pass a fake clock
    ) -> None:
        self.prices = prices
        self.budget_usd = budget_usd
        self.clock = clock
        self.usage_by_model: dict[str, Usage] = {}
        self.requests = 0
        self.timings: list[RequestTiming] = []  # every answered request, in order
        # Usage and request counts of labelled work (see usage_label), per model.
        self.usage_by_label: dict[str, dict[str, Usage]] = {}
        self.requests_by_label: dict[str, int] = {}
        # Models that reported cache writes without a write price: their cost so far
        # is an estimate that errs high, and no further request for them is sent.
        self.unpriced_cache_writes: set[str] = set()

    def label_cost(self, label: str) -> Decimal:
        """Exact cost of the requests made under `label`."""
        return sum(
            (
                cost_usd(usage, self.prices[model])
                for model, usage in self.usage_by_label.get(label, {}).items()
            ),
            Decimal(0),
        )

    def seconds_since(self, start: int) -> float:
        """Total request time of the timings recorded after the first `start` ones.

        For a step whose requests run one after another (the app's answer step), this
        is the time spent waiting for OpenAI, retries included.
        """
        return sum(timing.seconds for timing in self.timings[start:])

    def cost_of(self, model: str) -> Decimal:
        return cost_usd(self.usage_by_model.get(model, Usage()), self.prices[model])

    @property
    def spent_usd(self) -> Decimal:
        return sum((self.cost_of(model) for model in self.usage_by_model), Decimal(0))

    def check_budget(self) -> None:
        if self.spent_usd >= self.budget_usd:
            raise BudgetExceededError(
                f"Budget of ${self.budget_usd:f} reached "
                f"(spent ${self.spent_usd:f}); request not sent."
            )

    def check_price(self, model: str) -> None:
        if model not in self.prices:
            # Fail closed: an unpriced model would make the budget meaningless.
            raise BudgetExceededError(f"No price configured for model {model!r}.")

    def check_cache_writes(self, model: str) -> None:
        if model in self.unpriced_cache_writes:
            raise BudgetExceededError(
                f"{model} reported prompt-cache writes, but no cache-write price is "
                "configured; they were counted at "
                f"{UNPRICED_CACHE_WRITE_MULTIPLIER}x the input rate. Request not sent."
            )

    def check_request(self, model: str, body: Mapping[str, object]) -> None:
        """Run before sending: refuse what can't be priced, then check the budget."""
        self.check_price(model)
        self.check_cache_writes(model)
        check_cache_settings(body)
        self.check_budget()

    def record(self, model: str, body: Mapping[str, Any]) -> None:
        """Add up a paid response's usage (see the module docstring).

        Only a model without any price is refused, since nothing could be counted;
        its requests are refused before sending, so a response can't get here.
        """
        self.check_price(model)
        usage = parse_usage(body)
        if usage.cache_write_tokens and self.prices[model].cache_write is None:
            self.unpriced_cache_writes.add(model)  # the next request is refused
        self.usage_by_model[model] = self.usage_by_model.get(model, Usage()) + usage
        self.requests += 1
        label = usage_label.get()
        if label is not None:
            per_model = self.usage_by_label.setdefault(label, {})
            per_model[model] = per_model.get(model, Usage()) + usage
            self.requests_by_label[label] = self.requests_by_label.get(label, 0) + 1

    def snapshot(self) -> Snapshot:
        return Snapshot(dict(self.usage_by_model), self.requests)  # a copy

    def since(self, start: Snapshot) -> PhaseUsage:
        """Usage and exact cost since `start` (per model, models unused since left out)."""
        used = {
            model: usage - start.usage_by_model.get(model, Usage())
            for model, usage in self.usage_by_model.items()
        }
        used = {model: usage for model, usage in used.items() if usage != Usage()}
        cost = sum(
            (cost_usd(usage, self.prices[model]) for model, usage in used.items()),
            Decimal(0),
        )
        return PhaseUsage(used, self.requests - start.requests, cost)

    def summary(self) -> dict[str, float]:
        """Flat numbers for MLflow: tokens and cost per model, plus totals.

        MLflow stores metrics as floats, so the exact costs become floats only here;
        the token counts (integers) stay exact.
        """
        result: dict[str, float] = {
            "requests": self.requests,
            "cost_usd_total": float(self.spent_usd),
        }
        for model, usage in self.usage_by_model.items():
            result.update(token_metrics(model, usage))
            result[f"{model}.cost_usd"] = float(self.cost_of(model))
        result["models_with_unpriced_cache_writes"] = len(self.unpriced_cache_writes)
        return result

    def report_lines(self) -> list[str]:
        """Exact costs for the terminal: every digit, no rounding, no float noise."""
        lines = [
            f"{model}: {usage.input_tokens} input tokens "
            f"({usage.cached_input_tokens} cached, {usage.cache_write_tokens} written "
            f"to cache), {usage.output_tokens} output tokens{reasoning_text(usage)}, "
            f"${self.cost_of(model):f}"
            + (
                " (estimate: no cache-write price)"
                if model in self.unpriced_cache_writes
                else ""
            )
            for model, usage in self.usage_by_model.items()
        ]
        lines.append(f"requests: {self.requests}, total cost: ${self.spent_usd:f}")
        return lines

    # HTTP hooks. The model comes from the request body, which every OpenAI call has.

    @staticmethod
    def _body_of(request: httpx.Request) -> dict[str, object]:
        """The request's JSON object, or {} (then it has no model and is refused)."""
        try:
            body: object = json.loads(request.content)
        except (httpx.RequestNotRead, ValueError):  # streamed or non-JSON body
            return {}
        return cast(dict[str, object], body) if isinstance(body, dict) else {}

    @classmethod
    def _model_of(cls, request: httpx.Request) -> str:
        """The request's model, or "" if the body has none (then it is refused)."""
        model = cls._body_of(request).get("model")
        return model if isinstance(model, str) else ""

    def _on_request(self, request: httpx.Request) -> None:
        self.check_request(self._model_of(request), self._body_of(request))
        # Only requests that passed the checks are timed: refused ones aren't sent.
        request.extensions[_SENT_AT] = self.clock()

    def _record_response(self, response: httpx.Response) -> None:
        request = response.request
        sent_at = request.extensions.get(_SENT_AT)
        if isinstance(sent_at, float):
            self.timings.append(
                RequestTiming(
                    self._model_of(request),
                    self.clock() - sent_at,
                    response.status_code,
                )
            )
        if response.is_success:
            self.record(self._model_of(request), response.json())

    def _on_response(self, response: httpx.Response) -> None:
        response.read()
        self._record_response(response)

    async def _on_request_async(self, request: httpx.Request) -> None:
        self._on_request(request)

    async def _on_response_async(self, response: httpx.Response) -> None:
        await response.aread()
        self._record_response(response)

    # `transport` replaces the network layer; tests use it to fake OpenAI offline.

    def http_client(
        self, timeout: float, transport: httpx.BaseTransport | None = None
    ) -> httpx.Client:
        return httpx.Client(
            timeout=timeout,
            transport=transport,
            event_hooks={
                "request": [self._on_request],
                "response": [self._on_response],
            },
        )

    def async_http_client(
        self, timeout: float, transport: httpx.AsyncBaseTransport | None = None
    ) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=timeout,
            transport=transport,
            event_hooks={
                "request": [self._on_request_async],
                "response": [self._on_response_async],
            },
        )
