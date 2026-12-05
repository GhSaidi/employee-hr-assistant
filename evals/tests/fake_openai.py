"""A fake OpenAI API for tests: answers locally and records every request."""

import json
from typing import Any

import httpx2 as httpx  # the HTTP library openai 3.x is built on

USAGE = {
    "prompt_tokens": 100,
    "completion_tokens": 20,
    "total_tokens": 120,
    "prompt_tokens_details": {"cached_tokens": 40},
}


KEY_FRAGMENT = "sk-fake-****9876"  # what an OpenAI 401 message might quote


class FakeOpenAI:
    def __init__(
        self, fail_models: frozenset[str] = frozenset(), unauthorized: bool = False
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.fail_models = fail_models
        self.unauthorized = unauthorized

    def handle(self, request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] = json.loads(request.content)
        self.requests.append(body)
        if self.unauthorized:
            message = f"Incorrect API key provided: {KEY_FRAGMENT}."
            return httpx.Response(
                401, json={"error": {"message": message, "type": "invalid_request"}}
            )
        if body.get("model") in self.fail_models:
            return httpx.Response(
                400, json={"error": {"message": "Unsupported parameter", "type": "x"}}
            )
        if request.url.path.endswith("/embeddings"):
            raw_input: Any = body["input"]
            count = len(raw_input) if isinstance(raw_input, list) else 1  # pyright: ignore[reportUnknownArgumentType]  # JSON list
            inputs = range(count)
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": body["model"],
                    "data": [
                        {
                            "object": "embedding",
                            "index": i,
                            "embedding": [0.1, 0.2, 0.3],
                        }
                        for i in inputs
                    ],
                    "usage": {"prompt_tokens": 8, "total_tokens": 8},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"ok": true}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": USAGE,
            },
        )

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def last(self, model: str) -> dict[str, Any]:
        return [r for r in self.requests if r.get("model") == model][-1]
