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
        self,
        fail_models: frozenset[str] = frozenset(),
        unauthorized: bool = False,
        content: str = '{"ok": true}',  # what chat completions answer
        answer: str = "Staff get 20 days [1].",  # what the Responses API answers
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.fail_models = fail_models
        self.unauthorized = unauthorized
        self.content = content
        self.answer = answer

    def handle(self, request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] = json.loads(request.content)
        self.requests.append(body)
        self.paths.append(request.url.path)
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
        if request.url.path.endswith("/responses"):
            return httpx.Response(200, json=self.response_body(body["model"]))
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
                        "message": {"role": "assistant", "content": self.content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": USAGE,
            },
        )

    def response_body(self, model: str) -> dict[str, Any]:
        """A Responses API answer (what the app's generate_answer reads)."""
        return {
            "id": "resp-fake",
            "object": "response",
            "created_at": 0,
            "model": model,
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg-fake",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": self.answer, "annotations": []}
                    ],
                }
            ],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 300,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 30,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 330,
            },
        }

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def last(self, model: str) -> dict[str, Any]:
        return [r for r in self.requests if r.get("model") == model][-1]
