"""Optional cloud models, used only when LLM_PROVIDER asks for them and a key is in .env.

Not tested against the live services in v2 yet (this machine has no key); the tests use a fake server.
"""

from __future__ import annotations

import json

import httpx

from adapters.llm.schema import parse, simple_schema
from core.ports import LLMPort, LLMResult, PortError, Prompt


def _post(http: httpx.Client, name: str, url: str, headers: dict, body: dict) -> dict:
    try:
        response = http.post(url, headers=headers, json=body)
    except httpx.HTTPError as error:
        raise PortError(f"Cannot reach {name}: {type(error).__name__}") from error
    if response.status_code >= 400:
        raise PortError(f"{name} error {response.status_code}: {response.text[:300]}")
    return response.json()


class Gemini(LLMPort):
    def __init__(self, key: str, model: str, client: httpx.Client | None = None):
        self._key, self.model, self.http = key, model, client or httpx.Client(timeout=300)

    def complete(self, prompt: Prompt, schema):
        body = {"systemInstruction": {"parts": [{"text": prompt.system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt.user}]}],
                "generationConfig": {"temperature": prompt.temperature, "responseMimeType": "application/json",
                                     "responseJsonSchema": simple_schema(schema)}}
        # The key goes in a header, never in the URL: URLs end up in logs and error messages.
        data = _post(self.http, "Gemini", "https://generativelanguage.googleapis.com/v1beta/models/"
                     f"{self.model}:generateContent", {"x-goog-api-key": self._key}, body)
        parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        usage = data.get("usageMetadata", {})
        return LLMResult(parse("".join(p.get("text", "") for p in parts), schema), self.model,
                         usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0))


class Claude(LLMPort):
    def __init__(self, key: str, model: str, client: httpx.Client | None = None):
        self._key, self.model, self.http = key, model, client or httpx.Client(timeout=300)

    def complete(self, prompt: Prompt, schema):
        body = {"model": self.model, "max_tokens": 8192,
                "system": f"{prompt.system}\n\nAnswer with one JSON object only, matching this schema:\n"
                          f"{json.dumps(simple_schema(schema))}",
                "messages": [{"role": "user", "content": prompt.user}]}
        data = _post(self.http, "Claude", "https://api.anthropic.com/v1/messages",
                     {"x-api-key": self._key, "anthropic-version": "2023-06-01"}, body)
        text = "".join(block.get("text", "") for block in data.get("content", []))
        usage = data.get("usage", {})
        return LLMResult(parse(text, schema), self.model, usage.get("input_tokens", 0),
                         usage.get("output_tokens", 0))
