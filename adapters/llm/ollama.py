"""Local language model through Ollama's native API.

Three settings matter for a small local model:
- `format` = our JSON schema. Ollama turns it into a grammar and only allows tokens that fit it
  ("constrained decoding"), so an 8B model cannot forget a bracket or invent an enum value.
- `num_ctx` = the context window. The default silently cuts off long prompts.
- `keep_alive` = how long the model stays in VRAM. The image model needs that memory next.
"""

from __future__ import annotations

import base64
import json

import httpx

from adapters.llm.schema import parse, simple_schema
from core.ports import InvalidOutput, LLMPort, LLMResult, PortError, Prompt, VisionPort

MAX_ANSWER_TOKENS = 4096     # a model that got stuck stops here instead of filling the whole context


class Ollama(LLMPort, VisionPort):
    def __init__(self, url: str, model: str, num_ctx: int = 8192, client: httpx.Client | None = None):
        self.url, self.model, self.num_ctx = url.rstrip("/"), model, num_ctx
        self.http = client or httpx.Client(timeout=600)

    def complete(self, prompt: Prompt, schema):
        return self._chat(prompt.system, prompt.user, schema, prompt.temperature)

    def review(self, images: list[bytes], question: str, schema):
        return self._chat("You review manga drawings.", question, schema, 0.2, images)

    def _chat(self, system: str, user: str, schema, temperature: float, images: list[bytes] = ()) -> LLMResult:
        shape = simple_schema(schema)
        message = {"role": "user", "content": user}
        if images:
            message["images"] = [base64.b64encode(image).decode() for image in images]
        body = {
            "model": self.model,
            # The grammar enforces the shape; the schema in the prompt explains what each field means.
            "messages": [{"role": "system", "content": f"{system}\n\nAnswer with one JSON object that matches "
                                                       f"this schema:\n{json.dumps(shape)}"}, message],
            "format": shape, "stream": False, "keep_alive": "5m",
            "options": {"num_ctx": self.num_ctx, "num_predict": MAX_ANSWER_TOKENS, "temperature": temperature},
        }
        try:
            response = self.http.post(f"{self.url}/api/chat", json=body)
        except httpx.HTTPError as error:
            raise PortError(f"Cannot reach Ollama at {self.url}: {error}") from error
        if response.status_code == 404:
            raise PortError(f"Ollama has no model '{self.model}'. Run: ollama pull {self.model}")
        if response.status_code >= 400:
            raise PortError(f"Ollama error {response.status_code}: {response.text[:300]}")
        data = response.json()
        text = data["message"]["content"]
        if data.get("done_reason") == "length":
            raise InvalidOutput("The answer was too long and got cut off. Be shorter.", text)
        return LLMResult(parse(text, schema), self.model, data.get("prompt_eval_count", 0),
                         data.get("eval_count", 0))

    def release(self) -> None:
        """keep_alive 0 with no messages = unload the model now."""
        try:
            self.http.post(f"{self.url}/api/chat", json={"model": self.model, "messages": [], "keep_alive": 0})
        except httpx.HTTPError:
            pass                  # Ollama is not running, so it holds no memory either
