"""Local LLM through Ollama's native API (https://ollama.com), e.g. Qwen3-VL on your own GPU.

Why not just the OpenAI-compatible endpoint? Ollama's native `/api/chat` lets us set three
things that matter a lot for small local models:
- `format` = the JSON Schema: Ollama turns the schema into a grammar and the model can only
  produce tokens that fit it ("constrained decoding"), so a 8B model can't wrap JSON in
  markdown, forget a bracket or invent a field type.
- `options.num_ctx`: the context window. Ollama's default (4k tokens) silently cuts off long
  prompts (story + beat sheet + schema), which makes the model answer about half a story.
- `keep_alive`: how long the model stays in VRAM after a call. A short value gives the 8 GB
  back to ComfyUI between Editor reviews.
Running locally costs $0; the token counts are still recorded for the budget counters.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from ..config import Settings
from .base import ImageInput, LLMProvider, LLMResponse, ProviderError, TokenUsage, encode_image
from .schema_utils import inline_refs, strip_unsupported


MAX_ANSWER_TOKENS = 4096   # the longest real answer (a 2-page plan) is ~1.6k tokens


class OllamaLLMProvider(LLMProvider):
    name = "ollama"

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        if not settings.ollama_model:
            raise ProviderError("OLLAMA_MODEL is not set (e.g. qwen3-vl:8b)")
        self.base_url = (settings.ollama_url or "http://127.0.0.1:11434").rstrip("/")
        self.model = settings.ollama_model
        self.num_ctx = settings.ollama_num_ctx
        self.keep_alive = settings.ollama_keep_alive
        # Local models on a laptop GPU are slow: a long page plan can take a few minutes.
        self.http = client or httpx.Client(timeout=900)

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        try:
            return self.http.post(f"{self.base_url}/api/chat", json=body)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Could not reach Ollama at {self.base_url}: {exc}") from exc

    @staticmethod
    def user_message(user: str, images: list[ImageInput] | None) -> dict[str, Any]:
        """Ollama attaches images to the message (no interleaved text), so the labels go in a list
        at the top of the text: "Image 1 = the panel, Image 2 = reference: Aya, happy"."""
        if not images:
            return {"role": "user", "content": user}
        labels = "\n".join(f"Image {n}: {img.label or img.path.name}" for n, img in enumerate(images, start=1))
        return {"role": "user", "content": f"The images, in order:\n{labels}\n\n{user}",
                "images": [encode_image(img.path)[1] for img in images]}

    def generate_json(self, *, system: str, user: str, schema: dict[str, Any],
                      task: str, context: dict[str, Any], images: list[ImageInput] | None = None) -> LLMResponse:
        clean = inline_refs(strip_unsupported(schema, close_objects=False))
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                # The schema also goes in the prompt: the grammar enforces the shape, but the field
                # descriptions in it tell the model what each field means.
                {"role": "system", "content": f"{system}\n\nReply with a single JSON object matching this "
                                              f"JSON Schema:\n{json.dumps(clean)}"},
                self.user_message(user, images),
            ],
            "format": clean,
            "stream": False,
            "think": False,  # reasoning models: skip the hidden "thinking" text (slow, not needed here)
            "keep_alive": self.keep_alive,
            # num_predict caps the answer length: a stuck model (looping, or "thinking" out loud) stops
            # after MAX_ANSWER_TOKENS instead of filling the whole context window for minutes.
            "options": {"num_ctx": self.num_ctx, "num_predict": MAX_ANSWER_TOKENS, "temperature": 0.4},
        }
        response = self._post(body)
        if response.status_code == 400 and "think" in response.text.lower():
            body.pop("think")  # older Ollama / models without a thinking switch
            response = self._post(body)
        if response.status_code == 404:
            raise ProviderError(f"Ollama has no model '{self.model}' (run: ollama pull {self.model})")
        if response.status_code >= 400:
            raise ProviderError(f"Ollama error {response.status_code}: {response.text[:300]}")

        data = response.json()
        message = data.get("message") or {}
        text = message.get("content") or ""
        if message.get("thinking") and not text.strip():
            # Seen with qwen3-vl:8b (the *Thinking* variant ignores think=false): it reasons until the cap.
            raise ProviderError(f"'{self.model}' only produced hidden reasoning; use a non-thinking (instruct) "
                                "model, e.g. qwen3-vl:8b-instruct")
        if data.get("done_reason") == "length":
            raise ProviderError("The model's answer was cut off (context/num_predict); raise OLLAMA_NUM_CTX")
        usage = TokenUsage(data.get("prompt_eval_count", 0) or 0, data.get("eval_count", 0) or 0)
        try:
            parsed: dict[str, Any] | str = json.loads(text)
        except json.JSONDecodeError:
            parsed = text  # the runner's parser strips ```json fences and reports real errors
        return LLMResponse(parsed, usage, data.get("model") or self.model)

    def unload(self) -> None:
        """Drop the model from VRAM now (before a big image job). Errors are ignored."""
        try:
            self.http.post(f"{self.base_url}/api/chat", json={"model": self.model, "messages": [],
                                                               "keep_alive": 0}, timeout=30)
        except httpx.HTTPError:
            pass
