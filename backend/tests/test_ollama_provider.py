"""Ollama provider (Phase 6): native /api/chat with schema-constrained output, tested with a fake server."""

import json

import httpx
import pytest
from PIL import Image

from app.config import Settings
from app.providers.base import ImageInput, ProviderError, TokenUsage
from app.providers.factory import get_llm_provider, resolve_llm_name
from app.providers.ollama_llm import OllamaLLMProvider

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer", "minimum": 0}}, "required": ["a"]}


def fake(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_ollama_request_shape_and_usage():
    def handler(request):
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        assert body["format"]["properties"]["a"] == {"type": "integer"}  # unsupported keys stripped
        assert body["stream"] is False and body["options"]["num_ctx"] == 8192
        assert "JSON Schema" in body["messages"][0]["content"]
        return httpx.Response(200, json={"model": "qwen3-vl:8b", "message": {"content": '{"a": 1}'},
                                         "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 4})

    provider = OllamaLLMProvider(Settings(ollama_model="qwen3-vl:8b", ollama_num_ctx=8192), client=fake(handler))
    response = provider.generate_json(system="s", user="u", schema=SCHEMA, task="t", context={})
    assert response.data == {"a": 1} and response.usage == TokenUsage(7, 4) and response.model == "qwen3-vl:8b"


def test_ollama_sends_images_with_labels(tmp_path):
    path = tmp_path / "p.png"
    Image.new("RGB", (64, 64), "white").save(path)

    def handler(request):
        user = json.loads(request.content)["messages"][1]
        assert len(user["images"]) == 1 and "Image 1: the panel" in user["content"]
        return httpx.Response(200, json={"message": {"content": "{}"}, "done_reason": "stop"})

    provider = OllamaLLMProvider(Settings(ollama_model="m"), client=fake(handler))
    provider.generate_json(system="s", user="u", schema={}, task="t", context={}, images=[ImageInput(path, "the panel")])


def test_ollama_retries_without_think_flag_and_reports_missing_model():
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "model does not support thinking"})
        return httpx.Response(404, json={"error": "model not found"})

    provider = OllamaLLMProvider(Settings(ollama_model="m"), client=fake(handler))
    with pytest.raises(ProviderError, match="ollama pull m"):
        provider.generate_json(system="s", user="u", schema={}, task="t", context={})
    assert len(calls) == 2


def test_ollama_cut_off_answer_is_an_error():
    handler = lambda r: httpx.Response(200, json={"message": {"content": '{"a":'}, "done_reason": "length"})
    provider = OllamaLLMProvider(Settings(ollama_model="m"), client=fake(handler))
    with pytest.raises(ProviderError, match="cut off"):
        provider.generate_json(system="s", user="u", schema={}, task="t", context={})


def test_auto_picks_ollama_only_when_a_model_is_set():
    assert resolve_llm_name(Settings()) == "mock"
    assert resolve_llm_name(Settings(ollama_model="qwen3-vl:8b")) == "ollama"
    assert resolve_llm_name(Settings(ollama_model="x", gemini_api_key="g")) == "gemini"
    assert isinstance(get_llm_provider(Settings(llm_provider="ollama", ollama_model="x")), OllamaLLMProvider)


def test_ollama_thinking_only_answer_names_the_fix():
    handler = lambda r: httpx.Response(200, json={"message": {"content": "", "thinking": "Okay, let's..."},
                                                  "done_reason": "length"})
    provider = OllamaLLMProvider(Settings(ollama_model="qwen3-vl:8b"), client=fake(handler))
    with pytest.raises(ProviderError, match="instruct"):
        provider.generate_json(system="s", user="u", schema={}, task="t", context={})


def test_local_llm_and_image_model_take_turns_on_the_gpu(tmp_path, settings, story):
    """With a local LLM, the Editor review unloads SDXL first and the LLM right after (8 GB card)."""
    from app.agents.pipeline import new_project, run_project
    from app.providers.mock_image import MockImageProvider
    from app.providers.mock_llm import MockLLMProvider

    events = []

    class LocalLLM(MockLLMProvider):
        def unload(self):
            events.append("llm-unload")

    class Image(MockImageProvider):
        def free_memory(self):
            events.append("image-free")

    settings.auto_approve = True
    run_project(new_project(story, "job", settings), settings=settings, job_dir=tmp_path, llm=LocalLLM(), image=Image())
    reviews = events.count("llm-unload")
    assert reviews >= 3 and events[0] == "llm-unload"          # unloaded before the sheets are drawn
    assert "image-free" in events
