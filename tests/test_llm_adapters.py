import json

import httpx
import pytest

from adapters.llm.cloud import Claude, Gemini
from adapters.llm.ollama import Ollama
from adapters.llm.schema import simple_schema
from app.settings import Settings, load_settings
from core.domain import BeatSheet
from core.ports import InvalidOutput, PortError, Prompt
from tests.samples import BEATS

PROMPT = Prompt("system", "user")


def server(reply, status=200, seen=None):
    def handle(request):
        if seen is not None:
            seen.append((request, json.loads(request.content)))
        return httpx.Response(status, json=reply)
    return httpx.Client(transport=httpx.MockTransport(handle))


def test_schema_has_no_references_and_every_field_is_required():
    schema = simple_schema(BeatSheet)
    assert "$ref" not in json.dumps(schema) and "$defs" not in schema
    beat = schema["properties"]["beats"]["items"]
    assert beat["required"] == list(beat["properties"])
    assert "angry" in beat["properties"]["emotion"]["enum"]


def test_ollama_sends_the_schema_as_grammar_and_parses_the_answer():
    seen = []
    reply = {"message": {"content": json.dumps(BEATS)}, "prompt_eval_count": 10, "eval_count": 5}
    result = Ollama("http://x", "qwen", client=server(reply, seen=seen)).complete(PROMPT, BeatSheet)
    assert result.value.title == "The Key" and (result.tokens_in, result.tokens_out) == (10, 5)
    assert seen[0][1]["format"] == simple_schema(BeatSheet)


def test_ollama_errors():
    with pytest.raises(InvalidOutput, match="cut off"):
        Ollama("http://x", "q", client=server({"message": {"content": "{"}, "done_reason": "length"})).complete(
            PROMPT, BeatSheet)
    with pytest.raises(InvalidOutput, match="beats"):
        Ollama("http://x", "q", client=server({"message": {"content": '{"title": "x"}'}})).complete(PROMPT, BeatSheet)
    with pytest.raises(PortError, match="ollama pull"):
        Ollama("http://x", "q", client=server({}, 404)).complete(PROMPT, BeatSheet)


def test_cloud_adapters_never_put_the_key_in_the_url_or_errors():
    seen, text = [], json.dumps(BEATS)
    gemini = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    claude = {"content": [{"type": "text", "text": f"```json\n{text}\n```"}]}
    assert Gemini("SECRET", "g", server(gemini, seen=seen)).complete(PROMPT, BeatSheet).value.title == "The Key"
    assert Claude("SECRET", "c", server(claude, seen=seen)).complete(PROMPT, BeatSheet).value.title == "The Key"
    assert all("SECRET" not in str(request.url) for request, _ in seen)
    with pytest.raises(PortError) as error:
        Gemini("SECRET", "g", server({}, 500)).complete(PROMPT, BeatSheet)
    assert "SECRET" not in str(error.value)


def test_settings(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OLLAMA_NUM_CTX=4096\nOLLAMA_MODEL=\n# comment\nGEMINI_API_KEY=SECRET\n", encoding="utf-8")
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    settings = load_settings(env)
    assert settings.ollama_num_ctx == 4096 and settings.ollama_model == Settings().ollama_model
    assert "SECRET" not in repr(settings)
