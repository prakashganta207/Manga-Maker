"""The only place that knows which adapter stands behind which port."""

from __future__ import annotations

from adapters.image.comfyui import ComfyUI
from adapters.llm.cloud import Claude, Gemini
from adapters.llm.ollama import Ollama
from adapters.storage.files import FileStorage
from adapters.vision.clip import ClipLikeness
from adapters.vision.faces import YoloFaces
from app.services import Service, comfyui_service, ollama_service
from app.settings import Settings
from core.pipeline.orchestrator import Tools
from core.ports import ImagePort, ImageRequest, ImageResult, LLMPort, Prompt
from render.page import PageRenderer


class ServedLLM(LLMPort):
    """Starts the program behind a language model at the first question and stops it on release."""

    def __init__(self, model: LLMPort, service: Service):
        self.model, self.service = model, service

    def complete(self, prompt: Prompt, schema):
        self.service.start()
        return self.model.complete(prompt, schema)

    def release(self) -> None:
        self.model.release()
        self.service.stop()


class ServedImages(ImagePort):
    """The same for the image model."""

    def __init__(self, model: ImagePort, service: Service):
        self.model, self.service = model, service

    def generate(self, request: ImageRequest) -> ImageResult:
        self.service.start()
        return self.model.generate(request)

    def lineart(self, png: bytes) -> ImageResult:
        self.service.start()
        return self.model.lineart(png)

    def release(self) -> None:
        self.model.release()
        self.service.stop()


def language_model(s: Settings) -> LLMPort:
    if s.llm_provider == "ollama":
        return ServedLLM(Ollama(s.ollama_url, s.ollama_model), ollama_service(s))
    if s.llm_provider == "gemini":
        return Gemini(s.gemini_api_key, s.gemini_model)
    if s.llm_provider == "claude":
        return Claude(s.anthropic_api_key, s.anthropic_model)
    raise ValueError(f"LLM_PROVIDER must be ollama, gemini or claude, not '{s.llm_provider}'")


def build_tools(s: Settings) -> Tools:
    return Tools(llm=language_model(s), images=ServedImages(ComfyUI(s.comfyui_url, s.checkpoint), comfyui_service(s)),
                 storage=FileStorage(s.output_path), likeness=ClipLikeness(s.clip_model),
                 detector=YoloFaces(s.face_model), renderer=PageRenderer())
