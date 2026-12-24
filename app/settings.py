"""Settings: defaults for this machine < .env < real environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "ollama"              # ollama | gemini | claude
    ollama_url: str = "http://127.0.0.1:11435"
    ollama_model: str = "qwen3-vl:8b-instruct"
    ollama_models: str = r"E:\manga-tools\ollama\models"
    ollama_num_ctx: int = 8192
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-5-6"

    comfyui_url: str = "http://127.0.0.1:8188"
    comfyui_dir: str = r"E:\ComfyUI"
    checkpoint: str = "animagine-xl-3.1.safetensors"
    controlnet: str = "controlnet-union-sdxl-1.0.safetensors"

    face_model: str = r"E:\manga-tools\models\anime_face_detection\face_detect_v1.4_s.onnx"
    hf_home: str = r"E:\manga-tools\huggingface"
    output_dir: str = "output"

    def __repr__(self) -> str:                # never let a key reach a log or a traceback
        return "Settings(…)"

    @property
    def output_path(self) -> Path:
        return (ROOT / self.output_dir).resolve()


def read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    pairs = (line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines()
             if "=" in line and not line.lstrip().startswith("#"))
    return {key.strip(): value.strip().strip('"') for key, value in pairs}


def load_settings(env_file: Path = ROOT / ".env") -> Settings:
    values = {**read_env_file(env_file), **os.environ}
    chosen = {}
    for field in fields(Settings):
        raw = values.get(field.name.upper(), "")
        if raw:                               # an empty value in .env means "use the default"
            chosen[field.name] = int(raw) if isinstance(field.default, int) else raw
    return Settings(**chosen)
