"""Startup self-check: what can this machine actually do right now? (Phase 6)

Shown as a banner in the UI and returned by GET /api/selfcheck. Each item is "ok", "warn" (works,
but degraded, e.g. mock images) or "error" (configured but broken, e.g. ComfyUI set but not answering),
with a one-line hint on how to fix it. Nothing here ever reports a secret: only whether a key is set.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from typing import Any

import httpx

from .config import Settings
from .providers.base import ImageProvider, LLMProvider


def _item(name: str, status: str, detail: str, hint: str = "", **extra: Any) -> dict[str, Any]:
    return {"name": name, "status": status, "detail": detail, "hint": hint, **extra}


def check_llm(settings: Settings, llm: LLMProvider) -> dict[str, Any]:
    model = getattr(llm, "model", "") or ""
    if llm.name == "mock":
        return _item("LLM", "warn", "mock (no AI calls; offline demo agents)",
                     "Set ANTHROPIC_API_KEY / GEMINI_API_KEY / OPENAI_* or OLLAMA_MODEL in .env", provider="mock")
    if llm.name == "ollama":
        try:
            tags = httpx.get(f"{settings.ollama_url}/api/tags", timeout=3).json().get("models", [])
        except (httpx.HTTPError, ValueError):
            return _item("LLM", "error", f"Ollama not answering at {settings.ollama_url}",
                         "Start it: python scripts/tasks.py ollama", provider="ollama", model=model)
        names = {t.get("name") for t in tags}
        if model not in names:
            return _item("LLM", "error", f"Ollama has no model '{model}'",
                         f"ollama pull {model} (with OLLAMA_HOST pointing at that server)", provider="ollama",
                         model=model)
        return _item("LLM", "ok", f"Ollama, {model} (local, $0)", provider="ollama", model=model)
    return _item("LLM", "ok", f"{llm.name}, {model} (API key set)", provider=llm.name, model=model)


def check_images(image: ImageProvider) -> list[dict[str, Any]]:
    if image.name == "mock":
        return [_item("Image model", "warn", "mock images (placeholders)",
                      "Start ComfyUI: python scripts/tasks.py comfyui (see SETUP_COMFYUI.md)", provider="mock")]
    info = image.describe()
    if image.name != "comfyui":
        return [_item("Image model", "ok", image.name, provider=image.name)]
    if "error" in info:
        return [_item("Image model", "error", f"ComfyUI not answering ({info['error'][:120]})",
                      "Start ComfyUI: python scripts/tasks.py comfyui", provider="comfyui")]
    items = [_item("Image model", "ok", f"ComfyUI, {', '.join(info.get('checkpoints', [])[:1]) or 'no checkpoint'}",
                   provider="comfyui")]
    for key, label, hint in (("ipadapter_ready", "IP-Adapter (character references)", "scripts/download_comfyui_models.py"),
                             ("controlnet_ready", "ControlNet (storyboard layouts)", "scripts/download_comfyui_models.py"),
                             ("regional_ready", "Regional two-character panels", "update ComfyUI_IPAdapter_plus")):
        items.append(_item(label, "ok" if info.get(key) else "warn", "ready" if info.get(key) else "missing", hint))
    loras = info.get("loras") or []
    items.append(_item("Character LoRAs in ComfyUI", "ok", f"{len(loras)} installed", loras=loras[:10]))
    return items


def check_gpu() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return _item("GPU", "warn", "no NVIDIA GPU found (mock images / cloud only)")
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        name, total, used = (p.strip() for p in out.split(","))
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return _item("GPU", "warn", "nvidia-smi did not answer")
    status = "ok" if int(total) >= 7500 else "warn"
    return _item("GPU", status, f"{name}, {int(total)} MiB ({int(used)} MiB in use)",
                 "" if status == "ok" else "SDXL needs ~8 GB VRAM", vram_total_mib=int(total), vram_used_mib=int(used))


def check_tools(settings: Settings) -> list[dict[str, Any]]:
    from .training.lora import kohya_available
    from .vision import faces

    items = []
    kohya = kohya_available(settings)
    items.append(_item("LoRA training", "ok" if kohya else "warn",
                       "kohya sd-scripts installed" if kohya else "mock trainer only",
                       "" if kohya else "See CLOUD_TRAINING.md / tools/sd-scripts"))
    name = faces.detector_name()
    items.append(_item("Face detector", "ok" if name == "yolo" else "warn", name,
                       "" if name == "yolo" else "pip install onnxruntime (YOLO anime faces, 90% vs 20% found)"))
    try:
        import transformers  # noqa: F401
        clip = settings.consistency_scorer != "off"
    except ImportError:
        clip = False
    items.append(_item("Consistency score (CLIP)", "ok" if clip else "warn", "CLIP" if clip else "simple fallback",
                       "" if clip else "pip install -r requirements-ai.txt"))
    return items


def run_selfcheck(settings: Settings, llm: LLMProvider, image: ImageProvider) -> dict[str, Any]:
    started = time.monotonic()
    items = [check_llm(settings, llm), *check_images(image), check_gpu(), *check_tools(settings)]
    worst = "error" if any(i["status"] == "error" for i in items) else (
        "warn" if any(i["status"] == "warn" for i in items) else "ok")
    return {"status": worst, "items": items, "checked_at": time.time(),
            "seconds": round(time.monotonic() - started, 2)}
