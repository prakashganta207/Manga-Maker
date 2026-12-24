"""Abstract interfaces. The pipeline only knows these; adapters/ plugs in the real tools."""

from core.ports.image import ImagePort, ImageRequest, ImageResult, Reference, Region, Start
from core.ports.llm import InvalidOutput, LLMPort, LLMResult, PortError, Prompt
from core.ports.local import FaceDetector, Likeness, Renderer
from core.ports.storage import Storage
from core.ports.vision import VisionPort

__all__ = [
    "FaceDetector", "ImagePort", "ImageRequest", "ImageResult", "InvalidOutput", "LLMPort",
    "LLMResult", "Likeness", "PortError", "Prompt", "Reference", "Region", "Renderer", "Start", "Storage",
    "VisionPort",
]
