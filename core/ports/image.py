"""ImagePort: a generation request in, one image out.

The request says *what* is needed (prompt, references, a picture to start from), never *how* a tool does it.
Images cross this border as PNG bytes, so core/ needs no imaging library.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Region:
    """A vertical slice of the panel, in fractions of its width."""

    left: float
    right: float


@dataclass(frozen=True)
class Reference:
    """A character picture the drawing should resemble."""

    image: bytes
    weight: float = 0.6
    region: Region | None = None     # only steer this part (two-character panels)
    prompt: str = ""                 # tags that apply only inside the region
    begin: float = 0.0               # 0.2 = the prompt alone decides the first 20 percent of the drawing


@dataclass(frozen=True)
class Start:
    """Begin from this picture instead of from pure noise ("image to image")."""

    image: bytes
    change: float = 0.5              # 0 = keep it exactly, 1 = ignore it


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    negative: str
    width: int
    height: int
    seed: int
    steps: int = 28
    references: list[Reference] = field(default_factory=list)
    start: Start | None = None


@dataclass(frozen=True)
class ImageResult:
    png: bytes
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


class ImagePort(ABC):
    @abstractmethod
    def generate(self, request: ImageRequest) -> ImageResult:
        """Draw one image. Raises PortError."""

    @abstractmethod
    def lineart(self, png: bytes) -> ImageResult:
        """Extract clean black-on-white line art from a drawing."""

    def release(self) -> None:
        """Give the GPU memory back."""
