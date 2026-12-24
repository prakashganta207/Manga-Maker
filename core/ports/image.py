"""ImagePort: a generation request in, one image out.

The request says *what* is needed (prompt, references, layout hint), never *how* a tool does it.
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


@dataclass(frozen=True)
class ControlHint:
    """Line art whose layout the drawing should follow."""

    lineart: bytes
    strength: float = 0.5
    end: float = 0.6                 # stop following it after this share of the steps


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    negative: str
    width: int
    height: int
    seed: int
    steps: int = 28
    references: list[Reference] = field(default_factory=list)
    control: ControlHint | None = None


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
