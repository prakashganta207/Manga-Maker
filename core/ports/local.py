"""Small helpers the pipeline needs that are not an LLM, a vision LLM, an image model or storage."""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.domain import Box, Chapter, Page


class Likeness(ABC):
    """How much does a drawing look like a character's references? 1.0 = the same picture."""

    @abstractmethod
    def score(self, png: bytes, references: list[bytes]) -> float: ...


class FaceDetector(ABC):
    @abstractmethod
    def faces(self, png: bytes) -> list[Box]:
        """Faces as fractions of the image, biggest first."""


class Renderer(ABC):
    """Layout and lettering: plain code, no AI (render/)."""

    @abstractmethod
    def crop(self, png: bytes, box: Box) -> bytes: ...

    @abstractmethod
    def brightness(self, png: bytes, box: Box) -> float:
        """Average tone of a part of the picture: 0 = black, 1 = white."""

    @abstractmethod
    def place_bubbles(self, page: Page, art: dict[int, bytes], faces: dict[int, list[Box]]) -> list[str]:
        """Fill in every bubble's geometry. `art` and `faces` are keyed by panel number. Returns notes
        about compromises, such as a bubble that had to cover part of a face."""

    @abstractmethod
    def page(self, page: Page, art: dict[int, bytes], faces: dict[int, list[Box]], title: str = "") -> bytes: ...

    @abstractmethod
    def export(self, chapter: Chapter, pages: list[bytes]) -> dict[str, bytes]:
        """File type ("pdf", "cbz") -> content."""
