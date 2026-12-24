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
    def place_bubbles(self, page: Page, art: dict[int, bytes], faces: dict[int, list[Box]]) -> None:
        """Fill in every bubble's geometry. `art` and `faces` are keyed by panel number."""

    @abstractmethod
    def page(self, page: Page, art: dict[int, bytes], title: str = "") -> bytes: ...

    @abstractmethod
    def export(self, chapter: Chapter, pages: list[bytes]) -> dict[str, bytes]:
        """File name -> content for the PDF and CBZ."""
