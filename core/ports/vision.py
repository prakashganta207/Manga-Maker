"""VisionPort: images + question in, typed review out (the Editor, stage 6, uses it)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

from core.ports.llm import LLMResult

T = TypeVar("T", bound=BaseModel)


class VisionPort(ABC):
    @abstractmethod
    def review(self, images: list[bytes], question: str, schema: type[T]) -> LLMResult[T]:
        """Look at the images (PNG bytes) and answer with an instance of `schema`."""

    def release(self) -> None:
        """Give the GPU memory back."""
