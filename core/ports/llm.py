"""LLMPort: prompt in, typed object out."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class PortError(RuntimeError):
    """The outside tool failed (not running, timed out, out of memory). Asking again won't help."""


class InvalidOutput(ValueError):
    """The model answered, but not with a valid object. The caller can show it the error and retry."""

    def __init__(self, error: str, raw: str = ""):
        super().__init__(error)
        self.raw = raw


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str
    temperature: float = 0.4


@dataclass(frozen=True)
class LLMResult(Generic[T]):
    value: T
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0


class LLMPort(ABC):
    @abstractmethod
    def complete(self, prompt: Prompt, schema: type[T]) -> LLMResult[T]:
        """Return an instance of `schema`. Raises InvalidOutput or PortError."""

    def release(self) -> None:
        """Give the GPU memory back (the image model needs it next)."""
