"""Fake tools for tests and offline runs: instant, free, and always the same answer."""

from adapters.mock.image import MockImage
from adapters.mock.llm import MockLLM, MockVision
from adapters.mock.local import MockFaces, MockLikeness
from adapters.mock.storage import MemoryStorage

__all__ = ["MemoryStorage", "MockFaces", "MockImage", "MockLLM", "MockLikeness", "MockVision"]
