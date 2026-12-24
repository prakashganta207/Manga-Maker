from __future__ import annotations

from core.domain import Box
from core.ports import FaceDetector, Likeness


class MockLikeness(Likeness):
    def __init__(self, value: float = 0.9):
        self.value = value

    def score(self, png: bytes, references: list[bytes]) -> float:
        return self.value


class MockFaces(FaceDetector):
    """Finds the head MockImage draws in the middle."""

    def faces(self, png: bytes) -> list[Box]:
        return [Box(x=0.38, y=0.3, w=0.24, h=0.4)]
