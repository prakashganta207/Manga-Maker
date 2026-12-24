"""Does the person in the panel look like the character?

A whole panel is a bad thing to compare: a city behind the figure changes the score more than a wrong
haircut does. So each face found in the panel is cut out with its hair and shoulders and compared with
the character's portraits. In a panel with two people, every character gets the face that fits best.
"""

from __future__ import annotations

from itertools import combinations, permutations

from core.domain import Box, Character, HairTone, Panel, Series
from core.domain.enums import FAR_SHOTS
from core.ports import FaceDetector, Likeness, Renderer, Storage


TONES = {HairTone.black: 0.15, HairTone.grey: 0.5, HairTone.white: 0.85}
TONE_WEIGHT = 0.4


def head_box(face: Box) -> Box:
    """The face plus hair above and shoulders below, kept inside the picture."""
    left, top = max(0.0, face.x - face.w * 0.6), max(0.0, face.y - face.h * 0.7)
    right, bottom = min(1.0, face.x2 + face.w * 0.6), min(1.0, face.y2 + face.h * 0.7)
    return Box(x=left, y=top, w=right - left, h=bottom - top)


def hair_box(face: Box) -> Box:
    """A strip from the crown to the fringe."""
    top = max(0.0, face.y - face.h * 0.35)
    return Box(x=face.x, y=top, w=face.w, h=max(0.01, face.y + face.h * 0.15 - top))


def body_box(face: Box) -> Box:
    """A standing figure is about 7 heads tall."""
    left, right = max(0.0, face.cx - face.w * 2.5), min(1.0, face.cx + face.w * 2.5)
    top, bottom = max(0.0, face.y - face.h * 0.7), min(1.0, face.y + face.h * 8)
    return Box(x=left, y=top, w=right - left, h=bottom - top)


class Recogniser:
    """Finds faces and says who they are."""

    def __init__(self, storage: Storage, likeness: Likeness, detector: FaceDetector, renderer: Renderer):
        self.storage, self.likeness, self.detector = storage, likeness, detector
        self.crop, self.brightness = renderer.crop, renderer.brightness

    def match(self, series: Series, characters: list[Character], art: bytes) -> list[tuple[Character, Box, float]]:
        """(character, face, score) for everyone who is found. Biggest faces only: the rest are passers-by."""
        faces = self.detector.faces(art)[:4]
        cast = [c for c in characters if c.sheets.expressions]
        if not faces or not cast:
            return []
        heads = [self.crop(art, head_box(face)) for face in faces]
        table = [[self.likeness.score(head, self._portraits(series, c)) for head in heads] for c in cast]
        # CLIP sees "an angry anime face" before it sees the hair colour, so its scores for two people are
        # close together. Hair brightness is measured directly and settles who is who.
        hair = [self.brightness(art, hair_box(face)) for face in faces]
        fit = [[table[i][j] - TONE_WEIGHT * abs(hair[j] - TONES[c.hair_tone]) for j in range(len(heads))]
               for i, c in enumerate(cast)]
        count = min(len(cast), len(heads))
        # Try every way to hand out the faces and keep the one with the highest total.
        best = max(((who, which) for who in combinations(range(len(cast)), count)
                    for which in permutations(range(len(heads)), count)),
                   key=lambda pair: sum(fit[i][j] for i, j in zip(*pair, strict=True)))
        return [(cast[i], faces[j], round(table[i][j], 3)) for i, j in zip(*best, strict=True)]

    def score(self, series: Series, panel: Panel, art: bytes) -> dict[str, float]:
        """Character name -> likeness (0..1). A character whose face is not visible gets no score."""
        cast = [c for name in panel.characters if (c := series.character(name)) and c.sheets.expressions]
        if panel.shot in FAR_SHOTS and len(cast) == 1:
            # A tiny face says little. The whole figure is compared with the full-body views instead.
            faces, sheets = self.detector.faces(art), cast[0].sheets
            figure = self.crop(art, body_box(faces[0])) if faces else art
            views = [self.storage.read(series.id, name) for name in (sheets.front, sheets.side, sheets.back)]
            return {cast[0].name: round(self.likeness.score(figure, views), 3)}
        return {character.name: score for character, _, score in self.match(series, cast, art)}

    def _portraits(self, series: Series, character: Character) -> list[bytes]:
        return [self.storage.read(series.id, name) for name in dict.fromkeys(character.sheets.expressions.values())]
