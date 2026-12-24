"""Page templates: how a page is cut into panels.

A layout is a list of rows. All numbers are fractions of the page area inside the margins.
`tilt` slants the line under a row; `slant` slants the cut between two panels of a row. Slanted gutters
make a page feel fast, straight ones feel calm. Panels are listed in Japanese reading order: right to left.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.domain import Panel, ShotType
from core.domain.enums import CLOSE_SHOTS, FAR_SHOTS

Corner = tuple[float, float]


@dataclass(frozen=True)
class Cut:
    at: float                # where the cut is, as a fraction of the width from the LEFT
    slant: float = 0.0       # how far the top end is shifted right and the bottom end left


@dataclass(frozen=True)
class Row:
    height: float
    cuts: tuple[Cut, ...] = ()
    tilt: float = 0.0        # how far the bottom line drops on the left and rises on the right


@dataclass(frozen=True)
class Layout:
    name: str
    mood: str                # shown to the Director
    rows: tuple[Row, ...]

    @property
    def count(self) -> int:
        return sum(len(row.cuts) + 1 for row in self.rows)

    def slots(self) -> list[list[Corner]]:
        """One four-cornered polygon per panel (top-left, top-right, bottom-right, bottom-left)."""
        result = []
        top_left = top_right = 0.0
        for index, row in enumerate(self.rows):
            last = index == len(self.rows) - 1
            middle = sum(r.height for r in self.rows[:index + 1])
            bottom_left = 1.0 if last else middle + row.tilt
            bottom_right = 1.0 if last else middle - row.tilt
            edges = [(0.0, 0.0), *((c.at + c.slant, c.at - c.slant) for c in row.cuts), (1.0, 1.0)]

            def on(left: float, right: float, x: float) -> float:
                return left + (right - left) * x      # height of a tilted line at x

            polygons = []
            for (left_top, left_bottom), (right_top, right_bottom) in zip(edges, edges[1:], strict=False):
                polygons.append([(left_top, on(top_left, top_right, left_top)),
                                 (right_top, on(top_left, top_right, right_top)),
                                 (right_bottom, on(bottom_left, bottom_right, right_bottom)),
                                 (left_bottom, on(bottom_left, bottom_right, left_bottom))])
            result += reversed(polygons)              # right to left
            top_left, top_right = bottom_left, bottom_right
        return result


LAYOUTS = {layout.name: layout for layout in (
    Layout("two_tier", "calm, two wide pictures", (Row(0.5), Row(0.5))),
    Layout("three_tier", "calm, three wide pictures", (Row(0.33), Row(0.34), Row(0.33))),
    Layout("big_top", "opens with one big picture, then two small ones",
           (Row(0.56, tilt=0.02), Row(0.44, (Cut(0.48, 0.05),)))),
    Layout("big_bottom", "two small pictures lead to one big one",
           (Row(0.42, (Cut(0.52, 0.05),), tilt=0.02), Row(0.58))),
    Layout("classic", "wide opening, two in the middle, wide ending",
           (Row(0.28), Row(0.41, (Cut(0.45, 0.04),)), Row(0.31))),
    Layout("strike", "opens with one big, strong moment, then two quick pictures and a wide ending",
           (Row(0.40, tilt=-0.02), Row(0.32, (Cut(0.46, 0.05),), tilt=0.015), Row(0.28))),
    Layout("impact", "two quick pictures, one huge one, one wide ending",
           (Row(0.29, (Cut(0.55, 0.05),), tilt=0.02), Row(0.43, tilt=-0.02), Row(0.28))),
    Layout("zigzag", "two rows of two, fast action",
           (Row(0.5, (Cut(0.42, 0.06),), tilt=0.025), Row(0.5, (Cut(0.58, 0.06),)))),
    Layout("build_up", "wide opening, then four pictures that speed up",
           (Row(0.30), Row(0.35, (Cut(0.55, 0.05),), tilt=0.02), Row(0.35, (Cut(0.42, 0.05),)))),
    Layout("climax", "four quick pictures around one wide, important one",
           (Row(0.32, (Cut(0.45, 0.05),)), Row(0.36), Row(0.32, (Cut(0.56, 0.05),)))),
    Layout("landing", "four quick pictures, then one wide ending",
           (Row(0.34, (Cut(0.56, 0.05),), tilt=0.02), Row(0.34, (Cut(0.44, 0.05),)), Row(0.32))),
    Layout("six", "busy page, six equal pictures",
           (Row(0.33, (Cut(0.5, 0.04),)), Row(0.34, (Cut(0.5, -0.04),)), Row(0.33, (Cut(0.5, 0.04),)))),
    Layout("single", "one full-page picture", (Row(1.0),)),
)}

PAGE_RATIO = 1.45            # height / width of the page area inside the margins


def slot_shape(corners: list[Corner]) -> tuple[float, float]:
    """(width / height, share of the page) of a slot's bounding box."""
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    return width / (height * PAGE_RATIO), width * height


def fit(layout: Layout, panels: list[Panel]) -> float:
    """How well the slots suit the panels: far shots want width, strong moments want space."""
    score = 0.0
    for corners, panel in zip(layout.slots(), panels, strict=True):
        aspect, area = slot_shape(corners)
        if panel.shot in FAR_SHOTS:
            score += 1.0 if aspect >= 1.5 else -1.5 if aspect < 1.0 else 0.0
        if len(panel.characters) >= 2:
            score += 0.5 if aspect >= 1.2 else -0.5
        if panel.shot == ShotType.close_up and aspect > 2.2:
            score -= 0.3                              # a face in a very wide strip loses its hair and chin
        score += area * (panel.intensity - 3)
        words = sum(len(b.text.split()) for b in panel.bubbles)
        if panel.shot in CLOSE_SHOTS:
            score += area * min(words, 24) / 8        # a big face leaves little room for its text
    return score


def choose_layout(panels: list[Panel], proposed: str = "", avoid: str = "") -> str:
    """The Director's proposal wins when it is about as good as the best template. `avoid` is the layout
    of the page before: two equal pages in a row look mechanical."""
    options = {name: fit(layout, panels) for name, layout in LAYOUTS.items() if layout.count == len(panels)}
    if not options:
        raise ValueError(f"No layout has {len(panels)} panels")
    if proposed in options:
        options[proposed] += 0.75
    if avoid in options:
        options[avoid] -= 1.0
    return max(options, key=options.__getitem__)
