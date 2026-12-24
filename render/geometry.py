"""Where things are on the page, in pixels. Shared by the page renderer and the Letterer, so a face found
in the drawing lands on exactly the same spot in both."""

from __future__ import annotations

from dataclasses import dataclass

from core.domain import Box, Page
from core.pipeline.layouts import LAYOUTS, PAGE_RATIO

Corner = tuple[float, float]

MARGIN = 60
AREA_WIDTH = 1280
AREA_HEIGHT = round(AREA_WIDTH * PAGE_RATIO)
PAGE_SIZE = (AREA_WIDTH + 2 * MARGIN, AREA_HEIGHT + 2 * MARGIN)
# The gap between rows is wider than the gap inside a row. The eye crosses the small gap first, so it
# reads a whole row before it moves down.
ROW_GAP, CUT_GAP = 26, 14


@dataclass(frozen=True)
class Rect:
    """A box in pixels."""

    x: float
    y: float
    w: float
    h: float

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h

    @property
    def center(self) -> Corner:
        return self.x + self.w / 2, self.y + self.h / 2

    def grow(self, by: float) -> Rect:
        return Rect(self.x - by, self.y - by, self.w + 2 * by, self.h + 2 * by)

    def shared(self, other: Rect) -> float:
        """The area both boxes cover."""
        width = min(self.right, other.right) - max(self.x, other.x)
        height = min(self.bottom, other.bottom) - max(self.y, other.y)
        return max(0.0, width) * max(0.0, height)


def bounds(corners: list[Corner]) -> Rect:
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    return Rect(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))


def crossing(a: Corner, b: Corner, c: Corner, d: Corner) -> Corner:
    """Where the line through a and b meets the line through c and d."""
    x1, y1, x2, y2 = b[0] - a[0], b[1] - a[1], d[0] - c[0], d[1] - c[1]
    t = ((c[0] - a[0]) * y2 - (c[1] - a[1]) * x2) / (x1 * y2 - y1 * x2)
    return a[0] + t * x1, a[1] + t * y1


def panel_shape(slot: list[Corner]) -> list[Corner]:
    """A layout slot (fractions) as page pixels, with half a gutter cut off along every inner edge.
    Moving whole edges, not corners, keeps slanted gutters the same width everywhere."""
    points = [(MARGIN + x * AREA_WIDTH, MARGIN + y * AREA_HEIGHT) for x, y in slot]
    edges = []
    for i, ((x1, y1), (x2, y2)) in enumerate(zip(points, points[1:] + points[:1], strict=True)):
        a, b = slot[i], slot[(i + 1) % 4]
        on_border = any(abs(a[axis] - side) < 1e-6 and abs(b[axis] - side) < 1e-6
                        for axis in (0, 1) for side in (0.0, 1.0))
        gap = 0 if on_border else (ROW_GAP if i % 2 == 0 else CUT_GAP) / 2     # edges 0 and 2 are the rows
        length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        inward = (-(y2 - y1) / length * gap, (x2 - x1) / length * gap)
        edges.append(((x1 + inward[0], y1 + inward[1]), (x2 + inward[0], y2 + inward[1])))
    return [crossing(*edges[i - 1], *edges[i]) for i in range(4)]


def page_shapes(page: Page) -> dict[int, list[Corner]]:
    """Panel number -> its four corners on the page."""
    slots = LAYOUTS[page.layout].slots()
    return {panel.number: panel_shape(slot) for panel, slot in zip(page.panels, slots, strict=True)}


WHOLE = Box(x=0, y=0, w=1, h=1)


@dataclass(frozen=True)
class Placement:
    """How a drawing covers its panel: enlarged until it fills the box, then cropped."""

    scale: float
    left: float              # page position of the drawing's top left corner
    top: float

    def to_page(self, box: Box, size: tuple[int, int]) -> Rect:
        """A box in fractions of the drawing -> page pixels."""
        width, height = size[0] * self.scale, size[1] * self.scale
        return Rect(self.left + box.x * width, self.top + box.y * height, box.w * width, box.h * height)


def place(size: tuple[int, int], frame: Rect, faces: list[Box], usable: Box = WHOLE) -> Placement:
    """Fill the frame with the usable part of the drawing. What is cropped is chosen so that the faces stay
    in the picture."""
    scale = max(frame.w / (size[0] * usable.w), frame.h / (size[1] * usable.h))
    width, height = size[0] * scale, size[1] * scale
    if faces:
        x1, y1 = min(f.x for f in faces[:2]), min(f.y - f.h * 0.4 for f in faces[:2])     # with the hair
        x2, y2 = max(f.x2 for f in faces[:2]), max(f.y2 for f in faces[:2])
        focus = ((x1 + x2) / 2 * width, (y1 + y2) / 2 * height)
    else:
        focus = (width / 2, height / 2)
    # Move as little as needed: only when the faces' centre would be far from the middle.
    left = max(usable.x * width, min(focus[0] - frame.w / 2, usable.x2 * width - frame.w))
    top = max(usable.y * height, min(focus[1] - frame.h / 2, usable.y2 * height - frame.h))
    return Placement(scale, frame.x - left, frame.y - top)
