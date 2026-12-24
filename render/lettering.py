"""The Letterer: text size, line breaks, bubble shapes and where they go. Plain code, no AI.

Placing is a small search. Every bubble tries a grid of positions and font sizes; each gets a cost
(covering a face is terrible, a busy part of the drawing is a little bad, far from the speaker is a little
bad) and the cheapest position wins. Bubbles are placed in reading order: from the top right to the
bottom left.
"""

from __future__ import annotations

import math
import random
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from core.domain import Box, Bubble, BubbleKind, Panel, Point
from render.geometry import Corner, Rect

FONTS = Path(__file__).parent / "fonts"
SPEECH_FONT, SFX_FONT = "ComicNeue-Bold.ttf", "Bangers-Regular.ttf"
SIZES = {BubbleKind.speech: (36, 24), BubbleKind.shout: (54, 30), BubbleKind.caption: (32, 24),
         BubbleKind.sfx: (150, 54)}                     # (preferred, smallest) font size in page pixels
LINE = 1.12                                            # line height / font size
OUTLINE = 4
EDGE = 12                                              # free space between a bubble and the panel border
SMOOTH = 2                                             # shapes are drawn at double size


@lru_cache(maxsize=256)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    # The basic engine is the same on every system. The default differs: Linux builds of Pillow use another
    # one, with other text widths.
    return ImageFont.truetype(str(FONTS / name), size, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(maxsize=8)
def _known_characters(name: str) -> frozenset[str]:
    """Characters the font can draw (a missing one would show as an empty box)."""
    face = font(name, 40)
    missing = face.getmask("\uffff").getbbox(), bytes(face.getmask("\uffff"))
    return frozenset(c for c in map(chr, range(33, 0x2100))
                     if (face.getmask(c).getbbox(), bytes(face.getmask(c))) != missing and face.getmask(c).getbbox())


def printable(text: str, name: str) -> str:
    for old, new in {"…": "...", "“": '"', "”": '"', "’": "'", "‘": "'", "—": "--", "–": "-"}.items():
        text = text.replace(old, new)
    known = _known_characters(name)
    return " ".join("".join(c for c in word if c in known) for word in text.split()).strip()


def wrap(text: str, face: ImageFont.FreeTypeFont, count: int) -> list[str]:
    """Break the text into at most `count` lines of similar length (the smallest width that works)."""
    words, space = text.split(), face.getlength(" ")
    widths = [face.getlength(word) for word in words]              # measure every word only once
    low, high = max(widths), sum(widths) + space * len(words)

    def broken(limit: float) -> list[list[str]]:
        lines, used = [[words[0]]], widths[0]
        for word, width in zip(words[1:], widths[1:], strict=True):
            if used + space + width <= limit:
                lines[-1].append(word)
                used += space + width
            else:
                lines.append([word])
                used = width
        return lines

    while high - low > 2:
        middle = (low + high) / 2
        low, high = (low, middle) if len(broken(middle)) <= count else (middle, high)
    return [" ".join(line) for line in broken(high)]


@dataclass(frozen=True)
class Shape:
    """A bubble that knows its text and size, but not its place."""

    lines: tuple[str, ...]
    size: int
    width: float
    height: float


def oval_around(lines: list[str], face: ImageFont.FreeTypeFont) -> tuple[float, float]:
    """The smallest oval that holds all lines, a bit wider than high."""
    height = face.size * LINE
    corners = [(face.getlength(line) / 2 + 10, abs((i + side) * height - len(lines) * height / 2))
               for i, line in enumerate(lines) for side in (0, 1)]
    wide, high = max(x for x, _ in corners), max(y for _, y in corners)
    needed = max(((x / wide) ** 2 + (y / high) ** 2) ** 0.5 for x, y in corners)
    return 2 * wide * needed + 16, 2 * high * needed + 16


def shapes(bubble: Bubble, size: int) -> list[Shape]:
    """The same text with different line breaks: wide and flat, or narrow and high."""
    if bubble.kind == BubbleKind.sfx:
        face, text = font(SFX_FONT, size), printable(bubble.text.upper(), SFX_FONT)
        turn = math.radians(abs(bubble.angle))
        wide, high = face.getlength(text) * 1.04 + 24, size * 1.05 + 20
        return [Shape((text,), size, wide * math.cos(turn) + high * math.sin(turn),
                      wide * math.sin(turn) + high * math.cos(turn))]
    face = font(SPEECH_FONT, size)
    text = printable(bubble.text if bubble.kind == BubbleKind.caption else bubble.text.upper(), SPEECH_FONT)
    found = {}
    for count in range(1, min(7, len(text.split())) + 1):
        lines = wrap(text, face, count)
        if bubble.kind == BubbleKind.caption:
            wide = max(face.getlength(line) for line in lines) + 32
            high = len(lines) * size * LINE + 22
        else:
            wide, high = oval_around(lines, face)
            if bubble.kind == BubbleKind.shout:           # room for the spikes
                wide, high = wide * 1.18, high * 1.24
        found[tuple(lines)] = Shape(tuple(lines), size, wide, high)
    return list(found.values())


def inside(polygon: list[Corner], rect: Rect) -> bool:
    """Is the whole box inside the (possibly slanted) panel?"""
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        length = math.dist((x1, y1), (x2, y2))
        for x, y in ((rect.x, rect.y), (rect.right, rect.y), (rect.x, rect.bottom), (rect.right, rect.bottom)):
            if ((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) / length < EDGE:
                return False
    return True


def busy_map(art: Image.Image) -> np.ndarray:
    """How much drawing is where (0..1), as a summed table so any box can be looked up at once."""
    edges = np.asarray(art.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255
    return np.pad(np.clip(edges * 3, 0, 1).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def busyness(table: np.ndarray, rect: Rect, frame: Rect) -> float:
    x1, y1 = int(max(0, rect.x - frame.x)), int(max(0, rect.y - frame.y))
    x2 = int(min(table.shape[1] - 1, rect.right - frame.x))
    y2 = int(min(table.shape[0] - 1, rect.bottom - frame.y))
    if x2 <= x1 or y2 <= y1:
        return 1.0
    return float(table[y2, x2] - table[y1, x2] - table[y2, x1] + table[y1, x1]) / ((x2 - x1) * (y2 - y1))


@dataclass(frozen=True)
class Spot:
    """One bubble with a place."""

    price: float
    shape: Shape
    rect: Rect


class PanelSpace:
    """What a bubble has to avoid in one panel, and what every position costs."""

    def __init__(self, polygon: list[Corner], frame: Rect, art: Image.Image, faces: list[Rect]):
        self.polygon, self.frame, self.table = polygon, frame, busy_map(art)
        # Eyes and mouth carry the feeling, so they come first, then the rest of the face. The rim (hair,
        # cheek, chin) may be touched when space is short.
        self.features = [Rect(f.x + f.w * a, f.y + f.h * b, f.w * w, f.h * h) for f in faces
                         for a, b, w, h in ((0.0, 0.22, 1.0, 0.42), (0.2, 0.66, 0.6, 0.28))]
        self.cores = [Rect(f.x + f.w * 0.08, f.y + f.h * 0.18, f.w * 0.84, f.h * 0.82) for f in faces]
        self.rims = [Rect(f.x - f.w * 0.05, f.y - f.h * 0.15, f.w * 1.1, f.h * 1.25) for f in faces]

    @staticmethod
    def share(rect: Rect, boxes: list[Rect]) -> float:
        return sum(rect.shared(b) / max(1.0, min(b.w * b.h, rect.w * rect.h)) for b in boxes)

    def price(self, rect: Rect, bubble: Bubble, face: Rect | None, placed: list[tuple[Bubble, Rect]]) -> float | None:
        if not inside(self.polygon, rect) or any(rect.grow(6).shared(other) for _, other in placed):
            return None
        frame = self.frame
        x, y = (rect.center[0] - frame.x) / frame.w, (rect.center[1] - frame.y) / frame.h
        total = 200 * self.share(rect, self.features) + 25 * self.share(rect, self.cores) + 4 * self.share(rect, self.rims)
        total += 2.5 * busyness(self.table, rect, frame) + 1.2 * rect.w * rect.h / (frame.w * frame.h)
        if bubble.kind == BubbleKind.sfx:
            return total + 0.4 * abs(y - 0.6)
        # Reading order: whatever comes earlier in the script must be higher or further right.
        for other, spot in placed:
            if other.kind == BubbleKind.sfx:
                continue
            first, second = (spot, rect) if reading_rank(other) < reading_rank(bubble) else (rect, spot)
            lower, left = second.center[1] - first.center[1], first.center[0] - second.center[0]
            if other.kind != bubble.kind and BubbleKind.caption in (other.kind, bubble.kind):
                total += 2 if lower < 0 and left < 0 else 0
            elif lower < second.h * 0.25 and left < second.w * 0.5:
                total += 6
        if bubble.kind == BubbleKind.caption:
            return total + 2.5 * y + 1.0 * (1 - x)                       # top right: read first
        total += 0.9 * y + 1.2 * max(0, 1.2 - rect.w / rect.h) + 0.8 * max(0, rect.w / rect.h - 2.6)
        if face is not None:
            total += 1.3 * math.dist(rect.center, face.center) / math.hypot(frame.w, frame.h)
        else:
            total += 0.4 * (1 - x)
        return total

    def best_spot(self, bubble: Bubble, face: Rect | None, placed: list[tuple[Bubble, Rect]],
                  limit: int = 999) -> Spot | None:
        frame, best = self.frame, None
        largest, smallest = SIZES[bubble.kind]
        if bubble.kind == BubbleKind.sfx:
            largest = max(smallest, min(largest, int(frame.h * 0.34)))
        for size in range(max(smallest, min(largest, limit)), smallest - 1, -4 if largest < 60 else -12):
            small = 3 * (largest - size) / largest                       # small text is a cost too
            for shape in shapes(bubble, size):
                room_x, room_y = frame.w - shape.width, frame.h - shape.height
                if room_x < 0 or room_y < 0:
                    continue
                found: Spot | None = None
                for step in range(15 * 15):
                    rect = Rect(frame.x + room_x * (step % 15) / 14, frame.y + room_y * (step // 15) / 14,
                                shape.width, shape.height)
                    price = self.price(rect, bubble, face, placed)
                    if price is not None and (found is None or price + small < found.price):
                        found = Spot(price + small, shape, rect)
                # The grid is coarse. Nudge the winner in smaller and smaller steps.
                for part in (2, 4, 8) if found else ():
                    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)):
                        rect = Rect(found.rect.x + dx * room_x / 14 / part, found.rect.y + dy * room_y / 14 / part,
                                    shape.width, shape.height)
                        price = self.price(rect, bubble, face, placed)
                        if price is not None and price + small < found.price:
                            found = Spot(price + small, shape, rect)
                if found and (best is None or found.price < best.price):
                    best = found
        return best


def reading_rank(bubble: Bubble) -> int:
    return 0 if bubble.kind == BubbleKind.caption else 1


def place_bubbles(panel: Panel, polygon: list[Corner], frame: Rect, art: Image.Image, faces: list[Rect],
                  speakers: dict[str, Rect]) -> list[str]:
    """Fill in box, tail, font size and angle of every bubble. Returns notes about compromises."""
    for index, bubble in enumerate(b for b in panel.bubbles if b.kind == BubbleKind.sfx):
        tilt = random.Random(zlib.crc32(bubble.text.encode()) + panel.number).uniform(7, 14)
        bubble.angle = round(tilt if index % 2 else -tilt, 1)
    space, impossible = PanelSpace(polygon, frame, art, faces), 1000.0
    captions = [b for b in panel.bubbles if b.kind == BubbleKind.caption]
    speech = [b for b in panel.bubbles if b.kind in (BubbleKind.speech, BubbleKind.shout)]
    effects = [b for b in panel.bubbles if b.kind == BubbleKind.sfx]
    # The first bubble gets the best place, so the order of placing matters. When captions and speech
    # share a small panel, try both orders and a small caption, and keep the cheapest result. Sound
    # effects take what is left.
    plans, smallest = [], SIZES[BubbleKind.caption][1]
    tries = [(captions + speech, 999)]
    if captions and speech:
        tries += [(speech + captions, 999), (captions + speech, smallest)]
    for sequence, caption_limit in tries:
        placed, spots, total = [], [], 0.0
        for bubble in sequence + effects:
            limit = caption_limit if bubble.kind == BubbleKind.caption else 999
            spot = space.best_spot(bubble, speakers.get(bubble.speaker), placed, limit)
            spots.append((bubble, spot))
            total += spot.price if spot else impossible
            if spot:
                placed.append((bubble, spot.rect))
        plans.append((total, spots))

    notes = []
    for bubble, spot in min(plans, key=lambda plan: plan[0])[1]:
        bubble.tail, bubble.box = None, None
        if spot is None:
            notes.append(f"panel {panel.number}: no room for '{bubble.text}'")
            continue
        rect, face = spot.rect, speakers.get(bubble.speaker)
        if space.share(rect, space.features) > 0.03 or space.share(rect, space.cores) > 0.15:
            notes.append(f"panel {panel.number}: '{bubble.text}' covers part of a face")
        bubble.font_size = spot.shape.size
        bubble.box = Box(x=max(0, (rect.x - frame.x) / frame.w), y=max(0, (rect.y - frame.y) / frame.h),
                         w=min(1, rect.w / frame.w), h=min(1, rect.h / frame.h))
        if bubble.kind in (BubbleKind.speech, BubbleKind.shout) and face is not None and (tip := tail_tip(rect, face)):
            bubble.tail = Point(x=min(1, max(0, (tip[0] - frame.x) / frame.w)),
                                y=min(1, max(0, (tip[1] - frame.y) / frame.h)))
    return notes


def tail_tip(rect: Rect, face: Rect) -> Corner | None:
    """The tail points at the mouth and stops before it reaches the face."""
    mouth = face.x + face.w / 2, face.y + face.h * 0.8
    center = rect.center
    dx, dy = mouth[0] - center[0], mouth[1] - center[1]
    distance = math.hypot(dx, dy)
    if distance < 1:
        return None
    dx, dy = dx / distance, dy / distance
    edge = 1 / math.hypot(dx / (rect.w / 2), dy / (rect.h / 2))        # from the centre to the oval's rim
    # Walk towards the mouth until just before the face box starts.
    stop = distance
    for step in range(int(edge), int(distance)):
        x, y = center[0] + dx * step, center[1] + dy * step
        if face.x + face.w * 0.1 < x < face.right - face.w * 0.1 and face.y + face.h * 0.1 < y < face.bottom:
            stop = step
            break
    reach = min(stop, edge + 110)
    return (center[0] + dx * max(reach, edge + 24), center[1] + dy * max(reach, edge + 24))


# ------------------------------------------------------------------ drawing
def burst(rect: Rect, seed: int) -> list[Corner]:
    """The spiky outline of a shout: long and short points around an oval."""
    rng, points, spikes = random.Random(seed), [], 17
    (cx, cy), a, b = rect.center, rect.w / 2, rect.h / 2
    for k in range(spikes * 2):
        angle = math.pi * (k + rng.uniform(-0.25, 0.25)) / spikes
        reach = rng.uniform(0.93, 1.0) if k % 2 == 0 else 0.80
        points.append((cx + math.cos(angle) * a * reach, cy + math.sin(angle) * b * reach))
    return points


def bubble_mask(size: tuple[int, int], bubble: Bubble, rect: Rect, tail: Corner | None) -> Image.Image:
    """Bubble and tail as one white shape. The outline is drawn around the whole shape afterwards, so no
    line runs between the bubble and its tail."""
    mask = Image.new("L", (size[0] * SMOOTH, size[1] * SMOOTH), 0)
    draw = ImageDraw.Draw(mask)

    def big(points: list[Corner]) -> list[Corner]:
        return [(x * SMOOTH, y * SMOOTH) for x, y in points]

    if bubble.kind == BubbleKind.caption:
        draw.rectangle(big([(rect.x, rect.y), (rect.right, rect.bottom)]), fill=255)
    elif bubble.kind == BubbleKind.shout:
        draw.polygon(big(burst(rect, zlib.crc32(bubble.text.encode()))), fill=255)
    else:
        draw.ellipse(big([(rect.x, rect.y), (rect.right, rect.bottom)]), fill=255)
    if tail:
        cx, cy = rect.center
        angle = math.atan2(tail[1] - cy, tail[0] - cx)
        half = min(20.0, rect.h * 0.16)
        # A slightly bent tail looks drawn, a straight triangle looks like clip art.
        side = (-math.sin(angle) * half, math.cos(angle) * half)
        rim = 0.62 / math.hypot(math.cos(angle) / (rect.w / 2), math.sin(angle) / (rect.h / 2))
        base = cx + math.cos(angle) * rim, cy + math.sin(angle) * rim
        curve = []
        for sign in (1, -1):
            start = base[0] + side[0] * sign, base[1] + side[1] * sign
            middle = ((start[0] + tail[0]) / 2 + side[0] * 0.45, (start[1] + tail[1]) / 2 + side[1] * 0.45)
            line = [((1 - t) ** 2 * start[0] + 2 * t * (1 - t) * middle[0] + t * t * tail[0],
                     (1 - t) ** 2 * start[1] + 2 * t * (1 - t) * middle[1] + t * t * tail[1])
                    for t in (i / 12 for i in range(13))]
            curve += line if sign == 1 else line[::-1]
        draw.polygon(big(curve), fill=255)
    return mask


def draw_bubble(page: Image.Image, bubble: Bubble, frame: Rect, clip: Image.Image) -> None:
    if bubble.box is None:
        return
    b = bubble.box
    rect = Rect(frame.x + b.x * frame.w, frame.y + b.y * frame.h, b.w * frame.w, b.h * frame.h)
    if bubble.kind == BubbleKind.sfx:
        draw_sfx(page, bubble, rect, clip)
        return
    tail = (frame.x + bubble.tail.x * frame.w, frame.y + bubble.tail.y * frame.h) if bubble.tail else None
    # Work on a small cut-out around the bubble instead of the whole page.
    pad = 130
    ox, oy = int(rect.x) - pad, int(rect.y) - pad
    size = int(rect.w) + 2 * pad, int(rect.h) + 2 * pad
    local = Rect(rect.x - ox, rect.y - oy, rect.w, rect.h)
    mask = bubble_mask(size, bubble, local, (tail[0] - ox, tail[1] - oy) if tail else None)
    outline = mask.filter(ImageFilter.MaxFilter(OUTLINE * SMOOTH // 2 * 2 + 1))
    for shape, tone in ((outline, 0), (mask, 255)):
        small = shape.resize(size, Image.Resampling.LANCZOS)
        small = ImageChops.multiply(small, clip.crop((ox, oy, ox + size[0], oy + size[1])))
        page.paste(tone, (ox, oy), small)

    face = font(SPEECH_FONT, bubble.font_size)
    fitting = min(shapes(bubble, bubble.font_size), key=lambda s: abs(s.width - rect.w) + abs(s.height - rect.h))
    height = bubble.font_size * LINE
    draw, (cx, cy) = ImageDraw.Draw(page), rect.center
    for i, line in enumerate(fitting.lines):
        y = cy + (i - (len(fitting.lines) - 1) / 2) * height
        if bubble.kind == BubbleKind.caption:
            draw.text((rect.x + 16, y), line, font=face, fill=0, anchor="lm")
        else:
            draw.text((cx, y), line, font=face, fill=0, anchor="mm",
                      stroke_width=1 if bubble.kind == BubbleKind.shout else 0)      # a shout is bolder


def draw_sfx(page: Image.Image, bubble: Bubble, rect: Rect, clip: Image.Image) -> None:
    """Big black letters with a thick white outline, tilted and a little uneven, like brush lettering."""
    text = printable(bubble.text.upper(), SFX_FONT)
    size, rng = bubble.font_size, random.Random(zlib.crc32(bubble.text.encode()))
    wide = int(font(SFX_FONT, size).getlength(text) * 1.04) + 40
    layer = [Image.new("L", (wide * SMOOTH, int(size * 1.5) * SMOOTH), 0) for _ in range(2)]
    x, middle = 20.0 * SMOOTH, size * 0.75 * SMOOTH
    for letter in text:
        face = font(SFX_FONT, int(size * SMOOTH * rng.uniform(0.92, 1.06)))
        y = middle + rng.uniform(-0.04, 0.04) * size * SMOOTH
        ImageDraw.Draw(layer[0]).text((x, y), letter, font=face, fill=255, anchor="lm",
                                      stroke_width=max(6, size // 12) * SMOOTH, stroke_fill=255)
        ImageDraw.Draw(layer[1]).text((x, y), letter, font=face, fill=255, anchor="lm")
        x += face.getlength(letter)
    for image, tone in zip(layer, (255, 0), strict=True):
        turned = image.rotate(-bubble.angle, expand=True, resample=Image.Resampling.BICUBIC)
        turned = turned.resize((turned.width // SMOOTH, turned.height // SMOOTH), Image.Resampling.LANCZOS)
        left, top = int(rect.center[0] - turned.width / 2), int(rect.center[1] - turned.height / 2)
        turned = ImageChops.multiply(turned, clip.crop((left, top, left + turned.width, top + turned.height)))
        page.paste(tone, (left, top), turned)
