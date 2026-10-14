"""Editable lettering layers: plan them once, store them in the job state, render pages from them.

    plan_lettering(...)   automatic placement (the Phase 1 planner; the Letterer agent in Phase 5)
    render_lettering(...) draws stored bubbles onto a page (used for every render, so your
                          edits in the canvas editor always win)

Positions are stored as fractions of each panel's inner rectangle (see `Bubble`).
"""

from __future__ import annotations

from PIL import ImageDraw

from ..agents.schemas import PlannedPage
from ..agents.state import BREAK_OUT, Bubble, PageLettering
from PIL import Image

from ..agents.letterer import vertical_columns
from ..fonts import font_for, load_font, safe_text, sfx_font
from ..geometry import Rect
from .lettering import INK, MIN_FONT, PAPER, Balloon, draw_balloons, plan_balloons, tail_tip, wrap_text


def to_fraction(box: Rect, panel: Rect) -> tuple[float, float, float, float]:
    return ((box.x - panel.x) / panel.w, (box.y - panel.y) / panel.h, box.w / panel.w, box.h / panel.h)


def to_pixels(bubble: Bubble, panel: Rect) -> Rect:
    return Rect(round(panel.x + bubble.x * panel.w), round(panel.y + bubble.y * panel.h),
                max(8, round(bubble.w * panel.w)), max(8, round(bubble.h * panel.h)))


def plan_lettering(page: PlannedPage, inner_rects: list[Rect], *, font_size: int = 26, font_path: str = "",
                   rtl: bool = True) -> PageLettering:
    """Automatic placement for a whole page (in reading order)."""
    bubbles: list[Bubble] = []
    for panel, rect in zip(page.panels, inner_rects):
        for balloon in plan_balloons(panel, rect, font_size=font_size, font_path=font_path, rtl=rtl):
            x, y, w, h = to_fraction(balloon.box, rect)
            tail = None
            if balloon.tail_target:
                tip = tail_tip(balloon.box, balloon.tail_target, rect)   # store the real tip (editable)
                tail = ((tip[0] - rect.x) / rect.w, (tip[1] - rect.y) / rect.h)
            bubbles.append(Bubble(
                id=f"b{page.page_number}-{panel.panel_number}-{len(bubbles) + 1}", panel=panel.panel_number,
                kind=balloon.kind, text=balloon.meta.get("text") or " ".join(balloon.lines),
                speaker=balloon.meta.get("speaker"), x=x, y=y, w=w, h=h, tail=tail,
                font_size=balloon.font_size, order=len(bubbles)))
    return PageLettering(page=page.page_number, bubbles=bubbles)


def text_area(kind: str, box: Rect) -> tuple[int, int]:
    """Room for text inside a shape (an ellipse's inscribed box is ~70% of its size)."""
    if kind == "narration":
        return box.w - 24, box.h - 16
    if kind == "sfx":
        return box.w, box.h
    factor = 0.66 if kind in ("shout", "thought") else 0.72
    return int(box.w * factor), int(box.h * factor)


def _fits(kind: str, lines: list[str], size: int, box: Rect, font, draw: ImageDraw.ImageDraw) -> bool:
    width, height = text_area(kind, box)
    if kind == "sfx":
        left, top, right, bottom = draw.textbbox((0, 0), lines[0], font=font, stroke_width=max(3, size // 9))
        return right - left <= width and bottom - top <= height
    return len(lines) * int(size * 1.18) <= height and all(draw.textlength(l, font=font) <= width for l in lines)


def fit_text(kind: str, text: str, box: Rect, size: int, font_path: str,
             draw: ImageDraw.ImageDraw) -> tuple[list[str], int]:
    """Auto-fit: wrap to the shape's width and shrink the font until the lines fit its height."""
    lines, size, _ = fit_text_checked(kind, text, box, size, font_path, draw)
    return lines, size


def fit_text_checked(kind: str, text: str, box: Rect, size: int, font_path: str,
                     draw: ImageDraw.ImageDraw) -> tuple[list[str], int, bool]:
    """fit_text + whether it really fits (False = still too much text at the smallest size)."""
    font_path = sfx_font() or font_path if kind == "sfx" else font_for(text, font_path)
    text = safe_text(text, font_path)
    width, _ = text_area(kind, box)
    size = max(MIN_FONT, size)
    while True:
        font = load_font(size, font_path)
        lines = [text] if kind == "sfx" else wrap_text(text, font, max(20, width), draw)
        fits = _fits(kind, lines, size, box, font, draw)
        if fits or size <= (12 if kind == "sfx" else MIN_FONT - 4):
            return lines, size, fits
        size -= 2


def grow_to_fit(kind: str, text: str, box: Rect, size: int, font_path: str, draw: ImageDraw.ImageDraw,
                limit: Rect) -> tuple[Rect, list[str], int]:
    """Never cut text: shrink the font first; if it still doesn't fit at the smallest readable size, grow
    the box around its centre (staying inside `limit`, the panel) until the whole text fits."""
    lines, fitted, fits = fit_text_checked(kind, text, box, size, font_path, draw)
    for _ in range(16):
        if fits or (box.w >= limit.w and box.h >= limit.h):
            break
        w, h = min(limit.w, int(box.w * 1.12) + 4), min(limit.h, int(box.h * 1.12) + 4)
        x = min(max(limit.x, box.x - (w - box.w) // 2), limit.right - w)
        y = min(max(limit.y, box.y - (h - box.h) // 2), limit.bottom - h)
        box = Rect(x, y, w, h)
        lines, fitted, fits = fit_text_checked(kind, text, box, size, font_path, draw)
    return box, lines, fitted


def fit_vertical(text: str, box: Rect, size: int) -> tuple[list[str], int]:
    """Vertical text: the largest size at which the columns (one per word, right to left) fit."""
    width, height = text_area("speech", box)
    size = max(MIN_FONT, size)
    while True:
        per_column = max(1, int(height / (size * 1.08)))
        columns = vertical_columns(text, per_column)
        if len(columns) * size * 1.25 <= width or size <= MIN_FONT - 4:
            return columns, size
        size -= 2


def draw_vertical(draw: ImageDraw.ImageDraw, box: Rect, columns: list[str], size: int, font_path: str) -> None:
    font = load_font(size, font_path)
    col_w = size * 1.25
    total = col_w * len(columns)
    x = box.x + box.w / 2 + total / 2 - col_w / 2           # first column on the right
    for column in columns:
        y = box.y + (box.h - len(column) * size * 1.08) / 2 + size / 2
        for ch in column:
            draw.text((x, y), ch, fill=INK, font=font, anchor="mm")
            y += size * 1.08
        x -= col_w


def draw_sfx(canvas: Image.Image, box: Rect, text: str, size: int, tilt: float) -> None:
    """Sound effect: heavy display letters, thick white outline, slightly rotated (drawn on a layer)."""
    font = load_font(size, sfx_font())
    stroke = max(4, size // 8)
    probe = ImageDraw.Draw(canvas)
    left, top, right, bottom = probe.textbbox((0, 0), text, font=font, stroke_width=stroke)
    w, h = right - left + 8, bottom - top + 8
    ink = Image.new("L", (w, h), PAPER)
    alpha = Image.new("L", (w, h), 0)
    ImageDraw.Draw(ink).text((4 - left, 4 - top), text, font=font, fill=INK, stroke_width=stroke, stroke_fill=PAPER)
    ImageDraw.Draw(alpha).text((4 - left, 4 - top), text, font=font, fill=255, stroke_width=stroke, stroke_fill=255)
    ink, alpha = ink.rotate(tilt, expand=True, fillcolor=PAPER), alpha.rotate(tilt, expand=True)
    x = round(box.x + (box.w - ink.width) / 2)
    y = round(box.y + (box.h - ink.height) / 2)
    canvas.paste(ink, (x, y), alpha)


def clip_rect(bubble: Bubble, panel: Rect, canvas_size: tuple[int, int]) -> Rect:
    """Where this bubble's ink may go: its panel, or a bit beyond it for a "breaks the panel" bubble."""
    if not bubble.breaks_panel:
        return panel
    dx, dy = int(panel.w * BREAK_OUT), int(panel.h * BREAK_OUT)
    x0, y0 = max(0, panel.x - dx), max(0, panel.y - dy)
    x1, y1 = min(canvas_size[0], panel.right + dx), min(canvas_size[1], panel.bottom + dy)
    return Rect(x0, y0, x1 - x0, y1 - y0)


def _restore_outside(canvas: Image.Image, before: Image.Image, keep: Rect) -> None:
    """Undo any ink drawn outside `keep` (thick outlines, rotated SFX, long words) so nothing crosses the
    panel border or the gutter."""
    mask = Image.new("L", canvas.size, 255)
    ImageDraw.Draw(mask).rectangle((keep.x, keep.y, keep.right - 1, keep.bottom - 1), fill=0)
    canvas.paste(before, (0, 0), mask)


def render_lettering(canvas: Image.Image, lettering: PageLettering, inner: dict[int, Rect],
                     font_path: str = "") -> list[Balloon]:
    """Draw the stored bubbles onto a page. `inner` maps panel number -> inner panel rect."""
    draw = ImageDraw.Draw(canvas)
    drawn = []
    for bubble in sorted(lettering.bubbles, key=lambda b: b.order):
        rect = inner.get(bubble.panel)
        if rect is None or not bubble.text.strip():
            continue
        box = to_pixels(bubble, rect)
        keep = clip_rect(bubble, rect, canvas.size)
        before = canvas.copy()
        meta = {"id": bubble.id, "panel": bubble.panel}
        if bubble.kind == "sfx":
            lines, size = fit_text("sfx", bubble.text, box, bubble.font_size, font_path, draw)
            draw_sfx(canvas, box, lines[0], size, tilt=-7 if bubble.order % 2 else 6)
            drawn.append(Balloon("sfx", lines, size, box, meta=meta))
            _restore_outside(canvas, before, keep)
            continue
        tail = (rect.x + bubble.tail[0] * rect.w, rect.y + bubble.tail[1] * rect.h) if bubble.tail else None
        if bubble.vertical and bubble.kind != "narration":
            path = font_for(bubble.text, font_path)
            columns, size = fit_vertical(safe_text(bubble.text, path), box, bubble.font_size)
            balloon = Balloon(bubble.kind, [], size, box, tail_target=tail, meta=meta)
            draw_balloons(draw, [balloon], rect, path, exact_tails=True)   # the shape + tail
            draw_vertical(draw, box, columns, size, path)
        else:
            box, lines, size = grow_to_fit(bubble.kind, bubble.text, box, bubble.font_size, font_path, draw,
                                           keep.inset(4))
            balloon = Balloon(bubble.kind, lines, size, box, tail_target=tail, meta=meta)
            draw_balloons(draw, [balloon], rect, font_for(bubble.text, font_path), exact_tails=True)
        _restore_outside(canvas, before, keep)
        drawn.append(balloon)
    return drawn
