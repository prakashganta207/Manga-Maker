"""Compose a page: panel shapes, inked art, borders, lettering. Then the PDF and CBZ files."""

from __future__ import annotations

import io
import zipfile
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw

from core.domain import Box, Chapter, Page, Panel
from core.ports import Renderer
from render import crop as cropping
from render.geometry import PAGE_SIZE, Corner, Placement, Rect, bounds, page_shapes, place
from render.ink import screentone
from render.lettering import draw_bubble, font, place_bubbles, printable

BORDER = 5
PDF_DPI = 200
TITLE_FONT = "ComicNeue-Bold.ttf"


def who_is_where(panel: Panel, faces: list[Rect]) -> dict[str, Rect]:
    """Character name -> face. With two people the drawing step has stored who stands on the left."""
    names = (panel.best.left_to_right if panel.best else []) or panel.characters
    if len(names) <= 1:
        return dict(zip(names, faces[:1], strict=False))
    if len(faces) < len(names):
        return {}                            # better no tail than a tail that points at the wrong person
    return dict(zip(names, sorted(faces[:len(names)], key=lambda f: f.x), strict=True))


def shape_mask(corners: list[Corner]) -> Image.Image:
    """White inside the panel, black outside, with smooth edges."""
    big = Image.new("L", (PAGE_SIZE[0] * 2, PAGE_SIZE[1] * 2), 0)
    ImageDraw.Draw(big).polygon([(x * 2, y * 2) for x, y in corners], fill=255)
    return big.resize(PAGE_SIZE, Image.Resampling.LANCZOS)


class PageRenderer(Renderer):
    def crop(self, png: bytes, box: Box) -> bytes:
        return cropping.crop(png, box)

    def brightness(self, png: bytes, box: Box) -> float:
        return cropping.brightness(png, box)

    def _fit(self, corners: list[Corner], png: bytes, faces: list[Box]) -> tuple[Image.Image, Rect, Placement]:
        """The drawing, resized and cropped to the panel's bounding box."""
        art, frame = Image.open(io.BytesIO(png)).convert("L"), bounds(corners)
        frame = Rect(int(frame.x), int(frame.y), int(frame.w) + 2, int(frame.h) + 2)
        placement = place(art.size, frame, faces, cropping.without_strips(art))
        size = round(art.width * placement.scale), round(art.height * placement.scale)
        left, top = round(frame.x - placement.left), round(frame.y - placement.top)
        fitted = art.resize(size, Image.Resampling.LANCZOS).crop((left, top, left + int(frame.w), top + int(frame.h)))
        return fitted, frame, placement

    def place_bubbles(self, page: Page, art: dict[int, bytes], faces: dict[int, list[Box]]) -> list[str]:
        notes = []
        for number, corners in page_shapes(page).items():
            panel = page.panels[number - 1]
            fitted, frame, placement = self._fit(corners, art[number], faces[number])
            size = Image.open(io.BytesIO(art[number])).size
            found = [placement.to_page(f, size) for f in faces[number]]
            notes += place_bubbles(panel, corners, frame, fitted, found, who_is_where(panel, found))
        return notes

    def page(self, page: Page, art: dict[int, bytes], faces: dict[int, list[Box]], title: str = "") -> bytes:
        sheet = Image.new("L", PAGE_SIZE, 255)
        shapes = page_shapes(page)
        for panel in page.panels:
            corners = shapes[panel.number]
            fitted, frame, placement = self._fit(corners, art[panel.number], faces[panel.number])
            size = Image.open(io.BytesIO(art[panel.number])).size
            # Faces in fractions of the visible part, for the skin tone.
            visible = [clipped for f in faces[panel.number]
                       if (clipped := within(placement.to_page(f, size), frame)) is not None]
            mask = shape_mask(corners)
            sheet.paste(screentone(fitted, visible), (int(frame.x), int(frame.y)),
                        mask.crop((int(frame.x), int(frame.y), int(frame.right), int(frame.bottom))))
            for bubble in panel.bubbles:
                draw_bubble(sheet, bubble, frame, mask)
            draw_border(sheet, corners)
        if title:
            ImageDraw.Draw(sheet).text((PAGE_SIZE[0] / 2, 30), printable(title.upper(), TITLE_FONT), fill=0,
                                       font=font(TITLE_FONT, 30), anchor="mm")
        return cropping.to_png(sheet)

    def export(self, chapter: Chapter, pages: list[bytes]) -> dict[str, bytes]:
        images = [Image.open(io.BytesIO(p)).convert("L") for p in pages]
        pdf = io.BytesIO()
        images[0].save(pdf, "PDF", save_all=True, append_images=images[1:], resolution=PDF_DPI, quality=95,
                       title=chapter.title)
        # A CBZ is a zip of pictures. ComicInfo.xml tells the reader app to turn the pages right to left.
        cbz = io.BytesIO()
        with zipfile.ZipFile(cbz, "w", zipfile.ZIP_STORED) as archive:
            for number, png in enumerate(pages, 1):
                archive.writestr(f"page_{number:03}.png", png)
            archive.writestr("ComicInfo.xml", '<?xml version="1.0" encoding="utf-8"?>\n<ComicInfo>'
                             f"<Title>{escape(chapter.title)}</Title><Number>{chapter.number}</Number>"
                             f"<PageCount>{len(pages)}</PageCount><BlackAndWhite>Yes</BlackAndWhite>"
                             "<Manga>YesAndRightToLeft</Manga></ComicInfo>")
        return {"pdf": pdf.getvalue(), "cbz": cbz.getvalue()}


def within(rect: Rect, frame: Rect) -> Box | None:
    x1, y1 = max(rect.x, frame.x), max(rect.y, frame.y)
    x2, y2 = min(rect.right, frame.right), min(rect.bottom, frame.bottom)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return Box(x=(x1 - frame.x) / frame.w, y=(y1 - frame.y) / frame.h, w=(x2 - x1) / frame.w, h=(y2 - y1) / frame.h)


def draw_border(sheet: Image.Image, corners: list[Corner]) -> None:
    """Double size for smooth slanted lines."""
    frame = bounds(corners).grow(BORDER + 2)
    ox, oy = int(frame.x), int(frame.y)
    size = int(frame.w) + 2, int(frame.h) + 2
    lines = Image.new("L", (size[0] * 2, size[1] * 2), 0)
    points = [((x - ox) * 2, (y - oy) * 2) for x, y in corners]
    draw = ImageDraw.Draw(lines)
    draw.line([*points, points[0], points[1]], fill=255, width=BORDER * 2, joint="curve")
    sheet.paste(0, (ox, oy), lines.resize(size, Image.Resampling.LANCZOS))
