from __future__ import annotations

import io

from PIL import Image, ImageStat

from core.domain import Box


def to_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def crop(png: bytes, box: Box) -> bytes:
    image = Image.open(io.BytesIO(png))
    left, top = int(box.x * image.width), int(box.y * image.height)
    return to_png(image.crop((left, top, max(left + 1, round(box.x2 * image.width)),
                              max(top + 1, round(box.y2 * image.height)))))


def brightness(png: bytes, box: Box) -> float:
    return ImageStat.Stat(Image.open(io.BytesIO(crop(png, box))).convert("L")).mean[0] / 255
