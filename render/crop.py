from __future__ import annotations

import io

import numpy as np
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


def without_strips(art: Image.Image, most: float = 0.08) -> Box:
    """The drawing without empty strips along its edges. The image model sometimes copies the white margin
    of a comic page. A strip is one even tone, and the drawing behind it is clearly different."""
    grey = np.asarray(art.convert("L"), dtype=np.float32) / 255

    def strip(lines: np.ndarray) -> float:
        """How much of the height (0..1) is a strip at the top of these pixel rows."""
        limit = int(len(lines) * most)
        even = (np.abs(lines[:limit + 1] - lines[0].mean()) < 0.06).mean(axis=1) > 0.97
        count = int(even.argmin()) if not even.all() else 0
        if count < 3:
            return 0.0
        behind = lines[count + 3:count + 9].mean()
        return (count + 3) / len(lines) if abs(behind - lines[0].mean()) > 0.2 else 0.0

    top, bottom, left, right = (strip(view) for view in (grey, grey[::-1], grey.T, grey.T[::-1]))
    return Box(x=left, y=top, w=1 - left - right, h=1 - top - bottom)


def brightness(png: bytes, box: Box) -> float:
    return ImageStat.Stat(Image.open(io.BytesIO(crop(png, box))).convert("L")).mean[0] / 255
