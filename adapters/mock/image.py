"""A fake image model: draws a simple grey scene whose pattern depends on the seed and prompt."""

from __future__ import annotations

import io
import random
import zlib

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from core.ports import ImagePort, ImageRequest, ImageResult


def to_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


class MockImage(ImagePort):
    def __init__(self) -> None:
        self.requests: list[ImageRequest] = []
        self.released = 0

    def generate(self, request: ImageRequest) -> ImageResult:
        self.requests.append(request)
        rng = random.Random(request.seed ^ zlib.crc32(request.prompt.encode()))
        w, h = request.width, request.height
        image = Image.new("L", (w, h), rng.randint(190, 240))
        draw = ImageDraw.Draw(image)
        x = 0
        while x < w:                                   # a skyline
            step = rng.randint(w // 14 + 1, w // 6 + 2)
            draw.rectangle((x, rng.randint(h // 4, h * 2 // 3), x + step, h), fill=rng.randint(60, 170), outline=0)
            x += step
        if "no humans" not in request.prompt:          # a head with two eyes
            r = min(w, h) // 5
            cx, cy = w // 2, h // 2
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=250, outline=0, width=4)
            for side in (-1, 1):
                draw.ellipse((cx + side * r // 2 - 6, cy - 8, cx + side * r // 2 + 6, cy + 8), fill=0)
        return ImageResult(to_png(image))

    def lineart(self, png: bytes) -> ImageResult:
        edges = Image.open(io.BytesIO(png)).convert("L").filter(ImageFilter.FIND_EDGES)
        return ImageResult(to_png(ImageOps.invert(edges)))

    def release(self) -> None:
        self.released += 1
