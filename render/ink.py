"""Turn the model's soft grey drawing into printed manga: solid blacks, white paper and dot screentone.

Printing presses only have black ink. Grey is an illusion made of small dots: larger dots look darker
("halftone"). The dots are added at the final page size, because dots that are resized later turn into
ugly wave patterns (moiré).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from core.domain import Box

BLACK, WHITE = 0.24, 0.88       # darker than BLACK becomes solid ink, lighter than WHITE clean paper
DARKEST_SKIN = 0.50             # skin lighter than this is treated as paper; darker skin keeps its tone
DOT = 7.0                       # distance between dots in page pixels
ANGLE = 45.0                    # screens are tilted: the eye notices straight rows of dots


def dot_screen(width: int, height: int, spacing: float, angle: float = ANGLE) -> np.ndarray:
    """A smooth pattern of hills between 0 and 1. A pixel is inked where the picture is darker than the
    hill, so darker areas ink more of each hill: the dots grow."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    turn = np.deg2rad(angle)
    u = (x * np.cos(turn) + y * np.sin(turn)) * (2 * np.pi / spacing)
    v = (-x * np.sin(turn) + y * np.cos(turn)) * (2 * np.pi / spacing)
    hills = (np.cos(u) + np.cos(v)) / 4 + 0.5
    # Rank-equalise, so 30% grey really inks 30% of the pixels.
    levels = np.sort(hills[:256, :256].ravel())
    return (np.searchsorted(levels, hills.ravel()) / levels.size).reshape(hills.shape).astype(np.float32)


def paper_white(art: Image.Image, faces: list[Box]) -> float:
    """Which grey should become white paper? Manga leaves skin unprinted, but the image model often paints
    it grey. So the brightness of the largest face decides. A half-shadowed angry face keeps its shadow,
    because its lit half sets the level."""
    grey = np.asarray(art.convert("L"), dtype=np.float32) / 255.0
    level = min(WHITE, max(0.6, float(np.percentile(grey, 97))))      # a dim picture still needs some white
    if faces:
        f = faces[0]
        h, w = grey.shape
        # The middle of the box: cheeks and nose, not hair.
        skin = grey[int((f.y + f.h * 0.45) * h):int((f.y + f.h * 0.9) * h),
                    int((f.x + f.w * 0.25) * w):int((f.x + f.w * 0.75) * w)]
        if skin.size > 200:                 # in a tiny face there is no skin to measure
            tone = float(np.percentile(skin, 60))
            if tone >= DARKEST_SKIN:
                level = min(level, tone - 0.02)
    return level


def spread(values: np.ndarray, reach: int, pick: np.ufunc) -> np.ndarray:
    """The lightest (np.maximum) or darkest (np.minimum) value within `reach` pixels, like Pillow's
    MaxFilter but about 20 times faster: each round doubles the distance already covered."""
    for axis in (0, 1):
        padded = np.pad(values, [(reach, reach) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
        covered, size = 1, 2 * reach + 1
        while covered < size:
            step = min(covered, size - covered)
            ahead = padded[step:] if axis == 0 else padded[:, step:]
            here = padded[:-step] if axis == 0 else padded[:, :-step]
            padded, covered = pick(here, ahead), covered + step
        values = padded
    return values


def screentone(art: Image.Image, faces: list[Box] = ()) -> Image.Image:
    """Greyscale art at final size -> ink lines plus dots. Works at double size for smooth edges."""
    size, white = art.size, paper_white(art, list(faces))
    big = art.convert("L").resize((size[0] * 2, size[1] * 2), Image.Resampling.LANCZOS)
    grey = np.asarray(big, dtype=np.float32) / 255.0
    # The picture without its thin dark lines (grow the light areas, then shrink them back). Without this
    # step every line would drag a fringe of dots along.
    flat = Image.fromarray(spread(spread(np.asarray(big), 5, np.maximum), 5, np.minimum))
    calm = np.asarray(flat.filter(ImageFilter.GaussianBlur(1)), dtype=np.float32) / 255.0
    around = np.asarray(big.filter(ImageFilter.GaussianBlur(14)), dtype=np.float32) / 255.0

    tone = np.clip((calm - BLACK) / (white - BLACK), 0, 1)
    dots = np.where(dot_screen(big.width, big.height, DOT * 2) < tone, 1.0, 0.0)
    # Lines: clearly darker than what surrounds them, or simply dark. They are solid ink.
    line = np.clip((around - grey - 0.05) * 7, 0, 1) * np.clip((white - 0.06 - grey) * 5, 0, 1)
    solid = np.clip((BLACK + 0.03 - grey) * 25, 0, 1)
    ink = np.maximum(line, solid)
    # Highlights thinner than a dot (a glint in the eye, a shine on hair) stay white.
    shine = np.clip((grey - around - 0.10) * 6, 0, 1)
    result = np.minimum(np.maximum(dots, shine), 1 - ink)
    return Image.fromarray((result * 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS)
