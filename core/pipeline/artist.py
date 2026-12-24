"""The Panel artist: draws one panel in three steps, like a manga studio.

    draft (small, quick) -> final (the draft enlarged and redrawn) -> line art of the final

The draft decides the composition cheaply; image to image keeps it while adding detail. All three pictures
are kept, and because they line up exactly, a process strip can be cut from them.
"""

from __future__ import annotations

from core.domain import Attempt, Character, Panel, Series
from core.pipeline.layouts import LAYOUTS, slot_shape
from core.pipeline.paths import choose_path, plan_request
from core.ports import ImagePort, ImageRequest, Start, Storage

PIXELS = 1024 * 1024          # SDXL was trained on pictures of about one megapixel
DRAFT_SCALE = 0.75
DRAFT_STEPS = 16
FINAL_STEPS = 28
CHANGE = 0.5                  # how much the final may differ from the draft


def image_size(aspect: float, scale: float = 1.0) -> tuple[int, int]:
    """Width and height for a slot's shape: about one megapixel, in steps of 64 as the model expects.
    Very long shapes are limited (the model repeats itself there); the page then crops a little."""
    aspect = min(2.2, max(0.55, aspect))
    height = (PIXELS / aspect) ** 0.5
    return tuple(int(round(side * scale / 64)) * 64 for side in (height * aspect, height))


def panel_seed(series: Series, page: int, panel: int, attempt: int) -> int:
    """The same story and seed give the same pictures; every attempt gets a new one."""
    return (series.seed * 1_000_003 + page * 10_007 + panel * 101 + attempt * 7_919) % 2**32


def draw_panel(images: ImagePort, storage: Storage, series: Series, page_number: int, layout: str,
               panel: Panel) -> Attempt:
    characters: list[Character] = [c for name in panel.characters if (c := series.character(name))]
    number = len(panel.attempts) + 1
    seed = panel_seed(series, page_number, panel.number, number)
    aspect, _ = slot_shape(LAYOUTS[layout].slots()[panel.number - 1])
    path = choose_path(panel, characters)
    prompt, negative, references = plan_request(path, panel, characters,
                                                lambda name: storage.read(series.id, name))
    name = f"panels/p{page_number}_{panel.number}_a{number}"

    width, height = image_size(aspect, DRAFT_SCALE)
    draft = images.generate(ImageRequest(prompt, negative, width, height, seed, DRAFT_STEPS, references))
    width, height = image_size(aspect)
    final = images.generate(ImageRequest(prompt, negative, width, height, seed, FINAL_STEPS, references,
                                         Start(draft.png, CHANGE)))
    lines = images.lineart(final.png)
    attempt = Attempt(number=number, seed=seed, path=path.name, prompt=prompt, negative=negative,
                      draft=storage.write(series.id, f"{name}_draft.png", draft.png),
                      lineart=storage.write(series.id, f"{name}_lineart.png", lines.png),
                      final=storage.write(series.id, f"{name}_final.png", final.png),
                      seconds=round(draft.seconds + lines.seconds + final.seconds, 1), notes=final.notes)
    panel.attempts = [*panel.attempts, attempt]
    panel.chosen = number
    return attempt
