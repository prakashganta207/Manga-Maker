"""The Panel artist: draws one panel in three steps, like a manga studio.

    draft (small, quick) -> final (the draft enlarged and redrawn) -> line art of the final

The draft decides the composition cheaply; image to image keeps it while adding detail. All three pictures
are kept, and because they line up exactly, a process strip can be cut from them.
"""

from __future__ import annotations

from core.domain import Attempt, Character, Panel, Series, Sex
from core.domain.enums import FAR_SHOTS
from core.pipeline.layouts import LAYOUTS, slot_shape
from core.pipeline.likeness import Recogniser
from core.pipeline.paths import choose_path, duo_references, plan_request
from core.ports import ImagePort, ImageRequest, Start, Storage

PIXELS = 1024 * 1024          # SDXL was trained on pictures of about one megapixel
DRAFT_SCALE = 0.75
DRAFT_STEPS = 16
DRAFT_TRIES = 3
FINAL_STEPS = 28


def image_size(aspect: float, scale: float = 1.0) -> tuple[int, int]:
    """Width and height for a slot's shape: about one megapixel, in steps of 64 as the model expects.
    Very long shapes are limited (the model repeats itself there); the page then crops a little."""
    aspect = min(2.2, max(0.55, aspect))
    height = (PIXELS / aspect) ** 0.5
    return tuple(int(round(side * scale / 64)) * 64 for side in (height * aspect, height))


def panel_seed(series: Series, page: int, panel: int, attempt: int) -> int:
    """The same story and seed give the same pictures; every attempt gets a new one."""
    return (series.seed * 1_000_003 + page * 10_007 + panel * 101 + attempt * 7_919) % 2**32


def sides(series: Series, characters: list[Character], draft: bytes,
          eyes: Recogniser | None) -> tuple[list[Character], float]:
    """Who stands on the left in the draft, and where to split the picture between them."""
    found = eyes.match(series, characters, draft) if eyes else []
    if len(found) == 2:
        found.sort(key=lambda match: match[1].cx)
        middle = (found[0][1].cx + found[1][1].cx) / 2
        return [match[0] for match in found], min(0.8, max(0.2, middle))
    if len(found) == 1:                       # the other one shows their back
        seen, face, _ = found[0]
        other = next(c for c in characters if c is not seen)
        return ([seen, other] if face.cx < 0.5 else [other, seen]), 0.5
    # No face found: the model usually draws people in the order of the prompt.
    return sorted(characters, key=lambda c: c.sex != Sex.male), 0.5


def draw_panel(images: ImagePort, storage: Storage, series: Series, page_number: int, layout: str,
               panel: Panel, eyes: Recogniser | None = None) -> Attempt:
    characters: list[Character] = [c for name in panel.characters if (c := series.character(name))][:2]
    number = len(panel.attempts) + 1
    seed = panel_seed(series, page_number, panel.number, number)
    aspect, _ = slot_shape(LAYOUTS[layout].slots()[panel.number - 1])
    path = choose_path(panel, characters)

    def read(file: str) -> bytes:
        return storage.read(series.id, file)

    prompt, negative, references = plan_request(path, panel, characters, read)
    name = f"panels/p{page_number}_{panel.number}_a{number}"

    width, height = image_size(aspect, DRAFT_SCALE)
    check_pair = eyes is not None and path.name == "duo" and panel.shot not in FAR_SHOTS
    drafts, seconds = 0, 0.0
    while True:
        # Two people: both faces must be visible, or nobody can tell (us included) who is who. A new draft
        # is quick, so ask again a few times before the slow redraw.
        draft = images.generate(ImageRequest(prompt, negative, width, height, seed + drafts, DRAFT_STEPS, references))
        drafts, seconds = drafts + 1, seconds + draft.seconds
        if not check_pair or drafts == DRAFT_TRIES or len(eyes.match(series, characters, draft.png)) == 2:
            break
    order = characters
    if path.name == "duo":
        order, split = sides(series, characters, draft.png, eyes)
        references = duo_references(path, panel, *order, split, read)
    width, height = image_size(aspect)
    final = images.generate(ImageRequest(prompt, negative, width, height, seed, FINAL_STEPS, references,
                                         Start(draft.png, path.change)))
    lines = images.lineart(final.png)
    attempt = Attempt(number=number, seed=seed, path=path.name, prompt=prompt, negative=negative,
                      draft=storage.write(series.id, f"{name}_draft.png", draft.png),
                      lineart=storage.write(series.id, f"{name}_lineart.png", lines.png),
                      final=storage.write(series.id, f"{name}_final.png", final.png),
                      left_to_right=[c.name for c in order],
                      clip_scores=eyes.score(series, panel, final.png) if eyes else {},
                      seconds=round(seconds + lines.seconds + final.seconds, 1),
                      notes=[*final.notes, *([f"{drafts} drafts until both faces were visible"] if drafts > 1 else [])])
    panel.attempts = [*panel.attempts, attempt]
    panel.chosen = number
    return attempt
