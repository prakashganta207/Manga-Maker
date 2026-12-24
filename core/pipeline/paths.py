"""Generation paths: the shot decides how a panel is drawn.

One recipe for everything was v1's biggest mistake. A strong character reference is a picture of a large
figure, so in a wide shot it pulled the camera in until the head was out of the picture.

| path       | when                    | references                                     |
|------------|-------------------------|------------------------------------------------|
| background | nobody in the panel     | none                                           |
| face       | (extreme) close-up      | head-and-shoulders portrait, strong            |
| figure     | wide, establishing      | full-body front view, weak; full-body tags     |
| solo       | medium, one person      | full-body front view, medium                   |
| duo        | two people              | one reference and one prompt per half          |
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from core.domain import Character, Panel
from core.domain.enums import CLOSE_SHOTS, FAR_SHOTS
from core.pipeline import prompts
from core.ports import Reference, Region


@dataclass(frozen=True)
class Path:
    name: str
    reference_weight: float


BACKGROUND = Path("background", 0.0)
FACE = Path("face", 0.6)
FIGURE = Path("figure", 0.25)
SOLO = Path("solo", 0.5)
DUO = Path("duo", 0.55)
DUO_FAR = Path("duo", 0.3)


def choose_path(panel: Panel, characters: list[Character]) -> Path:
    if not characters:
        return BACKGROUND
    if len(characters) > 1:
        return DUO_FAR if panel.shot in FAR_SHOTS else DUO
    if panel.shot in CLOSE_SHOTS:
        return FACE
    return FIGURE if panel.shot in FAR_SHOTS else SOLO


def plan_request(path: Path, panel: Panel, characters: list[Character],
                 read: Callable[[str], bytes]) -> tuple[str, str, list[Reference]]:
    """(prompt, negative prompt, references) for this path. `read` loads a reference picture."""
    negative = prompts.negative_prompt(panel, characters)
    if path.name == "background":
        return prompts.background_prompt(panel), negative, []

    def picture(character: Character) -> str:
        sheets = character.sheets
        return (sheets.portrait if path.name == "face" else sheets.front) or sheets.front

    ready = all(picture(c) for c in characters)
    if path.name == "duo" and ready:
        # The first character stands on the left. A small overlap in the middle lets them touch.
        halves = [Region(0.0, 0.52), Region(0.48, 1.0)]
        references = [Reference(read(picture(c)), path.reference_weight, half, prompts.region_prompt(c, panel))
                      for c, half in zip(characters, halves, strict=True)]
        return prompts.people_prompt(panel, characters, regional=True), negative, references
    references = [Reference(read(picture(c)), path.reference_weight) for c in characters] if ready else []
    return prompts.people_prompt(panel, characters), negative, references
