"""Generation paths: the shot decides how a panel is drawn.

One recipe for everything was v1's biggest mistake. A strong character reference is a picture of a large
figure, so in a wide shot it pulled the camera in until the head was out of the picture.

| path       | when                    | references                                               |
|------------|-------------------------|----------------------------------------------------------|
| background | nobody in the panel     | none                                                     |
| face       | (extreme) close-up      | portrait with the same emotion, strong                   |
| figure     | wide, establishing      | full-body front view, weak; full-body tags               |
| solo       | medium, one person      | portrait with the same emotion, medium                   |
| duo        | two people              | none in the draft; in the redraw one per person, placed  |
|            |                         | on the side where the draft put them                     |

References also start late: the first steps of a drawing decide where things are, and there the reference
would push its own plain backdrop and pose into the panel.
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
    weight: float = 0.0          # strength of the reference
    begin: float = 0.0           # part of the drawing the prompt decides alone
    change: float = 0.5          # how much the redraw may differ from the draft


BACKGROUND = Path("background")
FACE = Path("face", 0.6, 0.2)
FIGURE = Path("figure", 0.35, 0.3)
SOLO = Path("solo", 0.5, 0.3)
# The draft of a duo has the right people but mixed-up details, so its redraw may change more.
DUO = Path("duo", 0.7, 0.2, 0.7)
DUO_FAR = Path("duo", 0.4, 0.2, 0.6)


def choose_path(panel: Panel, characters: list[Character]) -> Path:
    if not characters:
        return BACKGROUND
    if len(characters) > 1:
        return DUO_FAR if panel.shot in FAR_SHOTS else DUO
    if panel.shot in CLOSE_SHOTS:
        return FACE
    return FIGURE if panel.shot in FAR_SHOTS else SOLO


def picture(character: Character, panel: Panel) -> str:
    """Which reference sheet fits this panel. Close and medium shots lean on the face with the right emotion."""
    sheets = character.sheets
    return sheets.front if panel.shot in FAR_SHOTS else sheets.expressions.get(panel.emotion, sheets.portrait)


def plan_request(path: Path, panel: Panel, characters: list[Character],
                 read: Callable[[str], bytes]) -> tuple[str, str, list[Reference]]:
    """(prompt, negative prompt, references) for the draft. `read` loads a reference picture."""
    negative = prompts.negative_prompt(panel, characters)
    if path.name == "background":
        return prompts.background_prompt(panel), negative, []
    references = []
    if path.name != "duo" and picture(characters[0], panel):
        references = [Reference(read(picture(characters[0], panel)), path.weight, begin=path.begin)]
    return prompts.people_prompt(panel, characters), negative, references


def duo_references(path: Path, panel: Panel, left: Character, right: Character, split: float,
                   read: Callable[[str], bytes]) -> list[Reference]:
    """One reference and one set of tags per person, each only on their own side of `split`."""
    if not (picture(left, panel) and picture(right, panel)):
        return []
    return [Reference(read(picture(c, panel)), path.weight, side, prompts.region_prompt(c, panel), path.begin)
            for c, side in ((left, Region(0.0, split)), (right, Region(split, 1.0)))]
