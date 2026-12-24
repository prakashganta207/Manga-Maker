"""The Director: a layout per page, and shot, angle and composition per panel.

The model proposes. `apply_shot_rules` then enforces the camera rules in code, because a rule that must
always hold is cheaper and safer in code than in a prompt.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from core.domain import Angle, Chapter, Emotion, Page, Panel, Series, ShotType, Stage
from core.domain.enums import CLOSE_SHOTS, FAR_SHOTS
from core.pipeline.ask import ask
from core.pipeline.layouts import LAYOUTS, choose_layout
from core.pipeline.text import mentions, words
from core.ports import LLMPort, Prompt

STRONG = {Emotion.angry, Emotion.shocked, Emotion.afraid, Emotion.determined, Emotion.sad}


class PanelDirection(BaseModel):
    panel: int
    shot: ShotType
    angle: Angle
    composition: str = Field(description="where things are in the picture, a few words")


class PageDirection(BaseModel):
    page: int
    layout: str
    panels: list[PanelDirection] = Field(max_length=6)


class Direction(BaseModel):
    pages: list[PageDirection]


SYSTEM = """You are the director of a black-and-white shonen manga. For every page choose a layout, and for every \
panel choose the camera.

shot:
- establishing: a place seen from far away. Use it for panels without characters.
- wide: characters with their whole body, and the place around them.
- medium: one or two characters from the waist up.
- over_shoulder: looks past one character at another. Needs two characters.
- close_up: one face with hair and shoulders. For feelings.
- extreme_close_up: only the eyes or mouth of one face. Only for the strongest moment of a page.
angle: eye_level, low (heroic), high (small, weak), birds_eye, dutch (tilted, tense), fish_eye (bent city views).

Rules: change the shot often, never the same one three times in a row. Start with a far shot. Show strong \
feelings close."""


def camera_problems(direction: Direction, chapter: Chapter) -> list[str]:
    problems = []
    by_number = {p.page: p for p in direction.pages}
    for page in chapter.pages:
        directed = by_number.get(page.number)
        if directed is None:
            problems.append(f"Page {page.number} is missing.")
            continue
        missing = [p.number for p in page.panels if p.number not in {d.panel for d in directed.panels}]
        if missing:
            problems.append(f"Page {page.number}: panels {missing} are missing.")
        layout = LAYOUTS.get(directed.layout)
        if layout is None or layout.count != len(page.panels):
            fitting = [n for n, other in LAYOUTS.items() if other.count == len(page.panels)]
            problems.append(f"Page {page.number} has {len(page.panels)} panels, so its layout must be one of "
                            f"{', '.join(fitting)}, not '{directed.layout}'.")
    return problems


def same_place(a: str, b: str) -> bool:
    """The model words one place differently every time ("clock tower roof", "rooftop of the old tower").
    One shared place word is enough to call it the same."""
    ignore = {"the", "a", "of", "at", "on", "in", "by", "and", "old", "night", "day", "dawn", "dusk", "evening",
              "morning", "later", "three", "days", "city", "same", "above", "below", "over"}
    return bool((set(words(a)) - ignore) & (set(words(b)) - ignore)) or not a or not b


def focal_character(panel: Panel) -> str:
    """Whose face a close-up shows: the first speaker, else the first one named in the action."""
    for bubble in panel.bubbles:
        if bubble.speaker in panel.characters:
            return bubble.speaker
    named = [c for c in panel.characters if mentions(panel.action, c)]
    return min(named, key=lambda c: panel.action.lower().find(c.lower())) if named else panel.characters[0]


def apply_shot_rules(pages: list[Page]) -> list[str]:
    """Rules in order of priority; a later rule never undoes an earlier one."""
    notes: list[str] = []
    panels = [(page, panel) for page in pages for panel in page.panels]
    locked: set[int] = set()

    def change(panel: Panel, page: Page, shot: ShotType, why: str) -> None:
        if panel.shot != shot:
            notes.append(f"page {page.number} panel {panel.number}: {panel.shot.value} -> {shot.value} ({why})")
            panel.shot = shot

    seen: list[str] = []
    for page, panel in panels:
        # 1. Nobody in the picture: only a view of the place makes sense.
        if not panel.characters:
            if panel.shot not in FAR_SHOTS:
                change(panel, page, ShotType.establishing, "no characters")
            # A flat, straight view of a city is dull; the bent fish-eye view is the look we want. For an
            # important moment it replaces any other angle.
            if panel.intensity >= 4 or (panel.angle == Angle.eye_level and panel.intensity == 3):
                panel.angle = Angle.fish_eye
            locked.add(id(panel))
        # 2. A new place is shown from afar once, so the reader knows where we are. A strong feeling
        #    matters more, except in the very first panel.
        elif not seen or (panel.intensity < 4 and not any(same_place(s, panel.setting) for s in seen)):
            if panel.shot not in FAR_SHOTS:
                change(panel, page, ShotType.wide, "new place")
            locked.add(id(panel))
        seen.append(panel.setting)

    for page in pages:
        # 3. Strong feelings are shown close: the strongest moment of the page, and everyone who speaks
        #    in anger or shock.
        strong = [p for p in page.panels if p.characters and p.emotion in STRONG and p.intensity >= 4
                  and id(p) not in locked]
        peak = max(strong, key=lambda p: (p.intensity, bool(p.bubbles)), default=None)
        for panel in strong:
            speaks = any(b.speaker in panel.characters for b in panel.bubbles)
            if panel is peak or (speaks and panel.emotion in (Emotion.angry, Emotion.shocked)):
                if panel.shot not in CLOSE_SHOTS:
                    change(panel, page, ShotType.close_up, "strong feeling")
                locked.add(id(panel))
        # 4. At most one extreme close-up per page, and an angry face earns it first.
        close = [p for p in page.panels if p.shot in CLOSE_SHOTS and p.characters]
        angry = [p for p in close if p.emotion == Emotion.angry and p.intensity >= 4]
        extreme = angry or [p for p in close if p.shot == ShotType.extreme_close_up]
        winner = max(extreme, key=lambda p: p.intensity, default=None)
        for panel in close:
            change(panel, page, ShotType.extreme_close_up if panel is winner else ShotType.close_up,
                   "one extreme close-up per page")

    for page, panel in panels:
        # 5. Over the shoulder needs two people.
        if panel.shot == ShotType.over_shoulder and len(panel.characters) < 2:
            change(panel, page, ShotType.medium, "needs two characters")

    # 6. Not the same shot three times in a row.
    for (_, a), (_, b), (page, c) in zip(panels, panels[1:], panels[2:], strict=False):
        if a.shot == b.shot == c.shot and id(c) not in locked:
            change(c, page, ShotType.close_up if c.shot == ShotType.medium else ShotType.medium, "variety")

    for page, panel in panels:
        # 7. Close shots show one face. The other person can still speak from off-panel.
        if panel.shot in CLOSE_SHOTS and len(panel.characters) > 1:
            panel.characters = [focal_character(panel)]
        # 8. Far shots of people keep a level or high camera. From below the image model drew headless
        #    bodies in v1. Views without people may use any angle.
        if panel.shot in FAR_SHOTS and panel.characters and panel.angle in (Angle.low, Angle.dutch, Angle.fish_eye):
            notes.append(f"page {page.number} panel {panel.number}: angle {panel.angle.value} -> eye_level "
                         "(full body)")
            panel.angle = Angle.eye_level
    return notes


def rule_errors(pages: list[Page]) -> list[str]:
    """What must be true of every directed script. Used by the tests and by the 5-out-of-5 check."""
    errors = []
    for page in pages:
        layout = LAYOUTS.get(page.layout)
        if layout is None or layout.count != len(page.panels):
            errors.append(f"page {page.number}: layout '{page.layout}' does not fit {len(page.panels)} panels")
        if sum(p.shot == ShotType.extreme_close_up for p in page.panels) > 1:
            errors.append(f"page {page.number}: more than one extreme close-up")
        for p in page.panels:
            where = f"page {page.number} panel {p.number}"
            if not p.characters and p.shot not in FAR_SHOTS:
                errors.append(f"{where}: {p.shot.value} without characters")
            if p.shot in CLOSE_SHOTS and len(p.characters) != 1:
                errors.append(f"{where}: close shot with {len(p.characters)} characters")
            if p.shot == ShotType.over_shoulder and len(p.characters) < 2:
                errors.append(f"{where}: over_shoulder with one character")
            if len(p.characters) > 2:
                errors.append(f"{where}: more than two characters")
    if pages and pages[0].panels[0].shot not in FAR_SHOTS:
        errors.append("the chapter does not open with a far shot")
    return errors


def direct(llm: LLMPort, series: Series) -> None:
    chapter = series.chapter
    lines = []
    for page in chapter.pages:
        options = [f"{n} ({x.mood})" for n, x in LAYOUTS.items() if x.count == len(page.panels)]
        lines.append(f"\nPAGE {page.number}, {len(page.panels)} panels. Layouts: {'; '.join(options)}")
        lines += [f"  panel {p.number}: [{p.emotion.value}, intensity {p.intensity}] {p.action} (place: {p.setting}; "
                  f"characters: {', '.join(p.characters) or 'none'})" for p in page.panels]
    answer = ask(llm, Prompt(SYSTEM, "\n".join(lines)), Direction, stage=Stage.direct, agent="Director",
                 check=lambda d: camera_problems(d, chapter))

    directions = {(p.page, d.panel): (p, d) for p in answer.value.pages for d in p.panels}
    notes = []
    for page in chapter.pages:
        for panel in page.panels:
            if (page.number, panel.number) in directions:
                _, d = directions[page.number, panel.number]
                panel.shot, panel.angle, panel.composition = d.shot, d.angle, d.composition
            else:
                notes.append(f"page {page.number} panel {panel.number}: default camera")
    notes += apply_shot_rules(chapter.pages)
    proposed = {p.page: p.layout for p in answer.value.pages}
    previous = ""
    for page in chapter.pages:
        page.layout = previous = choose_layout(page.panels, proposed.get(page.number, ""), avoid=previous)
        if page.layout != proposed.get(page.number):
            notes.append(f"page {page.number}: layout {proposed.get(page.number)} -> {page.layout}")
    answer.step.notes = [*answer.step.notes, *(f"code: {n}" for n in notes)]
    series.steps.append(answer.step)
