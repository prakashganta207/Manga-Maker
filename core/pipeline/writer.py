"""The Writer, in two passes.

Pass 1 turns the story into a beat sheet: who is in it and which moments matter.
Pass 2 turns the beats into pages and panels with dialogue, captions and sound effects.
Two small questions work better than one big one: a small model that must find the moments, pace the
pages and write the dialogue at the same time forgets half of the story.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from core.domain import (
    Beat, BeatSheet, Bubble, BubbleKind, Chapter, Emotion, Importance, Page, Panel, Series, Stage,
)
from core.pipeline.ask import ask
from core.pipeline.text import clean_tags, covered, mentions, quotes
from core.ports import LLMPort, Prompt

PANELS_PER_PAGE = 5      # the most a page may hold; 4 reads best
MAX_SPEECH_WORDS = 16
MAX_CAPTION_WORDS = 18


# ------------------------------------------------------------------ pass 1: beats
BEATS_SYSTEM = """You are the writer of a black-and-white shonen manga. Break the story into beats: the single \
moments a reader must see, in story order.

Rules:
- cast: every person or animal with a name, exactly as named in the story. sex: male, female, or none for \
animals. species: "human", or the animal, e.g. "cat". The one or two most important are "main".
- beats: one moment each. Do not skip the ending. Do not invent events.
- summary: what we SEE, in one short sentence.
- setting: the place and the time of day in a few words. Use the same words again while the place is the same.
- emotion: the strongest feeling in that moment.
- intensity: 1 (quiet) to 5 (the climax). Use 5 only once or twice.
- characters: only the names visible in that moment. Leave it empty for a moment that shows only a place or things."""


def check_beats(sheet: BeatSheet, story: str, most: int) -> list[str]:
    problems = []
    if not sheet.beats:
        problems.append("There are no beats.")
    if len(sheet.beats) > most:
        problems.append(f"There are {len(sheet.beats)} beats, but at most {most} fit. Merge small moments.")
    for member in sheet.cast:
        if not mentions(story, member.name):
            problems.append(f"'{member.name}' is in the cast but not in the story.")
    names = {m.name.lower() for m in sheet.cast}
    unknown = sorted({c for b in sheet.beats for c in b.characters if c.lower() not in names})
    if unknown:
        problems.append(f"These characters are in beats but not in the cast: {', '.join(unknown)}.")
    return problems


def repair_beats(sheet: BeatSheet, story: str, most: int) -> tuple[BeatSheet, list[str]]:
    """Fix in code what the model still got wrong. Returns the sheet and what was changed."""
    notes = []
    cast = []
    for member in sheet.cast:
        if not mentions(story, member.name):
            notes.append(f"removed '{member.name}' (not in the story)")
        elif member.name.lower() not in {m.name.lower() for m in cast}:
            cast.append(member)
    if cast and not any(m.importance == Importance.main for m in cast):
        cast[0] = cast[0].model_copy(update={"importance": Importance.main})
        notes.append(f"made {cast[0].name} a main character")
    names = {m.name.lower(): m.name for m in cast}
    beats = [b.model_copy(update={"characters": known_names(b.characters, names)}) for b in sheet.beats]
    while len(beats) > most:
        # Merge the quietest beat into its neighbour, so nothing from the story is lost.
        i = min(range(1, len(beats)), key=lambda n: beats[n].intensity + beats[n - 1].intensity)
        a, b = beats[i - 1], beats[i]
        strong = a if a.intensity >= b.intensity else b
        beats[i - 1:i + 1] = [strong.model_copy(update={
            "summary": f"{a.summary.rstrip('.')}. {b.summary}",
            "characters": list(dict.fromkeys(a.characters + b.characters))})]
        notes.append("merged two quiet beats to fit the page budget")
    beats = [b.model_copy(update={"id": n}) for n, b in enumerate(beats, 1)]
    return sheet.model_copy(update={"cast": cast, "beats": beats}), notes


def known_names(found: list[str], names: dict[str, str]) -> list[str]:
    """Keep only cast members, spelled like the cast list, without doubles."""
    return list(dict.fromkeys(names[f.lower()] for f in found if f.lower() in names))


def write_beats(llm: LLMPort, series: Series) -> None:
    chapter = series.chapter
    most = chapter.max_pages * PANELS_PER_PAGE - 1
    user = (f"The manga has {chapter.max_pages} pages, so write {chapter.max_pages * 3} to {most} beats.\n\n"
            f"STORY:\n{chapter.story.strip()}")
    answer = ask(llm, Prompt(BEATS_SYSTEM, user), BeatSheet, stage=Stage.write_beats, agent="Writer: beats",
                 check=lambda sheet: check_beats(sheet, chapter.story, most))
    sheet, notes = repair_beats(answer.value, chapter.story, most)
    if not sheet.beats:
        raise ValueError("The Writer found no beats in this story.")
    answer.step.notes = [*answer.step.notes, *(f"code: {n}" for n in notes)]
    chapter.beat_sheet = sheet
    chapter.title = sheet.title
    series.title = series.title or sheet.title
    series.steps.append(answer.step)


# ------------------------------------------------------------------ pass 2: pages
class Line(BaseModel):
    speaker: str
    text: str
    shouted: bool


class PanelDraft(BaseModel):
    """What the Writer decides about a panel. Camera and layout are the Director's job."""

    beat_ids: list[int] = Field(description="the beats this panel shows")
    setting: str
    characters: list[str] = Field(description="names visible in the picture, at most 2; empty = only a place")
    action: str = Field(description="one sentence: what we see at this frozen moment")
    action_tags: list[str] = Field(max_length=6, description="2-5 short drawing tags for pose and gesture")
    background_tags: list[str] = Field(max_length=6, description="2-5 short drawing tags for the place and light")
    emotion: Emotion
    dialogue: list[Line] = Field(max_length=2)
    caption: str = Field(description="narration box, or empty")
    sfx: list[str] = Field(max_length=2, description="sound effects such as CLANK, or empty")


class PageDraft(BaseModel):
    panels: list[PanelDraft] = Field(max_length=6)


class PagesDraft(BaseModel):
    pages: list[PageDraft]


PAGES_SYSTEM = f"""You are the writer of a black-and-white shonen manga. Turn the beats into pages and panels.

Rules:
- Each page has 3 to {PANELS_PER_PAGE} panels. Every beat gets at least one panel, in story order.
- A panel is ONE frozen moment, not a sequence.
- characters: at most 2 names. At least one panel should show only a place or things, with no characters.
- dialogue: use the story's own spoken lines, word for word, each once, in the panel of the person who says it. \
At most {MAX_SPEECH_WORDS} words per line. shouted is true when the line is shouted or angry.
- caption: a short narration line, at most {MAX_CAPTION_WORDS} words, that tells what the picture can NOT show: \
time passing, a thought, the mood ("Three days later."). Never describe the picture. At most two per page.
- sfx: one or two short sound words in capitals (CLANK, BLINK, WHOOSH) where things move, break or switch off. \
Panels of people talking have none.
- action_tags and background_tags are for an image model that only knows short tags of 1 to 3 words. Write what is \
VISIBLE: "running", "clenched fist", "looking back", "night sky", "rooftop", "rain". No names, no feelings, no \
sounds, no sentences, no colours."""


def punctuated(line: str, shouted: bool) -> str:
    """"Peace offering," he said. -> the quote ends in a comma, but the bubble needs a full stop."""
    text = line.strip().strip('"“”').strip().rstrip(",;").rstrip()
    if text and text[-1] not in ".!?…-~":
        text += "!" if shouted else "."
    return text


def bubbles_of(draft: PanelDraft) -> list[Bubble]:
    bubbles = []
    if draft.caption.strip():
        bubbles.append(Bubble(kind=BubbleKind.caption, text=draft.caption.strip()))
    for line in draft.dialogue:
        text = punctuated(line.text, line.shouted)
        if not text:
            continue
        if line.speaker.strip().lower() in ("", "narrator", "narration", "caption"):
            bubbles.append(Bubble(kind=BubbleKind.caption, text=text))
        else:
            bubbles.append(Bubble(kind=BubbleKind.shout if line.shouted else BubbleKind.speech, text=text,
                                  speaker=line.speaker.strip()))
    for sound in draft.sfx:
        word = "".join(ch for ch in sound.upper() if ch.isalpha() or ch in " -!").strip()
        if word and len(word) <= 12:
            bubbles.append(Bubble(kind=BubbleKind.sfx, text=word))
    return bubbles


def check_pages(draft: PagesDraft, chapter: Chapter) -> list[str]:
    problems = []
    panels = [p for page in draft.pages for p in page.panels]
    if not panels:
        return ["There are no panels."]
    if len(draft.pages) > chapter.max_pages:
        problems.append(f"There are {len(draft.pages)} pages, but only {chapter.max_pages} are allowed.")
    for number, page in enumerate(draft.pages, 1):
        if not 2 <= len(page.panels) <= PANELS_PER_PAGE:
            problems.append(f"Page {number} has {len(page.panels)} panels. Use 3 to {PANELS_PER_PAGE}.")
    shown = {i for p in panels for i in p.beat_ids}
    missing = [b.id for b in chapter.beat_sheet.beats if b.id not in shown]
    if missing:
        problems.append(f"These beats have no panel: {missing}.")
    spoken = " ".join(line.text for p in panels for line in p.dialogue)
    for quote in quotes(chapter.story):
        if covered(quote, spoken) < 0.6:
            problems.append(f'The spoken line "{quote}" is missing from the dialogue.')
    for p in panels:
        problems += [f'This line is too long, use at most {MAX_SPEECH_WORDS} words: "{line.text}"'
                     for line in p.dialogue if len(line.text.split()) > MAX_SPEECH_WORDS]
        if len(p.caption.split()) > MAX_CAPTION_WORDS:
            problems.append(f'This caption is too long, use at most {MAX_CAPTION_WORDS} words: "{p.caption}"')
    return problems


def build_pages(draft: PagesDraft, chapter: Chapter) -> tuple[list[Page], list[str]]:
    """Turn the draft into Pages and repair what is still wrong. The result always satisfies the rules
    in `script_errors`."""
    notes: list[str] = []
    sheet = chapter.beat_sheet
    names = {m.name.lower(): m.name for m in sheet.cast}
    beats = {b.id: b for b in sheet.beats}

    groups = [[_panel(p, beats, names, notes) for p in page.panels] for page in draft.pages]
    panels = [p for group in groups for p in group]

    shown = {i for p in panels for i in p.beat_ids}
    for beat in sheet.beats:
        if beat.id not in shown:
            at = next((n for n, p in enumerate(panels) if min(p.beat_ids, default=0) > beat.id), len(panels))
            panels.insert(at, _panel_from_beat(beat))
            notes.append(f"added a panel for forgotten beat {beat.id}")
            groups = []                                   # the page breaks no longer fit

    most = chapter.max_pages * PANELS_PER_PAGE
    while len(panels) > most:
        # Drop the least needed panel: no lettering, and its beats are shown elsewhere if possible.
        def cost(n: int) -> tuple:
            p = panels[n]
            others = {i for m, q in enumerate(panels) if m != n for i in q.beat_ids}
            return (not set(p.beat_ids) <= others, len(p.bubbles), p.intensity)
        n = min(range(len(panels)), key=cost)
        gone = panels.pop(n)
        neighbour = panels[max(0, n - 1)]
        neighbour.beat_ids = sorted({*neighbour.beat_ids, *gone.beat_ids})
        notes.append(f"dropped a panel to fit {chapter.max_pages} pages")
        groups = []

    good = groups and len(groups) <= chapter.max_pages and all(2 <= len(g) <= PANELS_PER_PAGE for g in groups)
    if not good:
        groups = _spread(panels, chapter.max_pages)
        notes.append("re-flowed the panels over the pages")
    pages = [Page(number=n, panels=[p.model_copy(update={"number": i}) for i, p in enumerate(group, 1)])
             for n, group in enumerate(groups, 1)]
    for page in pages:
        _drop_repeated_sfx(page)
    dropped = _drop_needless_captions(pages)
    if dropped:
        notes.append(f"dropped {dropped} captions that only described the picture")
    return pages, notes


def _spread(panels: list[Panel], max_pages: int) -> list[list[Panel]]:
    """Even page breaks, about 4 panels per page."""
    count = min(max_pages, max(1, round(len(panels) / 4)))
    while len(panels) > count * PANELS_PER_PAGE:
        count += 1
    size, extra = divmod(len(panels), count)
    result, start = [], 0
    for n in range(count):
        end = start + size + (n < extra)
        result.append(panels[start:end])
        start = end
    return result


def _panel(draft: PanelDraft, beats: dict[int, Beat], names: dict[str, str], notes: list[str]) -> Panel:
    mine = [beats[i] for i in dict.fromkeys(draft.beat_ids) if i in beats]
    visible = known_names(draft.characters, names)
    speakers = known_names([line.speaker for line in draft.dialogue], names)
    if not visible:
        # Small models often leave this list empty although the action names someone (seen in v1).
        visible = [n for n in names.values() if mentions(draft.action, n)] or speakers
        if visible:
            notes.append(f"filled in the characters {', '.join(visible)}")
    elif not speakers and not any(mentions(draft.action, n) for n in visible):
        # "Drones fall into the river" with two characters listed: the picture is about the place.
        notes.append(f"removed {', '.join(visible)} from a panel that shows only a place or things")
        visible = []
    # Speakers first: a panel shows at most two people, and a third voice can come from off-panel.
    visible = list(dict.fromkeys([*speakers, *visible]))[:2]
    return Panel(
        number=1, beat_ids=[b.id for b in mine], characters=visible, setting=draft.setting.strip(),
        action=draft.action.strip(), action_tags=clean_tags(draft.action_tags, list(names.values())),
        background_tags=clean_tags(draft.background_tags, list(names.values())), emotion=draft.emotion,
        intensity=max((b.intensity for b in mine), default=3), bubbles=bubbles_of(draft))


def _panel_from_beat(beat: Beat) -> Panel:
    return Panel(number=1, beat_ids=[beat.id], characters=beat.characters[:2], setting=beat.setting,
                 action=beat.summary, background_tags=clean_tags([beat.setting], []), emotion=beat.emotion,
                 intensity=beat.intensity)


def _drop_needless_captions(pages: list[Page]) -> int:
    """Small models narrate every panel ("Aya grabs Kenji's collar" over a picture of exactly that).
    A caption stays when it opens the chapter, or when it says something the action does not and the
    panel before it had none."""
    dropped, before = 0, False
    for page in pages:
        for panel in page.panels:
            opening = page.number == 1 and panel.number == 1
            keep = []
            for bubble in panel.bubbles:
                if bubble.kind == BubbleKind.caption and not opening and (
                        before or covered(bubble.text, f"{panel.action} {panel.setting}") > 0.5):
                    dropped += 1
                    continue
                keep.append(bubble)
            panel.bubbles = keep
            before = any(b.kind == BubbleKind.caption for b in keep)
    return dropped


def _drop_repeated_sfx(page: Page) -> None:
    seen: set[str] = set()
    for panel in page.panels:
        keep = []
        for bubble in panel.bubbles:
            if bubble.kind == BubbleKind.sfx:
                if bubble.text in seen:
                    continue
                seen.add(bubble.text)
            keep.append(bubble)
        panel.bubbles = keep


def write_pages(llm: LLMPort, series: Series) -> None:
    chapter = series.chapter
    sheet = chapter.beat_sheet
    cast = "\n".join(f"- {m.name}: {m.sex.value}, {m.species}, {m.importance.value}" for m in sheet.cast)
    beats = "\n".join(f"{b.id}. [{b.emotion.value}, intensity {b.intensity}] {b.summary} "
                      f"(place: {b.setting}; characters: {', '.join(b.characters) or 'none'})" for b in sheet.beats)
    user = (f"Write exactly {chapter.max_pages} pages with {len(sheet.beats)} to "
            f"{chapter.max_pages * PANELS_PER_PAGE} panels in total.\n\nCAST:\n{cast}\n\nBEATS:\n{beats}\n\n"
            f"STORY (for the exact dialogue):\n{chapter.story.strip()}")
    answer = ask(llm, Prompt(PAGES_SYSTEM, user), PagesDraft, stage=Stage.write_pages, agent="Writer: pages",
                 check=lambda draft: check_pages(draft, chapter))
    chapter.pages, notes = build_pages(answer.value, chapter)
    answer.step.notes = [*answer.step.notes, *(f"code: {n}" for n in notes)]
    series.steps.append(answer.step)
