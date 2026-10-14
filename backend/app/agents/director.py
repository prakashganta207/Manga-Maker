"""Director agent — layout per page, camera per panel.

The LLM picks a layout template for each page and a shot type, camera angle and short
composition note for each panel. Then plain code enforces the house rules (LLMs follow
rules most of the time, code follows them every time):

  1. Establishing shot whenever the setting changes.
  2. A close-up (or extreme close-up) on every emotional peak.
  3. Never more than 2 identical shot types in a row.
"""

from __future__ import annotations

import json
import re

from ..pipeline import templates as layouts
from .runner import AgentStep, run_agent
from .schemas import (CLOSE_SHOTS, SHOT_TYPES, BeatSheet, DirectedPage, DirectedPanel, DirectorPlan, PagePlan,
                      PlannedPanel)
from .state import MangaProject

PEAK_EMOTIONS = {"shock", "shocked", "fear", "afraid", "terror", "grief", "sad", "sadness", "despair",
                 "anger", "angry", "rage", "love", "joy", "relief", "awe", "surprise", "surprised",
                 "heartbreak", "tears", "melancholy", "determination", "determined", "betrayal"}

# Alternatives tried (in order) when a shot must change to break a run of 3.
ALTERNATIVES = {
    "medium": ["close-up", "wide", "over-the-shoulder"],
    "close-up": ["medium", "extreme close-up", "over-the-shoulder"],
    "extreme close-up": ["close-up", "medium"],
    "wide": ["medium", "close-up"],
    "establishing": ["wide", "medium"],
    "over-the-shoulder": ["close-up", "medium"],
}

SYSTEM = """You are the director of a manga. For each page choose a layout template, and for each panel a shot
type, camera angle and a short composition note.

Layout templates (slots in reading order, size classes must suit the panels' planned sizes; the template's
panel count MUST equal the page's panel count):
{templates}

Shot types: extreme close-up, close-up, medium, wide, establishing, over-the-shoulder.
Camera angles: eye level, low (heroic, threatening), high (small, vulnerable), bird's eye (overview, isolation).

Rules:
- Use an establishing shot whenever the setting changes (including the very first panel).
- Use a close-up or extreme close-up on emotional peaks (the climax, shock, grief, confessions...).
- Never use the same shot type more than twice in a row. Vary angles for rhythm.
- composition: one short sentence: where characters are in the frame, what is in focus, foreground/background.
- Reading order is right-to-left (manga); "first" means the top-right panel.
- Answer with JSON only, matching the schema."""


def setting_key(setting: str) -> str:
    words = re.sub(r"[^a-z0-9 ]", " ", setting.lower()).split()
    return " ".join(w for w in words if w not in ("a", "an", "the", "of", "in", "on", "at"))


_SCENE_WORDS = {"night", "day", "dark", "light", "lights", "below", "above", "near", "behind", "under", "over",
                "with", "from", "into", "edge", "side", "top", "corner", "background", "foreground", "city"}


def _place(setting: str) -> set[str]:
    """The place a setting names: content words of its first phrase, plurals folded ("rooftops" -> "rooftop")."""
    first = setting_key(setting.split(",")[0].split(" - ")[0])
    return {w[:-1] if len(w) > 4 and w.endswith("s") else w for w in first.split() if w not in _SCENE_WORDS}


def same_setting(a: str | None, b: str) -> bool:
    """Real models describe the same place differently in every panel ("rooftop edge, steam rising" /
    "night market rooftops, drones below"), so exact matching saw a "new setting" in every panel and forced
    an establishing shot everywhere. Same place = the first phrases share a place word."""
    if a is None:
        return False
    if setting_key(a) == setting_key(b):
        return True
    return bool(_place(a) & _place(b))


def is_peak(panel: PlannedPanel, sheet: BeatSheet) -> bool:
    beat = sheet.beat(panel.beat)
    if beat is None:
        return False
    if beat.id == sheet.climax_beat or beat.intensity == 5:
        return True
    emotion = panel.emotion.lower()
    return beat.intensity >= 4 and beat.kind != "action" and any(e in emotion for e in PEAK_EMOTIONS)


def check_director(plan: DirectorPlan, page_plan: PagePlan) -> list[str]:
    """Missing / extra pages or panels. Since Phase 6 a soft check: asked again, then fill_directions()
    repairs it in code (Qwen3-VL directed 3 of 4 panels three times in a row and failed the job)."""
    problems = []
    if len(plan.pages) != len(page_plan.pages):
        problems.append(f"direct all {len(page_plan.pages)} pages (got {len(plan.pages)})")
    for directed, planned in zip(plan.pages, page_plan.pages):
        if len(directed.panels) != len(planned.panels):
            problems.append(f"page {planned.page_number}: direct every panel ({len(planned.panels)} panels)")
    return problems


def fill_directions(plan: DirectorPlan, page_plan: PagePlan) -> list[str]:
    """Give every planned panel exactly one direction: match by panel number (else by position), add a
    neutral default for anything missing (the shot rules below then adjust it) and drop extras."""
    notes = []
    pages = []
    for index, planned in enumerate(page_plan.pages):
        directed = plan.pages[index] if index < len(plan.pages) else DirectedPage(
            page_number=planned.page_number, layout="?", panels=[DirectedPanel(
                panel_number=1, shot="medium", angle="eye level", composition="default")])
        by_number = {p.panel_number: p for p in directed.panels}
        panels = []
        for position, panel in enumerate(planned.panels):
            chosen = by_number.get(panel.panel_number) or (
                directed.panels[position] if position < len(directed.panels) else None)
            if chosen is None:
                chosen = DirectedPanel(panel_number=panel.panel_number, shot="medium", angle="eye level",
                                       composition=panel.action[:200])
                notes.append(f"page {planned.page_number} panel {panel.panel_number}: not directed -> medium, eye level")
            panels.append(chosen.model_copy(update={"panel_number": panel.panel_number}))
        if len(directed.panels) > len(planned.panels):
            notes.append(f"page {planned.page_number}: dropped {len(directed.panels) - len(planned.panels)} extra direction(s)")
        pages.append(directed.model_copy(update={"panels": panels, "page_number": planned.page_number}))
    if len(plan.pages) != len(page_plan.pages):
        notes.append(f"{len(plan.pages)} directed pages -> {len(page_plan.pages)}")
    plan.pages = pages
    return notes


def layout_problems(plan: DirectorPlan, page_plan: PagePlan) -> list[str]:
    """Layout choice (a soft check: asked again, then fixed in code by fix_layouts)."""
    problems = []
    for directed, planned in zip(plan.pages, page_plan.pages):
        if directed.layout not in layouts.BY_ID:
            problems.append(f"page {planned.page_number}: unknown layout '{directed.layout}'")
        elif layouts.get(directed.layout).panel_count != len(planned.panels):
            problems.append(f"page {planned.page_number}: layout '{directed.layout}' has "
                            f"{layouts.get(directed.layout).panel_count} slots but the page has {len(planned.panels)} panels")
    return problems


def fix_layouts(plan: DirectorPlan, page_plan: PagePlan) -> list[str]:
    """Replace a missing / wrong-sized layout with the template that best fits the page's panel sizes."""
    from ..pipeline.templates import best_template

    notes = []
    for directed, planned in zip(plan.pages, page_plan.pages):
        template = layouts.BY_ID.get(directed.layout)
        if template is None or template.panel_count != len(planned.panels):
            choice = best_template([p.size for p in planned.panels])
            notes.append(f"page {planned.page_number}: layout '{directed.layout}' -> '{choice.id}' "
                         f"(fits {len(planned.panels)} panels)")
            directed.layout = choice.id
    return notes


def enforce_rules(plan: DirectorPlan, page_plan: PagePlan, sheet: BeatSheet) -> list[str]:
    """Fix rule violations in place. Returns human-readable notes for the timeline."""
    fixes: list[str] = []
    planned = [panel for _, panel in page_plan.all_panels()]
    directed = [panel for page in plan.pages for panel in page.panels]
    pages = [page.page_number for page in page_plan.pages for _ in page.panels]
    label = lambda i: f"p{pages[i]}·{planned[i].panel_number}"  # noqa: E731
    lock: dict[int, str] = {}  # index -> "establishing" | "close"

    # Rule 1: establishing shot on setting change.
    previous = None
    for i, panel in enumerate(planned):
        if not same_setting(previous, panel.setting):
            lock[i] = "establishing"
            if directed[i].shot != "establishing":
                fixes.append(f"{label(i)}: setting changes to '{panel.setting}' → establishing "
                             f"(was {directed[i].shot})")
                directed[i].shot = "establishing"
        previous = panel.setting

    # Rule 2: every emotional peak beat gets at least one close shot.
    peak_beats: dict[int, list[int]] = {}
    for i, panel in enumerate(planned):
        if is_peak(panel, sheet):
            peak_beats.setdefault(panel.beat, []).append(i)
    for beat_id, indexes in peak_beats.items():
        if any(directed[i].shot in CLOSE_SHOTS for i in indexes):
            for i in indexes:
                if directed[i].shot in CLOSE_SHOTS:
                    lock.setdefault(i, "close")
            continue
        free = [i for i in indexes if lock.get(i) != "establishing"]
        if not free:
            fixes.append(f"beat {beat_id}: emotional peak in a new setting — kept the establishing shot")
            continue
        i = free[-1]
        fixes.append(f"{label(i)}: emotional peak (beat {beat_id}) → close-up (was {directed[i].shot})")
        directed[i].shot = "close-up"
        lock[i] = "close"

    # Rule 3: no more than 2 identical shots in a row.
    for _ in range(len(directed) * 2):
        run_end = next((i for i in range(2, len(directed))
                        if directed[i].shot == directed[i - 1].shot == directed[i - 2].shot), None)
        if run_end is None:
            break
        shot = directed[run_end].shot
        changed = False
        for i in (run_end - 1, run_end, run_end - 2):  # prefer changing the middle one
            if lock.get(i) == "establishing":
                continue
            options = ALTERNATIVES[shot]
            if lock.get(i) == "close":
                options = [s for s in options if s in CLOSE_SHOTS]  # stay a close shot
            neighbours = {directed[j].shot for j in (i - 1, i + 1) if 0 <= j < len(directed)}
            choice = next((s for s in options if s not in neighbours and s != shot), None)
            if choice:
                fixes.append(f"{label(i)}: third '{shot}' in a row → {choice}")
                directed[i].shot = choice
                changed = True
                break
        if not changed:
            fixes.append(f"{label(run_end)}: could not break a run of '{shot}' without breaking another rule")
            break
    return fixes


def direct(project: MangaProject, llm, prices=(None, None)) -> AgentStep:
    sheet, page_plan = project.beat_sheet, project.page_plan
    assert sheet is not None and page_plan is not None
    catalogue = "\n".join(
        f"- {t.id} ({t.panel_count} panels): {t.description} Slots: {', '.join(t.sizes)}" for t in layouts.TEMPLATES)
    user = (f"<beat_sheet>\n{json.dumps(sheet.model_dump(mode='json'), indent=1)}\n</beat_sheet>\n\n"
            f"<page_plan>\n{json.dumps(page_plan.model_dump(mode='json'), indent=1)}\n</page_plan>")
    plan, step = run_agent(
        agent="director", label="Director plan", llm=llm, system=SYSTEM.format(templates=catalogue), user=user,
        output_model=DirectorPlan, task="director",
        context={"page_plan": page_plan.model_dump(mode="json"), "beat_sheet": sheet.model_dump(mode="json")},
        inputs_summary={"pages": len(page_plan.pages), "panels": len(page_plan.all_panels()),
                        "templates": len(layouts.TEMPLATES)},
        soft_check=lambda p: check_director(p, page_plan) + layout_problems(p, page_plan), prices=prices,
    )
    step.notes.extend(fill_directions(plan, page_plan))
    step.notes.extend(fix_layouts(plan, page_plan))
    for i, page in enumerate(plan.pages, start=1):  # align numbering with the page plan
        page.page_number = i
        for j, panel in enumerate(page.panels, start=1):
            panel.panel_number = j
    fixes = enforce_rules(plan, page_plan, sheet)
    step.notes.extend(fixes)
    project.rule_fixes = fixes
    project.director = plan
    step.output = plan.model_dump(mode="json")
    return step


def shot_runs_ok(plan: DirectorPlan) -> bool:
    shots = [p.shot for page in plan.pages for p in page.panels]
    return not any(shots[i] == shots[i - 1] == shots[i - 2] for i in range(2, len(shots)))


__all__ = ["direct", "enforce_rules", "check_director", "is_peak", "setting_key", "same_setting", "shot_runs_ok", "SHOT_TYPES"]
