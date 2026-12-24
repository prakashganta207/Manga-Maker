"""The Letterer stage and the export: find the faces, place the bubbles, compose the pages.

The geometry is decided once and saved with the project, so a later edit can move one bubble without
touching the others.
"""

from __future__ import annotations

import time

from core.domain import AgentStep, Box, Page, Series, Stage
from core.domain.enums import CLOSE_SHOTS
from core.ports import FaceDetector, Renderer, Storage


MIDDLE = Box(x=0.2, y=0.2, w=0.6, h=0.65)


def page_art(storage: Storage, series: Series, page: Page,
             detector: FaceDetector) -> tuple[dict[int, bytes], dict[int, list[Box]]]:
    """The chosen drawing of every panel, and the faces of the people who belong in it."""
    art = {p.number: storage.read(series.id, p.best.final) for p in page.panels}
    faces = {}
    for panel in page.panels:
        # More faces than characters are passers-by or mistakes of the detector.
        found = detector.faces(art[panel.number])[:len(panel.characters)]
        if not found and panel.characters and panel.shot in CLOSE_SHOTS:
            found = [MIDDLE]                 # a close-up always shows a face, even if the detector misses it
        faces[panel.number] = found
    return art, faces


def letter(storage: Storage, series: Series, detector: FaceDetector, renderer: Renderer) -> None:
    started, notes, chapter = time.monotonic(), [], series.chapter
    for page in chapter.pages:
        art, faces = page_art(storage, series, page, detector)
        notes += [f"page {page.number}, {note}" for note in renderer.place_bubbles(page, art, faces)]
        title = chapter.title if page.number == 1 else ""
        page.image = storage.write(series.id, f"pages/page_{page.number}.png",
                                   renderer.page(page, art, faces, title))
    series.steps.append(AgentStep(stage=Stage.letter, agent="Letterer", notes=notes,
                                  seconds=round(time.monotonic() - started, 1)))


def export(storage: Storage, series: Series, renderer: Renderer) -> None:
    chapter = series.chapter
    files = renderer.export(chapter, [storage.read(series.id, page.image) for page in chapter.pages])
    chapter.exports = {kind: storage.write(series.id, f"chapter_{chapter.number}.{kind}", data)
                       for kind, data in files.items()}
