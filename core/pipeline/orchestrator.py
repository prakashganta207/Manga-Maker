"""The orchestrator: a small, hand-written state machine.

The whole state is one tree (Series). `done` lists the finished stages. After every stage the tree is saved,
so after a crash `run` simply continues with the first stage that is not done. Drawing stages also save
after every single picture, because one picture costs up to a minute.

Agents never call each other: each stage reads the tree and writes to the tree.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from core.domain import AgentStep, Series, Stage
from core.pipeline.artist import draw_panel
from core.pipeline.designer import design
from core.pipeline.director import direct
from core.pipeline.letterer import export, letter
from core.pipeline.likeness import Recogniser
from core.pipeline.sheets import make_sheets
from core.pipeline.writer import write_beats, write_pages
from core.ports import FaceDetector, ImagePort, Likeness, LLMPort, Renderer, Storage


class WaitingForApproval(Exception):
    """Not an error: the pipeline stops until a person has looked at the reference sheets."""

    def __init__(self, names: Iterable[str]):
        self.names = list(names)
        super().__init__(f"Waiting for approval of: {', '.join(self.names)}")


@dataclass
class Tools:
    llm: LLMPort
    images: ImagePort
    storage: Storage
    likeness: Likeness
    detector: FaceDetector
    renderer: Renderer
    # Called when a stage starts and after every picture. The CLI prints it, later the web app shows it.
    report: Callable[[Stage, str], None] = field(default=lambda stage, text: None)


# The language model and the image model do not fit on the GPU together. Knowing who needs which lets the
# orchestrator free the memory exactly once, at the border between the two groups.
NEEDS_LLM = {Stage.write_beats, Stage.write_pages, Stage.direct, Stage.design}
NEEDS_IMAGES = {Stage.sheets, Stage.draw}


def approve(series: Series, names: Iterable[str] = ()) -> None:
    """Accept the reference sheets of these characters (nobody named = everyone)."""
    wanted = {n.lower() for n in names}
    unknown = wanted - {c.name.lower() for c in series.characters}
    if unknown:
        raise ValueError(f"Unknown character: {', '.join(sorted(unknown))}")
    for character in series.characters:
        if not wanted or character.name.lower() in wanted:
            character.approved = True


def approval_gate(series: Series, tools: Tools, auto: bool) -> None:
    if auto:
        approve(series)
    waiting = [c.name for c in series.characters if not c.approved]
    if waiting:
        raise WaitingForApproval(waiting)


def draw_all(series: Series, tools: Tools) -> None:
    eyes = Recogniser(tools.storage, tools.likeness, tools.detector, tools.renderer)
    panels = [(page, panel) for page in series.chapter.pages for panel in page.panels]
    for count, (page, panel) in enumerate(panels, 1):
        if panel.best:
            continue                                  # drawn before a crash
        attempt = draw_panel(tools.images, tools.storage, series, page.number, page.layout, panel, eyes)
        series.steps.append(AgentStep(stage=Stage.draw, agent=f"Panel artist: page {page.number}, panel {panel.number}",
                                      seconds=attempt.seconds, notes=attempt.notes))
        tools.storage.save(series)
        scores = ", ".join(f"{name} {score:.2f}" for name, score in attempt.clip_scores.items())
        tools.report(Stage.draw, f"panel {count}/{len(panels)}: {panel.shot.value}, {attempt.seconds:.0f} s"
                                 + (f", likeness {scores}" if scores else ""))


def run_stage(stage: Stage, series: Series, tools: Tools, auto_approve: bool) -> None:
    match stage:
        case Stage.write_beats:
            write_beats(tools.llm, series)
        case Stage.write_pages:
            write_pages(tools.llm, series)
        case Stage.direct:
            direct(tools.llm, series)
        case Stage.design:
            design(tools.llm, series)
        case Stage.sheets:
            make_sheets(tools.images, tools.storage, series)
        case Stage.approve:
            approval_gate(series, tools, auto_approve)
        case Stage.draw:
            draw_all(series, tools)
        case Stage.letter:
            letter(tools.storage, series, tools.detector, tools.renderer)
        case Stage.export:
            export(tools.storage, series, tools.renderer)


def run(series: Series, tools: Tools, *, auto_approve: bool = False) -> Series:
    """Run every stage that is not done yet. Raises WaitingForApproval at the gate; call again after it."""
    holder = None                                     # who has the GPU now
    try:
        for stage in Stage:
            if stage in series.done:
                continue
            wanted = tools.llm if stage in NEEDS_LLM else tools.images if stage in NEEDS_IMAGES else holder
            if holder is not None and wanted is not holder:
                holder.release()
            holder = wanted
            tools.report(stage, "started")
            run_stage(stage, series, tools, auto_approve)
            series.done = [*series.done, stage]
            tools.storage.save(series)
    finally:
        if holder is not None:
            holder.release()
    return series


def redo(series: Series, stage: Stage) -> None:
    """Forget this stage and everything after it, so the next `run` does them again."""
    order = list(Stage)
    series.done = [s for s in series.done if order.index(s) < order.index(stage)]
    if order.index(stage) <= order.index(Stage.draw):
        for page in series.chapter.pages:
            for panel in page.panels:
                panel.chosen = 0                      # old attempts stay in the list and on disk
