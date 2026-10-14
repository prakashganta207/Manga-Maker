"""The shared agent state: one `MangaProject` per job, saved to disk after every step.

Think of it as the studio's job folder. Every agent reads what earlier agents wrote
(beat sheet → page plan → director plan → character bible → prompts → panels) and adds
its own part. Because it's saved as `project.json` after each step, a job can stop
(e.g. waiting for cast approval, or after a crash) and resume where it left off.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .runner import AgentStep
from .schemas import BeatSheet, CharacterDesign, DirectorPlan, EditorFix, EditorReview, PagePlan

PROJECT_FILE = "project.json"


def replace_with_retry(src: Path, dst: Path, attempts: int = 10, delay: float = 0.05) -> None:
    """os.replace, retried briefly: on Windows it fails with "Access is denied" while another process
    (antivirus scan, search indexer, the API reading the file) has the target open for a moment."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay * (attempt + 1))

EXPRESSIONS = ["neutral", "happy", "angry", "sad", "surprised"]
VIEWS = ["front", "side", "back"]


class CharacterSheets(BaseModel):
    """Reference images for one character (paths relative to the job folder)."""

    turnaround: str | None = None              # full sheet: front, side, back
    expressions: str | None = None             # full sheet: 5 expressions
    views: dict[str, str] = Field(default_factory=dict)        # "front" -> cropped image
    expression_refs: dict[str, str] = Field(default_factory=dict)  # "happy" -> cropped image


class LoraInfo(BaseModel):
    """A character LoRA: a small add-on to the image model, trained on this character's references."""

    status: str = "none"             # none | queued | training | ready | failed
    trigger: str = ""                # the made-up word that "summons" the character in prompts
    file: str | None = None          # file name inside ComfyUI's models/loras
    path: str | None = None          # the file kept in the project store (for later chapters)
    trainer: str = ""                # kohya | mock | imported
    dataset_size: int = 0
    steps: int = 0
    seconds: float = 0.0
    trained_at: str | None = None
    # Consistency check: mean CLIP similarity of test drawings vs the references, without / with the LoRA.
    before: float | None = None
    after: float | None = None
    eval_images: dict[str, list[str]] = Field(default_factory=dict)   # "before"/"after" -> image paths
    error: str | None = None
    training_id: str | None = None


class CharacterEntry(CharacterDesign):
    """A character bible entry: the design + generated sheets + approval state."""

    slug: str = ""
    # Fixed seeds -> the same sheet can be regenerated identically (or changed on purpose).
    turnaround_seed: int = 0
    expression_seed: int = 0
    sheets: CharacterSheets = Field(default_factory=CharacterSheets)
    status: str = "designed"        # designed | generating | ready | approved
    approved: bool = False
    version: int = 1
    reused_from: str | None = None  # project id, when the character came from an earlier chapter
    # Look locked: the bible tags and sheets can't change, and automatic redraws may not touch this
    # character's tags or IP-Adapter weight.
    look_locked: bool = False
    lora: LoraInfo = Field(default_factory=LoraInfo)

    def tag_prompt(self) -> str:
        return self.visual_tags.as_prompt()

    def has_lora(self) -> bool:
        """A real trained (or imported) LoRA is ready to use (mock LoRAs are demos only)."""
        return self.lora.status == "ready" and bool(self.lora.file) and self.lora.trainer in ("kohya", "imported")


class PanelPrompt(BaseModel):
    page: int
    panel: int
    prompt: str
    negative_prompt: str
    seed: int
    width: int
    height: int
    characters: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)  # reference image paths used (IP-Adapter)
    reference_kinds: list[str] = Field(default_factory=list)  # e.g. "Mira: happy"
    ipadapter_weight: float | None = None
    loras: list[tuple[str, float]] = Field(default_factory=list)  # character LoRAs (file, strength)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class QualityScore(BaseModel):
    """The Editor's grades and the CLIP score folded into one 0..1 number (see agents/quality.py)."""

    editor: float | None = None      # mean Editor criterion, rescaled 1..5 -> 0..1
    clip: float | None = None        # weakest character's CLIP similarity, rescaled to 0..1
    combined: float = 0.0
    threshold: float = 0.0
    passed: bool = False
    reasons: list[str] = Field(default_factory=list)  # why it did not pass


class PanelAttempt(BaseModel):
    """One drawing of a panel. Every attempt is kept, so the timeline can show them side by side."""

    attempt: int                     # 1, 2, 3... over the panel's whole history
    round: int = 1                   # 1 = first pipeline run; each user revision/inpaint starts a new round
    source: str = "auto"             # auto | redraw | revision | inpaint
    image: str
    prompt: str = ""
    negative_prompt: str = ""
    seed: int = 0
    width: int = 0
    height: int = 0
    ipadapter_weight: float | None = None
    workflow: str = ""
    seconds: float = 0.0
    consistency: dict[str, float] = Field(default_factory=dict)
    consistency_method: str = ""
    review: EditorReview | None = None
    quality: QualityScore | None = None
    fix_applied: EditorFix | None = None   # the Editor fix that produced this attempt
    status: str = "pending"          # pending | accepted | rejected | needs_review | unreviewed
    note: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)  # storyboard / control image / mask paths
    created_at: str = Field(default_factory=_now)


class StoryboardFrame(BaseModel):
    """A panel's storyboard: a fast low-res rough + the control image extracted from it."""

    page: int
    panel: int
    rough: str                       # path relative to the job folder
    control: str | None = None       # pose skeleton or line art (None = no usable control)
    control_type: str = "openpose"   # openpose | lineart
    seconds: float = 0.0
    note: str = ""
    # Where the figures stand in the rough (face centres, 0..1 from the left). For two-character panels
    # the regional masks split between the first two, so each look lands on the right figure.
    figures: list[float] = Field(default_factory=list)


class PanelResult(BaseModel):
    page: int
    panel: int
    image: str                       # path relative to the job folder (the chosen attempt)
    seconds: float = 0.0
    workflow: str = ""
    # CLIP similarity between this panel and each character's references (0..1-ish).
    consistency: dict[str, float] = Field(default_factory=dict)
    consistency_method: str = ""
    # Phase 3 quality loop
    attempts: list[PanelAttempt] = Field(default_factory=list)
    chosen_attempt: int = 0
    status: str = "unreviewed"       # accepted | needs_review | unreviewed
    review_note: str = ""
    # Locked by you: automatic redraws never change this panel (your own edits still can).
    locked: bool = False

    def attempt(self, number: int) -> PanelAttempt | None:
        return next((a for a in self.attempts if a.attempt == number), None)

    def use_attempt(self, attempt: PanelAttempt) -> None:
        """Make an attempt the panel's current picture."""
        self.chosen_attempt = attempt.attempt
        self.image = attempt.image
        self.seconds = attempt.seconds
        self.workflow = attempt.workflow
        self.consistency = dict(attempt.consistency)
        self.consistency_method = attempt.consistency_method


BubbleKind = Literal["speech", "thought", "shout", "narration", "sfx"]
BREAK_OUT = 0.15            # how far a "breaks the panel" bubble may stick out (fraction of the panel)


class Bubble(BaseModel):
    """One editable lettering layer (speech bubble, narration box or sound effect).

    Position and tail are fractions (0..1) of the panel's inner rectangle, so a bubble stays
    on the same spot of the artwork in both reading directions and after re-layouts.
    """

    id: str
    panel: int
    kind: BubbleKind = "speech"
    text: str = ""
    speaker: str | None = None
    x: float = 0.05
    y: float = 0.05
    w: float = 0.4
    h: float = 0.2
    tail: tuple[float, float] | None = None   # tail tip (panel fractions); None = no tail
    font_size: int = 26
    vertical: bool = False                    # vertical (top-to-bottom) text, manga style
    order: int = 0                            # reading order within the page
    # Manga sometimes lets a shout "break the frame" on purpose. Only such bubbles may cross the panel
    # border (by up to BREAK_OUT of the panel); every other bubble is kept and drawn inside its panel.
    breaks_panel: bool = False

    @field_validator("x", "y")
    @classmethod
    def clamp_pos(cls, v: float) -> float:
        return max(-BREAK_OUT, min(1.0, float(v)))

    @field_validator("w", "h")
    @classmethod
    def clamp_size(cls, v: float) -> float:
        return max(0.02, min(1.0, float(v)))

    @model_validator(mode="after")
    def inside_panel(self) -> "Bubble":
        """Keep the whole bubble inside its panel (shift it back in if it sticks out)."""
        low, high = (-BREAK_OUT, 1 + BREAK_OUT) if self.breaks_panel else (0.0, 1.0)
        self.x = max(low, min(self.x, high - self.w))
        self.y = max(low, min(self.y, high - self.h))
        return self


class PageLettering(BaseModel):
    page: int
    bubbles: list[Bubble] = Field(default_factory=list)
    source: str = "auto"                      # auto (planned by code/Letterer) | edited (changed by you)
    # Faces the Letterer found per panel: [x, y, w, h, detected(1)/estimated(0)] as panel fractions.
    faces: dict[int, list[list[float]]] = Field(default_factory=dict)


# ---------------------------------------------------------------- version history (logic: agents/history.py)
class Version(BaseModel):
    id: int
    target: str
    kind: str                     # generate | redraw | revision | inpaint | bubbles | auto_place
    label: str
    created_at: str = Field(default_factory=_now)
    data: dict[str, Any] = Field(default_factory=dict)


class Change(BaseModel):
    target: str
    from_id: int | None
    to_id: int
    label: str


class History(BaseModel):
    versions: list[Version] = Field(default_factory=list)
    current: dict[str, int] = Field(default_factory=dict)
    undo_stack: list[Change] = Field(default_factory=list)
    redo_stack: list[Change] = Field(default_factory=list)

    def version(self, version_id: int) -> Version:
        found = next((v for v in self.versions if v.id == version_id), None)
        if found is None:
            raise KeyError(f"No version {version_id}")
        return found

    def for_target(self, target: str) -> list[Version]:
        return [v for v in self.versions if v.target == target]



class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class BudgetUsage(BaseModel):
    """Per-job spending counters (LLM calls, GPU time) checked by the redraw loop."""

    llm_calls: int = 0
    gpu_seconds: float = 0.0
    images: int = 0
    redraws: int = 0
    exhausted: str | None = None     # which limit ran out first, if any
    limits: dict[str, float] = Field(default_factory=dict)  # snapshot of the .env limits (for the UI)


class MangaProject(BaseModel):
    job_id: str
    project_id: str
    created_at: str = Field(default_factory=_now)
    story: str
    title: str = ""
    status: str = "running"          # running | awaiting_approval | done | failed
    auto_approve: bool = False
    # Series memory (Phase 5): chapter number, the running summary of earlier chapters, art style.
    chapter: int = 1
    series_title: str = ""
    story_so_far: str = ""
    style_tags: str = ""
    max_pages: int = 2
    max_panels_per_page: int = 6
    providers: dict[str, Any] = Field(default_factory=dict)

    beat_sheet: BeatSheet | None = None
    page_plan: PagePlan | None = None
    director: DirectorPlan | None = None
    rule_fixes: list[str] = Field(default_factory=list)
    characters: list[CharacterEntry] = Field(default_factory=list)
    renames: dict[str, str] = Field(default_factory=dict)
    prompts: list[PanelPrompt] = Field(default_factory=list)
    storyboards: list[StoryboardFrame] = Field(default_factory=list)
    panels: list[PanelResult] = Field(default_factory=list)
    lettering: list[PageLettering] = Field(default_factory=list)
    history: History | None = None
    outputs: dict[str, Any] = Field(default_factory=dict)

    trace: list[AgentStep] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    budget: BudgetUsage = Field(default_factory=BudgetUsage)
    timings: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None

    # ------------------------------------------------------------------ helpers
    def add_step(self, step: AgentStep) -> None:
        self.trace.append(step)
        self.budget.llm_calls += step.attempts  # every attempt is one LLM call
        self.usage.input_tokens += step.input_tokens
        self.usage.output_tokens += step.output_tokens
        self.usage.cost_usd = round(self.usage.cost_usd + step.cost_usd, 6)

    def budget_limits(self, settings: Any) -> None:
        self.budget.limits = {"llm_calls": settings.job_max_llm_calls, "llm_cost_usd": settings.job_max_llm_cost_usd,
                              "gpu_seconds": settings.job_max_gpu_seconds, "max_attempts": settings.editor_max_attempts,
                              "threshold": settings.quality_threshold}

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def character(self, name: str) -> CharacterEntry | None:
        key = name.strip().lower()
        return next((c for c in self.characters if c.name.lower() == key), None)

    def main_character_names(self) -> list[str]:
        if not self.beat_sheet:
            return [c.name for c in self.characters]
        return [c.name for c in self.beat_sheet.main_characters()]

    def all_approved(self) -> bool:
        main = {n.lower() for n in self.main_character_names()}
        return all(c.approved for c in self.characters if c.name.lower() in main)

    def storyboard(self, page: int, panel: int) -> "StoryboardFrame | None":
        return next((f for f in self.storyboards if f.page == page and f.panel == panel), None)

    def page_lettering(self, page: int) -> PageLettering | None:
        return next((pl for pl in self.lettering if pl.page == page), None)

    def panel_result(self, page: int, panel: int) -> PanelResult | None:
        return next((p for p in self.panels if p.page == page and p.panel == panel), None)

    # ------------------------------------------------------------------ persistence
    def save(self, job_dir: Path) -> Path:
        job_dir.mkdir(parents=True, exist_ok=True)
        path = job_dir / PROJECT_FILE
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        replace_with_retry(tmp, path)  # atomic: a crash never leaves a half-written file
        return path

    @classmethod
    def load(cls, job_dir: Path) -> "MangaProject":
        return cls.model_validate(json.loads((job_dir / PROJECT_FILE).read_text(encoding="utf-8")))

    @classmethod
    def exists(cls, job_dir: Path) -> bool:
        return (job_dir / PROJECT_FILE).exists()
