"""One tree holds the whole job: Series > Chapter > Page > Panel > Attempt / Bubble.

It is saved as project.json after every stage. Image files are stored next to it and referenced by
relative path, so a project folder can be moved or zipped.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from core.domain.enums import Angle, BubbleKind, Emotion, HairTone, Importance, Sex, ShotType, Stage


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Point(Model):
    x: float
    y: float


class Box(Model):
    """A rectangle in fractions (0..1) of its parent, so it survives any resize."""

    x: float
    y: float
    w: float
    h: float

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def overlap(self, other: Box) -> float:
        """Shared area (0 when they don't touch)."""
        w = min(self.x2, other.x2) - max(self.x, other.x)
        h = min(self.y2, other.y2) - max(self.y, other.y)
        return max(0.0, w) * max(0.0, h)


# ----------------------------------------------------------------- characters
class ReferenceSheets(Model):
    front: str = ""                                               # full body; the main reference
    side: str = ""
    back: str = ""
    portrait: str = ""                                            # head and shoulders, neutral
    expressions: dict[Emotion, str] = Field(default_factory=dict)
    version: int = 1                                              # +1 on every regenerate (new seed)


class Character(Model):
    """An entry in the character bible. The drawing tags are fixed: every panel repeats them exactly."""

    name: str
    sex: Sex                     # required: anime models draw a girl unless told otherwise
    species: str                 # required: "human", or the animal ("cat") that must be drawn
    importance: Importance = Importance.main
    age: str = "young adult"
    hair_tone: HairTone = HairTone.black
    hair_shape: str = ""         # "short spiky hair"
    eyes: str = ""
    outfit: str = ""
    accessory: str = ""          # the one thing readers recognise them by ("chain necklace")
    seed: int = 0
    sheets: ReferenceSheets = Field(default_factory=ReferenceSheets)
    approved: bool = False

    @property
    def is_human(self) -> bool:
        return self.species.strip().lower() == "human"


class CastMember(Model):
    """Who is in the story, as found by the Writer. The Character designer turns them into Characters."""

    name: str
    sex: Sex
    species: str
    importance: Importance


# --------------------------------------------------------------------- script
class Beat(Model):
    """One story moment."""

    id: int
    summary: str
    setting: str
    emotion: Emotion
    intensity: int = Field(ge=1, le=5)
    characters: list[str] = Field(default_factory=list)


class BeatSheet(Model):
    title: str
    logline: str
    cast: list[CastMember]
    beats: list[Beat]


class Bubble(Model):
    """Any piece of lettering. The Writer fills in the text; the Letterer fills in the geometry."""

    kind: BubbleKind
    text: str
    speaker: str = ""
    box: Box | None = None        # fractions of the panel's bounding box
    tail: Point | None = None     # where the tail points (the speaker's mouth)
    font_size: int = 0            # pixels on the final page
    angle: float = 0.0            # sound effects are tilted


class Attempt(Model):
    """One drawing of a panel. Every stage image is kept so the process strip can be exported."""

    number: int
    seed: int
    path: str = ""                # which generation path drew it (background, solo, figure, duo)
    prompt: str = ""
    negative: str = ""
    draft: str = ""               # storyboard draft
    lineart: str = ""             # line art extracted from the draft
    final: str = ""
    left_to_right: list[str] = Field(default_factory=list)        # who stands where (two people)
    clip_scores: dict[str, float] = Field(default_factory=dict)   # character name -> likeness
    seconds: float = 0.0
    notes: list[str] = Field(default_factory=list)


class Panel(Model):
    number: int
    beat_ids: list[int] = Field(default_factory=list)
    characters: list[str] = Field(default_factory=list)
    setting: str = ""             # story words: "clock tower rooftop at night"
    action: str = ""              # story words: "Aya grabs Kenji by the collar"
    action_tags: list[str] = Field(default_factory=list)       # drawing words: "grabbing collar"
    background_tags: list[str] = Field(default_factory=list)   # drawing words: "night sky", "rooftop"
    emotion: Emotion = Emotion.neutral
    intensity: int = 3
    shot: ShotType = ShotType.medium
    angle: Angle = Angle.eye_level
    composition: str = ""
    bubbles: list[Bubble] = Field(default_factory=list)
    attempts: list[Attempt] = Field(default_factory=list)
    chosen: int = 0               # number of the attempt that is on the page

    @property
    def best(self) -> Attempt | None:
        return next((a for a in self.attempts if a.number == self.chosen), None)


class Page(Model):
    number: int
    layout: str = ""
    panels: list[Panel] = Field(default_factory=list)
    image: str = ""               # the finished, lettered page


# ----------------------------------------------------------------------- tree
class AgentStep(Model):
    """A line in the log: which agent ran, how long it took, what code had to repair."""

    stage: Stage
    agent: str
    seconds: float = 0.0
    attempts: int = 1
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""
    notes: list[str] = Field(default_factory=list)


class Chapter(Model):
    number: int = 1
    title: str = ""
    story: str
    cast_notes: dict[str, str] = Field(default_factory=dict)   # the author's wishes: name -> look
    max_pages: int = 2
    beat_sheet: BeatSheet | None = None
    pages: list[Page] = Field(default_factory=list)
    exports: dict[str, str] = Field(default_factory=dict)      # "pdf" -> relative path


class Series(Model):
    id: str
    title: str = ""
    seed: int = 0
    characters: list[Character] = Field(default_factory=list)
    chapters: list[Chapter] = Field(default_factory=list)
    done: list[Stage] = Field(default_factory=list)            # finished stages of the current chapter
    steps: list[AgentStep] = Field(default_factory=list)

    @property
    def chapter(self) -> Chapter:
        return self.chapters[-1]

    def character(self, name: str) -> Character | None:
        return next((c for c in self.characters if c.name.lower() == name.lower()), None)
