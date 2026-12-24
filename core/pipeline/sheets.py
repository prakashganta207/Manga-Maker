"""Reference sheets: how a character looks from all sides and in every mood.

Every picture is drawn on its own. v1 asked for "five expressions in one picture" and got five different
people. Here each step leans on the one before it:

    front view (prompt only) -> portrait, side, back (reference: the front view)
                             -> one expression per emotion (reference: the portrait)
"""

from __future__ import annotations

from core.domain import AgentStep, Character, Emotion, ReferenceSheets, Series, Sex, Stage
from core.pipeline.prompts import EMOTION_TAGS, NEGATIVE, QUALITY, STYLE, figure_tag, join, look_tags
from core.ports import ImagePort, ImageRequest, Reference, Storage

BODY, HEAD = (832, 1216), (896, 896)
STEPS = 24
PLAIN = "simple background, white background, no shadow"
VERSION_STEP = 104_729         # a regenerated sheet gets a new seed, but always the same new seed


def sheet_seed(character: Character, version: int) -> int:
    return (character.seed + version * VERSION_STEP) % 2**32


def draw_sheets(images: ImagePort, storage: Storage, series: Series, character: Character, version: int = 1) -> float:
    """Draw all reference pictures. Returns the seconds spent."""
    seed, seconds = sheet_seed(character, version), 0.0
    who = join(figure_tag(character), "male focus" if character.sex == Sex.male else "", "solo")
    folder = f"characters/{''.join(ch if ch.isalnum() else '_' for ch in character.name.lower())}/v{version}"
    negative = join(NEGATIVE, "multiple boys, multiple girls, cropped, dark background, shaded face",
                    "1girl, female" if character.sex == Sex.male else "")

    def draw(name: str, tags: str, size: tuple[int, int], reference: bytes | None = None, weight: float = 0.0,
             body: bool = True) -> bytes:
        nonlocal seconds
        prompt = join(who, look_tags(character, body=body), tags, PLAIN, STYLE, QUALITY)
        result = images.generate(ImageRequest(prompt, negative, *size, seed, STEPS,
                                              [Reference(reference, weight)] if reference else []))
        seconds += result.seconds
        storage.write(series.id, f"{folder}/{name}.png", result.png)
        return result.png

    front = draw("front", "full body, standing, straight-on, facing viewer, arms at sides, expressionless", BODY)
    draw("side", "full body, standing, from side, profile", BODY, front, 0.5)
    draw("back", "full body, standing, from behind, back turned", BODY, front, 0.4)
    close = "portrait, close-up, head and shoulders, facing viewer"
    portrait = draw("portrait", f"{close}, {EMOTION_TAGS[Emotion.neutral]}", HEAD, front, 0.45, body=False)
    expressions = {Emotion.neutral: f"{folder}/portrait.png"}
    for emotion in Emotion:
        if emotion != Emotion.neutral:
            draw(emotion.value, f"{close}, {EMOTION_TAGS[emotion]}", HEAD, portrait, 0.5, body=False)
            expressions[emotion] = f"{folder}/{emotion.value}.png"
    character.sheets = ReferenceSheets(
        front=f"{folder}/front.png", side=f"{folder}/side.png", back=f"{folder}/back.png",
        portrait=f"{folder}/portrait.png", expressions=expressions, version=version)
    character.approved = False
    return seconds


def make_sheets(images: ImagePort, storage: Storage, series: Series) -> None:
    """Sheets for everyone who has none yet. Saves after each character, so a crash loses one at most."""
    for character in series.characters:
        if character.sheets.front:
            continue
        seconds = draw_sheets(images, storage, series, character)
        series.steps.append(AgentStep(stage=Stage.sheets, agent=f"Reference sheets: {character.name}",
                                      seconds=round(seconds, 1)))
        storage.save(series)


def regenerate_sheets(images: ImagePort, storage: Storage, series: Series, name: str) -> None:
    """The author did not like a sheet: new seed, new version. The old files stay on disk."""
    character = series.character(name)
    if character is None:
        raise ValueError(f"There is no character called {name}.")
    draw_sheets(images, storage, series, character, character.sheets.version + 1)
    storage.save(series)
