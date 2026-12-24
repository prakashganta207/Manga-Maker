"""Panel + characters -> prompt for the image model.

Animagine XL learned from pictures labelled with short tags ("1boy, looking back, night sky"), so it
understands tags far better than sentences. v1 pasted whole story sentences into the prompt; most of its
weak panels came from that. Order matters too: the model listens most to the first tags, so who is in the
picture comes first, then the camera, then the action, the place, and the style at the end.
"""

from __future__ import annotations

from core.domain import Angle, Character, Emotion, Panel, Sex, ShotType
from core.domain.enums import CLOSE_SHOTS, FAR_SHOTS

STYLE = "monochrome, greyscale, high contrast, screentone, manga, ink lineart"
QUALITY = "masterpiece, best quality, very aesthetic, absurdres"

# Image models cannot spell. All lettering is done in render/, so everything that looks like text, a bubble
# or a page layout is pushed away here, together with the usual drawing mistakes.
NO_TEXT = ("text, speech bubble, thought bubble, english text, japanese text, chinese text, sound effects, "
           "signature, watermark, username, artist name, logo, sign, patreon username, web address, dated")
NO_FRAMES = "multiple views, comic, 4koma, multiple panels, panel border, border, frame, split screen, letterboxed"
NEGATIVE = (f"nsfw, kiss, cleavage, midriff, color, colorful, {NO_TEXT}, {NO_FRAMES}, lowres, bad anatomy, bad hands, extra digits, "
            "missing fingers, extra arms, worst quality, low quality, jpeg artifacts, blurry, 3d, photo")

SHOT_TAGS = {
    ShotType.extreme_close_up: "extreme close-up, face focus, eye focus, detailed eyes",
    ShotType.close_up: "close-up, portrait, face focus, head and shoulders",
    ShotType.medium: "upper body, medium shot",
    ShotType.wide: "full body, wide shot, shoes",
    ShotType.establishing: "very wide shot, scenery, full body, small figure, from afar",
    ShotType.over_shoulder: "upper body, from side, looking at another, eye contact",
}
ANGLE_TAGS = {
    Angle.eye_level: "", Angle.low: "from below", Angle.high: "from above",
    Angle.birds_eye: "from above, bird's-eye view", Angle.dutch: "dutch angle",
    Angle.fish_eye: "fisheye, curved perspective, from above",
}
EMOTION_TAGS = {
    Emotion.neutral: "expressionless, closed mouth",
    Emotion.happy: "smile, happy",
    Emotion.angry: "angry, clenched teeth, v-shaped eyebrows, glaring",
    Emotion.sad: "sad, frown, downcast eyes",
    Emotion.shocked: "shocked, wide-eyed, constricted pupils, open mouth, sweatdrop",
    Emotion.afraid: "scared, wide-eyed, sweat, trembling",
    Emotion.determined: "determined, serious, v-shaped eyebrows, closed mouth",
}
# What manga draws behind a face instead of the real place.
FACE_BACKDROP = {
    Emotion.angry: "shaded face, dramatic shadow, speed lines, emphasis lines, dark background",
    Emotion.shocked: "emphasis lines, white background",
    Emotion.afraid: "dark background, dramatic shadow",
    Emotion.determined: "speed lines, wind, white background",
    Emotion.sad: "gradient background",
    Emotion.happy: "white background, sparkle",
    Emotion.neutral: "gradient background",
}
SMALL_FIGURE_NEGATIVE = ("close-up, portrait, upper body, cowboy shot, cropped, head out of frame, "
                         "feet out of frame, headless, giant, multiple boys, multiple girls")


# Tags that would make a character unrecognisable (or draw a second, ghostly one).
HIDES_PEOPLE = {"silhouette", "backlighting", "shadow", "faceless", "reflection"}


def figure_tag(character: Character) -> str:
    """"1boy" / "1girl", or the species for an animal. Without it anime models draw a girl every time."""
    if not character.is_human:
        return f"{character.species.lower()}, animal focus"
    return {Sex.male: "1boy", Sex.female: "1girl", Sex.none: "1other"}[character.sex]


def look_tags(character: Character, *, body: bool = True) -> str:
    """The fixed look from the bible: the same words in every panel. `body` False leaves out what a
    close-up cannot show; naming trousers in a close-up makes the model zoom out to draw them."""
    hair = f"{character.hair_tone.value} hair" if character.is_human else f"{character.hair_tone.value} fur"
    parts = [hair, character.hair_shape, character.eyes, character.accessory]
    if body:
        parts.append(character.outfit)
    return ", ".join(p for p in parts if p)


def count_tags(characters: list[Character]) -> str:
    """How many people. Booru order: "2boys", "1boy, 1girl"."""
    humans = [c for c in characters if c.is_human]
    if not humans:
        return "no humans"
    boys = sum(c.sex == Sex.male for c in humans)
    girls = sum(c.sex == Sex.female for c in humans)
    counts = [f"{n}{word}{'s' if n > 1 else ''}" for n, word in ((boys, "boy"), (girls, "girl")) if n]
    if not girls:
        counts.append("male focus")
    if len(characters) == 1:
        counts.append("solo")
    return ", ".join(counts)


def join(*parts: str) -> str:
    seen: dict[str, None] = {}
    for part in parts:
        for tag in part.split(","):
            if tag.strip():
                seen.setdefault(tag.strip())
    return ", ".join(seen)


def background_prompt(panel: Panel) -> str:
    """A place without people. "no humans, scenery" comes first."""
    glow = "light reflection, light particles" if any("glow" in t for t in panel.background_tags) else ""
    return join("no humans, scenery, wide shot", ANGLE_TAGS[panel.angle], *panel.background_tags,
                *panel.action_tags, glow, "detailed background", STYLE, QUALITY)


def people_prompt(panel: Panel, characters: list[Character]) -> str:
    """A panel with people. For two people the looks come in the same order as the count tags (men first):
    the model then usually draws them in that order from left to right."""
    close, pair = panel.shot in CLOSE_SHOTS, len(characters) > 1
    drawn = sorted(characters, key=lambda c: c.sex != Sex.male)
    looks = [look_tags(c, body=not close and not pair) for c in drawn]
    animals = [figure_tag(c) for c in characters if not c.is_human]
    place = FACE_BACKDROP[panel.emotion] if close else ", ".join(panel.background_tags)
    action = [t for t in panel.action_tags if t not in HIDES_PEOPLE]
    # In a far shot the face is a few pixels wide; expression tags there only pull the camera closer.
    face = "" if panel.shot in FAR_SHOTS else EMOTION_TAGS[panel.emotion]
    return join(count_tags(characters), "side by side" if pair else "", *animals, *looks, SHOT_TAGS[panel.shot],
                ANGLE_TAGS[panel.angle], face, *action, place, STYLE, QUALITY)


def region_prompt(character: Character, panel: Panel) -> str:
    """One person's own tags, used only on their side of a two-person panel."""
    face = "" if panel.shot in FAR_SHOTS else EMOTION_TAGS[panel.emotion]
    return join(figure_tag(character), look_tags(character), face, STYLE)


def negative_prompt(panel: Panel, characters: list[Character]) -> str:
    extra = []
    if not characters:
        extra.append("1girl, 1boy, person, people, face, portrait")
    elif panel.shot in FAR_SHOTS:
        extra.append(SMALL_FIGURE_NEGATIVE if len(characters) == 1 else
                     SMALL_FIGURE_NEGATIVE.replace(", multiple boys, multiple girls", ""))
    if characters and all(c.sex == Sex.male for c in characters if c.is_human):
        extra.append("1girl, breasts, female")
    return join(NEGATIVE, *extra)
