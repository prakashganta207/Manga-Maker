"""Closed vocabularies. An enum in the JSON schema means the LLM *cannot* invent another value."""

from enum import StrEnum


class ShotType(StrEnum):
    """How close the camera is. This also chooses the generation path (core/pipeline/paths.py)."""

    extreme_close_up = "extreme_close_up"
    close_up = "close_up"
    medium = "medium"
    wide = "wide"
    establishing = "establishing"
    over_shoulder = "over_shoulder"


CLOSE_SHOTS = {ShotType.extreme_close_up, ShotType.close_up}
FAR_SHOTS = {ShotType.wide, ShotType.establishing}


class Angle(StrEnum):
    eye_level = "eye_level"
    low = "low"
    high = "high"
    birds_eye = "birds_eye"
    dutch = "dutch"
    fish_eye = "fish_eye"


class Emotion(StrEnum):
    neutral = "neutral"
    happy = "happy"
    angry = "angry"
    sad = "sad"
    shocked = "shocked"
    afraid = "afraid"
    determined = "determined"


class Sex(StrEnum):
    male = "male"
    female = "female"
    none = "none"  # animals, robots


class HairTone(StrEnum):
    """Manga has no colour, so hair is black, grey or white. Main characters must differ here."""

    black = "black"
    grey = "grey"
    white = "white"


class Importance(StrEnum):
    main = "main"
    supporting = "supporting"


class BubbleKind(StrEnum):
    speech = "speech"
    shout = "shout"
    caption = "caption"
    sfx = "sfx"


class Stage(StrEnum):
    """Pipeline stages in order. Series.done holds the finished ones, so a crash resumes after them."""

    write_beats = "write_beats"
    write_pages = "write_pages"
    direct = "direct"
    design = "design"
    sheets = "sheets"
    approve = "approve"
    draw = "draw"
    letter = "letter"
    export = "export"
