"""Character contrast: can a reader tell the main characters apart in black and white?

Real pages showed two characters drawn so alike (same dark short hair, similar jackets) that readers
(and the Editor) mixed them up. Manga artists solve this with *silhouettes*: each main character gets a
different hair shape, a different hair tone (in greyscale only dark / mid grey / light read clearly),
a different main outfit item and a signature accessory. This module turns the bible's free-text tags
into those key features and reports pairs that share them, so the Character Designer can be asked again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schemas import VisualTags

# Hair tone as it prints in black and white.
TONES = {
    "dark": ("jet-black", "black", "dark", "raven", "navy", "ink", "ebony", "charcoal"),
    "light": ("white", "silver", "platinum", "blonde", "blond", "light", "pale", "snow", "ash-blonde", "golden"),
    "mid": ("grey", "gray", "brown", "chestnut", "auburn", "red", "ginger", "pink", "orange", "mid-grey", "copper"),
}
LENGTHS = ("short", "long", "shoulder", "buzz", "shaved", "cropped", "waist", "medium")
SHAPES = ("spiky", "twin tail", "twin-tail", "twintail", "ponytail", "bun", "braid", "bob", "messy", "wavy",
          "curly", "straight", "undercut", "afro", "mohawk", "pigtail", "hime", "bangs", "slicked", "shaggy")
GARMENTS = ("uniform", "jacket", "coat", "hoodie", "cloak", "apron", "kimono", "yukata", "dress", "suit", "shirt",
            "armor", "armour", "robe", "sweater", "vest", "jumpsuit", "overalls", "cardigan", "blazer", "tank top",
            "t-shirt", "parka", "trench", "gakuran", "sailor")


@dataclass(frozen=True)
class KeyLook:
    tone: str | None          # dark / mid / light
    length: str | None
    shapes: frozenset[str]
    garment: str | None
    accessory: str | None


def _first(text: str, words: tuple[str, ...]) -> str | None:
    hits = [(m.start(), w) for w in words for m in [re.search(rf"\b{re.escape(w)}", text)] if m]
    return min(hits)[1] if hits else None


def key_look(tags: VisualTags) -> KeyLook:
    hair = tags.hair.lower()
    tone = next((name for name, words in TONES.items() if _first(hair, words)), None)
    shapes = frozenset(s.replace("-", " ").replace("twintail", "twin tail") for s in SHAPES if s in hair)
    accessory = tags.accessories.strip().lower()
    accessory = None if accessory in ("", "none", "n/a", "-") else re.sub(r"^(a|an|the)\s+", "", accessory)
    return KeyLook(tone, _first(hair, LENGTHS), shapes, _first(tags.outfit.lower(), GARMENTS), accessory)


def shared_features(a: VisualTags, b: VisualTags) -> list[str]:
    """Key features two characters share (empty = they read as different people)."""
    ka, kb = key_look(a), key_look(b)
    shared = []
    same_tone = ka.tone is not None and ka.tone == kb.tone
    same_shape = (ka.length is not None and ka.length == kb.length) or bool(ka.shapes & kb.shapes)
    if same_tone and same_shape:
        shared.append(f"hair ({ka.tone}, {ka.length or ', '.join(sorted(ka.shapes & kb.shapes))})")
    if ka.garment is not None and ka.garment == kb.garment:
        shared.append(f"outfit ({ka.garment})")
    if ka.accessory is not None and ka.accessory == kb.accessory:
        shared.append(f"accessory ({ka.accessory})")
    return shared


def contrast_problems(designs: list[tuple[str, VisualTags]]) -> list[str]:
    """One problem per pair of characters that share key features (feedback for the designer)."""
    problems = []
    for i, (name_a, tags_a) in enumerate(designs):
        for name_b, tags_b in designs[i + 1:]:
            shared = shared_features(tags_a, tags_b)
            if shared:
                problems.append(f"{name_a} and {name_b} share key features: {'; '.join(shared)}. Give each a "
                                "contrasting silhouette: a different hair shape AND hair tone (dark / mid grey / "
                                "light), a different main outfit item and a different signature accessory")
    return problems


TONE_WORD = {"dark": "jet-black", "light": "white", "mid": "mid-grey"}


def enforce_contrast(designs: list[tuple[str, VisualTags]]) -> list[str]:
    """Last resort after the designer's retries: if two main characters still share hair tone + shape,
    recolour the later one's hair to a tone nobody uses yet (tone is what reads best in black and white).
    Edits the tags in place; returns notes."""
    notes = []
    for i, (name, tags) in enumerate(designs):
        for other_name, other in designs[:i]:
            if not any(f.startswith("hair") for f in shared_features(other, tags)):
                continue
            used = {key_look(t).tone for _, t in designs}
            free = [t for t in ("light", "mid", "dark") if t not in used] or \
                   [t for t in ("light", "mid", "dark") if t != key_look(tags).tone]
            old_tone = key_look(tags).tone
            words = sorted(TONES[old_tone], key=len, reverse=True) if old_tone else []
            hair = tags.hair
            for w in words:
                hair, n = re.subn(rf"\b{re.escape(w)}\b", TONE_WORD[free[0]], hair, count=1, flags=re.IGNORECASE)
                if n:
                    break
            else:
                hair = f"{TONE_WORD[free[0]]} {hair}"
            notes.append(f"{name}: hair '{tags.hair}' -> '{hair}' (same hair as {other_name})")
            tags.hair = hair
            break
    return notes
