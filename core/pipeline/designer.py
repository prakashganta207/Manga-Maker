"""The Character designer: a fixed look for everyone, with main characters that cannot be mixed up.

Manga has no colour, so readers tell people apart by silhouette and tone: black or white hair, short or long,
a coat or a vest, a chain or goggles. `contrast_problems` rejects a cast that fails this.
"""

from __future__ import annotations

import zlib
from itertools import combinations

from pydantic import BaseModel, Field

from core.domain import CastMember, Character, HairTone, Importance, Series, Sex, Stage
from core.pipeline.ask import ask
from core.pipeline.text import clean_tags, mentions, words
from core.ports import LLMPort, Prompt


class Look(BaseModel):
    name: str
    age: str = Field(description="for example: child, teenager, adult, old")
    hair_tone: HairTone
    hair_shape: str = Field(description="1-2 tags: length and style, e.g. 'short hair, messy hair'")
    eyes: str = Field(description="1 tag, e.g. 'sharp eyes'")
    outfit: str = Field(description="2-4 tags, e.g. 'open hooded jacket, white shirt, sneakers'")
    accessory: str = Field(description="1 tag: the one thing readers recognise them by, e.g. 'chain necklace'")


class Bible(BaseModel):
    characters: list[Look]


SYSTEM = """You are the character designer of a black-and-white shonen manga. Give every character in the cast one \
fixed look.

Rules:
- Follow the author's notes and what the story says about a character exactly.
- The main characters must be impossible to mix up, even as small black shapes: a different hair_tone (black, grey \
or white), a clearly different hair length and style, a different main piece of clothing, a different accessory.
- Use short tags of 1 to 3 words, as an anime image model knows them: "long hair", "twintails", "bomber jacket", \
"goggles on head".
- No colours other than black, grey and white. No jewellery with writing on it.
- accessory: something WORN on the head, neck or face, so a close-up shows it. Never something held in the hands.
- Practical, modest clothes that cover the body.
- For an animal, hair_tone and hair_shape describe the fur, and outfit is empty."""

# Used only when the model fails three times to tell the main characters apart.
SPARE_HAIR = ("short hair, spiky hair", "long hair, straight hair", "ponytail", "bob cut", "braid", "undercut")
SPARE_ACCESSORY = ("chain necklace", "goggles on head", "headband", "round eyewear", "headphones around neck", "scarf")
SPARE_OUTFIT = ("hooded jacket, pants, sneakers", "long coat, pants, boots", "vest, shirt, cargo pants, boots",
                "sweater, scarf, pants")
HELD = {"holding", "carrying", "gripping", "clutching", "wielding", "held", "in hand"}
# Words that say nothing about *which* hair, jacket or necklace it is.
FILLER = {"hair", "on", "the", "with", "and", "a", "of", "around", "black", "white", "grey", "dark", "light", "long",
          "short", "worn", "head", "neck", "open", "shirt", "pants", "boots", "sneakers", "shoes"}
SMALL_WORDS = {"a", "an", "the", "with", "and", "on", "in", "of", "around", "her", "his", "their", "its", "he",
               "she", "they", "wears", "wearing", "has", "hair", "fur", "eyes"}
LENGTHS = {"short": "short", "bob": "short", "undercut": "short", "buzz": "short", "cropped": "short",
           "long": "long", "twintails": "long", "ponytail": "long", "braid": "long", "medium": "medium"}


def hair_length(shape: str) -> str:
    return next((LENGTHS[w] for w in words(shape) if w in LENGTHS), "")


def contrast_problems(cast: list[Character]) -> list[str]:
    """Why these main characters could be mixed up. Empty = fine."""
    problems = []
    main = [c for c in cast if c.importance == Importance.main and c.is_human]
    for c in main:
        if not c.accessory:
            problems.append(f"{c.name} has no accessory to recognise them by.")
        if not c.hair_shape:
            problems.append(f"{c.name} has no hair_shape.")
    for a, b in combinations(main, 2):
        pair = f"{a.name} and {b.name}"
        if a.hair_tone == b.hair_tone and len(main) <= len(HairTone):
            problems.append(f"{pair} both have {a.hair_tone.value} hair. Give them different hair_tone values.")
        same_style = bool((set(words(a.hair_shape)) & set(words(b.hair_shape))) - FILLER)
        if same_style or (hair_length(a.hair_shape) and hair_length(a.hair_shape) == hair_length(b.hair_shape)):
            problems.append(f"{pair} have similar hair ('{a.hair_shape}' / '{b.hair_shape}'). Make length and "
                            "style clearly different.")
        shared = (set(words(a.outfit)) & set(words(b.outfit))) - FILLER
        if shared or not (set(words(a.outfit)) and set(words(b.outfit))):
            problems.append(f"{pair} wear similar clothes. Give them a different main piece of clothing.")
        if (set(words(a.accessory)) & set(words(b.accessory))) - FILLER:
            problems.append(f"{pair} have the same accessory.")
    return problems


def ignored_notes(character: Character, note: str) -> list[str]:
    """Words of the author's note that did not make it into the look."""
    used = set(words(" ".join([character.age, character.hair_tone.value, character.hair_shape, character.eyes,
                               character.outfit, character.accessory, character.species])))
    return [w for w in dict.fromkeys(words(note)) if w not in used and w not in SMALL_WORDS]


def force_contrast(cast: list[Character]) -> list[str]:
    """Last resort: change the later character of every clashing pair to something nobody else has."""
    notes = []
    main = [c for c in cast if c.importance == Importance.main and c.is_human]
    for index, c in enumerate(main):
        def problems_with(changes: dict, index=index, c=c) -> int:
            return len(contrast_problems([*main[:index], c.model_copy(update=changes)]))

        for field, spares in (("hair_tone", tuple(HairTone)), ("hair_shape", SPARE_HAIR),
                              ("outfit", SPARE_OUTFIT), ("accessory", SPARE_ACCESSORY)):
            best = min(spares, key=lambda value, field=field: problems_with({field: value}))
            if problems_with({field: best}) < problems_with({}):
                setattr(c, field, best)
                notes.append(f"changed {c.name}'s {field} to {getattr(best, 'value', best)}")
    return notes


def to_character(member: CastMember, look: Look | None, seed: int) -> Character:
    """The fixed entry: cleaned tags, plus sex and species from the Writer's cast list."""
    look = look or Look(name=member.name, age="", hair_tone=HairTone.black, hair_shape="", eyes="", outfit="",
                        accessory="")

    def tags(text: str, limit: int) -> str:
        return ", ".join(clean_tags([text], [member.name], limit))

    # The tone has its own field; "white hair" inside the shape would fight with it.
    shape = ", ".join(t for t in tags(look.hair_shape, 4).split(", ")
                      if not set(words(t)) & {"black", "white", "grey", "dark", "light"})[:60]
    accessory = tags(look.accessory, 1)
    if any(word in accessory for word in HELD):
        accessory = ""              # v1 put "box clutched to chest" into every panel
    human = member.species.strip().lower() == "human"
    return Character(
        name=member.name, sex=member.sex if human else Sex.none, species=member.species.strip().lower() or "human",
        importance=member.importance, age=look.age.strip().lower() or "adult", hair_tone=look.hair_tone,
        hair_shape=shape, eyes=tags(look.eyes, 1), outfit=tags(look.outfit, 4) if human else "", accessory=accessory,
        # A fixed seed per character: regenerating a sheet later starts from the same place.
        seed=(seed * 31 + zlib.crc32(member.name.encode())) % 2**32)


def design(llm: LLMPort, series: Series) -> None:
    """Only new characters are designed, so a later chapter keeps the approved looks."""
    chapter = series.chapter
    new = [m for m in chapter.beat_sheet.cast if series.character(m.name) is None]
    if not new:
        return
    lines, author = [], {}
    for member in new:
        note = next((text for name, text in chapter.cast_notes.items() if mentions(name, member.name)), "")
        author[member.name] = note
        lines.append(f"- {member.name}: {member.sex.value}, {member.species}, {member.importance.value}"
                     + (f". AUTHOR'S NOTE: {note}" if note else ""))
    known = [f"- {c.name}: {c.hair_tone.value} hair, {c.hair_shape}, {c.outfit}, {c.accessory}"
             for c in series.characters]
    user = "\n".join(["CAST TO DESIGN:", *lines, *(["\nALREADY DESIGNED (do not repeat their look):", *known]
                                                   if known else []), "\nSTORY:", chapter.story])

    def build(bible: Bible) -> list[Character]:
        looks = {look.name.strip().lower(): look for look in bible.characters}
        return [to_character(m, looks.get(m.name.lower()), series.seed) for m in new]

    def check(bible: Bible) -> list[str]:
        given = {look.name.strip().lower() for look in bible.characters}
        missing = [f"{m.name} is missing." for m in new if m.name.lower() not in given]
        if missing:
            return missing
        cast = build(bible)
        ignored = [f"{c.name}: the author's note says '{author[c.name]}', but your look leaves out: "
                   f"{', '.join(left_out)}." for c in cast if (left_out := ignored_notes(c, author[c.name]))]
        return ignored + contrast_problems([*series.characters, *cast])

    answer = ask(llm, Prompt(SYSTEM, user), Bible, stage=Stage.design, agent="Character designer", check=check)
    cast = build(answer.value)
    notes = force_contrast([*series.characters, *cast]) if answer.problems else []
    series.characters = [*series.characters, *cast]
    answer.step.notes = [*answer.step.notes, *(f"code: {n}" for n in notes)]
    series.steps.append(answer.step)
