"""Small text helpers shared by the agents."""

from __future__ import annotations

import re

# Manga has no colour. A colour word in a prompt makes the image model paint it even in a "monochrome"
# picture (v1 got a bright red scarf), so colours become the grey they would print as.
GREYS = {
    "black": "black", "white": "white", "grey": "grey", "gray": "grey", "silver": "white", "platinum": "white",
    "blonde": "white", "blond": "white", "golden": "light", "gold": "light", "yellow": "light", "pink": "light",
    "cyan": "light", "beige": "light", "cream": "light", "orange": "grey", "green": "grey", "teal": "grey",
    "tan": "grey", "red": "dark", "crimson": "dark", "scarlet": "dark", "blue": "dark", "navy": "dark",
    "purple": "dark", "violet": "dark", "brown": "dark", "maroon": "dark", "neon": "bright",
}
# Words that make the image model draw lettering, which only render/ may do.
WRITING = re.compile(r"\b(text|letters?|sign(?:s|age|board)?|words?|title|caption|speech|bubble|logo|numbers?|"
                     r"poster|banner|onomatopoeia|sfx|sound|sounds)\b", re.I)


def to_greys(tag: str) -> str:
    return re.sub(r"[A-Za-z]+", lambda m: GREYS.get(m[0].lower(), m[0]), tag)


def clean_tags(tags: list[str], names: list[str], limit: int = 6) -> list[str]:
    """Image tags as the model knows them: short, lower case, no names, no colours, no writing,
    no brackets (they are weight syntax in prompts)."""
    result: list[str] = []
    for raw in tags:
        raw = re.sub(r":\s*\d+(\.\d+)?", " ", raw)              # "(night:1.3)" is prompt weight syntax
        for tag in re.split(r"[,;.]", raw):
            tag = re.sub(r"[()\[\]{}<>:\"“”_#*]", " ", tag)
            for name in names:
                tag = re.sub(rf"\b{re.escape(name)}(?:['’]s)?\b", " ", tag, flags=re.I)
            tag = " ".join(to_greys(tag).lower().split())
            if tag and len(tag.split()) <= 6 and not WRITING.search(tag) and tag not in result:
                result.append(tag)
    return result[:limit]


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("'", "").replace("’", ""))


def mentions(text: str, name: str) -> bool:
    return re.search(rf"\b{re.escape(name)}\b", text, re.I) is not None


def quotes(story: str) -> list[str]:
    """Everything between quotation marks in the story: the lines readers must see."""
    return [q.strip() for q in re.findall(r"[\"“]([^\"“”]+)[\"”]", story) if q.strip()]


def covered(line: str, written: str) -> float:
    """Share of the words of `line` that also occur in `written`."""
    wanted = words(line)
    have = set(words(written))
    return sum(w in have for w in wanted) / len(wanted) if wanted else 1.0
