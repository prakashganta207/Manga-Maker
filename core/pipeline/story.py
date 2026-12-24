"""Read a story file. Lines such as "@Kenji: short messy black hair, chain necklace" at the top are the
author's notes about how a character looks. Everything else is the story."""

from __future__ import annotations

import re

from core.domain import Chapter


def read_story(text: str, max_pages: int = 2) -> Chapter:
    notes, story = {}, []
    for line in text.replace("\r\n", "\n").split("\n"):
        note = re.fullmatch(r"@\s*([^:]+?)\s*:\s*(.+?)\s*", line)
        if note:
            notes[note[1]] = note[2]
        else:
            story.append(line)
    body = "\n".join(story).strip()
    if len(body.split()) < 20:
        raise ValueError("The story is too short. Write at least a few sentences.")
    return Chapter(story=body, cast_notes=notes, max_pages=max_pages)
