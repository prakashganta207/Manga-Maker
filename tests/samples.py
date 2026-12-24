"""Shared test data: a small story and matching mock answers."""

from core.domain import BeatSheet, Chapter, Series
from core.pipeline.director import Direction
from core.pipeline.writer import PagesDraft

STORY = '''The river glowed at night. Kenji climbed the tower where Aya waited.
"What was in that box?" Aya shouted, grabbing his collar.
"A key," Kenji said. Drones fell into the river.'''


def beat(id, summary, characters=(), emotion="neutral", intensity=2, setting="clock tower rooftop, night"):
    return dict(id=id, summary=summary, setting=setting, emotion=emotion, intensity=intensity,
                characters=list(characters))


BEATS = dict(title="The Key", logline="A key frees a city.",
             cast=[dict(name="Aya", sex="female", species="human", importance="main"),
                   dict(name="Kenji", sex="male", species="human", importance="main")],
             beats=[beat(1, "The river glows.", setting="river, night"),
                    beat(2, "Kenji climbs up to Aya.", ["Kenji", "Aya"]),
                    beat(3, "Aya grabs Kenji's collar.", ["Aya", "Kenji"], "angry", 5),
                    beat(4, "Kenji explains the key.", ["Kenji"], "shocked", 4),
                    beat(5, "Drones fall into the river.", setting="river, night", intensity=4)])


def panel(beat_ids, characters=(), dialogue=(), emotion="neutral", action="", sfx=(), caption="",
          setting="clock tower rooftop, night"):
    return dict(beat_ids=beat_ids, setting=setting, characters=list(characters), action=action,
                action_tags=["standing"], background_tags=["night sky", "rooftop"], emotion=emotion,
                dialogue=[dict(speaker=s, text=t, shouted=x) for s, t, x in dialogue], caption=caption,
                sfx=list(sfx))


PAGES = dict(pages=[
    dict(panels=[panel([1], caption="Three days later.", setting="river, night"),
                 panel([2], ["Kenji", "Aya"], action="Kenji climbs up to Aya.")]),
    dict(panels=[panel([3], ["Aya", "Kenji"], [("Aya", "What was in that box?", True)], "angry",
                       "Aya grabs Kenji's collar."),
                 panel([4], ["Kenji"], [("Kenji", "A key.", False)], "shocked", "Kenji swallows."),
                 panel([5], sfx=["CLANK", "BLINK"], setting="river, night")])])

DIRECTION = dict(pages=[
    dict(page=1, layout="two_tier", panels=[
        dict(panel=1, shot="establishing", angle="fish_eye", composition="river in the centre"),
        dict(panel=2, shot="wide", angle="eye_level", composition="both on the roof")]),
    dict(page=2, layout="big_top", panels=[
        dict(panel=1, shot="extreme_close_up", angle="eye_level", composition="eyes"),
        dict(panel=2, shot="close_up", angle="eye_level", composition="face centred"),
        dict(panel=3, shot="establishing", angle="fish_eye", composition="river bends")])])

ANSWERS = {BeatSheet: BEATS, PagesDraft: PAGES, Direction: DIRECTION}


def new_series(story: str = STORY, pages: int = 2) -> Series:
    return Series(id="test", seed=7, chapters=[Chapter(story=story, max_pages=pages)])
