"""Writer and Director: the model's mistakes must be sent back, and repaired in code if they stay."""

import copy

import pytest

from adapters.mock import MockLLM
from core.domain import Angle, BeatSheet, BubbleKind, Emotion, Page, Panel, ShotType, Stage
from core.pipeline.ask import ask
from core.pipeline.director import Direction, apply_shot_rules, direct, rule_errors
from core.pipeline.layouts import LAYOUTS, choose_layout
from core.pipeline.text import clean_tags, quotes
from core.pipeline.writer import PagesDraft, punctuated, write_beats, write_pages
from core.ports import InvalidOutput, Prompt
from tests.samples import ANSWERS, BEATS, DIRECTION, PAGES, beat, new_series, panel


def run(answers=ANSWERS, series=None):
    series, llm = series or new_series(), MockLLM(answers)
    write_beats(llm, series)
    write_pages(llm, series)
    direct(llm, series)
    return series, llm


def test_good_answers_pass_first_time():
    series, llm = run()
    assert [s.attempts for s in series.steps] == [1, 1, 1]
    assert [len(p.panels) for p in series.chapter.pages] == [2, 3]
    assert rule_errors(series.chapter.pages) == []
    assert series.chapter.pages[1].panels[0].bubbles[0].kind == BubbleKind.shout


def test_schema_errors_are_fed_back():
    bad = copy.deepcopy(BEATS)
    bad["beats"][0]["emotion"] = "hangry"
    series, llm = run({**ANSWERS, BeatSheet: [bad, BEATS]})
    assert series.steps[0].attempts == 2
    assert "not valid" in llm.prompts[1] and "emotion" in llm.prompts[1]


def test_rule_problems_are_fed_back():
    silent = copy.deepcopy(PAGES)
    silent["pages"][1]["panels"][0]["dialogue"] = []
    series, llm = run({**ANSWERS, PagesDraft: [silent, PAGES]})
    assert 'What was in that box?" is missing' in llm.prompts[2]
    assert series.steps[1].attempts == 2


def test_ask_gives_up_after_three_schema_errors():
    llm = MockLLM({BeatSheet: [{}]})
    with pytest.raises(InvalidOutput, match="3 tries"):
        ask(llm, Prompt("s", "u"), BeatSheet, stage=Stage.write_beats, agent="Writer")


def test_ask_keeps_the_attempt_with_the_fewest_problems():
    llm = MockLLM({BeatSheet: [{**BEATS, "title": t} for t in ("aaa", "a", "aa")]})
    answer = ask(llm, Prompt("s", "u"), BeatSheet, stage=Stage.write_beats, agent="Writer",
                 check=lambda s: ["x"] * len(s.title))
    assert answer.value.title == "a"


def test_too_many_pages_are_reflowed():
    many = dict(pages=[dict(panels=[panel([n])]) for n in (1, 2, 3, 4, 5)])
    series, _ = run({**ANSWERS, PagesDraft: many})
    assert len(series.chapter.pages) <= 2
    assert sorted(i for p in series.chapter.pages for q in p.panels for i in q.beat_ids) == [1, 2, 3, 4, 5]


def test_a_forgotten_beat_gets_a_panel_in_the_right_place():
    short = copy.deepcopy(PAGES)
    del short["pages"][1]["panels"][1]
    series, _ = run({**ANSWERS, PagesDraft: short})
    order = [i for p in series.chapter.pages for q in p.panels for i in q.beat_ids]
    assert order == [1, 2, 3, 4, 5]


def test_too_many_panels_never_lose_a_beat():
    crowded = dict(pages=[dict(panels=[panel([1])] * 6), dict(panels=[panel([n]) for n in (2, 3, 4, 5)])])
    series, _ = run({**ANSWERS, PagesDraft: crowded}, new_series(pages=1))
    panels = series.chapter.pages[0].panels
    assert len(series.chapter.pages) == 1 and len(panels) == 5
    # One page holds at most 4 beats, so the 5 beats became 4 before the pages were written.
    assert {i for p in panels for i in p.beat_ids} == {b.id for b in series.chapter.beat_sheet.beats}


def test_empty_character_lists_are_filled_from_the_action():
    empty = copy.deepcopy(PAGES)
    empty["pages"][0]["panels"][1]["characters"] = []
    series, _ = run({**ANSWERS, PagesDraft: empty})
    assert set(series.chapter.pages[0].panels[1].characters) == {"Kenji", "Aya"}


def test_beats_over_budget_are_merged_not_cut():
    many = {**BEATS, "beats": [beat(n, f"Moment {n}.") for n in range(1, 9)]}
    series, _ = run({**ANSWERS, BeatSheet: many}, new_series(pages=1))
    text = " ".join(b.summary for b in series.chapter.beat_sheet.beats)
    assert len(series.chapter.beat_sheet.beats) == 4
    assert all(f"Moment {n}." in text for n in range(1, 9))


def test_narrator_lines_become_captions_and_repeated_sfx_go():
    pages = copy.deepcopy(PAGES)
    pages["pages"][1]["panels"][1]["dialogue"].append(dict(speaker="Narrator", text="Silence.", shouted=False))
    pages["pages"][1]["panels"][1]["sfx"] = ["clank"]
    series, _ = run({**ANSWERS, PagesDraft: pages})
    page = series.chapter.pages[1]
    assert (BubbleKind.caption, "Silence.") in [(b.kind, b.text) for b in page.panels[1].bubbles]
    assert [b.text for q in page.panels for b in q.bubbles if b.kind == BubbleKind.sfx] == ["CLANK", "BLINK"]


# ------------------------------------------------------------------ Director
def shots(*specs) -> list[Page]:
    panels = [Panel(number=n, shot=s, characters=c, emotion=e, intensity=i, setting="roof")
              for n, (s, c, e, i) in enumerate(specs, 1)]
    return [Page(number=1, panels=panels, layout=choose_layout(panels))]


def test_shot_rules():
    calm, angry = Emotion.neutral, Emotion.angry
    pages = shots((ShotType.close_up, ["Aya"], calm, 1), (ShotType.medium, ["Aya", "Kenji"], angry, 5),
                  (ShotType.over_shoulder, ["Kenji"], calm, 2), (ShotType.medium, [], calm, 1))
    apply_shot_rules(pages)
    opening, peak, single, empty = pages[0].panels
    assert opening.shot == ShotType.wide
    assert peak.shot == ShotType.extreme_close_up and peak.characters == ["Aya"]
    assert single.shot == ShotType.medium
    assert empty.shot == ShotType.establishing
    assert rule_errors(pages) == []


def test_returning_to_a_place_does_not_zoom_out_again():
    calm = Emotion.neutral
    pages = shots((ShotType.wide, ["Aya"], calm, 1), (ShotType.establishing, [], calm, 1),
                  (ShotType.medium, ["Aya"], calm, 2))
    pages[0].panels[1].setting = "river"
    apply_shot_rules(pages)
    assert pages[0].panels[2].shot == ShotType.medium


def test_people_leave_a_panel_that_is_about_things():
    pages = copy.deepcopy(PAGES)
    pages["pages"][1]["panels"][2].update(characters=["Aya", "Kenji"], action="Drones fall into the river.")
    series, _ = run({**ANSWERS, PagesDraft: pages})
    drones = series.chapter.pages[1].panels[2]
    assert drones.characters == [] and drones.shot == ShotType.establishing


def test_captions_that_describe_the_picture_are_dropped():
    pages = copy.deepcopy(PAGES)
    pages["pages"][1]["panels"][0]["caption"] = "Aya grabs his collar."
    pages["pages"][1]["panels"][1]["caption"] = "Nobody had asked him before."
    series, _ = run({**ANSWERS, PagesDraft: pages})
    captions = [b.text for p in series.chapter.pages for q in p.panels for b in q.bubbles if b.kind == BubbleKind.caption]
    assert captions == ["Three days later.", "Nobody had asked him before."]


@pytest.mark.parametrize("line,shouted,expected", [
    ("Peace offering,", False, "Peace offering."), ("Then we run", True, "Then we run!"), ('"Why?"', False, "Why?")])
def test_lines_end_with_punctuation(line, shouted, expected):
    assert punctuated(line, shouted) == expected


def test_far_shots_of_people_never_look_up():
    pages = shots((ShotType.wide, ["Aya"], Emotion.neutral, 1), (ShotType.establishing, [], Emotion.neutral, 1))
    for p in pages[0].panels:
        p.angle = Angle.low
    apply_shot_rules(pages)
    assert [p.angle for p in pages[0].panels] == [Angle.eye_level, Angle.low]


def test_wrong_layout_is_reported_then_replaced():
    wrong = copy.deepcopy(DIRECTION)
    wrong["pages"][1]["layout"] = "six"
    series, llm = run({**ANSWERS, Direction: wrong})
    assert "must be one of" in llm.prompts[-1]
    assert LAYOUTS[series.chapter.pages[1].layout].count == 3


@pytest.mark.parametrize("layout", LAYOUTS.values(), ids=lambda x: x.name)
def test_layouts_cover_the_page_without_overlap(layout):
    def area(c):
        return abs(sum(c[i - 1][0] * c[i][1] - c[i][0] * c[i - 1][1] for i in range(len(c)))) / 2

    slots = layout.slots()
    assert len(slots) == layout.count
    assert sum(map(area, slots)) == pytest.approx(1.0)
    assert all(0 <= v <= 1 for s in slots for corner in s for v in corner)


# --------------------------------------------------------------------- text
def test_clean_tags():
    tags = ["Aya's red scarf", "(neon sign:1.3)", "speech bubble", "Night Sky, rain", 
            "a very long sentence with many words"]
    assert clean_tags(tags, ["Aya"]) == ["dark scarf", "night sky", "rain"]


def test_quotes():
    assert quotes("“Run,” she said. \"No!\"") == ["Run,", "No!"]
