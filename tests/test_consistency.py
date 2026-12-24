"""Stage 3: the story file, the character designer, reference sheets and the likeness score."""

import pytest

from adapters.mock import MemoryStorage, MockImage, MockLikeness, MockLLM
from core.domain import BeatSheet, Box, Character, Emotion, Panel, ReferenceSheets, Series, Sex
from core.pipeline.artist import draw_panel
from core.pipeline.designer import Bible, contrast_problems, design, force_contrast
from core.pipeline.likeness import Recogniser, body_box, head_box
from core.pipeline.sheets import make_sheets, regenerate_sheets
from core.pipeline.story import read_story
from core.ports import FaceDetector, Likeness
from tests.samples import BEATS, STORY, new_series


def look(name, tone="black", shape="short hair, messy hair", outfit="hooded jacket, pants",
         accessory="chain necklace", **extra):
    return dict(name=name, age="adult", hair_tone=tone, hair_shape=shape, eyes="sharp eyes", outfit=outfit,
                accessory=accessory, **extra)


AYA = look("Aya", "white", "long hair, twintails", "vest, cargo pants", "goggles on head")


def designed(*answers, notes=None):
    series = new_series()
    series.chapter.beat_sheet = BeatSheet.model_validate(BEATS)
    series.chapter.cast_notes = notes or {}
    llm = MockLLM({Bible: [dict(characters=list(a)) for a in answers]})
    design(llm, series)
    return series, llm


# ------------------------------------------------------------------ story file
def test_story_file_splits_author_notes_from_the_story():
    chapter = read_story(f"@Kenji: short messy black hair, chain necklace\n\n{STORY}")
    assert chapter.cast_notes == {"Kenji": "short messy black hair, chain necklace"}
    assert chapter.story == STORY
    with pytest.raises(ValueError, match="too short"):
        read_story("@Kenji: tall\nToo short.")


# -------------------------------------------------------------------- designer
def test_a_clear_cast_is_accepted_at_once():
    series, llm = designed([AYA, look("Kenji")])
    assert len(llm.prompts) == 1 and contrast_problems(series.characters) == []
    assert [(c.name, c.sex) for c in series.characters] == [("Aya", Sex.female), ("Kenji", Sex.male)]
    assert series.characters[0].seed != series.characters[1].seed


def test_look_alikes_are_sent_back_with_the_reason():
    series, llm = designed([look("Aya"), look("Kenji")], [AYA, look("Kenji")])
    assert len(llm.prompts) == 2 and "both have black hair" in llm.prompts[1]
    assert series.character("Aya").hair_tone.value == "white"


def test_code_repairs_a_cast_the_model_cannot_separate():
    series, llm = designed([look("Aya"), look("Kenji")])
    assert len(llm.prompts) == 3
    assert contrast_problems(series.characters) == []
    assert any("changed Kenji" in note for note in series.steps[-1].notes)


def test_repair_changes_nothing_that_is_already_fine():
    cast = [Character(**{**AYA, "sex": "female", "species": "human", "importance": "main"}),
            Character(**{**look("Kenji"), "sex": "male", "species": "human", "importance": "main"})]
    assert force_contrast(cast) == []


def test_author_notes_must_be_followed():
    kenji = look("Kenji", outfit="dark hooded jacket, pants")
    _, llm = designed([AYA, look("Kenji")], [AYA, kenji], notes={"Kenji": "dark hooded jacket"})
    assert "AUTHOR'S NOTE: dark hooded jacket" in llm.prompts[0]
    assert "leaves out: dark" in llm.prompts[1] and len(llm.prompts) == 2


def test_things_held_in_the_hand_are_not_an_accessory():
    series, _ = designed([AYA, look("Kenji", accessory="holding a box")])
    assert "box" not in series.character("Kenji").accessory


# ------------------------------------------------------------ reference sheets
def test_sheets_give_every_view_and_emotion_its_own_picture():
    series, _ = designed([AYA, look("Kenji")])
    images, storage = MockImage(), MemoryStorage()
    make_sheets(images, storage, series)
    sheets = series.character("Kenji").sheets
    assert set(sheets.expressions) == set(Emotion)
    assert all(storage.read(series.id, name) for name in (sheets.front, sheets.side, sheets.back,
                                                          *sheets.expressions.values()))
    kenji = images.requests[len(images.requests) // 2:]
    assert len({r.seed for r in kenji}) == 1 and all("1boy" in r.prompt for r in kenji)
    assert not kenji[0].references and all(r.references for r in kenji[1:])
    count = len(images.requests)
    make_sheets(images, storage, series)              # a second run finds them all
    assert len(images.requests) == count


def test_regenerating_a_sheet_uses_a_new_seed_and_keeps_the_old_files():
    series, _ = designed([AYA, look("Kenji")])
    images, storage = MockImage(), MemoryStorage()
    make_sheets(images, storage, series)
    old, seed = series.character("Kenji").sheets.front, images.requests[-1].seed
    series.character("Kenji").approved = True
    regenerate_sheets(images, storage, series, "Kenji")
    kenji = series.character("Kenji")
    assert kenji.sheets.version == 2 and kenji.sheets.front != old and storage.read(series.id, old)
    assert images.requests[-1].seed != seed and not kenji.approved
    with pytest.raises(ValueError):
        regenerate_sheets(images, storage, series, "Nobody")


# -------------------------------------------------------------- likeness score
class Faces(FaceDetector):
    def __init__(self, *boxes):
        self.boxes = list(boxes)

    def faces(self, png):
        return self.boxes


class SameName(Likeness):
    """Head "L" looks like Aya, head "R" like Kenji."""

    def score(self, png, references):
        return 0.9 if {b"L": b"aya", b"R": b"kenji"}[png] in references else 0.5


LEFT, RIGHT = Box(x=0.1, y=0.2, w=0.2, h=0.3), Box(x=0.7, y=0.2, w=0.2, h=0.3)


class Scissors:
    def __init__(self, tone=lambda box: 0.5):
        self.tone = tone

    def crop(self, png, box):
        return b"L" if box.cx < 0.5 else b"R"

    def brightness(self, png, box):
        return self.tone(box)


def cast_and_eyes(*faces):
    storage, cast = MemoryStorage(), []
    for name, sex in (("Kenji", "male"), ("Aya", "female")):
        storage.write("test", name, name.lower().encode())
        cast.append(Character(name=name, sex=sex, species="human", sheets=ReferenceSheets(
            front=name, side=name, back=name, portrait=name, expressions={"neutral": name})))
    return Series(id="test", characters=cast), storage, Recogniser(storage, SameName(), Faces(*faces), Scissors())


def scored(faces, characters, shot="medium"):
    series, _, eyes = cast_and_eyes(*faces)
    return eyes.score(series, Panel(number=1, shot=shot, characters=characters), b"art")


def test_every_character_gets_the_face_that_fits():
    assert scored([RIGHT, LEFT], ["Aya", "Kenji"]) == {"Aya": 0.9, "Kenji": 0.9}


def test_a_missing_face_gives_no_score_instead_of_a_wrong_one():
    assert scored([LEFT], ["Aya", "Kenji"]) == {"Aya": 0.9}
    assert scored([], ["Aya"]) == {} and scored([LEFT], []) == {}


def test_far_shots_compare_the_whole_figure():
    assert scored([LEFT], ["Aya"], "wide") == {"Aya": 0.9}


def test_crop_boxes_stay_inside_the_picture():
    for face in (Box(x=0, y=0, w=0.5, h=0.5), Box(x=0.8, y=0.8, w=0.2, h=0.2)):
        for box in (head_box(face), body_box(face)):
            assert 0 <= box.x and 0 <= box.y and box.x2 <= 1.0001 and box.y2 <= 1.0001


def drawn_duo(*faces):
    series, storage, eyes = cast_and_eyes(*faces)
    images = MockImage()
    attempt = draw_panel(images, storage, series, 1, "single", Panel(number=1, characters=["Kenji", "Aya"]), eyes)
    return attempt, images.requests


def test_in_a_pair_each_reference_goes_where_that_person_was_drawn():
    attempt, (draft, final) = drawn_duo(RIGHT, LEFT)          # Aya's face is on the left
    assert draft.references == [] and attempt.left_to_right == ["Aya", "Kenji"]
    left, right = final.references
    assert left.image == b"aya" and "1girl" in left.prompt and right.image == b"kenji"
    assert left.region.right == right.region.left == pytest.approx(0.5)


def test_hair_tone_decides_when_the_faces_look_equally_likely():
    series, storage, _ = cast_and_eyes()
    kenji, aya = series.characters
    kenji.hair_tone, aya.hair_tone = "black", "white"
    dark_left = Scissors(lambda box: 0.1 if box.cx < 0.5 else 0.9)
    eyes = Recogniser(storage, MockLikeness(0.8), Faces(LEFT, RIGHT), dark_left)
    assert {c.name: face for c, face, _ in eyes.match(series, [aya, kenji], b"art")} == {"Kenji": LEFT, "Aya": RIGHT}


def test_one_visible_face_also_tells_where_the_other_person_is():
    attempt, requests = drawn_duo(LEFT)
    assert len({r.seed for r in requests[:-1]}) == 3          # it tried three drafts first
    assert attempt.left_to_right == ["Aya", "Kenji"]


def test_a_pair_without_visible_faces_falls_back_to_prompt_order():
    attempt, _ = drawn_duo()
    assert attempt.left_to_right == ["Kenji", "Aya"] and attempt.clip_scores == {}
