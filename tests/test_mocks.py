import pytest
from pydantic import BaseModel, ValidationError

from adapters.mock import MockImage, MockLLM, MockVision
from core.domain import Box, CastMember, Character, Importance, Sex
from core.ports import ImageRequest, InvalidOutput, Prompt


class Answer(BaseModel):
    n: int


def test_scripted_answers_play_in_order_and_validate():
    llm = MockLLM({Answer: [{"n": "not a number"}, {"n": 2}]})
    with pytest.raises(InvalidOutput):
        llm.complete(Prompt("s", "u"), Answer)
    assert llm.complete(Prompt("s", "u"), Answer).value.n == 2
    assert MockVision({Answer: Answer(n=1)}).review([b""], "?", Answer).value.n == 1


def test_mock_image_is_deterministic():
    def draw(seed):
        return MockImage().generate(ImageRequest("a", "", 128, 96, seed)).png

    assert draw(1) == draw(1) != draw(2)
    assert MockImage().lineart(draw(1)).png.startswith(b"\x89PNG")


def test_sex_and_species_are_required():
    with pytest.raises(ValidationError):
        Character(name="Kenji", species="human")
    with pytest.raises(ValidationError):
        CastMember(name="Mochi", sex=Sex.none, importance=Importance.main)


def test_box_overlap():
    a = Box(x=0, y=0, w=0.5, h=0.5)
    assert a.overlap(Box(x=0.25, y=0.25, w=0.5, h=0.5)) == pytest.approx(0.0625)
    assert a.overlap(Box(x=0.6, y=0, w=0.1, h=0.1)) == 0
