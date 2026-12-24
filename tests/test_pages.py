"""Stage 4: page geometry, lettering, export, the orchestrator and the command line."""

import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from adapters.mock import MemoryStorage, MockFaces, MockImage, MockLikeness, MockLLM
from adapters.mock.image import to_png
from app import cli
from core.domain import Attempt, Box, Bubble, Chapter, Page, Panel, Series, Stage
from core.pipeline.designer import Bible
from core.pipeline.layouts import LAYOUTS, choose_layout
from core.pipeline.letterer import page_art
from core.pipeline.orchestrator import Tools, WaitingForApproval, approve, redo, run
from core.ports import ImagePort, PortError
from render.crop import without_strips
from render.geometry import AREA_HEIGHT, AREA_WIDTH, MARGIN, PAGE_SIZE, Rect, bounds, page_shapes, place
from render.lettering import SPEECH_FONT, font, inside, oval_around, printable, tail_tip, wrap
from render.page import PageRenderer, who_is_where
from tests.samples import ANSWERS, STORY, new_series
from tests.test_consistency import AYA, look


def blank_page(layout):
    return Page(number=1, layout=layout, panels=[Panel(number=n + 1) for n in range(LAYOUTS[layout].count)])


# -------------------------------------------------------------------- geometry
@pytest.mark.parametrize("layout", LAYOUTS)
def test_panels_stay_on_the_page_and_never_overlap(layout):
    from PIL import ImageDraw

    total = np.zeros((PAGE_SIZE[1], PAGE_SIZE[0]), int)
    for corners in page_shapes(blank_page(layout)).values():
        box = bounds(corners)
        assert box.x >= MARGIN - 1 and box.right <= MARGIN + AREA_WIDTH + 1
        assert box.y >= MARGIN - 1 and box.bottom <= MARGIN + AREA_HEIGHT + 1
        one = Image.new("1", PAGE_SIZE)
        ImageDraw.Draw(one).polygon(corners, fill=1)
        total += np.asarray(one, int)
    assert total.max() == 1
    assert (total == 1).sum() > 0.93 * AREA_WIDTH * AREA_HEIGHT


def test_first_panel_is_top_right():
    first, second = list(page_shapes(blank_page("zigzag")).values())[:2]
    assert bounds(first).center[0] > bounds(second).center[0]


def test_cropping_keeps_the_face_in_the_panel():
    frame, face = Rect(0, 0, 300, 900), Box(x=0.8, y=0.3, w=0.1, h=0.2)
    seen = place((1000, 1000), frame, [face]).to_page(face, (1000, 1000))
    assert seen.x >= 0 and seen.right <= 300
    unseen = place((1000, 1000), frame, []).to_page(face, (1000, 1000))
    assert unseen.x > 300                       # without the face it would have been cut off


# ------------------------------------------------------------------- lettering
def test_wrapping_keeps_every_word_and_the_oval_holds_every_line():
    text, face = "I CAN EXPLAIN EVERYTHING, AYA. PLEASE.", font(SPEECH_FONT, 32)
    for count in range(1, 6):
        lines = wrap(text, face, count)
        assert " ".join(lines) == text and len(lines) <= count
        wide, high = oval_around(lines, face)
        for i, line in enumerate(lines):
            y = (abs(i - (len(lines) - 1) / 2) + 0.5) * face.size
            assert (face.getlength(line) / wide) ** 2 + (2 * y / high) ** 2 <= 1


def test_fonts_replace_or_drop_what_they_cannot_draw():
    assert printable("Wait… “no”—日 go", SPEECH_FONT) == 'Wait... "no"-- go'


def lettered(bubbles, faces, characters=("Aya",), layout="two_tier"):
    page = blank_page(layout)
    page.panels[0].bubbles, page.panels[0].characters = bubbles, list(characters)
    art = {p.number: to_png(Image.new("L", (1216, 832), 200)) for p in page.panels}
    found = {p.number: (faces if p.number == 1 else []) for p in page.panels}
    renderer = PageRenderer()
    notes = renderer.place_bubbles(page, art, found)
    return page, notes, renderer.page(page, art, found, "Title")


FACE = Box(x=0.35, y=0.25, w=0.3, h=0.45)


def test_bubbles_avoid_the_face_each_other_and_the_border():
    bubbles = [Bubble(kind="caption", text="Three days later."),
               Bubble(kind="shout", text="What was in that box?!", speaker="Aya"),
               Bubble(kind="speech", text="Tell me the truth, Kenji.", speaker="Aya"),
               Bubble(kind="sfx", text="Clank")]
    page, notes, _ = lettered(bubbles, [FACE])
    assert notes == []
    corners = page_shapes(page)[1]
    frame = bounds(corners)
    boxes = [Rect(frame.x + b.box.x * frame.w, frame.y + b.box.y * frame.h, b.box.w * frame.w, b.box.h * frame.h)
             for b in page.panels[0].bubbles]
    assert all(inside(corners, box.grow(-3)) for box in boxes)
    assert all(a.shared(b) == 0 for i, a in enumerate(boxes) for b in boxes[:i])
    caption, shout, speech, sfx = page.panels[0].bubbles
    assert shout.tail and speech.tail and not caption.tail and not sfx.tail
    assert sfx.angle != 0 and sfx.font_size > shout.font_size >= speech.font_size


def test_the_first_speaker_is_read_first():
    """Right to left: the second bubble may not be right of and above the first."""
    page, _, _ = lettered([Bubble(kind="speech", text="Who are you?", speaker="Aya"),
                           Bubble(kind="speech", text="A courier.", speaker="Aya")], [FACE])
    first, second = (b.box for b in page.panels[0].bubbles)
    assert second.cy > first.cy or second.cx < first.cx


def test_text_that_does_not_fit_is_reported():
    _, notes, _ = lettered([Bubble(kind="speech", text="word " * 400, speaker="Aya")], [])
    assert len(notes) == 1 and "no room" in notes[0]


def test_the_tail_stops_before_the_face():
    face = Rect(400, 400, 200, 200)
    x, y = tail_tip(Rect(0, 0, 200, 100), face)
    assert not (face.x + 25 < x < face.right and face.y + 25 < y < face.bottom)


def test_two_speakers_keep_their_own_faces():
    left, right = Rect(0, 0, 50, 50), Rect(500, 0, 60, 60)
    panel = Panel(number=1, characters=["Aya", "Kenji"])
    assert who_is_where(panel, [right, left]) == {"Aya": left, "Kenji": right}
    assert who_is_where(panel, [right]) == {}     # unknown who it is: no tail


def test_page_has_ink_paper_and_the_right_size():
    _, _, png = lettered([Bubble(kind="speech", text="Hello there.", speaker="Aya")], [FACE])
    image = Image.open(io.BytesIO(png))
    assert image.size == PAGE_SIZE and image.getextrema() == (0, 255)


# ---------------------------------------------------------------------- export
def test_export_makes_a_pdf_and_a_right_to_left_cbz():
    pages = [to_png(Image.new("L", PAGE_SIZE, shade)) for shade in (10, 240)]
    files = PageRenderer().export(Chapter(title="Key & <City>", story="x"), pages)
    assert files["pdf"].startswith(b"%PDF") and files["pdf"].count(b"/Type /Page\n") == 2
    with zipfile.ZipFile(io.BytesIO(files["cbz"])) as archive:
        assert archive.namelist() == ["page_001.png", "page_002.png", "ComicInfo.xml"]
        info = archive.read("ComicInfo.xml").decode()
    assert "<Manga>YesAndRightToLeft</Manga>" in info and "Key &amp; &lt;City&gt;" in info


# ---------------------------------------------------------------- orchestrator
def tools(images=None, storage=None):
    llm = MockLLM({**ANSWERS, Bible: dict(characters=[AYA, look("Kenji")])})
    return Tools(llm, images or MockImage(), storage or MemoryStorage(), MockLikeness(), MockFaces(), PageRenderer())


def test_a_whole_run_ends_with_a_pdf():
    kit = tools()
    series = run(new_series(), kit, auto_approve=True)
    assert series.done == list(Stage) and set(series.chapter.exports) == {"pdf", "cbz"}
    assert kit.storage.read(series.id, series.chapter.exports["pdf"]).startswith(b"%PDF")
    assert kit.storage.load(series.id) == series
    assert kit.llm.released == 1 and kit.images.released == 1        # each gave the GPU back once


def test_the_run_waits_for_approval_and_then_goes_on():
    kit = tools()
    series = new_series()
    with pytest.raises(WaitingForApproval) as gate:
        run(series, kit)
    assert gate.value.names == ["Aya", "Kenji"] and series.done[-1] == Stage.sheets
    with pytest.raises(ValueError, match="Unknown"):
        approve(series, ["Bob"])
    approve(series, ["aya"])
    with pytest.raises(WaitingForApproval):
        run(series, kit)
    approve(series)
    assert run(series, kit).done == list(Stage)


class Crashing(MockImage, ImagePort):
    """Loses power after some pictures."""

    def __init__(self, after):
        super().__init__()
        self.after = after

    def generate(self, request):
        if len(self.requests) == self.after:
            raise PortError("power cut")
        return super().generate(request)


def test_a_crash_loses_only_the_picture_in_progress():
    complete = tools()
    run(new_series(), complete, auto_approve=True)
    total, crash_at = len(complete.images.requests), len(complete.images.requests) - 3

    storage = MemoryStorage()
    with pytest.raises(PortError):
        run(new_series(), tools(Crashing(crash_at), storage), auto_approve=True)
    saved = storage.load("test")                     # only what was on disk survives
    assert saved.done[-1] == Stage.approve
    second = tools(storage=storage)
    run(saved, second, auto_approve=True)
    assert saved.done == list(Stage) and second.llm.prompts == []
    assert len(second.images.requests) == 4 < total  # the unfinished panel from its draft on, and the last one


def test_redo_draws_again_but_keeps_the_old_attempts():
    kit = tools()
    series = run(new_series(), kit, auto_approve=True)
    redo(series, Stage.draw)
    run(series, kit, auto_approve=True)
    attempts = series.chapter.pages[0].panels[0].attempts
    assert [a.number for a in attempts] == [1, 2] and attempts[0].seed != attempts[1].seed


# ---------------------------------------------------------------- command line
@pytest.fixture
def story(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "machine_warnings", lambda: [])
    path = tmp_path / "My Story.txt"
    path.write_text(STORY, encoding="utf-8")
    return path


def command(kit, *args):
    return cli.execute(cli.parser().parse_args([str(a) for a in args]), kit)


def test_run_command(story, capsys):
    kit = tools()
    assert command(kit, "run", story) == 0
    out = capsys.readouterr().out
    assert "PDF: my_story/chapter_1.pdf" in out and "CBZ:" in out
    command(kit, "run", story)                       # finished: the next run is a new project
    assert sorted(kit.storage.list()) == ["my_story", "my_story_2"]


def test_review_then_new_sheet_then_approve(story, capsys):
    kit = tools()
    command(kit, "run", story, "--review")
    assert "manga approve my_story" in capsys.readouterr().out
    command(kit, "redo-sheet", "my_story", "Kenji")
    assert kit.storage.load("my_story").character("Kenji").sheets.version == 2
    command(kit, "approve", "my_story")
    assert Stage.export in kit.storage.load("my_story").done


def test_an_unfinished_story_continues(story):
    storage = MemoryStorage()
    with pytest.raises(PortError):
        command(tools(Crashing(25), storage), "run", story)
    command(tools(storage=storage), "run", story)
    assert storage.list() == ["my_story"] and isinstance(storage.load("my_story"), Series)


# -------------------------------------------------- rules found by looking at pages
def test_eyes_and_mouth_stay_free_even_in_a_small_panel():
    """The first real page had a shout over Aya's eye."""
    page = blank_page("impact")
    panel = page.panels[0]
    panel.characters = ["Aya"]
    panel.bubbles = [Bubble(kind="caption", text="Her voice cracked with rage. The world was falling apart."),
                     Bubble(kind="shout", text="What was in that box?", speaker="Aya")]
    art = {p.number: to_png(Image.new("L", (1088, 960), 200)) for p in page.panels}
    big_face = Box(x=0.2, y=0.32, w=0.6, h=0.6)
    notes = PageRenderer().place_bubbles(page, art, {1: [big_face], 2: [], 3: [], 4: []})
    assert notes == [] and all(b.box for b in panel.bubbles)


def test_a_close_up_with_much_text_prefers_a_big_slot():
    talk = [Bubble(kind="speech", text="word " * 12, speaker="Aya")] * 2
    quiet = [Panel(number=n + 1, characters=["Aya"]) for n in range(4)]
    loud = [quiet[0].model_copy(update=dict(shot="close_up", bubbles=talk, intensity=5)), *quiet[1:]]
    assert choose_layout(loud) == "strike"


def test_white_strips_at_the_edge_are_cropped_away():
    art = np.full((700, 1000), 90, np.uint8)
    assert without_strips(Image.fromarray(art)).h == 1
    art[:20] = 255                                    # the model copied a page margin
    usable = without_strips(Image.fromarray(art))
    assert 0.03 < usable.y < 0.05 and usable.x == 0 and usable.y2 == pytest.approx(1)
    placement = place((1000, 700), Rect(0, 0, 500, 350), [], usable)
    assert placement.top <= -20 * placement.scale


def test_a_close_up_without_a_detected_face_still_protects_the_middle():
    class Blind(MockFaces):
        def faces(self, png):
            return []

    storage, page = MemoryStorage(), blank_page("two_tier")
    for panel, characters, shot in zip(page.panels, (["Aya"], []), ("close_up", "wide"), strict=True):
        panel.characters, panel.shot = characters, shot
        panel.attempts, panel.chosen = [Attempt(number=1, seed=1, final="x.png")], 1
    storage.write("test", "x.png", b"")
    _, faces = page_art(storage, Series(id="test"), page, Blind())
    assert len(faces[1]) == 1 and faces[2] == []
