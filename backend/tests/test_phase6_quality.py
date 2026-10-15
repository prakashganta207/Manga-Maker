"""Phase 6 M2: fixes for problems seen on real pages (drawn text, cut-off narration, bubbles crossing
borders, look-alike characters)."""

from PIL import Image, ImageDraw

from app.agents.contrast import contrast_problems, enforce_contrast, shared_features
from app.agents.letterer import art_dividers, letter_page, split_text
from app.agents.prompt_builder import NEGATIVE_PROMPT
from app.agents.redraw import flag_drawn_borders, text_cleanup_target, text_mask
from app.agents.runner import run_agent
from app.agents.schemas import EditorReview, PlannedPage, Region, VisualTags
from app.agents.sheets import SHEET_NEGATIVE
from app.agents.state import Bubble, PageLettering
from app.geometry import Rect
from app.pipeline.bubbles import render_lettering
from app.providers.base import LLMResponse
from app.providers.mock_llm import MockLLMProvider


# ----------------------------------------------------------------------------- 1. drawn text
def test_negative_prompt_blocks_text_bubbles_and_drawn_panels_but_sheets_may_show_views():
    for tag in ("japanese text", "speech bubble", "signature", "watermark", "logo", "multiple panels"):
        assert tag in NEGATIVE_PROMPT
    assert "multiple views" not in SHEET_NEGATIVE      # a turnaround sheet IS multiple views
    assert "japanese text" in SHEET_NEGATIVE


def _review(**over):
    scores = {k: 4 for k in ("script_action", "characters", "people_count", "character_likeness", "shot_angle",
                             "emotion", "anatomy", "manga_style", "no_text", "bubble_space")}
    scores.update(over.pop("scores", {}))
    data = {"scores": scores, "verdict": "pass", "problems": [], "fix": {}, "reasoning": "ok", **over}
    return EditorReview.model_validate(data)


def test_old_reviews_without_no_text_still_load():
    data = _review().model_dump()
    del data["scores"]["no_text"]
    assert EditorReview.model_validate(data).scores.no_text == 5


def test_text_only_problem_is_inpainted_other_problems_redraw():
    text = _review(scores={"no_text": 1}, verdict="fail", problems=["garbled text top right"],
                   fix={"negative_add": ["text"], "text_regions": [{"x": 0.7, "y": 0.0, "w": 0.5, "h": 0.2}]})
    assert text.fix.text_regions[0].w == 0.3 or abs(text.fix.text_regions[0].w - 0.3) < 1e-9   # clipped to the image
    assert text_cleanup_target(text, 2) == text.fix.text_regions
    both = text.model_copy(update={"scores": text.scores.model_copy(update={"anatomy": 1})})
    assert text_cleanup_target(both, 2) == []                     # a bad hand too -> full redraw instead
    mask = text_mask((100, 50), [Region(x=0.5, y=0.5, w=0.2, h=0.2)])
    assert mask.getpixel((60, 30)) == 255 and mask.getpixel((10, 10)) == 0


def split_screen(size=(800, 600)) -> Image.Image:
    """A fake model drawing that is really two panels side by side (like the real problem page)."""
    img = Image.new("L", size, 235)
    d = ImageDraw.Draw(img)
    for x in range(60, 760, 37):
        d.line((x, 40, x + 20, 560), fill=120, width=2)          # hatching, not a border
    d.rectangle((394, 0, 400, 599), fill=0)                       # the drawn border
    d.rectangle((420, 0, 426, 599), fill=0)
    return img


def test_drawn_panel_borders_are_found_and_fail_the_panel():
    walls = art_dividers(split_screen(), Rect(0, 0, 800, 600))
    assert walls and all(390 <= w.x + w.w / 2 <= 430 for w in walls)
    assert art_dividers(Image.new("L", (800, 600), 230), Rect(0, 0, 800, 600)) == []
    flagged = flag_drawn_borders(_review(), len(walls))
    assert flagged.verdict == "fail" and flagged.scores.no_text <= 2 and flagged.fix.new_seed
    assert "multiple panels" in flagged.fix.negative_add


def test_bubbles_stay_off_borders_drawn_in_the_art():
    page = PlannedPage.model_validate({"page_number": 1, "panels": [{
        "panel_number": 1, "beat": 1, "purpose": "p", "size": "large", "characters": [], "action": "a",
        "setting": "s", "emotion": "tense",
        "dialogue": [{"speaker": "Narrator", "text": "You don't know what's inside this box, do you?"}]}]})
    slot = Rect(0, 0, 800, 600)
    lettering, notes = letter_page(page, [slot], [slot], {1: split_screen()}, {1: "wide"})
    walls = art_dividers(split_screen(), slot)
    for b in lettering.bubbles:
        box = Rect(round(b.x * 800), round(b.y * 600), round(b.w * 800), round(b.h * 600))
        assert not any(box.intersects(w) for w in walls)
    assert any("border" in n for n in notes)


# ----------------------------------------------------------------------------- 2. never cut text
def test_long_text_is_split_into_boxes_never_cut():
    text = ("The alarm screamed across the night market. Kenji vaulted onto the rooftops with the box. "
            "Drones swept the alley below, their searchlights slicing through the steam.")
    parts = split_text(text, 20)
    assert len(parts) >= 2 and all(len(p.split()) <= 20 for p in parts)
    assert " ".join(parts).split() == text.split()                 # every word kept, in order
    assert split_text("Short one.", 20) == ["Short one."]
    long_sentence = " ".join(f"w{i}" for i in range(45))
    assert " ".join(split_text(long_sentence, 20)).split() == long_sentence.split()


def test_letterer_splits_long_narration_and_only_first_box_has_a_tail():
    words = " ".join(["word"] * 30) + "."
    page = PlannedPage.model_validate({"page_number": 1, "panels": [{
        "panel_number": 1, "beat": 1, "purpose": "p", "size": "large", "characters": ["Aya"], "action": "a",
        "setting": "s", "emotion": "calm", "narration": words,
        "dialogue": [{"speaker": "Aya", "text": " ".join(["talk"] * 25)}]}]})
    slot = Rect(0, 0, 1000, 800)
    lettering, _ = letter_page(page, [slot], [slot], {}, {1: "medium"})
    narration = [b for b in lettering.bubbles if b.kind == "narration"]
    speech = [b for b in lettering.bubbles if b.kind in ("speech", "shout")]
    assert len(narration) == 2 and len(speech) == 2
    assert speech[0].tail is not None and speech[1].tail is None
    assert " ".join(b.text for b in narration).split() == words.split()


def test_renderer_grows_a_too_small_box_instead_of_overflowing():
    canvas = Image.new("L", (600, 400), 255)
    panel = Rect(50, 50, 500, 300)
    text = "This caption is far too long for the tiny box someone dragged in the editor, but every word must show."
    tiny = Bubble(id="b1", panel=1, kind="narration", text=text, x=0.1, y=0.1, w=0.12, h=0.06, font_size=26)
    drawn = render_lettering(canvas, PageLettering(page=1, bubbles=[tiny]), {1: panel})
    box = drawn[0].box
    assert box.w > 0.12 * 500 and panel.contains(box)
    assert " ".join(drawn[0].lines).split() == text.split()        # nothing dropped


# ----------------------------------------------------------------------------- 3. no crossing borders
def _ink_outside(canvas: Image.Image, panel: Rect) -> int:
    inside = canvas.copy()
    ImageDraw.Draw(inside).rectangle((panel.x, panel.y, panel.right - 1, panel.bottom - 1), fill=255)
    return sum(inside.histogram()[:128])


def test_no_ink_outside_the_panel_unless_the_bubble_breaks_it():
    panel = Rect(100, 100, 300, 200)
    sfx = Bubble(id="s", panel=1, kind="sfx", text="KABOOOOOM", x=0.0, y=0.6, w=1.0, h=0.4, font_size=90)
    shout = Bubble(id="b", panel=1, kind="shout", text="GIVE IT BACK!", x=0.0, y=0.0, w=1.0, h=0.5, font_size=40,
                   tail=(0.9, 0.95))
    canvas = Image.new("L", (500, 400), 255)
    render_lettering(canvas, PageLettering(page=1, bubbles=[sfx, shout]), {1: panel})
    assert _ink_outside(canvas, panel) == 0

    breaking = Bubble(id="x", panel=1, kind="shout", text="WAIT!", x=-0.1, y=-0.1, w=0.5, h=0.4, breaks_panel=True)
    assert breaking.x < 0                                          # allowed to stick out
    canvas = Image.new("L", (500, 400), 255)
    render_lettering(canvas, PageLettering(page=1, bubbles=[breaking]), {1: panel})
    assert _ink_outside(canvas, panel) > 0
    normal = Bubble(id="y", panel=1, kind="shout", text="WAIT!", x=-0.1, y=-0.1, w=0.5, h=0.4)
    assert normal.x == 0 and normal.y == 0                         # pushed back inside


# ----------------------------------------------------------------------------- 4. contrasting characters
def tags(hair, outfit, accessory="none"):
    return VisualTags(hair=hair, eyes="eyes", outfit=outfit, accessories=accessory)


def test_contrast_check_finds_look_alikes():
    kenji = tags("short spiky black hair", "black jacket", "silver wristband")
    ren = tags("short messy dark hair", "leather jacket", "silver wristband")
    aya = tags("long white ponytail", "school uniform", "red scarf")
    assert shared_features(kenji, aya) == []
    shared = shared_features(kenji, ren)
    assert len(shared) == 3 and shared[0].startswith("hair")
    assert contrast_problems([("Kenji", kenji), ("Aya", aya)]) == []
    assert "contrasting silhouette" in contrast_problems([("Kenji", kenji), ("Ren", ren)])[0]


def test_enforce_contrast_recolours_the_later_character():
    kenji, ren = tags("short spiky black hair", "jacket"), tags("short messy dark hair", "coat")
    notes = enforce_contrast([("Kenji", kenji), ("Ren", ren)])
    assert notes and "dark" not in ren.hair and kenji.hair == "short spiky black hair"
    assert contrast_problems([("Kenji", kenji), ("Ren", ren)]) == []


def test_soft_check_retries_then_accepts_with_a_warning():
    calls = []

    class Fixed(MockLLMProvider):
        def generate_json(self, **kw):
            calls.append(kw["user"])
            return LLMResponse({"characters": [{"name": "A", "role": "r", "age_range": "teen", "body_type": "slim",
                                                "description": "d", "personality": "p",
                                                "visual_tags": {"hair": "h", "eyes": "e", "outfit": "o"}}]})

    from app.agents.schemas import CharacterBibleDraft
    result, step = run_agent(agent="t", label="t", llm=Fixed(), system="s", user="u", output_model=CharacterBibleDraft,
                             task="t", context={}, soft_check=lambda r: ["make them look different"])
    assert len(calls) == 3 and "make them look different" in calls[1]
    assert step.status == "ok" and any("warning" in n for n in step.notes)


# ----------------------------------------------------------------------------- real-run findings
def test_reworded_settings_are_the_same_place():
    from app.agents.director import same_setting
    real = ["night market rooftops, drones scanning below", "rooftop edge, steam rising from alley below",
            "edge of rooftop, river below", "riverbank, cityscape darkened by the explosion"]
    assert [same_setting(a, b) for a, b in zip([None] + real, real)] == [False, True, True, False]


def test_held_props_are_not_permanent_tags():
    from app.agents.character_designer import drop_props
    from app.agents.schemas import CharacterDesign
    design = CharacterDesign(name="Kenji", role="r", age_range="teen", body_type="slim", description="d",
                             personality="p", visual_tags=VisualTags(
                                 hair="short spiky jet-black hair", eyes="narrow eyes", outfit="vest",
                                 accessories="faded bandana", distinguishing_marks="silver box clutched to chest"))
    notes = drop_props(design)
    assert design.visual_tags.distinguishing_marks == "none" and design.visual_tags.accessories == "faded bandana"
    assert notes


def test_tail_through_another_box_is_shortened_or_dropped():
    from app.agents.letterer import clear_tails
    inner = Rect(0, 0, 1000, 1000)
    caption = Bubble(id="n", panel=1, kind="narration", text="c", x=0.1, y=0.5, w=0.3, h=0.1)
    speech = Bubble(id="s", panel=1, kind="speech", text="I set it free", x=0.1, y=0.7, w=0.3, h=0.1,
                    tail=(0.25, 0.4))                    # straight up through the caption
    notes = clear_tails([caption, speech], inner)
    assert notes and (speech.tail is None or speech.tail[1] > 0.6)


def test_repeated_sound_effects_are_trimmed():
    from app.agents.schemas import PagePlan
    from app.agents.writer import trim_sfx
    panel = lambda n, sfx: {"panel_number": n, "beat": 1, "purpose": "p", "size": "medium", "action": "a",
                            "setting": "s", "emotion": "calm", "sfx": sfx}
    plan = PagePlan.model_validate({"pages": [{"page_number": 1, "panels": [
        panel(1, ["HORN"]), panel(2, ["WHOOSH", "CLUNK", "CRACKLE"]), panel(3, ["HORN", "WHOOSH"])]}]})
    assert trim_sfx(plan)
    assert [p.sfx for p in plan.pages[0].panels] == [["HORN"], ["WHOOSH", "CLUNK"], []]


def test_brackets_in_bible_tags_never_reach_the_prompt():
    tags = VisualTags(hair="short fluffy orange fur (not hair)", eyes="round eyes", outfit="collar [red]")
    assert "(" not in tags.as_prompt() and "[" not in tags.as_prompt()
    assert "fur not hair" in tags.as_prompt()


def test_animal_characters_are_drawn_as_animals():
    from app.agents.prompt_builder import count_tags
    from app.agents.state import CharacterEntry
    base = dict(role="r", age_range="a", body_type="b", description="d", personality="p",
                visual_tags=VisualTags(hair="h", eyes="e", outfit="o"))
    cat = CharacterEntry(name="Mochi", sex="unspecified", species="Cat", **base)
    boy = CharacterEntry(name="Riku", sex="male", **base)
    assert cat.figure_tag().startswith("cat, animal") and boy.figure_tag() == "1boy"
    assert count_tags([boy, cat]) == "solo" and count_tags([cat]) == "no humans"
    assert CharacterEntry.model_validate({"name": "x", **base}).species == "human"   # older bibles


def test_over_long_editor_lists_are_trimmed_not_rejected():
    review = _review(verdict="fail", problems=[f"p{i}" for i in range(11)],
                     fix={"prompt_add": [f"t{i}" for i in range(10)],
                          "text_regions": [{"x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1}] * 6})
    assert len(review.problems) == 8 and len(review.fix.prompt_add) == 8 and len(review.fix.text_regions) == 4


def test_narrator_lines_become_captions_and_identified_faces_get_the_tail():
    page = PlannedPage.model_validate({"page_number": 1, "panels": [{
        "panel_number": 1, "beat": 1, "purpose": "p", "size": "large", "characters": ["Kenji", "Aya"],
        "action": "a", "setting": "s", "emotion": "tense",
        "dialogue": [{"speaker": "Narrator", "text": "The alarm screamed across the night market."},
                     {"speaker": "Kenji", "text": "You don't know what's inside!"}]}]})
    slot = Rect(0, 0, 1000, 700)
    art = Image.new("L", (1000, 700), 235)
    from app.vision.faces import Face
    import app.agents.letterer as letterer
    faces = [Face(150, 100, 120, 120), Face(700, 100, 120, 120)]
    original = letterer.panel_faces
    letterer.panel_faces = lambda *a, **k: faces
    try:
        # The model drew Kenji on the RIGHT, against the prompt's order: identification fixes the tail.
        lettering, notes = letter_page(page, [slot], [slot], {1: art}, {1: "medium"},
                                       identify=lambda crops, names: ["Aya", "Kenji"])
    finally:
        letterer.panel_faces = original
    kinds = [b.kind for b in lettering.bubbles]
    assert kinds.count("narration") == 1 and "THE ALARM" not in " ".join(b.text for b in lettering.bubbles)
    speech = next(b for b in lettering.bubbles if b.speaker == "Kenji")
    tip_x = speech.tail[0] * 1000
    assert abs(tip_x - 760) < abs(tip_x - 210)          # nearer Kenji's face (right) than Aya's (left)
    assert any("identified" in n for n in notes)


def test_hidden_speaker_gets_the_side_away_from_the_recognised_face():
    page = PlannedPage.model_validate({"page_number": 1, "panels": [{
        "panel_number": 1, "beat": 1, "purpose": "p", "size": "large", "characters": ["Aya", "Kenji"],
        "action": "a", "setting": "s", "emotion": "tense",
        "dialogue": [{"speaker": "Kenji", "text": "You don't know what's inside!"}]}]})
    slot = Rect(0, 0, 1000, 700)
    from app.vision.faces import Face
    import app.agents.letterer as letterer
    original = letterer.panel_faces
    letterer.panel_faces = lambda *a, **k: [Face(700, 100, 120, 120)]      # only Aya's face (right) is visible
    try:
        lettering, _ = letter_page(page, [slot], [slot], {1: Image.new("L", (1000, 700), 235)}, {1: "medium"},
                                   identify=lambda crops, names: ["Aya"])
    finally:
        letterer.panel_faces = original
    speech = lettering.bubbles[0]
    assert speech.tail is not None and speech.tail[0] < 0.5      # Kenji is on the left, away from Aya
