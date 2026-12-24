"""Stage 2: prompts, generation paths, ComfyUI workflows, the artist and the ink look."""

import io
import json

import httpx
import numpy as np
import pytest
from PIL import Image

from adapters.image import workflow as wf
from adapters.image.comfyui import ComfyUI, region_mask
from adapters.mock import MemoryStorage, MockImage
from adapters.mock.image import to_png
from core.domain import Box, Character, Panel, ReferenceSheets, Series, ShotType
from core.pipeline.artist import draw_panel, image_size
from core.pipeline.paths import choose_path, plan_request
from core.ports import ImageRequest, PortError, Reference, Region, Start
from render.ink import screentone

SHEETS = ReferenceSheets(front="front.png", portrait="portrait.png", expressions={"angry": "angry.png"})
AYA = Character(name="Aya", sex="female", species="human", hair_tone="white", hair_shape="long hair",
                outfit="cargo pants", accessory="goggles on head", sheets=SHEETS)
KENJI = Character(name="Kenji", sex="male", species="human", hair_shape="short hair", accessory="chain necklace",
                  sheets=SHEETS)
MOCHI = Character(name="Mochi", sex="none", species="cat", hair_tone="grey", sheets=SHEETS)


def plan(shot, *characters, **extra):
    panel = Panel(number=1, shot=shot, characters=[c.name for c in characters], **extra)
    path = choose_path(panel, list(characters))
    return path, *plan_request(path, panel, list(characters), lambda name: name.encode())


# ----------------------------------------------------------- prompts and paths
@pytest.mark.parametrize("shot", list(ShotType))
def test_every_prompt_forbids_text_and_frames(shot):
    _, prompt, negative, _ = plan(shot, *([] if shot == ShotType.establishing else [AYA]))
    assert "speech bubble" in negative and "multiple panels" in negative and "nsfw" in negative
    assert "monochrome" in prompt


def test_people_and_animals_are_named_by_kind():
    assert plan(ShotType.medium, KENJI)[1].startswith("1boy")
    assert plan(ShotType.medium, AYA)[1].startswith("1girl")
    cat = plan(ShotType.medium, MOCHI)[1]
    assert cat.startswith("no humans") and "cat" in cat and "1girl" not in cat


def test_background_path_uses_no_people_and_no_references():
    path, prompt, negative, references = plan(ShotType.establishing, background_tags=["glowing river"])
    assert path.name == "background" and references == []
    assert prompt.startswith("no humans, scenery") and "1girl" in negative


def test_far_shots_use_weak_references_and_full_body_tags():
    far, prompt, negative, (reference,) = plan(ShotType.wide, KENJI, emotion="angry")
    near, close_prompt, _, (portrait,) = plan(ShotType.close_up, KENJI, emotion="angry")
    assert far.name == "figure" and "full body" in prompt and "headless" in negative
    assert "clenched teeth" not in prompt and "clenched teeth" in close_prompt
    assert reference.weight < 0.4 < portrait.weight
    assert reference.image == b"front.png" and portrait.image == b"angry.png"
    assert plan(ShotType.close_up, KENJI, emotion="happy")[3][0].image == b"portrait.png"


def test_close_ups_do_not_ask_for_clothes_below_the_frame():
    assert "cargo pants" not in plan(ShotType.close_up, AYA)[1]
    assert "cargo pants" in plan(ShotType.wide, AYA)[1]


def test_two_people_are_drafted_without_references():
    path, prompt, _, references = plan(ShotType.medium, AYA, KENJI)
    assert path.name == "duo" and prompt.startswith("1boy, 1girl") and references == []
    assert prompt.index("chain necklace") < prompt.index("white hair")       # looks in the order of the count tags


def test_characters_are_never_drawn_as_silhouettes():
    prompt = plan(ShotType.wide, AYA, action_tags=["standing", "silhouette"])[1]
    assert "standing" in prompt and "silhouette" not in prompt


def test_references_start_after_the_composition_is_set():
    for shot in (ShotType.wide, ShotType.medium, ShotType.close_up):
        assert plan(shot, KENJI)[3][0].begin > 0


# ------------------------------------------------------------------- workflows
def fake_comfy(seen: list, status="success", failures=0):
    state = {"runs": 0}
    png = to_png(Image.new("RGB", (64, 64), "white"))

    def handle(request: httpx.Request):
        path = request.url.path
        if path == "/upload/image":
            return httpx.Response(200, json={"name": f"up{len(request.content)}.png"})
        if path == "/prompt":
            seen.append(json.loads(request.content)["prompt"])
            state["runs"] += 1
            return httpx.Response(200, json={"prompt_id": "1"})
        if path == "/history/1":
            bad = status == "error" or state["runs"] <= failures
            return httpx.Response(200, json={"1": {
                "status": {"status_str": "error" if bad else "success", "messages": ["CUDA out of memory"]},
                "outputs": {"9": {"images": [{"filename": "a", "subfolder": "", "type": "output"}]}}}})
        return httpx.Response(200, content=png if path == "/view" else b"{}")

    return ComfyUI("http://comfy", "model", client=httpx.Client(transport=httpx.MockTransport(handle)), poll=0)


PNG = to_png(Image.new("RGB", (64, 64), "white"))


def test_full_workflow_has_no_loose_ends():
    seen = []
    halves = [Reference(PNG, 0.5, Region(0, 0.5), "1girl"), Reference(PNG, 0.5, Region(0.5, 1), "1boy")]
    fake_comfy(seen).generate(ImageRequest("p", "n", 128, 128, 5, references=halves, start=Start(PNG, 0.5)))
    flow = seen[0]
    assert wf.broken_links(flow) == [] and "{{" not in json.dumps(flow)
    kinds = [node["class_type"] for node in flow.values()]
    assert kinds.count("IPAdapterAdvanced") == 2 and kinds.count("ConditioningSetMask") == 2
    assert flow[wf.SAMPLER]["inputs"]["denoise"] == 0.5 and flow[wf.SAMPLER]["inputs"]["seed"] == 5


def test_plain_workflow_loads_no_ip_adapter():
    seen = []
    fake_comfy(seen).generate(ImageRequest("p", "n", 128, 128, 5))
    assert not any("IPAdapter" in node["class_type"] for node in seen[0].values())


def test_out_of_memory_is_retried_once():
    seen = []
    assert fake_comfy(seen, failures=1).generate(ImageRequest("p", "n", 128, 128, 5)).notes
    with pytest.raises(PortError, match="memory"):
        fake_comfy([], status="error").generate(ImageRequest("p", "n", 128, 128, 5))


def test_region_mask():
    mask = np.asarray(Image.open(io.BytesIO(region_mask(512, 256, Region(0, 0.5)))).convert("L"))
    assert mask[:, 20].min() > 250 and mask[:, -20].max() < 5


# ---------------------------------------------------------------------- artist
@pytest.mark.parametrize("aspect", [0.2, 0.7, 1.0, 1.9, 5.0])
def test_image_sizes_suit_the_model(aspect):
    width, height = image_size(aspect)
    assert width % 64 == height % 64 == 0
    assert 0.85 < width * height / 1024**2 < 1.15


def test_the_artist_keeps_every_step():
    storage, images = MemoryStorage(), MockImage()
    for name in ("front.png", "portrait.png"):
        storage.write("s", name, PNG)
    series = Series(id="s", seed=3, characters=[AYA])
    panel = Panel(number=1, shot=ShotType.close_up, characters=["Aya"])
    first = draw_panel(images, storage, series, 1, "two_tier", panel)
    second = draw_panel(images, storage, series, 1, "two_tier", panel)
    assert first.seed != second.seed and panel.best == second and len(panel.attempts) == 2
    for name in (first.draft, first.lineart, first.final, second.final):
        assert storage.read("s", name).startswith(b"\x89PNG")
    draft, final = images.requests[:2]
    assert draft.start is None and final.start.image == storage.read("s", first.draft)
    assert draft.width < final.width


# ------------------------------------------------------------------------- ink
def share_of_paper(value: int, faces=()) -> float:
    art = Image.new("L", (300, 300), value)
    art.paste(255, (0, 0, 30, 300))                       # some real white, as every drawing has
    return np.asarray(screentone(art, faces))[20:-20, 60:-20].mean() / 255


def test_screentone_keeps_black_and_white_and_dots_grey():
    assert share_of_paper(20) == 0
    assert share_of_paper(250) > 0.99
    assert 0.35 < share_of_paper(145) < 0.65
    assert share_of_paper(100) < share_of_paper(145) < share_of_paper(190)


def test_grey_skin_becomes_paper_but_dark_skin_keeps_its_tone():
    face = [Box(x=0.2, y=0.1, w=0.7, h=0.8)]
    assert share_of_paper(150, face) > 0.98
    assert share_of_paper(105, face) < 0.6
