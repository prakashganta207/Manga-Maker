"""Anime face detection helpers (lbpcascade_animeface + estimated fallback)."""

from pathlib import Path

import pytest
from PIL import Image

from app.vision import faces
from app.vision.faces import Face, crop_around, detect_faces, estimated_faces, reading_order


def test_cascade_is_available_and_blank_image_has_no_faces():
    assert faces.available()            # opencv-python-headless + the bundled cascade file
    assert detect_faces(Image.new("RGB", (512, 512), "white")) == []


def test_reading_order_rows_then_direction():
    a, b, c = Face(300, 10, 100, 100), Face(10, 20, 100, 100), Face(150, 300, 100, 100)
    assert reading_order([c, a, b]) == [b, a, c]
    assert reading_order([c, a, b], rtl=True) == [a, b, c]


def test_estimated_faces_spread_and_scale_with_shot():
    close = estimated_faces(800, 600, 1, "close-up")
    wide = estimated_faces(800, 600, 2, "wide")
    assert len(close) == 1 and close[0].w > wide[0].w and not close[0].detected
    assert wide[0].center[0] < wide[1].center[0]
    assert estimated_faces(800, 600, 0) == []


def test_crop_around_stays_inside_image():
    img = Image.new("RGB", (300, 300), "white")
    crop = crop_around(img, Face(250, 0, 80, 80))
    assert crop.width <= 300 and crop.height <= 300 and crop.width > 0


# ----------------------------------------------------------------------------- Phase 6: YOLO detector
from app.vision import faces as faces_module  # noqa: E402


@pytest.mark.skipif(not faces_module.YOLO_FILE.exists(), reason="YOLO face model not downloaded")
def test_yolo_detector_finds_a_drawn_face(monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("FACE_DETECTOR", "auto")
    faces_module._yolo.cache_clear()
    try:
        sample = Path(__file__).resolve().parents[2] / "samples" / "comfyui_test_panel.png"
        if not sample.exists():
            pytest.skip("no real sample panel")
        found = faces_module.detect_faces(sample)
        assert found and all(f.detected for f in found)
    finally:
        faces_module._yolo.cache_clear()


def test_cascade_is_forced_in_tests():
    assert faces_module.detector_name() in ("cascade", "none")


def test_colour_words_become_grey_tones():
    from app.agents.prompt_builder import greyscale_tags
    assert greyscale_tags("a Red scarf, golden hairpin, redwood desk") == "a dark scarf, light hairpin, redwood desk"
