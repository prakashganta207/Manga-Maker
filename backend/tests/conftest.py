"""Shared test setup: everything runs in MOCK mode, outputs go to a temp folder."""

import os

# Remember the real choices (the opt-in integration test uses them), then force mock mode.
# This runs before app.config is imported, so a developer's real .env can't leak into tests.
ORIGINAL_PROVIDERS = {k: os.environ.get(k, "auto") for k in ("LLM_PROVIDER", "IMAGE_PROVIDER")}
os.environ["LLM_PROVIDER"] = "mock"
os.environ["IMAGE_PROVIDER"] = "mock"
# The YOLO face detector downloads a model on first use; tests stay offline with the cascade
# (one opt-in test checks YOLO when the model is already cached).
os.environ["FACE_DETECTOR"] = "cascade"

import pytest  # noqa: E402

from app.config import Settings  # noqa: E402

SAMPLE_STORY = (
    'Mira climbed the stairs to the school rooftop. The wind tugged at her scarf. '
    'Below, the city lights flickered on one by one. '
    'Kaito was already there, leaning on the fence. "You came," Kaito said quietly. '
    '"I promised," Mira answered with a small smile. '
    'Suddenly a strange glow rose from the river. They ran to the edge and stared. '
    '"What is that?" Mira whispered.'
)


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = Settings.from_env()
    s.llm_provider = "mock"
    s.image_provider = "mock"
    s.output_dir = tmp_path / "output"
    s.image_base_size = 512  # small mock images keep the tests fast
    s.consistency_scorer = "simple"  # no CLIP download/load in unit tests
    return s


@pytest.fixture
def story() -> str:
    return SAMPLE_STORY
