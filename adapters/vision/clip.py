"""Likeness score with CLIP on the CPU, so it never competes with the image model for GPU memory.

CLIP turns a picture into 512 numbers (an "embedding"). Pictures that look alike get numbers that point in
the same direction, and the cosine of the angle between them is the score: 1.0 = the same.
"""

from __future__ import annotations

import hashlib
import io
import os

from PIL import Image

from core.ports import Likeness

MODEL = "openai/clip-vit-base-patch32"


class ClipLikeness(Likeness):
    def __init__(self, cache: str = ""):
        self._cache_folder, self._loaded = cache, None
        self._known: dict[str, object] = {}

    def _load(self):
        if self._loaded is None:
            if self._cache_folder:
                os.environ.setdefault("HF_HOME", self._cache_folder)
            import torch
            from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection, logging

            logging.set_verbosity_error()
            try:
                parts = [c.from_pretrained(MODEL, local_files_only=True)
                         for c in (CLIPVisionModelWithProjection, CLIPImageProcessor)]
            except OSError:                       # first use on a new machine: download about 600 MB
                parts = [c.from_pretrained(MODEL) for c in (CLIPVisionModelWithProjection, CLIPImageProcessor)]
            self._loaded = (parts[0].eval(), parts[1], torch)
        return self._loaded

    def _embed(self, png: bytes):
        key = hashlib.sha256(png).hexdigest()
        if key not in self._known:
            model, processor, torch = self._load()
            image = Image.open(io.BytesIO(png)).convert("RGB")
            with torch.no_grad():
                vector = model(**processor(images=image, return_tensors="pt")).image_embeds[0]
            self._known[key] = vector / vector.norm()
        return self._known[key]

    def score(self, png: bytes, references: list[bytes]) -> float:
        """The best match counts: a side view should look like one of the references, not like all."""
        panel = self._embed(png)
        return max((float(panel @ self._embed(r)) for r in references), default=0.0)
