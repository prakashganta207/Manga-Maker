"""Likeness score with CLIP on the CPU, so it never competes with the image model for GPU memory.

CLIP turns a picture into 512 numbers (an "embedding"). Pictures that look alike get numbers that point in
the same direction, and the cosine of the angle between them is the score: 1.0 = the same.

The model file is the image half of openai/clip-vit-base-patch32 in ONNX format. ONNX Runtime also runs the
face detector, so this project needs no PyTorch.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from core.ports import Likeness, PortError

DOWNLOAD = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model.onnx"
SIDE = 224
# CLIP expects pictures shifted and scaled by the average colours of its training set.
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
SPREAD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def prepare(png: bytes) -> np.ndarray:
    """224 x 224, grey, padded with white. CLIP normally cuts out the middle, which would remove the head
    and feet of a standing figure."""
    image = ImageOps.pad(Image.open(io.BytesIO(png)).convert("L").convert("RGB"), (SIDE, SIDE),
                         Image.Resampling.BICUBIC, color=(255, 255, 255))
    pixels = (np.asarray(image, np.float32) / 255 - MEAN) / SPREAD
    return pixels.transpose(2, 0, 1)[None]


class ClipLikeness(Likeness):
    def __init__(self, model: str):
        self._model, self._session = Path(model), None
        self._known: dict[str, np.ndarray] = {}

    def _embed(self, png: bytes) -> np.ndarray:
        key = hashlib.sha256(png).hexdigest()
        if key not in self._known:
            if self._session is None:
                if not self._model.exists():
                    raise PortError(f"The CLIP model is missing. Download {DOWNLOAD} to {self._model}")
                import onnxruntime

                self._session = onnxruntime.InferenceSession(str(self._model), providers=["CPUExecutionProvider"])
            vector = self._session.run(None, {"pixel_values": prepare(png)})[0][0]
            self._known[key] = vector / np.linalg.norm(vector)
        return self._known[key]

    def score(self, png: bytes, references: list[bytes]) -> float:
        """The best match counts: a side view should look like one of the references, not like all."""
        panel = self._embed(png)
        return max((float(panel @ self._embed(r)) for r in references), default=0.0)
