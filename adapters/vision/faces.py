"""Anime face detector: YOLOv8-small (deepghs/anime_face_detection, face_detect_v1.4_s) on the CPU.

YOLO looks at the whole picture once and proposes thousands of boxes, each with a confidence. We keep the
confident ones and drop boxes that overlap a better one (the same face found twice).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from core.domain import Box
from core.ports import FaceDetector, PortError

SIZE = 640               # the picture size the network was trained on
CONFIDENCE = 0.307       # best balance between missed and false faces, from the model card
UNSURE = 0.12            # second look when nothing was found: very close faces score low


class YoloFaces(FaceDetector):
    def __init__(self, model: str):
        self.model, self._session = model, None

    def _network(self):
        if self._session is None:                # loaded on first use: it takes a second
            import onnxruntime

            if not Path(self.model).exists():
                raise PortError(f"The face detector is missing: {self.model}")
            self._session = onnxruntime.InferenceSession(self.model, providers=["CPUExecutionProvider"])
        return self._session

    def faces(self, png: bytes) -> list[Box]:
        image = Image.open(io.BytesIO(png)).convert("RGB")
        scale = SIZE / max(image.size)
        small = image.resize((round(image.width * scale), round(image.height * scale)))
        canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))     # pad to a square with neutral grey
        canvas.paste(small, (0, 0))
        pixels = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        network = self._network()
        rows = network.run(None, {network.get_inputs()[0].name: pixels})[0][0].T   # centre x, y, w, h, confidence
        scores = rows[:, 4:].max(axis=1)
        sure = rows[scores >= CONFIDENCE]
        if not len(sure) and scores.max() >= UNSURE:
            sure = rows[[scores.argmax()]]           # only the single best guess
        found: list[Box] = []
        for x, y, w, h, *_scores in sorted(sure.tolist(), key=lambda row: -max(row[4:])):
            left, top = max(0.0, (x - w / 2) / small.width), max(0.0, (y - h / 2) / small.height)
            right, bottom = min(1.0, (x + w / 2) / small.width), min(1.0, (y + h / 2) / small.height)
            box = Box(x=left, y=top, w=max(0.0, right - left), h=max(0.0, bottom - top))
            if all(box.overlap(f) < 0.5 * min(box.w * box.h, f.w * f.h) for f in found):
                found.append(box)
        return sorted(found, key=lambda f: -f.w * f.h)
