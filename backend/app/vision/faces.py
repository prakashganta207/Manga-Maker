"""Anime face detection (CPU, lightweight) — used to crop reference sheets and to letter around faces.

How it works: `lbpcascade_animeface` (nagadomi, MIT licence, the file in vision/models/) is an OpenCV
*cascade classifier*. It slides a window over the image at many sizes and, at each spot, runs a chain
of very cheap texture tests (LBP = "local binary patterns": is each pixel brighter than its
neighbours?). A spot that passes every stage of the chain is reported as a face. It was trained on
anime/manga faces, so it finds drawn faces (big eyes, simple noses) where photo face detectors fail,
and it needs no GPU and no download: a few milliseconds per panel.

Limitations: it misses faces seen from the side/back and very small or very stylised faces, and can
fire on face-like patterns. Callers therefore fall back to *estimated* positions (where the prompt
builder told the image model to put the characters) when nothing is found.

Phase 6: on real pages the cascade found only ~2 of 7 faces, so the default detector is now a **YOLO**
model trained on anime faces (deepghs/anime_face_detection `face_detect_v1.4_s`, MIT licence, a
YOLOv8-small exported to ONNX). YOLO ("you only look once") is a neural network that looks at the whole
picture once and outputs boxes + confidence scores; it handles side views, small and partly hidden
faces far better. It runs on the CPU with onnxruntime (a fraction of a second per panel), so it never
takes VRAM from the image model. FACE_DETECTOR=auto uses it when onnxruntime is installed (the 44 MB
model is downloaded once into backend/.cache/models/), else the cascade; FACE_DETECTOR=cascade forces
the old one (the tests do, so they stay offline).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image

from ..geometry import Rect, character_x_fraction

log = logging.getLogger("manga.faces")
CASCADE = Path(__file__).parent / "models" / "lbpcascade_animeface.xml"
YOLO_REPO = "deepghs/anime_face_detection"
YOLO_NAME = "face_detect_v1.4_s"
YOLO_THRESHOLD = 0.307        # the model card's best-F1 confidence threshold
YOLO_FILE = Path(__file__).resolve().parents[2] / ".cache" / "models" / "anime_face_detection" / f"{YOLO_NAME}.onnx"


@dataclass(frozen=True)
class Face:
    x: int
    y: int
    w: int
    h: int
    detected: bool = True     # False = an estimate, not a detection

    @property
    def rect(self) -> Rect:
        return Rect(self.x, self.y, self.w, self.h)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)

    def scaled(self, sx: float, sy: float, dx: float = 0, dy: float = 0) -> "Face":
        return Face(round(self.x * sx + dx), round(self.y * sy + dy), round(self.w * sx), round(self.h * sy), self.detected)


@lru_cache(maxsize=1)
def _cascade():
    try:
        import cv2  # optional dependency (opencv-python-headless)
    except ImportError:
        return None
    if not CASCADE.exists():
        return None
    classifier = cv2.CascadeClassifier(str(CASCADE))
    return None if classifier.empty() else classifier


def available() -> bool:
    return _yolo() is not None or _cascade() is not None


def detector_name() -> str:
    return "yolo" if _yolo() is not None else ("cascade" if _cascade() is not None else "none")


def _download_yolo() -> bool:
    import httpx

    url = f"https://huggingface.co/{YOLO_REPO}/resolve/main/{YOLO_NAME}/model.onnx"
    YOLO_FILE.parent.mkdir(parents=True, exist_ok=True)
    part = YOLO_FILE.with_suffix(".part")
    try:
        log.info("Downloading the anime face detector (%s, MIT licence, ~45 MB) once", YOLO_NAME)
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            with open(part, "wb") as f:
                for chunk in response.iter_bytes(1 << 20):
                    f.write(chunk)
        part.replace(YOLO_FILE)
        return True
    except (httpx.HTTPError, OSError) as exc:
        log.warning("Face detector download failed (%s); using the cascade", exc)
        part.unlink(missing_ok=True)
        return False


@lru_cache(maxsize=1)
def _yolo():
    """The ONNX session, or None (FACE_DETECTOR=cascade, onnxruntime missing, or no model)."""
    if os.environ.get("FACE_DETECTOR", "auto").strip().lower() == "cascade":
        return None
    try:
        import onnxruntime as ort  # optional dependency (requirements-ai.txt)
    except ImportError:
        return None
    if not YOLO_FILE.exists() and not _download_yolo():
        return None
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(YOLO_FILE), options, providers=["CPUExecutionProvider"])


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def detect_faces_yolo(img: Image.Image, size: int = 640, threshold: float = YOLO_THRESHOLD) -> list[Face] | None:
    """YOLOv8 anime faces (None if YOLO isn't available). Steps: letterbox the picture into a 640x640
    square (scale + grey padding: the format the network was trained on) -> run the network once -> it
    predicts thousands of candidate boxes, each with a confidence -> keep the confident ones ->
    "non-maximum suppression" drops overlapping duplicates of the same face -> map boxes back."""
    session = _yolo()
    if session is None:
        return None
    import numpy as np

    rgb = img.convert("RGB")
    scale = size / max(rgb.size)
    w, h = round(rgb.width * scale), round(rgb.height * scale)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    left, top = (size - w) // 2, (size - h) // 2
    canvas.paste(rgb.resize((w, h), Image.Resampling.BILINEAR), (left, top))
    tensor = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
    output = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]   # (4 + classes, candidates)
    boxes, scores = output[:4].T, output[4:].max(axis=0)
    keep = scores >= threshold
    candidates = sorted(((float(s), tuple(float(v) for v in b)) for s, b in zip(scores[keep], boxes[keep])),
                        reverse=True)
    chosen: list[tuple[float, float, float, float]] = []
    for _, (cx, cy, bw, bh) in candidates:
        box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
        if all(_iou(box, other) < 0.5 for other in chosen):
            chosen.append(box)
    faces = []
    for x0, y0, x1, y1 in chosen:
        x0, x1 = max(0.0, (x0 - left) / scale), min(float(img.width), (x1 - left) / scale)
        y0, y1 = max(0.0, (y0 - top) / scale), min(float(img.height), (y1 - top) / scale)
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            faces.append(Face(int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
    return sorted(faces, key=lambda f: f.w * f.h, reverse=True)


def _overlap(a: Face, b: Face) -> float:
    ix = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    return ix * iy / max(1, min(a.w * a.h, b.w * b.h))


def detect_faces(image: Image.Image | Path | str, min_size: float = 0.05, max_side: int = 1024) -> list[Face]:
    """Faces in the image (pixel coordinates of the original), biggest first: YOLO when available, else
    the cascade. [] if neither is installed."""
    img = Image.open(image) if isinstance(image, (str, Path)) else image
    found = detect_faces_yolo(img)
    if found is not None:
        smallest = min(img.size) * min_size * 0.5      # YOLO is reliable on small faces; drop only specks
        return [f for f in found if min(f.w, f.h) >= smallest]
    return detect_faces_cascade(img, min_size, max_side)


def detect_faces_cascade(image: Image.Image | Path | str, min_size: float = 0.05,
                         max_side: int = 1024) -> list[Face]:
    """The Phase 4 detector (lbpcascade_animeface): fast, no download, misses side views and small faces."""
    cascade = _cascade()
    if cascade is None:
        return []
    import cv2
    import numpy as np

    img = Image.open(image) if isinstance(image, (str, Path)) else image
    grey = img.convert("L")
    scale = min(1.0, max_side / max(grey.size))   # detection on a smaller copy is faster and just as good
    if scale < 1.0:
        grey = grey.resize((round(grey.width * scale), round(grey.height * scale)))
    pixels = cv2.equalizeHist(np.asarray(grey))  # even out contrast (screentone, faded ink)
    smallest = max(24, int(min(grey.size) * min_size))
    found = cascade.detectMultiScale(pixels, scaleFactor=1.1, minNeighbors=5, minSize=(smallest, smallest))
    faces = sorted((Face(int(x / scale), int(y / scale), int(w / scale), int(h / scale)) for x, y, w, h in found),
                   key=lambda f: f.w * f.h, reverse=True)
    kept: list[Face] = []
    for face in faces:                      # drop duplicates of the same face at another size
        if all(_overlap(face, k) < 0.5 for k in kept):
            kept.append(face)
    return kept


def reading_order(faces: list[Face], rtl: bool = False) -> list[Face]:
    """Rows top to bottom (faces whose centres are within half a face height share a row)."""
    rows: list[list[Face]] = []
    for face in sorted(faces, key=lambda f: f.center[1]):
        if rows and abs(rows[-1][0].center[1] - face.center[1]) < face.h * 0.6:
            rows[-1].append(face)
        else:
            rows.append([face])
    return [f for row in rows for f in sorted(row, key=lambda f: f.center[0], reverse=rtl)]


# How big a face usually is, relative to the panel height, for each shot type.
SHOT_FACE = {"extreme close-up": 0.7, "close-up": 0.45, "medium": 0.22, "over-the-shoulder": 0.25,
             "wide": 0.1, "establishing": 0.05}


def estimated_faces(width: int, height: int, count: int, shot: str = "medium") -> list[Face]:
    """Where faces probably are when detection finds nothing: characters spread left to right
    (the same positions the mock image provider draws and the old tail logic assumed)."""
    if count <= 0:
        return []
    size = int(height * SHOT_FACE.get(shot, 0.22))
    top = int(height * (0.08 if shot in ("close-up", "extreme close-up") else 0.18))
    faces = []
    for i in range(count):
        cx = width * character_x_fraction(i, count)
        faces.append(Face(int(cx - size / 2), top, size, size, detected=False))
    return faces


def crop_around(image: Image.Image, face: Face, wide: float = 2.2, tall: float = 2.8, up: float = 0.55) -> Image.Image:
    """Head-and-shoulders crop around a face (for IP-Adapter references): `wide`/`tall` face sizes,
    with `up` of the extra height above the face (hair) and the rest below (neck, shoulders)."""
    w, h = face.w * wide, face.h * tall
    cx = face.center[0]
    top = face.y - (h - face.h) * up
    box = (max(0, int(cx - w / 2)), max(0, int(top)), min(image.width, int(cx + w / 2)), min(image.height, int(top + h)))
    return image.crop(box)
