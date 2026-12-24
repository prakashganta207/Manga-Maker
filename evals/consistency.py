"""Stage 3 check: does a character stay the same person?

    python -m evals.consistency [--project consistency] [--redraw]      -> output/<project>/consistency.png

Draws every character in four shots plus two shots with both, and scores each panel against the reference
sheets. `other` is the score against the *wrong* character: a likeness score only means something when the
wrong person scores clearly lower.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image

from adapters.image.comfyui import ComfyUI
from adapters.storage.files import FileStorage
from adapters.vision.clip import ClipLikeness
from adapters.vision.faces import YoloFaces
from app.services import comfyui_service
from app.settings import load_settings
from core.domain import Chapter, Panel, Series
from core.pipeline.artist import draw_panel
from core.pipeline.likeness import Recogniser
from core.pipeline.sheets import make_sheets
from evals.shot_types import AYA, KENJI, ROOF, contact_sheet
from render.ink import screentone
from render.page import PageRenderer

SOLO = [  # (layout, panel number that sets the shape, everything else)
    ("impact", 3, dict(shot="extreme_close_up", angle="dutch", emotion="angry", intensity=5)),
    ("impact", 2, dict(shot="close_up", emotion="shocked", intensity=4)),
    ("zigzag", 2, dict(shot="medium", emotion="determined", action_tags=["arms crossed"], background_tags=ROOF)),
    ("classic", 1, dict(shot="wide", action_tags=["standing"], background_tags=["rooftop", "night sky"])),
]
BOTH = [
    ("three_tier", 2, dict(shot="over_shoulder", emotion="determined", background_tags=ROOF)),
    ("classic", 1, dict(shot="medium", emotion="angry", action_tags=["looking at another"], background_tags=ROOF)),
]
GOAL = 0.80


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="consistency")
    parser.add_argument("--redraw", action="store_true", help="draw the panels again (the sheets are kept)")
    args = parser.parse_args()
    settings = load_settings()
    storage = FileStorage(settings.output_path)
    detector = YoloFaces(settings.face_model)
    eyes = Recogniser(storage, ClipLikeness(settings.clip_model), detector, PageRenderer())
    series = storage.load(args.project) or Series(id=args.project, seed=11, characters=[AYA, KENJI],
                                                  chapters=[Chapter(story="eval")])
    names = [c.name for c in series.characters[:2]]
    plan = [(names[:1], s) for s in SOLO] + [(names[1:], s) for s in SOLO] + [(names, s) for s in BOTH]

    service = comfyui_service(settings)
    service.start()
    images, cells, scores = ComfyUI(settings.comfyui_url, settings.checkpoint), [], {n: [] for n in names}
    try:
        make_sheets(images, storage, series)
        for page, (who, (layout, number, spec)) in enumerate(plan, 1):
            panel = Panel(number=number, characters=who, **spec)
            final = f"panels/p{page}_{number}_a1_final.png"
            if args.redraw or not Path(storage.locate(series.id, final)).exists():
                draw_panel(images, storage, series, page, layout, panel, eyes)
            art = storage.read(series.id, final)
            right = eyes.score(series, panel, art)
            line = ", ".join(f"{n} {s:.2f}" for n, s in right.items()) or "no face found"
            if len(who) == 1:
                other = next(n for n in names if n not in who)
                wrong = eyes.score(series, panel.model_copy(update={"characters": [other]}), art)
                line += f" (other {wrong.get(other, 0):.2f})"
                scores[who[0]].append(right.get(who[0], 0.0))
            print(f"{panel.shot.value:17} {line}", flush=True)
            cells.append((f"{panel.shot.value}: {line}", screentone(Image.open(io.BytesIO(art)), detector.faces(art))))
    finally:
        service.stop()
    for name, values in scores.items():
        print(f"{name}: lowest {min(values):.2f}, mean {sum(values) / 4:.2f}, "
              f"{sum(v > GOAL for v in values)}/4 above {GOAL}")
    path = settings.output_path / series.id / "consistency.png"
    contact_sheet([cells[:4], cells[4:8], cells[8:]], 480).save(path)
    print(path)


if __name__ == "__main__":
    main()
