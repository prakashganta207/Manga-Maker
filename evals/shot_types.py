"""Stage 2 check: one panel per shot type, as line art, draft, final and inked page art.

    python -m evals.shot_types [--seed 11]      -> output/shot_types/sheet.png
"""

from __future__ import annotations

import argparse
import io

from PIL import Image, ImageDraw

from adapters.image.comfyui import ComfyUI
from adapters.storage.files import FileStorage
from adapters.vision.faces import YoloFaces
from app.services import comfyui_service
from app.settings import load_settings
from core.domain import Character, Panel, Series
from core.pipeline.artist import draw_panel
from render.ink import screentone

AYA = Character(name="Aya", sex="female", species="human", hair_tone="white", hair_shape="long hair, twintails",
                eyes="sharp eyes", outfit="sleeveless jacket, shirt, cargo pants, boots", accessory="goggles on head")
KENJI = Character(name="Kenji", sex="male", species="human", hair_tone="black", hair_shape="short hair, messy hair",
                  outfit="open hooded jacket, white shirt, pants, sneakers", accessory="chain necklace")
ROOF = ["rooftop", "night sky", "city lights"]
PANELS = [  # (layout, panel number that sets the shape, everything else)
    ("impact", 3, dict(shot="extreme_close_up", angle="dutch", characters=["Aya"], emotion="angry")),
    ("impact", 2, dict(shot="close_up", characters=["Kenji"], emotion="shocked")),
    ("zigzag", 2, dict(shot="medium", characters=["Kenji"], emotion="happy", action_tags=["holding paper bag"],
                       background_tags=ROOF)),
    ("classic", 1, dict(shot="wide", characters=["Aya"], action_tags=["looking away", "shoulder bag"],
                        background_tags=["rooftop", "clock tower", "night sky"])),
    ("impact", 4, dict(shot="establishing", angle="fish_eye", action_tags=["falling drones"], background_tags=[
        "night city", "glowing river", "river between buildings", "city lights"])),
    ("three_tier", 2, dict(shot="over_shoulder", characters=["Aya", "Kenji"], emotion="determined",
                           background_tags=ROOF)),
]


def contact_sheet(rows: list[list[tuple[str, Image.Image]]], height: int = 360) -> Image.Image:
    small = [[(label, i.convert("L").resize((i.width * height // i.height, height))) for label, i in row]
             for row in rows]
    sheet = Image.new("L", (max(sum(i.width + 8 for _, i in row) for row in small), len(rows) * (height + 24)), 255)
    draw = ImageDraw.Draw(sheet)
    for y, row in enumerate(small):
        x = 0
        for label, image in row:
            draw.text((x + 4, y * (height + 24) + 6), label, fill=0)
            sheet.paste(image, (x, y * (height + 24) + 22))
            x += image.width + 8
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=11)
    settings, seed = load_settings(), parser.parse_args().seed
    storage, faces = FileStorage(settings.output_path), YoloFaces(settings.face_model)
    series = Series(id="shot_types", seed=seed, characters=[AYA, KENJI])
    service = comfyui_service(settings)
    service.start()
    images = ComfyUI(settings.comfyui_url, settings.checkpoint)
    rows = []
    try:
        for page, (layout, number, spec) in enumerate(PANELS, 1):
            panel = Panel(number=number, **spec)
            attempt = draw_panel(images, storage, series, page, layout, panel)
            print(f"{panel.shot.value:17} path {attempt.path:10} {attempt.seconds:5.1f} s", flush=True)
            files = {k: storage.read(series.id, getattr(attempt, k)) for k in ("lineart", "draft", "final")}
            pictures = {k: Image.open(io.BytesIO(v)) for k, v in files.items()}
            inked = screentone(pictures["final"], faces.faces(files["final"]))
            rows.append([(f"{panel.shot.value} {k}", v) for k, v in pictures.items()] + [("inked", inked)])
    finally:
        service.stop()
    path = settings.output_path / series.id / "sheet.png"
    contact_sheet(rows).save(path)
    print(path)


if __name__ == "__main__":
    main()
