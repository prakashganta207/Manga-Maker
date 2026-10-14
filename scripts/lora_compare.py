"""M3: train a real character LoRA and compare consistency on the SAME panels, without vs with it.

    backend\\.venv\\Scripts\\python scripts\\lora_compare.py --job samples\\integration_output\\p6\\real_action

1. Copies the finished real project to a work folder (the original stays untouched).
2. Trains the main character's LoRA with kohya-ss sd-scripts and the 8 GB settings (DECISIONS #65).
3. For every panel the character is in, redraws it with exactly the same prompt, seed, references and
   ControlNet guide, plus the LoRA's trigger word + LoRA (IP-Adapter turned down, as in the pipeline).
4. Scores both versions with CLIP against the character's references and writes
   samples/lora_comparison/<name>_before_after.png + results.json. The .safetensors file stays out of git.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from app.agents.cast_store import CastStore  # noqa: E402
from app.agents.pipeline import character_references, scorer_for  # noqa: E402
from app.agents.state import MangaProject  # noqa: E402
from app.agents.storyboard import control_for  # noqa: E402
from app.agents.graph import Ctx  # noqa: E402
from app.config import Settings  # noqa: E402
from app.fonts import load_font  # noqa: E402
from app.providers import get_image_provider, get_llm_provider  # noqa: E402
from app.providers.base import ImageRequest  # noqa: E402
from app.training.lora import train_character_lora  # noqa: E402
from app.training.manager import evaluate  # noqa: E402

OUT = ROOT / "samples" / "lora_comparison"


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def with_trigger(prompt: str, tags: str, trigger: str) -> str:
    """Put the trigger word at the start of the character's group, like the prompt builder does."""
    return prompt.replace(tags, f"{trigger}, {tags}", 1) if tags in prompt else f"{trigger}, {prompt}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", type=Path, required=True, help="A finished real project folder")
    parser.add_argument("--character", default=None, help="Default: the first main character")
    parser.add_argument("--work", type=Path, default=ROOT / "backend" / "output" / "lora_m3")
    args = parser.parse_args()

    settings = Settings.from_env()
    args.work = args.work.resolve()
    settings.output_dir = args.work
    if args.work.exists():
        shutil.rmtree(args.work)
    job_dir = args.work / "job"
    shutil.copytree(args.job, job_dir)
    project = MangaProject.load(job_dir)
    name = args.character or project.main_character_names()[0]
    character = project.character(name)
    image = get_image_provider(settings)
    llm = get_llm_provider(settings)
    if hasattr(llm, "unload"):
        llm.unload()
    log(f"training {name}'s LoRA (trainer {settings.trainer}) on {image.name}")
    store = CastStore(settings.output_dir)
    image.free_memory()
    decile = {"last": -1}

    def progress(fraction: float, message: str) -> None:
        if int(fraction * 10) != decile["last"]:
            decile["last"] = int(fraction * 10)
            log(f"  {message}")

    result = train_character_lora(project, character, job_dir, store.root / project.project_id, settings, progress)
    for key, value in result.items():
        setattr(character.lora, key, value)
    log(f"trained in {result['seconds']:.0f}s on {result['dataset_size']} images -> {result['file']}")
    if hasattr(image, "comfy"):
        image.comfy.capabilities(refresh=True)       # ComfyUI lists the new LoRA

    scorer = scorer_for(settings)
    refs = character_references(project, name, job_dir)
    ctx = Ctx(settings=settings, llm=llm, image=image, job_dir=job_dir, progress=lambda *a: None, extras={})
    folder = job_dir / "lora_compare"
    folder.mkdir(exist_ok=True)
    rows = []
    tags = character.tag_prompt()
    for result_panel in project.panels:
        spec = project.prompt_for(result_panel.page, result_panel.panel) if hasattr(project, "prompt_for") else next(
            s for s in project.prompts if (s.page, s.panel) == (result_panel.page, result_panel.panel))
        if name not in spec.characters:
            continue
        chosen = result_panel.attempt(result_panel.chosen_attempt)
        before_path = job_dir / result_panel.image
        started = time.monotonic()
        loras = [(result["file"], settings.lora_strength if len(spec.characters) == 1 else settings.lora_strength * 0.75)]
        after = image.generate(ImageRequest(
            prompt=with_trigger(chosen.prompt, tags, character.lora.trigger), negative_prompt=chosen.negative_prompt,
            width=chosen.width, height=chosen.height, seed=chosen.seed, kind="panel",
            reference_images=[job_dir / r for r in spec.references],
            ipadapter_weight=settings.ipadapter_weight_with_lora, loras=loras,
            **control_for(project, ctx, spec.page, spec.panel)))
        after_path = folder / f"p{spec.page:02d}_{spec.panel:02d}_lora.png"
        after.save(after_path)
        before_score = scorer.score(before_path, refs) if scorer else None
        after_score = scorer.score(after_path, refs) if scorer else None
        rows.append({"panel": f"p{spec.page}.{spec.panel}", "characters": spec.characters,
                     "before": round(before_score, 3) if before_score else None,
                     "after": round(after_score, 3) if after_score else None,
                     "seconds": round(time.monotonic() - started, 1),
                     "before_image": before_path, "after_image": after_path})
        log(f"  {rows[-1]['panel']}: CLIP {rows[-1]['before']} -> {rows[-1]['after']} ({rows[-1]['seconds']}s)")

    test = evaluate(project, character, job_dir, image, settings, scorer, result["file"])
    log(f"fixed-seed test drawings: {test.get('before')} -> {test.get('after')}")
    OUT.mkdir(parents=True, exist_ok=True)
    grid_path = OUT / f"{character.slug}_before_after.png"
    draw_grid(rows, grid_path, name)
    mean = lambda key: round(sum(r[key] for r in rows if r[key]) / max(1, sum(1 for r in rows if r[key])), 3)  # noqa: E731
    summary = {
        "character": name, "trigger": character.lora.trigger, "lora_file": result["file"],
        "lora_path": result["path"], "dataset_size": result["dataset_size"], "train_seconds": result["seconds"],
        "settings": {k: getattr(settings, k) for k in ("lora_resolution", "lora_rank", "lora_alpha", "lora_steps",
                                                       "lora_learning_rate", "lora_repeats", "lora_strength",
                                                       "ipadapter_weight_with_lora")},
        "panels": [{k: v for k, v in r.items() if not k.endswith("_image")} for r in rows],
        "mean_before": mean("before"), "mean_after": mean("after"),
        "test_drawings": {"before": test.get("before"), "after": test.get("after")},
        "source_job": str(args.job),
    }
    (OUT / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"mean CLIP on the same panels: {summary['mean_before']} -> {summary['mean_after']}; grid {grid_path}")
    return 0


def draw_grid(rows: list[dict], path: Path, name: str, cell: int = 420) -> None:
    font = load_font(26)
    small = load_font(20)
    width, height = 2 * cell + 40, 70 + len(rows) * (cell + 50)
    sheet = Image.new("L", (width, height), 255)
    d = ImageDraw.Draw(sheet)
    d.text((20, 18), f"{name}: same panels, same seed - without vs with the character LoRA", font=font, fill=0)
    for i, row in enumerate(rows):
        y = 70 + i * (cell + 50)
        for j, key in enumerate(("before", "after")):
            with Image.open(row[f"{key}_image"]) as img:
                img = img.convert("L")
                img.thumbnail((cell, cell))
                sheet.paste(img, (20 + j * (cell + 0) + (cell - img.width) // 2, y + 30))
            label = f"{row['panel']} {'IP-Adapter only' if key == 'before' else '+ LoRA'}  CLIP {row[key]}"
            d.text((20 + j * cell, y + 4), label, font=small, fill=0)
    sheet.save(path, optimize=True)


if __name__ == "__main__":
    sys.exit(main())
