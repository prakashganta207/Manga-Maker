"""Measure VRAM and time for every ComfyUI workflow the app uses (real GPU needed).

    cd backend
    .venv/Scripts/python -m app.tools.bench                      # all workflows
    .venv/Scripts/python -m app.tools.bench txt2img inpaint      # some of them

Peak VRAM comes from `nvidia-smi` sampled every 0.25 s while the workflow runs (it counts
everything on the GPU, including the desktop, so the idle baseline is reported too).
Results are appended to samples/benchmarks.json and printed as a table.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PIL import Image, ImageDraw

from ..config import REPO_DIR, Settings

RESULTS = REPO_DIR / "samples" / "benchmarks.json"


class VramMonitor:
    """Samples `nvidia-smi` in a thread; `.peak_mib` after the with-block (None without a GPU)."""

    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def available() -> bool:
        return shutil.which("nvidia-smi") is not None

    @staticmethod
    def used_mib() -> int | None:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            return int(out.strip().splitlines()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None

    def _run(self) -> None:
        while not self._stop.is_set():
            value = self.used_mib()
            if value is not None:
                self.samples.append(value)
            self._stop.wait(self.interval)

    def __enter__(self) -> "VramMonitor":
        if self.available():
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(2)

    @property
    def peak_mib(self) -> int | None:
        return max(self.samples) if self.samples else None


def record(name: str, seconds: float, peak_mib: int | None, baseline_mib: int | None, **extra) -> dict:
    entry = {"workflow": name, "seconds": round(seconds, 1), "peak_vram_mib": peak_mib,
             "baseline_vram_mib": baseline_mib, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **extra}
    data = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else []
    data.append(entry)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return entry


def measure(name: str, run: Callable[[], Image.Image], out_dir: Path, **extra) -> dict:
    baseline = VramMonitor.used_mib()
    started = time.monotonic()
    with VramMonitor() as monitor:
        image = run()
    seconds = time.monotonic() - started
    out_dir.mkdir(parents=True, exist_ok=True)
    image.save(out_dir / f"bench_{name}.png")
    return record(name, seconds, monitor.peak_mib, baseline, size=list(image.size), **extra)


def _reference(path: Path) -> Path:
    if not path.exists():
        img = Image.new("RGB", (512, 768), "white")
        d = ImageDraw.Draw(img)
        d.ellipse((176, 80, 336, 260), outline="black", width=6)
        d.rectangle((150, 270, 362, 700), outline="black", width=6)
        img.save(path)
    return path


def main(argv: list[str] | None = None) -> int:
    from ..providers.base import ImageRequest
    from ..providers.comfyui_image import ComfyUIImageProvider

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workflows", nargs="*", help="txt2img ipadapter_1ref ipadapter_2ref (default: all)")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=1216)
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    provider = ComfyUIImageProvider(settings)
    if provider.comfy.ping() is None:
        print(f"ComfyUI not reachable at {settings.comfyui_url}")
        return 2
    out = REPO_DIR / "samples" / "benchmarks"
    out.mkdir(parents=True, exist_ok=True)
    ref = _reference(out / "bench_reference.png")
    prompt = ("monochrome, greyscale, manga style illustration, medium shot, eye level, solo, (short black hair, school "
              "uniform), standing on a rooftop, wind, ink lineart, screentone shading, masterpiece, best quality")
    negative = "color, text, speech bubble, watermark, lowres, bad hands"

    def request(refs: int) -> ImageRequest:
        return ImageRequest(prompt=prompt, negative_prompt=negative, width=args.width, height=args.height, seed=1234,
                            kind="panel", reference_images=[ref] * refs)

    cases: dict[str, Callable[[], Image.Image]] = {
        "txt2img": lambda: provider.generate(request(0)),
        "ipadapter_1ref": lambda: provider.generate(request(1)),
        "ipadapter_2ref": lambda: provider.generate(request(2)),
    }
    cases.update(extra_cases(provider, settings, ref, prompt, negative, args))
    wanted = args.workflows or list(cases)
    for name in wanted:
        if name not in cases:
            print(f"unknown workflow {name}; choose from {list(cases)}")
            return 1
        provider.free_memory()
        time.sleep(2)
        entry = measure(name, cases[name], out)
        print(f"{name:22s} {entry['seconds']:6.1f} s   peak VRAM {entry['peak_vram_mib']} MiB "
              f"(idle {entry['baseline_vram_mib']} MiB)")
    provider.free_memory()
    return 0


def extra_cases(provider, settings, ref, prompt, negative, args) -> dict[str, Callable[[], Image.Image]]:
    """Workflows added in later milestones (inpaint, storyboard, ControlNet)."""
    from ..providers.base import ImageRequest

    out = REPO_DIR / "samples" / "benchmarks"
    base = out / "bench_txt2img.png"
    mask = out / "bench_mask.png"

    def ensure_inputs() -> None:
        if not base.exists():
            provider.generate(ImageRequest(prompt=prompt, negative_prompt=negative, width=args.width,
                                           height=args.height, seed=1234)).save(base)
        if not mask.exists():
            m = Image.new("L", Image.open(base).size, 0)
            ImageDraw.Draw(m).ellipse((m.width * 0.3, m.height * 0.15, m.width * 0.7, m.height * 0.45), fill=255)
            m.save(mask)

    def inpaint(refs: int) -> Image.Image:
        ensure_inputs()
        return provider.generate(ImageRequest(
            prompt=prompt.replace("standing on a rooftop", "surprised face, wide eyes"), negative_prompt=negative,
            width=args.width, height=args.height, seed=77, kind="inpaint", init_image=base, mask_image=mask,
            denoise=settings.inpaint_denoise, reference_images=[ref] * refs))

    rough_path = out / "bench_storyboard_rough.png"
    pose_path = out / "bench_preprocess_pose.png"

    def rough() -> Image.Image:
        from ..agents.prompt_builder import image_size_for_aspect
        w, h = image_size_for_aspect(args.width / args.height, settings.storyboard_base_size)
        image = provider.generate(ImageRequest(prompt=prompt, negative_prompt=negative, width=w, height=h,
                                               seed=1234, kind="storyboard"))
        image.save(rough_path)
        return image

    def preprocess(mode: str) -> Image.Image:
        if not rough_path.exists():
            rough()
        image = provider.preprocess(rough_path, mode)
        if image is None:
            raise RuntimeError(f"{mode} preprocessor not available")
        if mode == "openpose":
            image.save(pose_path)
        return image

    def controlnet(refs: int) -> Image.Image:
        if not pose_path.exists():
            preprocess("openpose")
        return provider.generate(ImageRequest(
            prompt=prompt, negative_prompt=negative, width=args.width, height=args.height, seed=99, kind="panel",
            reference_images=[ref] * refs, control_image=pose_path, control_type="openpose",
            control_strength=settings.controlnet_strength, control_end=settings.controlnet_end))

    return {"inpaint": lambda: inpaint(0), "inpaint_ipadapter": lambda: inpaint(1),
            "storyboard_rough": rough, "preprocess_pose": lambda: preprocess("openpose"),
            "preprocess_lineart": lambda: preprocess("lineart"),
            "controlnet": lambda: controlnet(0), "controlnet_ipadapter_1ref": lambda: controlnet(1),
            "controlnet_ipadapter_2ref": lambda: controlnet(2)}


if __name__ == "__main__":
    sys.exit(main())
