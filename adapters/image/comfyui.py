"""ImagePort through a local ComfyUI server (plain HTTP: upload pictures, queue a workflow, fetch the result)."""

from __future__ import annotations

import hashlib
import io
import json
import time

import httpx
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from adapters.image import workflow as wf
from core.ports import ImagePort, ImageRequest, ImageResult, PortError, Region


def region_mask(width: int, height: int, region: Region) -> bytes:
    """White inside the region, with a soft edge so the two halves of a panel blend."""
    small = Image.new("L", (width // 8, height // 8), 0)         # the model works at 1/8 of the image size
    ImageDraw.Draw(small).rectangle((region.left * small.width, 0, region.right * small.width, small.height), fill=255)
    buffer = io.BytesIO()
    small.filter(ImageFilter.GaussianBlur(small.width * 0.04)).resize((width, height)).convert("RGB").save(buffer, "PNG")
    return buffer.getvalue()


class ComfyUI(ImagePort):
    def __init__(self, url: str, checkpoint: str, cfg: float = 6.0, timeout: float = 600,
                 client: httpx.Client | None = None, poll: float = 0.5):
        self.url, self.checkpoint = url.rstrip("/"), checkpoint
        self.cfg, self.timeout, self.poll = cfg, timeout, poll
        self.http = client or httpx.Client(timeout=120)

    # ------------------------------------------------------------------ port
    def generate(self, request: ImageRequest) -> ImageResult:
        started = time.monotonic()
        notes = []
        try:
            png = self._run(self.build(request))
        except PortError as error:
            if "memory" not in str(error).lower():
                raise
            # Often it is only leftovers of the previous model. Clear the GPU and try once more.
            self.release()
            time.sleep(2)
            png = self._run(self.build(request))
            notes.append("ran out of GPU memory once; worked after clearing it")
        return ImageResult(png, time.monotonic() - started, notes)

    def lineart(self, png: bytes) -> ImageResult:
        started = time.monotonic()
        source = Image.open(io.BytesIO(png)).convert("L")
        out = self._run(wf.load("lineart", {"image": self._upload(png), "resolution": min(source.size)}))
        # The tool answers with white lines on black, at its own size.
        lines = ImageOps.invert(Image.open(io.BytesIO(out)).convert("L")).resize(source.size,
                                                                               Image.Resampling.LANCZOS)
        lines = lines.point(lambda v: max(0, min(255, int((v - 90) * 1.7))))       # pencil grey -> ink
        # It invents a checker pattern inside solid black areas. Those have no lines, so blank them.
        solid = source.filter(ImageFilter.MaxFilter(9)).point(lambda v: 255 if v < 70 else 0)
        lines.paste(255, mask=solid)
        buffer = io.BytesIO()
        lines.save(buffer, "PNG")
        return ImageResult(buffer.getvalue(), time.monotonic() - started)

    def release(self) -> None:
        try:
            self._call("POST", "/free", json={"unload_models": True, "free_memory": True})
        except PortError:
            pass                                       # not running, so it holds no memory

    # -------------------------------------------------------------- workflow
    def build(self, request: ImageRequest) -> wf.Workflow:
        flow = wf.load("txt2img", {
            "checkpoint": self.checkpoint, "width": request.width, "height": request.height, "seed": request.seed,
            "prompt": request.prompt, "negative": request.negative, "steps": request.steps, "cfg": self.cfg})
        masks = [self._upload(region_mask(request.width, request.height, r.region)) if r.region else ""
                 for r in request.references]
        if request.references:
            wf.add_references(flow, [{"image": self._upload(r.image), "weight": r.weight, "mask": mask,
                                      "begin": r.begin}
                                     for r, mask in zip(request.references, masks, strict=True)])
            wf.add_regional_prompts(flow, [{"mask": mask, "prompt": r.prompt}
                                           for r, mask in zip(request.references, masks, strict=True)
                                           if mask and r.prompt])
        if request.start:
            wf.start_from(flow, self._upload(request.start.image), request.width, request.height,
                          request.start.change)
        return flow

    # ------------------------------------------------------------------ http
    def _call(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            response = self.http.request(method, f"{self.url}{path}", **kwargs)
        except httpx.HTTPError as error:
            raise PortError(f"Cannot reach ComfyUI at {self.url}: {error}") from error
        if response.status_code >= 400:
            raise PortError(f"ComfyUI {path} failed ({response.status_code}): {response.text[:500]}")
        return response

    def _upload(self, png: bytes) -> str:
        # Named after its content, so the same reference is one file however often it is used.
        name = f"manga_{hashlib.sha256(png).hexdigest()[:20]}.png"
        info = self._call("POST", "/upload/image", files={"image": (name, png, "image/png")},
                          data={"overwrite": "true"}).json()
        return info["name"]

    def _run(self, flow: wf.Workflow) -> bytes:
        prompt_id = self._call("POST", "/prompt", json={"prompt": flow}).json()["prompt_id"]
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            entry = self._call("GET", f"/history/{prompt_id}").json().get(prompt_id)
            if entry:
                if entry["status"].get("status_str") == "error":
                    raise PortError(f"ComfyUI failed: {json.dumps(entry['status'].get('messages', []))[-1200:]}")
                for output in entry["outputs"].values():
                    for image in output.get("images", []):
                        return self._call("GET", "/view", params={
                            k: image[k] for k in ("filename", "subfolder", "type")}).content
                raise PortError("ComfyUI finished without an image")
            time.sleep(self.poll)
        # Stop it, or it keeps the GPU busy and the next panel waits behind it.
        self._call("POST", "/interrupt")
        raise PortError(f"ComfyUI timed out after {self.timeout:.0f} s")
