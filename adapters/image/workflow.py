"""Build ComfyUI workflows: JSON templates plus the parts a request needs.

A workflow is a graph of nodes: {id: {class_type, inputs}}. An input is a value, or a link such as ["4", 0]
("output 0 of node 4"). The template is the plain text-to-image graph. References, regions and a
starting picture are grafted on in code, which avoids one template per combination.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

Workflow = dict[str, dict[str, Any]]
FOLDER = Path(__file__).parent / "workflows"
CHECKPOINT, POSITIVE, NEGATIVE, SAMPLER = "4", "6", "7", "3"      # node ids in txt2img.json


def load(name: str, values: dict[str, Any]) -> Workflow:
    """Fill the {{placeholders}}. A value keeps its type, so numbers stay numbers."""
    def fill(node: Any) -> Any:
        if isinstance(node, dict):
            return {key: fill(value) for key, value in node.items()}
        if isinstance(node, list):
            return [fill(value) for value in node]
        found = re.fullmatch(r"\{\{(\w+)\}\}", node) if isinstance(node, str) else None
        return values[found[1]] if found else node      # a missing value raises KeyError

    return fill(json.loads((FOLDER / f"{name}.json").read_text(encoding="utf-8")))


def add_references(flow: Workflow, references: list[dict[str, Any]]) -> None:
    """IP-Adapter: show the model a picture of the character while it draws.

    A vision model turns the picture into numbers that are fed into the same "attention" layers that read
    the prompt, so the picture works like a very detailed extra prompt. Each reference is a dict with
    image, weight and (for two-character panels) mask: then it only acts inside its own region.
    """
    flow["10"] = {"class_type": "IPAdapterUnifiedLoader",
                  "inputs": {"model": [CHECKPOINT, 0], "preset": "PLUS (high strength)"}}
    model = ["10", 0]
    for n, reference in enumerate(references):
        image, apply, mask = str(20 + n), str(30 + n), str(40 + n)
        flow[image] = {"class_type": "LoadImage", "inputs": {"image": reference["image"]}}
        flow[apply] = {"class_type": "IPAdapterAdvanced", "inputs": {
            "model": model, "ipadapter": ["10", 1], "image": [image, 0], "weight": reference["weight"],
            "weight_type": "linear", "combine_embeds": "concat", "start_at": reference.get("begin", 0.0),
            "end_at": 0.8,                      # the prompt alone decides the last details
            "embeds_scaling": "V only"}}
        if reference.get("mask"):
            flow[mask] = {"class_type": "LoadImageMask", "inputs": {"image": reference["mask"], "channel": "red"}}
            flow[apply]["inputs"]["attn_mask"] = [mask, 0]
        model = [apply, 0]
    flow[SAMPLER]["inputs"]["model"] = model


def add_regional_prompts(flow: Workflow, regions: list[dict[str, str]]) -> None:
    """Each character's tags act only inside their own mask. In the shared prompt they would act on every
    pixel, and the stronger look (white hair) would win for both people."""
    combined = flow[SAMPLER]["inputs"]["positive"]
    for n, region in enumerate(regions):
        mask, text, masked, combine = (str(50 + 10 * k + n) for k in range(4))
        flow[mask] = {"class_type": "LoadImageMask", "inputs": {"image": region["mask"], "channel": "red"}}
        flow[text] = {"class_type": "CLIPTextEncode", "inputs": {"text": region["prompt"], "clip": [CHECKPOINT, 1]}}
        flow[masked] = {"class_type": "ConditioningSetMask", "inputs": {
            "conditioning": [text, 0], "mask": [mask, 0], "strength": 1.0, "set_cond_area": "default"}}
        flow[combine] = {"class_type": "ConditioningCombine",
                         "inputs": {"conditioning_1": combined, "conditioning_2": [masked, 0]}}
        combined = [combine, 0]
    flow[SAMPLER]["inputs"]["positive"] = combined


def start_from(flow: Workflow, image: str, width: int, height: int, change: float) -> None:
    """Image to image: enlarge a picture, add some noise and let the model clean it up again. With
    `change` 0.5 the composition and the tones stay, and the details are redrawn at the new size."""
    flow["90"] = {"class_type": "LoadImage", "inputs": {"image": image}}
    flow["91"] = {"class_type": "ImageScale", "inputs": {
        "image": ["90", 0], "upscale_method": "lanczos", "width": width, "height": height, "crop": "disabled"}}
    flow["92"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["91", 0], "vae": [CHECKPOINT, 2]}}
    flow[SAMPLER]["inputs"].update(latent_image=["92", 0], denoise=change)


def broken_links(flow: Workflow) -> list[str]:
    """Links to nodes that do not exist (a safety net for the grafting above)."""
    return [f"{node_id}.{name} -> {value[0]}" for node_id, node in flow.items()
            for name, value in node["inputs"].items()
            if isinstance(value, list) and value[0] not in flow]
