# Phase 6 plan: make it real, fix real-output quality, portfolio polish

Goal: the whole pipeline running on real models on this laptop (RTX 4060 Laptop 8 GB, 16 GB RAM),
the quality problems seen in real pages fixed, and the project ready to show.

## Step 0: health check (2026-10-14)

| Check | Result |
|---|---|
| Test suite (`python scripts/tasks.py test`) | 256 passed, 9 skipped (9.5 min). Nothing broken. |
| LLM key in `.env` | **None.** There is no `.env` file and no key in the environment (Anthropic / Gemini / OpenAI). |
| Local LLM | Ollama 0.40.3 is installed. Decision (DECISIONS #72): a **project-local Ollama** (`python scripts/tasks.py ollama`, port 11435, models stored in `tools/ollama/`) running **Qwen3-VL 8B** (Apache-2.0, vision + text) is the real LLM for every agent, including the vision Editor. Cloud keys still work and take priority when set. |
| ComfyUI (`python scripts/tasks.py comfyui`) | Starts and answers in ~2 min. **scipy is no longer blocked**: `comfyui_controlnet_aux` imports fine, so no reinstall was needed. `comfy_check`: checkpoint, IP-Adapter, CLIP vision, ControlNet union, DWPose + line art preprocessors all ready. |
| LoRA on disk | `comfyui/ComfyUI/models/loras/aya_lora_v20261005233701.safetensors` (85 MB, from a Phase 5 training attempt). |
| GPU | RTX 4060 Laptop, 8188 MiB, driver 610.88. |

## Milestones

### M1: First real LLM run
- Native Ollama provider (`format` = JSON Schema for constrained decoding, `num_ctx`, `keep_alive`, `think: false`).
- Run the three sample stories with the real LLM + real ComfyUI. Check that every agent (Writer passes 1 and 2,
  Director, Character Designer, Panel Revision, Editor with vision, Letterer, series summary) returns
  schema-valid output from the real model; fix prompts, schemas and parsing where it fails.
- Record real token usage per page (local = $0; also the equivalent cloud price).
- Title comes from the Writer (real title), never "<NAME>'S STORY" (the mock now derives one too).

### M2: Fix real-output quality problems (each with tests)
1. Fake text drawn by the model: strong negative tags, no "comic panel" style tag, an Editor criterion
   "no text drawn in the art", automatic inpaint/redraw of flagged regions.
2. Narration cut off with "...": short Writer captions (max ~20 words), Letterer shrinks / grows / splits,
   never truncates.
3. Bubbles never cross panel borders or gutters (clip to the panel; only "breaks the panel" bubbles may cross).
4. Contrasting character designs + a bible check that rejects shared key tags; Editor checks distinguishing features.
5. Better anime face/head detector (YOLO-based, permissive licence) with the cascade as fallback; measure
   detection rate before/after on the sample pages.
6. Two-character panels: regional IP-Adapter (attention masks left/right or Director regions); fallback when
   nodes are missing; measure VRAM.

### M3: Real character LoRA
Train one LoRA for the action sample's main character with the 8 GB settings; compare CLIP consistency
before/after on the same panels; comparison image in `samples/lora_comparison/`; LoRA file git-ignored.

### M4: Final real 2-chapter run + demo
`scripts/make_demo.py` fully real; replace the mock demo bundle; commit `samples/demo` and
`samples/output/rooftop_series` (compress PNGs if > ~150 MB); look at every page and fix what code can fix.

### M5: Robustness
Jobs persisted in SQLite (project.json stays the content source of truth), job cancellation, docker-compose
test (or marked untested), startup self-check endpoint + UI banner (LLM provider, ComfyUI, models, VRAM, LoRA tools).

### M6: Portfolio polish
README top section with real before/after screenshots, Mermaid architecture diagram, measured performance
table, "What I learned" skeleton; DEMO_SCRIPT.md (3-minute walkthrough); demo mode loads the real sample
instantly without a GPU.

## Working method
After each milestone: tests, fixes, commit, PROGRESS.md (done / next / known issues / measurements /
"Needs the user"). Repeated failures get recorded, a fallback, and we move on.
