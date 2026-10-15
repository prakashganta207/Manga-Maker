# Progress

## Phase 6 (make it real, fix real-output quality, portfolio polish)

Plan: PHASE_6_PLAN.md. Test command: `python scripts/tasks.py test` (mock mode, no GPU/keys, offline).
Real runs: `python scripts/tasks.py comfyui` + `python scripts/tasks.py ollama`, `.env` with
`OLLAMA_URL=http://127.0.0.1:11435`, `OLLAMA_MODEL=qwen3-vl:8b-instruct`.

### Needs the user
- **Keep the laptop on AC power for real runs.** For a while on 2026-10-14 it ran on battery: SDXL took
  **~250 s per panel instead of ~51-110 s** and the LLM **8.7 instead of ~30 tokens/s**; a long run on battery
  would also drain it mid-run. (It was plugged back in and the real runs below were made on AC.)
- **Optional: a cloud LLM key** (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or `OPENAI_*` in `.env`). There is no key on
  this machine, so the "real LLM" is the local Qwen3-VL 8B through Ollama (DECISIONS #72). It works end to end, but
  a frontier model would write better scripts and be a sharper Editor. `LLM_PROVIDER=auto` prefers a key if set.
- Nothing is blocked by Windows security now: the scipy DLL blocked by Application Control on 2026-10-07 loads
  again (ComfyUI starts, `comfyui_controlnet_aux` imports), so no reinstall was needed.
- **A game was using the GPU** (Uncharted: Legacy of Thieves, `u4.exe`, 99% GPU, 86 °C) at ~02:00 on
  2026-10-15: SDXL slowed to 163 s per step and the comedy run timed out twice. The remaining GPU runs wait for an
  idle GPU (`scripts/wait_gpu_idle.py`); nothing was closed or changed.
- Docker isn't installed, so `docker-compose.yml` is still untested (noted in README).

### Step 0: health check (2026-10-14)
256 passed / 9 skipped. No `.env`, no LLM key. Ollama 0.40.3 installed. ComfyUI starts (~2 min) with IP-Adapter,
ControlNet union, DWPose and line-art preprocessors ready. Details in PHASE_6_PLAN.md.

### M1: real LLM runs (done)
All three samples ran fully real: Qwen3-VL 8B Instruct (Ollama, local) for every agent incl. the vision Editor and
the series summary, Animagine XL 3.1 in ComfyUI with storyboard + ControlNet + IP-Adapter (+ regions).
Outputs (not committed, `samples/integration_output/p6/`): `real_action`, `real_drama_last_lighthouse`,
`real_comedy_cat_cafe`.

| Story | Title (from the Writer) | Panels | Accepted / needs review | Editor reviews | Redraws | GPU s | LLM tokens in / out | Wall time |
|---|---|---|---|---|---|---|---|---|
| action | The Silver Box | 7 | 5 / 2 | 12 | 5 | 1948 | 79.6k / 7.8k | ~50 min |
| drama | The Light Is Yours | 8 | 6 / 2 | 12 | 4 | 1959 | 59.6k / 6.9k | ~50 min |
| comedy | The Cake and the Cat | 6 | 1 / 5 | 16 | 10 | 1617 | 125.9k / 12.6k | ~45 min of drawing (+2 interrupted tries) |

- **Cost per page**: local = $0. Tokens per page ≈ 30-40k in / 3.5-4k out (90% of the input is the Editor: each
  review sends 2-3 images + the spec, ~6k tokens). At Claude Opus 5.5 prices ($4 / $20 per MTok) that would be
  **≈ $0.20-0.24 per page**; at Gemini 2.5 Flash ≈ $0.02.
- **Every agent returned schema-valid output from the real model** (Writer passes 1 + 2, Director, Character
  Designer, Editor with vision, series summary; Letterer is code; the Panel Revision agent is covered by
  the M4 editor run). Schema-constrained decoding (Ollama `format`) meant **no JSON parsing failures at all**; every
  failure was a content/rule problem. What the real model got wrong, and the fix (all in code, DECISIONS #74, #83):
  - panel `characters` empty on almost every panel (both qwen2.5 and Qwen3-VL) → filled from action/dialogue;
  - ALL-CAPS actions (qwen2.5) → sentence case;
  - 5 / 3 / 4 pages for a 2-page budget, three attempts in a row → panels re-flowed into the allowed pages;
  - Director: wrong-size layouts, 3 of 4 panels directed (3 attempts) → soft check + code repair;
  - a new "setting" every panel → establishing shot everywhere → same-place comparison (6 → 3);
  - a story prop ("silver box clutched to chest") as a permanent bible tag → removed;
  - no gender in the bible → the image model drew Kenji as a girl with twin-tails; the real Editor rejected him 3×
    → `sex` field + `1boy`/`1girl` tags; and the expression sheet drew 5 different people → front-view references.
  - an animal with no species (the comedy's cat Mochi) → drawn as a person / a cat-eared Riku → `species` field;
  - model-written brackets in tags ("fur (not hair)") → prompt weight syntax + broken regional lookup → stripped.
  After these fixes panel 1 of the action story went from 3 rejected attempts to **accepted first try (0.96)**.
  The comedy run predates the species / bracket fixes, which is why 5 of its 6 panels ended "needs review"
  (the Editor kept reporting a missing cat and a merged Riku/Mochi).
- **Title**: comes from the Writer ("The Silver Box", "The Light Is Yours", "The Cake and the Cat"); the mock
  writer now also derives one from the story ("The Silver Box", "The Light", "The Cake") instead of "<NAME>'S STORY".

### M2: real-output quality problems (done, each with tests)
1. **Drawn text**: A/B on 4 real panel prompts × 2 seeds: old prefix `manga, comic panel` → Japanese text, fake
   bubbles or mini-panel layouts in **7 of 8**; new prefix + no-text/no-frame negatives → **0 of 8**. Editor criterion
   `no_text` + `text_regions` → the next attempt inpaints only those boxes; code check for drawn gutters (5 of the 7
   bad images caught, 0 false hits, ~0.03 s). In the three real stories (23 panels) no drawn text reached a page.
2. **Narration "..."**: came from the mock writer. Real captions are the Writer's own (e.g. "Midnight. The city never
   sleeps."), ≤ 20 words asked; the Letterer splits long text into boxes, the renderer shrinks then grows the box.
3. **Bubbles across borders**: ink clipped to the panel unless `breaks_panel` (editor checkbox, ≤ 15% out); bubbles
   avoid gutters drawn inside the art; tails no longer cross other boxes (shortened or dropped).
4. **Look-alike characters**: contrast rules (hair tone + shape, outfit, accessory) as a soft check + code fix,
   `1boy`/`1girl`, Editor told each character's distinguishing features. Real bibles: Kenji short spiky jet-black /
   dark hooded jacket vs Aya long platinum / white top; Hana long wavy jet-black vs Grandpa Isamu short white.
5. **Face detection**: YOLO anime faces (deepghs `face_detect_v1.4_s`, MIT, ONNX on CPU), cascade fallback.
   13 real panels, 20 faces counted by eye: **cascade 4/20 (20%) + 2 false boxes → YOLO 18/20 (90%), 0 false**.
6. **Two-character panels**: regional IP-Adapter (`attn_mask`) + regional prompts, split point from the storyboard
   rough's figures. Honest result: separation improves (the second figure gets its own look) but the model still
   favours the first-listed character; 4 of the 5 "needs review" panels across the real runs are two-character panels.

### M5 (done early, no GPU needed)
Jobs in SQLite (`output/jobs.sqlite`; interrupted jobs resume once after a restart), cancel + resume endpoints and
buttons, startup self-check (`GET /api/selfcheck`) + UI banner (LLM, ComfyUI + IP-Adapter / ControlNet / regional
nodes, LoRAs, GPU VRAM, kohya, face detector, CLIP). Docker: not installed → untested (README).

### Measurements (Phase 6, RTX 4060 Laptop 8 GB, on AC unless noted)
| What | Result | Notes |
|---|---|---|
| Qwen3-VL 8B Instruct (Q4_K_M), Ollama | 15-35 s per text agent; Editor review 31-38 s avg | 6.3 GB incl. vision tower, 35/37 layers on GPU, 8k ctx, flash attention, q8 KV cache |
| Same, on battery | 63-70 s for a beat sheet (8.7 tok/s) | |
| Ollama VRAM | ~5.6 GB | SDXL is unloaded before each review and Ollama after it (they take turns) |
| Panel, 1 ref + ControlNet | 76-181 s per attempt | incl. the model swap after an Editor review |
| Panel, 2 refs + regional + ControlNet | 86-113 s (one 384 s, one stuck > 900 s) | VRAM overflow → now stopped after 6 min and redrawn without ControlNet |
| 2-character panel, blended vs regional (no ControlNet) | peak 6567-6599 vs 6761-6844 MiB | +~200 MiB for masks + regional conditioning |
| Storyboard (8 roughs + pose/line art) | 270-370 s per story | |
| YOLO face detection (CPU) | 0.5-1 s per panel on AC, 2-4 s on battery | cascade 0.4-1.7 s |
| Drawn-gutter check | ~0.03 s per panel | |
| A full 2-page story (7-8 panels) | ~50 min, ~1950 GPU-seconds | 3 attempts max per panel |

### M3: real character LoRA (done)
`scripts/lora_compare.py --job samples/integration_output/p6/real_action`: Kenji's LoRA trained with kohya and the 8 GB
settings (rank 16 / alpha 8, 768 px, 600 steps, Adafactor, fp8 base, cached latents + text embeddings) on 8 images
(3 turnaround views + mirrors + a YOLO face crop + 1 accepted solo panel) in **1718 s (~1.9 s/step, ~3.8 GB VRAM)**.
File: `backend/output/lora_m3c/projects/212c251d5341/loras/kenji/kenji_lora_v20261015000123.safetensors` (git-ignored,
`*.safetensors`); settings + scores in `samples/lora_comparison/results.json`, grid `kenji_before_after.png`.

| Test | Without LoRA | With LoRA |
|---|---|---|
| Fixed-seed solo test drawings (CLIP vs references) | 0.795 | **0.878** |
| The same 5 real panels, same seed + ControlNet + references | 0.839 | 0.830 |

Honest reading: the LoRA clearly helps on free compositions; on panels whose layout is pinned by ControlNet and whose
look is already steered by IP-Adapter it adds little, and in a two-character panel it bleeds Kenji's hair onto the
other figure (it is not regional). The demo build trained both mains: Kenji 0.801 → 0.879, Aya 0.926 → 0.901 (worse:
her look was already well carried by IP-Adapter). The first M3 attempt crashed loading SDXL while another run used
RAM (now runs alone); a second found 0 images because of a relative path (now absolute).

### M4: final real 2-chapter run + demo (done)
`scripts/make_demo.py --train-lora`, fully real (Qwen3-VL 8B, ComfyUI, vision Editor, kohya LoRAs), then
`--bundle-only` to re-letter with the final Letterer. Title from the Writer: **"The Box That Set It Free"**.

| | Panels | Accepted / needs review / unreviewed | GPU s | Wall |
|---|---|---|---|---|
| Chapter 1 | 6 | 0 / 5 / 1 | 1346 | 36 min |
| LoRAs (Kenji, Aya) | | | | 20 + 24 min |
| Chapter 2 (cast, LoRAs and story-so-far reused) | 8 | 4 / 4 / 0 | 1661 | 41 min |

`samples/demo/` (50 MB, `demo.json`: `"real": true, "lora": true`) and `samples/output/rooftop_series/` (18 MB) are
committed; PNGs are greyscale, no compression beyond that was needed (68 MB total). Demo mode loads it in **0.26 s**
with mock providers and no GPU (checked with a clean output folder).

**Every final page, looked at by eye.** Good: one consistent black-and-white style, no drawn text or fake bubbles,
Writer captions, bubbles inside panels, a strong Kenji close-up and establishing shots. Problems seen and what happened:
- Narration lines given to "Narrator" were speech balloons → **fixed** (captions), re-lettered.
- A tail pointed at the wrong character (the model swapped left/right) → **fixed** (faces recognised with CLIP;
  a hidden speaker is aimed away from the recognised faces), re-lettered.
- Tails crossing captions, repeated SFX → **fixed** in code (applies to new runs; re-lettering applied the tail fix).
- Over-long Editor lists left a panel unreviewed → **fixed** (trimmed).
- **Not fixed (image model)**: 5-6 panels are headless torso crops, mostly "establishing" + low-angle shots with
  character references (aspect ratios match, so it is the composition, not the crop); the Editor flags them all
  ("needs review") but 3 attempts don't escape them. Ch1 p2: "I SET IT FREE" is said by Kenji but the figure looks
  like Aya.

### M6: portfolio polish (done)
README: real results section (mock vs first real run vs Phase 6, quality-loop example, UI screenshots, measured
performance + quality tables), updated Mermaid diagram (local LLM, 10 criteria, regions, YOLO), Ollama provider,
Docker untested note, "What I learned" skeleton. `DEMO_SCRIPT.md` (3-minute interview walkthrough).
`scripts/ui_screenshots.py` captures the UI image sequence (Playwright + Edge, no console errors).

### Next
1. Composition: steer "establishing" shots with characters toward full figures (e.g. no character references or a
   "full body" tag for wide shots), or let the Director avoid low-angle establishing shots on dialogue panels.
2. Regional LoRAs (apply each character's LoRA only in its region) so a LoRA doesn't bleed onto the other character.
3. A cloud LLM key for a sharper Editor (the 8B Editor is harsh on likeness: most failures are `character_likeness`
   at 2 while CLIP says the look matches).
4. Fill in "What I learned" in the README.

### Known issues
- Two-character panels and wide/establishing shots with characters are the weak spot (most "needs review" panels).
- The 8B vision Editor is strict and sometimes wrong on likeness ("short hair" on long hair); with the min-criterion
  rule this means few panels are "accepted" even when they look fine. The best attempt is always kept.
- Ollama (5.6 GB) and SDXL (~6.6-7 GB) can't share 8 GB, so every Editor review swaps models (~10-20 s each).
- The laptop is shared: on battery (~5× slower) or with a game on the GPU (~80× slower) real runs crawl; use
  `scripts/wait_gpu_idle.py` before long runs.
- The comedy sample was drawn before the species / bracket fixes (its cat is not a cat); re-run it to see the fix.
- Docker is untested (not installed). `uvicorn --reload` still hangs on this machine: restart the backend instead.

---

## Phase 3–5 (quality loop, interactive editor, pro features) — M1–M12 code done; real final run blocked

Plan: PHASE_3_5_PLAN.md. Test command: `python scripts/tasks.py test` (mock mode, no GPU/keys).

### Start-of-phase check (2026-10-06)
- Phase 1+2 verified before new work: 124 passed / 2 skipped; drama sample end to end in mock mode (3 s).
  One existing bug found and fixed: `scripts/download_comfyui_models.py` crashed on Windows consoles
  (non-ASCII arrows in print).
- ComfyUI installed inside the project (`comfyui/`, DECISIONS #42) with all Phase 2 models + the
  ControlNet union model. `comfy_check`: 1071 nodes, checkpoint + IP-Adapter + CLIP vision found.
  First **real** panel: `samples/comfyui_test_panel.png`.

### Done
- **M1 Editor agent + schemas**: vision input in all LLM providers, `EditorReview` (9 criteria 1–5,
  verdict, problems, machine-applicable fix), Editor agent, mock Editor, combined Editor+CLIP score
  with configurable threshold (`agents/quality.py`). 32 tests.
- **M2 Redraw loop + budgets** (`agents/redraw.py`): every attempt stored (image, prompt, seed,
  scores, review, applied fix); failed panels redrawn with the Editor's fix; max 3 attempts; per-job
  budgets (LLM calls, LLM cost, GPU seconds) from `.env`; best attempt kept + "needs review";
  Editor errors never fail the job; resume redraws an interrupted panel. Only real CLIP votes in the
  combined score (the pixel fallback measures layout, not likeness). Benchmark tool
  `python -m app.tools.bench`. 13 tests.
  **Real run** (ComfyUI + CLIP + mock Editor, 1 page, action story): 5 panels, 12 images, 3 redraws,
  CLIP 0.83–0.96, all accepted; 497 GPU-seconds for the page incl. 4 character sheets (102 s).

### Measurements (RTX 4060 Laptop 8 GB, ComfyUI 0.38, torch 2.14 cu130, Animagine XL 3.1, 832×1216, 28 steps)
| Workflow | Time | Peak VRAM (nvidia-smi, idle 165 MiB) |
|---|---|---|
| txt2img (cold, incl. checkpoint load) | 31.0 s | 6981 MiB |
| txt2img (after /free) | 26.7 s | 6949 MiB |
| IP-Adapter, 1 reference | 35.4 s | 6853 MiB |
| IP-Adapter, 2 references | 51.2 s | 6597 MiB |
| character sheets (turnaround + expressions) | ~25 s each | — |
| inpaint (mask ≈ 13% of the panel, denoise 0.9) | 30.0 s | 7017 MiB |
| inpaint + IP-Adapter reference | 37.5 s | 6825 MiB |
| storyboard rough (768 px, 16 steps, cold) | 17.9 s | 6907 MiB |
| DWPose preprocess (first use incl. download / warm) | 22.0 / 2.2 s | 987 MiB |
| anime line art preprocess | 10.2 s | 1017 MiB |
| ControlNet + txt2img / + 1 ref / + 2 refs | 44.6 / 58.4 / 74.5 s | 7019 / 6811 / 6587 MiB |

Cost per page (budget counters): mock LLM → $0. With a real vision Editor, estimate ≈ 3 images ×
~1k tokens + ~1.5k text per review ≈ 5k in / 0.6k out tokens; with Claude Opus 5.5 ($4/$20 per MTok)
≈ $0.03 per review, ≈ $0.2 per 5-panel page at ~1.4 reviews per panel (to be measured with a key).

- **M3 Attempts UI** (`components/QualityLoop.tsx`): a "Quality loop" entry in the Agent timeline
  (the Editor's reviews grouped instead of one timeline step per review) with accepted /
  needs-review counts, budget meters (LLM calls, cost, GPU time), filters, and per panel the
  attempts side by side: status stamps, combined-score gauge with the threshold marker, Editor/CLIP
  sub-scores, 9 criterion bars (failures in amber), problems, the Editor's reasoning as a speech
  balloon, suggested fix, and the fix applied between attempts; lightbox zoom. Reader gallery shows
  each panel's Editor status. `/jobs/<id>?tab=quality` deep link. Jobs are reloaded from
  `output/*/project.json` at startup (finished mangas survive a server restart). Verified in
  headless Edge against the real ComfyUI run; tsc + eslint clean.

- **M4 Canvas editor + bubble editing**: lettering stored as layers (`pipeline/bubbles.py`), pages
  rendered from them (thought bubbles added), editor API (`routes_editor.py`: page geometry, save →
  re-render page + PDFs, auto-place), "✎ Edit" tab with a react-konva canvas (`components/editor/`):
  panel art cover-fitted like the renderer, drag / resize / tail handle / double-click to edit,
  5 bubble types, speaker, max font size with auto-fit, vertical text, add/delete, local undo/redo,
  rendered-page preview. Browser smoke test `scripts/ui_smoke.py` (Playwright + installed Edge):
  select, drag, edit, save → stored, no console errors. 9 tests.

- **M5 Panel instructions**: Panel Revision agent + mock (common notes: angrier/sadder/happier,
  from below/above, close/wide, rain...), spec update + prompt rebuild, queued redraw through the
  Editor loop as a new round (`POST /api/jobs/{id}/panels/{page}/{panel}/revise`), live progress in the
  job's `busy` text, "Tell the director" box with suggestions in the editor. 9 tests.
  **Real run**: "make her angrier" on p1·4 → revision agent → 36 s redraw → accepted; the new face
  is clearly angrier (gritted teeth). This run exposed the reference-crop bug below.
- **Fix (Phase 2 bug)**: expression/turnaround reference crops now follow detected anime faces
  (`vision/faces.py`, DECISIONS #54) instead of fixed columns, which held two heads each on real sheets.
  Face detection ≈2 s on a 1536×640 sheet, ≈0.06 s on a turnaround (CPU).

- **M6 Inpainting**: `inpaint.json` / `inpaint_ipadapter.json` workflows (core nodes + IP-Adapter),
  mask rasterising that undoes the cover fit (`pipeline/masks.py`), region character auto-detection,
  inpaint action through the Editor loop, `POST .../inpaint` (validates empty / whole-panel masks), mock
  inpainting that only touches the mask, editor brush (paint/erase, size, clear), region text,
  character, strength. 12 tests (incl. "nothing outside the mask changes"). **Real**: 30.0 s / 7017 MiB
  (plain), 37.5 s / 6825 MiB (with reference); UI smoke run on the GPU: paint → 45 s → accepted.

- **M7 Lock + version history**: undo / redo / restore for panels and lettering (`agents/history.py`,
  `GET /history`, `POST /history/undo|redo|restore`), panel lock and character look lock (endpoints,
  loop + pipeline + cast-route enforcement), editor: server undo/redo with labels, version lists
  (panel thumbnails, CURRENT, Restore), lock toggles on panels and on the Cast page. 12 tests; UI
  smoke: save → server undo restores text → lock panel, no console errors.
  **Phase 4 complete.** 212 passed, 2 skipped.

- **M8 Letterer + face detection**: `agents/letterer.py` (faces detected through the cover fit or
  estimated, busy-art map, cost-based placement in RTL/LTR reading order, dialogue order kept, tails
  aimed at the speaker's face, narration at the top, forced placements cover the least face area),
  vertical text (auto for CJK, page toggle, per bubble), auto-fit, Bangers SFX with outline + tilt,
  Comic Neue dialogue (OFL licences bundled), timeline step, editor face overlay, fonts in the canvas.
  9 tests. **Real page** re-lettered in 1.5 s; the cascade found 2 of ~7 faces on that page (it misses
  strong angles and partial faces), the estimates covered the rest.

- **M9 ControlNet storyboard**: storyboard node (rough → DWPose pose / anime line art → ControlNet on
  the final panel), ControlNet injection for every workflow, configurable strength/end, new rough
  when a revision changes the camera, OOM fallback (retry without ControlNet, then at 85%), storyboard
  cards (rough + control image) in the Quality loop, `SETUP_COMFYUI.md` section. 13 tests.
  **Real 1-page run** (storyboard + ControlNet + IP-Adapter + mock Editor + Letterer): 1081 GPU-seconds
  (sheets 100 s, storyboard 104 s, panels 897 s for 5 panels / 12 attempts at 52–91 s each). Panels are
  now single coherent compositions; the mock Editor's random "flaws" cause most of the redraw time.

- **M10 LoRA training**: dataset from approved references + good solo panels with fixed-tag captions,
  kohya sd-scripts in its own venv, background training job with progress/logs, "Train character LoRA"
  on the Cast page, LoRA used automatically (IP-Adapter turned down), before/after consistency,
  `CLOUD_TRAINING.md`. 8 GB settings found by real attempts (DECISIONS #65): 1024 px buckets OOM'd in
  the VAE cache → capped at 768; `--shuffle_caption` rejected with cached text embeddings → removed;
  fp32 SDXL load ran 16 GB RAM out → `--full_fp16`; `--lowram` OOM'd VRAM → opt-in only.
  Measured ~2 s/step, 600 steps ≈ 20 min, 3.8 GB VRAM. No finished real LoRA is kept on disk yet.
- **M11 Series memory + exports**: `series.json` per project (story so far, open threads, character
  notes), Writer reads it for chapter 2+, summary agent updates it after export; `/api/series` routes;
  Projects list + project page (chapters, cast/LoRA status, "Write the next chapter"); PNG, PDF (RTL+LTR),
  CBZ with ComicInfo.xml, webtoon strips ≤ 4000 px.
- **M12 Demo mode + polish**: landing page with the pipeline diagram, "Open the demo" button
  (`POST /api/demo` copies `samples/demo/`), `error.tsx` / `not-found.tsx`, Phase 5 integration tests
  (auto-skip without ComfyUI/kohya), `scripts/make_demo.py` (`python scripts/tasks.py demo`).
- **Fix (2026-10-07)**: `project.json` saves failed on Windows with "Access is denied" when another
  process briefly held the file (hit during the final run); `os.replace` is now retried. 2 tests.
- **Final 2-chapter run, mock mode** (`make_demo.py --train-lora`, mock LLM/images/trainer): chapter 1
  + 2 with the same project id, cast reused (sheets + approval skipped in ch2), chapter 2 numbered from
  the series, 10 + 10 panels accepted, every export written; 16 s per chapter. The bundle in
  `samples/demo/` is from this mock run (`demo.json` says so) and is **not committed**.

`python scripts/tasks.py test` → all passed, 9 skipped (opt-in / integration). tsc + eslint clean.

### Next
- *(Resolved in Phase 6: the scipy block was gone and the real final run was made, see above.)* Was blocked: the real final run (ComfyUI + kohya LoRA). Since 2026-10-07 Windows Application Control
  blocks `scipy\signal\_peak_finding_utils.pyd` in `comfyui/.venv` on every load (it loaded fine on
  2026-10-06), so ComfyUI won't start. Not worked around (it's a system security policy). After allowing
  it (or reinstalling scipy in that venv): `python scripts/tasks.py comfyui`, then
  `backend\.venv\Scripts\python scripts\make_demo.py --train-lora`, then commit `samples/demo` and
  `samples/output/rooftop_series`.

### Known issues
- No LLM key on this machine: the Editor runs as the mock (it can't see real flaws such as the
  duplicated heads two-reference IP-Adapter sometimes draws). Real providers are tested with fakes.
- Windows Application Control blocks newly installed DLLs on first load (allowed on the next load).
  If ComfyUI fails to start right after installing packages, start it again.
- `uvicorn --reload` hangs on Windows while the browser keeps connections open (old worker keeps
  serving). Restart the backend instead of relying on reload during development.
- Only ~1.3 GB of the 16 GB system RAM was free while ComfyUI ran (checkpoint offloading); close other
  apps for long runs.

---

## Phase 1 + 2 (agents, character bible, consistency) — all milestones M0–M8 done

`python scripts/tasks.py test` → 124 passed, 2 skipped (opt-in real-CLIP test, integration test).

### Done
- **M0** ComfyUI layer: `app/comfy/client.py` (ping, `/object_info` discovery of nodes,
  checkpoints, IP-Adapter + CLIP-vision models, upload, run, `/free`), workflow templates in
  `backend/workflows/` (txt2img, IP-Adapter 1 ref, 2 refs) with typed placeholder injection,
  rewritten ComfyUI provider (template choice, IP-Adapter fallback, VRAM freeing),
  `python -m app.tools.comfy_check [--generate]`, `SETUP_COMFYUI.md`,
  `scripts/download_comfyui_models.py`. 74 tests passing.

- **M1** LLM providers in priority order Anthropic → Gemini (REST, JSON-schema mode with
  fallback) → OpenAI-compatible (JSON mode + schema in prompt) → mock. `LLMResponse` carries
  token usage. Agent schemas (`agents/schemas.py`), generic agent runner (`agents/runner.py`:
  structured output, Pydantic validation, 2 retries with error feedback, `AgentStep` trace
  record), cost table (`agents/cost.py`), copyright name guard. 92 tests passing.

- **M2** Writer agent (`agents/writer.py`): pass 1 beat sheet (beats, intensity, kinds, climax,
  characters; checks that names come from the story, beats capped by page budget), pass 2 page
  plan (purpose, size, characters, action, setting, emotion, dialogue, narration, SFX; checks
  beat coverage/order, speakers, page limits; code fixes for splash/large rules). Shared state
  `MangaProject` (`agents/state.py`) saved atomically as project.json after every node.
  LangGraph graph (`agents/graph.py`) with skip-if-done nodes (resume) and an approval gate.
  Mock writer in `providers/mock_agents.py`. 102 tests passing.

- **M3** Director agent (`agents/director.py`: layout per page + shot/angle/composition per panel,
  code-enforced rules: establishing on setting change, close-up on emotional peaks, max 2 identical
  shots in a row), library of 10 layout templates (`pipeline/templates.py`: splash, two tiers,
  three tiers, big top, classic 4, four-koma, tall vertical, action burst, conversation, 6-grid),
  template-driven layout + SFX lettering, prompt builder (`agents/prompt_builder.py`: shot/angle/
  expression tags, exact character tags, negative prompt, emotion-matched reference choice),
  Character Designer (text bible, moved forward from M5 so the graph could run end to end), full
  pipeline nodes (`agents/pipeline.py`), job queue/API/CLI switched to the agent graph, old one-shot
  script pipeline removed. 3 sample stories in `samples/stories/`. 107 tests passing.

- **M4** Frontend Agent timeline (`components/AgentTimeline.tsx`): summary strip (steps, time,
  tokens, cost, model), clickable step list with retries/notes, per-agent views (beat sheet with
  intensity chart, page plan cards with sizes/dialogue/SFX, Director plan with RTL layout
  thumbnails + shot/angle chips + rule fixes, character bible), raw JSON, pipeline timing bars.
  Job page tabs (Progress / Agent timeline / Cast / Read); Reader panel gallery with prompts, seeds,
  IP-Adapter refs and consistency badges; story form with sample stories, auto-approve, project
  reuse. Verified in headless Edge (no console errors).

- **M5** Reference sheets (`agents/sheets.py`): per main character a turnaround (front/side/back,
  1216×832) and an expression sheet (neutral/happy/angry/sad/surprised, 1536×640), each from the
  fixed seed stored in the bible, cropped into individual references (column split + autocrop).
  Per-project cast store (`agents/cast_store.py`, `output/projects/<id>/`): approved characters
  are saved with their images and reused by later chapters (`project_id`): the Character
  Designer skips them, same tags and seeds. Approval node + gate in the graph (auto-approve, or
  pause with status awaiting_approval). `GET /api/projects`. 113 tests passing.

- **M6** Cast approval: endpoints (`routes_cast.py`) to approve one/all, regenerate a sheet with a
  new reproducible seed (queued on the single GPU worker, version-numbered files), edit description
  and visual tags (needs re-approval). Approving the last main character re-queues the job; it
  resumes from project.json at the approval gate. Cast page (`components/CastView.tsx`): bible,
  turnaround + expression sheets with crops and seeds, New seed / Edit / Approve buttons,
  'Approve all & draw panels'. Auto-approve per job or via AUTO_APPROVE. Verified in headless Edge.
  Fixed: `tasks.py dev` now kills the whole process tree on Windows (orphaned uvicorn reload
  workers were holding ports and serving stale code).

- **M7** IP-Adapter panels: prompts carry the emotion-matched expression crop (or front view) of up
  to 2 characters; the ComfyUI provider picks ipadapter_1ref / ipadapter_2ref (reduced weight for
  2) with configurable weight; verified end to end against a fake ComfyUI (sheets via txt2img,
  /free between stages). Consistency score (`vision/consistency.py`): CLIP ViT-B/32 embeddings on
  CPU, cosine similarity per character, stored per panel and shown in the Reader gallery; simple
  fallback without torch. Measured on this laptop (CPU): first CLIP load ~106 s incl. download,
  then ~1 s per comparison; same mock character 0.84 vs unrelated scenery 0.54.

- **M8** Three sample stories (`samples/stories/`: action, emotional drama, comedy) run end to end
  with `python scripts/tasks.py sample`; outputs committed in `samples/output/<story>/` (mock LLM +
  mock images + real CLIP scores: 0.64–0.88 per panel, avg ≈0.75). Integration test
  (`tests/test_integration.py`) auto-skips without ComfyUI or an LLM key. Docker updated
  (workflows copied, optional CLIP build arg, samples mounted). README rewritten (agents,
  consistency, providers, ComfyUI, UI tour, tests, API). Final browser run: drama story →
  cast approval → reader with consistency badges, no console errors.
- Timings in mock mode (this laptop): agents + mock images + layout ≈3 s per 10-panel story; CLIP
  consistency ≈60 s per CLI run, of which ≈35 s is the `transformers` import on Windows (the
  server preloads it in the background at startup, so jobs only pay ≈15–25 s of embedding).
  Real SDXL timings/VRAM still need measuring (`comfy_check --generate` records them).

### Known issues / measurements
- **Not yet run against real services**: no ComfyUI install and no LLM key on this machine.
  Claude, Gemini, OpenAI-compatible and ComfyUI/IP-Adapter paths are tested with fakes that
  follow the documented APIs. First real things to check: `comfy_check --generate`, then one
  story with a real LLM (`pytest tests/test_integration.py -s`).
- Mock-mode heuristics are simple (names = capitalised words, one setting per page); real
  agents do this properly.
- Multi-character panels apply both IP-Adapter references to the whole image (no regional
  masks yet) — see DECISIONS.md #40.
- Jobs live in memory: restarting the server forgets job status (project folders remain on disk).
- ComfyUI is not installed on this machine, so there's **no real test panel yet**. Run
  `python -m app.tools.comfy_check --generate` (in backend/) after following SETUP_COMFYUI.md;
  it writes `samples/comfyui_test_panel.png` plus timing and VRAM numbers.
- Ports on this machine: 8000 (another uvicorn app), 3000 (Grafana), 3200 (Grafana Tempo) are
  taken, and an orphaned socket from a killed process still holds 8100. The UI was tested on
  **8300/3300**: `BACKEND_PORT=8300 FRONTEND_PORT=3300 python scripts/tasks.py dev`.
- GPU detected: RTX 4060 Laptop, 8188 MiB (nvidia-smi, driver 610.88), idle.

---

# Phase 0 progress (original build)

## Status: all milestones (M1–M7) done. `python scripts/tasks.py test` → 62 passed (mock mode).

## Done
- **M1** Skeleton, settings (`backend/app/config.py`), script schema (`models.py`),
  provider interfaces (`providers/base.py`), mock LLM and mock image providers,
  provider factory, task runner (`scripts/tasks.py`) and Makefile.
- **M2** Story → script stage (`pipeline/script.py`): system prompt, JSON Schema from
  Pydantic, validation + repair loop (errors fed back to the LLM), copyright-name guard,
  page/panel normalisation.
- **M3** Character sheets with reference images (`pipeline/characters.py`), panel prompt
  builder with shot/mood/style phrases and a negative prompt (`pipeline/prompts.py`), panel
  image stage with per-panel seeds and a saved prompt log (`pipeline/panels.py`).
- **M4** Layout engine (`pipeline/layout.py`: A4 page, row templates for 1–6 panels,
  margins, gutters, ink borders, LTR/RTL mirroring, cover-fit images) and lettering engine
  (`pipeline/lettering.py`: word wrap, ellipse/shout balloons, narration boxes, tails toward
  the speaker, centre keep-out zone, reading-order placement, font shrinking).
- **M5** Export (PNG per page + combined PDF), orchestrator (`pipeline/run.py`, renders both
  RTL and LTR), in-process job queue with per-stage progress (`jobs.py`), FastAPI app
  (`main.py`), CLI (`cli.py`). Verified with tests and a live uvicorn smoke test.
- **M6** Next.js 16 + TypeScript + Tailwind 4 frontend: story form with provider badge and
  sample story, live per-stage progress (polling), reader with RTL/LTR toggle, arrow-key
  navigation, PNG/PDF downloads, character sheets, links to the script/prompt JSON.
  Lint, type check and production build pass. Verified end to end in headless Edge
  (submit → progress → reader → toggle → PNG + PDF download, no console errors).
- **M7** Claude provider (structured outputs, refusal fallbacks, typed error handling),
  ComfyUI provider (default txt2img workflow, custom API-format workflows with placeholders,
  reference-image upload), hosted image API stub, Dockerfiles + docker-compose, README,
  sample story and committed output in `samples/`.

## Next (suggested)
- Try a real run with `ANTHROPIC_API_KEY` set (see "Known issues").
- Add IP-Adapter to a ComfyUI workflow (README → next steps).
- Persist jobs (SQLite) so they survive restarts; add job cancellation.
- Let the LLM give per-panel character positions for better bubble tails.

## Known issues
- **Not verified against live services**: no API key or ComfyUI server was available. The
  Claude and ComfyUI providers are tested with fake clients that match the documented APIs.
  The first real Claude call is the main thing to check (schema accepted, output quality).
- `make` and Docker aren't installed on the build machine. The Makefile wraps
  `scripts/tasks.py` (tested). `docker-compose.yml` and the Dockerfiles are written but untested.
- Ports 8000/3000 were busy on the build machine (other apps), so the UI was tested on
  8100/3100. Use `BACKEND_PORT` / `FRONTEND_PORT` with `scripts/tasks.py` if you hit the same.
- `NEXT_PUBLIC_API_URL` is baked in at frontend build time (a Next.js rule), so rebuild after changing it.
- Pillow's bundled font lacks dashes and accents, so `safe_text()` maps them to ASCII. Set
  `LETTERING_FONT` to a .ttf (ideally a comic font) for full Unicode and nicer lettering.
- The mock script uses simple heuristics: names = capitalised words, speakers = a name near
  the quote. It's fine for testing, but the real LLM does much better.
- Jobs are in memory and run one at a time.
- PROGRESS.md wasn't updated in the M2–M6 commits (a scripted edit silently failed); the
  commit messages describe each milestone accurately.
