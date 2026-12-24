# Progress

## Summary: stages 0-4 are done, waiting for you

**Open this first:** `E:\AI Manga Maker\output\courier\chapter_1.pdf` (a copy is in
[samples/courier/courier.pdf](samples/courier/courier.pdf)). It is the courier story as two lettered manga pages, made on
this laptop in about 15 minutes with:

    .venv\Scripts\manga run stories\courier.txt

Read each page from right to left. **What to look at:**

1. **Page 2, top right:** Aya's angry extreme close-up with caption and shout. Is this the look you want?
2. **Aya and Kenji in every panel:** can you always tell who is who?
3. **Page 1, bottom, and page 2, middle:** the fish-eye night views with sound effects.
4. **Compare with v1:** [reference/v1/pages](reference/v1/pages). Headless wide shots, grey faces and swapped people are gone.

**Your four target panels:**

| Target | Status |
|---|---|
| Angry extreme close-up, caption, shout | there |
| Close-up of a shocked Kenji | there, but his chain is outside the frame and he looks more grim than shocked |
| Fish-eye night view, no people, sound effects | there, but the river is hard to recognise, and the model wrote WHOOSH, SIREN and CLANK, not BLINK |
| Process strip | not yet: planned for stage 9. Line art, draft and final of every panel are already saved |

**What is still weak:** actions and objects are often left out. The black trucks, the grabbed collar and the goggles being
pulled down are in the script but not in the drawings. The Editor in stage 6 (look at each panel, redraw if it does not
show the script) is meant for this. Every run also writes a slightly different script.

**When you are ready,** say so and stage 5 starts. Good to decide by then: keep this look, or change something first?

## Stage 4: pages (done)

- **Done:** slanted page templates, Letterer (captions, oval bubbles with tails, shout bubbles, outlined sound effects, faces
  kept free), PNG, PDF and CBZ export, state machine with resume, approval gate, the `manga` command.
- **Result:** two complete runs from one command, both without errors. After the second run three rendering defects were
  fixed (a missed face, a white strip, dots on a small face) and only the lettering stage was run again
  (`manga redo courier letter`, 9 s). The drawings are from the one-command run.
- **Time (second run, 15:20 min):** script and character design 1:36, ComfyUI start and 20 reference pictures 7:39, eight panels
  5:51, lettering and export 0:10.
- **VRAM:** peaks at 7.6 of 8.2 GB, desktop included, both while writing and while drawing. The two models never run together.
- **Tests:** 150 pass in about one minute, without GPU, models or network.
- **Known issues:**
  - Feet can be cut off by a slanted panel edge (page 1, panel 1).
  - Captions are still the weakest writing.
  - The laptop's 16 GB of memory gets tight while ComfyUI runs. Close other big programs during a run.

## Stage 3: consistency (done)

- **Done:** author's notes in the story file, Character designer with a contrast check, ten reference pictures per
  character, IP-Adapter paths per shot, a path for two people, CLIP likeness score, regenerate and approve.
- **Result:** both characters score above 0.80 in 4 of 4 panels, and both wide shots show the whole body:
  [samples/stage3_consistency.png](samples/stage3_consistency.png). Reference sheets:
  [samples/stage3_reference_sheets.png](samples/stage3_reference_sheets.png). Repeat with `python -m evals.consistency`.

  | | extreme close-up | close-up | medium | wide |
  |---|---|---|---|---|
  | Aya (score as Kenji) | 0.90 (0.86) | 0.91 (0.83) | 0.90 (0.77) | 0.90 (0.79) |
  | Kenji (score as Aya) | 0.87 (0.82) | 0.86 (0.78) | 0.92 (0.81) | 0.90 (0.79) |

- **Read the score with care:** the *wrong* character also reaches 0.77-0.86, so "above 0.80" alone proves little. The gap
  between the two numbers says more. An early version scored even higher (0.90-0.95) with worse panels, because it had
  copied the reference picture, empty background included.
- **Time:** about 3.2 minutes of reference pictures per character, about 50 s per panel with one person, about 80 s
  with two.
- **VRAM:** the image model with references peaks at 7.3 of 8.2 GB.
- **Known issues:** details drift a little (the length of Aya's hair in close-ups, the tone of Kenji's jacket). Real
  over-the-shoulder views are unreliable, so that shot now shows two people from the side.

## Stage 2: images (done)

- **Done:** ComfyUI adapter (JSON templates + grafted parts), tag-based prompts, generation paths per shot type, the
  panel artist (draft -> final -> line art, all kept), ink and dot screentone, face detector and CLIP adapters.
- **Result:** all six shot types gave one clean black-and-white panel with no drawn text and no cropped heads, first
  try: [samples/stage2_shot_types.png](samples/stage2_shot_types.png). Repeat with `python -m evals.shot_types`.
- **Time:** 29-38 s per panel (draft about 9 s, final about 23 s, line art about 3 s). Inking takes 3-5 s on the CPU.
- **Next:** stage 3. In the two-person test panel Aya and Kenji swapped hair, because nothing tells them apart yet.
- **Known issues:** ComfyUI's first start took 3.5 minutes; the app waits up to 10.

## Stage 1: script (done)

- **Done:** Ollama adapter (JSON schema as grammar), ask-check-retry loop, Writer in two passes, Director with camera
  rules in code, 12 page templates with slanted gutters, optional Gemini and Claude adapters.
- **Result:** the courier story gave a valid script in **5 of 5 runs**, each agent on its first try, with 5 of 5 spoken
  lines kept every time. Repeat with `python -m evals.script_runs stories/courier.txt --runs 5`; read a script with
  `python -m evals.show_script output/script_runs/run1.json`.
- **Time:** 75-106 s per script (Qwen3-VL 8B on the GPU), about 2,500 tokens written.
- **Next:** stage 2 (ComfyUI, panel artist, ink and screentone).
- **Known issues:**
  - Captions are the 8B model's weakest writing ("City-wide shutdown."). Code drops the ones that only describe the
    picture; the rest are kept as written.
  - The Gemini and Claude adapters are tested against a fake server only (no key on this machine).
  - Ollama's very first start can take over a minute (it checks the GPU), so the app waits up to 4 minutes.

## Stage 0: skeleton (done)

- **Done:** folders, domain models, ports, mock adapters, file + SQLite storage, import-rule test, CI workflow.
- **Next:** stage 1 (Ollama, Writer, Director).
- **Known issues:** none.
- **Tests:** 33 pass in 4 s with no GPU, models or network.

## Needs me

Nothing is blocking. For your information: Windows Application Control blocks the newest PyTorch in this project's `.venv`
(`torch\_C`: "An Application Control policy has blocked this file"). I did not touch the policy. The project no longer needs
PyTorch, so you do not have to do anything. ComfyUI has its own PyTorch, which works.
