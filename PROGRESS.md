# Progress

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

Nothing yet.
